"""Run PRISM training with BasicSR."""

from pathlib import Path

import torch

from basicsr.train import train_pipeline
import prism.data  # noqa: F401
import prism.losses  # noqa: F401
import prism.models  # noqa: F401


def configure_training(opt):
    """Resolve the optional SSDA settings before BasicSR builds the data loader."""
    settings = opt["train"].get("ssda_optimization", {})
    enabled = settings.get("enabled", False)
    if not isinstance(enabled, bool):
        raise ValueError("ssda_optimization.enabled must be a boolean")
    if not enabled:
        return

    if opt["model_type"] != "SSDAModel":
        raise ValueError("ssda_optimization requires SSDAModel")
    dataset = opt["datasets"]["train"]
    batch = settings.get("batch_size_per_gpu", dataset["batch_size_per_gpu"])
    steps = settings.setdefault("accumulation_steps", 1)
    group = settings.setdefault("loss_group_size", batch)
    retries = settings.get("max_retries", 1)
    checkpointing = settings.get("activation_checkpointing", True)
    if not isinstance(checkpointing, bool):
        raise ValueError("activation_checkpointing must be a boolean")
    if any(type(n) is not int or n < 1 for n in (batch, steps, group)) or batch % group:
        raise ValueError("Use positive integer batch, accumulation and group sizes. "
                         "batch_size_per_gpu must be divisible by loss_group_size.")
    if type(retries) is not int or retries < 0:
        raise ValueError("max_retries must be a non-negative integer")

    # One BasicSR iteration includes all microbatches for one optimizer update.
    opt["model_type"] = "OptimizedSSDAModel"
    dataset["batch_size_per_gpu"] = batch * steps
    dataset["max_retries"] = retries
    opt["network_g"]["activation_checkpointing"] = checkpointing
    if retries:
        # Retry counts vary across ranks and iterations.
        torch.backends.cudnn.benchmark = False


if __name__ == "__main__":
    train_pipeline(str(Path(__file__).resolve().parents[1]), configure=configure_training)
