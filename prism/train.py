"""Run PRISM training with BasicSR."""

from pathlib import Path

from basicsr.train import train_pipeline
import prism.data  # noqa: F401
import prism.losses  # noqa: F401
import prism.models  # noqa: F401


if __name__ == "__main__":
    train_pipeline(str(Path(__file__).resolve().parents[1]))
