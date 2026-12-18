"""Run PRISM inference with BasicSR."""

from pathlib import Path

from basicsr.test import test_pipeline
import prism.data  # noqa: F401
import prism.losses  # noqa: F401
import prism.models  # noqa: F401


if __name__ == "__main__":
    test_pipeline(str(Path(__file__).resolve().parents[1]))
