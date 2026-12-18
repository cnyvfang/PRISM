from pathlib import Path

from setuptools import find_packages, setup

root = Path(__file__).resolve().parent
setup(
    name="prism-dehazing",
    version=(root / "VERSION").read_text().strip(),
    description="PRISM for real-world image dehazing",
    url="https://github.com/cnyvfang/PRISM",
    packages=find_packages(include=["prism", "prism.*"]),
    python_requires=">=3.9",
)
