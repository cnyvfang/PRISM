"""Evaluate restored images at native resolution with PyIQA."""

import argparse
from pathlib import Path

import torch
from PIL import Image
from tqdm import tqdm

from prism.metrics import build_metric
from prism.utils.images import image_paths

METRICS = ("paq2piq", "clipiqa", "nima", "musiq", "maniqa", "liqe")


@torch.no_grad()
def evaluate(root, images, name, metric):
    total = 0.0
    count = 0
    for path in tqdm(images, desc=f"{root.name} / {name}"):
        if name == "liqe":
            with Image.open(path) as image:
                if min(image.size) < 224:
                    continue
        total += metric(str(path)).item()
        count += 1
    score = f"{total / count:.6f}" if count else "N/A"
    print(f"{root}\t{name}\t{score}\t{count}/{len(images)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_dirs", type=Path, nargs="+", required=True)
    parser.add_argument("--metrics", choices=METRICS, nargs="+", default=METRICS)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    datasets = {root: image_paths(root) for root in args.input_dirs}
    print("directory\tmetric\tmean\timages")
    for name in args.metrics:
        metric = build_metric(name, device)
        for root, images in datasets.items():
            evaluate(root, images, name, metric)
        del metric


if __name__ == "__main__":
    main()
