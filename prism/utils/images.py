"""Image I/O shared by the datasets and evaluation script."""

from pathlib import Path

import cv2
import numpy as np
import torch


def image_paths(root):
    root = Path(root).expanduser()
    if not root.is_dir():
        raise FileNotFoundError(f"Missing image directory {root}")
    extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
    files = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in extensions
                   and not any(x.startswith(".") for x in p.relative_to(root).parts))
    if not files:
        raise ValueError(f"No images in {root}")
    return files


def read_image(path):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot decode {path}")
    return image.astype(np.float32) / 255.0


def rgb_tensor(bgr):
    return torch.from_numpy(np.ascontiguousarray(bgr[:, :, ::-1])).permute(2, 0, 1).float()
