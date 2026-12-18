"""Online non-uniform haze synthesis using clear images and inverse depth."""

import random
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.linalg import orth
from torch.utils.data import Dataset
from torchvision.transforms.functional import to_pil_image, to_tensor

from basicsr.data.transforms import augment
from basicsr.utils.registry import DATASET_REGISTRY
from prism.utils.images import image_paths, read_image, rgb_tensor
from .randaugment import RandAugment


def _resize(image, scale, interpolation=cv2.INTER_CUBIC):
    return cv2.resize(image, None, fx=scale, fy=scale, interpolation=interpolation)


def _random_scale(short_side, patch_size):
    if short_side <= patch_size:
        return (patch_size + 1) / short_side
    return random.randint(patch_size, short_side) / short_side


def _crop(size, *arrays):
    height, width = arrays[0].shape[:2]
    top = random.randint(0, height - size)
    left = random.randint(0, width - size)
    return [x[top:top + size, left:left + size] for x in arrays]


def _jpeg(image):
    quality = random.randint(25, 95)
    pixels = np.uint8((image.clip(0, 1) * 255.0).round())
    # The training pipeline swaps channels before and after JPEG compression.
    ok, encoded = cv2.imencode(".jpg", pixels[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError("JPEG compression failed")
    decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    return cv2.cvtColor(np.float32(decoded / 255.0), cv2.COLOR_BGR2RGB)


def _sensor_noise(image):
    sigma = random.randint(2, 25) / 255.0
    draw = np.random.rand()
    if draw > 0.6:
        noise = np.random.normal(0, sigma, image.shape)
    elif draw < 0.4:
        noise = np.random.normal(0, sigma, (*image.shape[:2], 1))
    else:
        spectrum = np.diag(np.random.rand(3))
        basis = orth(np.random.rand(3, 3))
        covariance = np.abs((25 / 255.0) ** 2 * (basis.T @ spectrum @ basis))
        noise = np.random.multivariate_normal(np.zeros(3), covariance, image.shape[:2])
    return np.clip(image + noise.astype(np.float32), 0.0, 1.0)


def scattering_field(shape, beta_initial):
    """Sample a smooth low-frequency perturbation of the scattering coefficient."""
    height, width = shape
    scale = int(np.random.choice((16, 32, 64, 128, 256)))
    field = np.random.randn(max(8, height // scale), max(8, width // scale)).astype(np.float32)
    field = cv2.GaussianBlur(field, (9, 9), 1.2, borderType=cv2.BORDER_REFLECT_101)
    field = cv2.resize(field, (width, height), interpolation=cv2.INTER_LINEAR)
    sigma = float(np.clip(0.03 * min(shape), 2, 30))
    kernel = min(2 * int(np.ceil(3 * sigma)) + 1, max(3, 2 * (min(shape) // 2) + 1))
    field = cv2.GaussianBlur(field, (kernel, kernel), sigma, borderType=cv2.BORDER_REFLECT_101)
    field = (field - field.min()) / (field.max() - field.min() + 1e-6)
    field = field * (np.random.rand() + 1) / 2
    return np.maximum(beta_initial + field, 0).astype(np.float32)


def synthesize_transmission(depth, beta):
    """Convert normalized inverse depth and the sampled beta field into T_gt."""
    near_haze = np.random.uniform(0.0, 0.5)
    offset = -np.log(1.0 - near_haze + 1e-6) / (beta + 1e-6)
    return np.exp(-beta * 2.0 * (1.0 - depth + offset)).clip(0, 1)


@DATASET_REGISTRY.register()
class OnlineHazeDataset(Dataset):
    """Stage 1. A clear image and its co-registered .npy depth share a stem."""

    def __init__(self, opt):
        self.opt = opt
        self.images = image_paths(opt["dataroot_gt"])
        self.depth_root = Path(opt["dataroot_depth"]).expanduser()
        self.size = opt["gt_size"]

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        path = self.images[index]
        clear = read_image(path)
        depth_path = self.depth_root / (path.stem + ".npy")
        depth = np.load(depth_path, allow_pickle=False).astype(np.float32).squeeze()
        if depth.shape != clear.shape[:2] or not np.isfinite(depth).all():
            raise ValueError(f"Expected finite depth aligned with {path} in {depth_path}")
        depth = (depth - depth.min()) / max(float(np.ptp(depth)), 1e-8)

        source = clear.copy()
        if np.random.rand() < 0.5:
            source = np.power(source, np.random.rand(1) * 1.5 + 1.5)
        if np.random.rand() < 0.5:
            source = _sensor_noise(source)
        short = min(clear.shape[:2])
        if np.random.rand() < 0.8 or short < self.size:
            scale = _random_scale(short, self.size)
            clear, source = _resize(clear, scale), _resize(source, scale)
            depth = _resize(depth, scale, cv2.INTER_LINEAR)

        non_uniform = np.random.rand() < self.opt["non_uniform_probability"]
        low, high = self.opt["beta_range"]
        beta = np.random.rand(1) * (high - low) + low
        if non_uniform:
            beta = scattering_field(depth.shape, beta)
        transmission = synthesize_transmission(depth, beta)[:, :, None]
        anchor = np.random.uniform(*self.opt["atmosphere_range"])
        atmosphere = np.full(3, anchor, dtype=np.float32)
        if np.random.rand() < self.opt["color_shift_probability"]:
            atmosphere += np.random.uniform(*self.opt["color_shift_range"], size=3)
        hazy = source * transmission + atmosphere.clip(0, 1) * (1 - transmission)
        if np.random.rand() < 0.5:
            hazy = _jpeg(hazy)

        clear, hazy, transmission = augment(
            _crop(self.size, clear, hazy, transmission), hflip=True, rotation=False
        )
        return {
            "lq": rgb_tensor(hazy),
            "gt": rgb_tensor(clear),
            "transmission": torch.from_numpy(np.ascontiguousarray(transmission)).permute(2, 0, 1).float(),
            "lq_path": str(path),
        }


@DATASET_REGISTRY.register()
class RealHazeDataset(Dataset):
    """Stage 2. Teacher and student views share the same crop and flip."""

    def __init__(self, opt):
        self.opt = opt
        self.images = image_paths(opt["dataroot_real"])
        self.size = opt["gt_size"]
        self.strong_augment = RandAugment(opt["max_operations"])
        self.max_retries = opt.get("max_retries", 0)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        path = self.images[index]
        image = read_image(path)
        height, width = image.shape[:2]
        image = cv2.copyMakeBorder(image, 0, max(0, self.size - height), 0,
                                   max(0, self.size - width), cv2.BORDER_REFLECT)
        if np.random.rand() < 0.5:
            image = _resize(image, _random_scale(min(height, width), self.size))
        weak, = _crop(self.size, image)
        strong = _jpeg(weak) if np.random.rand() < 0.5 else weak.copy()
        weak, strong = augment([weak, strong], hflip=True, rotation=False)
        strong = self.strong_augment(to_pil_image(rgb_tensor(strong)))
        sample = {"lq": rgb_tensor(weak), "lq_strong": to_tensor(strong), "lq_path": str(path)}
        if self.max_retries:
            # Retry views share the teacher's crop and flip.
            sample["lq_retries"] = [self._retry_view(weak) for _ in range(self.max_retries)]
        return sample

    def _retry_view(self, weak):
        view = _jpeg(weak) if np.random.rand() < 0.5 else weak
        return to_tensor(self.strong_augment(to_pil_image(rgb_tensor(view))))
