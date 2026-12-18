"""Unpaired test images for the BasicSR test pipeline."""

from pathlib import Path

from torch.utils.data import Dataset
from basicsr.utils.registry import DATASET_REGISTRY
from prism.utils.images import image_paths, read_image, rgb_tensor


@DATASET_REGISTRY.register()
class HazyImageDataset(Dataset):
    def __init__(self, opt):
        self.opt = opt
        self.root = Path(opt["dataroot_lq"]).expanduser()
        self.paths = image_paths(self.root)
        outputs = [p.relative_to(self.root).with_suffix(".png") for p in self.paths]
        if len(set(outputs)) != len(outputs):
            raise ValueError("Two images in the same directory have the same output stem.")

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        path = self.paths[index]
        name = path.relative_to(self.root).with_suffix(".png")
        return {"lq": rgb_tensor(read_image(path)), "lq_path": str(path), "filename": str(name)}
