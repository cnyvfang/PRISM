"""Shared BasicSR training and inference behavior for both PRISM stages."""

from pathlib import Path

import torch
from torch.nn import functional as F
from tqdm import tqdm

from basicsr.losses import build_loss
from basicsr.models.sr_model import SRModel
from basicsr.utils import imwrite, tensor2img
from basicsr.utils.registry import MODEL_REGISTRY


@MODEL_REGISTRY.register()
class PRISMModel(SRModel):
    """Load PSAR via BasicSR and restore full-resolution RGB images."""

    def setup_optimizers(self):
        # Construct LPIPS before the S1 discriminator to preserve the seeded
        # initialization order in the training code.
        options = self.opt["train"]
        self.net_g_ema.requires_grad_(False)
        self.atmospheric_tv = build_loss(options["atmospheric_tv_opt"]).to(self.device)
        self.contrastive_lpips = build_loss(options["contrast_opt"]).to(self.device)
        super().setup_optimizers()

    @torch.no_grad()
    def test(self):
        network = getattr(self, "net_g_ema", self.net_g)
        was_training = network.training
        network.eval()
        height, width = self.lq.shape[-2:]
        window = self.opt["val"]["window_size"]
        pad_h, pad_w = -height % window, -width % window
        # Reflection requires each padding width to be smaller than its input dimension.
        mode = "reflect" if pad_h < height and pad_w < width else "replicate"
        padded = F.pad(self.lq, (0, pad_w, 0, pad_h), mode=mode)
        self.output = network(padded).clamp(0, 1)[..., :height, :width]
        network.train(was_training)

    def nondist_validation(self, dataloader, current_iter, tb_logger, save_img):
        dataset_name = dataloader.dataset.opt["name"]
        folder = Path(self.opt["path"]["visualization"]) / dataset_name
        if self.is_train:
            folder /= str(current_iter)
        for batch in tqdm(dataloader, desc=dataset_name, disable=not self.opt["val"].get("pbar", True)):
            self.lq = batch["lq"].to(self.device)
            self.test()
            if save_img:
                imwrite(tensor2img(self.output), str(folder / batch["filename"][0]))
            del self.lq, self.output
