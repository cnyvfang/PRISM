"""PRISM pretraining and selective self-distillation objectives."""

import torch
from torch import nn
from torch.nn import functional as F

from basicsr.utils.registry import LOSS_REGISTRY


@LOSS_REGISTRY.register()
class AtmosphericTVLoss(nn.Module):
    """Squared spatial differences, normalized as in the training implementation."""

    def __init__(self, loss_weight):
        super().__init__()
        self.loss_weight = loss_weight

    def forward(self, atmosphere):
        batch, _, height, width = atmosphere.shape
        vertical = (atmosphere[:, :, 1:, :] - atmosphere[:, :, :-1, :]).square().sum()
        horizontal = (atmosphere[:, :, :, 1:] - atmosphere[:, :, :, :-1]).square().sum()
        return self.loss_weight * 2 * (
            vertical / ((height - 1) * width) + horizontal / (height * (width - 1))
        ) / batch


@LOSS_REGISTRY.register()
class ContrastiveLPIPSLoss(nn.Module):
    """LPIPS ratio with the hazy observation as the negative example."""

    def __init__(self, loss_weight, reduction, size=224):
        super().__init__()
        import pyiqa

        self.loss_weight = loss_weight
        self.size = (size, size)
        self.distance = pyiqa.create_metric(
            "lpips-vgg", as_loss=True, loss_reduction=reduction
        ).eval().requires_grad_(False)

    def forward(self, radiance, target, hazy):
        prediction, positive, negative = [
            F.interpolate(x, size=self.size, mode="bilinear", align_corners=True)
            for x in (radiance, target, hazy)
        ]
        ratio = self.distance(prediction, positive) / self.distance(prediction, negative)
        return ratio * self.loss_weight


@LOSS_REGISTRY.register()
class PGSRLoss(nn.Module):
    """Physically-Grounded Scattering Regularization, Eqs. (15)–(19)."""

    def __init__(self, loss_weight, target_transmission):
        super().__init__()
        self.loss_weight = loss_weight
        self.target_transmission = target_transmission

    @staticmethod
    @torch.no_grad()
    def reliability(radiance, atmosphere):
        distance = (radiance - atmosphere).abs().mean(dim=1, keepdim=True)
        gray = 0.299 * radiance[:, :1] + 0.587 * radiance[:, 1:2] + 0.114 * radiance[:, 2:]
        dx = (gray[..., :-1] - gray[..., 1:]).abs()
        dy = (gray[:, :, :-1] - gray[:, :, 1:]).abs()
        texture = F.pad(dx, (0, 1)) + F.pad(dy, (0, 0, 0, 1))
        peak = radiance.max(dim=1, keepdim=True).values

        w_dist = torch.sigmoid(15.0 * (distance - 0.1))
        w_tex = torch.sigmoid(20.0 * (texture - 0.02))
        w_high = 1.0 - torch.sigmoid(30.0 * (peak - 0.9))
        return torch.maximum(w_dist, w_tex) * w_dist * w_high

    def forward(self, radiance, audited_state, *, group_size=None):
        weights = self.reliability(radiance, audited_state.atmosphere)
        penalty = F.relu(self.target_transmission - audited_state.transmission)
        weighted = penalty * weights
        if group_size is None:
            return self.loss_weight * (weighted.sum() / weights.sum().clamp_min(1e-6))
        groups = radiance.size(0) // group_size
        numerator = weighted.reshape(groups, -1).sum(dim=1)
        denominator = weights.reshape(groups, -1).sum(dim=1).clamp_min(1e-6)
        return self.loss_weight * (numerator / denominator).mean()
