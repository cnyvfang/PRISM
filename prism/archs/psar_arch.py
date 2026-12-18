"""Proximal Scattering Atmosphere Reconstruction (PSAR), Section 3.1."""

from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from basicsr.utils.registry import ARCH_REGISTRY


class ScatteringState(NamedTuple):
    """Estimated radiance J, transmission T and spatial atmospheric light A."""

    radiance: Tensor
    transmission: Tensor
    atmosphere: Tensor


class ScatteringMedium(NamedTuple):
    transmission: Tensor
    atmosphere: Tensor


class ChannelAttention(nn.Module):
    """Multi-head attention across channels with a local positional branch."""

    def __init__(self, width, head_width):
        super().__init__()
        self.heads = width // head_width
        self.to_q = nn.Linear(width, width, bias=False)
        self.to_k = nn.Linear(width, width, bias=False)
        self.to_v = nn.Linear(width, width, bias=False)
        self.rescale = nn.Parameter(torch.ones(self.heads, 1, 1))
        self.proj = nn.Linear(width, width)
        self.position = nn.Sequential(
            nn.Conv2d(width, width, 3, padding=1, groups=width, bias=False),
            nn.GELU(),
            nn.Conv2d(width, width, 3, padding=1, groups=width, bias=False),
        )

    def forward(self, features):
        batch, height, width, channels = features.shape
        tokens = features.reshape(batch, height * width, channels)

        def split_heads(x):
            return x.reshape(batch, height * width, self.heads, -1).permute(0, 2, 3, 1)

        query = F.normalize(split_heads(self.to_q(tokens)), dim=-1)
        key = F.normalize(split_heads(self.to_k(tokens)), dim=-1)
        values = self.to_v(tokens)
        scores = (key @ query.transpose(-2, -1)) * self.rescale
        attended = scores.softmax(dim=-1) @ split_heads(values)
        attended = attended.permute(0, 3, 1, 2).reshape(batch, height * width, channels)
        context = self.proj(attended).reshape_as(features)
        local = self.position(values.reshape_as(features).permute(0, 3, 1, 2))
        return context + local.permute(0, 2, 3, 1)


class RefinementBlock(nn.Module):
    def __init__(self, width, head_width):
        super().__init__()
        self.attention = ChannelAttention(width, head_width)
        hidden = 4 * width
        self.feed_forward = nn.Sequential(
            nn.Conv2d(width, hidden, 1, bias=False),
            nn.GELU(),
            nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden, bias=False),
            nn.GELU(),
            nn.Conv2d(hidden, width, 1, bias=False),
        )
        self.norm = nn.LayerNorm(width)
        self.attention_skip = nn.Parameter(torch.ones(width))
        self.ffn_skip = nn.Parameter(torch.ones(width))

    def forward(self, features):
        x = features.permute(0, 2, 3, 1)
        x = self.attention(x) + x * self.attention_skip
        residual = self.feed_forward(self.norm(x).permute(0, 3, 1, 2))
        return (residual.permute(0, 2, 3, 1) + x * self.ffn_skip).permute(0, 3, 1, 2)


class RefinementUNet(nn.Module):
    """Residual correction for a transmission or radiance proximal point."""

    def __init__(self, in_channels, out_channels, width=30, levels=3):
        super().__init__()
        self.embedding = nn.Conv2d(in_channels, width, 3, padding=1, bias=False)
        self.encoder = nn.ModuleList()
        channels = width
        for _ in range(levels):
            self.encoder.append(nn.ModuleList([
                RefinementBlock(channels, width),
                nn.Sequential(
                    nn.Conv2d(channels, channels // 2, 3, padding=1, bias=False),
                    nn.PixelUnshuffle(2),
                ),
            ]))
            channels *= 2
        self.bottleneck = RefinementBlock(channels, width)
        self.decoder = nn.ModuleList()
        for _ in range(levels):
            self.decoder.append(nn.ModuleList([
                nn.Sequential(
                    nn.Conv2d(channels, 2 * channels, 3, padding=1, bias=False),
                    nn.PixelShuffle(2),
                ),
                nn.Conv2d(channels, channels // 2, 1, bias=False),
                RefinementBlock(channels // 2, width),
            ]))
            channels //= 2
        self.mapping = nn.Conv2d(width, out_channels, 3, padding=1, bias=False)
        self.apply(self._initialize)

    @staticmethod
    def _initialize(layer):
        if isinstance(layer, nn.Linear):
            nn.init.trunc_normal_(layer.weight, std=0.02)
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)

    def forward(self, proximal_point, *conditioning):
        features = self.embedding(torch.cat((proximal_point, *conditioning), dim=1))
        skips = []
        for block, downsample in self.encoder:
            features = block(features)
            skips.append(features)
            features = downsample(features)
        features = self.bottleneck(features)
        for upsample, fuse, block in self.decoder:
            features = fuse(torch.cat((upsample(features), skips.pop()), dim=1))
            features = block(features)
        return self.mapping(features) + proximal_point


class PSARStage(nn.Module):
    """One ordered A → T → J update with independent learnable proximal weights."""

    def __init__(self, activation_checkpointing=False):
        super().__init__()
        self.activation_checkpointing = activation_checkpointing
        self.lambda_A = nn.Parameter(torch.tensor(0.3).sigmoid())
        self.lambda_T = nn.Parameter(torch.tensor([0.3]).sigmoid())
        self.lambda_J = nn.Parameter(torch.tensor([0.3]).sigmoid())
        self.refine_transmission = RefinementUNet(4, 1)
        self.refine_radiance = RefinementUNet(7, 3)

    def _refine(self, network, *inputs):
        if self.activation_checkpointing and torch.is_grad_enabled():
            return checkpoint(network, *inputs, use_reentrant=False, preserve_rng_state=False)
        return network(*inputs)

    def update_atmosphere(self, hazy, radiance, transmission, atmosphere):
        # Eq. (5). A is an RGB field at the input resolution.
        opacity = 1.0 - transmission
        residual = hazy - radiance * transmission
        numerator = opacity * residual + self.lambda_A * atmosphere
        denominator = opacity.square() + self.lambda_A
        return numerator / denominator.clamp_min(1e-7)

    def update_transmission(self, hazy, radiance, transmission, atmosphere):
        # Eq. (7). Reduce the color products to a scalar at each pixel.
        difference = atmosphere - radiance
        cross_term = (difference * (atmosphere - hazy)).sum(1, keepdim=True)
        denominator = self.lambda_T + difference.square().sum(1, keepdim=True)
        proximal = (self.lambda_T * transmission + cross_term) / denominator.clamp_min(1e-7)
        return self._refine(self.refine_transmission, proximal, radiance)

    def update_radiance(self, hazy, radiance, transmission, atmosphere):
        # Eq. (9). Preserve the operation order of the trained model.
        squared = transmission.square()
        numerator = (transmission * hazy + squared * atmosphere
                     - transmission * atmosphere + self.lambda_J * radiance)
        denominator = squared + self.lambda_J
        proximal = numerator / denominator.masked_fill(denominator == 0, 1e-7)
        return self._refine(self.refine_radiance, proximal, transmission, atmosphere)

    def estimate_medium(self, hazy, state):
        radiance, transmission, atmosphere = state
        atmosphere = self.update_atmosphere(hazy, radiance, transmission, atmosphere)
        transmission = self.update_transmission(hazy, radiance, transmission, atmosphere)
        return ScatteringMedium(transmission, atmosphere)

    def forward(self, hazy, state):
        transmission, atmosphere = self.estimate_medium(hazy, state)
        radiance = self.update_radiance(hazy, state[0], transmission, atmosphere)
        return ScatteringState(radiance, transmission, atmosphere)


@ARCH_REGISTRY.register()
class PSAR(nn.Module):
    """PRISM generator. Inputs are RGB tensors with spatial dimensions divisible by 8."""

    def __init__(self, depth=4, activation_checkpointing=False):
        super().__init__()
        if depth != 4:
            raise ValueError("The released PSAR architecture has four stages.")
        # Keep the initialization order used for pretraining.
        middle = [PSARStage(activation_checkpointing) for _ in range(depth - 2)]
        self.stages = nn.ModuleList([
            PSARStage(activation_checkpointing), *middle, PSARStage(activation_checkpointing)
        ])

    def forward(self, hazy, return_state=False, *, medium_only=False):
        state = ScatteringState(hazy, torch.full_like(hazy[:, :1], 0.5), torch.full_like(hazy, 0.9))
        for stage in self.stages:
            if medium_only and stage is self.stages[-1]:
                return stage.estimate_medium(hazy, state)
            state = stage(hazy, state)
        return state if return_state else state.radiance
