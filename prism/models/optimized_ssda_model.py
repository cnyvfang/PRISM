"""Memory-efficient SSDA with optional strong-view retries."""

from contextlib import nullcontext

import torch
from torch.nn.parallel import DistributedDataParallel

from basicsr.utils.registry import MODEL_REGISTRY
from .ssda_model import SSDAModel


@MODEL_REGISTRY.register()
class OptimizedSSDAModel(SSDAModel):
    def init_training_settings(self):
        super().init_training_settings()
        settings = self.opt["train"]["ssda_optimization"]
        self.accumulation_steps = settings["accumulation_steps"]
        self.group_size = settings["loss_group_size"]

    def feed_data(self, data):
        super().feed_data(data)
        self.retry_views = [view.to(self.device) for view in data.get("lq_retries", ())]

    @torch.no_grad()
    def _scores(self, images):
        images = images.clamp(0, 1)
        return torch.stack([metric(images).reshape(len(images)) for metric in self.quality_metrics], dim=1)

    def _select_pairs(self, prediction, target, strong, retries):
        student_scores, teacher_scores = self._scores(torch.cat((prediction, target))).chunk(2)
        accepted = (teacher_scores > student_scores).all(dim=1)
        for view in retries:
            pending = (~accepted).nonzero(as_tuple=True)[0]
            if not pending.numel():
                break
            # Only the first forward enters DDP. Ranks can retry different numbers
            # of images and synchronize the combined gradients in one backward.
            candidate = self.get_bare_model(self.net_g)(view[pending])
            passed = (teacher_scores[pending] > self._scores(candidate)).all(dim=1)
            indices = pending[passed]
            if indices.numel():
                prediction = prediction.index_copy(0, indices, candidate[passed])
                strong = strong.index_copy(0, indices, view[indices])
                accepted[indices] = True
        return prediction, strong, accepted

    def _distillation_losses(self, prediction, target, strong, accepted):
        indices = accepted.nonzero(as_tuple=True)[0]
        if not indices.numel():
            zero = prediction.new_zeros(())
            return zero, zero

        # Average within each group before averaging groups, including empty ones.
        counts = accepted.reshape(-1, self.group_size).sum(dim=1)
        denominator = counts[indices // self.group_size] * len(counts)
        prediction, target = prediction[indices], target[indices]
        pixel = self.cri_pix(prediction, target).mean(dim=(1, 2, 3))
        contrast = self.contrastive_lpips(prediction, target, strong[indices])
        contrast = contrast.reshape(len(indices), -1).mean(dim=1)
        return (pixel / denominator).sum(), (contrast / denominator).sum()

    def _microbatch(self, weak, strong, retries):
        with torch.no_grad():
            target = self.net_g_ema(weak).clamp(0, 1)
        state = self.net_g(strong, return_state=True)
        prediction, view, accepted = self._select_pairs(state.radiance, target, strong, retries)
        pixel, contrast = self._distillation_losses(prediction, target, view, accepted)

        # PGSR and TV always use the full first view. Keep the gradient through T.
        medium = self.net_g_ema(state.radiance, medium_only=True)
        losses = {
            "l_qgsd_pixel": pixel,
            "l_atmospheric_tv": self.atmospheric_tv(state.atmosphere),
            "l_qgsd_contrast": contrast,
            "l_pgsr": self.pgsr(state.radiance, medium, group_size=self.group_size),
        }
        (sum(losses.values()) / self.accumulation_steps).backward()
        return state.radiance.detach(), accepted.sum(), {k: v.detach() for k, v in losses.items()}

    def optimize_parameters(self, current_iter):
        self.optimizer_g.zero_grad()
        size = len(self.lq) // self.accumulation_steps
        outputs, counts, losses = [], [], []
        for start in range(0, len(self.lq), size):
            part = slice(start, start + size)
            defer_sync = isinstance(self.net_g, DistributedDataParallel) and part.stop < len(self.lq)
            with self.net_g.no_sync() if defer_sync else nullcontext():
                output, count, loss = self._microbatch(
                    self.lq[part], self.strong_view[part], [view[part] for view in self.retry_views]
                )
            outputs.append(output)
            counts.append(count)
            losses.append(loss)

        self.optimizer_g.step()
        self.output = torch.cat(outputs)
        logs = {"accepted_per_gpu": sum(counts).float()}
        logs.update({key: torch.stack([item[key] for item in losses]).mean() for key in losses[0]})
        self.log_dict = self.reduce_loss_dict(logs)
        self.model_ema(self.ema_decay)
