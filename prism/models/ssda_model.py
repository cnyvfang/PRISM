"""Stage 2. Selective Self-Distillation Adaptation on real hazy images."""

import torch

from basicsr.losses import build_loss
from basicsr.utils.registry import MODEL_REGISTRY
from prism.metrics import build_metric
from .prism_model import PRISMModel


@MODEL_REGISTRY.register()
class SSDAModel(PRISMModel):
    def init_training_settings(self):
        super().init_training_settings()
        train = self.opt["train"]
        self.pgsr = build_loss(train["pgsr_opt"]).to(self.device)
        self.quality_metrics = [build_metric(name, self.device) for name in train["qgsd_metrics"]]

    def feed_data(self, data):
        super().feed_data(data)
        self.strong_view = data["lq_strong"].to(self.device)

    @torch.no_grad()
    def quality_gate(self, student, teacher):
        """QGSD, Eq. (13). Both metrics must rank the teacher strictly higher."""
        accepted = torch.ones(student.shape[0], device=student.device, dtype=torch.bool)
        for metric in self.quality_metrics:
            comparisons = []
            for prediction, target in zip(student, teacher):
                student_score = metric(prediction.clamp(0, 1).unsqueeze(0))
                teacher_score = metric(target.clamp(0, 1).unsqueeze(0))
                comparisons.append((teacher_score > student_score).reshape(()))
            accepted &= torch.stack(comparisons)
        return accepted.float()

    def optimize_parameters(self, current_iter):
        self.optimizer_g.zero_grad()
        with torch.no_grad():
            pseudo_label = self.net_g_ema(self.lq).clamp(0, 1)
        state = self.net_g(self.strong_view, return_state=True)
        self.output = state.radiance

        pixel = self.cri_pix(self.output, pseudo_label).mean(dim=(1, 2, 3))
        contrast = self.contrastive_lpips(self.output, pseudo_label, self.strong_view)
        contrast = contrast.reshape(self.output.shape[0], -1).mean(dim=1)
        mask = self.quality_gate(self.output, pseudo_label)
        accepted = mask.sum()
        denominator = accepted.clamp_min(1.0)

        # Freeze the teacher parameters, but keep the gradient from its transmission
        # estimate back to the student's radiance (Eqs. 15–19).
        audited = self.net_g_ema(self.output, return_state=True)
        losses = {
            "l_qgsd_pixel": (pixel * mask).sum() / denominator,
            "l_atmospheric_tv": self.atmospheric_tv(state.atmosphere),
            "l_qgsd_contrast": (contrast * mask).sum() / denominator,
            "l_pgsr": self.pgsr(self.output, audited),
        }
        sum(losses.values()).backward()
        self.optimizer_g.step()
        self.log_dict = self.reduce_loss_dict({"accepted_per_gpu": accepted, **losses})
        self.model_ema(self.ema_decay)
