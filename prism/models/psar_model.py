"""Stage 1. Supervised pretraining on online non-uniform haze."""

from basicsr.archs import build_network
from basicsr.losses import build_loss
from basicsr.utils.registry import MODEL_REGISTRY
from .prism_model import PRISMModel


@MODEL_REGISTRY.register()
class PSARPretrainModel(PRISMModel):
    def setup_optimizers(self):
        super().setup_optimizers()
        self.net_d = self.model_to_device(build_network(self.opt["network_d"]))
        path = self.opt["path"]
        if path.get("pretrain_network_d"):
            self.load_network(self.net_d, path["pretrain_network_d"])
        train = self.opt["train"]
        self.adversarial = build_loss(train["gan_opt"]).to(self.device)
        options = train["optim_d"].copy()
        self.optimizer_d = self.get_optimizer(options.pop("type"), self.net_d.parameters(), **options)
        self.optimizers.append(self.optimizer_d)

    def feed_data(self, data):
        super().feed_data(data)
        self.transmission_gt = data["transmission"].to(self.device)

    def optimize_parameters(self, current_iter):
        self.net_d.requires_grad_(False)
        self.optimizer_g.zero_grad()
        state = self.net_g(self.lq, return_state=True)
        self.output = state.radiance
        losses = {
            "l_radiance": self.cri_pix(self.output, self.gt),
            "l_transmission": self.cri_pix(state.transmission, self.transmission_gt),
            "l_atmospheric_tv": self.atmospheric_tv(state.atmosphere),
            "l_contrast": self.contrastive_lpips(self.output, self.gt, self.lq),
            "l_adversarial": self.adversarial(self.net_d(self.output), True, is_disc=False),
        }
        sum(losses.values()).backward()
        self.optimizer_g.step()

        self.net_d.requires_grad_(True)
        self.optimizer_d.zero_grad()
        real = self.net_d(self.gt)
        losses["l_d_real"] = self.adversarial(real, True, is_disc=True)
        losses["l_d_real"].backward()
        fake = self.net_d(self.output.detach())
        losses["l_d_fake"] = self.adversarial(fake, False, is_disc=True)
        losses["l_d_fake"].backward()
        self.optimizer_d.step()
        self.log_dict = self.reduce_loss_dict(losses)
        self.model_ema(self.ema_decay)

    def save(self, epoch, current_iter):
        self.save_network(self.net_d, "net_d", current_iter)
        super().save(epoch, current_iter)
