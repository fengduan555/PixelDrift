import timm
import torch
import torch.nn as nn
import torch.nn.functional as F


class JointDriftingLoss(nn.Module):
    """精准条件对齐 + 高分辨率加权的多尺度图文漂移场"""
    def __init__(
        self,
        vis_model_name: str = "vit_small_patch14_dinov2.lvd142m",
        vis_img_size: int = 224,
        temps: tuple = (0.05, 0.15, 0.35),
        txt_weight: float = 5.0,
        vis_loss_weight: float = 0.5,
    ):
        super().__init__()
        self.vis_img_size = vis_img_size
        self.temps = temps
        self.txt_weight = txt_weight
        self.vis_loss_weight = vis_loss_weight

        self.vis_model = timm.create_model(
            vis_model_name, pretrained=True, num_classes=0, dynamic_img_size=True
        ).eval()
        for p in self.vis_model.parameters():
            p.requires_grad_(False)

        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def extract_gen_vis(self, gen_img_m11: torch.Tensor) -> torch.Tensor:
        x = (gen_img_m11 + 1.0) * 0.5
        x = F.interpolate(x, size=(self.vis_img_size, self.vis_img_size), mode="bilinear", align_corners=False)
        x = (x - self.mean) / self.std
        f = self.vis_model(x).float()
        return F.normalize(f, dim=-1)

    @torch.no_grad()
    def _compute_drift(
        self,
        f_gen: torch.Tensor,
        f_real: torch.Tensor,
        t_cur: torch.Tensor,
        scale_by_dim: bool = True,
    ) -> torch.Tensor:
        denom = (f_gen.shape[-1] ** 0.5) if scale_by_dim else 1.0

        d_txt = torch.cdist(t_cur, t_cur, p=2)
        d_pos = torch.cdist(f_gen, f_real, p=2) / denom + self.txt_weight * d_txt
        d_neg = torch.cdist(f_gen, f_gen, p=2) / denom + self.txt_weight * d_txt

        v_total = torch.zeros_like(f_gen)
        for tau in self.temps:
            w_pos = F.softmax(-d_pos / tau, dim=-1)
            w_neg = F.softmax(-d_neg / tau, dim=-1)
            v_pos = w_pos @ f_real - f_gen
            v_neg = w_neg @ f_gen - f_gen
            v_total = v_total + (v_pos - v_neg)

        return v_total / len(self.temps)

    def _pixel_scale_loss(
        self,
        gen_img: torch.Tensor,
        real_img: torch.Tensor,
        t_cur: torch.Tensor,
        pool_k: int,
    ) -> torch.Tensor:
        if pool_k > 1:
            g = F.avg_pool2d(gen_img, kernel_size=pool_k, stride=pool_k).flatten(1)
            r = F.avg_pool2d(real_img, kernel_size=pool_k, stride=pool_k).flatten(1)
        else:
            g = gen_img.flatten(1)
            r = real_img.flatten(1)

        v = self._compute_drift(g.detach(), r, t_cur, scale_by_dim=True)
        target = (g.detach() + v).detach()
        return ((g - target) ** 2).sum(dim=1).mean() / 1000.0

    def forward(
        self,
        gen_img: torch.Tensor,
        real_img: torch.Tensor,
        real_vis_feat: torch.Tensor,
        text_pooled: torch.Tensor,
    ):
        gen_f = gen_img.float()
        real_f = real_img.float()
        t_cur = text_pooled.float()
        f_real_vis = real_vis_feat.float()
        f_gen_vis = self.extract_gen_vis(gen_img)

        loss_rgb = 0.0
        for pool_k, w in ((8, 0.5), (4, 0.5), (2, 1.0), (1, 2.0)):
            loss_rgb = loss_rgb + w * self._pixel_scale_loss(gen_f, real_f, t_cur, pool_k)
        loss_rgb = loss_rgb / 4.0

        v_vis = self._compute_drift(f_gen_vis.detach(), f_real_vis, t_cur, scale_by_dim=False)
        target_vis = (f_gen_vis.detach() + v_vis).detach()
        loss_vis = ((f_gen_vis - target_vis) ** 2).sum(dim=1).mean()

        total_loss = loss_rgb + self.vis_loss_weight * loss_vis
        metrics = {
            "loss": float(total_loss.item()),
            "l_vis": float(loss_vis.item()),
            "l_rgb": float(loss_rgb.item()),
        }
        return total_loss, metrics