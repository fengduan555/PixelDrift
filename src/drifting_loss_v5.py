r"""
v5 条件反称漂移损失：
  - 每个 prompt group 单独计算正/负漂移
  - 特征分支：DINOv2-Small CLS + patch8 (8x8 grid flatten, L2 normalize)
  - 核：cosine 距离 d = 1 - cos；同 group 正负共享自适应带宽 tau = median real-pair distance
  - 负样本：每 group 历史队列 + 当前 batch（排除自身）
  - 像素分支：仅做多尺度正向像素回归辅助（不做像素负漂移）
"""

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

DINO_MEAN = (0.485, 0.456, 0.406)
DINO_STD = (0.229, 0.224, 0.225)


class ConditionalDriftV5(nn.Module):
    def __init__(
        self,
        vis_model_name: str = "vit_small_patch14_dinov2.lvd142m",
        vis_input_size: int = 140,
        patch_grid: int = 8,
        queue_size: int = 128,
        cls_weight: float = 1.0,
        patch_weight: float = 0.5,
        pixel_weight: float = 0.1,
        tau_scale: float = 1.0,
    ):
        super().__init__()
        self.vis_input_size = vis_input_size
        self.patch_grid = patch_grid
        self.queue_size = queue_size
        self.cls_weight = cls_weight
        self.patch_weight = patch_weight
        self.pixel_weight = pixel_weight
        self.tau_scale = tau_scale

        self.vis_model = timm.create_model(
            vis_model_name, pretrained=True, num_classes=0, dynamic_img_size=True
        ).eval()
        for p in self.vis_model.parameters():
            p.requires_grad_(False)
        self.register_buffer("dino_mean", torch.tensor(DINO_MEAN).view(1, 3, 1, 1))
        self.register_buffer("dino_std", torch.tensor(DINO_STD).view(1, 3, 1, 1))

        self.num_groups = 0
        self.banks_cls = None
        self.banks_patch = None
        self.queues_cls = None
        self.queues_patch = None
        self.q_count = None
        self.q_ptr = None
        self.tau_cls = None
        self.tau_patch = None

    @torch.no_grad()
    def set_group_banks(self, vis_cls: torch.Tensor, vis_patch: torch.Tensor, group_indices):
        device = self.dino_mean.device
        cls = F.normalize(vis_cls.float(), dim=-1)
        patch = F.normalize(vis_patch.float(), dim=-1)
        self.num_groups = len(group_indices)
        self.banks_cls, self.banks_patch = [], []
        self.tau_cls, self.tau_patch = [], []
        for idx in group_indices:
            idx_t = torch.as_tensor(idx, dtype=torch.long)
            bc = cls[idx_t].to(device)
            bp = patch[idx_t].to(device)
            self.banks_cls.append(bc)
            self.banks_patch.append(bp)
            # 用前 64 张真实图估计组内距离中位数作为核带宽
            sub_c = bc[: min(64, len(bc))]
            sub_p = bp[: min(64, len(bp))]
            dc = 1.0 - sub_c @ sub_c.T
            dp = 1.0 - sub_p @ sub_p.T
            iic = torch.triu_indices(sub_c.shape[0], sub_c.shape[0], offset=1, device=device)
            iip = torch.triu_indices(sub_p.shape[0], sub_p.shape[0], offset=1, device=device)
            dc = dc[iic[0], iic[1]]
            dp = dp[iip[0], iip[1]]
            tau_c = float(torch.median(dc).item()) if dc.numel() else 0.2
            tau_p = float(torch.median(dp).item()) if dp.numel() else 0.2
            self.tau_cls.append(max(tau_c * self.tau_scale, 1e-4))
            self.tau_patch.append(max(tau_p * self.tau_scale, 1e-4))

        self.queues_cls = [
            torch.zeros(self.queue_size, bc.shape[-1], device=device)
            for bc in self.banks_cls
        ]
        self.queues_patch = [
            torch.zeros(self.queue_size, bp.shape[-1], device=device)
            for bp in self.banks_patch
        ]
        self.q_count = [0] * self.num_groups
        self.q_ptr = [0] * self.num_groups
        print(
            "v5 group banks ready | groups=%d | tau_cls=%s | tau_patch=%s"
            % (self.num_groups, [round(x, 4) for x in self.tau_cls], [round(x, 4) for x in self.tau_patch])
        )

    def extract_gen_features(self, gen_img_m11: torch.Tensor):
        x = (gen_img_m11.float().clamp(-1.0, 1.0) + 1.0) * 0.5
        x = F.interpolate(x, size=(self.vis_input_size, self.vis_input_size), mode="nearest")
        x = (x - self.dino_mean) / self.dino_std
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            tokens = self.vis_model.forward_features(x)  # [B, 1+G*G, 384] fp32
            b = tokens.shape[0]
            grid = int(round((tokens.shape[1] - 1) ** 0.5))
            dim = tokens.shape[-1]
            cls = F.normalize(tokens[:, 0, :].float(), dim=-1)
            patches = tokens[:, 1:, :].reshape(b, grid, grid, dim).permute(0, 3, 1, 2).contiguous()
            patches = F.adaptive_avg_pool2d(patches, (self.patch_grid, self.patch_grid))
            patches = patches.flatten(2).transpose(1, 2).reshape(b, -1)
            patches = F.normalize(patches.float(), dim=-1)
        return cls, patches

    @torch.no_grad()
    def _enqueue(self, g: int, f_cls: torch.Tensor, f_patch: torch.Tensor):
        if self.queue_size <= 0:
            return
        ptr, cnt = self.q_ptr[g], self.q_count[g]
        b = f_cls.shape[0]
        if b >= self.queue_size:
            self.queues_cls[g].copy_(f_cls[-self.queue_size :])
            self.queues_patch[g].copy_(f_patch[-self.queue_size :])
            self.q_ptr[g] = 0
            self.q_count[g] = self.queue_size
            return
        idx = (torch.arange(b, device=f_cls.device) + ptr) % self.queue_size
        self.queues_cls[g][idx] = f_cls
        self.queues_patch[g][idx] = f_patch
        self.q_ptr[g] = (ptr + b) % self.queue_size
        self.q_count[g] = min(self.queue_size, cnt + b)

    def _branch_drift(self, f_gen, banks, queues, taus, group_ids):
        B = f_gen.shape[0]
        D = f_gen.shape[-1]
        device = f_gen.device
        per_sample_losses = []
        sample_stats = []
        group_stats = []
        unique_groups = sorted(set(int(g) for g in group_ids.tolist()))
        for g in unique_groups:
            mask = group_ids == g
            fg = f_gen[mask]
            k = fg.shape[0]
            with torch.no_grad():
                fg_d = fg.detach().float()
                real = banks[g]
                tau = taus[g]
                d_pos = 1.0 - fg_d @ real.T
                w_pos = F.softmax(-d_pos / tau, dim=-1)
                v_pos = w_pos @ real - fg_d

                cnt = self.q_count[g]
                if cnt > 0:
                    hist = queues[g][:cnt]
                    neg = torch.cat([hist, fg_d], dim=0)
                    hist_len = cnt
                else:
                    neg = fg_d
                    hist_len = 0
                d_neg = 1.0 - fg_d @ neg.T
                rows = torch.arange(k, device=device)
                d_neg[rows, hist_len + rows] = float("inf")
                w_neg = F.softmax(-d_neg / tau, dim=-1)
                v_neg = w_neg @ neg - fg_d
                v = v_pos - v_neg
                target = (fg_d + v).detach()

                vp_norm = torch.linalg.vector_norm(v_pos, dim=-1)
                vn_norm = torch.linalg.vector_norm(v_neg, dim=-1)
                pos_h = -(w_pos * torch.log(w_pos.clamp_min(1e-12))).sum(dim=-1)
                neg_h = -(w_neg * torch.log(w_neg.clamp_min(1e-12))).sum(dim=-1)
                pos_eff = torch.exp(pos_h)
                neg_eff = torch.exp(neg_h)
                if k >= 2:
                    sim_self = fg_d @ fg_d.T
                    d_self = 1.0 - sim_self
                    ii = torch.triu_indices(k, k, offset=1, device=device)
                    d_same = float(d_self[ii[0], ii[1]].mean().item())
                else:
                    d_same = 0.0

            loss_vec = ((fg - target) ** 2).sum(dim=1)
            per_sample_losses.append(loss_vec)
            for i in range(k):
                sample_stats.append({
                    "l_g": float(loss_vec[i].item()),
                    "v_pos": float(vp_norm[i].item()),
                    "v_neg": float(vn_norm[i].item()),
                    "w_pos_eff": float(pos_eff[i].item()),
                    "w_neg_eff": float(neg_eff[i].item()),
                    "d_same": d_same,
                })
            group_stats.append({
                "group": g,
                "count": k,
                "l": float(loss_vec.mean().item()),
                "v_pos": float(vp_norm.mean().item()),
                "v_neg": float(vn_norm.mean().item()),
                "w_pos_eff": float(pos_eff.mean().item()),
                "w_neg_eff": float(neg_eff.mean().item()),
                "d_same": d_same,
            })
        loss = torch.cat(per_sample_losses).mean()
        return loss, sample_stats, group_stats

    def _pixel_loss(self, gen_img, real_img):
        gen_f = gen_img.float()
        real_f = real_img.float()
        loss = 0.0
        for pool_k, w in ((8, 0.5), (4, 0.5), (2, 1.0), (1, 2.0)):
            if pool_k > 1:
                g = F.avg_pool2d(gen_f, kernel_size=pool_k, stride=pool_k).flatten(1)
                r = F.avg_pool2d(real_f, kernel_size=pool_k, stride=pool_k).flatten(1)
            else:
                g, r = gen_f.flatten(1), real_f.flatten(1)
            loss = loss + w * (((g - r) ** 2).sum(dim=1).mean() / 1000.0)
        return loss / 4.0

    @staticmethod
    def _mean_stat(sample_stats, key):
        if not sample_stats:
            return 0.0
        return sum(s[key] for s in sample_stats) / len(sample_stats)

    def forward(self, gen_img, real_img, group_ids):
        f_cls, f_patch = self.extract_gen_features(gen_img)

        loss_cls, stats_cls, group_cls = self._branch_drift(
            f_cls, self.banks_cls, self.queues_cls, self.tau_cls, group_ids
        )
        loss_patch, stats_patch, group_patch = self._branch_drift(
            f_patch, self.banks_patch, self.queues_patch, self.tau_patch, group_ids
        )

        # 更新每 group 的负样本队列（两个分支一起更新，保证 count/ptr 一致）
        unique_groups = sorted(set(int(g) for g in group_ids.tolist()))
        for g in unique_groups:
            mask = group_ids == g
            self._enqueue(g, f_cls[mask].detach().float(), f_patch[mask].detach().float())

        loss_pixel = self._pixel_loss(gen_img, real_img)
        total_loss = (
            self.cls_weight * loss_cls
            + self.patch_weight * loss_patch
            + self.pixel_weight * loss_pixel
        )

        metrics = {
            "loss": float(total_loss.item()),
            "l_drift_cls": float(loss_cls.item()),
            "l_drift_patch": float(loss_patch.item()),
            "l_pixel": float(loss_pixel.item()),
            "v_pos_cls": self._mean_stat(stats_cls, "v_pos"),
            "v_neg_cls": self._mean_stat(stats_cls, "v_neg"),
            "v_ratio_cls": self._mean_stat(stats_cls, "v_pos") / max(self._mean_stat(stats_cls, "v_neg"), 1e-8),
            "w_pos_eff_cls": self._mean_stat(stats_cls, "w_pos_eff"),
            "w_neg_eff_cls": self._mean_stat(stats_cls, "w_neg_eff"),
            "d_same_cls": self._mean_stat(stats_cls, "d_same"),
            "v_pos_patch": self._mean_stat(stats_patch, "v_pos"),
            "v_neg_patch": self._mean_stat(stats_patch, "v_neg"),
            "v_ratio_patch": self._mean_stat(stats_patch, "v_pos") / max(self._mean_stat(stats_patch, "v_neg"), 1e-8),
            "w_pos_eff_patch": self._mean_stat(stats_patch, "w_pos_eff"),
            "w_neg_eff_patch": self._mean_stat(stats_patch, "w_neg_eff"),
            "d_same_patch": self._mean_stat(stats_patch, "d_same"),
        }
        # 合并每 group 统计
        gmap = {}
        for g in group_cls:
            gmap[g["group"]] = {"group": g["group"], "count": g["count"]}
            gmap[g["group"]].update({
                "l_cls": g["l"], "v_pos_cls": g["v_pos"], "v_neg_cls": g["v_neg"],
                "w_pos_eff_cls": g["w_pos_eff"], "w_neg_eff_cls": g["w_neg_eff"], "d_same_cls": g["d_same"],
            })
        for g in group_patch:
            rec = gmap.setdefault(g["group"], {"group": g["group"], "count": g["count"]})
            rec.update({
                "l_patch": g["l"], "v_pos_patch": g["v_pos"], "v_neg_patch": g["v_neg"],
                "w_pos_eff_patch": g["w_pos_eff"], "w_neg_eff_patch": g["w_neg_eff"], "d_same_patch": g["d_same"],
            })
        metrics["group_stats"] = [gmap[g] for g in sorted(gmap)]
        return total_loss, metrics
