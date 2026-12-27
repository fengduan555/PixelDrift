r"""
v5c 条件反称漂移损失（按原论文实现细节）：
  - 每个 prompt group 单独计算 drift field
  - 分支：DINOv2 CLS, DINOv2 patch8, pixel pool8, pixel pool4
  - 特征归一化 scale_input、归一化多温度核 R_list=(0.2, 0.05, 0.02)、
    symmetric affinity、drift normalization (force normalized per temperature)
  - 每个 group 维护生成特征队列（用于额外负样本）
  - 不使用直接像素 MSE
"""

import math
from pathlib import Path

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT_DIR = Path(__file__).resolve().parent.parent
DINO_MEAN = (0.485, 0.456, 0.406)
DINO_STD = (0.229, 0.224, 0.225)


class ConditionalDriftV5C(nn.Module):
    def __init__(
        self,
        vis_model_name: str = "vit_small_patch14_dinov2.lvd142m",
        vis_input_size: int = 140,
        patch_grid: int = 8,
        queue_size: int = 128,
        cls_weight: float = 1.0,
        patch_weight: float = 1.0,
        pool8_weight: float = 0.25,
        pool4_weight: float = 0.25,
        edge_weight: float = 0.0,
        clip_align_weight: float = 0.0,
        clip_dir: str = str(ROOT_DIR / "models/clip-vit-base-patch32"),
        R_list=(0.2, 0.05, 0.02),
    ):
        super().__init__()
        self.vis_input_size = vis_input_size
        self.patch_grid = patch_grid
        self.queue_size = queue_size
        self.cls_weight = cls_weight
        self.patch_weight = patch_weight
        self.pool8_weight = pool8_weight
        self.pool4_weight = pool4_weight
        self.edge_weight = edge_weight
        self.clip_align_weight = clip_align_weight
        self.R_list = tuple(R_list)
        kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]).view(1, 1, 3, 3)
        ky = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]]).view(1, 1, 3, 3)
        self.register_buffer("sobel_x", kx.repeat(3, 1, 1, 1))
        self.register_buffer("sobel_y", ky.repeat(3, 1, 1, 1))

        self.clip_model = None
        self.clip_tokenizer = None
        self.clip_text_feats = None
        if clip_align_weight > 0:
            from transformers import AutoTokenizer, CLIPModel
            self.clip_model = CLIPModel.from_pretrained(str(clip_dir)).eval()
            for p in self.clip_model.parameters():
                p.requires_grad_(False)
            self.clip_tokenizer = AutoTokenizer.from_pretrained(str(clip_dir))
            self.register_buffer("clip_mean", torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1))
            self.register_buffer("clip_std", torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1))

        self.vis_model = timm.create_model(
            vis_model_name, pretrained=True, num_classes=0, dynamic_img_size=True
        ).eval()
        for p in self.vis_model.parameters():
            p.requires_grad_(False)
        self.register_buffer("dino_mean", torch.tensor(DINO_MEAN).view(1, 3, 1, 1))
        self.register_buffer("dino_std", torch.tensor(DINO_STD).view(1, 3, 1, 1))

        self.num_groups = 0
        self.banks = None
        self.queues = None
        self.q_count = None
        self.q_ptr = None
        self.branch_names = ("cls", "patch8", "pool8", "pool4")

    @torch.no_grad()
    def set_group_banks(self, vis_cls, vis_patch, images_u8, group_indices):
        device = self.dino_mean.device
        cls = F.normalize(vis_cls.float(), dim=-1)
        patch = F.normalize(vis_patch.float(), dim=-1)
        images = images_u8.float() / 127.5 - 1.0  # [-1,1]
        pool8 = F.avg_pool2d(images, 8, 8).flatten(1)
        pool4 = F.avg_pool2d(images, 4, 4).flatten(1)

        self.num_groups = len(group_indices)
        self.banks = {k: [] for k in self.branch_names}
        for idx in group_indices:
            idx_t = torch.as_tensor(idx, dtype=torch.long)
            self.banks["cls"].append(cls[idx_t].to(device))
            self.banks["patch8"].append(patch[idx_t].to(device))
            self.banks["pool8"].append(pool8[idx_t].to(device))
            self.banks["pool4"].append(pool4[idx_t].to(device))

        self.queues = {
            k: [
                torch.zeros(self.queue_size, self.banks[k][0].shape[-1], device=device)
                for _ in range(self.num_groups)
            ]
            for k in self.branch_names
        }
        self.q_count = [0] * self.num_groups
        self.q_ptr = [0] * self.num_groups
        print(
            "v5c group banks ready | groups=%d | dims=%s"
            % (self.num_groups, {k: len(self.banks[k][0][0]) for k in self.branch_names})
        )

    def extract_gen_features(self, gen_img_m11):
        x = (gen_img_m11.float().clamp(-1.0, 1.0) + 1.0) * 0.5
        x = F.interpolate(x, size=(self.vis_input_size, self.vis_input_size), mode="nearest")
        x = (x - self.dino_mean) / self.dino_std
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            tokens = self.vis_model.forward_features(x)
            b = tokens.shape[0]
            grid = int(round((tokens.shape[1] - 1) ** 0.5))
            dim = tokens.shape[-1]
            cls = F.normalize(tokens[:, 0, :].float(), dim=-1)
            patches = tokens[:, 1:, :].reshape(b, grid, grid, dim).permute(0, 3, 1, 2).contiguous()
            patches = F.adaptive_avg_pool2d(patches, (self.patch_grid, self.patch_grid))
            patches = patches.flatten(2).transpose(1, 2).reshape(b, -1)
            patches = F.normalize(patches.float(), dim=-1)
        return {"cls": cls, "patch8": patches}

    def extract_gen_pixel_branches(self, gen_img_m11):
        x = gen_img_m11.float().clamp(-1.0, 1.0)
        return {
            "pool8": F.avg_pool2d(x, 8, 8).flatten(1),
            "pool4": F.avg_pool2d(x, 4, 4).flatten(1),
        }

    @torch.no_grad()
    def set_clip_texts(self, texts):
        if self.clip_model is None:
            return
        enc = self.clip_tokenizer(list(texts), padding=True, truncation=True, return_tensors="pt").to(
            self.clip_mean.device
        )
        f = self.clip_model.get_text_features(**enc)
        if hasattr(f, "pooler_output"):
            f = f.pooler_output
        self.clip_text_feats = F.normalize(f.float(), dim=-1)

    def extract_gen_clip(self, gen_img_m11):
        x = (gen_img_m11.float().clamp(-1.0, 1.0) + 1.0) * 0.5
        x = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)
        x = (x - self.clip_mean) / self.clip_std
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            f = self.clip_model.get_image_features(pixel_values=x)
            if hasattr(f, "pooler_output"):
                f = f.pooler_output
        return F.normalize(f.float(), dim=-1)

    @torch.no_grad()
    def _enqueue(self, g: int, branch_feats: dict):
        if self.queue_size <= 0:
            return
        ptr, cnt = self.q_ptr[g], self.q_count[g]
        b = next(iter(branch_feats.values())).shape[0]
        if b >= self.queue_size:
            for k in self.branch_names:
                self.queues[k][g].copy_(branch_feats[k][-self.queue_size :].detach().float())
            self.q_ptr[g] = 0
            self.q_count[g] = self.queue_size
            return
        idx = (torch.arange(b, device=self.dino_mean.device) + ptr) % self.queue_size
        for k in self.branch_names:
            self.queues[k][g][idx] = branch_feats[k].detach().float()
        self.q_ptr[g] = (ptr + b) % self.queue_size
        self.q_count[g] = min(self.queue_size, cnt + b)

    def _branch_loss(self, f_gen, branch: str, group_ids):
        D = f_gen.shape[-1]
        losses = []
        stats = {"v_pos": [], "v_neg": [], "w_pos_eff": [], "w_neg_eff": [], "d_same": [], "scale": []}
        group_stats = []
        for g in sorted(set(int(x) for x in group_ids.tolist())):
            mask = group_ids == g
            fg = f_gen[mask]
            K = fg.shape[0]
            with torch.no_grad():
                old = fg.detach().float()
                pos = self.banks[branch][g]
                cnt = self.q_count[g]
                neg = self.queues[branch][g][:cnt] if cnt > 0 else old.new_zeros((0, D))
                targets = torch.cat([old, neg, pos], dim=0)
                dist = torch.cdist(old, targets, p=2)
                scale = dist.mean().clamp_min(1e-3)
                scale_input = (scale / math.sqrt(D)).clamp_min(1e-3)
                old_s = old / scale_input
                targets_s = targets / scale_input
                dist_n = (dist / scale).clone()
                rows = torch.arange(K, device=old.device)
                dist_n[rows, rows] += 100.0

                split = K + cnt
                force_sum = torch.zeros_like(old_s)
                for R in self.R_list:
                    logits = -dist_n / R
                    aff_c = torch.softmax(logits, dim=-1)
                    aff_r = torch.softmax(logits, dim=-2)
                    aff = torch.sqrt((aff_c * aff_r).clamp_min(1e-6))
                    aff_neg = aff[:, :split]
                    aff_pos = aff[:, split:]
                    sum_pos = aff_pos.sum(dim=-1, keepdim=True)
                    sum_neg = aff_neg.sum(dim=-1, keepdim=True)
                    r_coeff = torch.cat([-aff_neg * sum_pos, aff_pos * sum_neg], dim=1)
                    force = r_coeff @ targets_s - r_coeff.sum(dim=-1, keepdim=True) * old_s
                    f_norm = (force ** 2).mean()
                    force_scale = torch.sqrt(f_norm.clamp_min(1e-8))
                    force_sum = force_sum + force / force_scale
                goal_s = old_s + force_sum

                # diagnostics (R_list[0])
                logits = -dist_n / self.R_list[0]
                w = torch.softmax(logits, dim=-1)
                w_neg = w[:, :split]
                w_pos = w[:, split:]
                w_neg_n = w_neg / w_neg.sum(dim=-1, keepdim=True).clamp_min(1e-12)
                w_pos_n = w_pos / w_pos.sum(dim=-1, keepdim=True).clamp_min(1e-12)
                eff_pos = torch.exp(-(w_pos_n * torch.log(w_pos_n.clamp_min(1e-12))).sum(-1)).mean()
                eff_neg = torch.exp(-(w_neg_n * torch.log(w_neg_n.clamp_min(1e-12))).sum(-1)).mean()
                v_pos = w_pos_n @ pos / scale_input - old_s
                v_neg = (w_neg_n @ torch.cat([old, neg], dim=0)) / scale_input - old_s
                vp = torch.linalg.vector_norm(v_pos, dim=-1).mean()
                vn = torch.linalg.vector_norm(v_neg, dim=-1).mean()
                if K >= 2:
                    fn = F.normalize(old, dim=-1)
                    dmat = 1.0 - fn @ fn.T
                    ii = torch.triu_indices(K, K, offset=1, device=old.device)
                    d_same = float(dmat[ii[0], ii[1]].mean().item())
                else:
                    d_same = 0.0

            gen_s = fg.float() / scale_input
            loss_g = ((gen_s - goal_s.detach()) ** 2).mean()
            losses.append(loss_g)
            rec = {
                "group": g, "count": K, "l": float(loss_g.item()),
                "v_pos": float(vp.item()), "v_neg": float(vn.item()),
                "w_pos_eff": float(eff_pos.item()), "w_neg_eff": float(eff_neg.item()),
                "d_same": d_same, "scale": float(scale_input.item()),
            }
            group_stats.append(rec)
            for k in ("v_pos", "v_neg", "w_pos_eff", "w_neg_eff", "d_same", "scale"):
                stats[k].append(rec[k])
        loss = torch.stack(losses).mean()
        agg = {k: sum(v) / max(1, len(v)) for k, v in stats.items()}
        return loss, agg, group_stats

    def _edge_loss(self, gen_img, real_img):
        g = gen_img.float()
        r = real_img.float()
        gx_g = F.conv2d(g, self.sobel_x, padding=1, groups=3)
        gy_g = F.conv2d(g, self.sobel_y, padding=1, groups=3)
        gx_r = F.conv2d(r, self.sobel_x, padding=1, groups=3)
        gy_r = F.conv2d(r, self.sobel_y, padding=1, groups=3)
        e_g = torch.sqrt(gx_g * gx_g + gy_g * gy_g + 1e-6)
        e_r = torch.sqrt(gx_r * gx_r + gy_r * gy_r + 1e-6)
        return F.mse_loss(e_g, e_r)

    def forward(self, gen_img, group_ids, real_img=None):
        vis = self.extract_gen_features(gen_img)
        pix = self.extract_gen_pixel_branches(gen_img)
        feats = {**vis, **pix}

        branch_losses, branch_stats, group_stats = {}, {}, {}
        for b in self.branch_names:
            lo, st, gs = self._branch_loss(feats[b], b, group_ids)
            branch_losses[b] = lo
            branch_stats[b] = st
            group_stats[b] = {r["group"]: r for r in gs}

        for g in sorted(set(int(x) for x in group_ids.tolist())):
            mask = group_ids == g
            self._enqueue(g, {b: feats[b][mask] for b in self.branch_names})

        loss_edge = gen_img.new_zeros(())
        if self.edge_weight > 0 and real_img is not None:
            loss_edge = self._edge_loss(gen_img, real_img)
        loss_clip_align = gen_img.new_zeros(())
        clip_sim_val = 0.0
        if (
            self.clip_align_weight > 0
            and self.clip_model is not None
            and self.clip_text_feats is not None
        ):
            f_img = self.extract_gen_clip(gen_img)
            t = self.clip_text_feats[group_ids]
            sim = (f_img * t).sum(dim=-1)
            loss_clip_align = (1.0 - sim).mean()
            clip_sim_val = float(sim.mean().item())
        total = (
            self.cls_weight * branch_losses["cls"]
            + self.patch_weight * branch_losses["patch8"]
            + self.pool8_weight * branch_losses["pool8"]
            + self.pool4_weight * branch_losses["pool4"]
            + self.edge_weight * loss_edge
            + self.clip_align_weight * loss_clip_align
        )
        metrics = {
            "loss": float(total.item()),
            "l_drift_cls": float(branch_losses["cls"].item()),
            "l_drift_patch8": float(branch_losses["patch8"].item()),
            "l_drift_pool8": float(branch_losses["pool8"].item()),
            "l_drift_pool4": float(branch_losses["pool4"].item()),
            "l_edge": float(loss_edge.item()),
            "l_clip_align": float(loss_clip_align.item()),
            "clip_sim": clip_sim_val,
        }
        for b in self.branch_names:
            st = branch_stats[b]
            key = {"cls": "cls", "patch8": "patch", "pool8": "pool8", "pool4": "pool4"}[b]
            metrics[f"v_pos_{key}"] = st["v_pos"]
            metrics[f"v_neg_{key}"] = st["v_neg"]
            metrics[f"v_ratio_{key}"] = st["v_pos"] / max(st["v_neg"], 1e-8)
            metrics[f"w_pos_eff_{key}"] = st["w_pos_eff"]
            metrics[f"w_neg_eff_{key}"] = st["w_neg_eff"]
            metrics[f"d_same_{key}"] = st["d_same"]
            metrics[f"scale_{key}"] = st["scale"]
        groups = {}
        for b in self.branch_names:
            for g, r in group_stats[b].items():
                groups.setdefault(g, {"group": g, "count": r["count"]})
                groups[g][f"l_{b}"] = r["l"]
                if b in ("cls", "patch8"):
                    groups[g][f"v_pos_{b}"] = r["v_pos"]
                    groups[g][f"v_neg_{b}"] = r["v_neg"]
                    groups[g][f"w_pos_eff_{b}"] = r["w_pos_eff"]
                    groups[g][f"w_neg_eff_{b}"] = r["w_neg_eff"]
                groups[g][f"d_same_{b}"] = r["d_same"]
        metrics["group_stats"] = [groups[g] for g in sorted(groups)]
        return total, metrics
