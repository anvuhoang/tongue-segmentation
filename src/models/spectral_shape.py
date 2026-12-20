"""Spectral Shape Prompting for SDGSAM2.

One principle ties the three SDGSAM2 components together:
  * image spectrum (low-frequency amplitude)  -> style, must be ignored
  * contour spectrum (Fourier series of the tongue's polar radius r(theta)) -> shape, must be predicted

The tongue contour is represented around a predicted center c as
    r(theta) = a0 + sum_{k=1..K} (alpha_k cos(k theta) + beta_k sin(k theta))
Low orders (k <= K_low) give location / size / global shape; high orders give boundary detail.

Roles:
  * ShapeHead (was AutoPromptHead): predicts c and the low-order coefficients. The SAM box prompt and
    dense mask prompt are both derived from this contour.
  * ContourRefiner (boundary role, contour space): reads features along rays around the coarse contour and
    predicts the high-order part of the spectrum.
  * BoundaryRefinementHead (boundary role, pixel space): refines SAM logits conditioned on the signed
    distance to the refined contour.
  * FFT amplitude mix (training): a style-perturbed view whose contour spectrum must match the clean view.

All geometry uses normalized image coordinates in [0, 1]; angles follow atan2(dy, dx) with y pointing down.
"""
import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.sdg_sam2 import (
    AutoPromptHead,
    BoundaryRefinementHead,
    _image_edge_map,
    fft_amplitude_mix,
)


# --------------------------------------------------------------------------------------
# Polar Fourier utilities (float32, no learnable parameters)
# --------------------------------------------------------------------------------------
def n_coeffs(k: int) -> int:
    """Length of a real coefficient vector [a0, alpha_1..alpha_K, beta_1..beta_K]."""
    return 1 + 2 * k


def angle_grid(n_angles: int, device, dtype=torch.float32) -> torch.Tensor:
    return torch.arange(n_angles, device=device, dtype=dtype) * (2.0 * math.pi / n_angles)


def fourier_basis(theta: torch.Tensor, k: int) -> torch.Tensor:
    """Basis [1, cos(1t)..cos(Kt), sin(1t)..sin(Kt)] -> shape theta.shape + (2K+1,)."""
    orders = torch.arange(1, k + 1, device=theta.device, dtype=theta.dtype)
    kt = theta.unsqueeze(-1) * orders
    ones = torch.ones_like(theta).unsqueeze(-1)
    return torch.cat([ones, torch.cos(kt), torch.sin(kt)], dim=-1)


def radius_to_coeffs(radius: torch.Tensor, k: int) -> torch.Tensor:
    """Project r sampled on a uniform angle grid [B, N] onto the first K orders -> [B, 2K+1]."""
    n = radius.shape[-1]
    if 2 * k >= n:
        raise ValueError(f"K={k} needs more than {2 * k} angles, got {n}")
    basis = fourier_basis(angle_grid(n, radius.device, radius.dtype), k)  # [N, 2K+1]
    coeffs = radius @ basis * (2.0 / n)
    coeffs[..., 0] = coeffs[..., 0] * 0.5  # a0 is the plain mean
    return coeffs


def coeffs_to_radius(coeffs: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
    """Evaluate r(theta). coeffs [B, 2K+1]; theta [N] or [B, ...] -> [B, ...]."""
    k = (coeffs.shape[-1] - 1) // 2
    basis = fourier_basis(theta, k)
    if theta.dim() == 1:
        return coeffs @ basis.t()
    flat = basis.reshape(basis.shape[0], -1, basis.shape[-1])  # [B, P, 2K+1]
    r = torch.einsum("bpc,bc->bp", flat, coeffs)
    return r.reshape(theta.shape)


def pad_coeffs(coeffs: torch.Tensor, k_target: int) -> torch.Tensor:
    """Zero-pad a K_low coefficient vector to K_target orders, keeping the [a0, alpha, beta] layout."""
    k = (coeffs.shape[-1] - 1) // 2
    if k == k_target:
        return coeffs
    if k > k_target:
        return truncate_coeffs(coeffs, k_target)
    pad = coeffs.new_zeros(coeffs.shape[0], k_target - k)
    a0, alpha, beta = coeffs[:, :1], coeffs[:, 1 : 1 + k], coeffs[:, 1 + k :]
    return torch.cat([a0, alpha, pad, beta, pad], dim=-1)


def truncate_coeffs(coeffs: torch.Tensor, k_target: int) -> torch.Tensor:
    k = (coeffs.shape[-1] - 1) // 2
    a0, alpha, beta = coeffs[:, :1], coeffs[:, 1 : 1 + k], coeffs[:, 1 + k :]
    return torch.cat([a0, alpha[:, :k_target], beta[:, :k_target]], dim=-1)


def ray_points(center: torch.Tensor, radius: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
    """center [B, 2] (x, y); radius [B, N, ...]; theta [N] -> points [B, N, ..., 2] in [0, 1] coords."""
    shape = [1, -1] + [1] * (radius.dim() - 2)
    cos = torch.cos(theta).view(*shape)
    sin = torch.sin(theta).view(*shape)
    cx = center[:, 0].view(-1, *([1] * (radius.dim() - 1)))
    cy = center[:, 1].view(-1, *([1] * (radius.dim() - 1)))
    return torch.stack([cx + radius * cos, cy + radius * sin], dim=-1)


def sample_at(maps: torch.Tensor, points01: torch.Tensor) -> torch.Tensor:
    """Bilinear sample maps [B, C, H, W] at points [B, ..., 2] in [0, 1] -> [B, C, ...]."""
    b = maps.shape[0]
    spatial = points01.shape[1:-1]
    grid = (points01.reshape(b, -1, 1, 2) * 2.0 - 1.0).to(maps.dtype)
    out = F.grid_sample(maps, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    return out.reshape(b, maps.shape[1], *spatial)


@torch.no_grad()
def mask_centroid(masks: torch.Tensor) -> torch.Tensor:
    """masks [B, 1, H, W] -> centroid [B, 2] in [0, 1]; image center for empty masks."""
    b, _, h, w = masks.shape
    m = (masks[:, 0] > 0.5).float()
    ys = (torch.arange(h, device=masks.device, dtype=torch.float32) + 0.5) / h
    xs = (torch.arange(w, device=masks.device, dtype=torch.float32) + 0.5) / w
    area = m.sum(dim=(-2, -1))
    cx = (m.sum(dim=1) * xs).sum(dim=-1) / area.clamp(min=1.0)
    cy = (m.sum(dim=2) * ys).sum(dim=-1) / area.clamp(min=1.0)
    empty = area < 1
    cx = torch.where(empty, torch.full_like(cx, 0.5), cx)
    cy = torch.where(empty, torch.full_like(cy, 0.5), cy)
    return torch.stack([cx, cy], dim=-1)


@torch.no_grad()
def mask_polar_radius(
    masks: torch.Tensor,
    centers: torch.Tensor,
    n_angles: int,
    n_steps: int = 256,
    max_radius: float = 1.0,
    work_size: int = 256,
) -> torch.Tensor:
    """Outermost foreground radius along each ray from `centers` -> [B, N] (0 where a ray hits nothing)."""
    m = masks.float()
    if m.shape[-1] != work_size or m.shape[-2] != work_size:
        m = F.adaptive_avg_pool2d(m, (work_size, work_size))
    m = (m > 0.5).float()
    theta = angle_grid(n_angles, masks.device)
    steps = torch.linspace(0.0, max_radius, n_steps, device=masks.device)
    radii = steps.view(1, 1, -1).expand(m.shape[0], n_angles, n_steps)
    pts = ray_points(centers.float(), radii, theta)  # [B, N, S, 2]
    inside = sample_at(m, pts)[:, 0] > 0.5  # [B, N, S]
    idx = torch.arange(n_steps, device=masks.device).view(1, 1, -1)
    last = torch.where(inside, idx, torch.full_like(idx, -1)).amax(dim=-1)  # [B, N]
    return torch.where(last >= 0, steps[last.clamp(min=0)], torch.zeros_like(last, dtype=steps.dtype))


def polar_signed_distance(center: torch.Tensor, coeffs: torch.Tensor, size: int) -> torch.Tensor:
    """r(phi) - rho on a size x size pixel grid -> [B, 1, size, size] (positive inside the contour)."""
    coords = (torch.arange(size, device=center.device, dtype=torch.float32) + 0.5) / size
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    dx = xx.unsqueeze(0) - center[:, 0].view(-1, 1, 1)
    dy = yy.unsqueeze(0) - center[:, 1].view(-1, 1, 1)
    rho = torch.sqrt(dx * dx + dy * dy + 1e-12)
    phi = torch.atan2(dy, dx)
    r = coeffs_to_radius(coeffs, phi).clamp(min=0.0)
    return (r - rho).unsqueeze(1)


def contour_box(center: torch.Tensor, coeffs: torch.Tensor, n_angles: int = 128) -> torch.Tensor:
    """Tight [x1, y1, x2, y2] box (normalized) around the contour."""
    theta = angle_grid(n_angles, center.device)
    r = coeffs_to_radius(coeffs, theta).clamp(min=0.0)
    pts = ray_points(center, r, theta).clamp(0.0, 1.0)  # [B, N, 2]
    return torch.cat([pts.amin(dim=1), pts.amax(dim=1)], dim=-1)


def soft_dice_loss(probs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    inter = (probs * targets).sum(dim=(1, 2, 3))
    denom = probs.sum(dim=(1, 2, 3)) + targets.sum(dim=(1, 2, 3))
    return (1.0 - (2.0 * inter + 1.0) / (denom + 1.0)).mean()


# --------------------------------------------------------------------------------------
# Learnable parts
# --------------------------------------------------------------------------------------
class ShapeHead(nn.Module):
    """Predicts the contour center and low-order contour spectrum from the SAM2 image embedding."""

    def __init__(self, in_channels: int = 256, k_low: int = 4) -> None:
        super().__init__()
        self.k_low = k_low
        self.coarse_conv = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 1, kernel_size=1),
        )
        self.mlp = nn.Sequential(
            nn.Linear(in_channels, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 2 + n_coeffs(k_low)),
        )
        # Start from a centered small disc so the first prompts are sane.
        last = self.mlp[-1]
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)
        with torch.no_grad():
            last.bias[2] = math.log(math.exp(0.25) - 1.0)  # softplus^-1(0.25)

    def forward(self, image_embed: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        coarse_logits = self.coarse_conv(image_embed)
        attn = torch.sigmoid(coarse_logits)
        attn = attn / (attn.sum(dim=(-2, -1), keepdim=True) + 1e-6)
        pooled = (image_embed * attn).sum(dim=(-2, -1))
        raw = self.mlp(pooled).float()
        center = torch.sigmoid(raw[:, :2])
        a0 = F.softplus(raw[:, 2:3])
        coeffs = torch.cat([a0, raw[:, 3:]], dim=-1)
        return coarse_logits, center, coeffs


class ContourRefiner(nn.Module):
    """Reads features on rays across the coarse contour and predicts the full-order spectrum.

    Per angle it samples [high-res feature, image edges, SAM probability] at radial offsets around the
    coarse contour, runs a circular 1D conv over angles, predicts a radial correction, and projects the
    corrected radius onto the first K orders.
    """

    def __init__(
        self,
        feat_channels: int = 32,
        n_angles: int = 64,
        k: int = 16,
        n_offsets: int = 9,
        max_offset: float = 0.08,
        hidden: int = 64,
    ) -> None:
        super().__init__()
        self.n_angles = n_angles
        self.k = k
        self.max_offset = max_offset
        self.register_buffer("offsets", torch.linspace(-max_offset, max_offset, n_offsets), persistent=False)
        in_ch = (feat_channels + 2) * n_offsets
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, hidden, kernel_size=5, padding=2, padding_mode="circular", bias=False),
            nn.BatchNorm1d(hidden),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, hidden, kernel_size=5, padding=2, padding_mode="circular", bias=False),
            nn.BatchNorm1d(hidden),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, 1, kernel_size=1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(
        self,
        center: torch.Tensor,
        coeffs_low: torch.Tensor,
        high_res_feat: torch.Tensor,
        edge_map: torch.Tensor,
        sam_logits: torch.Tensor,
    ) -> torch.Tensor:
        theta = angle_grid(self.n_angles, center.device)
        r_low = coeffs_to_radius(coeffs_low, theta).clamp(min=0.0).detach()  # [B, N]
        radii = (r_low.unsqueeze(-1) + self.offsets.view(1, 1, -1)).clamp(min=0.0)  # [B, N, D]
        pts = ray_points(center.detach(), radii, theta)  # [B, N, D, 2]

        hw = high_res_feat.shape[-2:]
        maps = torch.cat(
            [
                high_res_feat.float(),
                F.interpolate(edge_map.float(), size=hw, mode="bilinear", align_corners=False),
                torch.sigmoid(F.interpolate(sam_logits.float(), size=hw, mode="bilinear", align_corners=False)),
            ],
            dim=1,
        )
        feats = sample_at(maps, pts)  # [B, C, N, D]
        b, c, n, d = feats.shape
        feats = feats.permute(0, 1, 3, 2).reshape(b, c * d, n)
        delta = torch.tanh(self.net(feats)[:, 0].float()) * self.max_offset  # [B, N]
        r_full = (r_low + delta).clamp(min=0.0)
        coeffs_full = radius_to_coeffs(r_full, self.k)
        # Keep the low orders trainable end-to-end from the shape head (residual in spectrum space).
        return coeffs_full + pad_coeffs(coeffs_low - coeffs_low.detach(), self.k)


class SpectralSDGSAM2(nn.Module):
    """SDGSAM2 with Spectral Shape Prompting (one shared contour spectrum across all components)."""

    def __init__(
        self,
        sam2_model: nn.Module,
        use_freq: bool = True,
        use_boundary: bool = True,
        dual_view: bool = True,
        use_mask_prompt: bool = True,
        use_contour_refine: bool = True,
        k: int = 16,
        k_low: int = 4,
        n_angles: int = 64,
        mask_prompt_tau: float = 2.0 / 256.0,
    ) -> None:
        super().__init__()
        if k_low > k:
            raise ValueError("k_low must be <= k")
        self.sam2 = sam2_model
        self.use_freq = use_freq
        self.dual_view = dual_view and use_freq
        self.use_mask_prompt = use_mask_prompt
        self.k = k
        self.k_low = k_low
        self.n_angles = n_angles
        self.mask_prompt_tau = mask_prompt_tau

        embed_dim = getattr(sam2_model.sam_mask_decoder, "transformer_dim", 256)
        self.shape_head = ShapeHead(in_channels=embed_dim, k_low=k_low)
        self.contour_refiner = (
            ContourRefiner(feat_channels=32, n_angles=n_angles, k=k) if use_contour_refine else None
        )
        self.boundary_head = (
            BoundaryRefinementHead(high_res_channels=32, extra_channels=1) if use_boundary else None
        )

    def _encode(self, x: torch.Tensor):
        b = x.shape[0]
        mean = torch.tensor([0.485, 0.456, 0.406], device=x.device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=x.device).view(1, 3, 1, 1)
        backbone_out = self.sam2.forward_image((x - mean) / std)
        _, vision_feats, _, feat_sizes = self.sam2._prepare_backbone_features(backbone_out)
        if self.sam2.directly_add_no_mem_embed:
            vision_feats[-1] = vision_feats[-1] + self.sam2.no_mem_embed
        feats = [
            feat.permute(1, 2, 0).view(b, -1, *feat_size)
            for feat, feat_size in zip(vision_feats[::-1], feat_sizes[::-1])
        ][::-1]
        return feats[-1], feats[:-1]

    def forward(self, images: torch.Tensor) -> Dict[str, torch.Tensor]:
        b, _, h, w = images.shape
        n_views = 1
        if self.training and self.use_freq:
            # derange=True: every image gets another image's style (no silent identity pairs).
            if self.dual_view:
                images = torch.cat([images, fft_amplitude_mix(images, derange=True)], dim=0)
                n_views = 2
            else:
                images = fft_amplitude_mix(images, derange=True)
        bb = images.shape[0]

        image_embed, high_res_feats = self._encode(images)
        coarse_logits, center, coeffs_low = self.shape_head(image_embed)

        with torch.amp.autocast("cuda", enabled=False):
            boxes_norm = contour_box(center, coeffs_low)
            boxes_px = boxes_norm * torch.tensor([w, h, w, h], device=images.device, dtype=boxes_norm.dtype)
            mask_prompt = None
            if self.use_mask_prompt:
                size = self.sam2.sam_prompt_encoder.mask_input_size
                sdf_low = polar_signed_distance(center, coeffs_low, size[0])
                p = torch.sigmoid(sdf_low / self.mask_prompt_tau).clamp(1e-4, 1.0 - 1e-4)
                mask_prompt = torch.logit(p).detach()

        logits_list = []
        dense_pe = self.sam2.sam_prompt_encoder.get_dense_pe()
        for i in range(bb):
            sparse_emb, dense_emb = self.sam2.sam_prompt_encoder(
                points=None,
                boxes=boxes_px[i : i + 1].unsqueeze(1).detach(),
                masks=None if mask_prompt is None else mask_prompt[i : i + 1],
            )
            low_res_masks, _, _, _ = self.sam2.sam_mask_decoder(
                image_embeddings=image_embed[i : i + 1],
                image_pe=dense_pe,
                sparse_prompt_embeddings=sparse_emb,
                dense_prompt_embeddings=dense_emb,
                multimask_output=False,
                repeat_image=False,
                high_res_features=[f[i : i + 1] for f in high_res_feats],
            )
            logits_list.append(F.interpolate(low_res_masks, size=(h, w), mode="bilinear", align_corners=False))
        logits = torch.cat(logits_list, dim=0)

        edge_map = _image_edge_map(images)
        with torch.amp.autocast("cuda", enabled=False):
            if self.contour_refiner is not None:
                coeffs_full = self.contour_refiner(center, coeffs_low, high_res_feats[0], edge_map, logits)
            else:
                coeffs_full = pad_coeffs(coeffs_low, self.k)
            feat_hw = high_res_feats[0].shape[-1]
            sdf_full = polar_signed_distance(center, coeffs_full, feat_hw)
            sdf_low_feat = polar_signed_distance(center, coeffs_low, feat_hw)

        if self.boundary_head is not None:
            # Scale the signed distance to roughly unit range for the conv head.
            logits = self.boundary_head(logits, high_res_feats[0], edge_map, extra=sdf_full.detach() * 10.0)

        tau = 1.0 / feat_hw  # ~1 px soft edge; a perfect contour then has a near-zero soft-Dice floor
        return {
            "logits": logits,
            "coarse_logits": F.interpolate(coarse_logits, size=(h, w), mode="bilinear", align_corners=False),
            "pred_boxes_norm": boxes_norm,
            "center": center,
            "coeffs_low": coeffs_low,
            "coeffs_full": coeffs_full,
            "shape_low_probs": torch.sigmoid(sdf_low_feat / tau),
            "shape_full_probs": torch.sigmoid(sdf_full / tau),
            "n_views": torch.tensor(n_views),
            "batch_size": torch.tensor(b),
        }


def spectral_losses(
    out: Dict[str, torch.Tensor],
    targets: torch.Tensor,
    gt_boxes_norm: torch.Tensor,
    n_angles: int,
    k: int,
    k_low: int,
    coef_weight: float = 5.0,
    region_weight: float = 1.0,
    box_weight: float = 2.0,
    cons_weight: float = 1.0,
    measure_at_gt_center: bool = False,
) -> Dict[str, torch.Tensor]:
    """Shape-space losses. `targets` / `gt_boxes_norm` must already be repeated to all views.

    measure_at_gt_center=False (original Spectral path): the GT spectrum is measured around the predicted
    center, so the target moves with the prediction. True (aux path): it is measured around the GT mask
    centroid, a fixed target; the center itself is supervised by l_center.
    """
    center = out["center"]
    coeffs_low = out["coeffs_low"]
    coeffs_full = out["coeffs_full"]

    with torch.no_grad():
        gt_center = mask_centroid(targets)
        ref_center = gt_center if measure_at_gt_center else center.detach()
        gt_r = mask_polar_radius(targets, ref_center, n_angles)
        gt_full = radius_to_coeffs(gt_r, k)
        gt_low = truncate_coeffs(gt_full, k_low)
        size = out["shape_full_probs"].shape[-1]
        tgt_small = (F.adaptive_avg_pool2d(targets.float(), (size, size)) > 0.5).float()

    l_center = F.l1_loss(center, gt_center)
    l_coef = F.l1_loss(coeffs_low, gt_low) + F.l1_loss(coeffs_full, gt_full)
    l_region = soft_dice_loss(out["shape_low_probs"], tgt_small) + soft_dice_loss(
        out["shape_full_probs"], tgt_small
    )
    l_box = F.smooth_l1_loss(out["pred_boxes_norm"], gt_boxes_norm)

    total = coef_weight * (l_center + l_coef) + region_weight * l_region + box_weight * l_box
    l_cons = center.new_tensor(0.0)
    n_views = int(out["n_views"])
    if n_views == 2 and cons_weight > 0:
        b = int(out["batch_size"])
        # Clean view is the teacher: the style-perturbed view must reproduce its contour spectrum.
        l_cons = F.l1_loss(center[b:], center[:b].detach()) + F.l1_loss(
            coeffs_full[b:], coeffs_full[:b].detach()
        )
        total = total + cons_weight * coef_weight * l_cons

    return {
        "total": total,
        "center": l_center.detach(),
        "coef": l_coef.detach(),
        "region": l_region.detach(),
        "box": l_box.detach(),
        "cons": l_cons.detach(),
    }


# --------------------------------------------------------------------------------------
# Version B: contour spectrum as an auxiliary signal on top of the unchanged SDGSAM2 path
# --------------------------------------------------------------------------------------
class ContourHead(nn.Module):
    """Predicts contour center + full-order spectrum from the SAM2 image embedding.

    Stronger than ShapeHead: a small conv trunk at 32x32, pooled two ways (tongue-attended with the
    AutoPromptHead coarse prior, and global average) before the MLP.
    """

    def __init__(self, in_channels: int = 256, k: int = 16, hidden: int = 128) -> None:
        super().__init__()
        self.k = k
        self.trunk = nn.Sequential(
            nn.Conv2d(in_channels, hidden, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(hidden),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, hidden, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(hidden),
            nn.ReLU(inplace=True),
        )
        self.mlp = nn.Sequential(
            nn.Linear(2 * hidden, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, 2 + n_coeffs(k)),
        )
        last = self.mlp[-1]
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)
        with torch.no_grad():
            last.bias[2] = math.log(math.exp(0.25) - 1.0)  # start as a centered disc of radius 0.25

    def forward(self, image_embed: torch.Tensor, coarse_logits: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        f = self.trunk(image_embed)
        attn = torch.sigmoid(F.interpolate(coarse_logits.detach().float(), size=f.shape[-2:], mode="bilinear",
                                           align_corners=False)).to(f.dtype)
        attn = attn / (attn.sum(dim=(-2, -1), keepdim=True) + 1e-6)
        pooled = torch.cat([(f * attn).sum(dim=(-2, -1)), f.mean(dim=(-2, -1))], dim=1)
        raw = self.mlp(pooled).float()
        center = torch.sigmoid(raw[:, :2])
        coeffs = torch.cat([F.softplus(raw[:, 2:3]), raw[:, 3:]], dim=-1)
        return center, coeffs


class SpectralAuxSDGSAM2(nn.Module):
    """Version B: SDGSAM2 with the contour spectrum as an auxiliary, never as the SAM prompt.

    * SAM prompt = AutoPromptHead box, exactly as in SDGSAM2 (no mask prompt).
    * ContourHead predicts the contour spectrum; its signed distance map conditions the boundary head
      (not detached, so the segmentation loss also trains the contour head). The SDF input channel of the
      boundary head is zero-initialised, so training starts from the SDGSAM2 function.
    * dual_view=True: clean + FFT-style view, contour-spectrum consistency (clean view is the teacher).
      dual_view=False: single FFT view, the same augmentation as SDGSAM2.
    """

    def __init__(
        self,
        sam2_model: nn.Module,
        use_freq: bool = True,
        use_boundary: bool = True,
        dual_view: bool = True,
        k: int = 16,
        k_low: int = 4,
        sdf_scale: float = 10.0,
    ) -> None:
        super().__init__()
        if k_low > k:
            raise ValueError("k_low must be <= k")
        self.sam2 = sam2_model
        self.use_freq = use_freq
        self.dual_view = dual_view and use_freq
        self.k = k
        self.k_low = k_low
        self.sdf_scale = sdf_scale

        embed_dim = getattr(sam2_model.sam_mask_decoder, "transformer_dim", 256)
        self.auto_prompt = AutoPromptHead(in_channels=embed_dim)
        self.contour_head = ContourHead(in_channels=embed_dim, k=k)
        self.boundary_head = None
        if use_boundary:
            self.boundary_head = BoundaryRefinementHead(high_res_channels=32, extra_channels=1)
            with torch.no_grad():
                self.boundary_head.net[0].weight[:, -1:].zero_()  # SDF channel starts unused

    _encode = SpectralSDGSAM2._encode

    def forward(self, images: torch.Tensor) -> Dict[str, torch.Tensor]:
        b, _, h, w = images.shape
        n_views = 1
        if self.training and self.use_freq:
            if self.dual_view:
                images = torch.cat([images, fft_amplitude_mix(images, derange=True)], dim=0)
                n_views = 2
            else:
                images = fft_amplitude_mix(images)  # identical to SDGSAM2
        bb = images.shape[0]

        image_embed, high_res_feats = self._encode(images)
        coarse_logits, boxes_norm = self.auto_prompt(image_embed)
        boxes_px = boxes_norm.clone()
        boxes_px[:, [0, 2]] *= float(w)
        boxes_px[:, [1, 3]] *= float(h)

        logits_list = []
        dense_pe = self.sam2.sam_prompt_encoder.get_dense_pe()
        for i in range(bb):
            sparse_emb, dense_emb = self.sam2.sam_prompt_encoder(
                points=None, boxes=boxes_px[i : i + 1].unsqueeze(1).detach(), masks=None
            )
            low_res_masks, _, _, _ = self.sam2.sam_mask_decoder(
                image_embeddings=image_embed[i : i + 1],
                image_pe=dense_pe,
                sparse_prompt_embeddings=sparse_emb,
                dense_prompt_embeddings=dense_emb,
                multimask_output=False,
                repeat_image=False,
                high_res_features=[f[i : i + 1] for f in high_res_feats],
            )
            logits_list.append(F.interpolate(low_res_masks, size=(h, w), mode="bilinear", align_corners=False))
        logits = torch.cat(logits_list, dim=0)

        center, coeffs = self.contour_head(image_embed, coarse_logits)
        feat_hw = high_res_feats[0].shape[-1]
        with torch.amp.autocast("cuda", enabled=False):
            coeffs_low = truncate_coeffs(coeffs, self.k_low)
            sdf_full = polar_signed_distance(center, coeffs, feat_hw)
            sdf_low = polar_signed_distance(center, coeffs_low, feat_hw)

        if self.boundary_head is not None:
            edge_map = _image_edge_map(images)
            logits = self.boundary_head(logits, high_res_feats[0], edge_map, extra=sdf_full * self.sdf_scale)

        tau = 1.0 / feat_hw
        return {
            "logits": logits,
            "coarse_logits": F.interpolate(coarse_logits, size=(h, w), mode="bilinear", align_corners=False),
            "pred_boxes_norm": boxes_norm,
            "center": center,
            "coeffs_low": coeffs_low,
            "coeffs_full": coeffs,
            "shape_low_probs": torch.sigmoid(sdf_low / tau),
            "shape_full_probs": torch.sigmoid(sdf_full / tau),
            "n_views": torch.tensor(n_views),
            "batch_size": torch.tensor(b),
        }
