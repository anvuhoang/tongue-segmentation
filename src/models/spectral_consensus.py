"""Spectral Shape Consensus (version C).

Two spectra, one rule: changing the low-frequency amplitude of the IMAGE spectrum (style) must not change the
low-order CONTOUR spectrum (shape) of the predicted mask.

Unlike the earlier spectral variants, no head predicts the contour. The contour spectrum is MEASURED from the
SAM2 mask itself with a differentiable polar integral, so it adds no new source of error.

Pipeline (per image):
  1. Pass 1 (= SDGSAM2): AutoPromptHead box -> SAM2 -> p1.
  2. Measure the contour spectrum of p1 in V style views of the image (FFT low-frequency amplitude swapped
     with source-domain amplitudes kept in a small bank).
  3. Consensus = per-coefficient median over views; dispersion over views = shape uncertainty.
  4. Pass 2: box + consensus low-order contour as a dense mask prompt -> SAM2 -> p2;
     boundary head refines p2, conditioned on the signed distance to the consensus full-order contour.

Training uses two views (clean + FFT-deranged). Pass-2 prompts are built from the detached consensus of the
model's own pass-1 masks plus random corruption, so pass 2 learns to correct an imperfect prompt instead of
copying it.
"""
import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.sdg_sam2 import AutoPromptHead, BoundaryRefinementHead, _image_edge_map, fft_amplitude_mix
from src.models.spectral_shape import (
    SpectralSDGSAM2,
    angle_grid,
    coeffs_to_radius,
    polar_signed_distance,
    radius_to_coeffs,
    ray_points,
    sample_at,
    truncate_coeffs,
)


# --------------------------------------------------------------------------------------
# Differentiable contour-spectrum measurement
# --------------------------------------------------------------------------------------
def soft_centroid(probs: torch.Tensor) -> torch.Tensor:
    """probs [B, 1, H, W] -> [B, 2] (x, y) in [0, 1]; image center if the mask is empty."""
    b, _, h, w = probs.shape
    p = probs[:, 0].float()
    ys = (torch.arange(h, device=probs.device, dtype=torch.float32) + 0.5) / h
    xs = (torch.arange(w, device=probs.device, dtype=torch.float32) + 0.5) / w
    area = p.sum(dim=(-2, -1))
    cx = (p.sum(dim=1) * xs).sum(dim=-1) / area.clamp(min=1e-3)
    cy = (p.sum(dim=2) * ys).sum(dim=-1) / area.clamp(min=1e-3)
    empty = area < 1.0
    cx = torch.where(empty, torch.full_like(cx, 0.5), cx)
    cy = torch.where(empty, torch.full_like(cy, 0.5), cy)
    return torch.stack([cx, cy], dim=-1)


def soft_polar_radius(
    probs: torch.Tensor, center: torch.Tensor, n_angles: int, n_steps: int = 128, max_radius: float = 0.75
) -> torch.Tensor:
    """r(theta) = integral of p along the ray from `center` -> [B, N]. Exact radius for a binary star-shaped mask."""
    theta = angle_grid(n_angles, probs.device)
    steps = (torch.arange(n_steps, device=probs.device, dtype=torch.float32) + 0.5) * (max_radius / n_steps)
    radii = steps.view(1, 1, -1).expand(probs.shape[0], n_angles, n_steps)
    pts = ray_points(center.float(), radii, theta)  # [B, N, S, 2]
    vals = sample_at(probs.float(), pts)[:, 0]  # [B, N, S]
    return vals.sum(dim=-1) * (max_radius / n_steps)


def measure_spectrum(probs: torch.Tensor, n_angles: int, k: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """probs [B, 1, H, W] -> (center [B, 2], coeffs [B, 2K+1]). Differentiable w.r.t. probs."""
    center = soft_centroid(probs)
    return center, radius_to_coeffs(soft_polar_radius(probs, center, n_angles), k)


def order_weights(k: int, k_low: int, high_weight: float, device) -> torch.Tensor:
    """Per-coefficient weights for [a0, alpha_1..K, beta_1..K]: 1 up to k_low, `high_weight` above."""
    per_order = torch.ones(k, device=device)
    per_order[k_low:] = high_weight
    return torch.cat([torch.ones(1, device=device), per_order, per_order])


# --------------------------------------------------------------------------------------
# Style views from a bank of source low-frequency amplitudes
# --------------------------------------------------------------------------------------
def _low_window(h: int, w: int, low_freq_ratio: float) -> Tuple[int, int, int, int]:
    cy, cx = h // 2, w // 2
    rh = max(1, int(h * low_freq_ratio * 0.5))
    rw = max(1, int(w * low_freq_ratio * 0.5))
    return cy - rh, cy + rh, cx - rw, cx + rw


def low_freq_amplitude(images: torch.Tensor, low_freq_ratio: float) -> torch.Tensor:
    """images [B, 3, H, W] -> centered low-frequency amplitude window [B, 3, 2rh, 2rw]."""
    y0, y1, x0, x1 = _low_window(images.shape[-2], images.shape[-1], low_freq_ratio)
    spec = torch.fft.fftshift(torch.fft.fft2(images.float(), dim=(-2, -1)), dim=(-2, -1))
    return spec.abs()[..., y0:y1, x0:x1]


def swap_low_amplitude(images: torch.Tensor, ref_amp: torch.Tensor, lam: float, low_freq_ratio: float) -> torch.Tensor:
    """Mix the low-frequency amplitude of every image with `ref_amp` [3, h, w] (phase kept)."""
    y0, y1, x0, x1 = _low_window(images.shape[-2], images.shape[-1], low_freq_ratio)
    spec = torch.fft.fftshift(torch.fft.fft2(images.float(), dim=(-2, -1)), dim=(-2, -1))
    amp, phase = spec.abs(), spec.angle()
    amp = amp.clone()
    amp[..., y0:y1, x0:x1] = (1.0 - lam) * amp[..., y0:y1, x0:x1] + lam * ref_amp.unsqueeze(0)
    out = torch.fft.ifft2(torch.fft.ifftshift(torch.polar(amp, phase), dim=(-2, -1)), dim=(-2, -1)).real
    return out.clamp(0.0, 1.0).to(images.dtype)


# --------------------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------------------
class ConsensusSDGSAM2(nn.Module):
    def __init__(
        self,
        sam2_model: nn.Module,
        use_freq: bool = True,
        use_boundary: bool = True,
        dual_view: bool = True,
        k: int = 16,
        k_low: int = 4,
        n_angles: int = 64,
        img_size: int = 1024,
        low_freq_ratio: float = 0.15,
        bank_size: int = 32,
        test_views: int = 8,
        test_lam: float = 0.35,
        prompt_noise: Tuple[float, float, float] = (0.03, 0.10, 0.02),
        prompt_drop: float = 0.1,
        mask_prompt_tau: float = 2.0 / 256.0,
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
        self.n_angles = n_angles
        self.low_freq_ratio = low_freq_ratio
        self.test_views = test_views
        self.test_lam = test_lam
        self.prompt_noise = prompt_noise
        self.prompt_drop = prompt_drop
        self.mask_prompt_tau = mask_prompt_tau
        self.sdf_scale = sdf_scale

        embed_dim = getattr(sam2_model.sam_mask_decoder, "transformer_dim", 256)
        self.auto_prompt = AutoPromptHead(in_channels=embed_dim)
        self.boundary_head = None
        if use_boundary:
            self.boundary_head = BoundaryRefinementHead(high_res_channels=32, extra_channels=1)
            with torch.no_grad():
                self.boundary_head.net[0].weight[:, -1:].zero_()  # SDF channel starts unused

        y0, y1, x0, x1 = _low_window(img_size, img_size, low_freq_ratio)
        # Source-domain style bank, filled from clean training images; saved with the checkpoint so test-time
        # views need no training data.
        self.register_buffer("amp_bank", torch.zeros(bank_size, 3, y1 - y0, x1 - x0))
        self.register_buffer("bank_count", torch.zeros((), dtype=torch.long))

    _encode = SpectralSDGSAM2._encode

    # ---------------------------------------------------------------- pieces
    @torch.no_grad()
    def _update_bank(self, images: torch.Tensor) -> None:
        amp = low_freq_amplitude(images, self.low_freq_ratio)
        n = self.amp_bank.shape[0]
        for a in amp:
            self.amp_bank[int(self.bank_count) % n] = a
            self.bank_count += 1

    def _boxes_px(self, boxes_norm: torch.Tensor, h: int, w: int) -> torch.Tensor:
        boxes_px = boxes_norm.clone()
        boxes_px[:, [0, 2]] *= float(w)
        boxes_px[:, [1, 3]] *= float(h)
        return boxes_px.detach()

    def _decode(self, image_embed, high_res_feats, boxes_px, mask_prompt=None, keep=None) -> torch.Tensor:
        """Run the SAM2 prompt encoder + mask decoder per image -> low-res logits [B, 1, 256, 256]."""
        out = []
        dense_pe = self.sam2.sam_prompt_encoder.get_dense_pe()
        for i in range(image_embed.shape[0]):
            use_mask = mask_prompt is not None and (keep is None or bool(keep[i]))
            sparse_emb, dense_emb = self.sam2.sam_prompt_encoder(
                points=None,
                boxes=boxes_px[i : i + 1].unsqueeze(1),
                masks=mask_prompt[i : i + 1] if use_mask else None,
            )
            low_res, _, _, _ = self.sam2.sam_mask_decoder(
                image_embeddings=image_embed[i : i + 1],
                image_pe=dense_pe,
                sparse_prompt_embeddings=sparse_emb,
                dense_prompt_embeddings=dense_emb,
                multimask_output=False,
                repeat_image=False,
                high_res_features=[f[i : i + 1] for f in high_res_feats],
            )
            out.append(low_res)
        return torch.cat(out, dim=0)

    def _pass1(self, x: torch.Tensor):
        h, w = x.shape[-2:]
        image_embed, high_res_feats = self._encode(x)
        coarse_logits, boxes_norm = self.auto_prompt(image_embed)
        low1 = self._decode(image_embed, high_res_feats, self._boxes_px(boxes_norm, h, w))
        return image_embed, high_res_feats, coarse_logits, boxes_norm, low1

    def _measure(self, low_logits: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        with torch.amp.autocast("cuda", enabled=False):
            return measure_spectrum(torch.sigmoid(low_logits.float()), self.n_angles, self.k)

    def _corrupt(self, center: torch.Tensor, coeffs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Random prompt corruption (training only): pass 2 must learn to fix the prompt, not copy it."""
        s_c, s_r, s_k = self.prompt_noise
        scale = torch.rand(center.shape[0], 1, device=center.device)
        center = (center + scale * s_c * torch.randn_like(center)).clamp(0.0, 1.0)
        a0 = coeffs[:, :1] * (1.0 + scale * s_r * torch.randn_like(coeffs[:, :1]))
        rest = coeffs[:, 1:] + scale * s_k * torch.randn_like(coeffs[:, 1:])
        return center, torch.cat([a0.clamp(min=0.02), rest], dim=-1)

    def _mask_prompt(self, center: torch.Tensor, coeffs_low: torch.Tensor) -> torch.Tensor:
        size = self.sam2.sam_prompt_encoder.mask_input_size[0]
        with torch.amp.autocast("cuda", enabled=False):
            sdf = polar_signed_distance(center, coeffs_low, size)
            p = torch.sigmoid(sdf / self.mask_prompt_tau).clamp(1e-4, 1.0 - 1e-4)
            return torch.logit(p).detach()

    def _pass2(self, image_embed, high_res_feats, boxes_norm, images, center_c, coeffs_c, keep=None):
        h, w = images.shape[-2:]
        mask_prompt = self._mask_prompt(center_c, truncate_coeffs(coeffs_c, self.k_low))
        low2 = self._decode(image_embed, high_res_feats, self._boxes_px(boxes_norm, h, w), mask_prompt, keep)
        logits = F.interpolate(low2, size=(h, w), mode="bilinear", align_corners=False)
        if self.boundary_head is not None:
            feat_hw = high_res_feats[0].shape[-1]
            with torch.amp.autocast("cuda", enabled=False):
                sdf = polar_signed_distance(center_c, coeffs_c, feat_hw).detach()
            logits = self.boundary_head(logits, high_res_feats[0], _image_edge_map(images), extra=sdf * self.sdf_scale)
        return logits

    # ---------------------------------------------------------------- forward
    def forward(self, images: torch.Tensor) -> Dict[str, torch.Tensor]:
        if self.training:
            return self._forward_train(images)
        return self._forward_test(images)

    def _forward_train(self, images: torch.Tensor) -> Dict[str, torch.Tensor]:
        b, _, h, w = images.shape
        n_views = 1
        if self.use_freq:
            self._update_bank(images)
            if self.dual_view:
                images = torch.cat([images, fft_amplitude_mix(images, derange=True)], dim=0)
                n_views = 2
            else:
                images = fft_amplitude_mix(images)
        image_embed, high_res_feats, coarse_logits, boxes_norm, low1 = self._pass1(images)
        center1, coeffs1 = self._measure(low1)

        with torch.no_grad():
            c_views = center1.detach().view(n_views, b, 2)
            k_views = coeffs1.detach().view(n_views, b, -1)
            center_c, coeffs_c = c_views.mean(dim=0), k_views.mean(dim=0)  # median of 2 views = mean
            center_c, coeffs_c = self._corrupt(center_c, coeffs_c)
            center_c = center_c.repeat(n_views, 1)
            coeffs_c = coeffs_c.repeat(n_views, 1)
            keep = torch.rand(images.shape[0], device=images.device) >= self.prompt_drop

        logits = self._pass2(image_embed, high_res_feats, boxes_norm, images, center_c, coeffs_c, keep)
        center2, coeffs2 = self._measure(F.interpolate(logits, size=low1.shape[-2:], mode="bilinear", align_corners=False))
        return {
            "logits": logits,
            "logits1": F.interpolate(low1, size=(h, w), mode="bilinear", align_corners=False),
            "coarse_logits": F.interpolate(coarse_logits, size=(h, w), mode="bilinear", align_corners=False),
            "pred_boxes_norm": boxes_norm,
            "center1": center1,
            "coeffs1": coeffs1,
            "center2": center2,
            "coeffs2": coeffs2,
            "n_views": torch.tensor(n_views),
            "batch_size": torch.tensor(b),
        }

    def _view_refs(self) -> List[torch.Tensor]:
        filled = int(min(int(self.bank_count), self.amp_bank.shape[0]))
        if filled == 0 or self.test_views <= 0:
            return []
        n = min(self.test_views, filled)
        idx = [int(round(j * filled / n)) % filled for j in range(n)]  # deterministic, spread over the bank
        return [self.amp_bank[i] for i in idx]

    @torch.no_grad()
    def _forward_test(self, images: torch.Tensor) -> Dict[str, torch.Tensor]:
        b, _, h, w = images.shape
        image_embed, high_res_feats, coarse_logits, boxes_norm, low1 = self._pass1(images)
        centers, coeffs = [], []
        c0, k0 = self._measure(low1)
        centers.append(c0)
        coeffs.append(k0)
        for ref in self._view_refs():
            xv = swap_low_amplitude(images, ref, self.test_lam, self.low_freq_ratio)
            *_, low_v = self._pass1(xv)
            cv, kv = self._measure(low_v)
            centers.append(cv)
            coeffs.append(kv)
        centers_t = torch.stack(centers)  # [V, B, 2]
        coeffs_t = torch.stack(coeffs)  # [V, B, 2K+1]
        center_c = centers_t.median(dim=0).values
        coeffs_c = coeffs_t.median(dim=0).values

        # Shape uncertainty: spread of the low-order radius across views, relative to the mean radius.
        theta = angle_grid(self.n_angles, images.device)
        with torch.amp.autocast("cuda", enabled=False):
            r_views = torch.stack([
                coeffs_to_radius(truncate_coeffs(kv, self.k_low), theta) for kv in coeffs_t
            ])  # [V, B, N]
            shift = (centers_t - center_c.unsqueeze(0)).norm(dim=-1).mean(dim=0)
            disp = (r_views.std(dim=0, correction=0).mean(dim=-1) + shift) / coeffs_c[:, 0].clamp(min=1e-3)

        logits = self._pass2(image_embed, high_res_feats, boxes_norm, images, center_c, coeffs_c)
        return {
            "logits": logits,
            "logits1": F.interpolate(low1, size=(h, w), mode="bilinear", align_corners=False),
            "coarse_logits": F.interpolate(coarse_logits, size=(h, w), mode="bilinear", align_corners=False),
            "pred_boxes_norm": boxes_norm,
            "uncertainty": disp,
        }


def consensus_losses(
    out: Dict[str, torch.Tensor],
    k: int,
    k_low: int,
    coef_weight: float = 5.0,
    cons_weight: float = 1.0,
    high_weight: float = 0.25,
) -> Dict[str, torch.Tensor]:
    """Spectral invariance: the style view's measured contour spectrum must match the clean view's (teacher)."""
    n_views = int(out["n_views"])
    zero = out["coeffs1"].new_tensor(0.0)
    if n_views != 2 or cons_weight <= 0:
        return {"total": zero, "cons1": zero, "cons2": zero}
    b = int(out["batch_size"])
    wts = order_weights(k, k_low, high_weight, out["coeffs1"].device)

    def term(center, coeffs):
        lc = F.l1_loss(center[b:], center[:b].detach())
        lk = ((coeffs[b:] - coeffs[:b].detach()).abs() * wts).sum(dim=-1).mean() / wts.sum()
        return lc + lk

    c1 = term(out["center1"], out["coeffs1"])
    c2 = term(out["center2"], out["coeffs2"])
    total = cons_weight * coef_weight * (c1 + c2)
    return {"total": total, "cons1": c1.detach(), "cons2": c2.detach()}
