"""Hierarchical contour-spectrum consistency (two-spectra mechanism, training only).

Image spectrum  : perturbed during training (global FFT amplitude mix inside SDGSAM2 + local shading, --illum-aug).
Contour spectrum: must stay the same. The prediction on the perturbed view x~ is pulled towards the prediction on
                  the clean view x (stop-gradient teacher = same model in eval mode), at the order that matches
                  what each SDGSAM2 module is responsible for:
    AutoPromptHead box           <-> orders 0-1 (centre + extent)       : box consistency
    AutoPromptHead coarse mask   <-> orders <= k_low  (coarse shape)    : low-order spectrum consistency
    Boundary head final mask     <-> orders <= k_high (boundary detail) : full spectrum consistency
Nothing changes at test time: inference is plain SDGSAM2.

The radius along each ray is the integral of the predicted probability along that ray (differentiable), so the
spectrum of a soft mask can be trained. Rays start at the centroid of the clean-view mask for both views, so the
two spectra are measured in the same polar frame.
"""
from typing import Dict, Sequence

import torch
import torch.nn.functional as F

from src.models.spectral_shape import angle_grid, mask_centroid, radius_to_coeffs, ray_points, sample_at


def soft_polar_radius(
    probs: torch.Tensor,
    centers: torch.Tensor,
    n_angles: int = 64,
    n_steps: int = 96,
    max_radius: float = 0.75,
) -> torch.Tensor:
    """Differentiable radius per ray: r(theta) = integral_0^R p(c + s * u_theta) ds -> [B, N] (image-width units).

    For a star-shaped mask around c this equals the boundary radius; it is smooth in the probabilities.
    probs [B, 1, H, W] in [0, 1]; centers [B, 2] (x, y) in [0, 1].
    """
    theta = angle_grid(n_angles, probs.device)
    ds = max_radius / n_steps
    steps = (torch.arange(n_steps, device=probs.device, dtype=torch.float32) + 0.5) * ds
    radii = steps.view(1, 1, -1).expand(probs.shape[0], n_angles, n_steps)
    pts = ray_points(centers.float(), radii, theta)  # [B, N, S, 2]
    vals = sample_at(probs.float(), pts)[:, 0]  # [B, N, S]
    return vals.sum(dim=-1) * ds


def _spectrum_consistency(
    probs_aug: torch.Tensor, probs_ref: torch.Tensor, k: int, n_angles: int, min_a0: float = 0.03
) -> torch.Tensor:
    """Smooth-L1 between contour spectra (orders <= k) of the augmented and reference masks, scale-normalised."""
    with torch.no_grad():
        centers = mask_centroid(probs_ref)
        r_ref = soft_polar_radius(probs_ref, centers, n_angles)
        c_ref = radius_to_coeffs(r_ref, k)
        a0 = c_ref[:, :1]
        valid = (a0[:, 0] > min_a0).float()  # skip images where the teacher sees (almost) nothing
    r_aug = soft_polar_radius(probs_aug, centers, n_angles)
    c_aug = radius_to_coeffs(r_aug, k)
    scale = a0.clamp(min=min_a0)
    per = F.smooth_l1_loss(c_aug / scale, c_ref / scale, beta=0.02, reduction="none").mean(dim=-1)
    return (per * valid).sum() / valid.sum().clamp(min=1.0)


def hierarchical_spectral_consistency(
    out_aug: Dict[str, torch.Tensor],
    out_ref: Dict[str, torch.Tensor],
    levels: Sequence[str] = ("box", "low", "high"),
    k_low: int = 4,
    k_high: int = 16,
    n_angles: int = 64,
) -> Dict[str, torch.Tensor]:
    """out_* are SDGSAM2 outputs (logits, pred_boxes_norm, coarse_logits); out_ref must be computed without grad."""
    zero = out_aug["logits"].new_zeros(()).float()
    losses = {"box": zero, "low": zero, "high": zero}
    if "box" in levels:
        losses["box"] = F.smooth_l1_loss(
            out_aug["pred_boxes_norm"].float(), out_ref["pred_boxes_norm"].float().detach(), beta=0.05
        )
    if "low" in levels and "coarse_logits" in out_aug:
        losses["low"] = _spectrum_consistency(
            torch.sigmoid(out_aug["coarse_logits"].float()),
            torch.sigmoid(out_ref["coarse_logits"].float()).detach(),
            k_low,
            n_angles,
        )
    if "high" in levels:
        losses["high"] = _spectrum_consistency(
            torch.sigmoid(out_aug["logits"].float()),
            torch.sigmoid(out_ref["logits"].float()).detach(),
            k_high,
            n_angles,
        )
    losses["total"] = losses["box"] + losses["low"] + losses["high"]
    return losses
