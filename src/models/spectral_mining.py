"""Hard-view mining by the contour spectrum (training-time, label-free selection).

One mechanism, two spectra: the IMAGE spectrum is perturbed (low-frequency amplitude gain = global darkening or
brightening, or a smooth local shadow); the CONTOUR spectrum of the prediction decides which perturbation is the hard
one (largest disagreement with the clean teacher, no labels); the model is then trained to keep its contour spectrum
unchanged under that perturbation. Labels stay valid because none of the perturbations moves any geometry.

mode "mined"  : per image, train on the candidate with the largest contour-spectrum disagreement.
mode "random" : per image, train on a random candidate from the same pool (the control that isolates the mining).
"""
import math
from typing import Dict, List, Tuple

import torch

from src.models.spectral_consistency import _spectrum_consistency

KINDS = ["dark", "bright", "shadow", "shadow"]  # candidate types, cycled when k != 4


def fft_lowfreq_gain_batch(x: torch.Tensor, gains: torch.Tensor, sigma: float = 0.01) -> torch.Tensor:
    """Scale the FFT amplitude of every image by 1 + (g - 1) * Gaussian_lowpass(f); phase untouched. gains [B]."""
    b, _, h, w = x.shape
    fy = torch.fft.fftfreq(h, device=x.device).view(h, 1)
    fx = torch.fft.fftfreq(w, device=x.device).view(1, w)
    g = torch.exp(-(fy ** 2 + fx ** 2) / (2.0 * sigma ** 2))  # [H, W], G(0) = 1
    f = torch.fft.fft2(x.float(), dim=(-2, -1))
    scale = 1.0 + (gains.view(b, 1, 1, 1).to(x.device).float() - 1.0) * g.view(1, 1, h, w)
    out = torch.fft.ifft2(torch.polar(torch.abs(f) * scale, torch.angle(f)), dim=(-2, -1)).real
    return out.clamp(0.0, 1.0)


def local_shadow_batch(x: torch.Tensor, cx, cy, depth, sigma) -> torch.Tensor:
    """Multiply by 1 - depth * exp(-d^2 / 2 sigma^2) per image (all parameters [B], image-width units)."""
    b, _, h, w = x.shape
    yy = ((torch.arange(h, device=x.device, dtype=torch.float32) + 0.5) / h).view(1, h, 1)
    xx = ((torch.arange(w, device=x.device, dtype=torch.float32) + 0.5) / w).view(1, 1, w)
    p = lambda t: t.to(x.device).float().view(b, 1, 1)
    d2 = (xx - p(cx)) ** 2 + (yy - p(cy)) ** 2
    m = 1.0 - p(depth) * torch.exp(-d2 / (2.0 * p(sigma) ** 2))
    return (x.float() * m.unsqueeze(1)).clamp(0.0, 1.0)


def make_candidate(x: torch.Tensor, kind: str) -> torch.Tensor:
    b = x.shape[0]
    u = lambda lo, hi: lo + (hi - lo) * torch.rand(b)
    if kind == "dark":
        return fft_lowfreq_gain_batch(x, u(0.25, 0.6))
    if kind == "bright":
        return fft_lowfreq_gain_batch(x, u(1.5, 2.2))
    return local_shadow_batch(x, u(0.15, 0.85), u(0.15, 0.85), u(0.4, 0.85), u(0.15, 0.30))


@torch.no_grad()
def contour_disagreement(p_aug: torch.Tensor, p_ref: torch.Tensor, k_low: int, k_high: int, w_high: float,
                         n_angles: int) -> torch.Tensor:
    """Per-image contour-spectrum disagreement [B] (orders <= k_low plus w_high * orders <= k_high), label-free."""
    scores = []
    for i in range(p_aug.shape[0]):
        a, r = p_aug[i : i + 1].float(), p_ref[i : i + 1].float()
        scores.append(_spectrum_consistency(a, r, k_low, n_angles) + w_high * _spectrum_consistency(a, r, k_high, n_angles))
    return torch.stack(scores)


def _probs(out: Dict[str, torch.Tensor], size) -> torch.Tensor:
    logits = out["logits"].float()
    if logits.shape[-2:] != tuple(size):
        logits = torch.nn.functional.interpolate(logits, size=size, mode="bilinear", align_corners=False)
    return torch.sigmoid(logits)


@torch.no_grad()
def mine_views(model, images_clean: torch.Tensor, out_ref: Dict[str, torch.Tensor], mode: str = "mined", k: int = 4,
               k_low: int = 4, k_high: int = 16, w_high: float = 0.5, n_angles: int = 64
               ) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Return one perturbed view per image (picked from k candidates) and logging stats. model must be in eval mode."""
    if mode not in ("mined", "random"):
        raise ValueError(mode)
    b = images_clean.shape[0]
    p_ref = _probs(out_ref, images_clean.shape[-2:])
    views: List[torch.Tensor] = []
    scores: List[torch.Tensor] = []
    for j in range(k):
        v = make_candidate(images_clean, KINDS[j % len(KINDS)]).to(images_clean.dtype)
        views.append(v)
        scores.append(contour_disagreement(_probs(model(v), images_clean.shape[-2:]), p_ref, k_low, k_high, w_high, n_angles))
    s = torch.stack(scores)  # [K, B]
    idx = s.argmax(dim=0) if mode == "mined" else torch.randint(0, k, (b,), device=s.device)
    picked = torch.stack(views)[idx, torch.arange(b, device=idx.device)]
    return picked, {"mine_score_picked": float(s[idx, torch.arange(b, device=s.device)].mean()),
                    "mine_score_mean": float(s.mean())}
