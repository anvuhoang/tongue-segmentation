"""Prompt-Free Single-Source Domain Generalization SAM2 (SDGSAM2).

Components:
  1. Frequency/Style Decoupling: FFT low-frequency amplitude perturbation during training
     to decouple tongue geometry (phase) from camera lighting/color (amplitude).
  2. AutoPromptHead: Predicts tongue bounding box + coarse foreground prior from SAM2
     backbone features so inference is 100% prompt-free (no GT box at test time).
  3. BoundaryRefinementHead: Fuses SAM2 decoder logits with high-res FPN features and
     low-level image edge cues to reduce HD95 boundary error.
"""
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def fft_amplitude_mix(
    images: torch.Tensor,
    alpha_max: float = 0.35,
    low_freq_ratio: float = 0.15,
    derange: bool = False,
) -> torch.Tensor:
    """Perturb low-frequency FFT amplitude across batch samples while preserving phase.

    derange=False keeps the original behaviour (random permutation; an image may be paired with itself and
    stay unchanged). derange=True pairs every image with a different one via a random cyclic shift.
    """
    if images.shape[0] < 2:
        return images

    b, _, h, w = images.shape
    fft = torch.fft.fft2(images.float(), dim=(-2, -1))
    fft_shift = torch.fft.fftshift(fft, dim=(-2, -1))
    amp = torch.abs(fft_shift)
    phase = torch.angle(fft_shift)

    # Low-frequency center mask
    cy, cx = h // 2, w // 2
    rh = max(1, int(h * low_freq_ratio * 0.5))
    rw = max(1, int(w * low_freq_ratio * 0.5))
    mask = torch.zeros((1, 1, h, w), device=images.device, dtype=amp.dtype)
    mask[:, :, cy - rh : cy + rh, cx - rw : cx + rw] = 1.0

    if derange:
        shift = int(torch.randint(1, b, (1,)).item())
        perm = torch.roll(torch.arange(b, device=images.device), shifts=shift)
    else:
        perm = torch.randperm(b, device=images.device)
    lam = torch.rand((b, 1, 1, 1), device=images.device, dtype=amp.dtype) * alpha_max
    amp_mixed = amp * (1.0 - lam * mask) + amp[perm] * (lam * mask)

    fft_new = torch.polar(amp_mixed, phase)
    img_out = torch.fft.ifft2(torch.fft.ifftshift(fft_new, dim=(-2, -1)), dim=(-2, -1)).real
    return img_out.clamp(0.0, 1.0).to(images.dtype)


def spatial_illumination_aug(
    images: torch.Tensor,
    p: float = 0.8,
    max_dark: float = 1.6,
    noise_std: float = 0.35,
    gamma_range: float = 0.4,
) -> torch.Tensor:
    """Local (spatially varying) style perturbation: multiply each image by a smooth random illumination field.

    FFT amplitude mixing changes the *global* style of an image; real shadows (e.g. the tongue root under the upper
    lip) change the style of one *region* only. Here a smooth multiplicative field is drawn per image:
        gain(x) = exp(-s * ramp(x) + n(x)),
    ramp = a soft directional shadow (random direction, offset and width), n = upsampled low-res noise, both are
    low-frequency, so in the log domain this is a low-frequency additive perturbation. A random gamma is applied
    on top. Labels are untouched: shading must not change the shape. images: [B, 3, H, W] in [0, 1].
    """
    b, _, h, w = images.shape
    dev = images.device
    x = images.float()

    ys = torch.linspace(-1.0, 1.0, h, device=dev).view(1, h, 1)
    xs = torch.linspace(-1.0, 1.0, w, device=dev).view(1, 1, w)
    theta = torch.rand(b, 1, 1, device=dev) * 2.0 * torch.pi
    proj = torch.cos(theta) * xs + torch.sin(theta) * ys  # [B, H, W] in about [-1.4, 1.4]
    offset = (torch.rand(b, 1, 1, device=dev) - 0.5)  # where the shadow starts
    width = 0.3 + 0.7 * torch.rand(b, 1, 1, device=dev)  # how fast it darkens
    ramp = ((proj - offset) / width).clamp(0.0, 1.0)
    strength = torch.rand(b, 1, 1, device=dev) * max_dark

    grid = int(torch.randint(3, 7, (1,)).item())
    noise = torch.randn(b, 1, grid, grid, device=dev) * (torch.rand(b, 1, 1, 1, device=dev) * noise_std)
    noise = F.interpolate(noise, size=(h, w), mode="bicubic", align_corners=False)[:, 0]

    gain = torch.exp(-strength * ramp + noise).clamp(0.15, 1.5)  # [B, H, W]
    out = x * gain[:, None]
    gamma = torch.exp((torch.rand(b, 1, 1, 1, device=dev) * 2.0 - 1.0) * gamma_range)
    out = out.clamp(0.0, 1.0).pow(gamma)

    apply = (torch.rand(b, 1, 1, 1, device=dev) < p).float()
    return (apply * out + (1.0 - apply) * x).to(images.dtype)


def _image_edge_map(images: torch.Tensor) -> torch.Tensor:
    """Compute normalized Sobel edge magnitude from RGB images [B, 3, H, W] -> [B, 1, H, W]."""
    gray = images.mean(dim=1, keepdim=True)
    kx = torch.tensor(
        [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
        device=images.device,
        dtype=images.dtype,
    ).view(1, 1, 3, 3)
    ky = torch.tensor(
        [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]],
        device=images.device,
        dtype=images.dtype,
    ).view(1, 1, 3, 3)
    gx = F.conv2d(gray, kx, padding=1)
    gy = F.conv2d(gray, ky, padding=1)
    mag = torch.sqrt(gx * gx + gy * gy + 1e-6)
    return mag / (mag.amax(dim=(-2, -1), keepdim=True) + 1e-6)


class AutoPromptHead(nn.Module):
    """Predicts coarse tongue mask and normalized [x1, y1, x2, y2] box from SAM2 embed."""

    def __init__(self, in_channels: int = 256) -> None:
        super().__init__()
        self.coarse_conv = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 1, kernel_size=1),
        )
        self.box_mlp = nn.Sequential(
            nn.Linear(in_channels, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 4),
            nn.Sigmoid(),  # (cx, cy, w, h) in [0, 1]
        )

    def forward(self, image_embed: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        coarse_logits = self.coarse_conv(image_embed)
        # Foreground-attended pooling focuses box regression strictly on the tongue region
        attn = torch.sigmoid(coarse_logits)
        attn_norm = attn / (attn.sum(dim=(-2, -1), keepdim=True) + 1e-6)
        pooled = (image_embed * attn_norm).sum(dim=(-2, -1))
        cxywh = self.box_mlp(pooled)
        cx, cy, bw, bh = cxywh.unbind(dim=-1)
        x1 = (cx - 0.5 * bw).clamp(0.0, 1.0)
        y1 = (cy - 0.5 * bh).clamp(0.0, 1.0)
        x2 = (cx + 0.5 * bw).clamp(0.0, 1.0)
        y2 = (cy + 0.5 * bh).clamp(0.0, 1.0)
        boxes_norm = torch.stack([x1, y1, x2, y2], dim=-1)
        return coarse_logits, boxes_norm


class BoundaryRefinementHead(nn.Module):
    """Residual boundary refiner fusing decoder logits, high-res FPN feat, and Sobel edges at 256x256."""

    def __init__(self, high_res_channels: int = 32, extra_channels: int = 0) -> None:
        super().__init__()
        self.extra_channels = extra_channels
        in_ch = 1 + high_res_channels + 1 + extra_channels
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 1, kernel_size=1),
        )

    def forward(
        self,
        logits: torch.Tensor,
        high_res_feat: torch.Tensor,
        edge_map: torch.Tensor,
        extra: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        target_hw = high_res_feat.shape[-2:]
        logits_lr = F.interpolate(logits, size=target_hw, mode="bilinear", align_corners=False)
        edge_lr = F.interpolate(edge_map, size=target_hw, mode="bilinear", align_corners=False)
        inputs = [logits_lr, high_res_feat, edge_lr]
        if self.extra_channels > 0:
            if extra is None:
                raise ValueError("BoundaryRefinementHead built with extra_channels needs `extra`")
            extra_lr = F.interpolate(extra, size=target_hw, mode="bilinear", align_corners=False)
            inputs.append(extra_lr.to(logits_lr.dtype))
        delta_lr = self.net(torch.cat(inputs, dim=1))
        delta_hr = F.interpolate(delta_lr, size=logits.shape[-2:], mode="bilinear", align_corners=False)
        return logits + delta_hr


class SDGSAM2(nn.Module):
    """Prompt-Free Single-Source Domain Generalization wrapper around SAM2."""

    def __init__(
        self,
        sam2_model: nn.Module,
        use_freq: bool = True,
        use_auto_prompt: bool = True,
        use_boundary: bool = True,
    ) -> None:
        super().__init__()
        self.sam2 = sam2_model
        self.use_freq = use_freq
        self.use_auto_prompt = use_auto_prompt
        self.use_boundary = use_boundary

        embed_dim = getattr(sam2_model.sam_mask_decoder, "transformer_dim", 256)
        self.auto_prompt = AutoPromptHead(in_channels=embed_dim) if use_auto_prompt else None
        self.boundary_head = BoundaryRefinementHead(high_res_channels=32) if use_boundary else None

    def forward(self, images: torch.Tensor) -> Dict[str, torch.Tensor]:
        b, _, h, w = images.shape
        x_in = fft_amplitude_mix(images) if (self.training and self.use_freq) else images

        mean = torch.tensor([0.485, 0.456, 0.406], device=images.device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=images.device).view(1, 3, 1, 1)
        x_norm = (x_in - mean) / std

        backbone_out = self.sam2.forward_image(x_norm)
        _, vision_feats, _, feat_sizes = self.sam2._prepare_backbone_features(backbone_out)
        if self.sam2.directly_add_no_mem_embed:
            vision_feats[-1] = vision_feats[-1] + self.sam2.no_mem_embed

        feats = [
            feat.permute(1, 2, 0).view(b, -1, *feat_size)
            for feat, feat_size in zip(vision_feats[::-1], feat_sizes[::-1])
        ][::-1]
        image_embed = feats[-1]
        high_res_feats = feats[:-1]

        if self.auto_prompt is not None:
            coarse_logits, pred_boxes_norm = self.auto_prompt(image_embed)
            pred_boxes_px = pred_boxes_norm.clone()
            pred_boxes_px[:, [0, 2]] *= float(w)
            pred_boxes_px[:, [1, 3]] *= float(h)
        else:
            coarse_logits = None
            pred_boxes_norm = torch.tensor([[0.0, 0.0, 1.0, 1.0]], device=images.device).repeat(b, 1)
            pred_boxes_px = torch.tensor([[0.0, 0.0, float(w - 1), float(h - 1)]], device=images.device).repeat(b, 1)

        logits_list = []
        for i in range(b):
            sparse_emb, dense_emb = self.sam2.sam_prompt_encoder(
                points=None,
                boxes=pred_boxes_px[i : i + 1].unsqueeze(1).detach(),
                masks=None,
            )
            low_res_masks, _, _, _ = self.sam2.sam_mask_decoder(
                image_embeddings=image_embed[i : i + 1],
                image_pe=self.sam2.sam_prompt_encoder.get_dense_pe(),
                sparse_prompt_embeddings=sparse_emb,
                dense_prompt_embeddings=dense_emb,
                multimask_output=False,
                repeat_image=False,
                high_res_features=[f[i : i + 1] for f in high_res_feats],
            )
            upscaled = F.interpolate(
                low_res_masks, size=(h, w), mode="bilinear", align_corners=False
            )
            logits_list.append(upscaled)

        logits = torch.cat(logits_list, dim=0)
        if self.boundary_head is not None:
            edge_map = _image_edge_map(images)
            logits = self.boundary_head(logits, high_res_feats[0], edge_map)

        out: Dict[str, torch.Tensor] = {
            "logits": logits,
            "pred_boxes_norm": pred_boxes_norm,
        }
        if coarse_logits is not None:
            out["coarse_logits"] = F.interpolate(
                coarse_logits, size=(h, w), mode="bilinear", align_corners=False
            )
        return out
