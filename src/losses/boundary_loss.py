"""Boundary- and region-aware segmentation losses for SDG tongue segmentation."""
import torch
import torch.nn as nn
import torch.nn.functional as F


def _sobel_edges(x: torch.Tensor) -> torch.Tensor:
    """Compute gradient magnitude using fixed 3x3 Sobel kernels."""
    kx = torch.tensor(
        [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
        device=x.device,
        dtype=x.dtype,
    ).view(1, 1, 3, 3)
    ky = torch.tensor(
        [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]],
        device=x.device,
        dtype=x.dtype,
    ).view(1, 1, 3, 3)
    gx = F.conv2d(x, kx, padding=1)
    gy = F.conv2d(x, ky, padding=1)
    return torch.sqrt(gx * gx + gy * gy + 1e-6)


class BoundaryAwareLoss(nn.Module):
    """Combined Dice + Rim-weighted BCE + Sobel Edge Alignment Loss."""

    def __init__(
        self,
        rim_weight: float = 2.0,
        edge_weight: float = 0.5,
        rim_kernel: int = 11,
    ) -> None:
        super().__init__()
        self.rim_weight = rim_weight
        self.edge_weight = edge_weight
        self.rim_kernel = rim_kernel

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits)

        # 1. Soft Dice loss
        inter = (probs * targets).sum(dim=(1, 2, 3))
        denom = probs.sum(dim=(1, 2, 3)) + targets.sum(dim=(1, 2, 3))
        dice_loss = (1.0 - (2.0 * inter + 1.0) / (denom + 1.0)).mean()

        # 2. Rim-weighted BCE: emphasize pixels near the GT boundary
        if self.rim_weight > 0:
            pad = self.rim_kernel // 2
            dilated = F.max_pool2d(targets, kernel_size=self.rim_kernel, stride=1, padding=pad)
            eroded = -F.max_pool2d(-targets, kernel_size=self.rim_kernel, stride=1, padding=pad)
            rim_band = (dilated - eroded).clamp(0.0, 1.0)
            pixel_weights = 1.0 + self.rim_weight * rim_band
            bce_map = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
            bce_loss = (bce_map * pixel_weights).mean()
        else:
            bce_loss = F.binary_cross_entropy_with_logits(logits, targets)

        # 3. Sobel edge alignment loss
        if self.edge_weight > 0:
            pred_edge = _sobel_edges(probs)
            tgt_edge = _sobel_edges(targets)
            edge_loss = F.l1_loss(pred_edge, tgt_edge)
        else:
            edge_loss = logits.new_tensor(0.0)

        return dice_loss + bce_loss + self.edge_weight * edge_loss
