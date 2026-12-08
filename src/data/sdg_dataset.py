"""Unified SDG dataset loader reading fixed splits for BioHit, SM-Tongue, and Tongue-Expert."""
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset

PROJECT_DIR = Path(__file__).resolve().parents[2]
SPLITS_DIR = PROJECT_DIR / "splits"

LAYOUT: Dict[str, Tuple[str, str]] = {
    "biohit": ("TongeImageDataset/dataset", "TongeImageDataset/groundtruth/mask"),
    "expert": ("TongueImage/Raw", "TongueImage/Mask"),
    "sm": ("SM-Tongue-2155-anonymized/images", "SM-Tongue-2155-anonymized/masks"),
}

EXTS = {".png", ".jpg", ".jpeg", ".bmp"}
INVERTED_BIOHIT_NAMES = {"266.bmp", "278.bmp", "284.bmp"}


def _index_stems(directory: Path) -> Dict[str, Path]:
    return {
        p.stem: p
        for p in directory.iterdir()
        if p.is_file() and p.suffix.lower() in EXTS
    }


def resolve_dataset_dirs(data_root: Path, name: str) -> Tuple[Path, Path]:
    """Resolve image and mask directories under data_root/<name>, with layout fallback."""
    if name not in LAYOUT:
        raise ValueError(f"Unknown dataset '{name}'. Expected one of {list(LAYOUT)}")

    base = data_root / name
    rel_img, rel_mask = LAYOUT[name]
    img_dir = base / rel_img
    mask_dir = base / rel_mask
    if img_dir.is_dir() and mask_dir.is_dir():
        return img_dir, mask_dir

    # Fallback: search by common folder names if archive nesting differs
    img_candidates = [p for p in base.rglob("*") if p.is_dir() and p.name.lower() in {"images", "dataset", "raw"}]
    mask_candidates = [p for p in base.rglob("*") if p.is_dir() and p.name.lower() in {"masks", "mask"}]
    if img_candidates and mask_candidates:
        return img_candidates[0], mask_candidates[0]

    raise FileNotFoundError(
        f"Could not locate image/mask directories for '{name}' under {base}"
    )


def letterbox_pair(
    image: Image.Image, mask: Image.Image, target_size: int
) -> Tuple[Image.Image, Image.Image]:
    """Resize preserving aspect ratio and pad symmetrically to (target_size, target_size)."""
    w, h = image.size
    scale = target_size / max(w, h)
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))

    img_r = image.resize((nw, nh), Image.Resampling.BILINEAR)
    mask_r = mask.resize((nw, nh), Image.Resampling.NEAREST)

    pad_w, pad_h = target_size - nw, target_size - nh
    padding = (pad_w // 2, pad_h // 2, pad_w - pad_w // 2, pad_h - pad_h // 2)
    return ImageOps.expand(img_r, padding, fill=0), ImageOps.expand(mask_r, padding, fill=0)


def mask_to_bbox(mask_np: np.ndarray) -> np.ndarray:
    """Return tight [x1, y1, x2, y2] box for a binary mask; falls back to full image if empty."""
    ys, xs = np.where(mask_np > 0.5)
    h, w = mask_np.shape
    if len(xs) == 0:
        return np.array([0.0, 0.0, float(w - 1), float(h - 1)], dtype=np.float32)
    return np.array([float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())], dtype=np.float32)


class SDGTongueDataset(Dataset):
    """Unified tongue segmentation dataset using fixed deduplicated splits."""

    def __init__(
        self,
        data_root: str | Path,
        dataset_name: str,
        split: str = "train",
        image_size: int = 512,
        letterbox: bool = True,
        augment: bool = False,
        splits_dir: str | Path = SPLITS_DIR,
        max_samples: Optional[int] = None,
    ) -> None:
        self.dataset_name = dataset_name
        self.split = split
        self.image_size = image_size
        self.letterbox = letterbox
        self.augment = augment

        split_file = Path(splits_dir) / f"{dataset_name}_{split}.txt"
        if not split_file.exists():
            raise FileNotFoundError(f"Split file not found: {split_file}")

        stems = split_file.read_text(encoding="utf-8").split()
        if max_samples is not None:
            stems = stems[:max_samples]

        img_dir, mask_dir = resolve_dataset_dirs(Path(data_root), dataset_name)
        img_map = _index_stems(img_dir)
        mask_map = _index_stems(mask_dir)

        self.samples: List[Tuple[Path, Path]] = []
        for stem in stems:
            if stem not in img_map or stem not in mask_map:
                raise FileNotFoundError(
                    f"Missing image or mask for stem '{stem}' in '{dataset_name}'"
                )
            self.samples.append((img_map[stem], mask_map[stem]))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor | str]:
        img_path, mask_path = self.samples[idx]
        image = Image.open(img_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")

        if self.letterbox:
            image, mask = letterbox_pair(image, mask, self.image_size)
        else:
            image = image.resize((self.image_size, self.image_size), Image.Resampling.BILINEAR)
            mask = mask.resize((self.image_size, self.image_size), Image.Resampling.NEAREST)

        img_np = np.asarray(image, dtype=np.float32) / 255.0
        mask_raw = np.asarray(mask, dtype=np.uint8)

        # BioHit has 3 inverted masks in some archive versions; check mean foreground vs threshold
        if self.dataset_name == "biohit" and img_path.name in INVERTED_BIOHIT_NAMES:
            if (mask_raw > 127).mean() > 0.5:
                mask_raw = 255 - mask_raw

        mask_np = (mask_raw > 127).astype(np.float32)

        if self.augment and torch.rand(1).item() < 0.5:
            img_np = np.ascontiguousarray(img_np[:, ::-1, :])
            mask_np = np.ascontiguousarray(mask_np[:, ::-1])

        bbox = mask_to_bbox(mask_np)
        return {
            "image": torch.from_numpy(img_np).permute(2, 0, 1),
            "mask": torch.from_numpy(mask_np).unsqueeze(0),
            "bbox": torch.from_numpy(bbox),
            "stem": img_path.stem,
        }
