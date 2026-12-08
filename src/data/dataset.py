from pathlib import Path
import random

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader, random_split



PROJECT_DIR = Path(__file__).resolve().parents[2]

IMAGE_DIR = PROJECT_DIR / "dataset"
MASK_DIR = PROJECT_DIR / "groundtruth" / "mask"

IMAGE_SIZE = (288, 384)  # Height, Width
BATCH_SIZE = 4
RANDOM_SEED = 42


def find_image_files(directory: Path):
    """Return supported image files in a directory."""
    if not directory.exists():
        raise FileNotFoundError(f"Directory not found: {directory}")

    extensions = {".bmp", ".png", ".jpg", ".jpeg", ".tif", ".tiff"}

    return sorted(
        path for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in extensions
    )


class TongueSegmentationDataset(Dataset):
    """Dataset of tongue images and their binary segmentation masks."""

    def __init__(self, image_files, image_size=IMAGE_SIZE):
        self.image_files = list(image_files)
        self.image_size = image_size
        self.mask_files = []

        for image_path in self.image_files:
            mask_path = MASK_DIR / image_path.name

            if not mask_path.exists():
                raise FileNotFoundError(
                    f"Mask not found for {image_path.name}: {mask_path}"
                )

            self.mask_files.append(mask_path)

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, index):
        image_path = self.image_files[index]
        mask_path = self.mask_files[index]

        # Load RGB input image.
        image = Image.open(image_path).convert("RGB")

        # Load mask as grayscale, then convert to binary.
        mask = Image.open(mask_path).convert("L")

        # PIL resize expects (width, height).
        resize_size = (self.image_size[1], self.image_size[0])

        image = image.resize(resize_size, Image.Resampling.BILINEAR)
        mask = mask.resize(resize_size, Image.Resampling.NEAREST)

        image_array = np.array(image, dtype=np.float32) / 255.0
        image_tensor = torch.from_numpy(image_array).permute(2, 0, 1)

        mask_array = np.array(mask, dtype=np.uint8)

        # Three masks use black for the tongue, unlike the others.
        if image_path.name in {"266.bmp", "278.bmp", "284.bmp"}:
            mask_array = (mask_array == 0).astype(np.float32)
        else:
            mask_array = (mask_array > 0).astype(np.float32)

        mask_tensor = torch.from_numpy(mask_array).unsqueeze(0)

        return image_tensor, mask_tensor, image_path.name


def create_dataloaders(batch_size=BATCH_SIZE):
    """Split data into train, validation, and test sets."""
    image_files = find_image_files(IMAGE_DIR)
    mask_files = find_image_files(MASK_DIR)

    image_names = {path.name for path in image_files}
    mask_names = {path.name for path in mask_files}

    if not image_files:
        raise RuntimeError(f"No images found in {IMAGE_DIR}")

    if image_names != mask_names:
        missing_masks = sorted(image_names - mask_names)
        missing_images = sorted(mask_names - image_names)

        raise RuntimeError(
            "Image-mask filenames do not match.\n"
            f"Missing masks: {missing_masks[:10]}\n"
            f"Missing images: {missing_images[:10]}"
        )

    full_dataset = TongueSegmentationDataset(image_files)

    total = len(full_dataset)
    train_size = int(total * 0.70)
    val_size = int(total * 0.15)
    test_size = total - train_size - val_size

    generator = torch.Generator().manual_seed(RANDOM_SEED)

    train_dataset, val_dataset, test_dataset = random_split(
        full_dataset,
        [train_size, val_size, test_size],
        generator=generator,
    )

    train_loader = DataLoader(
    train_dataset,
    batch_size=batch_size,
    shuffle=True,
    num_workers=0,
)

    val_loader = DataLoader(
    val_dataset,
    batch_size=batch_size,
    shuffle=False,
    num_workers=0,
)

    test_loader = DataLoader(
    test_dataset,
    batch_size=batch_size,
    shuffle=False,
    num_workers=0,
)

    print("=" * 55)
    print("TONGUE SEGMENTATION DATASET")
    print("=" * 55)
    print(f"Total images:     {total}")
    print(f"Training images:  {len(train_dataset)}")
    print(f"Validation:       {len(val_dataset)}")
    print(f"Test images:      {len(test_dataset)}")
    print(f"Image size:       {IMAGE_SIZE}")
    print(f"Batch size:       {BATCH_SIZE}")
    print("=" * 55)

    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    create_dataloaders()