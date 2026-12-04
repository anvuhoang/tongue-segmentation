"""Montage of random image+mask-contour samples per dataset for visual annotation check."""
import random, sys
import numpy as np
from PIL import Image
from scipy import ndimage  # noqa
sys.path.insert(0, "research")
from audit_datasets import LAYOUT, list_files
from pathlib import Path

root, out = Path("C:/tongue-data"), Path("research/outputs"); out.mkdir(exist_ok=True)
T = 256
for name, (idir, mdir) in LAYOUT.items():
    imgs, masks = list_files(root/name/idir), list_files(root/name/mdir)
    stems = sorted(set(imgs) & set(masks)); random.Random(0).shuffle(stems)
    tiles = []
    for s in stems[:12]:
        im = Image.open(imgs[s]).convert("RGB"); m = np.asarray(Image.open(masks[s]).convert("L")) > 127
        im = im.resize((T, T)); m = np.asarray(Image.fromarray(m.astype(np.uint8)*255).resize((T, T), Image.NEAREST)) > 127
        a = np.asarray(im).copy(); edge = m ^ ndimage.binary_erosion(m, iterations=2)
        a[edge] = (0, 255, 0); tiles.append(a)
    rows = [np.hstack(tiles[i:i+4]) for i in range(0, 12, 4)]
    Image.fromarray(np.vstack(rows)).save(out/f"montage_{name}.png")
