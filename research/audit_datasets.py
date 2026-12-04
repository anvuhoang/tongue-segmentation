"""Audit the 3 tongue datasets that have masks (BioHit, Tongue-Expert, SM-Tongue).

Per dataset: pairing by file stem, image sizes, mask value set, foreground ratio,
mask/image size mismatch, and a perceptual hash (dHash) for duplicate detection
within and across datasets.

Run:  python -I research/audit_datasets.py --root C:/tongue-data --out research/outputs
"""
import argparse
import csv
import json
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image

# (image dir, mask dir) relative to <root>/<name>; filled in after inspecting the archives
LAYOUT = {
    "biohit": ("TongeImageDataset/dataset", "TongeImageDataset/groundtruth/mask"),
    "expert": ("TongueImage/Raw", "TongueImage/Mask"),
    "sm": ("SM-Tongue-2155-anonymized/images", "SM-Tongue-2155-anonymized/masks"),
}
EXT = {".png", ".jpg", ".jpeg", ".bmp"}


def dhash(img, size=16):
    g = img.convert("L").resize((size + 1, size), Image.BILINEAR)
    a = np.asarray(g, dtype=np.int16)
    return (a[:, 1:] > a[:, :-1]).flatten()


def process(args):
    name, ip, mp = args
    try:
        with Image.open(ip) as im:
            im.load()
            w, h = im.size
            mode = im.mode
            hv = dhash(im)
        with Image.open(mp) as m:
            m.load()
            mw, mh = m.size
            ma = np.asarray(m.convert("L"))
        vals = np.unique(ma)
        fg = float((ma > 127).mean())
        return dict(dataset=name, stem=ip.stem, img_path=str(ip), w=w, h=h, mode=mode,
                    mask_w=mw, mask_h=mh, size_match=(w, h) == (mw, mh),
                    n_mask_values=len(vals), mask_values=",".join(map(str, vals[:8])),
                    fg_ratio=fg, hash="".join("1" if b else "0" for b in hv))
    except Exception as e:  # keep going, record the failure
        return dict(dataset=name, stem=ip.stem, img_path=str(ip), error=repr(e))


def list_files(d):
    return {p.stem: p for p in Path(d).iterdir() if p.suffix.lower() in EXT}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="C:/tongue-data")
    ap.add_argument("--out", default="research/outputs")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    jobs, pairing = [], {}
    for name, (idir, mdir) in LAYOUT.items():
        imgs, masks = list_files(Path(a.root) / name / idir), list_files(Path(a.root) / name / mdir)
        common = sorted(set(imgs) & set(masks))
        pairing[name] = dict(images=len(imgs), masks=len(masks), paired=len(common),
                             images_without_mask=len(set(imgs) - set(masks)),
                             masks_without_image=len(set(masks) - set(imgs)))
        jobs += [(name, imgs[s], masks[s]) for s in common]
    print(json.dumps(pairing, indent=1))

    with Pool() as p:
        rows = p.map(process, jobs, chunksize=16)
    errs = [r for r in rows if "error" in r]
    rows = [r for r in rows if "error" not in r]

    with open(out / "audit_per_image.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[k for k in rows[0] if k != "hash"])
        w.writeheader()
        for r in rows:
            w.writerow({k: v for k, v in r.items() if k != "hash"})

    # duplicates: Hamming distance on 256-bit dHash (<=10 bits ~ near-duplicate)
    H = np.array([[c == "1" for c in r["hash"]] for r in rows], dtype=bool)
    names = np.array([r["dataset"] for r in rows])
    stems = [r["stem"] for r in rows]
    dups = []
    for i in range(len(rows)):
        d = (H[i + 1:] != H[i]).sum(1)
        for j in np.nonzero(d <= 10)[0]:
            j += i + 1
            dups.append((names[i], stems[i], names[j], stems[j], int(d[j - i - 1])))
    with open(out / "audit_duplicates.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["ds_a", "stem_a", "ds_b", "stem_b", "hamming"])
        w.writerows(dups)

    summary = {}
    for name in LAYOUT:
        rs = [r for r in rows if r["dataset"] == name]
        if not rs:
            continue
        fg = np.array([r["fg_ratio"] for r in rs])
        summary[name] = dict(
            **pairing[name],
            sizes=Counter(f'{r["w"]}x{r["h"]}' for r in rs).most_common(5),
            modes=dict(Counter(r["mode"] for r in rs)),
            size_mismatch=sum(not r["size_match"] for r in rs),
            non_binary_masks=sum(r["n_mask_values"] > 2 for r in rs),
            mask_value_sets=Counter(r["mask_values"] for r in rs).most_common(3),
            fg_ratio=dict(min=float(fg.min()), p5=float(np.percentile(fg, 5)),
                          median=float(np.median(fg)), p95=float(np.percentile(fg, 95)),
                          max=float(fg.max())),
            empty_masks=int((fg == 0).sum()),
            dup_pairs_within=sum(1 for d in dups if d[0] == name and d[2] == name),
        )
    cross = Counter(f"{a}-{b}" for a, _, b, _, _ in dups if a != b)
    summary["cross_dataset_near_duplicates"] = dict(cross)
    summary["errors"] = [(e["dataset"], e["stem"], e["error"]) for e in errs][:20]
    (out / "audit_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
