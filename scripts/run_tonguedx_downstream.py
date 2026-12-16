"""Downstream check on TongueDx2: does mask quality change clinical-sign F1?

Stage 1 (cached): train/load SDGSAM2 (BioHit source), predict tongue masks on
TongueDx2 `origin/`, and build four 256x256 input sets:
    raw        full image (letterboxed)
    box        crop to SDGSAM2 mask bbox, no masking
    mobilesam  Dr. Tongue's released `seg/` image (YOLO box + zero-shot MobileSAM)
    sdgsam2    SDGSAM2 bbox crop + mask applied
Stage 2: ResNet50 on the official 5 folds, evaluated on test.csv; F1 per sign.

Caveat: `mobilesam` uses the crop produced by the authors' YOLO box, `box` and
`sdgsam2` use SDGSAM2's own bbox, so crop extent differs slightly.

Usage (Colab):
    python scripts/run_tonguedx_downstream.py --tdx-root /content/TongueDx2/release \
        --data-root /content/data --out-dir /content/drive/MyDrive/tongue-results/tdx
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, TensorDataset
from torchvision.models import resnet50
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.eval_qualitative_and_stats import train_sdgsam2
from scripts.run_phase2_sdg import build_sam2_lora, keep_largest_cc
from src.models.sdg_sam2 import SDGSAM2
from src.utils.repro import seed_everything

LABELS = ["TonguePale", "TipSideRed", "Spot", "Ecchymosis", "Crack", "Toothmark", "FurThick", "FurYellow"]
CONDS = ["raw", "box", "mobilesam", "sdgsam2"]
OUT = 256


def to_square(arr: np.ndarray) -> np.ndarray:
    """Pad HxWx3 uint8 to square (black) and resize to OUT."""
    h, w = arr.shape[:2]
    s = max(h, w)
    canvas = np.zeros((s, s, 3), dtype=np.uint8)
    canvas[(s - h) // 2:(s - h) // 2 + h, (s - w) // 2:(s - w) // 2 + w] = arr
    return np.asarray(Image.fromarray(canvas).resize((OUT, OUT), Image.Resampling.BILINEAR))


def letterbox(im: Image.Image, size: int):
    w, h = im.size
    sc = size / max(w, h)
    nw, nh = max(1, round(w * sc)), max(1, round(h * sc))
    r = im.resize((nw, nh), Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (size, size))
    canvas.paste(r, ((size - nw) // 2, (size - nh) // 2))
    return np.asarray(canvas)


def load_sdgsam2(args, device):
    lora = build_sam2_lora(args.sam2_ckpt, args.sam2_cfg, 8, device)
    model = SDGSAM2(lora, use_freq=True, use_auto_prompt=True, use_boundary=True).to(device)
    ck = Path(args.out_dir) / "sdgsam2_biohit.pt"
    if ck.exists():
        model.load_state_dict(torch.load(ck, map_location=device))
        print(f"Loaded {ck}")
    else:
        model = train_sdgsam2(args.data_root, args.sam2_ckpt, args.sam2_cfg, args.epochs, device)
        torch.save(model.state_dict(), ck)
    return model.eval()


@torch.no_grad()
def build_inputs(args, df, model, device):
    out = Path(args.out_dir)
    paths = {c: out / f"inputs_{c}.npy" for c in CONDS}
    if all(p.exists() for p in paths.values()):
        return {c: np.load(p, mmap_mode="r") for c, p in paths.items()}
    arrs = {c: np.zeros((len(df), OUT, OUT, 3), dtype=np.uint8) for c in CONDS}
    use_amp = device.type == "cuda"
    for i, rel in enumerate(tqdm(df["image_path"], desc="stage1")):
        im = Image.open(Path(args.tdx_root) / "origin" / rel).convert("RGB")
        lb = letterbox(im, 1024)
        x = torch.from_numpy(lb.astype(np.float32) / 255.0).permute(2, 0, 1)[None].to(device)
        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = model(x)["logits"]
        m = keep_largest_cc((torch.sigmoid(logits.float())[0, 0] > 0.5).cpu().numpy())
        ys, xs = np.where(m)
        if len(ys) < 50:
            y0, y1, x0, x1 = 0, 1024, 0, 1024
        else:
            pad = int(0.1 * max(ys.max() - ys.min(), xs.max() - xs.min()))
            y0, y1 = max(0, ys.min() - pad), min(1024, ys.max() + pad + 1)
            x0, x1 = max(0, xs.min() - pad), min(1024, xs.max() + pad + 1)
        arrs["raw"][i] = to_square(lb)
        arrs["box"][i] = to_square(lb[y0:y1, x0:x1])
        arrs["sdgsam2"][i] = to_square((lb * m[..., None])[y0:y1, x0:x1])
        seg = Image.open(Path(args.tdx_root) / "seg" / rel).convert("RGB")
        arrs["mobilesam"][i] = to_square(np.asarray(seg))
    for c, a in arrs.items():
        np.save(paths[c], a)
    return arrs


MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def to_tensor(a):
    t = torch.from_numpy(np.ascontiguousarray(a)).permute(0, 3, 1, 2).float() / 255.0
    return (t - MEAN) / STD


def predict(model, x, device, bs=64):
    model.eval()
    ps = []
    with torch.no_grad():
        for i in range(0, len(x), bs):
            ps.append(torch.sigmoid(model(x[i:i + bs].to(device))).cpu())
    return torch.cat(ps).numpy()


def macro_f1(y, p):
    return np.array([f1_score(y[:, k], p[:, k] > 0.5, zero_division=0) for k in range(y.shape[1])]) * 100


def run_fold(args, cond, arr, idx, y, tr, va, te, fold, seed, device):
    seed_everything(seed, deterministic=False)
    net = resnet50(weights="IMAGENET1K_V2")
    net.fc = nn.Linear(net.fc.in_features, len(LABELS))
    net = net.to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-4, weight_decay=1e-4)
    xtr, ytr = to_tensor(arr[tr]), torch.from_numpy(y[tr]).float()
    xva, xte = to_tensor(arr[va]), to_tensor(arr[te])
    loader = DataLoader(TensorDataset(xtr, ytr), batch_size=32, shuffle=True)
    best, best_state = -1, None
    for ep in range(args.cls_epochs):
        net.train()
        for xb, yb in loader:
            if np.random.rand() < 0.5:
                xb = xb.flip(-1)
            loss = nn.functional.binary_cross_entropy_with_logits(net(xb.to(device)), yb.to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
        v = macro_f1(y[va], predict(net, xva, device)).mean()
        if v > best:
            best, best_state = v, {k: t.detach().cpu().clone() for k, t in net.state_dict().items()}
    net.load_state_dict(best_state)
    return macro_f1(y[te], predict(net, xte, device))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tdx-root", required=True, help="TongueDx2/release")
    ap.add_argument("--data-root", default="/content/data")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--sam2-ckpt", default="checkpoints/sam2.1_hiera_small.pt")
    ap.add_argument("--sam2-cfg", default="configs/sam2.1/sam2.1_hiera_s.yaml")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--cls-epochs", type=int, default=15)
    ap.add_argument("--folds", nargs="+", type=int, default=[1, 2, 3, 4, 5])
    args = ap.parse_args()
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    lists = Path(args.tdx_root) / "list"
    frames = {"test": pd.read_csv(lists / "test.csv")}
    for f in range(1, 6):
        frames[f"train{f}"] = pd.read_csv(lists / f"train_fold{f}.csv")
        frames[f"val{f}"] = pd.read_csv(lists / f"val_fold{f}.csv")
    allp = pd.concat(frames.values())["image_path"].drop_duplicates().reset_index(drop=True)
    df = pd.DataFrame({"image_path": allp})
    pos = {p: i for i, p in enumerate(df["image_path"])}
    labels = pd.concat(frames.values()).drop_duplicates("image_path").set_index("image_path")[LABELS]
    y = labels.loc[df["image_path"]].values.astype(np.float32)
    ids = {k: np.array([pos[p] for p in v["image_path"]]) for k, v in frames.items()}

    model = load_sdgsam2(args, device)
    inputs = build_inputs(args, df, model, device)
    del model
    torch.cuda.empty_cache()

    rows = []
    for cond in CONDS:
        for f in args.folds:
            f1 = run_fold(args, cond, inputs[cond], None, y, ids[f"train{f}"], ids[f"val{f}"],
                          ids["test"], f, f, device)
            row = {"condition": cond, "fold": f, **dict(zip(LABELS, f1)), "avg": f1.mean()}
            rows.append(row)
            print(cond, f, f"Toothmark={row['Toothmark']:.2f} TipSideRed={row['TipSideRed']:.2f} avg={row['avg']:.2f}")
            pd.DataFrame(rows).to_csv(Path(args.out_dir) / "tonguedx_downstream_f1.csv", index=False)
    summ = pd.DataFrame(rows).groupby("condition")[LABELS + ["avg"]].agg(["mean", "std"]).round(2)
    print(summ.T)


if __name__ == "__main__":
    main()
