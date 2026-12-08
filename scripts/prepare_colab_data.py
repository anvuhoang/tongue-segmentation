"""Unpack compressed tongue datasets from Google Drive into local Colab SSD.

Usage on Colab:
    python scripts/prepare_colab_data.py --drive-dir /content/drive/MyDrive/tongue-data --out-dir /content/data
"""
import argparse
import shutil
import tarfile
import zipfile
from pathlib import Path

PATTERNS = {
    "biohit": ["*biohit*"],
    "sm": ["*sm*tongue*", "*sm_*", "*sm-*"],
    "expert": ["*expert*"],
}
ARCHIVE_EXTS = {".zip", ".gz", ".tgz", ".tar"}


def find_archive(drive_dir: Path, name: str) -> Path:
    if not drive_dir.exists():
        raise FileNotFoundError(f"Drive directory not found: {drive_dir}")

    import fnmatch

    candidates = []
    for p in drive_dir.iterdir():
        if not p.is_file():
            continue
        lname = p.name.lower()
        if not (p.suffix.lower() in ARCHIVE_EXTS or lname.endswith(".tar.gz")):
            continue
        if any(fnmatch.fnmatch(lname, pat) for pat in PATTERNS[name]):
            candidates.append(p)

    if not candidates:
        existing = [p.name for p in drive_dir.iterdir()]
        raise FileNotFoundError(
            f"No archive matching {PATTERNS[name]} found in {drive_dir}. Found: {existing}"
        )
    return sorted(candidates)[0]


def unpack(archive_path: Path, target_dir: Path) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    lname = archive_path.name.lower()
    if lname.endswith(".zip"):
        with zipfile.ZipFile(archive_path, "r") as zf:
            zf.extractall(target_dir)
    elif lname.endswith((".tar.gz", ".tgz", ".tar", ".gz")):
        # SM-Tongue.gz is typically a gzipped tar archive
        mode = "r:gz" if lname.endswith((".gz", ".tgz")) else "r:"
        with tarfile.open(archive_path, mode) as tf:
            tf.extractall(target_dir)
    else:
        raise ValueError(f"Unsupported archive format: {archive_path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--drive-dir", default="/content/drive/MyDrive/tongue-data")
    ap.add_argument("--out-dir", default="/content/data")
    ap.add_argument("--datasets", nargs="+", default=["biohit", "sm", "expert"])
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    drive_dir = Path(args.drive_dir)
    out_dir = Path(args.out_dir)

    for name in args.datasets:
        dest = out_dir / name
        if dest.exists() and any(dest.iterdir()) and not args.force:
            print(f"[skip] {name}: already unpacked at {dest}")
            continue
        if dest.exists() and args.force:
            shutil.rmtree(dest)

        archive = find_archive(drive_dir, name)
        print(f"[unpack] {archive.name} -> {dest}")
        unpack(archive, dest)
    print("Done.")


if __name__ == "__main__":
    main()
