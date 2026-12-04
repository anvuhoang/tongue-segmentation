"""Fixed splits (seed 0, 70/10/20), SM exact duplicates removed (keep lowest stem)."""
import csv, json, random, sys
from pathlib import Path
sys.path.insert(0, "research")
from audit_datasets import LAYOUT, list_files

root, out = Path("C:/tongue-data"), Path("research/splits"); out.mkdir(exist_ok=True)
dups = list(csv.DictReader(open("research/outputs/audit_duplicates.csv")))
drop = {(d["ds_b"], d["stem_b"]) for d in dups}  # b > a by construction
for name, (idir, mdir) in LAYOUT.items():
    imgs, masks = list_files(root/name/idir), list_files(root/name/mdir)
    stems = sorted(s for s in set(imgs) & set(masks) if (name, s) not in drop)
    random.Random(0).shuffle(stems)
    n = len(stems); a, b = int(.7*n), int(.8*n)
    sp = dict(train=stems[:a], val=stems[a:b], test=stems[b:])
    for k, v in sp.items():
        with open(out/f"{name}_{k}.txt", "w") as f: f.write("\n".join(sorted(v)))
    print(name, n, {k: len(v) for k, v in sp.items()})
