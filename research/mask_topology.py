"""Topology/edge statistics of masks per dataset (holes, extra components, boundary roughness)."""
import random, sys
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage
sys.path.insert(0, "research")
from audit_datasets import LAYOUT, list_files

ROOT = Path("C:/tongue-data")
for name, (idir, mdir) in LAYOUT.items():
    masks = list_files(ROOT/name/mdir); stems = sorted(masks); random.Random(1).shuffle(stems)
    comp, holes, small_comp, rough = [], [], [], []
    for s in stems[:400]:
        m = np.asarray(Image.open(masks[s]).convert("L")) > 127
        lab, n = ndimage.label(m)
        sizes = ndimage.sum(m, lab, range(1, n+1)) if n else []
        comp.append(n); small_comp.append(int(sum(1 for z in sizes if z < 0.01*m.sum())))
        bg_lab, bn = ndimage.label(~m)  # background components: >1 => holes (not touching main background)
        holes.append(max(bn-1, 0))
        # boundary roughness: perimeter px / sqrt(area) normalised (circle = 3.54)
        er = m ^ ndimage.binary_erosion(m); rough.append(er.sum()/np.sqrt(max(m.sum(), 1)))
    a = lambda v: np.array(v)
    print(f"{name:7s} n=400 | >1 comp: {np.mean(a(comp)>1):.1%} | masks with tiny islands(<1%): {np.mean(a(small_comp)>0):.1%} | masks with holes: {np.mean(a(holes)>0):.1%} | edge px/sqrt(area): median {np.median(rough):.2f} p90 {np.percentile(rough,90):.2f}")
