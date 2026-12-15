"""Check a finetune index as tacoreader reads it: every sample must get its own 8 assets.

The truth is internal:relative_path ("<sample id>/<asset>"), whose offsets were checked
against the zip entries in compute_snr_relpath.py.

Usage: python verify_tacocat.py <path to .tacocat folder>
"""

import re
import sys

import pandas as pd
import tacoreader

tacocat = sys.argv[1].rstrip("/")
tacoreader.use("pandas")
flat = tacoreader.load(tacocat).flatten()
l1 = pd.read_parquet(tacocat + "/level1.parquet")
truth = {(p.split("/")[0], p.split("/")[1]): (int(o), f)
         for p, o, f in zip(l1["internal:relative_path"], l1["internal:offset"], l1["internal:source_file"])}

off = flat["gdal_vsi"].map(lambda v: int(re.search(r"/vsisubfile/(\d+)_", v).group(1)))
fil = flat["gdal_vsi"].map(lambda v: v.rsplit("/", 1)[-1])
want = [truth.get((s, a)) for s, a in zip(flat["l0:id"], flat["l1:id"])]
right = pd.Series([w == (o, f) for w, o, f in zip(want, off, fil)])
per = flat.assign(right=right.values).groupby("l0:id").agg(n=("l1:id", "size"), ok=("right", "all"))
l0 = pd.read_parquet(tacocat + "/level0.parquet")
print(f"{tacocat}\n  samples in level0 {len(l0)} | loaded {len(per)} | with exactly 8 assets {(per.n == 8).sum()} "
      f"| all assets their own {(per.ok & (per.n == 8)).sum()} | wrong {(~per.ok).sum()}")
