"""Load one .tacozip with tacoreader and check every sample gets its own 8 assets.

Truth: the zip entry DATA/<sample id>/<asset>, read from the zip itself, and the
offsets of the published .tacocat for the same file.

Usage: python verify_tacozip.py <file.tacozip> <.tacocat folder>
"""

import os
import re
import struct
import sys
import zipfile

import pandas as pd
import tacoreader

path, tacocat = sys.argv[1], sys.argv[2]
tacoreader.use("pandas")
offs = {}
with open(path, "rb") as f, zipfile.ZipFile(path) as zf:
    for i in zf.infolist():
        f.seek(i.header_offset + 26)
        n, m = struct.unpack("<HH", f.read(4))
        offs[i.filename] = i.header_offset + 30 + n + m
flat = tacoreader.load(path).flatten()
got = flat["gdal_vsi"].map(lambda v: int(re.search(r"/vsisubfile/(\d+)_", v).group(1)))
want = [offs.get(f"DATA/{s}/{a}") for s, a in zip(flat["l0:id"], flat["l1:id"])]
right = pd.Series([g == w for g, w in zip(got, want)])
per = flat.assign(ok=right.values).groupby("l0:id").agg(n=("l1:id", "size"), ok=("ok", "all"))
n_samples = len({p.split("/")[1] for p in offs if p.startswith("DATA/")})
cat = pd.read_parquet(os.path.join(tacocat, "level1.parquet"))
cat = cat[cat["internal:source_file"] == os.path.basename(path)]
cat_ok = all(offs.get(f"DATA/{p}") == o for p, o in zip(cat["internal:relative_path"], cat["internal:offset"]))
good = int((per.ok & (per.n == 8)).sum())
print(f"{os.path.basename(path)}: samples in zip {n_samples} | loaded {len(per)} | own 8 assets {good} "
      f"| .tacocat offsets match {cat_ok} | {'OK' if good == n_samples and cat_ok else 'FAIL'}")
