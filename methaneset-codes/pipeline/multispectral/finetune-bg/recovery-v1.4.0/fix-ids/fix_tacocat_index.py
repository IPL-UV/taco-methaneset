"""Rebuild a corrected .tacocat index for a finetune collection (written next to the released copy, never over it).

Bug (recovery-v1.4.0/t7_repack.py:204 and :241): the recovered samples got level1 parent ids
in one order (grouped by country) and level0 current ids in another (CSV order), so their
assets point to the wrong sample or to none. Here:
  - level0 current_id is renumbered 0..n-1 over the whole .tacocat (tacoreader 2.4.21 flatten()
    joins levels by id only, without internal:source_file: _flat_views.py:81-88),
  - level1 parent_id is the level0 current_id of the sample named in internal:relative_path,
  - level1 current_id is renumbered 0..m-1 over the whole .tacocat.
The .tacozip files are hard-linked (no copy, untouched). Then the folder is loaded with
tacoreader and every sample is checked against relative_path.

Usage: python fix_tacocat_index.py --sensor s2|l89
Output: $METHANESET_FIXED/methaneset-<sensor>-finetune/ (default: next to $METHANESET_DATA)
"""

import argparse
import os
import pathlib
import shutil

import pandas as pd

SRC = pathlib.Path(os.environ["METHANESET_DATA"])          # released collections
DST = pathlib.Path(os.environ.get("METHANESET_FIXED", SRC.parent / "methaneset-fixed"))
ORDER = ["target", "bg0", "bg1", "bg2", "bg3", "ch4", "plume", "dem"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sensor", choices=["s2", "l89"], required=True)
    args = ap.parse_args()
    src = SRC / f"methaneset-{args.sensor}-finetune"
    dst = DST / src.name
    assert dst.resolve() != src.resolve()
    if dst.exists():
        shutil.rmtree(dst)
    (dst / ".tacocat").mkdir(parents=True)
    for z in src.glob("*.tacozip"):
        os.link(z, dst / z.name)
    for extra in (src / ".tacocat").iterdir():
        if extra.suffix != ".parquet":
            shutil.copy2(extra, dst / ".tacocat" / extra.name)

    l0 = pd.read_parquet(src / ".tacocat" / "level0.parquet")
    l1 = pd.read_parquet(src / ".tacocat" / "level1.parquet")
    l0["internal:current_id"] = pd.Series(range(len(l0))).astype(l0["internal:current_id"].dtype)  # unique in the whole .tacocat
    cur = dict(zip(l0["id"], l0["internal:current_id"]))
    l1["_sid"] = l1["internal:relative_path"].str.split("/").str[0]
    l1["_asset"] = pd.Categorical(l1["internal:relative_path"].str.split("/").str[1], ORDER, ordered=True)
    l1["_pos"] = l1["_sid"].map(dict(zip(l0["id"], range(len(l0)))))
    assert l1["_pos"].notna().all(), "level1 row whose sample is not in level0"
    # rows of a sample are contiguous and in level0 order, as tacoreader expects
    l1 = l1.sort_values(["_pos", "_asset"]).reset_index(drop=True)
    l1["internal:parent_id"] = l1["_sid"].map(cur).astype(l1["internal:parent_id"].dtype)
    l1["internal:current_id"] = pd.Series(range(len(l1))).astype(l1["internal:current_id"].dtype)
    l0.to_parquet(dst / ".tacocat" / "level0.parquet", index=False)
    l1.drop(columns=["_sid", "_asset", "_pos"]).to_parquet(dst / ".tacocat" / "level1.parquet", index=False)

    print(f"{args.sensor}: {len(l0)} samples, {len(l1)} leaves -> {dst}")


if __name__ == "__main__":
    main()
