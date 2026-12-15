"""Fix the metadata inside the finetune .tacozip files (same bug as the .tacocat, see fix_tacocat_index.py).

Only the tail of each zip changes: METADATA/level0.parquet, METADATA/level1.parquet and the
TACO_HEADER that points to them. Every DATA/ entry stays at the same byte offset, so the
.tacocat offsets stay valid. Ids inside a zip are local (0..n-1), as in the original files.

Usage: python fix_tacozip_meta.py <in.tacozip> <out.tacozip>
"""

import io
import struct
import sys
import zipfile

import pandas as pd

ORDER = ["target", "bg0", "bg1", "bg2", "bg3", "ch4", "plume", "dem"]
META = ["METADATA/level0.parquet", "METADATA/level1.parquet", "COLLECTION.json"]


def data_offsets(path):
    out = {}
    with open(path, "rb") as f, zipfile.ZipFile(path) as zf:
        for i in zf.infolist():
            f.seek(i.header_offset + 26)
            n, m = struct.unpack("<HH", f.read(4))
            out[i.filename] = (i.header_offset + 30 + n + m, i.file_size)
    return out


def header(offs, size):
    body = struct.pack("<I", len(META)) + b"".join(struct.pack("<QQ", *offs[name]) for name in META)
    return body + b"\0" * (size - len(body))


def parquet(df):
    buf = io.BytesIO()
    df.to_parquet(buf, index=False)
    return buf.getvalue()


def fixed_metadata(zf):
    m0 = pd.read_parquet(io.BytesIO(zf.read(META[0])))
    m1 = pd.read_parquet(io.BytesIO(zf.read(META[1])))
    n0 = m0.copy()
    n0["internal:current_id"] = pd.Series(range(len(n0))).astype(m0["internal:current_id"].dtype)
    n1 = m1.copy()
    sid = n1["internal:relative_path"].str.split("/").str[0]
    pos = sid.map(dict(zip(n0["id"], range(len(n0)))))
    assert pos.notna().all(), "asset of a sample that is not in level0"
    n1["_pos"], n1["_a"] = pos, pd.Categorical(n1["internal:relative_path"].str.split("/").str[1], ORDER, ordered=True)
    n1 = n1.sort_values(["_pos", "_a"]).drop(columns=["_pos", "_a"]).reset_index(drop=True)
    n1["internal:parent_id"] = (n1["internal:relative_path"].str.split("/").str[0]
                                .map(dict(zip(n0["id"], n0["internal:current_id"]))).astype(m1["internal:parent_id"].dtype))
    n1["internal:current_id"] = pd.Series(range(len(n1))).astype(m1["internal:current_id"].dtype)
    # nothing but the ids may change
    for a, b, key in ((m0, n0, "id"), (m1, n1, "internal:relative_path")):
        cols = [c for c in a.columns if c not in ("internal:current_id", "internal:parent_id", key)]
        assert list(a.columns) == list(b.columns)
        assert a.set_index(key).sort_index()[cols].map(repr).equals(b.set_index(key).sort_index()[cols].map(repr))
    return parquet(n0), parquet(n1)


def write(src, dst, head, meta_bytes):
    with zipfile.ZipFile(src) as zin, zipfile.ZipFile(dst, "w", zipfile.ZIP_STORED, allowZip64=True) as zout:
        for info in zin.infolist():
            new = zipfile.ZipInfo(info.filename, info.date_time)
            # info.extra is the central-directory extra (zip64 offset past 2 GB); the original local
            # headers carry none, so none is written here or the DATA entries would move
            new.compress_type, new.external_attr = zipfile.ZIP_STORED, info.external_attr
            data = head if info.filename == "TACO_HEADER" else meta_bytes.get(info.filename) or zin.read(info.filename)
            zout.writestr(new, data)


def main():
    src, dst = sys.argv[1], sys.argv[2]
    old = data_offsets(src)
    with zipfile.ZipFile(src) as zf:
        head_old = zf.read("TACO_HEADER")
        names = [i.filename for i in zf.infolist()]
        l0, l1 = fixed_metadata(zf)
    assert names[0] == "TACO_HEADER" and names[-3:] == META, names[-3:]
    assert head_old == header(old, len(head_old)), "TACO_HEADER layout not understood: stop"
    meta = {META[0]: l0, META[1]: l1}
    write(src, dst, head_old, meta)                      # pass 1: learn the new tail offsets
    write(src, dst, header(data_offsets(dst), len(head_old)), meta)  # pass 2: real header
    new = data_offsets(dst)
    moved = [n for n in names if n.startswith("DATA/") and new[n] != old[n]]
    assert not moved, f"{len(moved)} DATA entries moved: stop"
    with zipfile.ZipFile(dst) as zf:
        assert zf.testzip() is None
        assert zf.read("TACO_HEADER") == header(new, len(head_old))
    print(f"ok {dst} | DATA entries unchanged {sum(n.startswith('DATA/') for n in names)}")


if __name__ == "__main__":
    main()
