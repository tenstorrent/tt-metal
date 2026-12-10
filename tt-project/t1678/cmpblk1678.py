#!/usr/bin/env python3
"""cmpblk1678.py: task 1678's per-block compare of forward 1, device against the authors' code on CPU (fp32).

  cmpblk1678.py --ref <ref folder> --dev S=<dir> [--dev O=<dir>] --out <json>
  cmpblk1678.py --selftest

Reference folder (ref1678.py): E.npy, B00..B49.npy fp32 [rows, sampled channels]; R00, R12, R24, R36, R49.npy fp32
[rows 0::16, all channels]; idx-text/video/audio.npy (the transformer call's index tensors); meta.json.
Device folder: the same names, bf16 bit patterns as int16 (decoded as tt-project/t1306/read1306.py:49-52), rows of the
device's joint stream (only the first logical_n are read).

Rows: the authors' joint stream is [text | reference pictures | sound | video]; the video rows are
idx-video[picture_rows:], 1008 a latent frame. Device row = reference row unless the device folder holds index
tensors of its own that differ (then paired as tt-project/t1306/ref1306.py:698-704).

The rule is RULE-1678.md's, unchanged: pools are latent frames 12-42 (decides), 0-11, 43-71; E must read 0.99 or more
in 12-42, else 'before the blocks'; 'the block' is the first block whose PCC in 12-42 is more than 0.03 under the
block before it (block 0: under E), read on arm S; else 'no single block'. numpy only, at most 4 threads.
"""
import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True
for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    try:
        _v = int(os.environ.get(_name, "4"))
    except ValueError:
        _v = 4
    os.environ[_name] = str(max(1, min(4, _v)))

import numpy as np  # noqa: E402

MARGIN = 0.03
E_MIN = 0.99
POOLS = (("12-42", 12, 42), ("0-11", 0, 11), ("43-71", 43, 71))
DECIDES = "12-42"
NBLOCKS = 50
KEPT = (0, 12, 24, 36, 49)
STRIDE = 16


def real(x):  # the device's bf16 bit patterns (int16) as fp32, exactly; anything else as fp32
    if x.dtype in (np.int16, np.uint16):
        return (np.ascontiguousarray(x).view(np.uint16).astype(np.uint32) << 16).view(np.float32)
    return x.astype(np.float32, copy=False)


def read_json(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return {}


def load_idx(folder, name):
    for f in (f"idx-{name}.npy", f"layout-{name}_indices.npy", f"in_{name}_indices.npy"):
        if (folder / f).exists():
            return np.load(folder / f, allow_pickle=False).reshape(-1).astype(np.int64)
    return None


def table2(path):  # a saved table as [rows, channels], not read into memory
    x = np.load(path, mmap_mode="r", allow_pickle=False)
    return x.reshape(-1, x.shape[-1])


def ref_layout(ref):
    """The reference's rows of each pool, from its index tensors (or the row ranges in its meta.json)."""
    meta = read_json(ref / "meta.json")
    n = int(meta.get("logical_n") or table2(ref / "E.npy").shape[0])
    per, n_pic = int(meta.get("rows_per_frame", 1008)), int(meta.get("picture_rows", 2016))
    video, how = load_idx(ref, "video"), "idx-video.npy"
    if video is None:
        rows = meta.get("rows", {})
        if "pictures" not in rows or "video" not in rows:
            raise SystemExit(f"{ref}: neither idx-video.npy nor row ranges in meta.json")
        video, how = np.concatenate([np.arange(*rows["pictures"]), np.arange(*rows["video"])]), "meta.json row ranges"
    frames = (len(video) - n_pic) // per
    if frames * per + n_pic != len(video) or frames <= POOLS[-1][2]:
        raise SystemExit(f"{ref}: {len(video)} video rows are not {n_pic} picture rows + whole frames of {per} "
                         f"(at least {POOLS[-1][2] + 1})")
    pools = {name: video[n_pic + f0 * per:n_pic + (f1 + 1) * per] for name, f0, f1 in POOLS}
    pools["pictures"] = video[:n_pic]
    used = np.zeros(n, dtype=bool)
    used[video] = True
    pools["rest"] = np.flatnonzero(~used)
    alt = np.full(n, -1, dtype=np.int64)  # the device row of each row if its stream were [pictures | video] alone
    alt[video] = np.arange(len(video))
    first = int(video[n_pic])
    return n, pools, alt, dict(rows=n, rows_per_frame=per, picture_rows=n_pic, latent_frames=frames, source=how,
                               first_video_row=first, first_picture_row=int(video[0]))


def dev_rows(ref, dev, n):
    """Device row of each reference row: the same row, unless the device folder's own index tensors differ."""
    names = ("text", "video", "audio")
    c, d = [load_idx(ref, x) for x in names], [load_idx(dev, x) for x in names]
    same = np.arange(n, dtype=np.int64)
    if any(x is None for x in c) or any(x is None for x in d):
        return same, "same row (the device folder holds no index tensors: not checked)"
    if any(x.shape != y.shape for x, y in zip(c, d)):
        return same, f"same row; WARNING: index tensors differ in size {[(len(x), len(y)) for x, y in zip(c, d)]}"
    if all(np.array_equal(x, y) for x, y in zip(c, d)):
        return same, "same row (the device's index tensors equal the reference's)"
    dev_of = np.full(n, -1, dtype=np.int64)
    for x, y in zip(c, d):
        dev_of[x] = y
    if (dev_of < 0).any():
        return same, "same row; WARNING: the device's index tensors differ and do not cover every row"
    return dev_of, "paired by the two sides' index tensors (they differ)"


def measure(r, d):
    r, d = r.astype(np.float64).ravel(), d.astype(np.float64).ravel()
    n = r.size
    if n == 0:
        return None
    bad = int(n - np.isfinite(d).sum())
    if bad:
        return dict(pcc=None, rel=None, rms_ref=float(np.sqrt(r @ r / n)), rms_dev=None, n=n, nonfinite=bad)
    e = d - r
    rr, dd = float(r @ r), float(d @ d)
    cov = float(r @ d) / n - r.sum() / n * d.sum() / n
    var = (rr / n - (r.sum() / n) ** 2) * (dd / n - (d.sum() / n) ** 2)
    return dict(pcc=float(cov / np.sqrt(var)) if var > 0 else None, rel=float(np.sqrt(float(e @ e) / max(rr, 1e-30))),
                rms_ref=float(np.sqrt(rr / n)), rms_dev=float(np.sqrt(dd / n)), n=n)


def point(ref, dev, name, pools, dev_of, limit, stride=1):
    """One saved point of both sides, per pool. stride 16: the files hold rows 0::16 of the stream."""
    rp, dp = ref / f"{name}.npy", dev / f"{name}.npy"
    if not rp.exists() or not dp.exists():
        return None
    r, d = table2(rp), table2(dp)
    if r.shape[1] != d.shape[1]:
        return {"error": f"channels differ: reference {list(r.shape)}, device {list(d.shape)}"}
    out = {}
    for pool, rows in pools.items():
        dr = dev_of[rows] if rows.max(initial=-1) < len(dev_of) else rows
        keep = (rows % stride == 0) & (dr >= 0) & (dr % stride == 0) & (dr < limit)
        ri, di = rows[keep] // stride, dr[keep] // stride
        ok = (ri < r.shape[0]) & (di < d.shape[0])
        m = measure(np.asarray(r[ri[ok]]), real(np.asarray(d[di[ok]])))
        if m is not None:
            m["rows"] = int(ok.sum())
            out[pool] = m
    return out


def pcc_of(p, pool=DECIDES):
    return None if not p or pool not in p else p[pool].get("pcc")


def verdict(e, b):
    """RULE-1678.md, ends 2 and 3. e: PCC of E in frames 12-42; b: {block: PCC in frames 12-42} of the blocks read."""
    have = [k for k in range(NBLOCKS) if b.get(k) is not None]
    v = dict(margin=MARGIN, e_min=E_MIN, E=e, missing=[k for k in range(NBLOCKS) if b.get(k) is None], falls=[])
    prev, prev_name, last = e, "E", -1
    for k in have:
        if prev is not None:
            v["falls"].append(dict(k=k, fall=prev - b[k], pcc=b[k], prev=prev_name,
                                   missing_between=list(range(last + 1, k))))
        prev, prev_name, last = b[k], f"B{k:02d}", k
    over = [f for f in v["falls"] if f["fall"] > MARGIN]
    v["over_margin"] = [f["k"] for f in over]
    if e is None:
        v.update(word="not readable", text="E is not on both sides (or not finite): the rule cannot be read")
    elif e < E_MIN:
        v.update(word="before the blocks",
                 text=f"before the blocks: the rows entering block 0 read {e:.4f} in frames 12-42, under {E_MIN}")
    elif over:
        f = over[0]
        gap = f["missing_between"]
        v.update(word="the block", k=f["k"], fall=f["fall"], ambiguous=bool(gap), later=[x["k"] for x in over[1:]])
        v["text"] = (f"the block: block {f['k']} reads {f['pcc']:.4f} in frames 12-42, {f['fall']:.4f} under "
                     f"{f['prev']}" + (f" (or a block not saved before it: {gap})" if gap else "")
                     + (f"; later falls over {MARGIN}: blocks {v['later']}" if v["later"] else ""))
    elif not have:
        v.update(word="not readable", text="no block is on both sides: the rule cannot be read")
    else:
        big = max(v["falls"], key=lambda f: f["fall"])
        whole = e - b[have[-1]]
        count, carried = 0, 0.0
        for f in sorted(v["falls"], key=lambda f: -f["fall"]):
            if whole <= 0 or carried >= whole / 2 or f["fall"] <= 0:
                break
            carried += f["fall"]
            count += 1
        v.update(word="no single block", largest_k=big["k"], largest_fall=big["fall"], whole_fall=whole,
                 half_count=count, last_block=have[-1])
        v["text"] = (f"no single block: the largest single fall is {big['fall']:.4f} at block {big['k']}; {count} "
                     f"blocks carry half of the whole fall of {whole:.4f} (E {e:.4f} to B{have[-1]:02d} "
                     f"{b[have[-1]]:.4f})" + (f"; blocks not read: {v['missing']}" if v["missing"] else ""))
    return v


def fmt(x):
    return "   -   " if x is None else f"{x:7.4f}"


def run(ref, devs, out_path, quiet=False):
    ref = Path(ref)
    n, pools, alt, lay = ref_layout(ref)
    res = dict(task=1678, ref=str(ref), layout=lay, pools=[p[0] for p in POOLS] + ["pictures", "rest"],
               rule=dict(margin=MARGIN, e_min=E_MIN, decides=DECIDES, file="tt-project/t1678/RULE-1678.md"),
               arms={}, verdicts={})
    lines = []
    for label, folder in devs:
        dev = Path(folder)
        dev_of, how = dev_rows(ref, dev, n)
        ln = read_json(dev / "meta.json").get("logical_n")
        ln = int(np.asarray(ln).reshape(-1)[0]) if ln is not None else None
        arm = dict(dir=str(dev), mapping=how, logical_n=ln, notes=[], B={}, R={})
        if ln is not None and ln != n:
            arm["notes"].append(f"WARNING: the device's logical_n is {ln}, the reference has {n} rows")
        limit = ln if ln is not None else np.iinfo(np.int64).max
        arm["E"] = point(ref, dev, "E", pools, dev_of, limit)
        for k in range(NBLOCKS):
            p = point(ref, dev, f"B{k:02d}", pools, dev_of, limit)
            if p is not None:
                arm["B"][f"{k:02d}"] = p
        for k in KEPT:
            p = point(ref, dev, f"R{k:02d}", pools, dev_of, limit, stride=STRIDE)
            if p is not None:
                arm["R"][f"{k:02d}"] = p
        # frames 12-42 again as if the device's rows were [pictures | video] alone (the velocity's order): a wrong
        # row order shows here as the higher number
        a_alt = point(ref, dev, "E", {DECIDES: pools[DECIDES]}, alt, limit)
        arm["E_alt_rows_pcc"] = pcc_of(a_alt)
        e, e_alt = pcc_of(arm["E"]), arm["E_alt_rows_pcc"]
        if e is not None and e_alt is not None and e_alt > e + 0.2:
            arm["notes"].append(f"WARNING: E reads {e:.4f} on the index tensors' rows and {e_alt:.4f} with device "
                                f"rows [pictures | video]: the row order is in doubt")
        res["arms"][label] = arm
        res["verdicts"][label] = verdict(e, {k: pcc_of(arm["B"].get(f"{k:02d}")) for k in range(NBLOCKS)})
        lines.append(f"arm {label}: {dev}; rows: {how}; E in 12-42 {fmt(e).strip()} "
                     f"(with device rows [pictures | video]: {fmt(e_alt).strip()})")
        lines += [f"arm {label}: {x}" for x in arm["notes"]]
    labels = [x[0] for x in devs]
    rule_arm = "S" if "S" in labels else labels[0]
    res["rule_arm"], res["verdict"] = rule_arm, res["verdicts"][rule_arm]
    # the table: PCC per pool and the fall in 12-42 against the block read before it
    names = [p[0] for p in POOLS]
    lines.append("k   | " + " | ".join(f"{x}: " + " ".join(f"{p:>7}" for p in names) + "    fall" for x in labels))
    for k in range(-1, NBLOCKS):
        name = "E" if k < 0 else f"B{k:02d}"
        cells = []
        for x in labels:
            arm = res["arms"][x]
            p = arm["E"] if k < 0 else arm["B"].get(f"{k:02d}")
            fall = next((f["fall"] for f in res["verdicts"][x]["falls"] if f["k"] == k), None)
            mark = "*" if fall is not None and fall > MARGIN else " "
            cells.append(" " * (len(x) + 2) + " ".join(fmt(pcc_of(p, q)) for q in names) + " " + fmt(fall) + mark)
        lines.append(f"{name:<3} | " + " | ".join(cells))
    for x in labels:  # the sample against the whole: sampled channels of all rows (B), all channels of rows 0::16 (R)
        arm = res["arms"][x]
        row = [f"B{k:02d} {fmt(pcc_of(arm['B'].get(f'{k:02d}'))).strip()}/{fmt(pcc_of(arm['R'].get(f'{k:02d}'))).strip()}"
               for k in KEPT]
        lines.append(f"arm {x}, 12-42, channel sample / all channels on every {STRIDE}th row: " + ", ".join(row))
    for x in labels:
        if x != rule_arm:
            lines.append(f"arm {x} (beside): {res['verdicts'][x]['text']}")
    lines.append(f"VERDICT (arm {rule_arm}): {res['verdict']['text']}")
    res["table"] = lines
    if not quiet:
        print("\n".join(lines), flush=True)
    if out_path:
        tmp = Path(str(out_path) + ".tmp")
        tmp.write_text(json.dumps(res, indent=1) + "\n")
        os.replace(tmp, out_path)
    return res


# ---- self-test: small made-up folders ----
def to_bits(x):  # fp32 as bf16 bit patterns (round to nearest even), int16
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32).astype(np.uint64)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16).view(np.int16)


def synth(root, plant=None, slow=False, bad_e=False, drop=()):
    rng = np.random.default_rng(1678)
    n_text, n_pic, n_aud, per, frames, ch, pad = 40, 32, 10, 16, 72, 32, 46
    v0 = n_text + n_pic + n_aud
    n = v0 + frames * per
    ref, arms = root / "ref", {"S": root / "S", "O": root / "O"}
    for d in (ref, *arms.values()):
        d.mkdir(parents=True)
    np.save(ref / "idx-text.npy", np.arange(n_text))
    np.save(ref / "idx-audio.npy", np.arange(n_text + n_pic, v0))
    np.save(ref / "idx-video.npy", np.concatenate([np.arange(n_text, n_text + n_pic), np.arange(v0, n)]))
    (ref / "meta.json").write_text(json.dumps(dict(logical_n=n, picture_rows=n_pic, rows_per_frame=per,
                                                   latent_frames=frames, done=True)))
    for d in arms.values():
        (d / "meta.json").write_text(json.dumps(dict(logical_n=[n], dtype="int16")))
    mid = np.arange(v0 + 12 * per, v0 + 43 * per)
    h = rng.standard_normal((n, ch)).astype(np.float32)
    for k in range(-1, NBLOCKS):
        name = "E" if k < 0 else f"B{k:02d}"
        if k >= 0:
            h = (0.9 * h + 0.5 * rng.standard_normal((n, ch))).astype(np.float32)
        np.save(ref / f"{name}.npy", h[:, 0:ch:4])
        if k in KEPT:
            np.save(ref / f"R{k:02d}.npy", h[0::STRIDE])
        for label, d in arms.items():
            s = 0.02 + (0.012 * (k + 1) if slow and label == "S" else 0.0)
            x = h + (s * h.std() * rng.standard_normal((n, ch))).astype(np.float32)
            if label == "S" and ((plant is not None and k >= plant) or bad_e):
                x[mid] += (0.5 * h.std() * rng.standard_normal((len(mid), ch))).astype(np.float32)
            x = np.concatenate([x, 7 * rng.standard_normal((pad, ch)).astype(np.float32)])  # padded rows, never read
            if not (label == "S" and k in drop):
                np.save(d / f"{name}.npy", to_bits(x[:, 0:ch:4]))
            if k in KEPT:
                np.save(d / f"R{k:02d}.npy", to_bits(x[0::STRIDE]))
    return ref, [(label, d) for label, d in arms.items()], dict(n=n, n_text=n_text, n_aud=n_aud, ch=ch)


def selftest():
    checks = 0
    x = np.array([1.0, -2.0, 0.1, -3.14159, 1e-3, 123456.0], dtype=np.float32)
    bits = to_bits(x)
    assert bits.dtype == np.int16 and int(bits[0]) == 16256 and int(bits[1]) == -16384, bits
    assert np.all(np.abs(real(bits) - x) <= np.abs(x) * 2.0 ** -8), real(bits)
    checks += 2
    with tempfile.TemporaryDirectory(prefix="cmpblk1678-") as tmp:
        tmp = Path(tmp)
        # 1: a fall planted at block 17 on arm S, block 23 not saved; arm O clean
        ref, devs, info = synth(tmp / "a", plant=17, drop=(23,))
        res = run(ref, devs, tmp / "a.json", quiet=True)
        v, vo = res["verdict"], res["verdicts"]["O"]
        assert res["rule_arm"] == "S" and v["word"] == "the block" and v["k"] == 17 and v["later"] == [], v["text"]
        assert v["missing"] == [23] and not v["ambiguous"] and v["E"] >= E_MIN, v
        assert next(f for f in v["falls"] if f["k"] == 24)["prev"] == "B22"
        assert vo["word"] == "no single block" and vo["missing"] == [], vo["text"]
        s = res["arms"]["S"]
        assert s["E"]["rest"]["n"] == (info["n_text"] + info["n_aud"]) * (info["ch"] // 4), s["E"]["rest"]
        assert s["R"]["12"][DECIDES]["pcc"] > 0.99 and s["R"]["24"][DECIDES]["pcc"] < 0.95, s["R"]
        assert s["R"]["24"][DECIDES]["rows"] == 31 and s["B"]["24"]["0-11"]["pcc"] > 0.99
        assert json.loads((tmp / "a.json").read_text())["verdict"]["k"] == 17
        checks += 9
        # 2: the planted block itself is not saved: the fall shows at the next block, marked as not single
        ref, devs, _ = synth(tmp / "b", plant=17, drop=(17,))
        v = run(ref, devs, None, quiet=True)["verdict"]
        assert v["word"] == "the block" and v["k"] == 18 and v["ambiguous"] and v["missing"] == [17], v["text"]
        checks += 1
        # 3: a slow fall over all blocks
        ref, devs, _ = synth(tmp / "c", slow=True)
        v = run(ref, devs, None, quiet=True)["verdict"]
        assert v["word"] == "no single block" and v["largest_fall"] <= MARGIN and v["half_count"] >= 5, v["text"]
        assert 0.05 < v["whole_fall"] < 0.3, v["whole_fall"]
        checks += 2
        # 4: the rows entering block 0 are off already
        ref, devs, _ = synth(tmp / "d", bad_e=True)
        v = run(ref, devs, None, quiet=True)["verdict"]
        assert v["word"] == "before the blocks" and v["E"] < E_MIN, v["text"]
        checks += 1
        # 5: the device rows in another order, with its own index tensors: paired through them
        ref, devs, info = synth(tmp / "e", plant=30)
        sdir = dict(devs)["S"]
        perm = np.random.default_rng(7).permutation(info["n"])  # device row of each reference row
        for f in sorted(sdir.glob("[EB]*.npy")):
            bits = np.load(f)
            moved = bits.copy()
            moved[perm] = bits[:info["n"]]
            np.save(f, moved)
        for name in ("text", "video", "audio"):
            np.save(sdir / f"idx-{name}.npy", perm[np.load(ref / f"idx-{name}.npy")])
        res = run(ref, devs, None, quiet=True)
        assert res["verdict"]["word"] == "the block" and res["verdict"]["k"] == 30, res["verdict"]["text"]
        assert "paired" in res["arms"]["S"]["mapping"], res["arms"]["S"]["mapping"]
        checks += 2
        # 6: the device's E saved in the order [pictures | video] (no text, no sound rows): flagged, not read as good
        ref, devs, info = synth(tmp / "f")
        sdir = dict(devs)["S"]
        np.save(sdir / "E.npy", np.load(sdir / "E.npy")[np.load(ref / "idx-video.npy")])
        res = run(ref, devs, None, quiet=True)
        s = res["arms"]["S"]
        assert res["verdict"]["word"] == "before the blocks" and s["E_alt_rows_pcc"] > 0.99, res["verdict"]["text"]
        assert any("row order is in doubt" in x for x in s["notes"]), s["notes"]
        checks += 2
    print(f"SELFTEST OK ({checks} checks)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref")
    ap.add_argument("--dev", action="append", default=[], help="label=folder, e.g. S=/path/arm-S/blocks (repeatable)")
    ap.add_argument("--out")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        selftest()
        sys.exit(0)
    if not a.ref or not a.dev or not a.out or any("=" not in d for d in a.dev):
        ap.error("--ref, --out and at least one --dev label=folder are needed")
    run(a.ref, [tuple(d.split("=", 1)) for d in a.dev], a.out)
