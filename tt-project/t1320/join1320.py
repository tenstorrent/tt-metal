#!/usr/bin/env python3
"""join1320.py: the host joins of rule addition 10b (RULE-WOBBLE.txt) from one arm's float chunk decodes. CPU only.

  join1320.py <out dir> <name> [--device CLIP.yuv] [--old CLIP.yuv]
  join1320.py --selftest <tree root> new|old      (synthetic parts against the tree's own join code)

Reads <name>.fparts.f32 and <name>.fparts.index (written by drive_t1320.py: the chunk decodes the tree hands
to assemble_clip_parts, float32) and <name>.fjoin.npy (the tree's own float-joined frames 17..21 and 119..123).
Writes planar yuv420 clips of the device clip's length:
  <name>.hfloat.yuv    fade of the clamped, bfloat16-cast decodes in float32 (the tree's blend), then C once
  <name>.hold.yuv      C on each chunk decode, then the old join (uint8 fade, round to nearest: d38be857ad21)
  <name>.hnew.yuv      C on each chunk decode, then the new join (uint8 fade, fixed thresholds: 1f60777b73a1)
  <name>.hfloatnc.yuv  beside, not judged: as hfloat without the bfloat16 cast
and <name>.join.json with the checks. C: clamp to [-1, 1], cast to bfloat16, BT.601 limited range, chroma = mean
of 2x2, round to nearest. One part at a time through a memmap (a 17-frame part is 210 MB at 1344x768).
"""
import json
import os
import sys

import numpy as np
import torch

torch.set_num_threads(4)


def cast(x):
    return torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)).to(torch.bfloat16).float().numpy()


def clampcast(x, do_cast=True):
    x = np.clip(x, -1.0, 1.0).astype(np.float32)
    return cast(x) if do_cast else x


def conv(rgb, do_cast=True):
    """C: one float frame (3, H, W) to one planar yuv420 frame (H*3//2, W) uint8."""
    r, g, b = (clampcast(rgb, do_cast) + np.float32(1.0)) * np.float32(0.5)
    f = np.float32
    y = f(16) + f(219) * (f(0.299) * r + f(0.587) * g + f(0.114) * b)
    cb = f(128) + f(224) * (f(-0.168736) * r - f(0.331264) * g + f(0.5) * b)
    cr = f(128) + f(224) * (f(0.5) * r - f(0.418688) * g - f(0.081312) * b)
    h, w = y.shape

    def sub(c):
        return c.reshape(h // 2, 2, w // 2, 2).mean(axis=(1, 3), dtype=np.float32)

    def q(p):
        return np.clip(np.rint(p), 0, 255).astype(np.uint8)

    out = np.empty((h * 3 // 2, w), np.uint8)
    out[:h] = q(y)
    out[h : h + h // 4] = q(sub(cb)).reshape(h // 4, w)
    out[h + h // 4 :] = q(sub(cr)).reshape(h // 4, w)
    return out


def thresholds(shape):  # the tip tree's _fade_thresholds
    return (np.random.default_rng(0).integers(0, 256, size=shape).astype(np.float32) + 0.5) / 256


def fade_u8(tail, head, wo, wi, thr):
    """One fade frame of the tree's _crossfade_uint8, same order of operations; thr None = the old join."""
    a = np.multiply(tail, wo, dtype=np.float32)
    b = np.multiply(head, wi, dtype=np.float32)
    np.add(a, b, out=a)
    if thr is None:
        np.rint(a, out=a)
    else:
        np.add(a, thr, out=a)
        np.floor(a, out=a)
    np.clip(a, 0, 255, out=a)
    return a.astype(np.uint8)


def join(out_dir, name, nframes=None):
    index = json.load(open(f"{out_dir}/{name}.fparts.index"))
    blob = f"{out_dir}/{name}.fparts.f32"
    overlap = int(index["overlap"])

    def load(e):
        if e is None:
            return None
        assert e["dtype"] in ("float32", "torch.float32"), e  # the driver records str(tensor.dtype)
        m = np.memmap(blob, dtype=np.float32, mode="r", offset=int(e["offset"]), shape=tuple(e["shape"]))
        return m[0] if m.ndim == 5 else m  # (3, T, H, W)

    fjoin_path = f"{out_dir}/{name}.fjoin.npy"
    fjoin = np.load(fjoin_path) if os.path.exists(fjoin_path) else None
    fjoin_at = {k + j: (n, j) for n, k in enumerate(index.get("join_frames", [17, 119])) for j in range(5)}
    total = sum(p["segment"]["shape"][-3] for p in index["parts"])
    nframes = min(nframes or int(index["result_shape"][2]), total)
    names = ("hfloat", "hold", "hnew", "hfloatnc")
    files = {n: open(f"{out_dir}/{name}.{n}.yuv.tmp", "wb") for n in names}
    starts, fades, raw_max, thr, start = [], [], 0.0, None, 0
    for p in index["parts"]:
        seg, prev = load(p["segment"]), load(p["previous"])
        t_seg = seg.shape[1]
        extent = 0 if prev is None else min(prev.shape[1], t_seg, overlap)
        positions = np.arange(extent, dtype=np.float32)
        starts.append(start)
        for t in range(t_seg):
            f = start + t
            if f >= nframes:
                break
            s = np.array(seg[:, t])
            cs = conv(s)
            if t < extent:
                wo, wi = (1.0 - positions / extent)[t], (positions / extent)[t]
                tl = np.array(prev[:, prev.shape[1] - extent + t])
                ct = conv(tl)
                if thr is None:
                    thr = thresholds(cs.shape)
                frames = {
                    "hfloat": conv(clampcast(tl) * wo + clampcast(s) * wi),
                    "hold": fade_u8(ct, cs, wo, wi, None),
                    "hnew": fade_u8(ct, cs, wo, wi, thr),
                    "hfloatnc": conv(clampcast(tl, False) * wo + clampcast(s, False) * wi, False),
                }
                fades.append([f, t])
                if fjoin is not None and f in fjoin_at:
                    n, j = fjoin_at[f]
                    raw_max = max(raw_max, float(np.abs(tl * wo + s * wi - fjoin[n][:, j]).max()))
            else:
                frames = {"hfloat": cs, "hold": cs, "hnew": cs, "hfloatnc": conv(s, False)}
                if fjoin is not None and f in fjoin_at:
                    n, j = fjoin_at[f]
                    raw_max = max(raw_max, float(np.abs(s - fjoin[n][:, j]).max()))
            for n in names:
                files[n].write(frames[n].tobytes())
        start += t_seg
    for n in names:
        files[n].close()
        os.replace(f"{out_dir}/{name}.{n}.yuv.tmp", f"{out_dir}/{name}.{n}.yuv")
    h3, w = [int(v) for v in (index["parts"][0]["segment"]["shape"][-2] * 3 // 2, index["parts"][0]["segment"]["shape"][-1])]
    return {
        "name": name, "frames": nframes, "joined_frames": total, "overlap": overlap, "part_starts": starts,
        "starts_are_17k": starts == [17 * k for k in range(len(starts))], "fade_frames": fades,
        "frame_shape": [h3, w], "latent_sha256": index.get("latent_sha256"),
        "float_fade_vs_tree_max": raw_max if fjoin is not None else None,
        "float_fade_vs_tree_frames": sorted(fjoin_at) if fjoin is not None else None,
    }


def clip(path, shape):
    size = os.path.getsize(path)
    per = shape[0] * shape[1]
    assert size % per == 0, (path, size, per)
    return np.memmap(path, dtype=np.uint8, mode="r", shape=(size // per, *shape))


def against(a, b, fade_set):
    """Share of bytes equal and the largest difference, whole clip, outside the fade phases 1..4 and in them."""
    if a.shape != b.shape:
        return {"shape_mismatch": [list(a.shape), list(b.shape)]}
    rows = {}
    for key, pick in (("outside", lambda f: f not in fade_set), ("fade", lambda f: f in fade_set)):
        equal = count = worst = 0
        for f in range(a.shape[0]):
            if pick(f):
                d = np.abs(a[f].astype(np.int16) - b[f].astype(np.int16))
                equal += int((d == 0).sum())
                count += d.size
                worst = max(worst, int(d.max()))
        rows[key] = {"share_equal": equal / max(count, 1), "max": worst, "bytes": count}
    n = rows["outside"]["bytes"] + rows["fade"]["bytes"]
    rows["all"] = {
        "share_equal": (rows["outside"]["share_equal"] * rows["outside"]["bytes"] + rows["fade"]["share_equal"] * rows["fade"]["bytes"]) / n,
        "max": max(rows["outside"]["max"], rows["fade"]["max"]),
    }
    return rows


def checks(out_dir, name, record, device=None, old=None):
    shape = tuple(record["frame_shape"])
    host = {n: clip(f"{out_dir}/{name}.{n}.yuv", shape) for n in ("hfloat", "hold", "hnew", "hfloatnc")}
    fade_set = {f for f, t in record["fade_frames"] if t >= 1}
    differ = [
        f for f in range(record["frames"])
        if f not in fade_set and not (np.array_equal(host["hfloat"][f], host["hold"][f]) and np.array_equal(host["hold"][f], host["hnew"][f]))
    ]
    record["three_host_clips_equal_outside_phases_1_4"] = not differ
    record["frames_where_they_differ"] = differ[:20]
    record["hnew_vs_hfloat"] = against(host["hnew"], host["hfloat"], fade_set)
    record["hold_vs_hnew"] = against(host["hold"], host["hnew"], fade_set)
    record["hfloat_vs_hfloatnc"] = against(host["hfloat"], host["hfloatnc"], fade_set)
    if device:
        record["device_clip"] = device
        record["hnew_vs_device"] = against(host["hnew"], clip(device, shape), fade_set)
    if old:
        record["old_clip"] = old
        record["hold_vs_old_device"] = against(host["hold"], clip(old, shape), fade_set)
    return record


def selftest(tree, which):
    import tempfile

    sys.path.insert(0, tree)
    from models.tt_dit.models.vae.minimax_h3 import temporal_minimax_h3 as tm

    rng = np.random.default_rng(1320)
    h, w, overlap, chunks = 32, 48, 5, 4
    base = rng.normal(0, 0.5, (3, 1, h, w)).astype(np.float32)
    decodes = [(base + rng.normal(0, 0.02, (3, 17 + overlap, h, w))).astype(np.float32) * 1.3 for _ in range(chunks)]
    parts, tail = [], None
    for d in decodes:
        parts.append((d[:, :17], tail))
        tail = d[:, 17:]
    parts.append((tail, None))
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as tmp:
        entries, offset = [], 0
        with open(f"{tmp}/x.fparts.f32", "wb") as fh:
            for seg, prev in parts:
                e = {}
                for key, arr in (("segment", seg), ("previous", prev)):
                    if arr is None:
                        e[key] = None
                        continue
                    arr = np.ascontiguousarray(arr[None], dtype=np.float32)
                    fh.write(arr.tobytes())
                    e[key] = {"offset": offset, "shape": list(arr.shape), "dtype": "float32"}
                    offset += arr.nbytes
                entries.append(e)
        total = 17 * chunks + overlap
        tree_float = tm.assemble_clip_parts([(torch.from_numpy(s[None]), None if p is None else torch.from_numpy(p[None])) for s, p in parts], overlap)
        np.save(f"{tmp}/x.fjoin.npy", np.stack([tree_float[0, :, k : k + 5].numpy() for k in (17, 34)]))
        json.dump({"parts": entries, "overlap": overlap, "result_shape": [1, 3, total - 3, h, w], "join_frames": [17, 34]}, open(f"{tmp}/x.fparts.index", "w"))
        record = checks(tmp, "x", join(tmp, "x"))
        assert record["frames"] == total - 3 and record["starts_are_17k"], record
        assert record["three_host_clips_equal_outside_phases_1_4"], record["frames_where_they_differ"]
        assert record["float_fade_vs_tree_max"] == 0.0, record["float_fade_vs_tree_max"]
        shape = (h * 3 // 2, w)
        u8 = [(np.stack([conv(s[:, t]) for t in range(s.shape[1])]), None if p is None else np.stack([conv(p[:, t]) for t in range(p.shape[1])])) for s, p in parts]
        tree_u8 = np.array(tm.assemble_clip_parts(u8, overlap))[: total - 3]
        mine = clip(f"{tmp}/x.{'hnew' if which == 'new' else 'hold'}.yuv", shape)
        other = clip(f"{tmp}/x.{'hold' if which == 'new' else 'hnew'}.yuv", shape)
        assert np.array_equal(tree_u8, mine), f"host-{which} is not the tree's uint8 join"
        cc = [(torch.from_numpy(clampcast(s)[None]), None if p is None else torch.from_numpy(clampcast(p)[None])) for s, p in parts]
        tf = tm.assemble_clip_parts(cc, overlap)[0].numpy()
        want = np.stack([conv(tf[:, t]) for t in range(total - 3)])
        assert np.array_equal(want, clip(f"{tmp}/x.hfloat.yuv", shape)), "host-float is not the tree's float join then C"
        print(f"JOIN1320 selftest ok on {tree} ({which}): host-{which} = the tree's uint8 join byte for byte, "
              f"host-float = the tree's float join then C; the other uint8 join differs at {int((other != mine).sum())} bytes; "
              f"hnew vs hfloat fade share equal {record['hnew_vs_hfloat']['fade']['share_equal']:.4f}")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] == "--selftest":
        selftest(a[1], a[2])
        sys.exit(0)
    out_dir, name = a[0], a[1]
    opt = dict(zip(a[2::2], a[3::2]))
    device, old = opt.get("--device"), opt.get("--old")
    nframes = None
    if device:
        index = json.load(open(f"{out_dir}/{name}.fparts.index"))
        hw = index["parts"][0]["segment"]["shape"]
        nframes = os.path.getsize(device) // (hw[-2] * 3 // 2 * hw[-1])
    record = checks(out_dir, name, join(out_dir, name, nframes), device, old)
    json.dump(record, open(f"{out_dir}/{name}.join.json", "w"), indent=1)
    keys = ("frames", "starts_are_17k", "three_host_clips_equal_outside_phases_1_4", "float_fade_vs_tree_max")
    print("JOIN1320", name, {k: record[k] for k in keys})
    for k in ("hnew_vs_device", "hold_vs_old_device", "hnew_vs_hfloat", "hold_vs_hnew"):
        if k in record:
            print("JOIN1320", k, json.dumps(record[k]))
