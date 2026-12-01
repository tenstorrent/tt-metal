"""Task 1100, upscaler-size: what the learned 2D latent upscaler net is, from its weights file's header alone.

  python -I size1100.py <weights.safetensors> [--in-hw 32 56] [--out-hw 48 84] [--frames 72] [--chunk 32] [--json OUT]

Reads only the safetensors header (8 bytes of length, then JSON: tensor names, dtypes, shapes): no tensor data, no
torch, no code from the file. The network's wiring is the node's own module as task 1094 copied it
(t1094/h3up_model.py: LatentResizer, VideoLatentResizer._forward_full, VideoLatentResizer.forward): this script follows
it to say where each layer runs (first-pass size or full size, how many times) and counts multiply-adds a frame.
"""
import argparse
import collections
import json
import re
import struct


def header(path):
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        assert n < 64 << 20, n
        h = json.loads(f.read(n))
    meta = h.pop("__metadata__", {})
    return h, meta


def prod(shape):
    p = 1
    for s in shape:
        p *= s
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("weights")
    ap.add_argument("--in-hw", type=int, nargs=2, default=(32, 56))
    ap.add_argument("--out-hw", type=int, nargs=2, default=(48, 84))
    ap.add_argument("--frames", type=int, default=72)
    ap.add_argument("--chunk", type=int, default=32)
    ap.add_argument("--temporal-every", type=int, default=2, help="the node's default; _detect_arch cannot read it from the file")
    ap.add_argument("--json")
    args = ap.parse_args()
    h, meta = header(args.weights)
    names = sorted(h)
    # the node's _extract_upscaler_sd strips a wrapper prefix when there is one: find the common one here
    pre = ""
    for cand in ("model.", "module.", "upscaler.", "net."):
        if all(n.startswith(cand) for n in names):
            pre = cand
    t = {n[len(pre):]: h[n] for n in names}
    dtypes = collections.Counter(v["dtype"] for v in t.values())
    total = sum(prod(v["shape"]) for v in t.values())

    def group(name):
        m = re.match(r"resizer\.(in_blocks|out_blocks)\.(\d+)\.", name)
        if m:
            return f"{m.group(1)}.{int(m.group(2)):02d}"
        m = re.match(r"temporal_blocks\.(\d+)\.", name)
        if m:
            return f"temporal_blocks.{m.group(1)}"
        m = re.match(r"resizer\.([a-z_]+)", name)
        return f"resizer.{m.group(1)}" if m else name.split(".")[0]

    groups = collections.OrderedDict()
    for n, v in t.items():
        groups.setdefault(group(n), []).append((n, v["shape"]))

    def kind(g):
        keys = " ".join(n for n, _ in groups[g])
        if ".in_layers." in keys:
            return "ResBlockEmb"
        if ".dw." in keys and ".pw." in keys:
            return "LargeKernelBlock"
        if ".branches." in keys:
            return "MultiScaleTemporalConv"
        if ".dwconv." in keys:
            return "TemporalConv"
        return ""

    n_in = len([g for g in groups if g.startswith("in_blocks.")])
    n_out = len([g for g in groups if g.startswith("out_blocks.")])
    te = args.temporal_every
    calls_t0 = len([i for i in range(n_in) if i % te == 0])
    calls_t1 = len([i for i in range(n_out) if i % te == 0])
    pos_in, pos_out = prod(args.in_hw), prod(args.out_hw)
    # temporal reach, as VideoLatentResizer.forward counts it
    tk = 0
    for n, v in t.items():
        if n.startswith("temporal_blocks.0.") and len(v["shape"]) == 5 and v["shape"][2] > 1:
            tk = max(tk, v["shape"][2])
    overlap = max(tk // 2, 1) * max(calls_t0 + calls_t1, 1)
    passes, start, chunks = 0, 0, []
    T, chunk = args.frames, args.chunk
    if chunk <= 0 or T <= chunk:
        passes, chunks = T, [(0, T, 0, T)]
    else:
        while start < T:
            end = min(T, start + chunk)
            lo, hi = max(0, start - overlap), min(T, end + overlap)
            chunks.append((start, end, lo, hi))
            passes += hi - lo
            start += chunk

    rows, by_stage = [], collections.OrderedDict()
    for g, items in groups.items():
        params = sum(prod(s) for _, s in items)
        if g.startswith("in_blocks.") or g in ("resizer.conv_in",):
            pos, calls, stage = pos_in, 1, "first-pass size"
        elif g == "temporal_blocks.0":
            pos, calls, stage = pos_in, calls_t0, "first-pass size"
        elif g == "temporal_blocks.1":
            pos, calls, stage = pos_out, calls_t1, "full size"
        elif g.startswith("out_blocks.") or g in ("resizer.post_up", "resizer.conv_out", "resizer.norm_out"):
            pos, calls, stage = pos_out, 1, "full size"
        elif g == "resizer.learned_up":
            pos, calls, stage = 0, 0, "not run (whole-number ratios only; 1.5x falls back to bilinear)"
        else:
            pos, calls, stage = 0, 1, "once a call"
        mac_pos, convs = 0, []
        for n, s in items:
            if n.endswith(".weight") and len(s) in (4, 5):
                mac_pos += prod(s)  # out x in/groups x kernel = multiply-adds a position
                convs.append("x".join(map(str, s)))
        mac = mac_pos * pos * calls
        rows.append({"group": g, "kind": kind(g), "tensors": len(items), "params": params, "convs": convs,
                     "positions": pos, "calls_a_frame": calls, "stage": stage, "gmac_a_frame": round(mac / 1e9, 3)})
        key = (kind(g) or g, stage)
        by_stage[key] = by_stage.get(key, 0) + mac
    mac_frame = sum(r["gmac_a_frame"] for r in rows)
    out = {
        "file": args.weights, "prefix": pre, "metadata_keys": sorted(meta)[:20], "tensors": len(t), "dtypes": dict(dtypes),
        "params": total, "bytes_fp16": total * 2,
        "in_blocks": [kind(g) for g in groups if g.startswith("in_blocks.")],
        "out_blocks": [kind(g) for g in groups if g.startswith("out_blocks.")],
        "temporal_kernels": sorted({v["shape"][2] for n, v in t.items() if n.startswith("temporal_blocks.0.") and len(v["shape"]) == 5}),
        "temporal_calls": [calls_t0, calls_t1], "temporal_every_assumed": te, "context_frames_each_side": overlap,
        "in_hw": list(args.in_hw), "out_hw": list(args.out_hw), "frames": T, "chunk": chunk,
        "chunks_start_end_lo_hi": chunks, "frame_passes": passes, "frame_passes_per_frame": round(passes / T, 3),
        "gmac_a_frame_pass": round(mac_frame, 2), "gmac_a_clip_chunked": round(mac_frame * passes, 0),
        "gmac_a_clip_single_pass": round(mac_frame * T, 0),
        "share_by_kind": [{"kind": k[0], "stage": k[1], "gmac_a_frame": round(v / 1e9, 2),
                           "share": round(v / 1e9 / max(mac_frame, 1e-9), 4)} for k, v in by_stage.items() if v],
        "rows": rows,
    }
    if args.json:
        with open(args.json, "w") as f:
            json.dump(out, f, indent=1)
    brief = {k: v for k, v in out.items() if k != "rows"}
    print(json.dumps(brief, indent=1))
    for r in rows:
        print(f"{r['group']:24s} {r['kind']:22s} params {r['params']:>10,d}  {r['stage'][:16]:16s} x{r['calls_a_frame']}  "
              f"{r['gmac_a_frame']:>8.2f} GMAC a frame  convs {' '.join(r['convs'][:4])}")


if __name__ == "__main__":
    main()
