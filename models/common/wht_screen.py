#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Screen a safetensors checkpoint for Walsh-Hadamard suitability, without downloading it.

Reads the repo's safetensors index, then HTTP range-requests only the tensors it measures, one at
a time. Peak disk is zero and peak memory is one tensor, so a 1.5 TB checkpoint costs a few GB of
traffic.

Two tests, in the order that matters:

  1. BLOCK DYNAMIC RANGE -- max/mean within each block-float block, against the same statistic on
     Gaussian noise of the same shape. At or below the Gaussian figure there are no outliers for a
     rotation to flatten, and you can stop here.

  2. IMPORTANCE ALIGNMENT -- BFP4 error per output channel, bucketed by that channel's norm, with
     and without the rotation. This is the test that decides it. A rotation can lower whole-tensor
     Frobenius error while making the loudest channels worse, and then it loses accuracy end to
     end even though every summary number improved. Test 1 said "go" on gpt-oss-120b and was wrong;
     this test said "stop" and was right.

Reads bf16 and f32 directly, and dequantizes natively-quantized checkpoints: FP8 E4M3, and E2M1
FP4 packed two per byte, both with a companion `.scale` tensor of any block shape. Prefer a bf16
release where one exists -- a quantized checkpoint has you measuring its own grid as much as the
model -- but for a model shipped only in FP4/FP8, such as DeepSeek V4.1 Flash, the quantized
release IS the model and there is nothing more faithful to read.

Re-quantizing an E2M1 source into BFP8_b is exact, but only along the axis its scales run on.
Each weight is k * 2^(s-1) for an integer |k| <= 12 (the E2M1 grid doubled) and a ue8m0 exponent s,
so a BFP8_b block holds every value in it exactly when max|k| * 2^(spread of s across the block)
fits in seven bits, i.e. <= 127. Along the scale axis the spread is 0 by construction -- a 16-wide
block sits inside one 32-wide scale group -- so 12 <= 127 and the conversion is lossless, always.
Across that axis the spread is whatever the data says: in DeepSeek V4.1 Flash it is <= 3 (so still
exact) through layer 36 and reaches 5 in the last layers, where a few elements per tensor round and
the error becomes small but nonzero (<= 0.022%). Lay the blocks along the source's scale axis and
the question does not arise.

  python wht_screen.py --repo zai-org/GLM-5.3-BF16 --layers 3,20,40,60 --experts 0,1
  python wht_screen.py --repo deepseek-ai/DeepSeek-V4.1-Flash-1214 --template deepseek \
                       --layers 3,20,36 --experts 0,1 --kinds w1,w2
  python wht_screen.py --repo zai-org/GLM-5.3-BF16 --list-only
"""

import argparse
import json
import os
import re
import struct
import sys
import time

import numpy as np
import requests

HF = "https://huggingface.co/{repo}/resolve/{rev}/{path}"
UA = {"User-Agent": "safetensors-range-reader/1.0"}  # generic on purpose: no identity goes upstream
DTYPES = {"BF16": 2, "F32": 4}
PACKED = {"F8_E4M3", "I8"}  # need a companion scale; I8 holds two E2M1 nibbles per byte

# E2M1: the 4-bit grid shared by MXFP4 and DeepSeek's expert format. Log-spaced, max 6.
E2M1 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], dtype=np.float32)


def _e4m3_table():
    """Every FP8 E4M3 byte as a float32. The 'fn' variant: no infinities, 0x7F/0xFF are NaN."""
    b = np.arange(256, dtype=np.uint32)
    sign = np.where(b >> 7 == 1, -1.0, 1.0)
    exp = (b >> 3) & 0xF
    mant = (b & 0x7).astype(np.float32)
    val = np.where(exp == 0, mant * 2.0**-9, (1.0 + mant / 8.0) * 2.0 ** (exp.astype(np.float32) - 7))
    out = (sign * val).astype(np.float32)
    out[(b & 0x7F) == 0x7F] = np.nan
    return out


E4M3 = _e4m3_table()


def dequantize(payload, dtype, scale, logical_shape):
    """Raw bytes plus a scale tensor -> float32 of `logical_shape`.

    The scale's shape against the weight's gives the block shape per axis, so this covers a 1x32
    group along the reduction axis and a 32x32 two-dimensional block alike."""
    if dtype == "I8":  # two E2M1 nibbles per byte, low nibble first, packed along the last axis
        lo, hi = payload & 0x0F, payload >> 4
        v = np.stack([E2M1[lo], E2M1[hi]], axis=-1).reshape(*payload.shape[:-1], -1)
    elif dtype == "F8_E4M3":
        v = E4M3[payload]
    else:
        raise ValueError(dtype)
    if v.shape != tuple(logical_shape):
        raise ValueError(f"unpacked to {v.shape}, expected {tuple(logical_shape)}")
    if scale is None:
        return v
    if scale.ndim != v.ndim or any(v.shape[i] % scale.shape[i] for i in range(v.ndim)):
        raise ValueError(f"scale {scale.shape} does not tile weight {v.shape}")
    for ax in range(v.ndim):  # expand each axis by its own block size
        scale = np.repeat(scale, v.shape[ax] // scale.shape[ax], axis=ax)
    return (v * scale).astype(np.float32)


# ---------------------------------------------------------------- remote reads


def _get(url, headers=None, tries=4):
    h = dict(UA)
    if headers:
        h.update(headers)
    for i in range(tries):
        try:
            r = requests.get(url, headers=h, timeout=120)
            if r.status_code in (200, 206):
                return r.content
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(2**i)
                continue
            r.raise_for_status()
        except requests.RequestException:
            if i == tries - 1:
                raise
            time.sleep(2**i)
    raise RuntimeError(f"gave up on {url}")


def index(repo, rev, cache):
    """The repo's tensor-name -> shard-file map."""
    path = os.path.join(cache, f"{repo.replace('/', '_')}.index.json")
    if not os.path.exists(path):
        os.makedirs(cache, exist_ok=True)
        with open(path, "wb") as f:
            f.write(_get(HF.format(repo=repo, rev=rev, path="model.safetensors.index.json")))
    with open(path) as f:
        return json.load(f)


def header(repo, rev, shard, cache):
    """A shard's safetensors header: every tensor's dtype, shape and byte range. Two small reads."""
    path = os.path.join(cache, f"{repo.replace('/', '_')}.{shard}.header.json")
    if not os.path.exists(path):
        url = HF.format(repo=repo, rev=rev, path=shard)
        n = struct.unpack("<Q", _get(url, {"Range": "bytes=0-7"})[:8])[0]
        raw = _get(url, {"Range": f"bytes=8-{8 + n - 1}"})
        os.makedirs(cache, exist_ok=True)
        with open(path, "wb") as f:
            f.write(raw)
    with open(path) as f:
        return json.load(f)


def _bytes(repo, rev, shard, meta):
    lo, hi = meta["data_offsets"]
    base = header_bytes(repo, rev, shard)  # data_offsets are relative to the end of the header
    return _get(HF.format(repo=repo, rev=rev, path=shard), {"Range": f"bytes={base + lo}-{base + hi - 1}"})


def logical_shape(meta):
    """What the tensor means, as against how it is stored: I8 holds two FP4 values per byte."""
    s = list(meta["shape"])
    if meta["dtype"] == "I8":
        s[-1] *= 2
    return s


def tensor(repo, rev, shard, hdr, name, wm=None, cache=None):
    """One tensor, fetched as a byte range and decoded to float32.

    bf16/f32 come back as they are. A quantized payload is dequantized with its companion
    `<stem>.scale`, fetched the same way -- possibly from another shard, which is why `wm` and
    `cache` are needed for those."""
    meta = hdr[name]
    dt = meta["dtype"]
    if dt in DTYPES:
        buf = _bytes(repo, rev, shard, meta)
        if dt == "BF16":
            w = (np.frombuffer(buf, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)
        else:
            w = np.frombuffer(buf, dtype=np.float32)
        return w.reshape(meta["shape"])

    if dt not in PACKED:
        raise ValueError(f"{name} is {dt}; this screen reads bf16, f32, F8_E4M3 and I8-packed E2M1")

    stem = name[: -len(".weight")] if name.endswith(".weight") else name
    sname = next((c for c in (stem + ".scale", stem + ".weight_scale_inv", name + "_scale_inv")
                  if wm and c in wm), None)
    scale = None
    if sname:
        sshard = wm[sname]
        shdr = hdr if sshard == shard else header(repo, rev, sshard, cache)
        smeta = shdr[sname]
        sbuf = _bytes(repo, rev, sshard, smeta)
        if smeta["dtype"] == "F8_E8M0":  # unsigned power-of-two scale; 255 is NaN
            raw = np.frombuffer(sbuf, dtype=np.uint8).astype(np.float32)
            scale = np.where(raw == 255, np.nan, np.exp2(raw - 127.0))
        elif smeta["dtype"] == "F8_E4M3":
            scale = E4M3[np.frombuffer(sbuf, dtype=np.uint8)]
        elif smeta["dtype"] in DTYPES:
            scale = (np.frombuffer(sbuf, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32) \
                if smeta["dtype"] == "BF16" else np.frombuffer(sbuf, dtype=np.float32)
        else:
            raise ValueError(f"{sname} is {smeta['dtype']}; unhandled scale type")
        scale = scale.reshape(smeta["shape"]).astype(np.float32)
    elif dt == "F8_E4M3":
        pass  # an unscaled fp8 tensor is self-describing
    else:
        raise ValueError(f"{name} is {dt} but no companion scale was found")

    payload = np.frombuffer(_bytes(repo, rev, shard, meta), dtype=np.uint8).reshape(meta["shape"])
    return dequantize(payload, dt, scale, logical_shape(meta))


_HDR_LEN = {}


def header_bytes(repo, rev, shard):
    """Byte offset where a shard's tensor data starts: 8 + the header's own length."""
    key = (repo, rev, shard)
    if key not in _HDR_LEN:
        n = struct.unpack("<Q", _get(HF.format(repo=repo, rev=rev, path=shard), {"Range": "bytes=0-7"})[:8])[0]
        _HDR_LEN[key] = 8 + n
    return _HDR_LEN[key]


# ---------------------------------------------------------------- the measures


def bfp4(x, block=16, mant_bits=3):
    """BFP4_b as the device packs it: one 8-bit exponent per `block` elements of the last axis,
    sign plus `mant_bits` magnitude bits, round-to-nearest-even, saturating."""
    x = x.astype(np.float32)
    lead, n = x.shape[:-1], x.shape[-1]
    v = x.reshape(*lead, n // block, block)
    nz = v != 0
    e = np.where(nz, np.floor(np.log2(np.maximum(np.abs(v), 1e-45))), -1e30)  # zeros must not set the max
    se = e.max(axis=-1, keepdims=True)
    allzero = ~nz.any(axis=-1, keepdims=True)
    se = np.where(allzero, 0.0, se)
    scale = np.power(2.0, se - (mant_bits - 1))
    q = np.abs(v) / scale
    r = np.round(q)
    r = np.where(np.abs(q - np.floor(q) - 0.5) < 1e-6, 2 * np.round(q / 2), r)  # ties to even
    r = np.minimum(r, (1 << mant_bits) - 1)
    out = np.sign(v) * r * scale
    return np.where(allzero, 0.0, out).reshape(x.shape)


def hadamard(block):
    """One orthonormal Sylvester Hadamard block. The full rotation is this on the diagonal."""
    h = np.ones((1, 1))
    while h.shape[0] < block:
        h = np.block([[h, h], [h, -h]])
    return (h / np.sqrt(block)).astype(np.float32)


def rot(w, h):
    """Apply the block-diagonal rotation along the last axis, blockwise rather than as one dense
    matmul: the dense form is ~(n/block) times the arithmetic for the same result."""
    block = h.shape[0]
    n = w.shape[-1]
    return (w.reshape(-1, n // block, block) @ h).reshape(w.shape)


def rel(a, b):
    d = np.linalg.norm(a - b)
    return 100.0 * d / max(np.linalg.norm(a), 1e-30)


def block_range(w, block=16):
    """max/mean of |w| within each block of the last axis.

    Gaussian noise gives a median near 2.55 at block 16, but the screen measures that alongside
    each tensor rather than trusting the figure: it moves with the block size."""
    lead, n = w.shape[:-1], w.shape[-1]
    v = np.abs(w.reshape(-1, n // block, block))
    mean = v.mean(axis=-1)
    ratio = v.max(axis=-1) / np.maximum(mean, 1e-30)
    ratio = ratio[mean > 0]
    if ratio.size == 0:
        return float("nan"), float("nan")
    return float(np.median(ratio)), float(np.percentile(ratio, 99))


def channel_buckets(w, wq, wq_rot):
    """Relative BFP4 error per output channel (column), bucketed by that channel's norm.

    `w` is [in, out]: a column is one output channel, and its norm is how loudly it speaks into
    whatever reads it."""
    norm = np.linalg.norm(w, axis=0)
    order = np.argsort(norm)
    n = len(norm)
    groups = {
        "top 1% (loudest)": order[int(0.99 * n) :],
        "p90-p99": order[int(0.90 * n) : int(0.99 * n)],
        "bottom 50%": order[: int(0.50 * n)],
    }
    rows = []
    for label, idx in groups.items():
        if len(idx) == 0:
            continue
        a = rel(w[:, idx], wq[:, idx])
        b = rel(w[:, idx], wq_rot[:, idx])
        rows.append((label, a, b))
    return rows, float(norm.max() / max(np.median(norm), 1e-30))


def screen(name, w, block, rot_block, rng):
    """Both tests on one [in, out] matrix. Returns a dict, and prints as it goes."""
    w = np.ascontiguousarray(w, dtype=np.float32)
    n_out = w.shape[-1]
    if n_out % block or n_out % rot_block:
        print(f"    {name}: last dim {n_out} is not a multiple of {block}/{rot_block}; skipped")
        return None

    med, p99 = block_range(w, block)
    g = rng.standard_normal(size=(min(w.shape[0], 512), n_out)).astype(np.float32)
    g_med, _ = block_range(g, block)

    wq = bfp4(w, block)
    h = hadamard(rot_block)
    wq_rot = rot(bfp4(rot(w, h), block), h.T)

    e_plain, e_rot = rel(w, wq), rel(w, wq_rot)
    rows, spread = channel_buckets(w, wq, wq_rot)

    print(f"    {name}  {tuple(w.shape)}")
    print(f"      block max/mean  median {med:5.2f}   p99 {p99:6.2f}   (Gaussian {g_med:4.2f})"
          f"   col-norm spread {spread:5.1f}")
    print(f"      BFP4 Frobenius  no rot {e_plain:6.2f}%   rotated {e_rot:6.2f}%"
          f"   ({e_plain - e_rot:+.2f} pts)")
    for label, a, b in rows:
        verdict = "rotation HURTS" if b > a + 0.05 else ("rotation helps" if b < a - 0.05 else "neutral")
        print(f"      {label:<18} {a:7.2f}%  ->{b:7.2f}%   {verdict}")
    return {
        "tensor": name, "shape": list(w.shape), "block_med": med, "block_p99": p99,
        "gaussian_med": g_med, "col_norm_spread": spread,
        "frob_plain": e_plain, "frob_rot": e_rot,
        "buckets": [{"bucket": l, "no_rot": a, "rot": b} for l, a, b in rows],
    }


# ---------------------------------------------------------------- selection


TEMPLATES = {  # naming differs by family; {L} is the layer, {E} the expert, {K} the projection
    "hf": "model.layers.{L}.mlp.experts.{E}.{K}.weight",
    "hf-dense": "model.layers.{L}.mlp.{K}.weight",
    "deepseek": "layers.{L}.ffn.experts.{E}.{K}.weight",
}


def select(weight_map, template, layers, experts, kinds):
    """Tensor names to measure, in a stable order."""
    tpl = TEMPLATES.get(template, template)
    want = []
    for L in layers:
        for kind in kinds:
            for e in experts or [None]:
                want.append(tpl.format(L=L, E=e, K=kind))
    return [n for n in want if n in weight_map]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default="zai-org/GLM-5.3-BF16", help="Hugging Face repo id")
    ap.add_argument("--rev", default="main")
    ap.add_argument("--layers", default="3,20,40,60", help="comma-separated layer indices")
    ap.add_argument("--experts", default="0", help="comma-separated expert indices, or '' for dense MLP")
    ap.add_argument("--kinds", default="down_proj,gate_proj",
                    help="comma-separated projection names, e.g. down_proj,gate_proj,up_proj")
    ap.add_argument("--template", default="hf",
                    help="tensor naming: 'hf', 'hf-dense', 'deepseek', or a format string using "
                         "{L} (layer), {E} (expert) and {K} (projection)")
    ap.add_argument("--block", type=int, default=16, help="block-float block size (BFP4_b uses 16)")
    ap.add_argument("--rot-block", type=int, default=32, help="Hadamard block size")
    ap.add_argument("--transpose", action="store_true", default=True,
                    help="HF Linear is [out, in]; transpose to [in, out] so columns are output channels")
    ap.add_argument("--no-transpose", dest="transpose", action="store_false")
    ap.add_argument("--list-only", action="store_true", help="print matching tensors and their shapes, then stop")
    ap.add_argument("--cache", default=os.path.expanduser("~/.cache/wht_screen"))
    ap.add_argument("--json-out", default="", help="write the measurements here")
    a = ap.parse_args()

    layers = [int(x) for x in a.layers.split(",") if x.strip() != ""]
    experts = [int(x) for x in a.experts.split(",") if x.strip() != ""]
    kinds = [k for k in a.kinds.split(",") if k.strip() != ""]

    idx = index(a.repo, a.rev, a.cache)
    wm = idx["weight_map"]
    print(f"{a.repo}: {len(wm)} tensors, {idx['metadata']['total_size'] / 1e12:.2f} TB on disk")

    names = select(wm, a.template, layers, experts, kinds)
    if not names:
        print("no tensor matched. Names look like:", file=sys.stderr)
        for n in list(wm)[:8]:
            print("   ", n, file=sys.stderr)
        return 1

    rng = np.random.default_rng(0)
    out, fetched = [], 0
    by_shard = {}
    for n in names:
        by_shard.setdefault(wm[n], []).append(n)

    for shard, group in by_shard.items():
        hdr = header(a.repo, a.rev, shard, a.cache)
        print(f"\n  {shard}")
        for n in group:
            meta = hdr.get(n)
            if meta is None:
                print(f"    {n}: not in this shard's header; skipped")
                continue
            lo, hi = meta["data_offsets"]
            if a.list_only:
                shape = tuple(logical_shape(meta))
                packed = "" if shape == tuple(meta["shape"]) else f" (stored {tuple(meta['shape'])})"
                print(f"    {n}  {shape}{packed}  {meta['dtype']}  {(hi - lo) / 1e6:.1f} MB")
                continue
            w = tensor(a.repo, a.rev, shard, hdr, n, wm, a.cache)
            fetched += hi - lo
            if a.transpose and w.ndim == 2:
                w = w.T
            r = screen(n, w, a.block, a.rot_block, rng)
            if r:
                out.append(r)
            del w

    if not a.list_only:
        print(f"\nfetched {fetched / 1e9:.2f} GB; nothing kept on disk but headers")
        def loud(r):
            b = [x for x in r["buckets"] if x["bucket"].startswith("top 1%")]
            return b[0] if b else None

        hurt = [r for r in out if loud(r) and loud(r)["rot"] > loud(r)["no_rot"] + 0.05]
        peaky = [r for r in out if r["block_med"] > r["gaussian_med"] + 0.15]
        flat = [r for r in out if r not in peaky]

        print(f"\n  {len(flat)}/{len(out)} tensors sit at the Gaussian block range "
              f"-- no outliers for a rotation to flatten")
        if flat:
            gain = max(r["frob_plain"] - r["frob_rot"] for r in flat)
            print(f"      best Frobenius gain among them: {gain:+.2f} pts"
                  + ("" if gain > 0 else "  -- the rotation improved none of them"))
        print(f"  {len(hurt)}/{len(out)} tensors have the rotation making their loudest 1% of channels worse")

        if not out:
            pass
        elif len(hurt) >= max(1, len(out) // 2):
            print("\n  Verdict: the rotation is moving error onto the channels that matter. Lower "
                  "whole-tensor error here would not mean a better model. Do not pursue without an "
                  "end-to-end check.")
        elif not peaky:
            print("\n  Verdict: nothing to flatten anywhere sampled. A rotation has no outliers to "
                  "work on, and the gains above are noise against the format's own floor.")
        else:
            print(f"\n  Verdict: {len(peaky)} of {len(out)} sampled tensors carry real excess range, "
                  f"and the rotation helps their loudest channels rather than hurting them. The "
                  f"opportunity is localized, not model-wide:")
            for r in sorted(peaky, key=lambda r: r["frob_rot"] - r["frob_plain"])[:8]:
                print(f"      {r['tensor']}  range {r['block_med']:.2f} vs {r['gaussian_med']:.2f}"
                      f"   {r['frob_plain']:.2f}% -> {r['frob_rot']:.2f}%")
            print("      Weigh that against how many tensors the model has before building anything.")

    if a.json_out and out:
        with open(a.json_out, "w") as f:
            json.dump(out, f, indent=1)
        print(f"  wrote {a.json_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
