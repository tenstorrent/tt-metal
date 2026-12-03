"""leafcheck.py: is a cached merged LightX2V DiT leaf the host merge with stochastic bf16 rounding (PR 62888)?

CPU only, no ttnn, no device. For every adapter target it sets beside each other
  - the leaf against the base leaf of the same cache (same layout, element by element): how many elements changed,
    by how many bf16 steps;
  - a fresh merge made here from the checkpoint and the adapter, twice: with the tree's own
    `_round_bf16_stochastic` (generator seed 0, the tree's target order) and with plain rounding to nearest.
The leaf stores each weight once in a device layout (rows permuted, q/k/v joined), so leaf and fresh merge are
compared as multisets: element count, sum of the bit patterns, sum of their squares, sum of their cubes
(mod 2**64) and the histogram of steps from the base. Equal fingerprints = the same values up to the layout's order.

usage: leafcheck.py --tree TREE --leaf LEAF --base-leaf BASE --ckpt DIR --adapter FILE [--strength 1.0] --out OUT.jsonl
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

CHUNK = 1 << 25


def payload(path):
    """The raw uint16 payload of a bf16 tensorbin: 8 bytes header length, the header, then the data."""
    with open(path, "rb") as f:
        header = int.from_bytes(f.read(8), "little")
    return np.memmap(path, dtype=np.uint16, mode="r", offset=8 + header)


def signed(bits):
    """bf16 bit patterns as integers that count representable steps (sign-magnitude to two's complement)."""
    mag = (bits & 0x7FFF).astype(np.int32)
    return np.where(bits & 0x8000, -mag, mag)


def fingerprint(arrays):
    n = 0
    s1 = np.uint64(0)
    s2 = np.uint64(0)
    s3 = np.uint64(0)
    for a in arrays:
        a = a.reshape(-1)
        for i in range(0, a.size, CHUNK):
            c = np.asarray(a[i : i + CHUNK]).astype(np.uint64)
            n += c.size
            s1 += c.sum(dtype=np.uint64)
            s2 += (c * c).sum(dtype=np.uint64)
            s3 += (c * c * c).sum(dtype=np.uint64)
    return [int(n), int(s1), int(s2), int(s3)]


def steps(new, old):
    """Changed elements and the histogram of bf16 steps (clipped to -4..4) between two aligned bit arrays."""
    hist = np.zeros(9, dtype=np.int64)
    changed = 0
    new = new.reshape(-1)
    old = old.reshape(-1)
    for i in range(0, new.size, CHUNK):
        a = np.asarray(new[i : i + CHUNK])
        b = np.asarray(old[i : i + CHUNK])
        changed += int((a != b).sum())
        d = np.clip(signed(a) - signed(b), -4, 4) + 4
        hist += np.bincount(d, minlength=9)
    return changed, hist.tolist()


def bits_of(t):
    return t.contiguous().view(torch.int16).numpy().view(np.uint16)


LEAF_OF = [
    (re.compile(r"^(.*\.attn)\.to_[qkv]\.weight$"), r"\1.to_qkv.weight"),
    (re.compile(r"^(.*\.attn)\.to_out\.0\.weight$"), r"\1.to_out.weight"),
    (re.compile(r"^(.*\.ff)\.net\.0\.proj\.weight$"), r"\1.ff1.weight"),
    (re.compile(r"^(.*\.ff)\.net\.2\.weight$"), r"\1.ff2.weight"),
]


def leaf_name(key):
    for pattern, repl in LEAF_OF:
        if pattern.match(key):
            return pattern.sub(repl, key)
    raise KeyError(key)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", required=True)
    ap.add_argument("--leaf", required=True)
    ap.add_argument("--base-leaf", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--strength", type=float, default=1.0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--other-leaf", default="", help="a second leaf of the same key to compare element by element")
    ap.add_argument("--limit", type=int, default=0, help="stop after this many blocks (0: all)")
    args = ap.parse_args()
    torch.set_num_threads(4)

    # The tree's own delta iteration (file read, alpha, target order), imported from --tree (it imports ttnn; no
    # device is opened). The rounding is copied below from pipeline_minimax_h3_turbo.py; --tree's text is checked
    # against the copy.
    sys.path.insert(0, args.tree)
    from models.tt_dit.experimental.lora import h3_adapter_loader as loader

    assert str(Path(loader.__file__).resolve()).startswith(str(Path(args.tree).resolve())), loader.__file__
    src = (Path(args.tree) / "models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3_turbo.py").read_text()
    for line in (
        "bits = tensor.float().contiguous().view(torch.int32)",
        "noise = torch.randint(0, 1 << 16, bits.shape, dtype=torch.int32, generator=generator)",
        "return ((bits + noise) & ~0xFFFF).view(torch.float32).to(torch.bfloat16)",
        "generator = torch.Generator().manual_seed(0)",
    ):
        assert line in src, f"the tree's merge differs from the copy here: {line}"

    def round_bf16_stochastic(tensor, generator):
        bits = tensor.float().contiguous().view(torch.int32)
        noise = torch.randint(0, 1 << 16, bits.shape, dtype=torch.int32, generator=generator)
        return ((bits + noise) & ~0xFFFF).view(torch.float32).to(torch.bfloat16)

    index = json.loads((Path(args.ckpt) / "diffusion_pytorch_model.safetensors.index.json").read_text())["weight_map"]
    handles = {}

    def weight(key):
        shard = index[key]
        if shard not in handles:
            handles[shard] = safe_open(str(Path(args.ckpt) / shard), framework="pt", device="cpu")
        return handles[shard].get_tensor(key)

    generator = torch.Generator().manual_seed(0)
    out = open(args.out, "a")
    print("start", args.leaf, flush=True)
    groups, block, done = {}, None, 0
    t0 = time.time()

    def flush():
        nonlocal groups, done
        for group_name, group in groups.items():
            leaf = payload(Path(args.leaf) / f"{group_name}.tensorbin")
            base = payload(Path(args.base_leaf) / f"{group_name}.tensorbin")
            row = {"leaf": group_name, "targets": [g["key"] for g in group], "ckpt_dtype": group[0]["dtype"]}
            row["leaf_elems"], row["base_leaf_elems"] = int(leaf.size), int(base.size)
            if leaf.size == base.size:
                row["leaf_changed"], row["leaf_hist"] = steps(leaf, base)
            if args.other_leaf:
                other = payload(Path(args.other_leaf) / f"{group_name}.tensorbin")
                row["other_elems"] = int(other.size)
                if other.size == leaf.size:
                    row["other_changed"], row["other_hist"] = steps(leaf, other)
            row["fp_leaf"] = fingerprint([leaf])
            row["fp_base_leaf"] = fingerprint([base])
            row["fp_base_ckpt"] = fingerprint([g["base"] for g in group])
            row["fp_stochastic"] = fingerprint([g["sto"] for g in group])
            row["fp_plain"] = fingerprint([g["plain"] for g in group])
            for kind in ("sto", "plain"):
                changed, hist = 0, np.zeros(9, dtype=np.int64)
                for g in group:
                    c, h = steps(g[kind], g["base"])
                    changed += c
                    hist += np.array(h)
                row[f"{kind}_changed"], row[f"{kind}_hist"] = changed, hist.tolist()
            row["delta_abs_mean_over_ulp"] = float(np.mean([g["rel"] for g in group]))
            row["leaf_is_stochastic"] = row["fp_leaf"] == row["fp_stochastic"]
            row["leaf_is_plain"] = row["fp_leaf"] == row["fp_plain"]
            row["leaf_is_base"] = row["fp_leaf"] == row["fp_base_leaf"]
            row["base_layout_ok"] = row["fp_base_leaf"] == row["fp_base_ckpt"]
            row["t"] = round(time.time() - t0, 1)
            out.write(json.dumps(row) + "\n")
            out.flush()
            print(group_name, row.get("leaf_changed"), row["leaf_is_stochastic"], row["leaf_is_plain"], row["t"], flush=True)
        if groups:
            done += 1
        groups = {}

    for key, delta in loader.iter_h3_host_deltas(args.adapter, ("",), scale=args.strength):
        this = re.match(r"^(.*blocks\.\d+)\.", key).group(1)
        if this != block:
            flush()
            block = this
            if args.limit and done >= args.limit:
                break
        # The generator is drawn for every target in order, kept or not, as the tree does.
        w = weight(key)
        assert w.shape == delta.shape, (key, w.shape, delta.shape)
        if w.dtype == torch.bfloat16:
            exact = w.float() + delta
            sto = round_bf16_stochastic(exact, generator)
            plain = exact.to(torch.bfloat16)
        else:  # the tree adds in the checkpoint's dtype; the cache then rounds to bf16
            sto = plain = (w + delta.to(w.dtype)).to(torch.bfloat16)
        wf = w.float().abs().clamp(min=1e-30)
        ulp = torch.pow(2.0, torch.floor(torch.log2(wf)) - 7)
        rel = float((delta.abs() / ulp).mean())
        groups.setdefault(leaf_name(key), []).append(
            {"key": key, "dtype": str(w.dtype), "base": bits_of(w.to(torch.bfloat16)), "sto": bits_of(sto),
             "plain": bits_of(plain), "rel": rel}
        )
    flush()
    out.write(json.dumps({"end": True, "blocks": done, "seconds": round(time.time() - t0, 1)}) + "\n")
    out.close()


if __name__ == "__main__":
    main()
