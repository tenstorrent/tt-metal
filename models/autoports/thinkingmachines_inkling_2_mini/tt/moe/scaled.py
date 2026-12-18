# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Optional CPU expert cache with exact BF16 inner weights and separate FP32 factors."""

import argparse
import hashlib
import os
from pathlib import Path
from time import perf_counter

import torch
from safetensors.torch import load_file, save_file

from ...reference.weights import Checkpoint, dequantize
from .. import packing
from ..decoder.prepare import artifact, tile

KEYS = ("mlp.experts.w13_weight", "mlp.experts.w2_weight")


def scaled_artifact(ckpt, index):
    base = artifact(ckpt, index)
    if base is None:
        return None
    digest = hashlib.sha256(b"inkling.tp4.expert_inner_and_factors.v1")
    digest.update(base.name.encode())
    digest.update(Path(__file__).read_bytes())
    return base.parent.parent / "expert_tiles_scaled" / f"{index:02}_{digest.hexdigest()}.safetensors"


def inner_weights(ckpt, index):
    """Strip only the final scalar from NVFP4. MXFP8 has no such factor."""
    result = {}
    factors = torch.ones(128, 2)
    for col, key in enumerate(KEYS):
        name = f"layers.{index}.{key}"
        if name + "_amax" in ckpt.files:
            factors[:, col] = ckpt.raw(name + "_amax").float() / ckpt.raw(name + "_outer_scale_denominator").float()
            result[key] = dequantize(
                ckpt.raw(name), ckpt.raw(name + "_scale"), torch.ones(128), torch.ones(1), dtype=torch.bfloat16
            )
        else:
            result[key] = ckpt.tensor(name, dtype=torch.bfloat16)
    return result, factors


def factor_tile(factors):
    coeff = torch.zeros(32, 32)
    coeff[:16, :16] = factors.view(16, 16)
    return coeff


def verify(ckpt, index, path):
    # Exercise the same untile as the uploader and compare the reconstructed
    # expert to the original checkpoint's float32 decode on all four shards.
    saved = load_file(path)
    coeff = saved["factors"]
    if coeff.shape != (32, 32) or coeff.dtype != torch.float32 or not torch.isfinite(coeff).all():
        raise ValueError(f"Invalid outer factors at {path}")
    factors = coeff[:16, :16].reshape(128, 2)
    expert = (index * 19 + 1) % 128
    ref = {k: ckpt.tensor(f"layers.{index}.{k}", experts=slice(expert, expert + 1)) for k in KEYS}
    expected = [packing.expert(ref, rank) for rank in range(4)]
    for col, (key, tiles, width) in enumerate((("w13", 9 * 144, 2304), ("w2", 72 * 9, 288))):
        x = saved[key]
        if x.shape != (4 * 128 * tiles, 1024) or x.dtype != torch.bfloat16:
            raise ValueError(f"Invalid scaled expert tiles at {path}")
        sample = x.view(4, 128, tiles, 1024)[:, expert]
        inner = sample.reshape(-1, 2, 2, 16, 16).transpose(2, 3).contiguous().view(-1, width, 32)
        target = torch.cat([item[col] for item in expected]).view(-1, width, 32)
        if not torch.equal(inner.float() * factors[expert, col], target):
            raise ValueError(f"Reconstruction failed for {key} expert {expert} at {path}")


def build(ckpt, index):
    dst = scaled_artifact(ckpt, index)
    if dst is None:
        raise RuntimeError("Set INKLING_LOCAL to the model cache directory")
    if dst.exists():
        verify(ckpt, index, dst)
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    weights, factors = inner_weights(ckpt, index)
    parts = [packing.expert(weights, rank) for rank in range(4)]
    del weights
    data = {k: torch.cat([tile(p[j]) for p in parts]) for j, k in enumerate(("w13", "w2"))}
    del parts
    data["factors"] = factor_tile(factors)
    temp = dst.with_suffix(f".{os.getpid()}.part")
    save_file(data, temp)
    del data
    verify(ckpt, index, temp)
    temp.replace(dst)
    return dst


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("--layers", type=int, nargs="+", default=range(24))
    args = ap.parse_args()
    ckpt = Checkpoint(args.checkpoint)
    torch.set_num_threads(6)
    for index in args.layers:
        start = perf_counter()
        path = build(ckpt, index)
        print("verified", index, path.name, perf_counter() - start, flush=True)
