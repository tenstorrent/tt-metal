# SPDX-License-Identifier: Apache-2.0
"""Decoded packed rows against HF's _fp8_round_trip (taken from the reference source) on random rows, bit for bit.
python tt/engram/check_tables.py <hf snapshot> <packed dir> <modeling_hy_v4_flash.py> [rows per layer]"""
import ast
import json
import struct
import sys

import numpy as np
import torch

torch.set_num_threads(4)
snap, out, src = sys.argv[1:4]
n = int(sys.argv[4]) if len(sys.argv) > 4 else 20000
text = open(src).read()
fn = next(f for f in ast.parse(text).body if isinstance(f, ast.FunctionDef) and f.name == "_fp8_round_trip")
ns = {"torch": torch}
exec(ast.get_source_segment(text, fn), ns)
wm = json.load(open(f"{snap}/model.safetensors.index.json"))["weight_map"]
g = np.random.default_rng(1)
bad = 0
for l in (1, 11, 21, 31):
    name = f"model.layers.{l}.engram_layer.multi_head_embedding.embedding.weight"
    path = f"{snap}/{wm[name]}"
    with open(path, "rb") as f:
        k = struct.unpack("<Q", f.read(8))[0]
        h = json.loads(f.read(k))[name]
    R = h["shape"][0]
    raw = np.memmap(path, np.uint16, "r", offset=8 + k + h["data_offsets"][0], shape=(R, 96))
    pk = np.memmap(f"{out}/layer{l}.e4m3", np.uint8, "r", shape=(R, 98))
    idx = np.concatenate([np.arange(b, b + 100) for b in g.integers(0, R - 100, n // 100)] + [[0, 1, R - 2, R - 1]])  # runs of 100 rows
    x = torch.from_numpy(raw[idx].astype(np.int32) << 16).view(torch.float32)
    p = pk[idx]
    want = ns["_fp8_round_trip"](x)
    amax = torch.from_numpy(p[:, 96:].copy().view(np.uint16).astype(np.int32) << 16).view(torch.float32)
    scale = amax.clamp(min=1e-12) / 448.0
    got = torch.from_numpy(p[:, :96].copy()).view(torch.float8_e4m3fn).to(torch.float32) * scale
    neg0 = int(((got.view(torch.int32) != want.view(torch.int32)) & (got == want)).sum())
    bad += int((got != want).sum())
    w16 = ns["_fp8_round_trip"](x.to(torch.bfloat16))
    print(f"layer {l}: rows {len(idx)}, values differing {int((got != want).sum())} (sign of zero only: {neg0}); all-zero rows "
          f"{int((amax == 0).sum())}; |x| max {float(x.abs().max()):.4f}; a bf16 round trip would differ in "
          f"{float((w16.float() != want.to(torch.bfloat16).float()).float().mean()) * 100:.2f}% of the values", flush=True)  # fmt: skip
sys.exit(bad != 0)
