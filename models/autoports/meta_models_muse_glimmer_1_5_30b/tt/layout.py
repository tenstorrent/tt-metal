# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""DRAM layouts shared by decode and prefill (DESIGN.md): the 26 weight streams per layer, the LM head streams and the
paged KV blocks. The index maps are plain torch / numpy; ttnn is only touched by `upload`."""

from __future__ import annotations

import json
import os
from functools import lru_cache

import torch
from safetensors import safe_open

T = 32
CHIPS, BANKS, STREAMS, GROUP = 4, 8, 26, 24
H, FFN, HEAD_DIM, HEADS, KV_HEADS, LAYERS, VOCAB = 6656, 19968, 128, 32, 2, 52, 202048
HT, FT = H // T, FFN // CHIPS // T  # 208, 156
VOCAB_CHIP = 51200
WINDOW, BLOCK = 2048, 128
BLOCK_TILES = 32
TILE_BYTES = {"bfp8": 1088, "bfp4": 576, "bf16": 2048}

# phase -> (K tiles, columns per stream, streams that take part)
PHASES = {"qkvg": (HT, 3, 24), "o": (32, 8, 26), "gate": (HT, 6, 26), "up": (HT, 6, 26), "down": (FT, 8, 26)}
TENSORS = {"A": ("qkvg", "o"), "M": ("gate", "up", "down")}


def is_global(layer: int) -> bool:
    return layer % 4 == 3


def pad_group(n: int) -> int:
    return -(-n // GROUP) * GROUP


def stream_len(tensor: str, s: int) -> int:
    """tiles of stream s in tensor A / M (padded per phase to whole groups)"""
    return sum(pad_group(k * c) for k, c, n in (PHASES[p] for p in TENSORS[tensor]) if s < n)


def head_cols(s: int) -> int:
    return 64 if s < 24 else 32


def head_first_col(s: int) -> int:
    return 64 * s if s < 24 else 64 * 24 + 32 * (s - 24)


def head_len(s: int) -> int:
    return pad_group(HT * 8) * (head_cols(s) // 8)


def bank_rows(lens: list) -> int:
    """tiles per bank for stream lengths `lens` (26)"""
    full = max(lens[:24])
    return 3 * full + -(-(max(lens[24:]) // GROUP) // 4) * GROUP


def place(lens: list, s: int, i: torch.Tensor) -> tuple:
    """(bank, row) of tile i of stream s"""
    full = max(lens[:24])
    if s < 24:
        return torch.full_like(i, s % BANKS), (s // BANKS) * full + i
    g = i // GROUP
    return (s - 24) * 4 + g % 4, 3 * full + (g // 4) * GROUP + i % GROUP


def tiles_of(w: torch.Tensor) -> torch.Tensor:
    """[K, N] -> [K/32, N/32, 32, 32]"""
    k, n = w.shape
    return w.reshape(k // T, T, n // T, T).permute(0, 2, 1, 3)


def pack_streams(phases: list, lens: list) -> torch.Tensor:
    """phases: [(tiles [Kt, Nt, 32, 32], columns per stream, participating streams)] in stream order; or a callable
    first_col(s) / cols(s) for the LM head -> [32 * rows, 32 * BANKS]"""
    rows = bank_rows(lens)
    out = torch.zeros(rows, BANKS, T, T, dtype=phases[0][0].dtype)
    for s in range(STREAMS):
        parts = []
        for t, cols, n in phases:
            c0, c = (cols[0](s), cols[1](s)) if isinstance(cols, tuple) else (s * cols, cols)
            if s >= n or c == 0:
                continue
            x = t[:, c0 : c0 + c].reshape(-1, T, T)
            pad = pad_group(len(x)) - len(x)
            parts.append(torch.cat([x, torch.zeros(pad, T, T, dtype=x.dtype)]) if pad else x)
        if not lens[s]:
            continue
        x = torch.cat(parts)
        assert len(x) == lens[s], (s, len(x), lens[s])
        b, r = place(lens, s, torch.arange(len(x)))
        out[r, b] = x
    return out.permute(0, 2, 1, 3).reshape(rows * T, BANKS * T)


class Checkpoint:
    def __init__(self, path: str | None = None):
        if path is None:
            root = os.path.join(os.environ["HF_HOME"], "hub/models--meta-models--Muse-Glimmer-1.5-30B/snapshots")
            path = os.path.join(root, sorted(os.listdir(root))[0])
        self.path = path
        self.map = json.load(open(os.path.join(path, "model.safetensors.index.json")))["weight_map"]

    @lru_cache(maxsize=None)
    def _file(self, name):
        return safe_open(os.path.join(self.path, name), framework="pt")

    def get(self, name: str) -> torch.Tensor:
        name = name if name.startswith("lm_head") else "model.language_model." + name
        return self._file(self.map[name]).get_tensor(name).float()

    def layer(self, l: int, name: str) -> torch.Tensor:
        return self.get(f"layers.{l}.{name}.weight")


def rounded(folder: str, file: str) -> dict:
    """weights rounded to bfp8 by reference/gptq.py: the norm gains multiplied in, turned to [in, out] as here"""
    with safe_open(os.path.join(folder, file + ".safetensors"), framework="pt") as f:
        return {k: f.get_tensor(k).float().T for k in f.keys()}


def layer_tensors(ck: Checkpoint, l: int, folder: str = "") -> dict:
    """{"A" / "M": [4 chips, 1, rows * 32, 256] fp32}; folder: of the rounded weights, if they are used"""
    fold = lambda w, n: w.T * (1.0 + n)[:, None]  # noqa: E731
    n_in, n_ff = ck.layer(l, "input_layernorm"), ck.layer(l, "pre_feedforward_layernorm")
    q, k, v, g = (fold(ck.layer(l, f"self_attn.{p}_proj"), n_in) for p in ("q", "k", "v", "gate"))
    o = ck.layer(l, "self_attn.o_proj").T
    gate, up = (fold(ck.layer(l, f"mlp.{p}_proj"), n_ff) for p in ("gate", "up"))
    down = ck.layer(l, "mlp.down_proj").T
    if folder:
        r = rounded(folder, f"layer_{l:02d}")
        q, k, v, g, o, gate, up, down = (r[n] for n in ("q", "k", "v", "attn_gate", "o", "gate", "up", "down"))
    lens = {t: [stream_len(t, s) for s in range(STREAMS)] for t in TENSORS}
    out = {"A": [], "M": []}
    q4, f4 = HEADS * HEAD_DIM // CHIPS, FFN // CHIPS
    for c in range(CHIPS):
        kv = c // (CHIPS // KV_HEADS)
        sq, sf, sk = slice(c * q4, (c + 1) * q4), slice(c * f4, (c + 1) * f4), slice(kv * 128, (kv + 1) * 128)
        qkvg = torch.cat([q[:, sq], g[:, sq], k[:, sk], v[:, sk]], dim=1)
        out["A"].append(pack_streams([(tiles_of(qkvg), 3, 24), (tiles_of(o[sq]), 8, 26)], lens["A"]))
        ph = [(tiles_of(gate[:, sf]), 6, 26), (tiles_of(up[:, sf]), 6, 26), (tiles_of(down[sf]), 8, 26)]
        out["M"].append(pack_streams(ph, lens["M"]))
    return {t: torch.stack(x)[:, None] for t, x in out.items()}


def head_tensor(ck: Checkpoint, folder: str = "") -> torch.Tensor:
    w = rounded(folder, "lm_head")["lm_head"] if folder else ck.get("lm_head.weight").T * ck.get("norm.weight")[:, None]
    w = torch.nn.functional.pad(w, (0, CHIPS * VOCAB_CHIP - VOCAB))
    lens = [head_len(s) for s in range(STREAMS)]
    out = []
    for c in range(CHIPS):
        t = tiles_of(w[:, c * VOCAB_CHIP : (c + 1) * VOCAB_CHIP])
        # column-block major: 8 columns at a time, each block K-major and padded to whole groups
        pad = torch.zeros(pad_group(HT * 8) - HT * 8, T, T)
        blk = lambda s: torch.cat([x for j in range(0, head_cols(s), 8) for x in (
            t[:, head_first_col(s) + j : head_first_col(s) + j + 8].reshape(-1, T, T), pad)])  # fmt: skip
        rows = bank_rows(lens)
        o = torch.zeros(rows, BANKS, T, T)
        for s in range(STREAMS):
            x = blk(s)
            b, r = place(lens, s, torch.arange(len(x)))
            o[r, b] = x
        out.append(o.permute(0, 2, 1, 3).reshape(rows * T, BANKS * T))
    return torch.stack(out)[:, None]


def dram_mem(rows: int):
    import ttnn

    grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(BANKS - 1, 0))])
    spec = ttnn.ShardSpec(grid, [rows * T, T], ttnn.ShardOrientation.ROW_MAJOR)
    return ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.DRAM, spec)


def upload(mesh, make, dtype: str, cache: str | None = None):
    """make() -> [4, 1, rows * 32, 256] (chip c = row c), stored bank-sharded; host-tilised once, then from `cache`"""
    import ttnn

    dt = {"bfp8": ttnn.bfloat8_b, "bfp4": ttnn.bfloat4_b, "bf16": ttnn.bfloat16}[dtype]
    f = f"{cache}.{dtype}.tensorbin" if cache else None
    if f and os.path.exists(f):
        host = ttnn.load_tensor(f)
    else:
        host = ttnn.from_torch(make(), dtype=dt, layout=ttnn.TILE_LAYOUT, device=None,
                               mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0))  # fmt: skip
        if f:
            os.makedirs(os.path.dirname(f), exist_ok=True)
            ttnn.dump_tensor(f + ".tmp.tensorbin", host)
            os.replace(f + ".tmp.tensorbin", f)
    return ttnn.to_device(host, mesh, memory_config=dram_mem(int(host.shape[-2]) // T))
