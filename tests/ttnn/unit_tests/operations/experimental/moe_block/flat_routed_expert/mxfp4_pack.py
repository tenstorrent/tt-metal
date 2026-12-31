# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""EXPERIMENT: MXFP4 experts repacked, losslessly, into the layout kernels/mx_decode.hpp reads (see MXFP4.md)."""

import json
import os
import re
import struct

import numpy as np
import torch

import ttnn

VAL2 = np.array([0, 1, 2, 3, 4, 6, 8, 12])  # MXFP4 magnitude code -> 2 x value
OURS = np.zeros(16, np.uint8)
for i, v in enumerate([0, 2, 4, 6, 8, 1, 12, 3]):
    OURS[v] = i  # 2 x value -> the decoder's code


def _reader(path):
    """get(key) -> uint8 array, and the keys: of one safetensors file, or of a checkpoint directory with an index."""
    if os.path.isdir(path):
        with open(os.path.join(path, "model.safetensors.index.json")) as h:
            files = {k: os.path.join(path, f) for k, f in json.load(h)["weight_map"].items()}
    else:
        with open(path, "rb") as h:
            files = {k: path for k in json.loads(h.read(struct.unpack("<Q", h.read(8))[0])) if k != "__metadata__"}

    def get(key):
        with open(files[key], "rb") as h:
            n = struct.unpack("<Q", h.read(8))[0]
            t = json.loads(h.read(n))[key]
            a, b = t["data_offsets"]
            h.seek(8 + n + a)
            return np.frombuffer(h.read(b - a), np.uint8).reshape(t["shape"])

    return get, files


def load(path, layer=None, experts=4):
    """Per expert (gate, down, up): (2 x value signed int8 [K, N], scale byte [K / 32, N]); K = the input axis.
    Names: compressed-tensors' weight_packed / weight_scale, or DeepSeek's weight / scale. Code 8 (-0) becomes 0."""
    get, keys = _reader(path)
    pat = re.compile(r"(.*layers\.(\d+)\..*experts\.)0\.w1\.(weight_scale|scale)$")
    found = [m for m in map(pat.match, sorted(keys)) if m and "shared" not in m[1] and layer in (None, int(m[2]))]
    assert found, f"no MXFP4 experts in {path} (layer {layer})"
    pre, scale = found[0][1], found[0][3]
    weight = "weight" if scale == "scale" else "weight_packed"
    out = []
    for e in range(experts):
        ms = []
        for w in ("w1", "w2", "w3"):
            p, s = get(f"{pre}{e}.{w}.{weight}"), get(f"{pre}{e}.{w}.{scale}")
            c = np.stack([p & 15, p >> 4], -1).reshape(p.shape[0], -1)
            v = VAL2[c & 7].astype(np.int8) * np.where(c & 8, -1, 1).astype(np.int8)
            ms.append((torch.from_numpy(v.T.copy()), torch.from_numpy(s.T.copy())))
        out.append(ms)
    return out


def random_experts(H, I, experts=4, seed=0):
    """load()'s format, random: every code, scales 2^-8 .. 2^-6 (close enough together for bfp8 tiles to hold them)."""
    g = np.random.default_rng(seed)

    def one(k, n):
        v = VAL2[g.integers(0, 8, (k, n))] * g.choice([-1, 1], (k, n))
        return torch.from_numpy(v.astype(np.int8)), torch.from_numpy(
            g.integers(119, 122, (k // 32, n)).astype(np.uint8)
        )

    return [[one(H, I), one(I, H), one(H, I)] for _ in range(experts)]


def values(m):
    """The exact weights [K, N], float32: one scale per 32 elements along K, the matmul's reduction axis."""
    v, s = m
    return v.float() / 2 * torch.exp2(s.float() - 127).repeat_interleave(32, 0)


def units(v, s):
    """v [n, 32 K, 32 N] int8 (2 x value), s [n, 32 N] scale bytes, n a multiple of 8 -> [n, 576] bytes in stream order."""
    v = v.transpose(1, 2).numpy()
    n = v.shape[0]
    c = OURS[np.abs(v)] | np.where(v < 0, 8, 0).astype(np.uint8)
    f = lambda a: np.concatenate(
        [
            a[:, :16, :16].reshape(n, 256),
            a[:, :16, 16:].reshape(n, 256),
            a[:, 16:, :16].reshape(n, 256),
            a[:, 16:, 16:].reshape(n, 256),
        ],
        1,
    )
    c = f(c)
    s = s.numpy()
    assert s.max() < 253
    s = np.where(s == 0, 0, s + 2).astype(np.uint8)
    ex = np.concatenate([s[:, :16], s[:, :16], s[:, 16:], s[:, 16:]], 1)
    codes = (c[0::2] | c[1::2] << 4).reshape(n // 8, 4096)
    return np.concatenate([codes, ex.reshape(n // 8, 512)], 1).reshape(n, 576)


def banks_of(experts, lay, E):
    """-> (gate/up, down) uint8 [banks, tiles a bank, 576]"""
    B, nu, RG, NP, KB = (
        lay["dram_banks"],
        lay.get("units_per_core") or 0,
        lay["column_groups_per_weight_slot"],
        lay["gate_up_pairs_per_core"],
        lay["gate_up_k_blocks"],
    )
    T = lambda w: w.view(w.shape[0] // 32, 32, w.shape[1] // 32, 32).permute(0, 2, 1, 3)
    TS = lambda s: s.view(s.shape[0], s.shape[1] // 32, 32)
    ne = len(experts)

    def cat(g, u, h):
        r = g.shape[0]
        return torch.stack([g.reshape(r, -1, h), u.reshape(r, -1, h)], 2).reshape(r, -1)

    h = 16 if nu else 32
    w = nu or 2 * NP
    gu = [(T(cat(g[0], u[0], h)), TS(cat(g[1], u[1], h))) for g, d, u in experts]
    regs = []
    for r in range(lay["gate_up_weight_slots"]):
        reg = np.zeros((ne, KB, RG, 8 * w, 576), np.uint8)
        for p in range(RG):
            cols = slice((r * RG + p) * w, (r * RG + p + 1) * w)
            for e, (v, s) in enumerate(gu):
                reg[e, :, p] = units(v[:, cols].reshape(-1, 32, 32), s[:, cols].reshape(-1, 32)).reshape(KB, 8 * w, 576)
        regs.append(reg[[e % ne for e in range(E)]].reshape(-1, 576))

    def lay_banks(regs):
        per = -(-len(regs) // B)
        regs = regs + [np.zeros_like(regs[0])] * (per * B - len(regs))
        return np.stack([np.concatenate([regs[b + i * B] for i in range(per)]) for b in range(B)])

    sub = lay["down_weight_region_tiles"]
    dregs = [np.zeros((sub, 576), np.uint8) for _ in range(lay["down_weight_regions_per_bank"] * B)]
    dn = [(T(d[0]), TS(d[1])) for g, d, u in experts]
    assert not any(lay.get("down_k_first") or [0])
    for d in range(lay["down_core_count"]):
        pc, c0, pat, base = (
            lay["down_columns_per_core"][d],
            lay["down_first_columns"][d],
            lay["down_bank_patterns"][d],
            lay["down_weight_region_bases"][d],
        )
        it = dn[0][0].shape[0]
        bt = max(k for k in (8, 4, 2, 1) if k * pc <= 16 and it % k == 0) * pc
        st = np.concatenate(
            [
                units(v[:, c0 : c0 + pc].reshape(-1, 32, 32), s[:, c0 : c0 + pc].reshape(-1, 32)).reshape(-1, bt, 576)
                for v, s in dn
            ]
        )
        nb = st.shape[0] // ne
        st = st.reshape(ne, nb, bt, 576)[[e % ne for e in range(E)]].reshape(-1, bt, 576)
        for b in set(pat):
            mine = st[[k for k in range(st.shape[0]) if pat[k % B] == b]].reshape(-1, 576)
            for i in range(pat.count(b)):
                x = mine[i * sub : (i + 1) * sub]
                dregs[(base + i) * B + b][: len(x)] = x
    return lay_banks(regs), lay_banks(dregs)


def replace(old, by, device):
    """Writes the bytes at the old bfp4 tensor's address: a raw 576 B page tensor in its place, then a bfp4 one again."""
    B, n, _ = by.shape
    adr, shape, mc = old.buffer_address(), old.shape, old.memory_config()
    assert old.shape[0] == n * 32, (old.shape, by.shape)
    w = torch.from_numpy(by.transpose(1, 0, 2).reshape(n, -1).copy().view(np.int32))
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(B - 1, 0))})
    rmc = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        ttnn.BufferType.DRAM,
        ttnn.ShardSpec(grid, (n, 144), ttnn.ShardOrientation.ROW_MAJOR),
    )
    ttnn.deallocate(old)
    raw = ttnn.from_torch(w, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=rmc)
    assert raw.buffer_address() == adr, (raw.buffer_address(), adr)
    ttnn.synchronize_device(device)
    ttnn.deallocate(raw)
    new = ttnn.allocate_tensor_on_device(shape, ttnn.bfloat4_b, ttnn.TILE_LAYOUT, device, mc)
    assert new.buffer_address() == adr
    return new
