# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Compressed routed-expert weights for ttnn.experimental.moe_block's flat routed expert (flat_routed_expert and
routed_experts_combine: FlatLayoutOptions(compressed_weights=True) plus their weight_tables argument).

Every weight tile is bfp4, bfp2 or zero (no bfp8: a block never outgrows its bfp4 size, so the op's weight rings keep
their bfp4-sized slots), packed back to back in DRAM in the order each core reads its blocks, zero tiles taking no
bytes. Each gate/up and down core has a table - its blocks' DRAM offsets and sizes and their per-tile formats, the
layout of the op's kernels/compressed_tables.hpp - in a third DRAM tensor where the plan places it (as_dict:
gate_up_table_offsets / down_table_offsets); the core copies it into its L1 arena at the start of a call.

    lay = flat_routed_expert_plan(..., layout=FlatLayoutOptions(compressed_weights=True)).as_dict()
    packed = pack_compressed_flat_weights(W_l, lay, codes_fn)          # one device's experts
    w_gu, w_d, tables = upload_compressed_flat_weights(packed, device)  # (or a list of them: one a mesh device)
    y = ttnn.experimental.moe_block.flat_routed_expert(..., w_gu, w_d, ..., layout=..., weight_tables=tables)

The blocks are the bfp4 layout's (flat_routed_expert_weights.flat_weight_regions): a gate/up core's [KBLK x (gate, up)
x pairs] tiles of each expert's K block, a down core's [K block x columns]; only their placement in DRAM differs.

Format maps (codes_fn): random_codes (synthetic shares), uniform_codes, or a BitSculpt BSPM archive (load_bspm +
bspm_codes: per layer, per checkpoint expert, per projection).
"""

from __future__ import annotations

import gzip
from pathlib import Path
from typing import Callable, NamedTuple, Optional

import numpy as np
import torch

import ttnn
from models.demos.deepseek_v3_b1.compressed_tensor import tile_utils

KBLK = 8  # K tiles a gate/up block (the plan's kKBlk)
# CompressedTensor's format codes (gen_metadata_for_core's): 0 bfp8, 1 bfp4, 2 bfp2, 3 zero; their mantissa bits and
# packed tile bytes
CODE_BFP8, CODE_BFP4, CODE_BFP2, CODE_ZERO = 0, 1, 2, 3
MANT_BITS = {CODE_BFP4: 3, CODE_BFP2: 1}
TILE_BYTES = {CODE_BFP8: 1088, CODE_BFP4: 576, CODE_BFP2: 320, CODE_ZERO: 0}
_TILE_BYTES = np.array([TILE_BYTES[c] for c in range(4)], dtype=np.int64)
DRAM_ALIGN = 64


def down_k_block_tiles(pcd, it):
    """The plan's FlatRoutedExpertPlan::down_k_block_tiles."""
    return max(k for k in (8, 4, 2, 1) if k * pcd <= 16 and it % k == 0)


def meta_words(block_tiles):
    """Words of a block's per-tile formats in a table (compressed_tables.hpp)."""
    return block_tiles // 10 + 1


def metadata(codes: np.ndarray, ct: int) -> np.ndarray:
    """compressed_custom_mm's per-tile metadata of blocks of codes [B, kt x ct] (row-major [K tile][column]):
    [B, meta_words] uint32 - gen_metadata_for_core's words, for many blocks at once (10 tiles a word: the previous
    tile's format in bits 1:0, then per tile its unpack-B bit - column 0 - and its format; formats 0 zero, 1 bfp2,
    2 bfp4, 3 bfp8; the first word's previous format is zero's)."""
    codes = np.asarray(codes, dtype=np.int64)
    B, n = codes.shape
    fmt = 3 - codes  # (CompressedTensor's code -> the LLK's format)
    words = -(-n // 10)
    fields = np.zeros((B, words * 10), dtype=np.int64)
    fields[:, :n] = (fmt << 1) | ((np.arange(n) % ct) == 0)
    shifts = np.arange(10, dtype=np.int64) * 3 + 2
    out = (fields.reshape(B, words, 10) << shifts).sum(axis=2)
    out[:, 1:] |= fmt[:, 9 : 10 * (words - 1) : 10]
    res = np.zeros((B, meta_words(n)), dtype=np.uint32)
    res[:, :words] = out.astype(np.uint32)
    return res


# ---------------------------------------------------------------------------------------------------------------------
# format maps: codes_fn(name, local expert, k_tiles, n_tiles) -> [k_tiles, n_tiles] codes, name "wg" / "wu" / "wd"
# ---------------------------------------------------------------------------------------------------------------------


def random_codes(shares, seed=0):
    """A codes_fn: each matrix's tiles get formats at random with these (bfp4, bfp2, zero) shares."""
    rng = np.random.default_rng(seed)

    def codes_fn(name, expert, kt, nt):
        n = kt * nt
        counts = np.floor(np.array(shares) * n).astype(int)
        counts[int(np.argmax(shares))] += n - counts.sum()
        codes = np.repeat(np.array([CODE_BFP4, CODE_BFP2, CODE_ZERO]), counts)
        rng.shuffle(codes)
        return codes.reshape(kt, nt).astype(np.uint8)

    return codes_fn


def uniform_codes(code=CODE_BFP4):
    """A codes_fn: every tile in one format (bfp4: the bfp4 weights through the compressed path)."""
    return lambda name, expert, kt, nt: np.full((kt, nt), code, dtype=np.uint8)


_BSPM_HEADER = 64


def load_bspm(path) -> dict:
    """A BitSculpt BSPM file (.bspm, or .bspm.gz as tt-blaze-artifacts ships them): its header fields and codes
    [n_experts, 3 (gate, up, down), tiles_per_proj] as CompressedTensor's codes (bspm_loader's remap), each projection's
    tiles in the checkpoint's [out, in] row-major order."""
    from models.demos.deepseek_v3_b1.compressed_tensor import bspm_loader as bl

    path = Path(path)
    raw = gzip.open(path, "rb").read() if path.suffix == ".gz" else path.read_bytes()
    if raw[:4] == b"vers":
        raise RuntimeError(f"{path} is a Git LFS pointer: git lfs pull the archive first")
    magic, version, layer, n_experts, n_proj, tiles, _, _, tile_size, _, budget, _ = bl._BSPM_STRUCT.unpack(
        raw[: bl._BSPM_STRUCT.size]
    )
    assert magic == bl._BSPM_MAGIC and version == bl._BSPM_VERSION, f"{path}: not a BSPM v1 file"
    assert tile_size == 32, f"{path}: {tile_size}x{tile_size} tiles - the flat expert's weights are 32x32 tiles"
    body = np.frombuffer(raw, dtype=np.uint8, count=n_experts * n_proj * tiles, offset=_BSPM_HEADER)
    codes = bl.remap_bspm_to_ttnn(body.reshape(n_experts, n_proj, tiles)).astype(np.uint8)
    return dict(layer=layer, n_experts=n_experts, tiles_per_proj=tiles, budget=budget / 1000, codes=codes, path=path)


def bspm_layer_file(bspm_dir, layer: int) -> Path:
    """The BSPM of `layer` in an archive directory (tt-blaze-artifacts' layout: layer_{i}/precision_map_*.bspm[.gz])."""
    d = Path(bspm_dir) / f"layer_{layer}"
    hits = sorted(d.glob("precision_map*.bspm*"))
    assert len(hits) == 1, f"compressed experts: {len(hits)} BSPM files in {d}"
    return hits[0]


def bspm_codes(bspm: dict, expert_of: Callable[[int], int]):
    """A codes_fn from a loaded BSPM (load_bspm): local expert e is checkpoint expert expert_of(e); a [K, N] matrix's
    codes are its projection's [out, in] tile map transposed (as the b1 decode's weight prep reads it)."""
    proj = {"wg": 0, "wu": 1, "wd": 2}

    def codes_fn(name, expert, kt, nt):
        flat = bspm["codes"][expert_of(expert), proj[name]]
        assert flat.size == kt * nt, f"BSPM {bspm['path']}: {flat.size} tiles a projection, the weight has {kt}x{nt}"
        return np.ascontiguousarray(flat.reshape(nt, kt).T)

    return codes_fn


# ---------------------------------------------------------------------------------------------------------------------
# packing
# ---------------------------------------------------------------------------------------------------------------------


class CompressedMatrix(NamedTuple):
    """One [K, N] weight matrix compressed: its tiles' bytes back to back in row-major tile order, and per tile its
    code, byte offset in `data` and bytes."""

    codes: np.ndarray  # [kt, nt] uint8
    data: np.ndarray  # uint8
    offset: np.ndarray  # [kt x nt] int64
    size: np.ndarray  # [kt x nt] int64

    def dequantized(self) -> torch.Tensor:
        """The matrix as the device holds it (each tile decoded from its format, zero tiles zero), float32."""
        kt, nt = self.codes.shape
        tiles = np.zeros((kt * nt, 32, 32), dtype=np.float32)
        flat = self.codes.reshape(-1)
        for code, mant in MANT_BITS.items():
            idx = np.nonzero(flat == code)[0]
            if idx.size:
                raw = np.ascontiguousarray(
                    self.data[(self.offset[idx][:, None] + np.arange(TILE_BYTES[code])).reshape(-1)]
                )
                vals = np.asarray(tile_utils._UNPACK_FN[mant](raw.view(np.uint32), row_major_output=True))
                tiles[idx] = vals.reshape(idx.size, 32, 32)
        return torch.from_numpy(tiles.reshape(kt, nt, 32, 32).transpose(0, 2, 1, 3).reshape(kt * 32, nt * 32).copy())


def compress_matrix(w: torch.Tensor, codes: np.ndarray) -> CompressedMatrix:
    """w [K, N] (any float dtype) with per-tile codes [K/32, N/32] (bfp4 / bfp2 / zero) compressed - every tile of a
    format packed in one call (tile_utils' SIMD packers take tiles stacked)."""
    kt, nt = w.shape[0] // 32, w.shape[1] // 32
    codes = np.asarray(codes, dtype=np.uint8)
    assert codes.shape == (kt, nt), (codes.shape, kt, nt)
    assert not (codes == CODE_BFP8).any(), "compressed flat weights: no bfp8 tile (it can outgrow a bfp4 slot)"
    flat = codes.reshape(-1)
    size = _TILE_BYTES[flat]
    offset = np.concatenate([[0], np.cumsum(size)[:-1]]).astype(np.int64)
    data = np.zeros(int(size.sum()), dtype=np.uint8)
    tiles = w.float().numpy().reshape(kt, 32, nt, 32).transpose(0, 2, 1, 3).reshape(kt * nt, 32, 32)
    for code, mant in MANT_BITS.items():
        idx = np.nonzero(flat == code)[0]
        if idx.size:
            packed = np.asarray(
                tile_utils._PACK_FN[mant](np.ascontiguousarray(tiles[idx]).reshape(-1), row_major_input=True)
            ).view(np.uint8)
            assert packed.size == idx.size * TILE_BYTES[code], (packed.size, idx.size, code)
            data[(offset[idx][:, None] + np.arange(TILE_BYTES[code])).reshape(-1)] = packed
    return CompressedMatrix(codes, data, offset, size)


class PackedCompressedFlatWeights(NamedTuple):
    lay: dict
    gate_up: list  # per DRAM bank: its bytes (np.uint8)
    down: list  # per DRAM bank
    tables: list  # per DRAM bank: the cores' tables there (np.uint8, weight_table_bank_bytes)
    dequantized: Optional[list]  # per local expert (Wg, Wu, Wd) as the device holds them (float32), for references
    tile_counts: dict  # format -> tiles


def assemble_compressed_flat_weights(mats, lay, dequantize=False) -> PackedCompressedFlatWeights:
    """One device's compressed experts - mats[e] = (Wg, Wu, Wd) CompressedMatrix (Wg / Wu [H, I], Wd [I, H]) - in the
    DRAM layout and tables of plan `lay` (as_dict of a plan made with compressed_weights)."""
    assert lay.get("compressed_weights"), "compressed flat weights: the plan must be made with compressed_weights"
    assert not lay.get("units_per_core"), "compressed flat weights: whole gate / up tile pairs (no 16-column units)"
    banks = lay["dram_banks"]
    RG, NP, kb_gu = lay["column_groups_per_weight_slot"], lay["gate_up_pairs_per_core"], lay["gate_up_k_blocks"]
    E = len(mats)
    ht, it = mats[0][0].codes.shape
    flat = [m for ms in mats for m in ms]  # (matrix 3 e + g: gate, up, down of expert e)
    datas = np.concatenate([m.data for m in flat])
    bases = np.concatenate([[0], np.cumsum([m.data.size for m in flat])[:-1]]).astype(np.int64)
    nt_max = max(m.size.size for m in flat)
    m_off = np.zeros((len(flat), nt_max), dtype=np.int64)
    m_size = np.zeros((len(flat), nt_max), dtype=np.int64)
    m_code = np.zeros((len(flat), nt_max), dtype=np.uint8)
    for i, m in enumerate(flat):
        m_off[i, : m.size.size], m_size[i, : m.size.size], m_code[i, : m.size.size] = m.offset, m.size, m.codes.ravel()

    def gather(mat, tile, block_tiles):
        """The bytes of tiles (mat[i], tile[i]) in order, and the bytes and codes of each block of block_tiles."""
        start, size = bases[mat] + m_off[mat, tile], m_size[mat, tile]
        out_start = np.concatenate([[0], np.cumsum(size)[:-1]])
        data = datas[np.repeat(start - out_start, size) + np.arange(int(size.sum()))]
        return data, size.reshape(-1, block_tiles).sum(axis=1), m_code[mat, tile].reshape(-1, block_tiles)

    tbytes = lay["weight_table_bytes"]
    tables = [np.zeros(lay["weight_table_bank_bytes"], np.uint8) for _ in range(banks)]

    def put_table(bank, at, offsets, nbytes, codes, ct):
        """A core's table (compressed_tables.hpp) at byte `at` of bank `bank`'s tables."""
        assert (nbytes % DRAM_ALIGN == 0).all()
        words = np.concatenate([offsets, nbytes, metadata(codes, ct).reshape(-1)]).astype(np.uint32)
        raw = words.view(np.uint8)
        assert raw.size <= tbytes, (raw.size, tbytes)
        tables[bank][at : at + raw.size] = raw

    # gate/up: weight slot r is bank r; its cores (r, j) read column group r RG + j: per expert, per K block, the
    # [KBLK x (gate, up) x NP] block - each core's blocks together, in the order it reads them
    gate_up = [np.zeros(0, np.uint8) for _ in range(banks)]
    e_, c_, k_, p_, g_ = np.meshgrid(
        np.arange(E), np.arange(kb_gu), np.arange(KBLK), np.arange(NP), np.arange(2), indexing="ij"
    )
    mat_gu = (3 * e_ + g_).reshape(-1)
    for r in range(lay["gate_up_weight_slots"]):
        parts, off = [], 0
        for j in range(RG):
            ci = r * RG + j
            tile = ((c_ * KBLK + k_) * it + ci * NP + p_).reshape(-1)
            data, nbytes, codes = gather(mat_gu, tile, KBLK * NP * 2)
            offsets = off + np.concatenate([[0], np.cumsum(nbytes)[:-1]])
            put_table(r, lay["gate_up_table_offsets"][ci], offsets, nbytes, codes, 2 * NP)
            parts.append(data)
            off += int(nbytes.sum())
        gate_up[r] = np.concatenate(parts)

    # down: core d's block b = e x blocks + c (its [kd x pcd] columns from its first column) in the bank of pattern
    # entry b % banks, each bank's blocks in order (cores in order)
    down = [[] for _ in range(banks)]
    down_off = [0] * banks
    pcds, col0s, pats = lay["down_columns_per_core"], lay["down_first_columns"], lay["down_bank_patterns"]
    for d in range(lay["down_core_count"]):
        pcd, col0, pat = pcds[d], col0s[d], pats[d]
        kd = down_k_block_tiles(pcd, it)
        nb = it // kd
        e_, c_, k_, p_ = np.meshgrid(np.arange(E), np.arange(nb), np.arange(kd), np.arange(pcd), indexing="ij")
        data, nbytes, codes = gather((3 * e_ + 2).reshape(-1), ((c_ * kd + k_) * ht + col0 + p_).reshape(-1), kd * pcd)
        starts = np.concatenate([[0], np.cumsum(nbytes)[:-1]])
        offsets = np.zeros(E * nb, dtype=np.int64)
        for b in range(E * nb):
            bank = pat[b % banks]
            offsets[b] = down_off[bank]
            down[bank].append(data[starts[b] : starts[b] + nbytes[b]])
            down_off[bank] += int(nbytes[b])
        put_table(pat[0], lay["down_table_offsets"][d], offsets, nbytes, codes, pcd)
    down = [np.concatenate(s) if s else np.zeros(0, np.uint8) for s in down]

    counts = {
        name: int(sum((m.codes == code).sum() for m in flat))
        for code, name in ((CODE_BFP4, "bfp4"), (CODE_BFP2, "bfp2"), (CODE_ZERO, "zero"))
    }
    deq = [tuple(m.dequantized() for m in ms) for ms in mats] if dequantize else None
    return PackedCompressedFlatWeights(lay, gate_up, down, tables, deq, counts)


def pack_compressed_flat_weights(
    W_l, lay, codes_fn: Callable[[str, int, int, int], np.ndarray], dequantize=True
) -> PackedCompressedFlatWeights:
    """One device's experts (Wg [H, I], Wu [H, I], Wd [I, H] each) compressed for plan `lay` (as_dict of a plan made
    with compressed_weights). codes_fn: the format map (random_codes, uniform_codes, bspm_codes). dequantize: keep the
    weights as the device holds them (packed.dequantized), for references."""
    cache = {}  # (the same tensor with the same formats, e.g. a test's weight sets reused: compressed once)

    def matrix(w, codes):
        key = (id(w), codes.tobytes())
        if key not in cache:
            cache[key] = compress_matrix(w, codes)
        return cache[key]

    mats = [
        tuple(
            matrix(w, np.asarray(codes_fn(name, e, w.shape[0] // 32, w.shape[1] // 32), dtype=np.uint8))
            for name, w in (("wg", wg), ("wu", wu), ("wd", wd))
        )
        for e, (wg, wu, wd) in enumerate(W_l)
    ]
    return assemble_compressed_flat_weights(mats, lay, dequantize=dequantize)


# ---------------------------------------------------------------------------------------------------------------------
# upload
# ---------------------------------------------------------------------------------------------------------------------


PAGE_BYTES = 2048  # a row-major page: one bank's bytes as rows of this (a multi-MB page would not fit dispatch)


def _bank_tensor(per_device, banks, device):
    """per_device[n][bank] bytes -> a uint8 DRAM tensor width-sharded over the banks (shard i = bank i, its bytes as
    rows of PAGE_BYTES, stored contiguously in the bank), device n's rows on mesh device n (one device: no mapper);
    the shards padded to the largest."""
    size = max(max(b.size for b in banks_) for banks_ in per_device)
    size = max(-(-size // PAGE_BYTES) * PAGE_BYTES, PAGE_BYTES)
    rows = size // PAGE_BYTES
    host = np.zeros((len(per_device), banks, size), dtype=np.uint8)
    for n, banks_ in enumerate(per_device):
        for b, data in enumerate(banks_):
            host[n, b, : data.size] = data
    host = host.reshape(len(per_device), banks, rows, PAGE_BYTES).transpose(0, 2, 1, 3)
    host = np.ascontiguousarray(host).reshape(len(per_device) * rows, banks * PAGE_BYTES)
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(banks - 1, 0))})
    mc = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        ttnn.BufferType.DRAM,
        ttnn.ShardSpec(grid, [rows, PAGE_BYTES], ttnn.ShardOrientation.ROW_MAJOR),
    )
    return ttnn.from_torch(
        torch.from_numpy(host),
        dtype=ttnn.uint8,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=mc,
        mesh_mapper=ttnn.ShardTensorToMesh(device, dim=0) if len(per_device) > 1 else None,
    )


def upload_compressed_flat_weights(packed, device):
    """(gate/up weights, down weights, weight tables) on the device: three uint8 DRAM tensors, a shard a bank. packed:
    one PackedCompressedFlatWeights (one device) or a list of them, one a mesh device in row-major order."""
    per = [packed] if isinstance(packed, PackedCompressedFlatWeights) else list(packed)
    banks = per[0].lay["dram_banks"]
    return tuple(_bank_tensor([getattr(p, f) for p in per], banks, device) for f in ("gate_up", "down", "tables"))


def compressed_bytes(packed: PackedCompressedFlatWeights):
    """(compressed bytes, bfp4 bytes) of the weights: what the reads move against the bfp4 layout's."""
    n = sum(packed.tile_counts.values())
    got = sum(TILE_BYTES[c] * packed.tile_counts[name] for c, name in ((1, "bfp4"), (2, "bfp2"), (3, "zero")))
    return got, n * TILE_BYTES[CODE_BFP4]
