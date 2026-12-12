# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Kernel-level cases for the data-movement compute group of the LLK 2.0 regen (k:tilize_with_val_padding_tilize_wh_38c32119
and its 128 sibling variants): the real ttnn ops whose compute kernels are tilize_metal2.cpp, tilize_wh.cpp,
untilize_metal2.cpp, untilize_wh_metal2.cpp, untilize codegen compute_untilize.cpp, eltwise_typecast.cpp,
transpose_wh_metal2.cpp (kernel/compute and data_movement/transpose) and transpose_xw_rm_single_tile_size.cpp.

Usage: compare.py kernel --case tools/llk2_regen/compare/cases/datamove.py:<case> --out r.json
       timing.py kernel --case tools/llk2_regen/compare/cases/datamove.py:<time_case> --out t.json

Every launch is a DRAM-interleaved tensor of the traced per-device shape (variants.json) put through the call the model
makes (ttnn.to_layout, ttnn.typecast, ttnn.permute, ttnn.embedding, ttnn.experimental.nlp_create_qkv_heads). A case
runs several launches and returns one output each, all judged bit-exact.

Cases
  board_<group>   every traced per-device shape of the group (the kernel ids need the board's 11x10 grid)
  sim_<group>     reduced shapes of the same forms, for ttsim (one launch per code path of the 2.0 kernel)
  time_<source>   one launch, the largest-share variant of that source (for timing.py)
  neg_typecast    B (DM_NEG=1) launches on an input with one element changed: must fail
  sim_specials    special bit patterns through the transposes and the bf16 -> uint8 typecast
  sim_keep10      a form no twin takes (row-major permute of Float32): B must print LLK2_SWITCH_MISS and match A
Groups: tilize_wh, tilize_bf16, tilize_fp32, embed, untilize_bf16, untilize_fp32, untilize_codegen, typecast,
        transpose_heads, permute_tiled, permute_rm.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402
import ttnn  # noqa: E402

DRAM = None  # ttnn.DRAM_MEMORY_CONFIG, set lazily (ttnn import order)

DT = {"bf16": ttnn.bfloat16, "fp32": ttnn.float32, "u32": ttnn.uint32, "u8": ttnn.uint8}
TORCH_DT = {"bf16": torch.bfloat16, "fp32": torch.float32}


SPECIAL_VALUES = [float("nan"), float("inf"), float("-inf"), 0.0, -0.0, 1e-40, 3.0e38, -3.0e38]


def _specials(t, seed, salt):
    """0.5% of the elements (fp32 view) each of nan, +-inf, +-0, a denormal, +-max; then cast by the caller."""
    g = torch.Generator().manual_seed(seed * 1000003 + salt + 17)
    flat = t.view(-1)
    n = flat.numel()
    k = max(1, n // 200)
    idx = torch.randint(0, n, (k * len(SPECIAL_VALUES),), generator=g)
    for j, v in enumerate(SPECIAL_VALUES):
        flat[idx[j * k : (j + 1) * k]] = v
    return t


def _gen(shape, dtype, seed, salt, special=False):
    g = torch.Generator().manual_seed(seed * 1000003 + salt)
    t = torch.randn(*shape, generator=g, dtype=torch.float32)
    t = t * torch.exp(torch.randn(*shape, generator=g) * 2.0)  # wide exponent range
    if special:
        _specials(t, seed, salt)
    return t.to(TORCH_DT[dtype])


def _dev(t, dtype, layout, device):
    return ttnn.from_torch(t, dtype=DT[dtype], layout=layout, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)


# ---- launch builders: each returns (launch, to_torch) for one traced call ------------------------------------------


def to_tile(shape, dtype="bf16", special=False):
    """RM -> TILE: ttnn.tilize (no padding) or ttnn.tilize_with_val_padding (padding), as ttnn.to_layout picks."""

    def build(device, seed, salt):
        x = _dev(_gen(shape, dtype, seed, salt, special), dtype, ttnn.ROW_MAJOR_LAYOUT, device)
        return (lambda: ttnn.to_layout(x, ttnn.TILE_LAYOUT)), x

    return build


def to_rm(shape, dtype="bf16", special=False):
    """TILE -> RM: untilize codegen / ttnn.untilize_with_unpadding, as ttnn.to_layout picks."""

    def build(device, seed, salt):
        x = _dev(_gen(shape, dtype, seed, salt, special), dtype, ttnn.TILE_LAYOUT, device)
        return (lambda: ttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT)), x

    return build


def typecast(shape, src, dst, layout="tile", special=False, value_range=None):
    def build(device, seed, salt):
        t = _gen(shape, src, seed, salt, special)
        if value_range is not None:  # the VAE's uint8 output: pixel values plus a margin on both sides
            lo, hi = value_range
            g = torch.Generator().manual_seed(seed + salt)
            t = torch.rand(*shape, generator=g) * (hi - lo) + lo
            if special:
                _specials(t, seed, salt)
            t = t.to(TORCH_DT[src])
        lay = ttnn.TILE_LAYOUT if layout == "tile" else ttnn.ROW_MAJOR_LAYOUT
        x = _dev(t, src, lay, device)
        tn = t.clone()
        j = min(7, tn.numel() - 1)
        tn.view(-1)[j] = tn.view(-1)[j] * 2 + 1
        xn = _dev(tn, src, lay, device)  # the negative control's input (DM_NEG=1 at launch)
        return (lambda: ttnn.typecast(xn if os.environ.get("DM_NEG") == "1" else x, DT[dst])), (x, xn)

    return build


def permute(shape, dims, layout, special=False, dtype="bf16"):
    def build(device, seed, salt):
        lay = ttnn.TILE_LAYOUT if layout == "tile" else ttnn.ROW_MAJOR_LAYOUT
        x = _dev(_gen(shape, dtype, seed, salt, special), dtype, lay, device)
        return (lambda: ttnn.permute(x, dims)), x

    return build


def heads(seq, num_heads=32, head_dim=64, special=False):
    """The text encoder's fused-QKV split: [1, 1, seq, 3 * heads * dim] -> Q, K^T, V (transpose_wh on K)."""

    def build(device, seed, salt):
        x = _dev(
            _gen([1, 1, seq, 3 * num_heads * head_dim], "bf16", seed, salt, special), "bf16", ttnn.TILE_LAYOUT, device
        )

        def launch():
            return ttnn.experimental.nlp_create_qkv_heads(
                x,
                num_heads=num_heads,
                num_kv_heads=num_heads,
                transpose_k_heads=True,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )

        return launch, x

    return build


def embed(batch, seq, vocab, dim):
    """ttnn.embedding(idx [batch, seq] uint32 RM, weight [vocab, dim] bf16 RM, layout=TILE): tilize in the compute."""

    def build(device, seed, salt):
        g = torch.Generator().manual_seed(seed * 7 + salt)
        idx = torch.randint(0, vocab, (batch, seq), generator=g, dtype=torch.int32)
        w = torch.empty(vocab, dim, dtype=torch.bfloat16).normal_(generator=g)
        i = ttnn.from_torch(
            idx, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )
        wt = ttnn.from_torch(
            w, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )
        del w
        return (lambda: ttnn.embedding(i, wt, layout=ttnn.TILE_LAYOUT)), (i, wt)

    return build


def _torch_of(out):
    if isinstance(out, (list, tuple)):
        return [ttnn.to_torch(o) for o in out]
    return ttnn.to_torch(out)


def _free(out):
    for o in out if isinstance(out, (list, tuple)) else [out]:
        ttnn.deallocate(o)


def _case(device, seed, launches, meta):
    built = [(name, b(device, seed, k)) for k, (name, b) in enumerate(launches)]

    def run():
        res = {}
        for name, (launch, _keep) in built:
            out = launch()
            t = _torch_of(out)
            _free(out)
            if isinstance(t, list):
                for j, tj in enumerate(t):
                    res[f"{name}.{j}"] = tj
            else:
                res[name] = t
        return res

    def launch_all():
        return [launch() for _n, (launch, _k) in built]

    def close():
        for _n, (_l, keep) in built:
            for k in keep if isinstance(keep, tuple) else (keep,):
                ttnn.deallocate(k)

    return {
        "run": run,
        "launch": launch_all if len(built) > 1 else built[0][1][0],
        "close": close,
        "meta": {"group": "k:tilize_with_val_padding_tilize_wh_38c32119", **meta, "launches": [n for n, _ in launches]},
    }


# ---- the traced per-device shapes (variants.json), per group --------------------------------------------------------

BOARD = {
    # tilize_wh.cpp, fp32 + UnpackToDestFp32 (exact tilize), TilizeWithValPadding (H padded) and Tilize (block factory)
    "tilize_wh": [
        ("twvp_1x1x1x2560", to_tile([1, 1, 1, 2560], "fp32")),
        ("twvp_1x2560", to_tile([1, 2560], "fp32")),
        ("twvp_1x1x6x2560", to_tile([1, 1, 6, 2560], "fp32")),
        ("twvp_1x2x2560", to_tile([1, 2, 2560], "fp32")),
        ("twvp_1x1152", to_tile([1, 1152], "fp32")),
        ("twvp_1x5120", to_tile([1, 5120], "fp32")),
        ("twvp_1x6912", to_tile([1, 6912], "fp32")),
        ("twvp_1x7680", to_tile([1, 7680], "fp32")),
        ("twvp_1x30720", to_tile([1, 30720], "fp32")),
        ("twvp_bf16_1x4096", to_tile([1, 4096], "bf16")),
        ("tilize_2560x2560", to_tile([2560, 2560], "fp32")),
        ("tilize_2560x7680", to_tile([2560, 7680], "fp32")),
        ("tilize_2560x6912", to_tile([2560, 6912], "fp32")),
        ("tilize_2560x5120", to_tile([2560, 5120], "fp32")),
        ("tilize_5120x2560", to_tile([5120, 2560], "fp32")),
        ("tilize_4096x5120", to_tile([4096, 5120], "fp32")),
        ("tilize_5120x5120", to_tile([5120, 5120], "fp32")),
        ("tilize_256x5120", to_tile([256, 5120], "fp32")),
        ("tilize_64x2560", to_tile([64, 2560], "fp32")),
        ("tilize_384x1152", to_tile([384, 1152], "fp32")),
        ("tilize_2560x30720", to_tile([2560, 30720], "fp32")),
    ],
    # tilize_metal2.cpp, bf16, 16-bit Dest (fast tilize; width 1 exact)
    "tilize_bf16": [
        ("tilize_4x240x416x96", to_tile([4, 240, 416, 96])),
        ("tilize_1x240x416x96", to_tile([1, 240, 416, 96])),
        ("tilize_1x6240x384", to_tile([1, 6240, 384])),
        ("tilize_864x384", to_tile([864, 384])),
        ("tilize_5184x384", to_tile([5184, 384])),
        ("tilize_10368x384", to_tile([10368, 384])),
        ("tilize_2592x96", to_tile([2592, 96])),
        ("tilize_1728x96", to_tile([1728, 96])),
        ("tilize_5184x192", to_tile([5184, 192])),
        ("tilize_3456x192", to_tile([3456, 192])),
        ("tilize_1152x768", to_tile([1152, 768])),
        ("tilize_4096x2048", to_tile([4096, 2048])),
        ("tilize_5120x4096", to_tile([5120, 4096])),
        ("tilize_4096x5120", to_tile([4096, 5120])),
        ("twvp_1x30x52x384", to_tile([1, 30, 52, 384])),
        ("twvp_2x60x104x384", to_tile([2, 60, 104, 384])),
        ("twvp_1x60x104x384", to_tile([1, 60, 104, 384])),
        ("twvp_4x120x208x192", to_tile([4, 120, 208, 192])),
        ("twvp_2x60x104x192", to_tile([2, 60, 104, 192])),
        ("twvp_1x120x208x192", to_tile([1, 120, 208, 192])),
        ("twvp_1x60x104x192", to_tile([1, 60, 104, 192])),
        ("twvp_3x81x240x416", to_tile([3, 81, 240, 416])),
        ("twvp_21x30x52x32", to_tile([21, 30, 52, 32])),
        ("twvp_1x512", to_tile([1, 512])),
        ("twvp_2592x3", to_tile([2592, 3])),
    ],
    # tilize_metal2.cpp, fp32 + UnpackToDestFp32 (exact tilize)
    "tilize_fp32": [
        ("tilize_6912x2560", to_tile([6912, 2560], "fp32")),
        ("tilize_5120x64", to_tile([5120, 64], "fp32")),
        ("tilize_1x1x16384x64", to_tile([1, 1, 16384, 64], "fp32")),
        ("tilize_1x1x16384x128", to_tile([1, 1, 16384, 128], "fp32")),
        ("tilize_384x384", to_tile([384, 384], "fp32")),
        ("tilize_192x384", to_tile([192, 384], "fp32")),
        ("tilize_32x32", to_tile([32, 32], "fp32")),
        ("twvp_1x192", to_tile([1, 192], "fp32")),
        ("twvp_1x96", to_tile([1, 96], "fp32")),
        ("twvp_1x384", to_tile([1, 384], "fp32")),
        ("twvp_1x32", to_tile([1, 32], "fp32")),
        ("twvp_1x3", to_tile([1, 3], "fp32")),
        ("twvp_1x64", to_tile([1, 64], "fp32")),
        ("twvp_1x768", to_tile([1, 768], "fp32")),
        ("twvp_21x30x52x32", to_tile([21, 30, 52, 32], "fp32")),
        ("twvp_1x1x16384x1", to_tile([1, 1, 16384, 1], "fp32")),
    ],
    # tilize_metal2.cpp through ttnn.embedding (layout TILE): bf16, 16-bit Dest
    "embed": [
        ("embed_rel_512x512_v32", embed(512, 512, 32, 32)),
        ("embed_tok_1x512_v256384", embed(1, 512, 256384, 4096)),
    ],
    # untilize_metal2.cpp (UntilizeWithUnpadding), bf16, 16-bit Dest (fast untilize; width 1 pack untilize)
    "untilize_bf16": [
        ("uwu_1x30x52x384", to_rm([1, 30, 52, 384])),
        ("uwu_2x60x104x384", to_rm([2, 60, 104, 384])),
        ("uwu_1x60x52x384", to_rm([1, 60, 52, 384])),
        ("uwu_1x60x104x384", to_rm([1, 60, 104, 384])),
        ("uwu_4x120x208x192", to_rm([4, 120, 208, 192])),
        ("uwu_2x60x104x192", to_rm([2, 60, 104, 192])),
        ("uwu_1x120x208x192", to_rm([1, 120, 208, 192])),
        ("uwu_1x60x104x192", to_rm([1, 60, 104, 192])),
        ("uwu_3x81x240x416", to_rm([3, 81, 240, 416])),
        ("uwu_21x30x52x32", to_rm([21, 30, 52, 32])),
    ],
    # untilize_wh_metal2.cpp (UntilizeWithUnpadding), fp32 + UnpackToDestFp32
    "untilize_fp32": [
        ("uwu_1x1x6x2560", to_rm([1, 1, 6, 2560], "fp32")),
        ("uwu_1x1x2x2560", to_rm([1, 1, 2, 2560], "fp32")),
    ],
    # codegen compute_untilize.cpp (UntilizeCodegen), bf16
    "untilize_codegen": [
        ("ucg_4x240x416x96", to_rm([4, 240, 416, 96])),
        ("ucg_1x240x416x96", to_rm([1, 240, 416, 96])),
        ("ucg_1x6240x384", to_rm([1, 6240, 384])),
    ],
    # eltwise_typecast.cpp
    "typecast": [
        ("f2b_1x1x1x2560", typecast([1, 1, 1, 2560], "fp32", "bf16")),
        ("f2b_1x2560", typecast([1, 2560], "fp32", "bf16")),
        ("f2b_1x5120", typecast([1, 5120], "fp32", "bf16")),
        ("f2b_1x6912", typecast([1, 6912], "fp32", "bf16")),
        ("f2b_1x7680", typecast([1, 7680], "fp32", "bf16")),
        ("f2b_1x384", typecast([1, 384], "fp32", "bf16")),
        ("f2b_1x192", typecast([1, 192], "fp32", "bf16")),
        ("f2b_1x96", typecast([1, 96], "fp32", "bf16")),
        ("f2b_1x64", typecast([1, 64], "fp32", "bf16")),
        ("f2b_1x768", typecast([1, 768], "fp32", "bf16")),
        ("f2b_1x32", typecast([1, 32], "fp32", "bf16")),
        ("f2b_1x1152", typecast([1, 1152], "fp32", "bf16")),
        ("f2b_1x3", typecast([1, 3], "fp32", "bf16")),
        ("f2b_32x32", typecast([32, 32], "fp32", "bf16")),
        ("f2b_64x2560", typecast([64, 2560], "fp32", "bf16")),
        ("f2b_384x384", typecast([384, 384], "fp32", "bf16")),
        ("f2b_192x384", typecast([192, 384], "fp32", "bf16")),
        ("f2b_384x1152", typecast([384, 1152], "fp32", "bf16")),
        ("f2b_5120x64", typecast([5120, 64], "fp32", "bf16")),
        ("f2b_1x1x16384x64", typecast([1, 1, 16384, 64], "fp32", "bf16")),
        ("f2b_1x1x16384x1", typecast([1, 1, 16384, 1], "fp32", "bf16")),
        ("f2b_2560x2560", typecast([2560, 2560], "fp32", "bf16")),
        ("f2b_2560x5120", typecast([2560, 5120], "fp32", "bf16")),
        ("f2b_2560x6912", typecast([2560, 6912], "fp32", "bf16")),
        ("f2b_6912x2560", typecast([6912, 2560], "fp32", "bf16")),
        ("f2b_2560x7680", typecast([2560, 7680], "fp32", "bf16")),
        ("f2b_4096x5120", typecast([4096, 5120], "fp32", "bf16")),
        ("f2b_5120x5120", typecast([5120, 5120], "fp32", "bf16")),
        ("f2b_1x512x4096", typecast([1, 512, 4096], "fp32", "bf16")),
        ("f2b_1x32x512x512", typecast([1, 32, 512, 512], "fp32", "bf16")),
        ("f2b_1x21x30x52x32", typecast([1, 21, 30, 52, 32], "fp32", "bf16")),
        ("b2f_1x512x4096", typecast([1, 512, 4096], "bf16", "fp32")),
        ("b2f_1x32x512x512", typecast([1, 32, 512, 512], "bf16", "fp32")),
        ("b2u8_1x3x81x240x416", typecast([1, 3, 81, 240, 416], "bf16", "u8", "rm", value_range=(-20.0, 280.0))),
    ],
    # transpose_wh_metal2.cpp (kernel/compute) through nlp_create_qkv_heads
    "transpose_heads": [("heads_512", heads(512))],
    # transpose_wh_metal2.cpp (data_movement/transpose) through the tiled permute
    "permute_tiled": [("perm_1x512x512x32", permute([1, 512, 512, 32], (0, 3, 1, 2), "tile"))],
    # transpose_xw_rm_single_tile_size.cpp through the row-major permute
    "permute_rm": [
        ("perm_1x4x240x416x3", permute([1, 4, 240, 416, 3], (0, 4, 1, 2, 3), "rm")),
        ("perm_1x1x240x416x3", permute([1, 1, 240, 416, 3], (0, 4, 1, 2, 3), "rm")),
        ("perm_384x384x3x3x3", permute([384, 384, 3, 3, 3], (2, 3, 4, 1, 0), "rm")),
        ("perm_192x192x3x3x3", permute([192, 192, 3, 3, 3], (2, 3, 4, 1, 0), "rm")),
        ("perm_96x96x3x3x3", permute([96, 96, 3, 3, 3], (2, 3, 4, 1, 0), "rm")),
        ("perm_192x384x1x3x3", permute([192, 384, 1, 3, 3], (2, 3, 4, 1, 0), "rm")),
        ("perm_768x384x3x1x1", permute([768, 384, 3, 1, 1], (2, 3, 4, 1, 0), "rm")),
        ("perm_384x16x3x3x3", permute([384, 16, 3, 3, 3], (2, 3, 4, 1, 0), "rm")),
        ("perm_384x192x3x3x3", permute([384, 192, 3, 3, 3], (2, 3, 4, 1, 0), "rm")),
        ("perm_96x192x1x3x3", permute([96, 192, 1, 3, 3], (2, 3, 4, 1, 0), "rm")),
        ("perm_3x96x3x3x3", permute([3, 96, 3, 3, 3], (2, 3, 4, 1, 0), "rm")),
    ],
}

# Reduced shapes of the same forms for ttsim: every code path of the 2.0 kernels (tilize widths 1, 2, 3, 4, 5+ chunks,
# 12, 13, 16, 24, 64+; exact chunks for fp32; untilize fast / pack untilize / sub-blocks; each typecast pair; the
# transposes), plus specials where the data path converts.
SIM = {
    "tilize_wh": [
        ("twvp_1x1x1x2560", to_tile([1, 1, 1, 2560], "fp32", special=True)),
        ("twvp_1x1x6x2560", to_tile([1, 1, 6, 2560], "fp32")),
        ("twvp_1x1152", to_tile([1, 1152], "fp32")),
        ("twvp_bf16_1x4096", to_tile([1, 4096], "bf16")),
        ("tilize_64x2560", to_tile([64, 2560], "fp32")),
        ("tilize_256x1024", to_tile([256, 1024], "fp32")),
        ("tilize_96x864", to_tile([96, 864], "fp32")),
    ],
    "tilize_bf16": [
        ("tilize_1x32x416x96", to_tile([1, 32, 416, 96])),  # W 3
        ("tilize_64x384", to_tile([64, 384], special=True)),  # W 12: 4+4+4
        ("tilize_64x192", to_tile([64, 192])),  # W 6: 4+2
        ("tilize_32x768", to_tile([32, 768])),  # W 24
        ("tilize_32x2048", to_tile([32, 2048])),  # W 64
        ("tilize_32x5120", to_tile([32, 5120])),  # W 160
        ("twvp_1x2x52x384", to_tile([1, 2, 52, 384])),
        ("twvp_1x1x240x416", to_tile([1, 1, 240, 416])),  # W 13: 4+4+5 (5 = 2 + 3)
        ("twvp_2x1x52x32", to_tile([2, 1, 52, 32])),  # W 1
        ("twvp_1x512", to_tile([1, 512])),  # W 16
        ("twvp_96x3", to_tile([96, 3])),  # W 1, padded
        ("twvp_1x160", to_tile([1, 160])),  # W 5
        ("twvp_1x224", to_tile([1, 224])),  # W 7: 4+3
        ("twvp_1x64", to_tile([1, 64])),  # W 2
    ],
    "tilize_fp32": [
        ("tilize_32x2560", to_tile([32, 2560], "fp32", special=True)),  # W 80
        ("tilize_160x64", to_tile([160, 64], "fp32")),
        ("tilize_64x128", to_tile([64, 128], "fp32")),
        ("tilize_64x384", to_tile([64, 384], "fp32")),
        ("tilize_32x32", to_tile([32, 32], "fp32")),
        ("twvp_1x192", to_tile([1, 192], "fp32")),
        ("twvp_1x96", to_tile([1, 96], "fp32")),
        ("twvp_1x3", to_tile([1, 3], "fp32")),
        ("twvp_1x768", to_tile([1, 768], "fp32")),
        ("twvp_2x1x52x32", to_tile([2, 1, 52, 32], "fp32")),
        ("twvp_1x1x96x1", to_tile([1, 1, 96, 1], "fp32")),
    ],
    "embed": [
        ("embed_rel_32x64_v32", embed(32, 64, 32, 32)),
        ("embed_tok_1x64_v512", embed(1, 64, 512, 4096)),
    ],
    "untilize_bf16": [
        ("uwu_1x2x52x384", to_rm([1, 2, 52, 384], special=True)),  # W 12
        ("uwu_1x2x104x192", to_rm([1, 2, 104, 192])),  # W 6
        ("uwu_1x1x240x416", to_rm([1, 1, 240, 416])),  # W 13
        ("uwu_2x1x52x32", to_rm([2, 1, 52, 32])),  # W 1: pack untilize
    ],
    "untilize_fp32": [
        ("uwu_1x1x6x2560", to_rm([1, 1, 6, 2560], "fp32", special=True)),
        ("uwu_1x1x2x2560", to_rm([1, 1, 2, 2560], "fp32")),
    ],
    "untilize_codegen": [
        ("ucg_1x8x416x96", to_rm([1, 8, 416, 96], special=True)),
        ("ucg_1x320x384", to_rm([1, 320, 384])),
    ],
    "typecast": [
        ("f2b_1x1x1x2560", typecast([1, 1, 1, 2560], "fp32", "bf16", special=True)),
        ("f2b_64x2560", typecast([64, 2560], "fp32", "bf16")),
        ("f2b_1x3", typecast([1, 3], "fp32", "bf16")),
        ("b2f_1x64x4096", typecast([1, 64, 4096], "bf16", "fp32", special=True)),
        ("b2u8_1x3x1x64x416", typecast([1, 3, 1, 64, 416], "bf16", "u8", "rm", value_range=(-20.0, 280.0))),
    ],
    "transpose_heads": [("heads_64", heads(64))],
    "permute_tiled": [("perm_1x64x64x32", permute([1, 64, 64, 32], (0, 3, 1, 2), "tile"))],
    "permute_rm": [
        ("perm_1x1x32x416x3", permute([1, 1, 32, 416, 3], (0, 4, 1, 2, 3), "rm")),
        ("perm_96x96x3x3x3", permute([96, 96, 3, 3, 3], (2, 3, 4, 1, 0), "rm")),
        ("perm_3x96x3x3x3", permute([3, 96, 3, 3, 3], (2, 3, 4, 1, 0), "rm")),
    ],
    # special bit patterns (nan, +-inf, +-0, denormal, +-max) through the transposes and the bf16 -> uint8 typecast
    "specials": [
        ("heads_64_sp", heads(64, special=True)),
        ("perm_tiled_1x64x64x32_sp", permute([1, 64, 64, 32], (0, 3, 1, 2), "tile", special=True)),
        ("perm_rm_1x1x32x416x3_sp", permute([1, 1, 32, 416, 3], (0, 4, 1, 2, 3), "rm", special=True)),
        ("perm_rm_96x96x3x3x3_sp", permute([96, 96, 3, 3, 3], (2, 3, 4, 1, 0), "rm", special=True)),
        ("b2u8_1x3x1x64x416_sp", typecast([1, 3, 1, 64, 416], "bf16", "u8", "rm", special=True)),
        (
            "b2u8_range_1x3x1x64x416_sp",
            typecast([1, 3, 1, 64, 416], "bf16", "u8", "rm", special=True, value_range=(-20.0, 280.0)),
        ),
    ],
    # forms the 2.0 twins do not take: B must keep 1.0 (LLK2_SWITCH_MISS) and match A. The row-major permute of a
    # Float32 tensor reaches transpose_xw with Float32 buffers and a 32-bit Dest. (bf16 tensors reach it as UInt16 on
    # Blackhole: the factory's bit_exact_compute_format, so a Float16_b transpose_xw is not reachable from ttnn here.)
    "keep10": [
        ("perm_rm_fp32_1x1x32x416x3", permute([1, 1, 32, 416, 3], (0, 4, 1, 2, 3), "rm", dtype="fp32")),
    ],
}

# The largest-share variant of each source (one launch, for timing.py).
TIME = {
    "tilize_wh": ("twvp_1x1x1x2560", to_tile([1, 1, 1, 2560], "fp32")),  # 38c32119
    "untilize_wh": ("uwu_1x1x6x2560", to_rm([1, 1, 6, 2560], "fp32")),  # acbb273f
    "tilize_metal2": ("tilize_4x240x416x96", to_tile([4, 240, 416, 96])),  # 50e593ab + add1929a
    "typecast": ("f2b_1x1x1x2560", typecast([1, 1, 1, 2560], "fp32", "bf16")),  # 62ab1a30
    "compute_untilize": ("ucg_4x240x416x96", to_rm([4, 240, 416, 96])),  # a08bdbb1 + c89a1b62
    "untilize_metal2": ("uwu_1x30x52x384", to_rm([1, 30, 52, 384])),  # 6731516b
    "transpose_xw": ("perm_1x4x240x416x3", permute([1, 4, 240, 416, 3], (0, 4, 1, 2, 3), "rm")),  # 99622c58
    "transpose_wh_heads": ("heads_512", heads(512)),  # dc830647
    "transpose_wh_permute": ("perm_1x512x512x32", permute([1, 512, 512, 32], (0, 3, 1, 2), "tile")),  # 9022f25e
}


def _mk(table, key, prefix):
    def fn(device, seed):
        return _case(device, seed, table[key], {"set": prefix, "group_name": key})

    fn.__name__ = f"{prefix}_{key}"
    return fn


for _k in BOARD:
    globals()[f"board_{_k}"] = _mk(BOARD, _k, "board")
for _k in SIM:
    globals()[f"sim_{_k}"] = _mk(SIM, _k, "sim")
for _k, _v in TIME.items():
    globals()[f"time_{_k}"] = (lambda v: lambda device, seed: _case(device, seed, [v], {"set": "time"}))(_v)


def neg_typecast(device, seed):
    return _case(
        device, seed, [("f2b_64x2560", typecast([64, 2560], "fp32", "bf16"))], {"set": "neg", "neg_env": "DM_NEG"}
    )
