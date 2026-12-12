# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""Kernel-level cases for MinimalMatmulDeviceOperation (compute_metal2.cpp, 1.0) vs its LLK 2.0 twin
(tt_metal/tt-llk/llk2/kernels/minimal_matmul.cpp), one per traced variant and per-device shape of the Wan2.2 run.

Usage: compare.py kernel --case tools/llk2_regen/compare/cases/minimal_matmul.py:v_b86cac23 --out r.json
       timing.py kernel --case tools/llk2_regen/compare/cases/minimal_matmul.py:v_b86cac23 --out t.json
       python3 tools/llk2_regen/compare/cases/minimal_matmul.py list      # every case name, one per line

Each traced variant is the real ttnn op (ttnn.experimental.minimal_matmul, minimal_matmul_split for the chunked
outputs, dit_minimal_matmul_addcmul_fused for FUSE_TERNARY) with the variant's MinimalMatmulConfig on an 11 x 10
grid, compute config and per-device shapes from kernels.json, so the factory computes the same named CT args and
defines (the kernels.json id). M is a run-time size (the program keeps it out of its hash), so the `_m<rows>` cases
run a variant's program at another row count (clamped edge blocks). Extra cases: `x_ternary_rowwise` (a full gate,
broadcast_ternary_b = 0) and `x_ragged_*` (clamped subblocks).
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import ttnn  # noqa: E402

from cmp_inputs import generate  # noqa: E402

GRID = (11, 10)  # the traced programs: M_cores 11 when M > N (grid x), 10 otherwise (grid y)

# id -> (in0 shape, weight [K, N], bias?, gelu?, ternary?, chunks, (Mb, Kb, Nb, sh, sw), fidelity, fp32, approx,
#        in0 dtype, out dtype, part)
VARIANTS = {
    "b86cac23": (
        [1, 1, 16384, 5120],
        [5120, 2560],
        True,
        False,
        False,
        1,
        (8, 8, 8, 2, 2),
        "HiFi2",
        True,
        True,
        "bf16",
        "bf16",
    ),
    "526b638a": (
        [1, 1, 16384, 6912],
        [6912, 5120],
        True,
        False,
        False,
        1,
        (8, 8, 8, 2, 2),
        "HiFi2",
        True,
        False,
        "bf16",
        "bf16",
    ),
    "01a28afb": (
        [1, 1, 16384, 5120],
        [5120, 6912],
        True,
        True,
        False,
        1,
        (8, 8, 8, 2, 2),
        "HiFi2",
        True,
        False,
        "bf16",
        "bf16",
    ),
    "89c3cec5": (
        [1, 1, 16384, 5120],
        [5120, 7680],
        True,
        False,
        False,
        3,
        (8, 8, 8, 2, 2),
        "HiFi2",
        True,
        True,
        "bf16",
        "bf16",
    ),
    "42c8f4a7": (
        [1, 1, 16384, 5120],
        [5120, 2560],
        True,
        False,
        True,
        1,
        (8, 8, 8, 2, 2),
        "HiFi2",
        True,
        True,
        "bf16",
        "bf16",
    ),
    "426b59aa": (
        [1, 1, 512, 5120],
        [5120, 5120],
        True,
        False,
        False,
        2,
        (2, 5, 8, 1, 4),
        "HiFi2",
        True,
        True,
        "bf16",
        "bf16",
    ),
    "50300040": (
        [1, 1, 16384, 5120],
        [5120, 64],
        True,
        False,
        False,
        1,
        (8, 8, 2, 2, 2),
        "HiFi4",
        True,
        False,
        "fp32",
        "fp32",
    ),
    "4738aab5": (
        [1, 1, 16384, 64],
        [64, 2560],
        True,
        False,
        False,
        1,
        (8, 8, 8, 2, 2),
        "HiFi4",
        True,
        False,
        "bf16",
        "bf16",
    ),
    "3911d089": (
        [1, 6240, 384],
        [384, 1152],
        True,
        False,
        False,
        1,
        (8, 8, 8, 2, 2),
        "HiFi4",
        False,
        False,
        "bf16",
        "bf16",
    ),
    "3911d089_s1": (
        [1, 6240, 384],
        [384, 384],
        True,
        False,
        False,
        1,
        (8, 8, 8, 2, 2),
        "HiFi4",
        False,
        False,
        "bf16",
        "bf16",
    ),
    "d9aea57f": (
        [1, 2, 60, 104, 192],
        [192, 384],
        True,
        False,
        False,
        1,
        (1, 3, 2, 1, 2),
        "HiFi4",
        True,
        False,
        "bf16",
        "bf16",
    ),
    "d9aea57f_s1": (
        [1, 1, 60, 104, 192],
        [192, 384],
        True,
        False,
        False,
        1,
        (1, 3, 2, 1, 2),
        "HiFi4",
        True,
        False,
        "bf16",
        "bf16",
    ),
    "4bc6fe9d": (
        [1, 1, 512, 5120],
        [5120, 5120],
        True,
        False,
        False,
        1,
        (2, 5, 8, 1, 4),
        "HiFi2",
        True,
        False,
        "bf16",
        "bf16",
    ),
    "f737bddb": (
        [1, 1, 512, 4096],
        [4096, 5120],
        True,
        True,
        False,
        1,
        (2, 8, 8, 1, 4),
        "HiFi2",
        True,
        False,
        "bf16",
        "bf16",
    ),
    "6c7c5eb4": (
        [1, 21, 30, 52, 32],
        [32, 32],
        True,
        False,
        False,
        1,
        (4, 1, 1, 4, 1),
        "HiFi2",
        True,
        False,
        "bf16",
        "bf16",
    ),
    "2cdd58d6": (
        [1, 512, 4096],
        [4096, 2048],
        False,
        False,
        False,
        1,
        (8, 8, 8, 2, 2),
        "HiFi2",
        True,
        False,
        "bf16",
        "bf16",
    ),
    "2cdd58d6_s1": (
        [1, 1, 512, 4096],
        [4096, 2048],
        False,
        False,
        False,
        1,
        (8, 8, 8, 2, 2),
        "HiFi2",
        True,
        False,
        "bf16",
        "bf16",
    ),
    "4e0bdbad": (
        [1, 512, 4096],
        [4096, 5120],
        False,
        True,
        False,
        1,
        (2, 8, 8, 1, 4),
        "HiFi2",
        True,
        False,
        "bf16",
        "bf16",
    ),
    "c60bfcdc": (
        [1, 512, 4096],
        [4096, 5120],
        False,
        False,
        False,
        1,
        (2, 8, 8, 1, 4),
        "HiFi2",
        True,
        False,
        "bf16",
        "bf16",
    ),
    "f7fe7004": (
        [1, 512, 5120],
        [5120, 4096],
        False,
        False,
        False,
        1,
        (8, 8, 8, 2, 2),
        "HiFi2",
        True,
        False,
        "bf16",
        "bf16",
    ),
}

DTYPES = {"bf16": ttnn.bfloat16, "fp32": ttnn.float32}


def _dev(t, device, dtype=ttnn.bfloat16):
    return ttnn.from_torch(
        t, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )


def _ckc(fidelity, fp32, approx):
    return ttnn.WormholeComputeKernelConfig(
        math_fidelity=getattr(ttnn.MathFidelity, fidelity),
        math_approx_mode=approx,
        fp32_dest_acc_en=fp32,
        packer_l1_acc=True,
    )


def _build(device, seed, key, in0_shape=None, rowwise_gate=False, scalar=0.75, special_values=False, in0_dtype=None):
    (shape, wshape, bias, gelu, ternary, chunks, blocks, fid, fp32, approx, din, dout) = VARIANTS[key]
    expect_miss = in0_dtype is not None and in0_dtype != din  # an untraced in0 format: the factory keeps 1.0
    din = in0_dtype or din
    shape = list(in0_shape or shape)
    k, n = wshape
    rows = math.prod(shape[:-1])
    mb, kb, nb, sh, sw = blocks
    cfg = ttnn.MinimalMatmulConfig(
        M_block_size=mb,
        K_block_size=kb,
        N_block_size=nb,
        subblock_h=sh,
        subblock_w=sw,
        compute_with_storage_grid_size=ttnn.CoreCoord(*GRID),
    )
    xt = generate({"shape": shape, "dist": "activation"}, seed, 0)
    if special_values:  # NaN and +-Inf in a few rows of in0: 1.0 and 2.0 must propagate them identically
        flat = xt.reshape(-1, k)
        for r, c, v in ((3, 7, math.nan), (40, 100, math.inf), (77, 3, -math.inf), (130, 64, math.nan)):
            flat[r % flat.shape[0], c % k] = v
    x = _dev(xt, device, DTYPES[din])
    w = _dev(generate({"shape": wshape, "dist": "weight", "params": {"std": k**-0.5}}, seed, 1), device)
    b = _dev(generate({"shape": [1, n], "dist": "weight", "params": {"std": 0.5}}, seed, 2), device) if bias else None
    ck = _ckc(fid, fp32, approx)
    meta = {
        "op": "MinimalMatmulDeviceOperation",
        "variant": f"minimal_matmul_compute_metal2_{key.split('_')[0]}",
        "in0": shape,
        "weight": wshape,
        "rows": rows,
        "bias": bias,
        "gelu_tanh": gelu,
        "ternary": ternary,
        "chunks": chunks,
        "blocks": {"M": mb, "K": kb, "N": nb, "sub_h": sh, "sub_w": sw},
        "grid": list(GRID),
        "fidelity": fid,
        "fp32_dest_acc_en": fp32,
        "math_approx_mode": approx,
        "dtypes": {"in0": din, "out": dout},
        "special_values": special_values,
        "expect_miss": expect_miss,
    }
    if ternary:
        gate_shape = [1, 1, rows, n] if rowwise_gate else [1, 1, 1, n]
        res = _dev(generate({"shape": [1, 1, rows, n], "dist": "activation"}, seed, 3), device)
        gate = _dev(generate({"shape": gate_shape, "dist": "activation"}, seed, 4), device)
        x4 = ttnn.reshape(x, [1, 1, rows, k]) if len(shape) != 4 else x
        meta.update({"scalar": scalar, "gate": gate_shape, "broadcast_ternary_b": int(not rowwise_gate)})

        def launch():
            return ttnn.experimental.dit_minimal_matmul_addcmul_fused(
                x4, w, scalar, res, gate, bias_tensor=b, config=cfg, dtype=DTYPES[dout], compute_kernel_config=ck
            )

    elif chunks > 1:

        def launch():
            return ttnn.experimental.minimal_matmul_split(
                x,
                w,
                chunks=chunks,
                dim=-1,
                bias_tensor=b,
                config=cfg,
                dtype=DTYPES[dout],
                compute_kernel_config=ck,
            )

    else:

        def launch():
            return ttnn.experimental.minimal_matmul(
                x,
                w,
                bias_tensor=b,
                fused_activation=ttnn.UnaryOpType.GELU_TANH if gelu else None,
                config=cfg,
                dtype=DTYPES[dout],
                compute_kernel_config=ck,
            )

    def run():
        out = launch()
        outs = out if isinstance(out, (list, tuple)) else [out]
        ts = [ttnn.to_torch(o) for o in outs]
        for o in outs:
            ttnn.deallocate(o)
        return ts if len(ts) > 1 else ts[0]

    def first():
        # timing.py deallocates what this returns: free the other split outputs here
        out = launch()
        if not isinstance(out, (list, tuple)):
            return out
        for o in out[1:]:
            ttnn.deallocate(o)
        return out[0]

    # bit_exact on top of the composite class: the 2.0 kernel keeps 1.0's order everywhere, and a K or L1-accumulation
    # order bug (about 1 bf16 ulp) would pass the composite tolerance alone.
    return {
        "run": run,
        "launch": first,
        "meta": meta,
        "tolerance_class": "composite",
        "tolerance_extra": {"bit_exact": True},
    }


def _make(key, **kw):
    def case(device, seed):
        return _build(device, seed, key, **kw)

    case.__name__ = f"v_{key}"
    return case


# One case per traced variant and per-device shape.
for _k in VARIANTS:
    globals()[f"v_{_k}"] = _make(_k)
del _k

# A variant's program at other row counts (M is a run-time arg). Each core takes ceil(M_tiles / M_cores) rows;
# when its last M block has fewer rows than subblock_h, 1.0 clamps the subblock (run-time rt_dim):
#   b86cac23 at 979 tile rows: 89 per core, last block 1 row (subblock_h 2)
#   6c7c5eb4 at 55 tile rows: 5 per core, last block 1 row (subblock_h 4); its traced shape (1260 padded tile rows,
#   115 per core) ends on 3 rows. 50300040's traced shape clamps N instead (1 tile per core, subblock_w 2).
v_b86cac23_m979 = _make("b86cac23", in0_shape=[1, 1, 32 * 979, 5120])
v_6c7c5eb4_m55 = _make("6c7c5eb4", in0_shape=[1, 1, 32 * 55, 32])
# Small row counts for ttsim (the same programs and ids; M stays > N so the grid orientation does not change).
s_4738aab5 = _make("4738aab5", in0_shape=[1, 1, 32 * 81, 64])
s_42c8f4a7 = _make("42c8f4a7", in0_shape=[1, 1, 32 * 81, 5120])
s_01a28afb = _make("01a28afb", in0_shape=[1, 1, 32 * 217, 5120])
s_50300040 = _make("50300040", in0_shape=[1, 1, 32 * 81, 5120])
s_b86cac23 = _make("b86cac23", in0_shape=[1, 1, 32 * 81, 5120])
s_526b638a = _make("526b638a", in0_shape=[1, 1, 32 * 161, 6912])
s_89c3cec5 = _make("89c3cec5", in0_shape=[1, 1, 32 * 241, 5120])
s_ternary_rowwise = _make("42c8f4a7", in0_shape=[1, 1, 32 * 81, 5120], rowwise_gate=True)
# NaN / +-Inf in in0 (bit-exact against 1.0, NaN payloads included): bias epilogue (Float32 intermediate, fp32 Dest),
# plain copy epilogue through SrcA, gelu_tanh, the addcmul ternary, and a bf16 Dest / bf16 intermediate variant.
n_d9aea57f_s1 = _make("d9aea57f_s1", special_values=True)
n_2cdd58d6_s1 = _make("2cdd58d6_s1", special_values=True)
n_3911d089_s1 = _make("3911d089_s1", special_values=True)
n_f737bddb = _make("f737bddb", special_values=True)
n_42c8f4a7 = _make("42c8f4a7", in0_shape=[1, 1, 32 * 81, 5120], special_values=True)
# An untraced format under a traced key (Float32 in0 on 3911d089, 16-bit Dest): the factory keeps 1.0 and B prints
# LLK2_SWITCH_MISS (the runner requires it); A and B are then the same 1.0 kernel.
m_3911d089_fp32_in0 = _make("3911d089_s1", in0_dtype="fp32")
# FUSE_TERNARY with a full gate (broadcast_ternary_b = 0): same variant, the run-time arg's other branch.
x_ternary_rowwise = _make("42c8f4a7", rowwise_gate=True)
x_ternary_rowwise.__name__ = "x_ternary_rowwise"

# 3911d089's key (16-bit Dest, N_blocks_per_core 1) at 80 N tiles: 8 per core = N_block, the only shapes that reach the
# 2.0 kernel's 1x8 K-loop subblock (the traced N 1152 / 384 give current_N 4 / 2 and keep 1.0's 2x2). M 81: full 8x8
# blocks; M 110: blocks of 8 and 2 rows (1x8 on current_M 2); M 90: blocks of 8 and 1 (clamped: 1.0's subblock path).
VARIANTS["3911d089_n80"] = tuple([VARIANTS["3911d089"][0], [384, 2560]] + list(VARIANTS["3911d089"][2:]))
x_3911d089_n80 = _make("3911d089_n80", in0_shape=[1, 32 * 81, 384])
x_3911d089_n80_m110 = _make("3911d089_n80", in0_shape=[1, 32 * 110, 384])
x_3911d089_n80_m90 = _make("3911d089_n80", in0_shape=[1, 32 * 90, 384])
n_3911d089_n80 = _make("3911d089_n80", in0_shape=[1, 32 * 81, 384], special_values=True)
for _c in (x_3911d089_n80, x_3911d089_n80_m110, x_3911d089_n80_m90, n_3911d089_n80):
    _c.__name__ = [k for k, v in globals().items() if v is _c][0]
del _c

CASES = [n for n in list(globals()) if n.startswith(("v_", "x_", "n_", "m_"))]  # the s_ cases are for ttsim only

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "list":
        print("\n".join(CASES))
    else:
        print(__doc__)
