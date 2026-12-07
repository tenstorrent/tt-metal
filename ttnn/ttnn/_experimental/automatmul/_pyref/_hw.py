# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""Blackhole constants, the strip weight layout and core-geometry helpers shared by the automatmul paths."""
import math
import os
from dataclasses import dataclass

import ttnn

KDIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "kernels")  # release: the package's kernels/
TB = {ttnn.bfloat16: 2048, ttnn.bfloat8_b: 1088, ttnn.bfloat4_b: 576}
FID = {"LoFi": ttnn.MathFidelity.LoFi, "HiFi2": ttnn.MathFidelity.HiFi2, "HiFi4": ttnn.MathFidelity.HiFi4}


def fast_mm(th=32):
    """kernels/mm_fast.h inner loop (row MOP + CFGSHIFTMASK unpack) for 32-row activation tiles (DESIGN.md 2.8;
    tt-metal's matmul_block in its own compute kernel is in DESIGN.md 3). 8/16-row tiles keep matmul_block: they are
    bound by the SrcA unpack of the weight tile anyway."""
    return th == 32


def fast_mm_defines(th=32):
    return [("AMM_FAST_MM", "1")] if fast_mm(th) else []


MVMUL_PHASES = {"LoFi": 1, "HiFi2": 2, "HiFi3": 3, "HiFi4": 4}


def mm_pair_cycles(th, sh, sw, fidelity, w_tile_bytes, kdepth=16, fast=None):
    """Compute cycles per (activation tile x 32x32 weight tile) step of automatmul's compute kernels on one core with
    both operands in L1 (fp32 Dst), for an sh x sw output subblock accumulated over kdepth K tiles per Dst residency.
    Measured on Blackhole (1.35 GHz, one core; 1-, 2-, 4-row and 1- to 4-column subblocks, K depth 4-64, bf4 / bf8 / bf16):
    * MVMUL: th / 8 row groups x 4 face pairs x fidelity phases (32-row tiles: 16 / 32 / 64 cycles).
    * SrcA unpack of the weight tile: ~16 cycles for any format (17 for bf16); 8/16-row activation tiles are bound
      by it (16-17 cycles per pair although they need only 4 / 8 MVMULs).
    * With one column (sw = 1) the activation tile is unpacked for every pair too: 25 cycles at LoFi.
    * mm_fast.h (32-row tiles, sw >= sh): max(unpack, MVMUL) + 0.1 + (4 / kdepth)(4 / sw) (per-call cost);
      matmul_block: + ~2.2 more (17.4 / 34.4 / 66.4 at 1x4, vs 16.1 / 32.1 / 64.2), and with sw < sh it reuses
      the weight tile down the column instead (activation unpack per pair: 16 + 10 / sh at LoFi)."""
    mv = (th // 8) * 4 * MVMUL_PHASES[fidelity]
    ua = 17.0 if w_tile_bytes >= 2048 else 16.0
    if fast is None:
        fast = fast_mm(th) and sw >= sh
    if th < 32:
        return max(16.5, mv) + 0.6
    if fast:
        un = ua + (9.0 if sw == 1 else 0.0)
        return max(un, mv) + 0.1 + (4.0 / kdepth) * (4.0 / sw)
    un = (ua + (9.0 if sw == 1 else 0.0)) if sw >= sh else 16.0 + 10.0 / sh
    return max(un, mv) + 2.2 + (3.5 / kdepth) * (4.0 / max(sw, 1))
NUM_BANKS = 8
STRIPS_PER_BANK = 4


# ----------------------------------------------------------------------------- fused activation epilogue
# KernelActivation of tt-metal's matmul kernels (ttnn/operations/matmul/shared_with_host/activation_type.hpp); the
# compute kernels apply it with bmm_fused_activation.hpp (SFPU run by the pack thread on the final Dst tiles, as
# tt-metal's bmm kernels do), relu with the packer's ReLU (free).
KACT = {"GELU": 1, "GELU_TANH": 2, "TANH": 3, "SILU": 4, "RELU6": 5, "SIGMOID": 6, "HARDSIGMOID": 7, "HARDTANH": 8,
        "SELU": 9, "SOFTPLUS": 10}
# the strings of ttnn's string_to_unary_with_param (unary_op_utils.cpp) that a matmul can fuse: (op, params)
ACT_STRINGS = {
    "relu": ("RELU", ()),
    "relu6": ("RELU6", ()),
    "gelu": ("GELU", (0.0,)),  # accurate (erf), as ttnn.linear(activation="gelu")
    "gelu_approx": ("GELU", (1.0,)),
    "gelu_tanh": ("GELU_TANH", ()),
    "silu": ("SILU", ()),
    "tanh": ("TANH", ()),
    "sigmoid": ("SIGMOID", (0.0, 0.0)),
    "sigmoid_approx": ("SIGMOID", (0.0, 1.0)),
    "hardsigmoid": ("HARDSIGMOID", ()),
    "hardtanh": ("HARDTANH", (-1.0, 1.0)),
    "selu": ("SELU", (1.0507009873554805, 1.6732632423543772)),  # NAT round 3: (scale, alpha), tt-metal's defaults
    "softplus": ("SOFTPLUS", (1.0, 20.0)),  # NAT round 3: (beta, threshold)
    # binary epilogue on a paired weight (prepare_weight(..., swiglu=True)): out = silu(gate) * up, half the columns
    "swiglu": ("SWIGLU", ()),
}


def _f32_bits(x):
    import struct

    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


def act_key(activation):
    """Normalise a matmul activation (None, a ttnn activation string, ttnn.UnaryOpType or ttnn.UnaryWithParam) to a
    hashable key (op, p0, p1, p2) with the kernel parameters tt-metal's get_activation_params derives
    (matmul_utilities.hpp), or None. Plans and programs are cached per key."""
    if activation is None:
        return None
    if isinstance(activation, tuple) and len(activation) == 4 and activation[0] in ("RELU", "SWIGLU", *KACT):
        return activation  # already a key
    if isinstance(activation, str):
        if activation.lower() not in ACT_STRINGS:
            raise ValueError(f"activation {activation!r} not supported; one of {sorted(ACT_STRINGS)}")
        op, params = ACT_STRINGS[activation.lower()]
    else:
        op_type = getattr(activation, "op_type", activation)
        params = tuple(float(p) for p in getattr(activation, "params", ()) or ())
        op = str(op_type).split(".")[-1].upper()
    if op == "RELU":
        return ("RELU", 0, 0, 0)
    if op == "SWIGLU":
        return ("SWIGLU", 0, 0, 0)
    if op not in KACT:
        raise ValueError(f"activation {op} cannot be fused into automatmul (relu, {', '.join(k.lower() for k in KACT)})")
    p = list(params) + [None, None]
    if op in ("GELU", "TANH", "HARDSIGMOID"):
        p0, p1 = int(p[0] or 0), 0
    elif op == "GELU_TANH":
        p0, p1 = int(bool(p[0])), 0
    elif op == "RELU6":
        p0, p1 = (_f32_bits(p[0]) if p[0] is not None else 0x40C00000), 0
    elif op == "SIGMOID":
        p0, p1 = int(p[0] or 0), int(p[1] or 0)
        if p0 > 4:
            raise ValueError(f"sigmoid vector mode {p0} invalid")
    elif op == "HARDTANH":
        p0 = _f32_bits(p[0]) if p[0] is not None else 0xBF800000
        p1 = _f32_bits(p[1]) if p[1] is not None else 0x3F800000
    elif op == "SELU":  # NAT round 3: (scale, alpha)
        p0 = _f32_bits(p[0] if p[0] is not None else 1.0507009873554805)
        p1 = _f32_bits(p[1] if p[1] is not None else 1.6732632423543772)
    elif op == "SOFTPLUS":  # NAT round 3: (beta, threshold)
        p0 = _f32_bits(p[0] if p[0] is not None else 1.0)
        p1 = _f32_bits(p[1] if p[1] is not None else 20.0)
    else:  # SILU
        p0, p1 = 0, 0
    return (op, p0, p1, 0)


# The epilogue implementation rides in P2 of the activation key (tt-metal's third kernel parameter, unused by every op
# automatmul fuses), so plans, programs and prices are keyed on it: bits 0-1 the bf16-grade form (0: tt-metal's
# fp32-accurate code, 3: form H; kernels/amm_act.h AMM_ACT_FAST), bit 3 form H with SFPLOADMACRO co-issue (form 4),
# bit 2 the rows form (decode tiles run the SFPU on their valid rows only). act_variant sets them per call: form 4 and
# the rows form for a bf16 output (an fp32 output keeps tt-metal's forms). Form H (3: 20.9 SFPU cycles per row for silu
# against 31.4 for the exp_21f degree-3 form 1, same accuracy on device; erf gelu 30.2 against 75.1; the exp_21f forms
# 1 / 2 are in DESIGN.md 3), QB2 qb2-120-p01t01, 2026-11-18 (README "Fused activation"). Debug hooks (_debug):
# ACT_FAST=0|3 (the accuracy / bit references of the tests), ACT_ROWS=0 (the rows form's bit reference).
# A3 (2026-11-24): form 4 = form H's arithmetic with SFPLOADMACRO co-issue (amm_act.h amm_lm_*): bit-identical to
# 3 for silu / sigmoid / gelu / gelu_tanh on every path (SwiGLU: product order (s u) g, 1 ulp on <= 3e-5 of outputs),
# SFPU cycles per tile 703 -> 426 (silu), 384 -> 275 (SwiGLU per computed tile), 1006 -> 683 (erf gelu); accuracy
# vs fp64 as form H; end to end never worse (2560 x 4096 silu M=512 +5.1 -> +1.4 us, erf gelu M=2048 ~+33 -> ~+4)
# [M] aa12bcf jobs 232591 / 232628 / 232792 (act_fast 317/317 + lm_identical 40/40, act 126/126, epi 121/121), TTOP
# p02t03 27250736 (act 126/126, epi 121/121, act_fast 354/357: the 3 = SwiGLU's 1-ulp product order, since
# tolerated); qwen38-mm-bw/fp_model/act/HANDOVER.md "A3", DESIGN.md 2.15.
ACT_FAST_FORM = 4  # form H with SFPLOADMACRO co-issue


def act_fastable(key):
    """The ops with a bf16-grade form in amm_act.h (silu, sigmoid, gelu (erf), gelu_tanh and the SwiGLU fold; not the
    approximate LUT variants the caller chose explicitly)."""
    op, p0, p1 = key[0], key[1], key[2]
    return op in ("SILU", "SWIGLU") or (op in ("GELU", "GELU_TANH") and p0 == 0) or (op == "SIGMOID" and p0 == 0 and p1 == 0)


def act_variant(key, odt="bf16"):
    """The activation key of a call with its epilogue implementation bits (see above) for output dtype odt."""
    if key is None or key[0] == "RELU":
        return key
    from . import _debug

    # (an fp32 output keeps the exact forms; bf8 / bf4 outputs are coarser than bf16 and take the fast ones: NAT)
    fast = int(_debug.get("ACT_FAST", ACT_FAST_FORM)) if odt != "fp32" and act_fastable(key) else 0
    if fast not in (0, 3, 4):
        raise ValueError(f"debug hook ACT_FAST={fast}: forms 0, 3 and 4 only (1 / 2 were removed, DESIGN.md 3)")
    rows = _debug.get("ACT_ROWS") != "0"
    return (key[0], key[1], key[2], (fast & 3) | (8 if fast & 4 else 0) | (4 if rows else 0))


def _p2(key):
    return int(key[3]) if key is not None and len(key) > 3 else 0


def act_fast(key):
    """the key's bf16-grade form (0, 3 or 4): P2 bits 0-1, plus 4 for bit 3 (form H with SFPLOADMACRO co-issue)"""
    p2 = _p2(key)
    return (p2 & 3) | (4 if p2 & 8 else 0)


def act_half(key, M, th):
    """Rows of every output tile the epilogue must cover when it may run on faces 0-1 only (kernels/amm_act.h
    AMM_ACT_HALF / AMM_ACT_ROWS), else 0: the tile keeps its valid rows in its top 16 (8/16-row tiles, or M <= 16) and
    the op has a half-tile form. 16 (faces 0-1) unless the key has the rows form (P2 bit 2): then the call's rows (M,
    for 16- and 32-row tiles; 8-row tiles keep 16)."""
    # only automatmul's own forms (act_fast != 0) run on part of a tile: tt-metal's forms go through its public
    # *_tile_pack API, whole tiles (amm_act.h owns no copy of tt-llk's calculate_* internals: DESIGN.md "Fused
    # activation")
    if key is None or not (th <= 16 or M <= 16) or not act_fast(key) or not act_fastable(key):
        return 0
    if _p2(key) & 4 and th in (16, 32):
        return max(1, min(16, int(M)))
    return 16


def is_pair(key):
    """The SwiGLU epilogue: the weight's columns are gate / up tile pairs (prepare_weight(..., swiglu=True)) and every
    pair packs one output tile, silu(gate) * up (kernels/amm_act.h AMM_SWIGLU)."""
    return key is not None and key[0] == "SWIGLU"


def act_defines(key, half=False):
    """Compute-kernel defines for an activation key (automatmul's kernels, kernels/amm_act.h): AMM_PACK_RELU /
    AMM_SFPU_ACT + params, AMM_ACT_FAST / AMM_ACT_HALF + AMM_ACT_ROWS from the key's P2 bits. half: act_half's rows
    (True: 16)."""
    if key is None:
        return []
    if key[0] == "RELU":
        return [("AMM_PACK_RELU", "1")]
    p2 = _p2(key)
    impl = [("AMM_ACT_FAST", str(act_fast(key)))] if act_fast(key) else []
    if half:
        impl += [("AMM_ACT_HALF", "1"), ("AMM_ACT_ROWS", str(16 if half is True else int(half)))]
    if key[0] == "SWIGLU":
        return [("AMM_SWIGLU", "1")] + impl
    return [("AMM_SFPU_ACT", str(KACT[key[0]])), ("AMM_ACT_P0", f"{key[1]}u"), ("AMM_ACT_P1", f"{key[2]}u"),
            ("AMM_ACT_P2", f"{_softplus_p2(key)}u")] + impl


# Pack-thread cycles per output tile of the epilogue (fp32 Dst), as a + b * r: r = SFPU rows covered per tile (one
# SFPU row = 32 lanes = 4 tile rows x 8 columns; 32 for a whole tile, 16 for faces 0-1, 4 ceil(R / 4) for the rows form),
# b = cycles per SFPU row (the instruction sequence of one 32-lane row), a = per-tile call overhead. [M] QB2
# qb2-120-p02t05, 2026-11-18, AICLK 1350 MHz: kernels/act_probe.cpp (one core, 8 Dst tiles x R passes, RISC wall clock =
# AICLK cycles, R = 8 and 136 differenced; qwen38-mm-bw/fp_model/act: act_bench.py probe), r = 32 / 16 / 8 / 4 fitted
# (max residual 4 cycles; tanh 10). The packs themselves cost 25 cycles per tile: overlapping them with the SFPU is
# worth nothing (measured: an activate / pack interleave changed no timing). tt-metal's fp32-accurate code: ~52-88
# cycles per row; the bf16-grade forms (amm_act.h AMM_ACT_FAST): 29-35 (gelu: tt-llk's piecewise form, 75); the
# *_APPROX LUT variants (2026-11-17 probe, whole tile / faces 0-1 only): ~4-7.
def _softplus_p2(key):
    """tt-metal's SOFTPLUS PARAM2: 1 / beta (beta's f32 bits in p0); 0 for every other op (NAT round 3)"""
    import struct

    if key[0] != "SOFTPLUS":
        return 0
    beta = struct.unpack("<f", struct.pack("<I", key[1]))[0]
    return _f32_bits(1.0 / beta)


def _ab(full, half):
    return (2 * half - full, (full - half) / 16)


ACT_AB = {"RELU": (0.0, 0.0), "SILU": (14.0, 53.12), "GELU": (20.6, 87.87), "GELU_APPROX": _ab(210, 111),
          "GELU_TANH": (14.0, 60.12), "GELU_TANH_APPROX": _ab(1394, 703), "TANH": (27.9, 46.32),
          "TANH_APPROX": _ab(146, 79), "SIGMOID": (13.9, 52.12), "SIGMOID_APPROX": _ab(210, 111),
          "RELU6": (0.0, 218.0 / 32), "HARDSIGMOID": (0.0, 274.0 / 32), "HARDTANH": (0.0, 210.0 / 32),
          # SwiGLU: per computed (gate or up) tile, i.e. half the cycles of the pair that packs one output tile
          "SWIGLU": (7.0, 28.06),
          # (the exp_21f forms 1 / 2 were removed: their measured cycles are in DESIGN.md 3)
          # form H (form 3; kernels/amm_act.h amm_h_rows / amm_gelu_h): [M] QB2 p01t01 2026-11-18
          # (act_probe, jobs 220411 / 220456): silu 20.86, sigmoid 19.82, gelu_tanh 24.17, SwiGLU 11.43 per computed
          # tile, erf gelu 30.19 (pipelined; 38.74 one row at a time). = compiled instructions per row + 1 per SFPSWAP
          # + ~0.8 (silu 19 + 2, gelu_tanh 22 + 2, SwiGLU 21 + 2 per pair row, gelu 28 + 2)
          "SILU_BF3": (32.6, 20.86), "SIGMOID_BF3": (30.1, 19.82), "GELU_TANH_BF3": (33.9, 24.17),
          "SWIGLU_BF3": (16.3, 11.43), "GELU_BF3": (40.0, 30.19),
          # NAT round 3 [M] QB2 qb2-120-p04t03 (test_act_selu_softplus_cycles): tt-metal's forms, whole tile whatever
          # the rows: selu 1398.98, softplus 875.81 cycles per tile
          "SELU": _ab(1398.98, 1398.98), "SOFTPLUS": _ab(875.81, 875.81)}
ACT_AB_DEFAULT = (0.0, 2000.0 / 32)  # an op without a measurement (none today)
# Form 4 (the default): form H's instructions with SFPLOADMACRO co-issue (amm_act.h amm_lm_*; qwen38-mm-bw/fp_model/act/
# HANDOVER.md "A3"), for the ops with a macro schedule (the others run form H: act_name maps them to _BF3), whole tiles
# or faces 0-1 (fewer rows: form H). Per op (P, O): P = the schedule's period, cycles per SFPU row in the steady state
# (the issue-slot floor), O = cycles per call outside it (pipeline fill + drain, per-call constants, replay record).
# Whole tiles run all n tiles of a call as one stream (priced at the probe's n = 8: a tile costs 32 P + O / 8); faces
# 0-1 run tile by tile (16 P + O); SwiGLU one gate / up pair per call, half of it per computed tile. [M] QB2
# qb2-120-p01t01 2026-11-24, job 232591 (act_probe, a3_bench.py probe): per tile 32 rows / 16 rows: silu 426.2 / 285.6,
# sigmoid 393.6 / 265.6, gelu_tanh 522.7 / 337.6, gelu 683.3 / 422.7, SwiGLU 275.1 / 155.2 per computed tile = the
# model within 1 cycle (O predicted from the instruction counts: 79 / 75 / 83 / 83 / 71).
ACT_LM_OPS = {"SILU", "SIGMOID", "GELU_TANH", "GELU", "SWIGLU"}
ACT_LM = {"SILU": (13, 81.4), "SIGMOID": (12, 76.7), "GELU_TANH": (16, 85.7), "GELU": (21, 90.3),
          "SWIGLU": (15, 70.1)}
ACT_LM_TILES_PER_CALL = 8


def act_lm_cycles(op, r):
    """cycles per output tile of the macro-scheduled form on r = 32 (whole tile) or 16 (faces 0-1) SFPU rows"""
    P, O = ACT_LM[op]
    if op == "SWIGLU":
        return (P * r + O) / 2
    return P * r + (O / ACT_LM_TILES_PER_CALL if r == 32 else O)


def act_name(key):
    """ACT_AB key of an activation key: the op, _APPROX for tt-metal's fast LUT / tanh variants, _BF3 / _BF4 for
    automatmul's bf16-grade forms."""
    op = key[0]
    if op in ("GELU", "GELU_TANH", "TANH") and key[1] or op == "SIGMOID" and key[2]:
        return op + "_APPROX"
    f = act_fast(key)
    if f == 4 and op not in ACT_LM_OPS:
        f = 3  # no macro schedule for the op: the kernel runs form H
    return op + (f"_BF{f}" if f and act_fastable(key) else "")


def act_cycles(key, half=False):
    """Pack-thread cycles per output tile the epilogue adds over the plain pack (0 without one); half: act_half's rows
    (True: 16, faces 0-1)."""
    if key is None or key[0] == "RELU":
        return 0.0
    r = 32 if not half else (16 if half is True else 4 * math.ceil(int(half) / 4))
    name = act_name(key)
    if name.endswith("_BF4"):
        if r >= 16:
            return act_lm_cycles(name[:-4], r)
        name = name[:-1] + "3"  # amm_act.h: the macro schedule for whole tiles / faces 0-1 only, form H below
    a, b = ACT_AB.get(name, ACT_AB_DEFAULT)
    return a + b * r


# Fp32 partials into Dst (BANDS / L1S / ROWS compute.cpp: the spill copy-out of cb_part and band 0's K-split reduction
# of cb_recv). Default: through SrcA, i.e. TF32 (10-bit mantissa) before the bf16 pack (a second rounding: rms error
# 0.288 -> 0.295 ulp, max 0.56 ulp) and on every other band's partial sum (K split: +3-8 % rms error relative to the
# output, up to 25-77 ulp on near-zero outputs; emulation: qwen38-mm-bw/fp_model/act/acc_seq.py). UnpackToDestFp32 on
# those CBs (as the 2D / 1D kernels and tt-metal reload their partials) makes both lossless. [M] QB2 p01t01 2026-11-18
# (act_bench.py p32): K split 8 x 8192 x 1024 ks=2: bf16 out exact 83.4 -> 85.6 %, fp32 out rel. error 6.5e-4 -> 3.1e-4,
# 39.20 -> 39.24 us; spill copy-out 128 x 2560 x 4160 cs=2: bf16 out bit-identical, fp32 out 4.9e-4 -> 3.1e-4,
# 66.8 -> 67.6 us (+1.2 %). So: the K-split partials always (a real gain for 0.1 %; it also keeps the bf16 output the
# fp32 output rounded), the spill copy-out for an fp32 output only (bf16: no gain, +1.2 %). Both alternatives (all /
# none) are in DESIGN.md 3.


def dst_fp32(w, odt="bf16"):
    """ISR-7: the Dst accumulates in fp32 unless the weight asks for a bf16 one (w.dst_fp32 False: the caller's
    compute_kernel_config fp32_dest_acc_en) and the output is bf16 (an fp32 output keeps the fp32 accumulator); the
    partials CBs (2D / 1D cb 5, BANDS / L1S / ROWS cb_part / cb_recv) follow it (C++ hw::dst_fp32)."""
    return bool(getattr(w, "dst_fp32", True)) or odt == "fp32"


def part_tile_bytes(th, d32):
    """bytes of one partials tile of th rows: fp32 or bf16 (C++ hw::part_tile_bytes)"""
    return th * 32 * (4 if d32 else 2)


def p32_partials(cc, cb_part=24, cb_recv=25, ncbs=64, odt="bf16", d32=True):
    """The compute config with the fp32 partials CBs unpacked to Dst: the K-split partials (cb_recv) always, the
    spill copy-out (cb_part) for an fp32 output."""
    modes = [ttnn.UnpackToDestMode.Default] * ncbs
    if d32:  # ISR-7: bf16 partials (a bf16 Dst) unpack as they are
        modes[cb_recv] = ttnn.UnpackToDestMode.UnpackToDestFp32
    if odt == "fp32":
        modes[cb_part] = ttnn.UnpackToDestMode.UnpackToDestFp32
    cc.unpack_to_dest_mode = modes
    return cc


def act_tail_cycles(key, tiles, M=None, th=32):
    """The one planner hook for the activation epilogue: extra cycles on a core that packs `tiles` final output tiles
    (SFPU on the pack thread before the bf16 pack, serial with it in the full-sync BANDS / ROWS kernels; in 2D it runs
    subblock by subblock against the next subblock's math, see _cost2d.simulate). Add tail / AICLK to the core's end;
    do not count it as TDP activity (the SFPU draws far less than the FPU: counted, it doubled the modelled price).
    M, th: the call's rows and tile height (faces 0-1 / rows form when every tile's valid rows are in its top 16)."""
    return tiles * act_cycles(key, act_half(key, M if M is not None else 32, th))


# ----------------------------------------------------------------------------- output epilogue (dtype, pairs)
# Output dtype of the call (matmul(..., dtype=)): "bf16" (default), "fp32" (the fp32 Dst result packed as is), or
# "bf8" / "bf4" (packed block-float from Dst; NAT 2026-12-04). The activation's dtype (w.idt) is any of the four too:
# the kernels unpack it as given (bf8 / bf4 in 32x32 tiles).
ODT = {"bf16": 2, "fp32": 4, "bf8": 1.0625, "bf4": 0.5625}  # bytes per element (a 32x32 tile's bytes / 1024)


def dt_tile_bytes(dt, th=32):
    """Bytes of one th x 32 tile in dtype dt (bf8: th 32 mantissa bytes + one exponent byte per 16 datums; bf4: th 16
    + th 2)."""
    return {"bf16": th * 64, "fp32": th * 128, "bf8": th * 34, "bf4": th * 18}[dt]


def odt_name(dtype):
    """ttnn dtype (or None / name) -> "bf16" | "fp32" | "bf8" | "bf4"."""
    if dtype is None or dtype in ("bf16", "fp32", "bf8", "bf4"):
        return dtype or "bf16"
    for t, n in ((ttnn.bfloat16, "bf16"), (ttnn.float32, "fp32"), (ttnn.bfloat8_b, "bf8"), (ttnn.bfloat4_b, "bf4")):
        if dtype == t:
            return n
    raise ValueError(f"dtype must be ttnn.bfloat16, float32, bfloat8_b or bfloat4_b, got {dtype}")


def odt_ttnn(odt):
    return {"bf16": ttnn.bfloat16, "fp32": ttnn.float32, "bf8": ttnn.bfloat8_b, "bf4": ttnn.bfloat4_b}[odt]


def out_tile_bytes(th, odt="bf16"):
    """Bytes of one output tile (th x 32) in the output dtype."""
    return dt_tile_bytes(odt, th)


def out_scale(key, odt="bf16"):
    """The one planner hook for the output side of the epilogue: output bytes per computed tile relative to a bf16
    tile (SwiGLU writes one tile per gate / up pair: 0.5; fp32 output: 2; bf8 17 / 32, bf4 9 / 32). The cost models
    scale their output writes, output DRAM / NoC bytes and output CBs by it."""
    return (0.5 if is_pair(key) else 1.0) * dt_tile_bytes(odt, 32) / 2048


def pair_widths(Nt):
    """strip_widths for a paired (SwiGLU) weight: every strip holds whole gate / up tile pairs (even widths)."""
    assert Nt % 2 == 0, Nt
    return [[2 * x for x in row] for row in strip_widths(Nt // 2)]


@dataclass
class Strip:
    bank: int
    j: int
    w: int
    c0: int  # first output tile column
    off_tiles: int  # offset in the bank shard (tiles) of the strip's first K row
    row_stride: int = 0  # bytes between K rows in DRAM; 0 = the strip's rows are contiguous (strip layout)


@dataclass
class Plan:
    mode: str  # "BANDS", "2D" or "ROWS"
    t_us: float  # model estimate (_cost2d / _cost_bands)
    terms: dict
    tile_h: int
    Mt: int
    blocks: int
    s: int = 1  # BANDS: number of row bands P
    cs: int = 1  # BANDS: cores per strip (column split)
    ks: int = 1  # BANDS: K split (bands over K, P = 1)


CB_ROOM_STEP = 16 * 1024


def l1_cb_room(device, extra_per_bank=0):
    """L1 bytes a program's circular buffers may use on every core: from the allocator base up to the lowest allocated
    L1 buffer (tt-metal refuses to launch a program whose CB region reaches it). L1 buffers are allocated top-down at
    one address across all banks, so this is what the caller's L1 tensors leave; extra_per_bank: L1 about to be
    allocated before the program runs (its output). Rounded down to CB_ROOM_STEP so plans cache per step."""
    mv = ttnn.get_memory_view(device, ttnn.BufferType.L1)
    lows = [int(b["address"]) for b in mv.block_table if b.get("allocated") == "yes"]
    room = (min(lows) if lows else mv.total_bytes_per_bank) - extra_per_bank
    return max(0, room) // CB_ROOM_STEP * CB_ROOM_STEP


def l1_banks(device):
    return ttnn.get_memory_view(device, ttnn.BufferType.L1).num_banks


def strip_widths(Nt):
    """32 strip widths (8 banks x 4), each q or q+1 tiles, bank sums balanced within one column."""
    S = NUM_BANKS * STRIPS_PER_BANK
    q, r = divmod(Nt, S)
    extra = [r // NUM_BANKS + (1 if b < r % NUM_BANKS else 0) for b in range(NUM_BANKS)]
    return [[q + (1 if j < extra[b] else 0) for j in range(STRIPS_PER_BANK)] for b in range(NUM_BANKS)]


def divisors(x):
    return [d for d in range(1, x + 1) if x % d == 0]


# ----------------------------------------------------------------------------- core geometry
_COORDS = {}


def num_devices(device):
    return device.get_num_devices() if hasattr(device, "get_num_devices") else 1


def probe_coords(device):
    """logical (x, y) -> (noc0_x, noc0_y, noc1_x, noc1_y), read back from the device once (cached per device).
    On a mesh every die is probed; the op builds one program for all dies, so their maps must agree."""
    key = id(device)
    import torch

    if key in _COORDS:
        return _COORDS[key]
    g = device.compute_with_storage_grid_size()
    cores = [(x, y) for y in range(g.y) for x in range(g.x)]
    out = ttnn.from_torch(
        torch.zeros(len(cores), 16, dtype=torch.int32),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(g.x - 1, g.y - 1))])
    rt = ttnn.RuntimeArgs()
    for i, (x, y) in enumerate(cores):
        rt[x][y] = [out.buffer_address(), i]
    cb = ttnn.CBDescriptor(
        total_size=64,
        core_ranges=crs,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.uint32, page_size=64)],
    )
    k = ttnn.KernelDescriptor(
        kernel_source=os.path.join(KDIR, "coord_probe.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=crs,
        compile_time_args=[0] + ttnn.TensorAccessorArgs(out).get_compile_time_args(),
        runtime_args=rt,
        config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0),
    )
    dummy = ttnn.from_torch(
        torch.zeros(1, 16, dtype=torch.int32),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    ttnn.generic_op([dummy, out], ttnn.ProgramDescriptor(kernels=[k], semaphores=[], cbs=[cb]))
    nd = num_devices(device)
    if nd > 1:
        t = ttnn.to_torch(out, mesh_composer=ttnn.ConcatMeshToTensor(device, dim=0)).reshape(nd, len(cores), 16)
        maps = [{c: tuple(int(v) for v in t[d, i, :4]) for i, c in enumerate(cores)} for d in range(nd)]
        if any(mp != maps[0] for mp in maps[1:]):
            raise NotImplementedError(
                "automatmul: the dies of this mesh map logical cores to different NoC coordinates; "
                "per-die programs are not supported"
            )
        m = maps[0]
    else:
        t = ttnn.to_torch(out)
        m = {c: tuple(int(v) for v in t[i, :4]) for i, c in enumerate(cores)}
    ttnn.deallocate(out)
    ttnn.deallocate(dummy)
    from ._guards import check_coords  # NOC: NoC0 == NoC1 worker coordinates, Tensix area only (DESIGN.md §2.18 NOC)

    check_coords(m)
    _COORDS[key] = m
    return m


def endpoint_row_readers(device, k):
    """k readers per DRAM bank: tt-metal's optimal worker for the bank and the next k-1 cores east of it, same NoC
    row (responses then travel only along that row). -> [(x, y, bank, j)]"""
    anchors = ttnn.device.get_optimal_dram_bank_to_logical_worker_assignment(device, ttnn.NOC.NOC_0)
    g = device.compute_with_storage_grid_size()
    co = probe_coords(device)
    cores = []
    for b, a in enumerate(anchors):
        if a.x + k > g.x:
            raise ValueError(f"bank {b}: anchor x={a.x} leaves only {g.x - a.x} columns east (k={k})")
        row = [(a.x + i, a.y) for i in range(k)]
        ys = {co[c][1] for c in row}
        xs = [co[c][0] for c in row]
        assert len(ys) == 1 and xs == sorted(xs), (b, row, [co[c] for c in row])
        cores += [(x, y, b, j) for j, (x, y) in enumerate(row)]
    return cores


def bbox_cores(cores):
    """All logical cores of the bounding box of `cores` (one core range)."""
    xs = [c[0] for c in cores]
    ys = [c[1] for c in cores]
    return [(x, y) for y in range(min(ys), max(ys) + 1) for x in range(min(xs), max(xs) + 1)]


def rects_crs(cores):
    """Logical cores -> CoreRangeSet of few rectangles (x-runs per row, then stacked identical runs). Dispatch writes
    per range, so fewer ranges launch faster."""
    rows = {}
    for x, y in set(cores):
        rows.setdefault(y, []).append(x)
    runs = []
    for y, xs in sorted(rows.items()):
        xs = sorted(xs)
        a = b = xs[0]
        for x in xs[1:]:
            if x == b + 1:
                b = x
            else:
                runs.append((a, b, y))
                a = b = x
        runs.append((a, b, y))
    boxes = []
    for x0, x1, y in runs:
        for bx in boxes:
            if bx[0] == x0 and bx[1] == x1 and bx[3] == y - 1:
                bx[3] = y
                break
        else:
            boxes.append([x0, x1, y, y])
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(a, c), ttnn.CoreCoord(b, d)) for a, b, c, d in boxes])
