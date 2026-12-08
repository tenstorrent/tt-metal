# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""aten_layer_norm -- torch's native_layer_norm on device tensors as one ttnn op, with ATen's (GPU) semantics.

    k = len(normalized_shape), N = prod(normalized_shape); per group of the last k dims of x:
    mean = sum(x) / N,  var = sum((x - mean)^2) / N (biased),  rstd = 1 / sqrt(var + eps)
    out  = (x - mean) * rstd * weight + bias

    aten_layer_norm(x, normalized_shape, weight=None, bias=None, eps=1e-5, *, stats=True, memory_config=None)
        -> (out, mean, rstd)

- out: x's shape and dtype, TILE, zeros in its tile padding.
- mean, rstd: shape x.shape[:-k] + (1,) * k, float32 for a float32 and a bfloat16 x (torch's GPU kernel and meta
  function return the opmath type; the CPU returns x's dtype), TILE, zeros in their tile padding.
- stats=False: (out, None, None) -- torch's layer_norm, which returns out alone (a caller that drops mean and rstd).
  stats=True is native_layer_norm.
- weight, bias: None or ttnn tensors of shape normalized_shape, x's dtype and layout.

The registry (INPUT_TAGGERS / SUPPORTED / EXCLUSIONS / validate) is this file's; the golden suite is
eval/golden_tests/aten_layer_norm/ (TARGET, the reference and the tolerances). The refinement queue is
op_requirements.md.

Phase 0 is an adoption, not a generation: the engine is tt-op-lib's gen_layer_norm (github.com/kgrujcic-tt/tt-op-lib,
ops/gen_layer_norm/op at 977269ef, generated on tt-metal 2ce5e2644d9 over the pin b5df3ad3989), a signature-compatible
ttnn.layer_norm over the last dim (gen_layer_norm.py, gen_layer_norm_program_descriptor.py, kernels/; op_design.md and
l1_ledger.md are its design documents). It runs here on tt-metal 933469be through an op-local compatibility shim:
kernels/adopt_compat_compute.hpp and adopt_compat_dataflow.hpp forward the newer kernel_lib DataflowBuffer overloads
and VectorMode SFPU forms the kernels call to the base's id-only helpers, one call site of gen_layer_norm_compute.cpp
passes its CB id instead of a DataflowBuffer to ckl::Accumulate, and gen_layer_norm.py tolerates the base's missing
ttnn.LayerNorm*ProgramConfig classes. aten_layer_norm calls the engine's gen_layer_norm (one program per call) for
out; the engine does not produce mean and rstd.

Refinement 1 (bfloat16 x): the engine's exact-statistics path (kernels/gen_layer_norm_exact.hpp, plan knob
EXACT_STATISTICS): every operation on a float32 value -- the row sums, the mean, the centred squares, rstd and the
normalization -- runs on the vector unit at fp32 in DEST; the matrix unit only moves bfloat16 tiles (x, weight, bias)
into DEST, which is exact. out is the float32 result rounded once by the pack. The entry requires the plan to take
that path (exact_path_or_refuse): a bfloat16 call that would not (a row too wide for one core's L1) is refused
rather than answered by the engine's matrix-unit statistics.

Refinement 2 (stats=True): the same program writes mean and rstd. The exact path's statistics already exist per
tile-row as float32 values in DEST; behind rstd one more SFPU pass selects them into column 0 of a mean tile and an
rstd tile (zeros in the other columns), packed float32 into one more CB (gen_layer_norm_exact.hpp, split_statistics)
and stored by the writer as page r of each output for tile-row r. The entry allocates both outputs (float32 TILE,
out's placement) and hands them to the engine (statistics_tensors); stats=False builds the program without them
(a compile-time switch: no CB, no pack, no store).

Refinement 3 (non-aligned W / H, rank 1): x's tile padding (NaN in the golden inputs) is dropped by selection in DEST
-- zeros selected into the padding columns of a row's last width tile before its sum, its squared deviations selected
to 0 -- and every output's tile padding (out's last width tile and the images' last tile-rows, mean / rstd's padding
rows) is zeroed by selection before the pack (gen_layer_norm_exact.hpp, zero_tile_padding; compile-time off for
aligned shapes). No ttnn op from Python, one program per call as before.

Refinement 4 (float32 x): the same exact path. A float32 value is cut to 11 significant bits as a matrix-unit operand,
so x, weight, bias and the packed affine tiles reach DEST through unpack-to-DEST (their CBs tagged; weight / bias by
the unpacker's 32-bit row broadcast into DEST) and every operation on them is the vector unit's at fp32; out is packed
float32. A float32 row wider than one core's L1 on this path (weight + bias W > 2272, one operand W > 3200, none
W > 8032; stats=True a little less) is refused like a too-wide bfloat16 row.

Refinement 5 (normalized_shape over k >= 2 dims): a group is one (H, W) matrix of x (k = 2) or several whole ones
(k >= 3) -- in x's tile order one contiguous run of tiles, so the engine's plan takes a group where it took a tile-row
(gen_layer_norm_program_descriptor.group_geometry; `normalized_dims`): the reader, the split of groups over cores and
the writer are unchanged, mean / rstd are one tile per group (element (0, 0)). On the exact path the sums run over the
group's tiles with every matrix's padding rows and columns selected out, the 32 x 32 lanes are summed to one value on
the SFPU (gen_layer_norm_exact.hpp, group_mean_expand / group_rstd), and weight / bias -- of the group's shape -- are a
whole tile per output tile (normalize_elementwise). A group must fit one core's L1 with its weight and bias (bfloat16:
166 tiles with both, 249 with one, 499 without; float32 83 / 125 / 251); a larger one is refused like a too-wide row.

Refinement 6 (perf, no SUPPORTED change): few tile-rows (the 77-token CLIP calls: 6) leave the row split on few cores, so
the engine cuts a tile-row's width across a group of cores (gen_layer_norm_program_descriptor.exact_split_group): each
reduces its slice to a partial (mean, M2), the group's writers exchange them, and every member merges them by Chan's
parallel update (gen_layer_norm_exact.hpp, combine_statistics) -- still one program per call, statistics as exact as a
whole row's. Whole-row plans are laid on the grid's best-served cores first (core_line_for).

Refinement 7 (rows too wide for one core's L1): the same exact width split takes them, with the cheapest group whose
slice one core can hold (gen_layer_norm_program_descriptor.exact_split_wide_groups; groups up to the whole grid) --
before, such a row fell to the engine's logical width split, whose statistics pass through the matrix unit and which
has no mean / rstd outputs, and was refused. A call is refused now only when no group of the grid holds a slice
(Blackhole, 110 cores: bfloat16 weight + bias rows wider than 269568 elements, float32 135680; l1_ledger.md).
"""

from __future__ import annotations

import numbers

import ttnn

from ttnn.operations._op_contract import ExcludedCell, UnsupportedAxisValue

from .gen_layer_norm import default_compute_kernel_config, gen_layer_norm, gen_layer_norm_plan

TILE = 32


# ---------------------------------------------------------------------------
# 1. INPUT_TAGGERS -- over inputs = (x_shape, normalized_shape), from the shapes alone
# ---------------------------------------------------------------------------


def tag_norm_dims(inputs, axes):
    """last | last_two | beyond_two: k = len(normalized_shape). "last": a group is one row of the last dim (a tile
    row's 32 rows side by side); "last_two": one (H, W) matrix of x (whole tiles, H padding inside the group);
    "beyond_two": several whole matrices (dims before the last two are normalized too)."""
    _, normalized_shape = inputs
    k = len(normalized_shape)
    if k <= 1:
        return "last"
    return "last_two" if k == 2 else "beyond_two"


def tag_alignment(inputs, axes):
    """tile_aligned | w_non_aligned | h_non_aligned: x's last dim (W), else its second-to-last (H), not a multiple
    of 32 -- x has tile padding. A rank-1 shape (W,) counts as (1, W)."""
    shape, _ = inputs
    w = shape[-1] if len(shape) >= 1 else 1
    h = shape[-2] if len(shape) >= 2 else 1
    if w % TILE:
        return "w_non_aligned"
    if h % TILE:
        return "h_non_aligned"
    return "tile_aligned"


INPUT_TAGGERS = {"norm_dims": tag_norm_dims, "alignment": tag_alignment}


# ---------------------------------------------------------------------------
# 2. SUPPORTED -- what passes the golden suite's bar (TARGET in eval/golden_tests/aten_layer_norm/feature_spec.py)
# ---------------------------------------------------------------------------

# Phase 0 (probed on Blackhole p150b, chip 6 of bh-lb-14, 2026-12-04; op_requirements.md, Phase 0): the adopted
# engine's out misses the ATen bar in both dtypes. Its statistics pass through the matrix unit's 19-bit source
# registers: per row, rstd is up to 2.7e-3 (bfloat16 x) / 1.1e-3 (float32 x) relative off and the mean up to 1.6e-3
# sigma, so about 23% of bfloat16 outputs are not the float32 result rounded once (the bar: at least 99%) and
# about 2% miss even torch-tt's bfloat16 tolerance (outputs near 0, where x_hat * w and b cancel); float32 outputs are
# about 1e-2 off (the bar: 1e-5). No cell passes, so no dtype is supported: every call is refused. The other axes
# hold the rectangle the first refinement must make pass (op_requirements.md, Refinement 1). The engine also has no
# mean / rstd outputs (stats), leaves nonzero values in out's tile padding (alignment) and normalizes over the last
# dim only (norm_dims).
# Refinement 1 (chip 6 of bh-lb-14, 2026-12-04): bfloat16 through the exact-statistics path, every operation on a
# float32 value on the vector unit: the golden R1 cells and test_aten_layer_norm_debug.py's shapes come out at most
# 0.08% of elements off the float32 result rounded once (offset rows; randn rows 0-0.006%), every element within one
# ULP. (float32: Refinement 4, below -- its x is not exact as a DEST copy through srcA.)
# Refinement 2 (chip 6 of bh-lb-14, 2026-12-04): stats=True -- mean / rstd are the exact path's float32 statistics,
# written by the same program.
# Refinement 3 (chip 6 of bh-lb-14, 2026-12-04): non-aligned W and H, rank 1 -- the exact path's sums skip the padding
# columns (zeroed by the reader as x lands; the squared deviations masked on the SFPU) and every output's tile padding
# is zeroed by selection in DEST before the pack (gen_layer_norm_exact.hpp, zero_tile_padding).
# Refinement 4 (chip 6 of bh-lb-14, 2026-12-04): float32 through the same exact path -- x, weight, bias and the packed
# affine tiles reach DEST through unpack-to-DEST (32 bits; the row broadcast of w / b by Blackhole's unpack-to-DEST
# broadcast), so no float32 value is ever a matrix-unit operand.
# Refinement 5 (2026-12-04): normalized_shape over 2 or more dims -- a group (one matrix, or several whole ones) is
# one contiguous run of x's tiles, taken by the exact path as a tile-row is; padding rows and columns of every matrix
# selected out of the sums, the group's statistics one value, weight / bias elementwise.
# Refinement 7 (chip 6 of bh-lb-14, 2026-12-05): no axis value added -- rows too wide for one core's L1 (refused by
# exact_path_or_refuse before, not by SUPPORTED) take the exact width split with a group whose slice fits; the lead's
# by-hand sweep (256 calls) passes with none refused.
SUPPORTED = {
    "dtype": [ttnn.bfloat16, ttnn.float32],
    "layout": [ttnn.TILE_LAYOUT],
    "affine": ["weight_bias", "weight", "bias", "none"],
    "stats": [False, True],
    "norm_dims": ["last", "last_two", "beyond_two"],
    "alignment": ["tile_aligned", "w_non_aligned", "h_non_aligned"],
}


# ---------------------------------------------------------------------------
# 3. EXCLUSIONS
# ---------------------------------------------------------------------------

EXCLUSIONS = []


# ---------------------------------------------------------------------------
# 4. validate()
# ---------------------------------------------------------------------------


def _shape_list(shape):
    return [int(d) for d in shape]


def _affine_tag(weight, bias):
    if weight is not None and bias is not None:
        return "weight_bias"
    if weight is not None:
        return "weight"
    if bias is not None:
        return "bias"
    return "none"


def _on_device(tensor):
    try:
        return tensor.storage_type() == ttnn.StorageType.DEVICE and tensor.is_allocated()
    except Exception:  # noqa: BLE001 -- anything else is "not a device tensor"
        return False


def _check_call(x, normalized_shape, weight, bias, eps, stats, memory_config):
    """Malformed calls (ValueError), before any support decision: what torch refuses, and what is outside this op's
    contract (a sharded placement, a weight of another dtype or layout). Returns (x_shape, normalized_shape)."""
    if not isinstance(x, ttnn.Tensor) or not _on_device(x):
        raise ValueError("aten_layer_norm: x must be a ttnn.Tensor allocated on a device")
    shape = _shape_list(x.shape)
    try:
        norm = [int(d) for d in normalized_shape]
    except TypeError:
        raise ValueError(f"aten_layer_norm: normalized_shape must be a sequence of ints, got {normalized_shape!r}")
    k = len(norm)
    if k == 0:
        raise ValueError(
            "aten_layer_norm: Expected normalized_shape to be at least 1-dimensional, i.e., containing at least one "
            "element, but got normalized_shape = []"
        )
    if k > len(shape) or shape[len(shape) - k :] != norm:
        raise ValueError(
            f"aten_layer_norm: Given normalized_shape={norm}, expected input with shape [*, "
            f"{', '.join(map(str, norm))}], but got input of size{shape}"
        )
    if any(d == 0 for d in norm):
        raise ValueError(f"aten_layer_norm: normalized_shape={norm} has groups of zero elements")
    if x.memory_config().memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED:
        raise ValueError("aten_layer_norm: x must be interleaved (DRAM or L1); sharded x is not part of the contract")
    for name, p in (("weight", weight), ("bias", bias)):
        if p is None:
            continue
        if not isinstance(p, ttnn.Tensor) or not _on_device(p) or p.device().id() != x.device().id():
            raise ValueError(f"aten_layer_norm: {name} must be a ttnn.Tensor on x's device, or None")
        if _shape_list(p.shape) != norm:
            raise ValueError(
                f"aten_layer_norm: Expected {name} to be of same shape as normalized_shape, but got {name} of shape "
                f"{_shape_list(p.shape)} and normalized_shape = {norm}"
            )
        if p.dtype != x.dtype or p.layout != x.layout:
            raise ValueError(
                f"aten_layer_norm: {name} must have x's dtype and layout ({x.dtype}, {x.layout}), got "
                f"({p.dtype}, {p.layout})"
            )
    if isinstance(eps, bool) or not isinstance(eps, numbers.Real):
        raise ValueError(f"aten_layer_norm: eps must be a real number, got {eps!r}")
    if not isinstance(stats, bool):
        raise ValueError(f"aten_layer_norm: stats must be a bool, got {stats!r}")
    if memory_config is not None and (
        not isinstance(memory_config, ttnn.MemoryConfig)
        or memory_config.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED
    ):
        raise ValueError("aten_layer_norm: memory_config must be an interleaved ttnn.MemoryConfig, or None")
    return tuple(shape), tuple(norm)


def validate(x, normalized_shape, weight=None, bias=None, eps=1e-5, *, stats=True, memory_config=None):
    """Runtime gate: ValueError for a malformed call, then UnsupportedAxisValue / ExcludedCell (NotImplementedError)
    for a cell outside SUPPORTED or inside EXCLUSIONS. Returns the call's axes cell."""
    inputs = _check_call(x, normalized_shape, weight, bias, eps, stats, memory_config)
    axes = {"dtype": x.dtype, "layout": x.layout, "affine": _affine_tag(weight, bias), "stats": stats}
    for axis_name, tagger in INPUT_TAGGERS.items():
        axes[axis_name] = tagger(inputs, axes)
    for axis, allowed in SUPPORTED.items():
        if axes[axis] not in allowed:
            raise UnsupportedAxisValue(f"aten_layer_norm: {axis}={axes[axis]!r} not in SUPPORTED {allowed}")
    for exc in EXCLUSIONS:
        if all(axes.get(key) == value for key, value in exc.items()):
            cell = ", ".join(f"{key}={value!r}" for key, value in exc.items())
            raise ExcludedCell(f"aten_layer_norm: unsupported combination (refinement candidate): {cell}")
    return axes


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def exact_path_or_refuse(x, weight, bias, stats=False, norm_dims=1):
    """The engine plan of this call must be the exact-statistics path (whole rows, or the exact width split -- since
    Refinement 7 also for a row too wide for one core's L1): a call no exact plan takes (a row no group of the grid's
    cores holds a slice of, l1_ledger.md) would fall to the engine's logical width split, whose statistics pass through
    the matrix unit and which has no mean / rstd outputs. Refused (NotImplementedError) instead. `stats`: the plan with
    the mean / rstd outputs (one more CB in its footprint). `norm_dims`: k = len(normalized_shape); a group of k >= 2
    dims that does not fit one core's L1 with its weight / bias has no plan (Refinement 5) and is refused the same
    way."""
    plan = gen_layer_norm_plan(
        x,
        weight=weight,
        bias=bias,
        compute_kernel_config=default_compute_kernel_config(),
        statistics=stats,
        normalized_dims=norm_dims,
    )
    if not plan.exact_statistics or plan.emit_statistics != stats:
        raise UnsupportedAxisValue(
            f"aten_layer_norm: no exact-statistics plan for this call (regime {plan.regime!r}, "
            f"{plan.tensor_width_tiles} width tiles per {'group' if norm_dims >= 2 else 'row'}): not built at the bar"
        )
    return plan


def aten_layer_norm(x, normalized_shape, weight=None, bias=None, eps=1e-5, *, stats=True, memory_config=None):
    """torch.native_layer_norm(x, normalized_shape, weight, bias, eps) -> (out, mean, rstd); with stats=False,
    torch.layer_norm -> (out, None, None). See the module docstring for the contract."""
    validate(x, normalized_shape, weight, bias, eps, stats=stats, memory_config=memory_config)
    k = len(normalized_shape)
    exact_path_or_refuse(x, weight, bias, stats, k)
    placement = memory_config if memory_config is not None else ttnn.DRAM_MEMORY_CONFIG
    statistics = None
    if stats:
        # mean / rstd: x.shape[:-k] + (1,) * k, float32 for every x dtype (torch's GPU semantics), out's placement.
        shape = ttnn.Shape(_shape_list(x.shape)[: len(x.shape) - k] + [1] * k)
        statistics = tuple(
            ttnn.allocate_tensor_on_device(shape, ttnn.float32, ttnn.TILE_LAYOUT, x.device(), placement)
            for _ in range(2)
        )
    # One program: the adopted engine's out (normalization over the last k dims: a row for k = 1, a group of whole
    # matrices for k >= 2), and with stats its mean / rstd.
    out = gen_layer_norm(
        x,
        epsilon=float(eps),
        weight=weight,
        bias=bias,
        memory_config=placement,
        compute_kernel_config=default_compute_kernel_config(),
        statistics_tensors=statistics,
        normalized_dims=k,
    )
    if statistics is None:
        return out, None, None
    return out, statistics[0], statistics[1]
