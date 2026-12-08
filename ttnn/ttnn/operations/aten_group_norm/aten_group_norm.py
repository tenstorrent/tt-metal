# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""aten_group_norm — PyTorch's `native_group_norm` (and `group_norm`) as ONE native TTNN program, ATen semantics.

    out, mean, rstd = aten_group_norm(x, weight, bias, N, C, HxW, group, eps)

is torch's `native_group_norm(x, weight, bias, N, C, HxW, group, eps)` on device tensors: for each sample n and group
g of C / group consecutive channels, over the group's (C / group) * HxW elements,
    mean = E[x],  rstd = 1 / sqrt(Var[x] + eps)   (biased variance),
    out[n, c, ...] = (x[n, c, ...] - mean[n, g]) * rstd[n, g] * weight[c] + bias[c].
out has x's shape and dtype; mean and rstd are (N, group) in x's dtype (torch's dtype rule for a weight / bias of x's
dtype), computed in float32 and rounded once. It is the kernel behind torch-tt on ttnn's native_group_norm
(torch_tt_ttnn/_ops_reduce.py), which today is a float32 composition of stock ttnn ops.

Registry model (eval/op_template.py): INPUT_TAGGERS, SUPPORTED, EXCLUSIONS, validate(), then the public entry point.
INVALID lives in eval/golden_tests/aten_group_norm/feature_spec.py, not here.

Phase 0 (adopted, 2026-12-04): the program is the engine adopted from tt-op-lib's generated `gen_group_norm`
(aten_group_norm_engine.py, aten_group_norm_program_descriptor.py, kernels/; see op_design.md and changelog.md). The
engine normalises a channels-last (N, 1, HxW, C) tensor, takes weight / bias in its own packed ROW_MAJOR form and
returns `out` only. So the entry routes memory_format="channels_last" calls with return_stats=False and no weight /
bias to it.
Refinement 1 (2026-12-04): bfloat16 on that path is torch's float32 result rounded once (the engine's EXACT_STATS /
EXACT_NORMALIZE path), and SUPPORTED claims it.
Refinement 2 (2026-12-04): the ATen entry on that path: weight / bias are the (C,) TILE tensors themselves, read by
the program (the root's reader takes row 0 of their tiles), and with return_stats=True the same program writes mean
and rstd, (N, group) TILE tensors of x's dtype (the group roots' float32 mean = pivot + e and rstd, rounded once).
Refinement 3 (2026-12-04): memory_format="contiguous", torch's NCHW tensor itself (rank >= 4, tile-aligned), runs a
program of its own (aten_group_norm_nchw.py): every core takes a run of x's flat tile order, the cores of a group
combine (S1, S2) on its first core, and the affine is a per-channel scalar; weight / bias / mean / rstd as R2.
Refinement 4 (2026-12-04): tile padding on both memory formats (padding never enters a statistic, out's padding is
zero) and contiguous ranks 2 / 3. Rank >= 4 NCHW with padding stays on the NCHW program; ranks 2 / 3 and
channels_last with padding run the lanes program (aten_group_norm_lanes.py: per-lane float32 coefficient tables,
units of whole statistics).
Refinement 5 (2026-12-05): float32 on every path (x, weight, bias, out, mean, rstd all float32). The NCHW and lanes
programs unpack a float32 x straight to DEST (their x is read only by the SFPU passes), so they are float32-exact; the
engine (channels_last, tile-aligned) is tf32-grade in float32, as the float32 bar allows.
op_requirements.md queues the rest: perf. Every call dispatches exactly one `ttnn.generic_op` program.
"""

from __future__ import annotations

import math
import numbers

import ttnn

from ttnn.operations._op_contract import ExcludedCell, UnsupportedAxisValue

from . import aten_group_norm_engine as _engine
from . import aten_group_norm_lanes as _lanes
from . import aten_group_norm_nchw as _nchw

TILE = 32

MEMORY_FORMATS = ("contiguous", "channels_last")


# ---------------------------------------------------------------------------
# 1. INPUT_TAGGERS — over inputs = (shape, group, eps): `shape` is x's LOGICAL torch shape (N, C, *spatial). For
#    memory_format="channels_last" the op only sees (N, 1, HxW, C), so validate() passes (N, C, HxW) there; the taggers
#    read only N, C and the product of the spatial dims in that case, so collection-time and runtime tags agree.
# ---------------------------------------------------------------------------


def _physical_last_two(shape, memory_format):
    """x's last two dims as the op receives it: the rows and columns of its tile grid (tile padding lives there)."""
    if memory_format == "channels_last":
        return math.prod(shape[2:]), shape[1]  # (N, 1, HxW, C): rows are spatial positions, columns channels
    return shape[-2], shape[-1]  # rank 2 (N, C); rank 3 (N, C, L): (C, L); rank >= 4: the last two spatial dims


def tag_rank(inputs, axes):
    """ "2" | "3" | "4+": how the channels lie in x's tiles. contiguous rank 2 (N, C): samples are tile rows and
    channels tile columns (HxW = 1); rank 3 (N, C, L): channels are tile rows, L the columns; rank >= 4 (N, C, *, H, W):
    every channel is whole (H, W) planes of tiles, a group a run of C / group * prod(spatial[:-2]) planes. channels_last
    is always "4+" (torch's channels_last formats are rank 4 and 5; the op sees the (N, 1, HxW, C) buffer)."""
    shape = inputs[0]
    if axes["memory_format"] == "channels_last":
        return "4+"
    return {2: "2", 3: "3"}.get(len(shape), "4+")


def tag_alignment(inputs, axes):
    """tile_aligned | w_non_aligned | h_non_aligned: tile padding in x's last dim (w) or only in its second-to-last
    (h), as the op receives x (see _physical_last_two)."""
    h, w = _physical_last_two(inputs[0], axes["memory_format"])
    if w % TILE:
        return "w_non_aligned"
    if h % TILE:
        return "h_non_aligned"
    return "tile_aligned"


INPUT_TAGGERS = {"rank": tag_rank, "alignment": tag_alignment}


# ---------------------------------------------------------------------------
# 2. SUPPORTED — the rectangle the engine runs at torch's numerics: channels_last, any weight / bias, out with or
#    without mean / rstd, rank "4+", tile_aligned, bfloat16.
#    Refinement 1 (2026-12-04): bfloat16 is torch's float32-computed result rounded once (>= 99.6% of the elements
#    equal to the float64 reference rounded to bfloat16 on the golden cells, the rest one ULP): the engine's
#    EXACT_STATS path (aten_group_norm_engine.py) keeps every float32 statistic off the matrix unit's 19-bit source
#    registers, normalises in one fp32 SFPU multiply-add, and keeps the stored centred block exact.
#    Refinement 2 (2026-12-04): every affine (weight / bias as the (C,) TILE tensors, read by the program) and
#    return_stats True (mean / rstd written by the same program).
#    Refinement 3 (2026-12-04): memory_format "contiguous" (torch's NCHW tensor itself, rank >= 4, tile-aligned):
#    a program of its own (aten_group_norm_nchw.py), every affine and return_stats value, bfloat16.
#    Refinement 4 (2026-12-04): tile padding (w_non_aligned, h_non_aligned) on both memory formats and contiguous
#    ranks 2 / 3. Padding never enters a statistic (lane selection) and comes out zero. Rank >= 4 NCHW keeps its
#    program (padded tiles masked); ranks 2 / 3 and channels_last with padding run the lanes program
#    (aten_group_norm_lanes.py), whose statistics and coefficients change from one tile row / column to the next.
#    Refinement 5 (2026-12-05): float32 on every path, every memory format / rank / alignment / affine / return_stats
#    value: the three programs size every x / out / statistics CB from x's dtype. NCHW and lanes tag their x CBs
#    UnpackToDestFp32 for a float32 x (FP32_X_TO_DEST: relative RMS ~5e-8 against tf32's 1.6e-4, 3e-3 on large-mean
#    groups); the engine keeps its float32 numerics (exact pivot, statistics and normalize through the matrix unit:
#    relative RMS ~7e-4, rstd ~1.7e-3).
#    SUPPORTED now equals feature_spec.TARGET. One entry per axis of TARGET, so every out-of-rectangle cell is refused
#    cleanly.
# ---------------------------------------------------------------------------

SUPPORTED = {
    "dtype": [ttnn.bfloat16, ttnn.float32],
    "layout": [ttnn.TILE_LAYOUT],
    "memory_format": ["contiguous", "channels_last"],
    "affine": ["weight_bias", "weight", "bias", "none"],
    "return_stats": [True, False],
    "rank": ["2", "3", "4+"],
    "alignment": ["tile_aligned", "w_non_aligned", "h_non_aligned"],
}


# ---------------------------------------------------------------------------
# 3. EXCLUSIONS — none.
# ---------------------------------------------------------------------------

EXCLUSIONS = []


# ---------------------------------------------------------------------------
# Compute configuration: fixed (ATen semantics: float32 math, one rounding). Not a parameter.
# ---------------------------------------------------------------------------


def compute_kernel_config():
    """HiFi4, float32 DEST, exact (non-approximate) SFPU functions. The op's only compute config."""
    return ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=False,
        dst_full_sync_en=False,
    )


# The engine validates weight / bias packing against the native op's channel split n, which it derives from a core
# grid; its default (core_grid=None) calls ttnn.determine_expected_group_norm_dram_grid_size, whose binding
# (_find_expected_dram_grid) this tt-metal base no longer has. A 1x1 grid gives n = 1: the packed weight / bias is
# then the plain channel order padded to a multiple of 32, [1, 1, ceil(C / 32), 32]. The grid does NOT set the
# engine's work split (its plan uses the whole device grid).
_PACKING_GRID = ttnn.CoreGrid(x=1, y=1)


# ---------------------------------------------------------------------------
# 4. validate()
# ---------------------------------------------------------------------------


def _affine_axis(weight, bias):
    if weight is not None and bias is not None:
        return "weight_bias"
    if weight is not None:
        return "weight"
    if bias is not None:
        return "bias"
    return "none"


def _is_int(v):
    return isinstance(v, numbers.Integral) and not isinstance(v, bool)


def _on_device(t):
    try:
        return t.storage_type() == ttnn.StorageType.DEVICE and t.is_allocated()
    except Exception:  # noqa: BLE001
        return False


def _logical_shape(x, N, C, HxW, memory_format):
    """The logical torch shape the taggers read: x's own shape for contiguous, (N, C, HxW) for channels_last."""
    if memory_format == "channels_last":
        return (N, C, HxW)
    return tuple(int(d) for d in x.shape)


def _check_contract(x, weight, bias, N, C, HxW, group, eps, return_stats, memory_format, memory_config):
    """Contract errors (ValueError, never NotImplementedError): raised before any support check."""
    if memory_format not in MEMORY_FORMATS:
        raise ValueError(f"aten_group_norm: memory_format must be one of {MEMORY_FORMATS}, got {memory_format!r}")
    if not isinstance(return_stats, bool):
        raise ValueError(f"aten_group_norm: return_stats must be a bool, got {return_stats!r}")
    for name, v in (("N", N), ("C", C), ("HxW", HxW), ("group", group)):
        if not _is_int(v):
            raise ValueError(f"aten_group_norm: {name} must be an int, got {v!r}")
    if group <= 0:
        raise ValueError(f"aten_group_norm: Expected number of groups to be greater than 0, got {group}")
    if N <= 0 or C <= 0 or HxW <= 0:
        raise ValueError(f"aten_group_norm: an empty input (N={N}, C={C}, HxW={HxW}) is the caller's (no program)")
    if C % group:
        raise ValueError(
            f"aten_group_norm: Expected number of channels in input to be divisible by num_groups, but got "
            f"C={C} and num_groups={group}"
        )
    if not isinstance(eps, numbers.Real) or isinstance(eps, bool):
        raise ValueError(f"aten_group_norm: eps must be a real number, got {eps!r}")
    if not isinstance(x, ttnn.Tensor) or not _on_device(x):
        raise ValueError("aten_group_norm: x must be an allocated tensor on a device")
    shape = tuple(int(d) for d in x.shape)
    if memory_format == "channels_last":
        if shape != (N, 1, HxW, C):
            raise ValueError(
                f"aten_group_norm: a channels_last x must be (N, 1, HxW, C) = {(N, 1, HxW, C)}, got {shape}"
            )
    else:
        if len(shape) < 2 or shape[0] != N or shape[1] != C or math.prod(shape[2:]) != HxW:
            raise ValueError(
                f"aten_group_norm: Expected x of shape (N, C, *) = ({N}, {C}, *) with prod(*) = HxW = "
                f"{HxW}, got {list(shape)}"
            )
    if x.memory_config().is_sharded():
        raise ValueError("aten_group_norm: a sharded x is not valid (interleaved DRAM or L1 only)")
    if memory_config is not None and memory_config.is_sharded():
        raise ValueError("aten_group_norm: a sharded output memory_config is not valid (interleaved DRAM or L1 only)")
    for name, t in (("weight", weight), ("bias", bias)):
        if t is None:
            continue
        if not isinstance(t, ttnn.Tensor) or not _on_device(t):
            raise ValueError(f"aten_group_norm: {name} must be None or an allocated tensor on x's device")
        if t.device() != x.device():
            raise ValueError(f"aten_group_norm: {name} is on another device than x")
        if tuple(int(d) for d in t.shape) != (C,):
            raise ValueError(
                f"aten_group_norm: Expected {name} to be a vector of size equal to the number of channels "
                f"in input, but got {name} of shape {list(t.shape)} and input of shape {list(shape)}"
            )
        if t.layout != ttnn.TILE_LAYOUT:
            raise ValueError(f"aten_group_norm: {name} must be a TILE tensor, got {t.layout}")
        if t.memory_config().is_sharded():
            raise ValueError(f"aten_group_norm: a sharded {name} is not valid (interleaved DRAM or L1 only)")
        if t.dtype != x.dtype:
            # torch accepts a bfloat16 x with float32 weight / bias (then mean and rstd are float32); torch-tt does not.
            raise UnsupportedAxisValue(
                f"aten_group_norm: {name} dtype {t.dtype} differs from x's {x.dtype} "
                f"(mixed precision is not supported)"
            )


def _tag(x, weight, bias, N, C, HxW, group, eps, return_stats, memory_format):
    axes = {
        "dtype": x.dtype,
        "layout": x.layout,
        "memory_format": memory_format,
        "affine": _affine_axis(weight, bias),
        "return_stats": bool(return_stats),
    }
    inputs = (_logical_shape(x, N, C, HxW, memory_format), int(group), float(eps))
    for axis_name, tagger in INPUT_TAGGERS.items():
        axes[axis_name] = tagger(inputs, axes)
    return axes


def validate(
    x, weight, bias, N, C, HxW, group, eps, *, return_stats=True, memory_format="contiguous", memory_config=None
):
    """Contract (ValueError), then SUPPORTED per axis (UnsupportedAxisValue), then EXCLUSIONS (ExcludedCell).

    Returns the tagged axes dict (the entry point selects the program path from it)."""
    _check_contract(x, weight, bias, N, C, HxW, group, eps, return_stats, memory_format, memory_config)
    axes = _tag(x, weight, bias, N, C, HxW, group, eps, return_stats, memory_format)

    for axis, allowed in SUPPORTED.items():
        if axes[axis] not in allowed:
            raise UnsupportedAxisValue(f"aten_group_norm: {axis}={axes[axis]!r} not in SUPPORTED {allowed}")

    for exc in EXCLUSIONS:
        if all(axes.get(k) == v for k, v in exc.items()):
            raise ExcludedCell(f"aten_group_norm: unsupported combination (refinement candidate): {exc}")

    return axes


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def aten_group_norm(
    x: ttnn.Tensor,
    weight: ttnn.Tensor | None,
    bias: ttnn.Tensor | None,
    N: int,
    C: int,
    HxW: int,
    group: int,
    eps: float,
    *,
    return_stats: bool = True,
    memory_format: str = "contiguous",
    memory_config: ttnn.MemoryConfig = None,
):
    """torch's `native_group_norm(x, weight, bias, N, C, HxW, group, eps)` on device: returns (out, mean, rstd).

    - x: bfloat16 | float32, TILE, interleaved DRAM or L1. memory_format="contiguous" (torch's default): x has the
      logical torch shape (N, C, *) of any rank >= 2, prod(*) = HxW, with tile padding on its last two dims.
      memory_format="channels_last": x is the channels-last (NHWC) buffer of an (N, C, H, W) tensor, given as
      (N, 1, HxW, C); out has the same form.
    - weight, bias: None or a TILE tensor of shape (C,) and x's dtype.
    - return_stats=True: native_group_norm, (out, mean, rstd) with mean, rstd of shape (N, group), x's dtype, TILE.
      return_stats=False: aten::group_norm, (out, None, None) (the statistics are not written).
    - memory_config: where the outputs go (DRAM interleaved by default).
    out: x's shape (as given) and dtype, TILE, a new buffer. Exactly one native program per call.
    """
    axes = validate(
        x,
        weight,
        bias,
        N,
        C,
        HxW,
        group,
        eps,
        return_stats=return_stats,
        memory_format=memory_format,
        memory_config=memory_config,
    )
    output_memory_config = memory_config if memory_config is not None else ttnn.DRAM_MEMORY_CONFIG

    if axes["rank"] in ("2", "3") or (axes["memory_format"] == "channels_last" and axes["alignment"] != "tile_aligned"):
        # The lanes program (one generic_op): rank 3 (channels are tile rows), rank 2 (samples are tile rows, groups
        # column ranges) and channels_last with tile padding (channels are tile columns); the engine's channels_last
        # program needs whole tiles.
        stats = None
        if return_stats:
            device = x.device()
            stats = tuple(
                ttnn.allocate_tensor_on_device(
                    ttnn.Shape([int(N), int(group)]), x.dtype, ttnn.TILE_LAYOUT, device, output_memory_config
                )
                for _ in range(2)
            )
        out = _lanes.lanes_group_norm(
            x,
            weight,
            bias,
            int(group),
            float(eps),
            memory_format=axes["memory_format"],
            stats_outputs=stats,
            output_memory_config=output_memory_config,
            cfg=compute_kernel_config(),
        )
        mean, rstd = stats if stats is not None else (None, None)
        return out, mean, rstd
    if axes["memory_format"] == "channels_last":
        # The engine, one generic_op program: weight / bias are the (C,) TILE tensors as given (the root's reader takes
        # row 0 of their tiles), and with return_stats the program also writes mean and rstd into these two tensors.
        stats = None
        if return_stats:
            device = x.device()
            stats = tuple(
                ttnn.allocate_tensor_on_device(
                    ttnn.Shape([int(N), int(group)]), x.dtype, ttnn.TILE_LAYOUT, device, output_memory_config
                )
                for _ in range(2)
            )
        out = _engine.gen_group_norm(
            x,
            num_groups=int(group),
            epsilon=float(eps),
            weight=weight,
            bias=bias,
            memory_config=output_memory_config,
            core_grid=_PACKING_GRID,
            inplace=False,
            output_layout=ttnn.TILE_LAYOUT,
            compute_kernel_config=compute_kernel_config(),
            stats_outputs=stats,
        )
        mean, rstd = stats if stats is not None else (None, None)
        return out, mean, rstd
    if axes["memory_format"] == "contiguous":
        # NCHW (rank >= 4, tile-aligned): one generic_op program of its own (aten_group_norm_nchw.py), which reads the
        # (C,) TILE weight / bias and, with return_stats, writes mean and rstd into these two tensors.
        stats = None
        if return_stats:
            device = x.device()
            stats = tuple(
                ttnn.allocate_tensor_on_device(
                    ttnn.Shape([int(N), int(group)]), x.dtype, ttnn.TILE_LAYOUT, device, output_memory_config
                )
                for _ in range(2)
            )
        out = _nchw.nchw_group_norm(
            x,
            weight,
            bias,
            int(group),
            float(eps),
            stats_outputs=stats,
            output_memory_config=output_memory_config,
            cfg=compute_kernel_config(),
        )
        mean, rstd = stats if stats is not None else (None, None)
        return out, mean, rstd
    raise AssertionError("unreachable: validate() refused this cell")
