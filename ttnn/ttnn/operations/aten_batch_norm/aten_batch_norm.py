# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""aten_batch_norm — ATen ``native_batch_norm`` on device tensors in ONE device program per call.

Returns ``(out, save_mean, save_invstd)``: out in x's shape and dtype, the saves float32 (C,) as torch's CUDA kernel
gives them; in train the running stats are updated in place. Registry SUPPORTED below: eval, train and train_no_stats,
bfloat16 or float32 x, parameters of x's dtype or float32 (mixed: bf16 x) or none at all (InstanceNorm), weight / bias
each optional, channels outer (rank >= 4) or BatchNorm1d's layouts ((N, C): channel_dim last, (N, C, L):
second_last), tile-aligned or not — regimes ``eval_outer_stream`` / ``eval_rowcol`` and ``train_outer_resident`` /
``train_outer_stream`` / ``train_rowcol`` of op_design.md.
"""

from __future__ import annotations

import ttnn

from ttnn.operations._op_contract import ExcludedCell, UnsupportedAxisValue

from .aten_batch_norm_program_descriptor import create_program_descriptor

OP = "aten_batch_norm"

# ---------------------------------------------------------------------------
# 1. INPUT_TAGGERS (verbatim from the task)
# ---------------------------------------------------------------------------

TILE = 32


def tag_channel_dim(inputs, axes):
    """last | second_last | outer: where x's dim 1 (C) lies in its tiles."""
    rank = len(inputs[0])
    if rank == 2:
        return "last"
    if rank == 3:
        return "second_last"
    return "outer"


def tag_alignment(inputs, axes):
    """tile_aligned when x's last two dims are multiples of 32 (no tile padding)."""
    x_shape = inputs[0]
    return "tile_aligned" if x_shape[-1] % TILE == 0 and x_shape[-2] % TILE == 0 else "non_aligned"


INPUT_TAGGERS = {"channel_dim": tag_channel_dim, "alignment": tag_alignment}

# ---------------------------------------------------------------------------
# 2. SUPPORTED (Phase 0 + Refinements 1, 2, 4)
# ---------------------------------------------------------------------------

SUPPORTED = {
    "mode": ["eval", "train", "train_no_stats"],
    "dtype": [ttnn.bfloat16, ttnn.float32],
    "param_dtype": [ttnn.bfloat16, ttnn.float32, "none"],
    "layout": [ttnn.TILE_LAYOUT],
    "affine": ["weight_bias", "weight", "bias", "none"],
    "channel_dim": ["last", "second_last", "outer"],
    "alignment": ["tile_aligned", "non_aligned"],
}

# ---------------------------------------------------------------------------
# 3. EXCLUSIONS
# ---------------------------------------------------------------------------

EXCLUSIONS = []

# ---------------------------------------------------------------------------
# 4. validate()
# ---------------------------------------------------------------------------

_FLOAT_DTYPES = (ttnn.float32, ttnn.bfloat16)
_PARAM_NAMES = ("weight", "bias", "running_mean", "running_var")


def _is_device_tensor(t) -> bool:
    return isinstance(t, ttnn.Tensor) and ttnn.is_tensor_storage_on_device(t)


def _check_contract(x, weight, bias, running_mean, running_var, training, memory_config):
    """ValueError for malformed calls (never NotImplementedError: that means "not supported yet")."""
    if not _is_device_tensor(x):
        raise ValueError(f"{OP}: x must be a ttnn.Tensor on device, got {type(x).__name__}")
    if x.dtype not in _FLOAT_DTYPES:
        raise ValueError(f"{OP}: x dtype must be float32 or bfloat16, got {x.dtype}")
    shape = tuple(int(d) for d in x.shape)
    if len(shape) < 2:
        raise ValueError(f"{OP}: x must have rank >= 2, got shape {shape}")
    if any(d == 0 for d in shape):
        raise ValueError(f"{OP}: x has a zero-size dim, shape {shape}")
    if x.memory_config().is_sharded():
        raise ValueError(f"{OP}: a sharded x is not accepted (interleaved only)")
    if memory_config is not None and memory_config.is_sharded():
        raise ValueError(f"{OP}: a sharded memory_config is not accepted (interleaved only)")
    C = shape[1]

    given = {}
    for name, t in zip(_PARAM_NAMES, (weight, bias, running_mean, running_var)):
        if t is None:
            continue
        if not _is_device_tensor(t):
            raise ValueError(f"{OP}: {name} must be a ttnn.Tensor on device, got {type(t).__name__}")
        if t.layout != ttnn.TILE_LAYOUT:
            raise ValueError(f"{OP}: {name} must be TILE, got {t.layout}")
        if tuple(int(d) for d in t.shape) != (C,):
            raise ValueError(f"{OP}: {name} must have shape ({C},), got {tuple(t.shape)}")
        if t.dtype not in _FLOAT_DTYPES:
            raise ValueError(f"{OP}: {name} dtype must be float32 or bfloat16, got {t.dtype}")
        given[name] = t
    dtypes = {t.dtype for t in given.values()}
    if len(dtypes) > 1:
        raise ValueError(f"{OP}: the parameters must share one dtype, got {sorted(str(d) for d in dtypes)}")
    if dtypes and x.dtype == ttnn.float32 and ttnn.bfloat16 in dtypes:
        raise ValueError(f"{OP}: bfloat16 parameters with a float32 x (torch refuses it)")
    if (running_mean is None) != (running_var is None):
        raise ValueError(f"{OP}: running_mean and running_var must either both be None or neither be None")
    if not training and running_mean is None:
        raise ValueError(f"{OP}: running_mean must be defined in evaluation mode")
    if training:
        numel = 1
        for d in shape:
            numel *= d
        if numel // C < 2:
            raise ValueError(f"{OP}: expected more than 1 value per channel when training, got shape {shape}")
    return given


def _axes(x, weight, bias, running_mean, running_var, training, given):
    if not training:
        mode = "eval"
    else:
        mode = "train" if running_mean is not None else "train_no_stats"
    affine = {
        (True, True): "weight_bias",
        (True, False): "weight",
        (False, True): "bias",
        (False, False): "none",
    }[(weight is not None, bias is not None)]
    param_dtype = next(iter(given.values())).dtype if given else "none"
    axes = {
        "mode": mode,
        "dtype": x.dtype,
        "param_dtype": param_dtype,
        "layout": x.layout,
        "affine": affine,
    }
    inputs = (tuple(int(d) for d in x.shape),)
    for axis_name, tagger in INPUT_TAGGERS.items():
        axes[axis_name] = tagger(inputs, axes)
    return axes


def validate(x, weight, bias, running_mean, running_var, training, momentum, eps, *, memory_config=None):
    given = _check_contract(x, weight, bias, running_mean, running_var, training, memory_config)
    axes = _axes(x, weight, bias, running_mean, running_var, training, given)
    for axis, allowed in SUPPORTED.items():
        if axes[axis] not in allowed:
            raise UnsupportedAxisValue(f"{OP}: {axis}={axes[axis]!r} not in SUPPORTED {allowed}")
    for exc in EXCLUSIONS:
        if all(axes.get(k) == v for k, v in exc.items()):
            raise ExcludedCell(f"{OP}: unsupported combination (refinement candidate): {exc}")
    return axes


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def aten_batch_norm(
    x: ttnn.Tensor,
    weight: ttnn.Tensor | None,
    bias: ttnn.Tensor | None,
    running_mean: ttnn.Tensor | None,
    running_var: ttnn.Tensor | None,
    training: bool,
    momentum: float,
    eps: float,
    *,
    memory_config: ttnn.MemoryConfig = None,
) -> tuple[ttnn.Tensor, ttnn.Tensor, ttnn.Tensor]:
    """ATen native_batch_norm: (out, save_mean, save_invstd); train updates running_mean / running_var in place.
    One device program per call."""
    validate(x, weight, bias, running_mean, running_var, training, momentum, eps, memory_config=memory_config)

    device = x.device()
    out_memory_config = memory_config if memory_config is not None else ttnn.DRAM_MEMORY_CONFIG
    C = int(x.shape[1])
    # allocate_tensor_on_device takes positional args only. Three NEW buffers, never aliasing an input.
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape(list(x.shape)), x.dtype, ttnn.TILE_LAYOUT, device, out_memory_config
    )
    save_mean = ttnn.allocate_tensor_on_device(
        ttnn.Shape([C]), ttnn.float32, ttnn.TILE_LAYOUT, device, out_memory_config
    )
    save_invstd = ttnn.allocate_tensor_on_device(
        ttnn.Shape([C]), ttnn.float32, ttnn.TILE_LAYOUT, device, out_memory_config
    )

    descriptor = create_program_descriptor(
        x,
        weight,
        bias,
        running_mean,
        running_var,
        out,
        save_mean,
        save_invstd,
        float(eps),
        training=bool(training),
        momentum=float(momentum),
    )
    io_tensors = [t for t in (x, weight, bias, running_mean, running_var) if t is not None]
    ttnn.generic_op(io_tensors + [out, save_mean, save_invstd], descriptor)
    return out, save_mean, save_invstd
