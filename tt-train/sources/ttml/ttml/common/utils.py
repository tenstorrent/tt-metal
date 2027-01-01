# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Utility functions for transformer training."""

from __future__ import annotations

import math
import operator
import os
import random
import secrets
from collections.abc import Iterable, Iterator, KeysView, Mapping, Set as AbstractSet
from contextlib import contextmanager
from typing import Any, Literal

import ml_dtypes
import numpy as np
import ttnn
import ttml

BF16_DTYPE = np.dtype(ml_dtypes.bfloat16)
STORED_FLOAT_DTYPES: frozenset[str] = frozenset({"BF16", "F32"})
FLOAT_INPUT_DTYPES: frozenset[np.dtype] = frozenset({BF16_DTYPE, np.dtype(np.float16), np.dtype(np.float32)})
FINITE_RANGE_BLOCK = 2 * 1024 * 1024  # 2M elements (8 MiB float32 temporary)
UINT32_MAX = 2**32 - 1
NON_SEQ_ITERABLES = (str, bytes, bytearray, memoryview, Mapping)


def validate_names(
    values: Any,
    *,
    source: str = "names",
    item_desc: str = "parameter names",
    allow_empty: bool = False,
    deduplicate: bool = False,
    reject_duplicates: bool = False,
    reject_unordered_set: bool = False,
    reject_non_seq: bool = True,
) -> tuple[str, ...]:
    """Validate *values* as an iterable of ``str`` names with configurable set/duplicate/empty guards."""
    blocked = NON_SEQ_ITERABLES if reject_non_seq else (str, bytes, bytearray)
    if isinstance(values, blocked):
        raise TypeError(f"{source} must be an iterable of {item_desc}, not {type(values).__name__}")
    if not isinstance(values, Iterable):
        raise TypeError(f"{source} must be an iterable of {item_desc}, got {type(values).__name__}")
    if reject_unordered_set and isinstance(values, AbstractSet) and not isinstance(values, KeysView):
        raise TypeError(f"{source} requires an ordered iterable, not an unordered set")
    out: list[str] = []
    seen: set[str] = set()
    for item in values:
        if not isinstance(item, str):
            raise TypeError(f"{source} elements must be str, not {type(item).__name__}")
        if not allow_empty and not item:
            raise ValueError(f"{source} elements must be non-empty strings")
        if reject_duplicates or deduplicate:
            if item in seen:
                if reject_duplicates:
                    raise ValueError(f"{source} contains duplicate name {item!r}")
                continue
            seen.add(item)
        out.append(item)
    return tuple(out)


def classify_canonical_shape(
    shape: tuple[int, ...],
    canonical_shape: tuple[int, ...],
    *,
    allow_row_padding: bool = False,
) -> Literal["exact", "pad_rows", "mismatch"]:
    """Classify whether *shape* reshapes directly into *canonical_shape* (``"exact"``), needs trailing 2-D row
    zero-padding (``"pad_rows"``), or is incompatible (``"mismatch"``).

    Supports omitted leading size-1 dims, 3-D stacked ``(D, rows, cols)`` arrays matching ``(D, 1, ..., rows, cols)``,
    and optional 2-D row padding (``0 < shape[-2] < canonical_shape[-2]`` with matching column count and leading 1s).
    """
    ndim = len(shape)
    if ndim <= len(canonical_shape) and (1,) * (len(canonical_shape) - ndim) + shape == canonical_shape:
        return "exact"
    if (
        ndim == 3
        and len(canonical_shape) >= 3
        and shape[0] == canonical_shape[0]
        and all(d == 1 for d in canonical_shape[1:-2])
        and shape[1:] == canonical_shape[-2:]
    ):
        return "exact"
    if allow_row_padding and len(canonical_shape) >= 2 and all(d == 1 for d in canonical_shape[:-2]):
        if 2 <= ndim <= len(canonical_shape) and all(d == 1 for d in shape[:-2]):
            if 0 < shape[-2] < canonical_shape[-2] and shape[-1] == canonical_shape[-1]:
                return "pad_rows"
    return "mismatch"


def native_dtype(dt: np.dtype) -> np.dtype:
    """Return *dt* in native byteorder (unchanged when already native or byteorder-independent)."""
    return dt if dt.byteorder in ("=", "|") else dt.newbyteorder("=")


def _iter_bounded_chunks_validated(arr: np.ndarray, block_elems: int) -> Iterator[np.ndarray]:
    if arr.size <= block_elems:
        yield arr
        return
    for axis, dim in enumerate(arr.shape):
        if dim <= 1:
            continue
        stride_elems = arr.size // dim
        prefix = (slice(None),) * axis
        if stride_elems <= block_elems:
            step = max(1, block_elems // stride_elems)
            for s in range(0, dim, step):
                yield arr[prefix + (slice(s, s + step),)]
            return
        for idx in range(dim):
            yield from _iter_bounded_chunks_validated(arr[prefix + (slice(idx, idx + 1),)], block_elems)
        return


def iter_bounded_chunks(arr: np.ndarray, block_elems: int) -> Iterator[np.ndarray]:
    """Yield C-order slices of *arr* each bounded to ~*block_elems* elements.

    Slices along the first axis with extent > 1 (recursing inward if one slice still exceeds *block_elems*) so
    non-contiguous 4-D ``(1, 1, R, C)`` tensors and strided views stay within the block memory budget.
    """
    validated = validate_int_arg(block_elems, "block_elems")
    if validated <= 0:
        raise ValueError(f"block_elems must be positive, got {validated}")
    return _iter_bounded_chunks_validated(arr, validated)


def finite_range(
    arr: np.ndarray,
    *,
    widen_f32: bool = False,
    block_elems: int | None = None,
) -> tuple[Any, Any]:
    """Compute ``(min, max)`` of the finite elements of a non-empty float array in bounded blocks to cap temporary
    memory.

    *widen_f32* casts each block to ``float32`` before reducing (exact and ~25x faster than unvectorised NumPy
    reductions on ``ml_dtypes.bfloat16``). Skips non-finite elements and returns ``(None, None)`` if none are finite.
    """
    step = FINITE_RANGE_BLOCK if block_elems is None else validate_int_arg(block_elems, "block_elems")
    if step <= 0:
        raise ValueError(f"block_elems must be positive, got {step}")
    lo = hi = None
    if arr.flags.c_contiguous or arr.flags.f_contiguous:
        flat = arr.ravel(order="K")
        blocks: Iterator[np.ndarray] = (flat[s : s + step] for s in range(0, arr.size, step))
    else:
        blocks = (np.ascontiguousarray(chunk) for chunk in _iter_bounded_chunks_validated(arr, step))
    for raw_blk in blocks:
        blk = raw_blk.astype(np.float32) if widen_f32 else raw_blk
        with np.errstate(invalid="ignore"):
            blo, bhi = blk.min(), blk.max()
        if not (np.isfinite(blo) and np.isfinite(bhi)):
            finite = blk[np.isfinite(blk)]
            if finite.size == 0:
                continue
            blo, bhi = finite.min(), finite.max()
        if lo is None or blo < lo:
            lo = blo
        if hi is None or bhi > hi:
            hi = bhi
    return lo, hi


def range_fits_dtype(lo: Any, hi: Any, target: np.dtype) -> bool:
    """True when finite bounds *lo* and *hi* remain finite after casting to *target*."""
    with np.errstate(over="ignore", invalid="ignore"):
        return bool(np.isfinite(np.asarray(lo).astype(target)) and np.isfinite(np.asarray(hi).astype(target)))


def has_rope_scaling(rs: Any) -> bool:
    """True when a RoPE scaling config object enables Llama-3 frequency scaling."""
    return rs is not None and rs.scaling_factor != 0.0 and rs.original_context_length != 0


def set_seed(seed: int = 42):
    """Set random seed for reproducibility.

    Args:
        seed: Random seed value
    """
    random.seed(seed)
    np.random.seed(seed)
    ttml.manual_seed(seed)


def build_mesh(device_config) -> "ttml.Mesh":
    """Construct a named mesh from ``device_config``; axis names follow the C++ ``(dp -> fsdp -> cp -> tp)`` order.

    First enabled name claims axis 0, the next claims axis 1, etc. -- matching PyTorch FSDP2's HSDP
    convention (replicate/``dp`` outermost, shard/``fsdp`` inner) so ``ttml.fsdp.fully_shard`` and
    ``ttml.sync_gradients`` bind to the same physical axes the C++ trainer would. A line mesh
    (<=1 dim > 1) needs exactly one of enable_ddp/enable_fsdp/enable_cp/enable_tp. HSDP+TP (a full 3D mesh)
    is not supported by the dataloader batch sharding in the training scripts.

    ``device_config`` is a :class:`ttml.common.config.DeviceConfig` (accessed by duck typing -- it
    is not imported here to avoid a circular import, since ``config`` imports from this module).
    """
    shape = tuple(int(s) for s in device_config.mesh_shape)
    n = len(shape)
    nontrivial = [i for i, s in enumerate(shape) if s > 1]
    is_line = len(nontrivial) <= 1

    # Ordered (dp -> fsdp -> cp -> tp): maps mesh axis index -> parallelism name.
    enabled_names: list[str] = []
    if device_config.enable_ddp:
        enabled_names.append("dp")
    if device_config.enable_fsdp:
        enabled_names.append("fsdp")
    if device_config.enable_cp:
        enabled_names.append("cp")
    if device_config.enable_tp:
        enabled_names.append("tp")

    # ttml.Mesh requires a name per axis; "_i" is a placeholder for unassigned axes.
    axis_names = [f"_{i}" for i in range(n)]
    if not enabled_names:
        return ttml.Mesh(shape, tuple(axis_names))

    if is_line:
        if len(enabled_names) != 1:
            raise ValueError(
                f"Line mesh {shape} requires exactly one of enable_ddp / enable_fsdp / enable_cp / enable_tp; "
                f"got enabled={enabled_names}"
            )
        active = nontrivial[0] if nontrivial else 0
        axis_names[active] = enabled_names[0]
    else:
        if len(enabled_names) != n:
            raise ValueError(
                f"Mesh {shape} requires {n} parallelisms enabled "
                f"(any subset of enable_ddp / enable_fsdp / enable_cp / enable_tp); got enabled={enabled_names}"
            )
        for i, name in enumerate(enabled_names):
            axis_names[i] = name
    return ttml.Mesh(shape, tuple(axis_names))


def get_tt_metal_runtime_root() -> str:
    """Return TT-Metal runtime root from the environment.

    Returns:
        Value of TT_METAL_RUNTIME_ROOT.

    Raises:
        RuntimeError: If TT_METAL_RUNTIME_ROOT is not set.
    """
    runtime_root = os.environ.get("TT_METAL_RUNTIME_ROOT")
    if runtime_root:
        return runtime_root
    raise RuntimeError(
        "TT_METAL_RUNTIME_ROOT is not set. Please export TT_METAL_RUNTIME_ROOT "
        "to the tt-metal repository root before running training utilities."
    )


def tt_metal_version() -> str:
    """Return the installed ``ttnn`` package version (``X.Y.Z.devN`` on clean builds, with ``+g<hash>`` on dirty
    trees), or ``"unknown"`` when package metadata is unavailable."""
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version("ttnn")
    except PackageNotFoundError:
        return "unknown"


def round_up_to_tile(value: int, tile: int = 32) -> int:
    """Round up value to nearest multiple of tile size.

    Args:
        value: Value to round up
        tile: Tile size (default: 32)

    Returns:
        Value rounded up to nearest tile multiple
    """
    return ((int(value) + int(tile) - 1) // int(tile)) * int(tile)


def resolve_padded_load_shape(src_shape, target_shape, expected_shape=None, *, name: str = "") -> tuple:
    """Validate a weight being loaded and return the (tile-padded) shape to pad UP to.

    Shared by every HF -> ttml weight loader so the "how do checkpoint dims map
    onto a param's tile-padded shape" policy lives in one place.

    Args:
        src_shape:      shape of the source tensor (after any layout transform).
        target_shape:   the destination param's physical, tile-padded dims to pad
                        up to. The caller is responsible for reconstructing the
                        GLOBAL shape for sharded params (e.g. ``dim *= tp_size``)
                        so this is always a global-vs-global comparison.
        expected_shape: the config-implied LOGICAL (un-tile-padded) shape, when
                        known. Comparing against this -- not the tile-padded
                        ``target_shape`` -- is the only way to catch a checkpoint
                        whose dim (e.g. vocab_size) diverges from the config by
                        LESS than a tile (both round to the same tile).

    Returns ``target_shape`` (as an int tuple) when the load is legitimate; the
    caller then zero-pads the source up to it.

    Raises ``RuntimeError`` on: divergence from ``expected_shape``, a transposed
    layout, a target smaller than the source (would crop), or -- when no
    ``expected_shape`` is given -- a source that is not an exact tile-alignment of
    the target. Never crops. When it must tile-pad without an ``expected_shape``
    to verify against, it prints a warning (that padding is unverified).
    """
    src = tuple(int(x) for x in src_shape)
    tgt = tuple(int(x) for x in target_shape)
    if len(src) != len(tgt):
        raise RuntimeError(f"{name}: source rank {len(src)} does not match target rank {len(tgt)}.")

    if expected_shape is not None:
        exp = tuple(int(x) for x in expected_shape)
        if src != exp:
            raise RuntimeError(
                f"{name}: checkpoint shape {src} does not match the config-implied shape {exp}; "
                f"the checkpoint diverges from the model config."
            )
        if any(t < s for t, s in zip(tgt, src)):
            raise RuntimeError(
                f"{name}: parameter shape {tgt} is smaller than the config-implied shape {src}; cannot fit."
            )
        return tgt

    # No config-derived shape to validate against: permit ONLY tile-alignment
    # padding (target == source rounded up to the tile on every dim).
    if src == tgt:
        return tgt
    if all(t == round_up_to_tile(s) for t, s in zip(tgt, src)):
        print(
            f"  Warning: tile-padding {name} from {src} to {tgt} without a config-derived shape to "
            f"verify against; confirm this is only tile alignment."
        )
        return tgt
    raise RuntimeError(
        f"Unexpected shape for {name}: got {src}, expected {tgt} or its pre-tile-padding source. "
        f"Check that the model config matches the checkpoint."
    )


def validate_int_arg(value, name: str) -> int:
    """Validate that *value* is an exact integer (rejecting ``bool``, ``np.bool_``, and ``float``)."""
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be int, not bool")
    try:
        return operator.index(value)
    except TypeError:
        raise TypeError(f"{name} must be int, got {type(value).__name__}") from None


def validate_positive_int(value: Any, *, what: str) -> int:
    """Validate that *value* is a positive integer (rejecting ``bool``, ``np.bool_``, and ``float``)."""
    num = validate_int_arg(value, what)
    if num <= 0:
        raise ValueError(f"{what} must be positive, got {num}")
    return num


def is_positive_finite(value: object) -> bool:
    """Return True iff *value* is a finite positive real scalar (excluding ``bool`` / ``np.bool_``)."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating, ml_dtypes.bfloat16)
    ):
        return False
    try:
        fval = float(value)
    except OverflowError:
        return False
    return math.isfinite(fval) and fval > 0


def validate_finite_float(value: Any, *, name: str) -> float:
    """Validate that *value* is a finite real scalar (rejecting ``bool`` / ``np.bool_``) and return Python ``float``."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating, ml_dtypes.bfloat16)
    ):
        raise TypeError(f"{name} must be a finite real number, got {type(value).__name__}")
    try:
        result = float(value)
    except OverflowError:
        raise ValueError(f"{name} must be finite, got {value!r}") from None
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return result


def validate_lora_dropout_and_rslora(lora_dropout: Any, use_rslora: Any, *, prefix: str = "") -> float:
    """Validate LoRA ``lora_dropout`` (finite float in ``[0, 1)``) and ``use_rslora`` (``bool``)."""
    if not isinstance(use_rslora, bool):
        raise TypeError(f"{prefix}use_rslora must be bool, got {type(use_rslora).__name__}")
    dropout = validate_finite_float(lora_dropout, name=f"{prefix}lora_dropout")
    if not 0.0 <= dropout < 1.0:
        raise ValueError(f"{prefix}lora_dropout must be in [0, 1), got {dropout!r}")
    return dropout


def validate_non_empty_str(value: Any, *, name: str) -> str:
    """Validate that *value* is a non-empty, non-whitespace ``str``."""
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a str, got {type(value).__name__}")
    if not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


def resolve_str_path(value: Any, name: str = "path") -> str:
    """Return ``os.fspath(value)`` as a ``str``, rejecting ``bytes`` and ``os.PathLike[bytes]``."""
    resolved = os.fspath(value)
    if not isinstance(resolved, str):
        raise TypeError(f"{name} must be str or os.PathLike[str], got {type(resolved).__name__}")
    return resolved


def validate_rope_shape(
    shape: tuple[int, ...],
    num_heads: int,
    rotary_dim: int | None = None,
    *,
    error_cls: type[Exception] = ValueError,
    prefix: str = "",
    heads_name: str = "num_heads",
    max_ndim: int | None = None,
) -> tuple[int, int, int | None]:
    """Validate RoPE tensor *shape* against *num_heads* and optional *rotary_dim*, returning ``(heads, per_head, rdim)``."""
    if len(shape) < 1 or (max_ndim is not None and len(shape) > max_ndim):
        if max_ndim == 1:
            raise error_cls(f"{prefix}applies to 1-D tensors, got shape {shape}")
        if max_ndim == 2:
            raise error_cls(f"{prefix}applies to 1-D or 2-D tensors, got shape {shape}")
        if max_ndim is not None:
            raise error_cls(f"{prefix}applies to 1-D..{max_ndim}-D tensors, got shape {shape}")
        raise error_cls(f"{prefix}expected at least a 1-D array, got shape {shape}")
    heads = validate_int_arg(num_heads, heads_name)
    if heads <= 0:
        raise error_cls(f"{prefix}{heads_name} must be positive, got {heads}")
    rows = shape[0]
    if rows % heads != 0:
        raise error_cls(f"{prefix}rows {rows} not divisible by {heads_name} {heads}")
    per_head = rows // heads
    rdim: int | None = None
    if rotary_dim is not None:
        rdim = validate_int_arg(rotary_dim, "rotary_dim")
        if rdim <= 0 or rdim % 2 != 0:
            raise error_cls(f"{prefix}rotary_dim {rdim} must be positive and even")
        if rdim > per_head:
            raise error_cls(f"{prefix}rotary_dim {rdim} exceeds rows per head {per_head}")
    elif per_head % 2 != 0:
        raise error_cls(f"{prefix}rows per head {per_head} must be even")
    return heads, per_head, rdim


def _apply_rotary_slice(w: np.ndarray, n_heads: int, rotary_dim: int | None, *, to_interleaved: bool) -> np.ndarray:
    """Reorder axis 0 between HF's ``[first_half, second_half]`` and TTML's interleaved RoPE pairs."""
    if not isinstance(w, np.ndarray):
        raise TypeError(f"expected np.ndarray, got {type(w).__name__}")
    heads_n, per_head, rdim = validate_rope_shape(
        w.shape, n_heads, rotary_dim, error_cls=RuntimeError, heads_name="n_heads"
    )
    if rdim is not None and rdim < per_head:
        half = rdim // 2
        tail = w.shape[1:]
        heads = w.reshape(heads_n, per_head, *tail)
        out = np.empty(heads.shape, dtype=w.dtype)
        if to_interleaved:
            out[:, 0:rdim:2] = heads[:, :half]
            out[:, 1:rdim:2] = heads[:, half:rdim]
        else:
            out[:, :half] = heads[:, 0:rdim:2]
            out[:, half:rdim] = heads[:, 1:rdim:2]
        out[:, rdim:] = heads[:, rdim:]
        out.shape = w.shape
        return out
    shape_2d = (
        (heads_n, 2, per_head // 2, *w.shape[1:]) if to_interleaved else (heads_n, per_head // 2, 2, *w.shape[1:])
    )
    out = np.ascontiguousarray(w.reshape(shape_2d).swapaxes(1, 2))
    if np.shares_memory(out, w):
        out = out.copy()
    out.shape = w.shape
    return out


def unpermute_proj_rows(w: np.ndarray, n_heads: int, rotary_dim: int | None = None) -> np.ndarray:
    """Reorder axis 0 from HF's per-head ``[first_half, second_half]`` to the interleaved pairs TTML's
    RoPE expects: ``[0, half, 1, half + 1, ...]``. Other axes are unchanged.

    With ``rotary_dim``, only the first ``rotary_dim`` rows of each head are reordered (``half = rotary_dim // 2``)
    and the other rows keep their place, for models whose RoPE turns only part of each head."""
    return _apply_rotary_slice(w, n_heads, rotary_dim, to_interleaved=True)


def permute_proj_rows(w: np.ndarray, n_heads: int, rotary_dim: int | None = None) -> np.ndarray:
    """Reorder axis 0 from TTML's interleaved RoPE pairs back to HF's per-head ``[first_half, second_half]``:
    the inverse of :func:`unpermute_proj_rows`. Other axes are unchanged."""
    return _apply_rotary_slice(w, n_heads, rotary_dim, to_interleaved=False)


def initialize_device(yaml_config: dict):
    """Initialize device mesh from configuration.

    Args:
        yaml_config: Dictionary containing device configuration
    """
    from ttml.common.config import DeviceConfig

    device_config = DeviceConfig(yaml_config)
    if device_config.total_devices() > 1:
        ttml.core.distributed.enable_fabric(device_config.total_devices())
    ttml.autograd.AutoContext.get_instance().open_device(device_config.mesh_shape, device_config.device_ids)


_PRECISION_DTYPE_NAMES = {ttnn.DataType.BFLOAT16: "bfloat16", ttnn.DataType.FLOAT32: "float32"}


def _precision_block_as_yaml(precision):
    """``precision`` with each ``ttnn.DataType`` value written as its YAML name, so ``ttnn.DataType.FLOAT32`` and
    ``"float32"`` mean the same. ``None`` is no block. A block that is not a mapping, or a value that is neither a
    string, ``None`` nor a bf16/fp32 ``ttnn.DataType``, raises ``TypeError``: converted to YAML it could read as
    unset."""
    if precision is None:
        return None
    if not isinstance(precision, Mapping):
        raise TypeError(
            f'precision must be a dict such as {{"master_dtype": "float32"}} or None, got '
            f"{type(precision).__name__} {precision!r}"
        )
    converted = {}
    for key, value in precision.items():
        if isinstance(value, ttnn.DataType):
            if value not in _PRECISION_DTYPE_NAMES:
                raise TypeError(f"precision.{key} must be BFLOAT16 or FLOAT32, got {value}")
            value = _PRECISION_DTYPE_NAMES[value]
        elif value is not None and not isinstance(value, str):
            raise TypeError(
                f'precision.{key} must be "bfloat16", "float32" or a ttnn.DataType, got {type(value).__name__} {value!r}'
            )
        converted[key] = value
    return converted


def validate_precision(precision: dict | None) -> None:
    """Check the YAML's ``training_config.precision`` block, given as a dict, without applying it: the errors
    ``apply_precision`` would raise, with no model and no device needed. ``None`` means no block."""
    ttml.core.validate_precision_config({"precision": _precision_block_as_yaml(precision)})


def apply_precision(model, precision: dict | None) -> None:
    """Apply the YAML's ``training_config.precision`` block, given as a dict, to *model*'s parameters with
    ``ttml.core.apply_precision_config``, as ``create_optimizer`` does with the whole config. ``None`` means no block:
    the parameters keep their dtype and no reduce dtype is stored, so a value stored earlier in the process is cleared.
    Values are ``"bfloat16"``/``"float32"`` or the matching ``ttnn.DataType``. Call it once per run, after the model is
    built and before weights load and the optimizer is created (see ``docs/MIXED_PRECISION.md``)."""
    ttml.core.apply_precision_config({"precision": _precision_block_as_yaml(precision)}, model.parameters())


def create_optimizer(model, yaml_config: dict):
    """Create an optimizer from the optimizer config YAML.

    Accepts either a top-level YAML config dict (with training_config.optimizer)
    or the optimizer dict directly (detected by the presence of a "type" key).
    Passes the dict straight to the C++ optimizer factory. With a top-level
    config, training_config.precision is applied first: master_dtype stores the
    model's trainable parameters in that dtype, so the optimizer state follows
    it, and reduce_dtype (none when unset) becomes the dtype the gradient syncs
    sum in when a call passes none (ttml.sync_gradients, the FSDP backward hook,
    C++ synchronize_gradients). An optimizer dict alone applies neither.

    Args:
        model: Model to optimize
        yaml_config: Top-level YAML config dict or optimizer dict

    Returns:
        Optimizer instance
    """
    if "type" in yaml_config:
        optimizer_cfg = yaml_config
    else:
        tc = yaml_config.get("training_config", {})
        optimizer_cfg = tc.get("optimizer")
        if optimizer_cfg is None:
            raise ValueError("training_config must contain an 'optimizer' section")
        params = model.parameters()
        ttml.core.apply_precision_config({**tc, "precision": _precision_block_as_yaml(tc.get("precision"))}, params)
        return ttml.optimizers.create_optimizer(optimizer_cfg, params)
    return ttml.optimizers.create_optimizer(optimizer_cfg, model.parameters())


def get_loss_over_devices(loss):
    """Aggregate loss over all devices and return mean."""
    device = ttml.autograd.AutoContext.get_instance().get_device()
    composer = ttml.core.distributed.concat_mesh_to_tensor_composer(device, 0)
    loss_numpy = loss.to_numpy(ttnn.DataType.FLOAT32, composer=composer)
    return loss_numpy.mean()


def build_logits_mask(
    vocab_size: int, padded_vocab_size: int, dtype: ttnn.DataType = ttnn.DataType.BFLOAT16
) -> ttml.autograd.Tensor:
    """Subtractive vocab-padding mask ``[1, 1, 1, padded_vocab_size]``: 0 = real token, 1e4 = padding.

    ``dtype`` should match the LOGITS dtype the mask will be subtracted from: the fused sampler stages
    mask tiles into a circular buffer whose data format is derived from the logits, so a mismatched
    mask is typecast on EVERY sample call -- one extra op per generated token. Pass the dtype of the
    actual logits (``logits.get_value().dtype`` after the first forward pass) instead of assuming bfloat16.
    """
    logits_mask = np.zeros((1, 1, 1, padded_vocab_size), dtype=np.float32)
    logits_mask[:, :, :, vocab_size:] = 1e4
    return ttml.autograd.Tensor.from_numpy(logits_mask, ttnn.Layout.TILE, dtype)


def build_causal_mask(T: int, device: bool = False):
    """Square causal attention mask ``[1, 1, T, T]`` (1 = attend).

    By default returns a host numpy array. With ``device=True`` the mask is
    uploaded as a replicated TILE bf16 ttml tensor (no mesh mapper).
    """
    m = np.tril(np.ones((1, 1, T, T), dtype=np.float32))
    if not device:
        return m
    return ttml.autograd.Tensor.from_numpy(m, ttnn.Layout.TILE, ttnn.DataType.BFLOAT16)


def scaled_dot_product_attention_auto(query, key, value, mask=None):
    """Fused SDPA when q_seq == k_seq and the mask is None or [1, 1, q_seq, q_seq], composite otherwise."""
    # TODO: #39558
    q_seq = query.shape()[2]
    fused = q_seq == key.shape()[2] and (mask is None or list(mask.shape()) == [1, 1, q_seq, q_seq])
    sdpa = (
        ttml.ops.attention.scaled_dot_product_attention
        if fused
        else ttml.ops.attention.scaled_dot_product_attention_composite
    )
    return sdpa(query, key, value, mask)


def build_rope_params_from_config(config, head_dim: int) -> "ttml.ops.rope.RotaryEmbeddingParams":
    """RoPE tables for a model config: ``max_position_embeddings`` positions at ``rope_theta``, with the config's
    ``rope_scaling`` and ``rotary_dim`` (the number of leading channels of each head that rotate) where it has them."""
    scaling = ttml.ops.rope.RopeScalingParams()
    rs = getattr(config, "rope_scaling", None)
    if has_rope_scaling(rs):
        scaling.scaling_factor = rs.scaling_factor
        scaling.high_freq_factor = rs.high_freq_factor
        scaling.low_freq_factor = rs.low_freq_factor
        scaling.original_context_length = rs.original_context_length
    return ttml.ops.rope.build_rope_params(
        config.max_position_embeddings,
        head_dim,
        config.rope_theta,
        scaling,
        rotary_dim=getattr(config, "rotary_dim", None),
    )


def deallocate_tensors(tensors) -> None:
    if tensors is None:
        return
    if not isinstance(tensors, (list, tuple)):
        tensors = [tensors]
    for t in tensors:
        if t is None:
            continue
        if isinstance(t, ttml.autograd.Tensor):
            ttnn.deallocate(t.get_value(), force=True)
        elif isinstance(t, ttnn.Tensor):
            ttnn.deallocate(t, force=True)


def resolve_pad_token_id(tokenizer) -> int:
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    if pad is None:
        raise ValueError("tokenizer has neither pad_token_id nor eos_token_id")
    return int(pad)


def resolve_stop_token_ids(tokenizer) -> set:
    """Union of the tokenizer's EOS/PAD ids plus any chat-template stop
    tokens present in the vocab (across llama-3 and qwen3 templates).
    """
    stop_ids: set = set()
    if tokenizer.eos_token_id is not None:
        stop_ids.add(int(tokenizer.eos_token_id))
    if tokenizer.pad_token_id is not None:
        stop_ids.add(int(tokenizer.pad_token_id))
    for tok in ("<|eot_id|>", "<|end_of_text|>", "<|eom_id|>", "<|im_end|>", "<|endoftext|>"):
        tid = tokenizer.convert_tokens_to_ids(tok)
        if tid is not None and tid >= 0 and tid != tokenizer.unk_token_id:
            stop_ids.add(int(tid))
    return stop_ids


def repeat_interleave(items, n: int) -> list:
    """Repeat each item ``n`` times in place: ``[a, b]`` -> ``[a, a, b, b]``."""
    return [item for item in items for _ in range(n)]


def summary(model) -> None:
    """Print a torchsummary-style overview of model parameters.

    Parameters are grouped: trainable first, then non-trainable.
    """
    params = model.parameters()

    trainable = []
    frozen = []
    for name, tensor in sorted(params.items()):
        shape = tuple(tensor.shape())
        n = 1
        for d in shape:
            n *= d
        entry = (name, shape, n, tensor.get_requires_grad())
        if entry[3]:
            trainable.append(entry)
        else:
            frozen.append(entry)

    entries = trainable + frozen

    col_name = "Parameter"
    col_shape = "Shape"
    col_nparams = "# Params"
    col_train = "Trainable"

    name_w = max(len(col_name), *(len(e[0]) for e in entries)) if entries else len(col_name)
    shape_w = max(len(col_shape), *(len(str(e[1])) for e in entries)) if entries else len(col_shape)
    nparams_w = max(len(col_nparams), *(len(f"{e[2]:,}") for e in entries)) if entries else len(col_nparams)
    train_w = len(col_train)

    total_w = name_w + shape_w + nparams_w + train_w + 9  # 3 separators + padding

    sep = "=" * total_w
    thin_sep = "-" * total_w

    header = f" {col_name:<{name_w}} | {col_shape:<{shape_w}} " f"| {col_nparams:>{nparams_w}} | {col_train}"

    lines = [sep, header, sep]

    prev_trainable = None
    for name, shape, n, is_train in entries:
        if prev_trainable is not None and prev_trainable != is_train:
            lines.append(thin_sep)
        prev_trainable = is_train
        mark = "Yes" if is_train else "No"
        lines.append(f" {name:<{name_w}} | {str(shape):<{shape_w}} " f"| {n:>{nparams_w},} | {mark}")

    total = sum(e[2] for e in entries)
    total_train = sum(e[2] for e in trainable)
    total_frozen = total - total_train

    lines.append(sep)
    lines.append(f"Total params:          {total:,}")
    lines.append(f"Trainable params:      {total_train:,}")
    lines.append(f"Non-trainable params:  {total_frozen:,}")
    lines.append(thin_sep)

    print("\n".join(lines))


class no_grad:
    """Context manager and decorator to disable gradient computation.

    Usage as context manager:
        with no_grad():
            # code here runs without gradients

    Usage as decorator:
        @no_grad()
        def my_function():
            # function runs without gradients
    """

    def __init__(self):
        self._ctx = None
        self._prev = None

    def __enter__(self):
        self._ctx = ttml.autograd.AutoContext.get_instance()
        self._prev = self._ctx.get_gradient_mode() if hasattr(self._ctx, "get_gradient_mode") else None
        self._ctx.set_gradient_mode(ttml.autograd.GradMode.DISABLED)
        return self

    def __exit__(self, exc_type, exc, tb):
        if self._prev is not None:
            self._ctx.set_gradient_mode(self._prev)
        else:
            self._ctx.set_gradient_mode(ttml.autograd.GradMode.ENABLED)
        return False

    def __call__(self, func):
        """Allow using as a decorator."""

        def wrapper(*args, **kwargs):
            with self:
                return func(*args, **kwargs)

        return wrapper


@contextmanager
def run_mode(module, mode: "ttml.modules.RunMode"):
    """Temporarily set ``module`` (and all its submodules) to ``mode``, restoring each one's previous mode on exit.

    Usage:
        with run_mode(model, RunMode.EVAL), no_grad():
            # dropout off, no graph building; previous mode restored afterwards
    """
    prev = [(m, m.get_run_mode()) for m in module.modules()]
    module.set_run_mode(mode)
    try:
        yield module
    finally:
        # modules() yields parents first, so each child's restore overrides its parent's recursive one.
        for m, m_mode in prev:
            m.set_run_mode(m_mode)


def atomic_write_text(path: str | os.PathLike[str], text: str) -> None:
    """Atomically write *text* to *path* via a unique sibling temp file, fsyncing both file and parent directory."""
    target = os.fspath(path)
    parent = os.path.dirname(target) or "."
    tmp_path = os.path.join(parent, f".{os.path.basename(target)}.{secrets.token_hex(6)}.tmp")
    fd = os.open(tmp_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target)
    except BaseException:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise
    try:
        dir_fd = os.open(parent, os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    except OSError:
        pass
