# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""gen_dit_minimal_matmul_addcmul_fused: out = residual + scalar * (A @ B + bias) * gate as ONE fused device program
(one ttnn.generic_op dispatch).

The public signature is stock `ttnn.experimental.dit_minimal_matmul_addcmul_fused`'s:
    (matmul_input_tensor, matmul_weight_tensor, scalar, addcmul_input_tensor1, addcmul_input_tensor2,
     bias_tensor=None, *, config, memory_config, dtype, compute_kernel_config)

Registry model (see eval/op_template.py): INPUT_TAGGERS, SUPPORTED, EXCLUSIONS and validate() are declared
inline; the public entry point runs the contract checks (ValueError; RuntimeError for a per-batch gate, as stock), then validate() (NotImplementedError
subclasses), then allocates the output and dispatches the program descriptor (op_design.md, Validation order).

The op picks its own work split, blocking and data movement from the shapes, dtypes, placements and device grid
(regimes R1 / R1a / R1b / R1b-bank / R1e / R1g, op_design.md Blocking Model). `config` is never read.
"""

from __future__ import annotations

import struct

import ttnn

from ttnn.operations._op_contract import ExcludedCell, UnsupportedAxisValue

from .gen_dit_minimal_matmul_addcmul_fused_program_descriptor import TILE, create_program_descriptor

OP = "gen_dit_minimal_matmul_addcmul_fused"
_ML = ttnn.TensorMemoryLayout
_INPUT_DTYPES = (ttnn.bfloat16, ttnn.bfloat8_b, ttnn.bfloat4_b, ttnn.float32)
# Output dtypes with a TILE format the packer converts to from DEST (integers raw, as stock).
_OUTPUT_DTYPES = (
    ttnn.bfloat16,
    ttnn.bfloat8_b,
    ttnn.bfloat4_b,
    ttnn.float32,
    ttnn.int32,
    ttnn.uint32,
    ttnn.uint16,
    ttnn.uint8,
    ttnn.int8,
)


def _prod(xs):
    p = 1
    for x in xs:
        p *= int(x)
    return p


# ---------------------------------------------------------------------------
# Default compute config (single factory; the golden axis tagger reads it too)
# ---------------------------------------------------------------------------


def default_compute_kernel_config() -> ttnn.ComputeConfigDescriptor:
    """Stock dit_minimal_matmul_addcmul_fused's default: HiFi2, fp32_dest_acc_en=True, math_approx_mode=False."""
    return ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi2,
        fp32_dest_acc_en=True,
        math_approx_mode=False,
    )


# ---------------------------------------------------------------------------
# 1. INPUT_TAGGERS -- inputs = (A_shape, B_shape, gate_shape), the logical shapes
# ---------------------------------------------------------------------------


def tag_gate(inputs, axes):
    """'broadcast' for a gate of rank 1, or whose dim -2 is 1 with every dim before it 1; 'per_batch' when dim -2 is 1
    but a leading dim is > 1 (INVALID); else 'full'."""
    g = list(inputs[2])
    if len(g) < 2 or g[-2] == 1:
        return "broadcast" if all(d == 1 for d in g[:-2]) else "per_batch"
    return "full"


def tag_alignment(inputs, axes):
    """'tile_aligned' when K, N, M are all multiples of 32; else the first non-aligned in K, N, M."""
    a_shape, b_shape = inputs[0], inputs[1]
    if a_shape[-1] % TILE:
        return "k_non_aligned"
    if b_shape[-1] % TILE:
        return "n_non_aligned"
    if a_shape[-2] % TILE:
        return "m_non_aligned"
    return "tile_aligned"


def tag_a_batch(inputs, axes):
    """'folded' when A has a leading dim > 1 (folded into the rows), else 'single'."""
    return "folded" if any(d > 1 for d in list(inputs[0])[:-2]) else "single"


INPUT_TAGGERS = {
    "gate": tag_gate,
    "alignment": tag_alignment,
    "a_batch": tag_a_batch,
}


# ---------------------------------------------------------------------------
# 2. SUPPORTED  (every axis of feature_spec TARGET)
# ---------------------------------------------------------------------------

SUPPORTED = {
    # Every A / B dtype: cb_act_tiles takes A's format, cb_weight_tiles (and cb_residual_tiles: the residual is in B's
    # dtype by contract) B's; the L1 solve prices each operand's tile bytes.
    "dtype": [ttnn.bfloat16, ttnn.bfloat8_b, ttnn.bfloat4_b, ttnn.float32],
    "weight_dtype": [ttnn.bfloat16, ttnn.bfloat8_b, ttnn.bfloat4_b, ttnn.float32],
    # Every gate dtype: cb_gate_row / cb_gate_tiles take the gate's own format. A float32 gate under fp32 DEST is
    # multiplied at fp32: unpacked straight to DEST (UnpackToDestFp32), the broadcast row materialized as a replicated
    # tile by the reader (Refinement 1). Under 16-bit DEST (and for the other dtypes) the srcA / srcB path is exact.
    "gate_dtype": [ttnn.bfloat16, ttnn.bfloat8_b, ttnn.bfloat4_b, ttnn.float32],
    "layout": [ttnn.TILE_LAYOUT],
    # 16-bit DEST: cb_partials in Float16_b, dest_limit 8, block_k <= DEST16_BLOCK_K_MAX, Addcmul<Float16_b>.
    "fp32_dest_acc_en": [True, False],
    # bias: FPU row-broadcast add inside the epilogue chain (Realization #5).
    "bias": ["none", "bias"],
    # The residual and the gate interleaved (DRAM or L1) or sharded in L1 (height / width / block): read through
    # TensorAccessor by folded tile row (trow * n_tiles + col), so a sharded page resolves to its owning core -- a
    # cross-core gather, since the op picks its own split independently of the caller's shard grid (Refinement 2).
    "addcmul_memory": ["interleaved", "sharded"],
    # broadcast: one gate row in cb_gate_row (UnaryBcast<Row>); full: the gate streamed with the residual.
    "gate": ["broadcast", "full"],
    # ceil per image along M, ceil(K/32) / ceil(N/32); zero tile padding makes padded K contribute 0 and padded
    # output rows / columns land in the output's own padding.
    "alignment": ["tile_aligned", "k_non_aligned", "n_non_aligned", "m_non_aligned"],
    # folded: the leading dims fold into M (B is shared).
    "a_batch": ["single", "folded"],
}


# ---------------------------------------------------------------------------
# 3. EXCLUSIONS
# ---------------------------------------------------------------------------

EXCLUSIONS = []


def _resolve_compute_config(compute_kernel_config):
    """The program's compute config for a call: the default, the caller's descriptor as given, or the fields of a
    native ttnn.DeviceComputeKernelConfig that reach the compute kernel (packer_l1_acc and throttle_level do not)."""
    if compute_kernel_config is None:
        return default_compute_kernel_config()
    if isinstance(compute_kernel_config, ttnn.ComputeConfigDescriptor):
        return compute_kernel_config
    return ttnn.ComputeConfigDescriptor(
        math_fidelity=compute_kernel_config.math_fidelity,
        fp32_dest_acc_en=bool(compute_kernel_config.fp32_dest_acc_en),
        math_approx_mode=bool(compute_kernel_config.math_approx_mode),
        dst_full_sync_en=bool(compute_kernel_config.dst_full_sync_en),
    )


def _is_sharded(t):
    return t.memory_config().memory_layout != _ML.INTERLEAVED


# ---------------------------------------------------------------------------
# 4. validate()
# ---------------------------------------------------------------------------


def validate(
    matmul_input_tensor,
    matmul_weight_tensor,
    scalar=None,
    addcmul_input_tensor1=None,
    addcmul_input_tensor2=None,
    bias_tensor=None,
    *,
    compute_kernel_config=None,
    **_,
):
    """Runtime support gate: SUPPORTED per axis, then EXCLUSIONS (both NotImplementedError subclasses).
    Returns the axes dict."""
    a, b, r, g = matmul_input_tensor, matmul_weight_tensor, addcmul_input_tensor1, addcmul_input_tensor2
    cfg = _resolve_compute_config(compute_kernel_config)
    axes = {
        "dtype": a.dtype,
        "weight_dtype": b.dtype,
        "gate_dtype": g.dtype,
        "layout": a.layout,
        "fp32_dest_acc_en": bool(cfg.fp32_dest_acc_en),
        "bias": "bias" if bias_tensor is not None else "none",
        "addcmul_memory": "sharded" if (_is_sharded(r) or _is_sharded(g)) else "interleaved",
    }
    inputs = (list(a.shape), list(b.shape), list(g.shape))
    for axis_name, tagger in INPUT_TAGGERS.items():
        axes[axis_name] = tagger(inputs, axes)

    for axis, allowed in SUPPORTED.items():
        if axes[axis] not in allowed:
            raise UnsupportedAxisValue(f"{OP}: {axis}={axes[axis]!r} not in SUPPORTED {allowed}")

    for exc in EXCLUSIONS:
        if all(axes.get(k) == v for k, v in exc.items()):
            raise ExcludedCell(f"{OP}: unsupported combination (refinement candidate): {exc}")
    return axes


# ---------------------------------------------------------------------------
# Contract checks (ValueError -- RuntimeError for a per-batch gate, stock's refusal -- before the support gate;
# op_design.md Validation order step 1)
# ---------------------------------------------------------------------------


def _check_contract(a, b, scalar, r, g, bias, memory_config, dtype):
    for name, t in (("matmul_input_tensor", a), ("matmul_weight_tensor", b), ("addcmul_input_tensor1", r)):
        if not isinstance(t, ttnn.Tensor):
            raise ValueError(f"{OP}: {name} must be a ttnn.Tensor")
    if not isinstance(g, ttnn.Tensor):
        raise ValueError(f"{OP}: addcmul_input_tensor2 must be a ttnn.Tensor")
    if bias is not None and not isinstance(bias, ttnn.Tensor):
        raise ValueError(f"{OP}: bias_tensor must be a ttnn.Tensor or None")
    try:
        float(scalar)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{OP}: scalar must be convertible to float, got {scalar!r}") from exc

    a_shape, b_shape = list(a.shape), list(b.shape)
    if len(a_shape) < 2:
        raise ValueError(f"{OP}: A must have rank >= 2, got shape {a_shape}")
    if len(b_shape) < 2:
        raise ValueError(f"{OP}: B must have rank >= 2, got shape {b_shape}")
    if any(d != 1 for d in b_shape[:-2]):
        raise ValueError(f"{OP}: B's leading dims must all be 1 (no batched weight), got {b_shape}")
    if a_shape[-1] != b_shape[-2]:
        raise ValueError(f"{OP}: A[-1]={a_shape[-1]} != B[-2]={b_shape[-2]}")
    m, n = a_shape[-2], b_shape[-1]
    lead = _prod(a_shape[:-2])

    r_shape = list(r.shape)
    if len(r_shape) < 2 or r_shape[-1] != n or r_shape[-2] != m or _prod(r_shape[:-2]) != lead:
        raise ValueError(
            f"{OP}: the residual must hold A's rows (dim -2 == {m}, folded leading dims == {lead}) and width {n}, "
            f"got {r_shape}"
        )
    if r.dtype != b.dtype:
        raise ValueError(f"{OP}: the residual's dtype {r.dtype} must be B's dtype {b.dtype}")

    g_shape = list(g.shape)
    if len(g_shape) < 1 or g_shape[-1] != n:
        raise ValueError(f"{OP}: the gate's last dim must be N={n}, got {g_shape}")
    kind = tag_gate((a_shape, b_shape, g_shape), {})
    if kind == "per_batch":
        # Stock's refusal, type and sentence (Refinement 6): a stock caller's expect_error(RuntimeError, ...) matches.
        raise RuntimeError(
            f"{OP}: fused_ternary_input_b broadcasts over the rows only when every upper dim is 1; "
            f"a per-batch gate {g_shape} is refused"
        )
    if kind == "full" and (g_shape[-2] != m or _prod(g_shape[:-2]) != lead):
        raise ValueError(
            f"{OP}: a full gate must hold A's rows (dim -2 == {m}, folded leading dims == {lead}), got {g_shape}"
        )

    if bias is not None:
        bs = list(bias.shape)
        if len(bs) < 1 or bs[-1] != n or any(d != 1 for d in bs[:-1]):
            raise ValueError(f"{OP}: bias must be (..., {n}) with every leading dim 1, got {bs}")

    for name, t in (("A", a), ("B", b), ("residual", r), ("gate", g), ("bias", bias)):
        if t is None:
            continue
        if t.layout != ttnn.TILE_LAYOUT:
            raise ValueError(f"{OP}: {name} must be in TILE_LAYOUT, got {t.layout}")
        if t.dtype not in _INPUT_DTYPES:
            raise ValueError(f"{OP}: {name} dtype {t.dtype} is not one of {_INPUT_DTYPES}")
    if (
        memory_config is not None
        and memory_config.is_sharded()
        and memory_config.shard_spec is None
        and memory_config.nd_shard_spec is None
    ):
        raise ValueError(f"{OP}: a sharded memory_config needs a shard spec")
    if dtype is not None and dtype not in _OUTPUT_DTYPES:
        raise ValueError(f"{OP}: output dtype {dtype} has no TILE format this op packs")


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def gen_dit_minimal_matmul_addcmul_fused(
    matmul_input_tensor: ttnn.Tensor,
    matmul_weight_tensor: ttnn.Tensor,
    scalar: float,
    addcmul_input_tensor1: ttnn.Tensor,
    addcmul_input_tensor2: ttnn.Tensor,
    bias_tensor: ttnn.Tensor = None,
    *,
    config=None,  # a performance hint in the stock API; never read (op_design.md)
    memory_config: ttnn.MemoryConfig = None,
    dtype: ttnn.DataType = None,
    compute_kernel_config=None,
):
    """out = residual + scalar * (A @ B + bias) * gate in one device program. See op_design.md."""
    a, b = matmul_input_tensor, matmul_weight_tensor
    r, g = addcmul_input_tensor1, addcmul_input_tensor2
    _check_contract(a, b, scalar, r, g, bias_tensor, memory_config, dtype)
    validate(a, b, scalar, r, g, bias_tensor, compute_kernel_config=compute_kernel_config)

    cfg = _resolve_compute_config(compute_kernel_config)
    device = a.device()
    out_dtype = dtype if dtype is not None else a.dtype
    out_mc = memory_config if memory_config is not None else a.memory_config()
    out_shape = list(a.shape)[:-1] + [list(b.shape)[-1]]
    # allocate_tensor_on_device takes positional args only.
    output = ttnn.allocate_tensor_on_device(ttnn.Shape(out_shape), out_dtype, ttnn.TILE_LAYOUT, device, out_mc)

    # The scalar travels as its fp32 bit pattern in a compute runtime arg (never a CT arg / define: the program hash
    # must not change with the value; a program-cache hit re-patches it).
    scalar_bits = struct.unpack("<I", struct.pack("<f", float(scalar)))[0]
    program_descriptor = create_program_descriptor(a, b, output, cfg, r, g, bias_tensor, scalar_bits)
    # Exactly one dispatch; the output tensor last.
    io_tensors = [a, b, r, g] + ([bias_tensor] if bias_tensor is not None else [])
    return ttnn.generic_op(io_tensors + [output], program_descriptor)
