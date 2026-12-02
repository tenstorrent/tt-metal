# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""gen_dit_minimal_matmul_addcmul_fused: out = act(A @ B + bias) as ONE fused device program (one ttnn.generic_op dispatch).

The public signature is stock `ttnn.experimental.minimal_matmul`'s. Interleaved tensors only.

Registry model (see eval/op_template.py): INPUT_TAGGERS, SUPPORTED, EXCLUSIONS and validate() are declared
inline; the public entry point runs the contract checks (ValueError), then validate() (NotImplementedError
subclasses), then allocates the output and dispatches the program descriptor (op_design.md, Validation order).

The op picks its own work split, blocking and data movement from the shapes, dtypes, placement and device grid
(regimes R1 / R1a / R1b / R1b-bank / R1e, op_design.md Blocking Model). `config` is never read.
"""

from __future__ import annotations

import ttnn

from ttnn.operations._op_contract import ExcludedCell, UnsupportedAxisValue

from .gen_dit_minimal_matmul_addcmul_fused_program_descriptor import TILE, create_program_descriptor, make_epilogue
from .unary_sfpu import SAMPLE_PARAMS, normalize_activation, sfpu_defines


# The activations with a tuned epilogue; every other unary the stock API takes is the generic SFPU epilogue
# ("unary": kernels/unary_sfpu_act.hpp, defines from unary_sfpu.py, a port of ttnn's unary get_defines -- the
# mechanism stock minimal_matmul itself uses for fused_activation).
TUNED_ACTIVATIONS = ("none", "silu", "gelu", "swiglu")


def _generic_activation_names():
    """classify_activation names whose generic defines build for a float output: every UnaryOpType stock's
    get_defines emits for bfloat16 (its empty, identity cases included), plus 'gelu_approx' (GELU with a param)."""
    names = {"gelu_approx"}
    for name, op_type in ttnn.UnaryOpType.__members__.items():
        try:
            sfpu_defines(op_type, SAMPLE_PARAMS.get(op_type, ()), ttnn.bfloat16)
        except (NotImplementedError, ValueError):
            continue
        names.add(name.lower())
    return sorted(names - set(TUNED_ACTIVATIONS))


GENERIC_ACTIVATIONS = _generic_activation_names()

_ML = ttnn.TensorMemoryLayout


def _pad32(x):
    return -(-int(x) // TILE) * TILE


# ---------------------------------------------------------------------------
# Default compute config (single factory; the golden axis tagger reads it too)
# ---------------------------------------------------------------------------


def default_compute_kernel_config() -> ttnn.ComputeConfigDescriptor:
    """Stock minimal_matmul's default: HiFi2, fp32_dest_acc_en=True, math_approx_mode=False."""
    return ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi2,
        fp32_dest_acc_en=True,
        math_approx_mode=False,
    )


# ---------------------------------------------------------------------------
# 1. INPUT_TAGGERS
#    inputs = (A_shape, B_shape), or (A_shape, B_shape, (K_prefix, K_suffix)) for A = [prefix, suffix],
#    A_shape being the prefix's shape with the last dim K_prefix + K_suffix.
# ---------------------------------------------------------------------------


def tag_alignment(inputs, axes):
    """'tile_aligned' when K, N, M are all multiples of 32; else the first non-aligned in K, N, M."""
    a_shape, b_shape = inputs[0], inputs[1]
    if len(inputs) > 2:
        k_misaligned = any(int(k) % TILE for k in inputs[2])
    else:
        k_misaligned = a_shape[-1] % TILE != 0
    if k_misaligned:
        return "k_non_aligned"
    if b_shape[-1] % TILE:
        return "n_non_aligned"
    if a_shape[-2] % TILE:
        return "m_non_aligned"
    return "tile_aligned"


def tag_a_input(inputs, axes):
    """'concat_k' when A is a [prefix, suffix] list (inputs carries the K split), else 'tensor'."""
    return "concat_k" if len(inputs) == 3 else "tensor"


def tag_a_batch(inputs, axes):
    """'folded' when A has a leading dim > 1 (folded into the rows), else 'single'."""
    return "folded" if any(d > 1 for d in list(inputs[0])[:-2]) else "single"


INPUT_TAGGERS = {
    "alignment": tag_alignment,
    "a_input": tag_a_input,
    "a_batch": tag_a_batch,
}


# ---------------------------------------------------------------------------
# 2. SUPPORTED  (every axis of feature_spec TARGET)
# ---------------------------------------------------------------------------

SUPPORTED = {
    # Refinement 2: every A / B dtype is a knob-turn -- cb_act_tiles (+ the A staging / stream CBs) take A's format,
    # cb_weight_tiles B's, and the L1 solve prices each operand's tile bytes (fp32: 4 KB tiles). The matmul and
    # eltwise helpers own the unpack / pack data-format reconfig. The default output dtype is A's.
    "dtype": [ttnn.bfloat16, ttnn.bfloat8_b, ttnn.bfloat4_b, ttnn.float32],
    "weight_dtype": [ttnn.bfloat16, ttnn.bfloat8_b, ttnn.bfloat4_b, ttnn.float32],
    "layout": [ttnn.TILE_LAYOUT],
    # 16-bit DEST: cb_partials / cb_xchg in Float16_b, dest_limit 8, block_k <= DEST16_BLOCK_K_MAX (precision cap).
    "fp32_dest_acc_en": [True, False],
    # bias: the reader's row read (in B's column order; the R1e row tail; both pair halves on the R1b-bank exchange),
    # added in the one fused epilogue pass with every activation (#3b add_bias_bcast_rows, #3c BinaryFpu<Add, Row>).
    "bias": ["none", "bias"],
    # silu / gelu (exact erf): packer-thread Activation on the helper packs (matmul_block, add_bias_bcast_rows) or the
    # exact unary chain element on the raw K-walk drain (#3a / #3b). swiglu: the fused (gate, up) tile-pair epilogue
    # (eltwise_chain + SwiGluMul), incl. the R1b-bank exchange (#3c).
    # Any other unary: the generic SFPU epilogue on the accumulated (+ bias) block (GENERIC_ACTIVATIONS).
    "activation": [*TUNED_ACTIVATIONS, *GENERIC_ACTIVATIONS],
    # m_non_aligned: M is tiled with ceil per image, every image is tile-padded on its own, and padded A rows
    # only feed padded output rows. k_non_aligned / n_non_aligned (host-only knob-turn, op_design.md TARGET table):
    # ceil per segment in the K geometry / ceil(N/32); the zero tile padding of A and B makes padded K contribute 0 and
    # padded output columns land in the output's own padding. Claimed by the verifier on golden evidence.
    "alignment": ["tile_aligned", "m_non_aligned", "k_non_aligned", "n_non_aligned"],
    # concat_k: the reader maps each K tile to its segment (a_segments.hpp); the concat is never built.
    "a_input": ["tensor", "concat_k"],
    # folded: the leading dims fold into M (B is shared).
    "a_batch": ["single", "folded"],
}


# ---------------------------------------------------------------------------
# 3. EXCLUSIONS
# ---------------------------------------------------------------------------

EXCLUSIONS = []


# ---------------------------------------------------------------------------
# Activation classification (identical to eval/golden_tests/gen_dit_minimal_matmul_addcmul_fused/axes.py)
# ---------------------------------------------------------------------------


def unary_of(fused_activation):
    """(op_type, params) of a fused_activation in any form the stock API takes: ttnn.UnaryWithParam,
    a bare ttnn.UnaryOpType, or an (op_type, param) tuple."""
    if isinstance(fused_activation, str):  # a stock matmul activation name (string_to_unary_with_param)
        op_type, params = normalize_activation(fused_activation)
        return op_type, [float(p) for p in params]
    if isinstance(fused_activation, ttnn.UnaryWithParam):
        return fused_activation.op_type, [float(p) for p in fused_activation.params]
    if isinstance(fused_activation, (tuple, list)):
        op_type, *params = fused_activation
        return op_type, [float(p) for p in params]
    return fused_activation, []


def classify_activation(fused_activation=None, fuse_swiglu=False):
    """'swiglu' | 'none' | the unary's lower-case name; GELU with a non-zero param is 'gelu_approx'."""
    if fuse_swiglu:
        return "swiglu" if fused_activation is None else "other"
    if fused_activation is None:
        return "none"
    op_type, params = unary_of(fused_activation)
    if op_type == ttnn.UnaryOpType.GELU and any(params):
        return "gelu_approx"
    return op_type.name.lower()


def _resolve_compute_config(compute_kernel_config):
    """The program's compute config for a call: the default, the caller's descriptor as given, or the fields of a
    native ttnn.DeviceComputeKernelConfig that reach the compute kernel (packer_l1_acc and throttle_level do not).
    A model passes the native object to the ttnn call this op stands for; the op takes it in that call's place."""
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


def _segments(input_tensor):
    return list(input_tensor) if isinstance(input_tensor, (list, tuple)) else [input_tensor]


def _tagger_inputs(input_tensor, weight_tensor):
    b_shape = list(weight_tensor.shape)
    if isinstance(input_tensor, (list, tuple)):
        ks = tuple(int(t.shape[-1]) for t in input_tensor)
        a_shape = list(input_tensor[0].shape)[:-1] + [sum(ks)]
        return (a_shape, b_shape, ks)
    return (list(input_tensor.shape), b_shape)


def _is_sharded(mc):
    return mc.memory_layout != _ML.INTERLEAVED


# ---------------------------------------------------------------------------
# 4. validate()
# ---------------------------------------------------------------------------


def validate(
    input_tensor,
    weight_tensor,
    bias_tensor=None,
    *,
    fused_activation=None,
    memory_config=None,
    compute_kernel_config=None,
    fuse_swiglu=False,
    **_,
):
    """Runtime support gate: SUPPORTED per axis, then EXCLUSIONS, then the placement refusals
    (all NotImplementedError subclasses). Returns the axes dict."""
    segs = _segments(input_tensor)
    a0 = segs[0]
    cfg = _resolve_compute_config(compute_kernel_config)
    axes = {
        "dtype": a0.dtype,
        "weight_dtype": weight_tensor.dtype,
        "layout": a0.layout,
        "fp32_dest_acc_en": bool(cfg.fp32_dest_acc_en),
        "bias": "bias" if bias_tensor is not None else "none",
        "activation": classify_activation(fused_activation, fuse_swiglu),
    }
    inputs = _tagger_inputs(input_tensor, weight_tensor)
    for axis_name, tagger in INPUT_TAGGERS.items():
        axes[axis_name] = tagger(inputs, axes)

    for axis, allowed in SUPPORTED.items():
        if axes[axis] not in allowed:
            raise UnsupportedAxisValue(
                f"gen_dit_minimal_matmul_addcmul_fused: {axis}={axes[axis]!r} not in SUPPORTED {allowed}"
            )

    for exc in EXCLUSIONS:
        if all(axes.get(k) == v for k, v in exc.items()):
            raise ExcludedCell(
                f"gen_dit_minimal_matmul_addcmul_fused: unsupported combination (refinement candidate): {exc}"
            )

    for name, t in [(f"input segment {i}", s) for i, s in enumerate(segs)] + [
        ("weight", weight_tensor),
        ("bias", bias_tensor),
    ]:
        if t is not None and t.layout != ttnn.TILE_LAYOUT:
            raise UnsupportedAxisValue(f"gen_dit_minimal_matmul_addcmul_fused: {name} layout must be TILE_LAYOUT")
    return axes


# ---------------------------------------------------------------------------
# Contract checks (ValueError, before the support gate)
# ---------------------------------------------------------------------------


def _check_contract(input_tensor, weight_tensor, bias_tensor, fused_activation, fuse_swiglu):
    if isinstance(input_tensor, (list, tuple)):
        segs = list(input_tensor)
        if len(segs) != 2 or not all(isinstance(t, ttnn.Tensor) for t in segs):
            raise ValueError(
                "gen_dit_minimal_matmul_addcmul_fused: A as a list must be exactly two ttnn.Tensors [prefix, suffix]"
            )
        p, s = segs
        ps, ss = list(p.shape), list(s.shape)
        if len(ps) < 2 or len(ss) < 2:
            raise ValueError(f"gen_dit_minimal_matmul_addcmul_fused: A segments must have rank >= 2, got {ps} and {ss}")
        if len(ps) != len(ss):
            raise ValueError(f"gen_dit_minimal_matmul_addcmul_fused: A segments differ in rank: {ps} vs {ss}")
        if ps[:-1] != ss[:-1]:
            raise ValueError(
                f"gen_dit_minimal_matmul_addcmul_fused: A segments differ outside the last dim: {ps} vs {ss}"
            )
        if p.dtype != s.dtype or p.layout != s.layout:
            raise ValueError("gen_dit_minimal_matmul_addcmul_fused: A segments must share dtype and layout")
    elif not isinstance(input_tensor, ttnn.Tensor):
        raise ValueError(
            f"gen_dit_minimal_matmul_addcmul_fused: input_tensor must be a ttnn.Tensor or [prefix, suffix]"
        )
    elif len(list(input_tensor.shape)) < 2:
        raise ValueError(
            f"gen_dit_minimal_matmul_addcmul_fused: A must have rank >= 2, got shape {list(input_tensor.shape)}"
        )

    b_shape = list(weight_tensor.shape)
    if len(b_shape) < 2:
        raise ValueError(f"gen_dit_minimal_matmul_addcmul_fused: B must have rank >= 2, got shape {b_shape}")
    if any(d != 1 for d in b_shape[:-2]):
        raise ValueError(
            f"gen_dit_minimal_matmul_addcmul_fused: B's leading dims must all be 1 (no batched weight), got {b_shape}"
        )
    if isinstance(input_tensor, (list, tuple)):
        kp, ks = int(input_tensor[0].shape[-1]), int(input_tensor[1].shape[-1])
        if _pad32(kp) + _pad32(ks) != b_shape[-2]:
            raise ValueError(
                f"gen_dit_minimal_matmul_addcmul_fused: pad32(K_prefix={kp}) + pad32(K_suffix={ks}) != B[-2]={b_shape[-2]}"
            )
    elif list(input_tensor.shape)[-1] != b_shape[-2]:
        raise ValueError(
            f"gen_dit_minimal_matmul_addcmul_fused: A[-1]={list(input_tensor.shape)[-1]} != B[-2]={b_shape[-2]}"
        )

    n = b_shape[-1]
    if bias_tensor is not None:
        bs = list(bias_tensor.shape)
        if len(bs) < 1 or bs[-1] != n or any(d != 1 for d in bs[:-1]):
            raise ValueError(
                f"gen_dit_minimal_matmul_addcmul_fused: bias must be (..., {n}) with every leading dim 1, got {bs}"
            )
    if fuse_swiglu and n % 64 != 0:
        raise ValueError(f"gen_dit_minimal_matmul_addcmul_fused: fuse_swiglu needs N % 64 == 0, got N={n}")
    if fuse_swiglu and fused_activation is not None:
        raise ValueError("gen_dit_minimal_matmul_addcmul_fused: fuse_swiglu cannot be combined with fused_activation")


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def gen_dit_minimal_matmul_addcmul_fused(
    input_tensor,
    weight_tensor: ttnn.Tensor,
    bias_tensor: ttnn.Tensor = None,
    *,
    fused_activation=None,
    config=None,  # a performance hint in the stock API; never read (op_design.md)
    memory_config: ttnn.MemoryConfig = None,
    dtype: ttnn.DataType = None,
    compute_kernel_config: ttnn.ComputeConfigDescriptor = None,
    fuse_swiglu: bool = False,
):
    """out = act(A @ B + bias) in one device program. See op_design.md.

    input_tensor: A (..., M, K), or [prefix, suffix] read in place as one A along K (each segment's K tile-
    padded on its own; B[-2] == pad32(K_prefix) + pad32(K_suffix)). Every leading dim of A folds into M.
    """
    _check_contract(input_tensor, weight_tensor, bias_tensor, fused_activation, fuse_swiglu)
    if (
        memory_config is not None
        and memory_config.is_sharded()
        and memory_config.shard_spec is None
        and memory_config.nd_shard_spec is None
    ):
        # Stock fails the same call ("bad optional access" when it allocates the output).
        raise ValueError("gen_dit_minimal_matmul_addcmul_fused: a sharded memory_config needs a shard spec")
    axes = validate(
        input_tensor,
        weight_tensor,
        bias_tensor,
        fused_activation=fused_activation,
        memory_config=memory_config,
        compute_kernel_config=compute_kernel_config,
        fuse_swiglu=fuse_swiglu,
    )

    segs = _segments(input_tensor)
    a0 = segs[0]
    cfg = _resolve_compute_config(compute_kernel_config)
    device = a0.device()
    out_dtype = dtype if dtype is not None else a0.dtype
    out_mc = memory_config if memory_config is not None else a0.memory_config()

    # bias (optional) then the activation, fused into one epilogue pass: "none" | "bias" | "silu" | "bias+gelu" | ...
    act, unary = axes["activation"], None
    if act not in TUNED_ACTIVATIONS:
        # The generic SFPU epilogue; its defines must build for this output dtype and these params (stock's
        # get_defines refuses the same calls).
        op_type, params = unary_of(fused_activation)
        try:
            sfpu_defines(op_type, params, out_dtype)
        except (NotImplementedError, ValueError) as exc:
            raise UnsupportedAxisValue(
                f"gen_dit_minimal_matmul_addcmul_fused: activation {act!r} for a {out_dtype} output: {exc}"
            ) from exc
        act, unary = "unary", (op_type, tuple(params))

    swiglu = axes["activation"] == "swiglu"
    n = list(weight_tensor.shape)[-1]
    out_shape = list(a0.shape)[:-1] + [n // 2 if swiglu else n]
    # allocate_tensor_on_device takes positional args only.
    output = ttnn.allocate_tensor_on_device(ttnn.Shape(out_shape), out_dtype, ttnn.TILE_LAYOUT, device, out_mc)

    epilogue = make_epilogue(bias_tensor is not None, act)
    a_op = segs if len(segs) > 1 else a0
    program_descriptor = create_program_descriptor(
        a_op, weight_tensor, output, cfg, epilogue=epilogue, row=bias_tensor, unary=unary
    )
    # Exactly one dispatch; the output tensor last.
    io_tensors = [*segs, weight_tensor] + ([bias_tensor] if bias_tensor is not None else [])
    return ttnn.generic_op(io_tensors + [output], program_descriptor)
