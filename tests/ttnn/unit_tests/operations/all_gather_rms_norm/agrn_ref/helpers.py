# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Shared helpers for all_gather_rms_norm golden tests.

Provides:
- pytorch_all_gather_rms_norm: reference (pure torch, fp32) — each group's
  per-device slices concatenated along the hidden dim, normalized with
  torch.nn.functional.rms_norm over the full W, and the full row handed to
  every member of the group.
- Cluster capability (re-exported from topology.py).
- create_ttnn_input_tensor: single chokepoint for stacked torch -> mesh tensor.
- create_ttnn_gamma: logical full-W gamma -> the TILE or ROW_MAJOR-stick weight
  tensor, replicated on every device.
- run_all_gather_rms_norm / prepare_all_gather_rms_norm: canonical entry points.
- CheckOutputError / check_output / TOLERANCES.

Data convention: a "stacked" host tensor has shape (R, C, *shape) where
(R, C) is the mesh shape and stacked[r, c] is what device (r, c) holds.
"""

from __future__ import annotations

import torch
import ttnn

from tests.ttnn.unit_tests.operations.all_gather_rms_norm.agrn_ref.oom import oom_guard
from tests.ttnn.unit_tests.operations.all_gather_rms_norm.agrn_ref.sharding import auto_shard_config

from ttnn.operations.all_gather_rms_norm import all_gather_rms_norm
from tests.ttnn.unit_tests.operations.all_gather_rms_norm.agrn_ref.topology import (  # noqa: F401 — re-exported
    FABRIC_CONFIG,
    ring_mock_meshes,
    system_mesh_shape,
    topology_feasible,
    wrap_axes,
)


# --- Reference ------------------------------------------------------------


def group_size(cluster_axis, mesh_shape=None):
    return (mesh_shape or system_mesh_shape())[cluster_axis]


def gathered_shape(shape, G):
    """Per-device output shape: the input's (..., M, W_local) with the hidden dim gathered to W = G * W_local."""
    return (*shape[:-1], G * shape[-1])


def pytorch_all_gather_rms_norm(x_stacked, gamma, cluster_axis, epsilon=1e-6, *, norm_type="rms_norm", beta=None):
    """Reference of a stacked x (R, C, ..., M, W_local) and an optional logical gamma (W,), W = G * W_local.
    norm_type "layer_norm" normalizes with torch.nn.functional.layer_norm (mean subtraction, gamma, optional
    logical beta (W,)) instead of rms_norm; beta is never given with rms_norm.

    ORACLE RULE — pure torch, MUST NOT call any ttnn op. For each collective
    group (a mesh column for cluster_axis=0, a mesh row for 1) the devices'
    slices, in group-position order (p = r for cluster_axis=0, p = c for 1),
    ARE the full hidden dim: concatenate them along the last dim and apply
    torch.nn.functional.rms_norm over the full W in fp32. Every member of the
    group receives the whole normalized row. Returns a stacked
    (R, C, ..., M, W) tensor in x's dtype.
    """
    original_dtype = x_stacked.dtype
    x = x_stacked.to(torch.float32)
    weight = None if gamma is None else gamma.to(torch.float32).reshape(-1)
    bias = None if beta is None else beta.to(torch.float32).reshape(-1)
    rows, cols = x.shape[0], x.shape[1]
    G = (rows, cols)[cluster_axis]
    out = torch.empty((rows, cols, *gathered_shape(tuple(x.shape[2:]), G)), dtype=torch.float32)
    groups = range(cols) if cluster_axis == 0 else range(rows)
    for other in groups:
        members = [(r, other) for r in range(rows)] if cluster_axis == 0 else [(other, c) for c in range(cols)]
        full = torch.cat([x[r, c] for r, c in members], dim=-1)
        if norm_type == "layer_norm":
            normed = torch.nn.functional.layer_norm(full, (full.shape[-1],), weight=weight, bias=bias, eps=epsilon)
        else:
            normed = torch.nn.functional.rms_norm(full, (full.shape[-1],), weight=weight, eps=epsilon)
        for r, c in members:
            out[r, c] = normed
    return out.to(original_dtype)


# --- Tensor helpers --------------------------------------------------------

_TORCH_DTYPE = {
    ttnn.float32: torch.float32,
    ttnn.bfloat16: torch.bfloat16,
    ttnn.bfloat8_b: torch.bfloat16,  # no native torch bf8b; reference in bf16
}


def build_memory_config(memory_layout, layout, shape, mesh_device, *, dtype):
    """INTERLEAVED -> DRAM interleaved. *_SHARDED -> a legal L1 shard spec for the
    PER-DEVICE shape, derived by eval.sharding.auto_shard_config from the live grid."""
    if memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED:
        return ttnn.DRAM_MEMORY_CONFIG
    return auto_shard_config(list(shape), memory_layout, layout=layout, dtype=dtype, device=mesh_device)


def create_ttnn_input_tensor(
    stacked, mesh_device, *, dtype, layout, memory_layout=ttnn.TensorMemoryLayout.INTERLEAVED, memory_config=None
):
    """Single chokepoint for a stacked (R, C, *shape) torch tensor -> mesh tensor.

    Device (r, c) receives stacked[r, c]: blocks laid side by side along
    tensor dims 0 and 1, sharded back apart with ShardTensor2dMesh.
    `memory_layout` is translated to a MemoryConfig for the per-device shape;
    an explicit `memory_config` takes precedence. Don't bypass this with
    `ttnn.from_torch(...)` in test code.
    """
    rows, cols = stacked.shape[0], stacked.shape[1]
    assert (rows, cols) == tuple(mesh_device.shape), f"stacked {rows}x{cols} vs mesh {tuple(mesh_device.shape)}"
    if memory_config is None:
        memory_config = build_memory_config(memory_layout, layout, list(stacked.shape[2:]), mesh_device, dtype=dtype)
    global_tensor = torch.cat([torch.cat(list(stacked[r]), dim=1) for r in range(rows)], dim=0)
    return ttnn.from_torch(
        global_tensor,
        dtype=dtype,
        layout=layout,
        device=mesh_device,
        memory_config=memory_config,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, dims=(0, 1), mesh_shape=tuple(mesh_device.shape)),
    )


def replicate(t, mesh_device):
    """The same host tensor on every device, as a stacked (R, C, *t.shape) tensor."""
    rows, cols = tuple(mesh_device.shape)
    return t.reshape(1, 1, *t.shape).expand(rows, cols, *t.shape).contiguous()


def gamma_sticks(gamma):
    """Logical gamma (W,) -> the ROW_MAJOR "stick" form (1, 1, ceil(W/32), 32).

    This is the RM weight format the models use (MLA's q_a_layernorm: state_dict weight reshape(1, 1, -1, 32);
    models/common/rmsnorm.py): W is read as rows of 32 elements, one per tile column. A non-aligned W is
    zero-padded up to a multiple of 32.
    """
    W = gamma.shape[-1]
    padded = -(-W // 32) * 32
    if padded != W:
        gamma = torch.nn.functional.pad(gamma, (0, padded - W))
    return gamma.reshape(1, 1, padded // 32, 32)


def create_ttnn_gamma(gamma, mesh_device, *, dtype, layout):
    """Logical full-W gamma (W,) -> mesh tensor, the SAME full-W weight on every device, in one of the two formats.

    TILE_LAYOUT      -> per device (1, 1, 1, W), tiled.
    ROW_MAJOR_LAYOUT -> per device (1, 1, ceil(W/32), 32) sticks (MLA q_a_layernorm, Llama Galaxy,
                        tt_transformers, RMSNorm1D/2D); see gamma_sticks.
    The reference always takes the logical gamma, never this tensor.
    """
    per_device = gamma_sticks(gamma) if layout == ttnn.ROW_MAJOR_LAYOUT else gamma.reshape(1, 1, 1, -1)
    return create_ttnn_input_tensor(replicate(per_device, mesh_device), mesh_device, dtype=dtype, layout=layout)


# Per-row mean offsets of the LayerNorm inputs (see random_stacked).
LN_ROW_OFFSET_SCALE = 2.0


def random_stacked(mesh_device, shape, torch_dtype, seed=0, scale=1.0, offset=0.0, row_offset_scale=0.0):
    """Distinct randn data per device, as a stacked (R, C, *shape) tensor.

    row_offset_scale > 0 adds an independent N(0, row_offset_scale^2) offset to every row of every device's slice.
    LayerNorm cells use it so the mean of the gathered row is far from zero and differs between the slices: with
    plain randn the mean over a wide row is ~0 and RMSNorm would pass for LayerNorm within tolerance, and a mean
    taken per slice instead of over the whole gathered row would go unnoticed.
    """
    torch.manual_seed(seed)
    rows, cols = tuple(mesh_device.shape)
    x = torch.randn((rows, cols, *shape), dtype=torch.float32) * scale + offset
    if row_offset_scale:
        x = x + torch.randn((rows, cols, *shape[:-1], 1), dtype=torch.float32) * row_offset_scale
    return x.to(torch_dtype)


def random_gamma(W, torch_dtype, seed=1):
    """Logical full-W gamma (W,)."""
    torch.manual_seed(seed)
    return torch.randn((W,), dtype=torch.float32).to(torch_dtype)


def quantize_like_device(stacked, dtype):
    """The tensor as the device will hold it (block-float rounding), so the
    reference measures the op, not the input format."""
    if dtype == ttnn.bfloat8_b:
        flat = stacked.reshape(-1, stacked.shape[-1])
        t = ttnn.from_torch(flat, dtype=dtype, layout=ttnn.TILE_LAYOUT)
        return ttnn.to_torch(t).reshape(stacked.shape).to(torch.bfloat16)
    return stacked


# --- Tolerances and severity ---------------------------------------------

# Keyed by (input dtype, fp32_dest_acc_en). pcc = Pearson correlation;
# rms = RMS error relative to the reference's RMS (RMSNorm output is ~unit
# scale, so relative and absolute RMS nearly coincide). Output dtype = input
# dtype, so the bf16 / bf8b floors include the output's own rounding.
TOLERANCES = {
    (ttnn.float32, True): (0.9999, 0.005),
    (ttnn.bfloat16, True): (0.999, 0.01),
    (ttnn.bfloat16, False): (0.999, 0.015),
    (ttnn.bfloat8_b, True): (0.995, 0.04),
    (ttnn.bfloat8_b, False): (0.995, 0.05),
}
BUG_PCC_FLOOR = 0.9
BUG_FACTOR = 3.0


# --- Runner contract (eval/ledger.py): what run_all_gather_rms_norm implements for a ledger / extension case -------
# A case is the axes (every TARGET axis, pinned) plus three sections. CASE_DEFAULTS is the value each setting has when
# a case does not name it; a setting named in CASE_EXTRAS is variable (the runner reads it from `extras`), every
# other one is fixed, and a case asking for another value is refused at collection.
CASE_DEFAULTS = {
    "placement": {
        # The mesh the case runs on: None = the cluster's system mesh (topology.registry_mesh), else the (rows, cols)
        # whose cluster_axis group is the ring (topology.resolve_pinned_mesh), e.g. [1, 4] on a QuietBox 2.
        "mesh_shape": None,
        # Fixed: every cell runs with the Ring-capable 2D torus fabric (conftest FABRIC_CONFIG).
        "fabric_config": "FabricConfig.FABRIC_2D_TORUS_XY",
    },
    "compute": {
        "math_fidelity": ttnn.MathFidelity.HiFi4,
        "math_approx_mode": False,
        "epsilon": 1e-6,
    },
    "data": {
        "seed": 0,
        "x_dist": "randn",
        "gamma_dist": "randn",
        # layer_norm inputs only: per-row mean offsets N(0, 2^2), see random_stacked.
        "ln_row_offset_scale": 2.0,
    },
    "pass": {"pcc": None, "rel_rms": None},  # None = TOLERANCES[(dtype, fp32_dest_acc_en)]
}
CASE_EXTRAS = {
    "mesh_shape": "placement.mesh_shape",
    "math_fidelity": "compute.math_fidelity",
    "seed": "data.seed",
    "pcc_threshold": "pass.pcc",
    "rel_rms_threshold": "pass.rel_rms",
}


class CheckOutputError(AssertionError):
    """Raised by check_output on numerical / shape / dtype miss; the message
    carries `severity=<precision|bug>` for eval/classify_failures.py."""

    def __init__(self, *, severity, pcc, rms, pcc_target, rms_target, has_inf, has_nan, extra=""):
        self.severity = severity
        self.pcc = pcc
        self.rms = rms
        msg = (
            f"CheckOutputError severity={severity} "
            f"pcc={pcc:.6f} (target {pcc_target}) "
            f"rel_rms={rms:.6f} (target {rms_target}) "
            f"inf={has_inf} nan={has_nan}"
        )
        if extra:
            msg += f" {extra}"
        super().__init__(msg)


def _classify_severity(pcc, rms, pcc_target, rms_target, has_inf, has_nan):
    if has_inf or has_nan or pcc <= BUG_PCC_FLOOR or rms > BUG_FACTOR * rms_target:
        return "bug"
    return "precision"


def _pcc_rel_rms(actual, expected):
    a, e = actual.flatten(), expected.flatten()
    ac, ec = a - a.mean(), e - e.mean()
    num = (ac * ec).sum()
    den = ac.norm() * ec.norm()
    pcc = (num / den).item() if den > 1e-30 else (1.0 if num.abs() < 1e-30 else 0.0)
    ref_rms = (e**2).mean().sqrt().item()
    rms = ((a - e) ** 2).mean().sqrt().item() / max(ref_rms, 1e-30)
    return pcc, rms


def check_output(
    ttnn_output, expected, *, shape, dtype, fp32_dest_acc_en, expected_layout, group, pcc_target=None, rms_target=None
):
    """Validate every device's full gathered row against its group's normalized row.

    `expected` is stacked (R, C, *shape) with `shape` the gathered per-device
    output shape and `group` the group size G (shape[-1] = G * W_local). Each
    device is scored on its own and, within a device, each group-position
    slice of W is scored on its own too: a slice that came from
    the wrong peer, landed at the wrong offset, or was normalized with a wrong
    denominator must not be averaged away by the rest of the row. The WORST
    (device, slice) decides.
    """
    tol_pcc, tol_rms = TOLERANCES[(dtype, fp32_dest_acc_en)]
    pcc_target = pcc_target or tol_pcc
    rms_target = rms_target or tol_rms

    def _contract_bug(extra):
        return CheckOutputError(
            severity="bug",
            pcc=0.0,
            rms=float("inf"),
            pcc_target=pcc_target,
            rms_target=rms_target,
            has_inf=False,
            has_nan=False,
            extra=extra,
        )

    if list(ttnn_output.shape) != list(shape):
        raise _contract_bug(f"shape_mismatch: got {list(ttnn_output.shape)} expected {list(shape)}")
    if ttnn_output.dtype != dtype:
        raise _contract_bug(f"dtype_mismatch: got {ttnn_output.dtype} expected {dtype}")
    if ttnn_output.layout != expected_layout:
        raise _contract_bug(f"layout_mismatch: got {ttnn_output.layout} expected {expected_layout}")

    device_tensors = ttnn.get_device_tensors(ttnn_output)
    rows, cols = expected.shape[0], expected.shape[1]
    if len(device_tensors) != rows * cols:
        raise _contract_bug(f"device_count_mismatch: got {len(device_tensors)} expected {rows * cols}")

    W = shape[-1]
    worst = None
    for idx, dev_tensor in enumerate(device_tensors):
        r, c = divmod(idx, cols)
        actual = ttnn.to_torch(dev_tensor).to(torch.float64)
        expected_f = expected[r, c].to(torch.float64)
        has_inf = bool(torch.isinf(actual).any())
        has_nan = bool(torch.isnan(actual).any())
        # The whole row, then each group-position slice p (width W_local = W / G) on its own.
        w = W // group
        spans = [(None, actual, expected_f)]
        spans += [(p, actual[..., p * w : (p + 1) * w], expected_f[..., p * w : (p + 1) * w]) for p in range(group)]
        for p, a, e in spans:
            pcc, rms = _pcc_rel_rms(a, e)
            ok = pcc >= pcc_target and rms <= rms_target and not has_inf and not has_nan
            if not ok and (worst is None or (pcc, -rms) < (worst[2], -worst[3])):
                worst = ((r, c), p, pcc, rms, has_inf, has_nan)
    if worst is None:
        return
    (r, c), p, pcc, rms, has_inf, has_nan = worst
    where = f"worst_device=({r},{c})" + ("" if p is None else f" slice={p}")
    raise CheckOutputError(
        severity=_classify_severity(pcc, rms, pcc_target, rms_target, has_inf, has_nan),
        pcc=pcc,
        rms=rms,
        pcc_target=pcc_target,
        rms_target=rms_target,
        has_inf=has_inf,
        has_nan=has_nan,
        extra=where,
    )


# --- run_all_gather_rms_norm -----------------------------------------------


def run_all_gather_rms_norm(inputs, *, mesh_device, extras=None, **axes):
    """Build per-device x / gamma, dispatch the op, check every device. Raises CheckOutputError on miss.

    Call as `run_all_gather_rms_norm(inputs, mesh_device=mesh_device, **axes)`. The mesh arrives opened with
    FABRIC_2D_TORUS_XY. See prepare_all_gather_rms_norm for the arguments.
    """
    call, check = prepare_all_gather_rms_norm(inputs, mesh_device=mesh_device, extras=extras, **axes)
    check(call())


def prepare_all_gather_rms_norm(
    inputs,
    *,
    dtype,
    layout,
    fp32_dest_acc_en,
    gamma_mode,
    gamma_dtype,
    gamma_layout,
    memory_layout,
    cluster_axis,
    topology,
    num_links,
    mesh_device,
    epsilon=1e-6,
    norm_type="rms_norm",
    beta_mode="no_beta",
    output_placement=None,
    extras=None,
    op=all_gather_rms_norm,
    **_,
):
    """Build per-device x / gamma and the reference: returns (call, check). `call()` dispatches `op` once (the
    observed wrapper by default; eval/ccl_perf.py passes the raw op), `check(output)` checks every device.

    The **_ swallows tagger outputs (`alignment`, `rank`).

    `output_placement` ("dram_interleaved" | "l1_interleaved" | "l1_sharded") says where the output is requested:
    DRAM (the default, `memory_config` not passed), `ttnn.L1_MEMORY_CONFIG`, or an L1 shard spec of the gathered shape.
    None derives it from `memory_layout` (interleaved -> DRAM, sharded -> L1 sharded), for callers that predate the axis.

    `norm_type` / `beta_mode` select the LayerNorm variant: the op is called with `norm_type="layer_norm"` and, when
    beta_mode is "beta", `beta=` (a full-W bias in the SAME dtype and layout as gamma: beta shares gamma's format
    axes). They are passed only when they differ from the defaults ("rms_norm" / no beta), so RMS cells call the
    op exactly as before.

    `extras` is the loose-case override dict. Recognized keys:
      - "math_fidelity": ttnn.MathFidelity (default HiFi4; not a gated axis).
      - "pcc_threshold" / "rel_rms_threshold": override the tolerance gates.
      - "seed": input seed.
      - perf-target keys ("roofline_us", "target_us", "measured_on", "mesh_shape", "fabric_config")
        are recorded / read by the harness but not acted on here.
    """
    extras = extras or {}
    shape = tuple(inputs[0])
    seed = extras.get("seed", 0)
    G = tuple(mesh_device.shape)[cluster_axis]
    out_shape = gathered_shape(shape, G)

    row_offset_scale = LN_ROW_OFFSET_SCALE if norm_type == "layer_norm" else 0.0
    x = quantize_like_device(
        random_stacked(mesh_device, shape, _TORCH_DTYPE[dtype], seed=seed, row_offset_scale=row_offset_scale), dtype
    )
    ttnn_gamma = None
    gamma = None
    if gamma_mode == "gamma":
        # gamma dtype / layout are resolved only for a present gamma ("none" has no torch dtype or layout).
        gamma = random_gamma(out_shape[-1], _TORCH_DTYPE[gamma_dtype], seed=seed + 1)
        ttnn_gamma = create_ttnn_gamma(gamma, mesh_device, dtype=gamma_dtype, layout=gamma_layout)
    beta = None
    ttnn_beta = None
    if beta_mode == "beta":
        # beta exists only together with gamma (INVALID couples them), so gamma_dtype / gamma_layout are real here.
        # Its own seed keeps it distinct from gamma; the same dtype / layout (shared format axes).
        beta = random_gamma(out_shape[-1], _TORCH_DTYPE[gamma_dtype], seed=seed + 2)
        ttnn_beta = create_ttnn_gamma(beta, mesh_device, dtype=gamma_dtype, layout=gamma_layout)
    expected = pytorch_all_gather_rms_norm(x, gamma, cluster_axis, epsilon, norm_type=norm_type, beta=beta)

    compute_kernel_config = ttnn.ComputeConfigDescriptor()
    compute_kernel_config.math_fidelity = extras.get("math_fidelity", ttnn.MathFidelity.HiFi4)
    compute_kernel_config.fp32_dest_acc_en = fp32_dest_acc_en
    compute_kernel_config.math_approx_mode = False

    # A sharded geometry that doesn't fit this device's L1 is the harness's choice -> skipped, not failed.
    with oom_guard("input shard"):
        ttnn_x = create_ttnn_input_tensor(x, mesh_device, dtype=dtype, layout=layout, memory_layout=memory_layout)

    # The output placement: a sharded input requests a sharded output of the same strategy, built for the gathered
    # shape; an interleaved input requests DRAM (the default, nothing passed) or L1 interleaved (the model's q_a norm).
    op_kwargs = {}
    if norm_type != "rms_norm":
        op_kwargs["norm_type"] = norm_type
    if ttnn_beta is not None:
        op_kwargs["beta"] = ttnn_beta
    if output_placement is None:
        output_placement = "dram_interleaved" if memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED else "l1_sharded"
    if output_placement == "l1_interleaved":
        op_kwargs["memory_config"] = ttnn.L1_MEMORY_CONFIG
    elif output_placement == "l1_sharded":
        with oom_guard("output shard"):
            op_kwargs["memory_config"] = build_memory_config(memory_layout, layout, out_shape, mesh_device, dtype=dtype)

    def call():
        with oom_guard("op"):
            return op(
                ttnn_x,
                cluster_axis=cluster_axis,
                gamma=ttnn_gamma,
                epsilon=epsilon,
                topology=topology,
                num_links=num_links,
                compute_kernel_config=compute_kernel_config,
                **op_kwargs,
            )

    def check(ttnn_output):
        check_output(
            ttnn_output,
            expected,
            shape=out_shape,
            dtype=dtype,
            fp32_dest_acc_en=fp32_dest_acc_en,
            expected_layout=layout,
            group=G,
            pcc_target=extras.get("pcc_threshold"),
            rms_target=extras.get("rel_rms_threshold"),
        )

    return call, check
