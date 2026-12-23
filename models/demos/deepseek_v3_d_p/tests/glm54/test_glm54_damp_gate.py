# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""GLM-5.4 damp gate on device (``tt.glm54.damp_gate.TtDampGate``) against the reference op
``damp_gate_reference`` (FP32) on the device's own bf16 inputs, on the 8x4 mesh (SP 8 rows, TP 4 hidden).

Both gate widths (A1a) through the one code path: scalar per token (the synthetic weights' form) and per channel.
Each case checks beta, x_k and the update x_k - x_{k-1} = beta * (h - x_{k-1}) under their bars (``accuracy.BARS``:
the approved PCC 0.999, NRMSE, and the update's fitted gain, a scale check PCC cannot make), beta's largest absolute
error, and determinism (``check_determinism``: repeats and replays bit-identical, replay equal to eager). Negative
controls hold the bars against the faults they exist for: a gate that reads the pass output h instead of the pass
input (A1c), a non-unit gain or block epsilon (A1e), a missing bias (A1d), and an update scaled by 1.0078125
(one bf16 step) must each fail them.
"""

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.common.prefill.runners.runner_utils import TP_AXIS
from models.demos.deepseek_v3_d_p.reference.glm_5_4 import damp_gate_reference
from models.demos.deepseek_v3_d_p.reference.glm_5_4.synthetic_gates import GLM54_SYNTHETIC_SEED, synthetic_gates
from models.demos.deepseek_v3_d_p.reference.glm_5_4_config import glm_5_4_hf_config
from models.demos.deepseek_v3_d_p.tests.fabric_profiles import torus_xy_device_params
from models.demos.deepseek_v3_d_p.tests.glm54.accuracy import BARS, check
from models.demos.deepseek_v3_d_p.tests.measure.determinism import check_determinism
from models.demos.deepseek_v3_d_p.tests.measure.trace import TracedStep
from models.demos.deepseek_v3_d_p.tt.glm54.damp_gate import TtDampGate
from models.demos.deepseek_v3_d_p.tt.tt_ccl import per_axis_topology

# beta lies in (0, 1); a dropped bias or a wrong gate moves it by >= 0.1 (pass-1 centre 0.2 vs sigmoid(0) = 0.5).
BETA_MAX_ABS_ERR = 0.01
SEQ = 1024  # 128 rows per SP chip
INPUT_SEED = 7


def _inputs(hidden):
    """x_{k-1} and h_k [1, 1, SEQ, hidden] bf16. Hidden states share a dominant direction across tokens, as real
    activations do (see synthetic_gates), so the inputs carry a common component plus per-token noise."""
    g = torch.Generator().manual_seed(INPUT_SEED)
    common = torch.randn(hidden, generator=g)
    x = 0.5 * common + torch.randn(1, 1, SEQ, hidden, generator=g)
    h = x + 0.5 * torch.randn(1, 1, SEQ, hidden, generator=g)
    # Exercise both ordinary activations and rows sensitive to the gate epsilon on every SP shard.
    x[..., ::2, :] *= 1e-3
    h[..., ::2, :] *= 1e-3
    return x.to(torch.bfloat16), h.to(torch.bfloat16)


def _to_device(mesh_device, t):
    return ttnn.from_torch(
        t,
        device=mesh_device,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=tuple(mesh_device.shape), dims=(-2, -1)),
    )


def _to_host(mesh_device, t):
    return ttnn.to_torch(
        t, mesh_composer=ttnn.ConcatMesh2dToTensor(mesh_device, dims=(-2, -1), mesh_shape=tuple(mesh_device.shape))
    ).float()


def _beta_to_host(mesh_device, t, width, tp):
    """beta as [1, 1, SEQ, width]: a width-1 beta is replicated over TP, so check the copies agree and keep one."""
    host = _to_host(mesh_device, t)
    if width == 1:
        copies = host.reshape(1, 1, SEQ, tp, -1)[..., 0]
        assert torch.equal(copies, copies[..., :1].expand_as(copies)), "TP copies of the scalar beta differ"
        return copies[..., :1]
    return host


@pytest.mark.parametrize("width", ["scalar", "per_channel"])
@pytest.mark.parametrize(
    "mesh_device, device_params",
    [
        pytest.param(
            (8, 4),
            torus_xy_device_params(),
            marks=pytest.mark.requires_mesh_topology(mesh_shape=(8, 4), topology="mesh-8x4"),
            id="torus-xy-8x4",
        )
    ],
    indirect=["mesh_device", "device_params"],
)
def test_glm54_damp_gate_matches_reference(mesh_device, device_params, width):
    tp = mesh_device.shape[TP_AXIS]
    config = glm_5_4_hf_config()
    hidden = config.hidden_size
    gate = synthetic_gates(hidden, 1, seed=GLM54_SYNTHETIC_SEED, per_channel=width == "per_channel")[0]
    w = gate["proj_weight"].shape[0]

    tt_gate = TtDampGate(
        mesh_device,
        gate,
        eps=config.gate_rms_norm_eps,
        tp_axis=TP_AXIS,
        num_links=2,
        topology=per_axis_topology(device_params["fabric_config"])[TP_AXIS],
    )
    assert tt_gate.width == w
    x, h = _inputs(hidden)
    tt_x, tt_h = _to_device(mesh_device, x), _to_device(mesh_device, h)

    beta_dev = _beta_to_host(mesh_device, tt_gate.beta(tt_x), w, tp)
    out_dev = _to_host(mesh_device, tt_gate(tt_x, tt_h))

    def ref(*, x_prev=x, norm_weight=gate["norm_weight"], proj_bias=gate["proj_bias"], eps=config.gate_rms_norm_eps):
        return damp_gate_reference(
            x_prev,
            h,
            norm_weight=norm_weight,
            proj_weight=gate["proj_weight"],
            proj_bias=proj_bias,
            eps=eps,
        )

    def verdict(out_ref, beta_ref):
        """(scores, beta max abs error, failures) of the device against one reference result."""
        results = {
            "beta": check("beta", beta_ref, beta_dev, BARS["gate.beta"]),
            "x_k": check("x_k", out_ref, out_dev, BARS["gate.x_k"]),
            "update": check("update", out_ref - x.float(), out_dev - x.float(), BARS["gate.update"]),
        }
        scores = {k: m for k, (m, _) in results.items()}
        failures = [f for _, fails in results.values() for f in fails]
        err = float((beta_dev - beta_ref).abs().max())
        if err > BETA_MAX_ABS_ERR:
            failures.append(f"beta max abs err {err:.3e} > {BETA_MAX_ABS_ERR}")
        return scores, err, failures

    out_ref, beta_ref = ref()
    scores, beta_err, failures = verdict(out_ref, beta_ref)
    logger.info(
        f"{width} gate (width {w}): {scores}; beta max abs err {beta_err:.2e}; "
        f"beta range {float(beta_ref.min()):.3f}..{float(beta_ref.max()):.3f}"
    )
    # Negative controls: the same checks against a faulty gate must fail (they say nothing otherwise).
    # A1c fault: beta from the pass output, the update still x_{k-1} + beta * (h - x_{k-1}).
    beta_from_h = ref(x_prev=h)[1]
    faults = {
        "beta reads pass output (A1c)": (x.float() + beta_from_h * (h.float() - x.float()), beta_from_h),
        "non-unit norm gain (A1e)": ref(norm_weight=gate["norm_weight"] * 1.5),
        "block epsilon (A1e)": ref(eps=config.rms_norm_eps),
        "no bias (A1d)": ref(proj_bias=torch.zeros_like(gate["proj_bias"])),
        # A scale fault PCC cannot see: the reference update scaled by one bf16 step (as if the device were).
        "update x1.0078125": (x.float() + (out_ref - x.float()) * 1.0078125, beta_ref),
    }
    for name, fault in faults.items():
        f_scores, f_err, f_failures = verdict(*fault)
        logger.info(f"{width} gate control '{name}': {f_scores}; beta max abs err {f_err:.2e}")
        if not f_failures:
            failures.append(f"control '{name}' passes the checks: they cannot see it")

    # Determinism on the persistent inputs: eager repeats, trace replays, first replay vs eager.
    def step():
        return tt_gate(tt_x, tt_h)

    determinism = check_determinism(mesh_device, step, lambda: TracedStep(mesh_device, step))
    if determinism:
        failures.append(determinism)
    assert not failures, failures
