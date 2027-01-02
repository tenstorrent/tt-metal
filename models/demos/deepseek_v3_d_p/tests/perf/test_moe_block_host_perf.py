# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Kimi-K3 / Kimi-K3.1 / GLM-5.3 MoE perf gate: host time of one MoE layer forward on the MoE block, as the models
run it.

One MoE layer through the model adapter (TtMoEBlockFfn, the model's seeded random weights from block_cases.MODELS):

* kimi_k3-8x4-5120: K3 on one 8x4 Galaxy, 5,120-token chunk.
* kimi_k3_1-xy4-2560 and kimi_k3-xy4-{5120,10240}-packed-*: the 4x4 stage on the single-Galaxy [RING, RING]
  carve: K3.1 (its L1_SMALL_SIZE) one 2,560-token chunk, K3 forwards of two and four. Run them
  through tests/run_subtorus_4x4_tests.sh; on the full Galaxy they skip.
* glm53-8x4-5120: GLM-5.3 on one 8x4 Galaxy ([RING, RING]), 5,120-token chunk.
* glm53-xy4-2560 and glm53-xy4-{5120,10240}-packed-*: GLM-5.3's 4x4 stage on the single-Galaxy [RING, RING]
  carve, forwards of one, two and four full 2,560-token chunks, the packed ones with their
  forward metadata words on device as the runtime passes them. Run them through tests/run_subtorus_4x4_tests.sh; on
  the full Galaxy they skip.

Host time from measure_host (untraced fastest of 10 after 10 warm-up, traced one replay, CPU clock held), gated
against a two-sided band around TARGETS_MS. The traced output must match the untraced one. Per-op device time of the
same calls is test_moe_block_models.py::test_moe_block_perf (BLOCK_US).

    python3 -m pytest models/demos/deepseek_v3_d_p/tests/perf/test_moe_block_host_perf.py -k "8x4"
    models/demos/deepseek_v3_d_p/tests/run_subtorus_4x4_tests.sh --expect 3 \\
        models/demos/deepseek_v3_d_p/tests/perf/test_moe_block_host_perf.py -k kimi
    models/demos/deepseek_v3_d_p/tests/run_subtorus_4x4_tests.sh --expect 3 \\
        models/demos/deepseek_v3_d_p/tests/perf/test_moe_block_host_perf.py -k glm53
(Several cases in one process share one seeded weight build: block_cases.BlockModel.state_dict.)
"""

from dataclasses import dataclass

import pytest
import torch

import ttnn
from models.common.utility_functions import is_blackhole, skip_with_llk_assert, skip_with_watcher
from models.demos.deepseek_v3_d_p.tests.measure.gate import MARGIN, band_failure, gate
from models.demos.deepseek_v3_d_p.tests.measure.trace import measure_host
from models.demos.deepseek_v3_d_p.tests.moe_block.block_cases import MESHES, MODELS
from models.demos.deepseek_v3_d_p.utils.prefill_summary_utils import emit_perf_metrics
from models.demos.deepseek_v3_d_p.utils.smbus_telemetry import require_high_power
from tt_py_test_utils_common.perf.cpu_clock import hold_full_cpu_clock

pytestmark = pytest.mark.usefixtures("moe_block_mesh_reset")

MODES = ("untraced", "traced")


@dataclass(frozen=True)
class MoEPerfCase:
    model: str  # block_cases.MODELS key
    mesh: str  # block_cases.MESHES key
    chunk: int  # tokens a forward (the whole mesh's)
    forward_chunks: int = 1  # full chunks packed in the forward (above 1: with its metadata words)

    @property
    def chunks(self) -> tuple:
        """the packed forward's (slot, start, end) chunks, as test_moe_block_models.BlockCase.chunks"""
        c = self.chunk // self.forward_chunks
        return tuple((k, k * c, (k + 1) * c) for k in range(self.forward_chunks)) if self.forward_chunks > 1 else ()

    @property
    def id(self) -> str:
        packed = "-packed-" + "-".join(f"{e - s}@{s}" for _, s, e in self.chunks) if self.chunks else ""
        return f"{self.model}-{self.mesh}-{self.chunk}{packed}"


K3_PACKED_10K = MoEPerfCase("kimi_k3", "xy4", 10240, forward_chunks=4)
CASES = [
    MoEPerfCase("kimi_k3", "8x4", 5120),
    MoEPerfCase("kimi_k3_1", "xy4", 2560),
    MoEPerfCase("kimi_k3", "xy4", 5120, forward_chunks=2),
    K3_PACKED_10K,
    MoEPerfCase("glm53", "8x4", 5120),
    MoEPerfCase("mistral_large_4", "8x4", 5120),
    MoEPerfCase("minimax_m4", "8x4", 5120),
    *(MoEPerfCase("glm53", "xy4", 2560 * f, forward_chunks=f) for f in (1, 2, 4)),
]
# Host ms per MoE layer on a 14 kW Galaxy (fastest untraced, one traced replay).
# Targets: CI run 52949835551 (PR #71976), the mean of two runs on one Galaxy.
# K3 10k keeps a 5% traced band and is set between the measured (4.10, 3.89) on a d06 host
# and an estimate for the d09 hosts, where its routed experts take about 290 us longer.
# Cases without targets only report measurements.
TARGETS_MS = {
    "kimi_k3-8x4-5120": (1.73, 1.67),
    "kimi_k3_1-xy4-2560": (2.68, 2.61),
    "kimi_k3-xy4-5120-packed-2560@0-2560@2560": (3.06, 2.96),
    K3_PACKED_10K.id: (4.25, 4.04),
    "glm53-8x4-5120": (0.97, 0.91),
    "glm53-xy4-2560": (1.14, 1.08),
    "glm53-xy4-5120-packed-2560@0-2560@2560": (1.46, 1.39),
    "glm53-xy4-10240-packed-2560@0-2560@2560-2560@5120-2560@7680": (2.27, 2.18),
    "mistral_large_4-8x4-5120": (1.18, 1.11),
    "minimax_m4-8x4-5120": (2.12, 2.07),
}


def _params():
    out = []
    for c in CASES:
        shape, make_params, topology = MESHES[c.mesh]
        out.append(
            pytest.param(
                c,
                shape,
                make_params(**MODELS[c.model].mesh_params()),
                marks=pytest.mark.requires_mesh_topology(mesh_shape=shape, topology=topology),
                id=c.id,
            )
        )
    return out


def _setup(case: MoEPerfCase, mesh_device):
    """One MoE layer on the block (weights made on its first call), its input on the device, and the forward's call
    kwargs (a packed forward: its metadata words, written before any trace)."""
    from models.demos.deepseek_v3_d_p.tt.moe_block.moe_block import forward_words
    from models.demos.deepseek_v3_d_p.tt.moe_block.moe_block_ffn import TtMoEBlockFfn

    m = MODELS[case.model]
    R, C = tuple(mesh_device.shape)
    H = m.cfg.EMB_SIZE
    ffn = TtMoEBlockFfn(
        mesh_device,
        m.cfg,
        layer_idx=m.layer,
        state_dict=m.state_dict(R * C),
    )
    x = (torch.randn(case.chunk, H, generator=torch.Generator().manual_seed(7)) * m.x_scale).to(torch.bfloat16)
    x_tt = ttnn.from_torch(
        x.reshape(1, 1, case.chunk, H),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=mesh_device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        # tokens (dim 2) over the SP axis, hidden (dim 3) over TP
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=(R, C), dims=(2, 3)),
    )
    kwargs = {}
    if case.chunks:
        F = case.forward_chunks
        meta = ffn._block(case.chunk, F)._meta_tensor(forward_words(list(case.chunks), F))
        kwargs = dict(forward_metadata=meta, forward_chunks=F)
    return ffn, x_tt, kwargs


@skip_with_llk_assert("LLK assertions perturb kernel timing")
@skip_with_watcher("Watcher perturbs kernel timing")
@pytest.mark.skipif(not is_blackhole(), reason="Blackhole only")
@pytest.mark.timeout(1800)
@pytest.mark.parametrize("case, mesh_device, device_params", _params(), indirect=["mesh_device", "device_params"])
def test_moe_block_host_perf(request, case, mesh_device, device_params):
    label = f"{case.id} MoE block"
    require_high_power(f"{label} perf")
    ffn, x_tt, kwargs = _setup(case, mesh_device)

    clock = hold_full_cpu_clock()
    request.addfinalizer(clock.restore)
    print(f"{label} host: {clock.status}")
    untraced, traced, trace_pcc = measure_host(mesh_device, lambda: ffn(x_tt, **kwargs))
    samples = {"untraced": untraced, "traced": traced}
    targets = dict(zip(MODES, TARGETS_MS.get(case.id, (None, None))))

    shape = tuple(mesh_device.shape)
    results = {}
    for mode in MODES:
        measured, target = min(samples[mode]), targets[mode]
        margin = 0.05 if case == K3_PACKED_10K and mode == "traced" else MARGIN[mode]
        results[mode] = (samples[mode], measured, target, margin)
        emit_perf_metrics(
            f"{case.id.replace('-', '_')}_moe_block_{mode}",
            f"{label} ({mode})",
            {
                "model": case.model,
                "mesh": f"{shape[0]}x{shape[1]}",
                "sp_axis": 0,
                "chunk_tokens": case.chunk,
                "forward_chunks": case.forward_chunks,
                "fabric": device_params["fabric_config"].name,
                "weights": "random",
                "mode": mode,
                "samples_ms": samples[mode],
                "measured_ms": measured,
                "target_ms": target,
                "margin_pct": margin * 100.0,
                "within_band": target is not None and band_failure(mode, measured, target, margin) is None,
            },
        )
    gate(label, results, trace_pcc)
