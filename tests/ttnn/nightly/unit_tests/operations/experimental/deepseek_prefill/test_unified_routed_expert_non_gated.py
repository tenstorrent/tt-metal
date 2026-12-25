# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""
``unified_routed_expert_moe(..., activation=ReluSquaredSoftcap, non_gated=True)``: the non-gated FFN
y = down(relu(16 tanh((x @ gate) / 16))^2) without the up weight. The gated program with the gate weights passed as
both gate and up (what Mistral 5 Flash Preview calls today) computes exactly the same thing -- the activation ignores
up -- so the two outputs must be BIT-IDENTICAL on every routed row.

One chip, the model's shapes (L 1536, I 7168, 16 local experts, bfloat8_b weights, a bf16 ROW_MAJOR dispatch buffer),
ragged token counts with a 2-chunk expert (> 1024 tokens) and an empty one. A float32 torch reference guards against
both programs being wrong the same way.

The perf test times both programs (wall clock around a synchronized loop of calls).
"""

import os
import time

import pytest
import torch
import torch.nn.functional as F
from loguru import logger

import ttnn
from tt_py_test_utils_common.utility_functions import is_blackhole
from tests.ttnn.utils_for_testing import comp_pcc

L = 1536
INTER = 7168
NUM_EXPERTS = 16
BUFFER_ROWS = 51680  # the model's dispatch buffer
MAX_TOKENS_PER_EXPERT = 5120
CAP = 16.0

COUNTS_SKEWED = [0, 37, 130, 1500, 64, 96, 210, 33, 128, 75, 300, 12, 160, 90, 250, 400]
COUNTS_TYPICAL = [96, 104, 88, 112, 100, 120, 92, 108, 84, 116, 100, 96, 104, 90, 110, 100]

SINGLE_CHIP_MESH_PARAMS = [
    pytest.param(1, {"fabric_config": ttnn.FabricConfig.DISABLED}, id="single-chip"),
]

COMPUTE_CFG = dict(
    math_fidelity=ttnn.MathFidelity.LoFi, fp32_dest_acc_en=False, packer_l1_acc=False, math_approx_mode=False
)


def _regions(counts):
    """32-aligned region offsets, one region per expert back to back (as offset_cumsum lays them out)."""
    offsets, at = [], 0
    for c in counts:
        offsets.append(at)
        at += -(-c // 32) * 32
    assert at <= BUFFER_ROWS
    return offsets


class _Setup:
    def __init__(self, mesh_device, counts, seed=0):
        torch.manual_seed(seed)
        self.counts = counts
        self.offsets = _regions(counts)
        self.x = torch.zeros(BUFFER_ROWS, L, dtype=torch.bfloat16)
        for o, c in zip(self.offsets, counts):
            self.x[o : o + c] = torch.randn(c, L, dtype=torch.bfloat16)
        # gate scale: x @ gate ~ N(0, 4^2), so the 16-cap and the relu both matter
        self.gate_f = [torch.randn(L, INTER) * (4.0 / L**0.5) for _ in range(NUM_EXPERTS)]
        self.down_f = [torch.randn(INTER, L) * (0.5 / INTER**0.5) for _ in range(NUM_EXPERTS)]
        dram = ttnn.DRAM_MEMORY_CONFIG

        def w(t):
            return ttnn.from_torch(t, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=mesh_device, memory_config=dram)

        self.gates = [w(g) for g in self.gate_f]
        self.downs = [w(d) for d in self.down_f]

        def idx(values):
            return ttnn.from_torch(
                torch.tensor(values, dtype=torch.int32),
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=mesh_device,
                dtype=ttnn.uint32,
                memory_config=dram,
            )

        self.regions_t = idx(self.offsets)
        self.counts_t = idx(counts)
        self.gidx_t = idx(list(range(NUM_EXPERTS)))
        self.xb = ttnn.from_torch(
            self.x, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh_device, memory_config=dram
        )
        self.cfg = ttnn.init_device_compute_kernel_config(mesh_device.arch(), **COMPUTE_CFG)

    def run(self, non_gated, ups=None):
        return ttnn.experimental.deepseek_prefill.unified_routed_expert_moe(
            self.xb,
            self.regions_t,
            self.counts_t,
            self.gidx_t,
            self.gates,
            self.gates if ups is None else ups,
            self.downs,
            max_dispatched_tokens_per_expert=MAX_TOKENS_PER_EXPERT,
            compute_kernel_config=self.cfg,
            activation=ttnn.RoutedExpertActivation.ReluSquaredSoftcap,
            non_gated=non_gated,
        )

    def rows(self, out):
        """The routed rows of each expert, from the op's TILE bfloat8_b output."""
        t = ttnn.to_torch(out).reshape(-1, L)
        return [t[o : o + c] for o, c in zip(self.offsets, self.counts)]


def _reference(setup, e):
    x = setup.x[setup.offsets[e] : setup.offsets[e] + setup.counts[e]].float()
    g = x @ setup.gate_f[e]
    a = F.relu(CAP * torch.tanh(g / CAP)) ** 2
    return a @ setup.down_f[e]


@pytest.mark.skipif(not is_blackhole(), reason="unified_routed_expert op is Blackhole-only")
@pytest.mark.parametrize("counts", [COUNTS_SKEWED, COUNTS_TYPICAL], ids=["skewed", "typical"])
@pytest.mark.parametrize(
    "mesh_device, device_params", SINGLE_CHIP_MESH_PARAMS, indirect=["mesh_device", "device_params"]
)
def test_non_gated_bit_identical(mesh_device, device_params, counts):
    s = _Setup(mesh_device, counts)
    gated = s.rows(s.run(non_gated=False))
    non_gated = s.rows(s.run(non_gated=True))
    # an empty up list stands for the gate list in non-gated mode
    non_gated_no_up = s.rows(s.run(non_gated=True, ups=[]))

    if os.environ.get("NG_TEST_CORRUPT"):
        # hand check that the comparison bites: one value of the busiest expert off by one bf8 step
        e = max(range(NUM_EXPERTS), key=lambda i: counts[i])
        non_gated[e][counts[e] // 2, 7] += 0.125 * (non_gated[e][counts[e] // 2, 7].abs() + 1)
        logger.warning(f"NG_TEST_CORRUPT: corrupted expert {e} row {counts[e] // 2} col 7")

    # DS_NON_GATED_WIDE_K: the non-gated program spends the freed up-CB L1 on a wider gate K-block, which changes how
    # often the K accumulation rounds to bf16 -- equal to the gated program only up to that rounding, so it is held to
    # the float32 reference below instead.
    wide_k = os.environ.get("DS_NON_GATED_WIDE_K") is not None
    for e in range(NUM_EXPERTS):
        assert gated[e].shape[0] == counts[e]
        if counts[e] == 0:
            continue
        diff = (gated[e].float() - non_gated[e].float()).abs()
        assert torch.equal(non_gated[e], non_gated_no_up[e]), f"expert {e}: non_gated with up_projs=[] differs"
        if wide_k:
            logger.info(
                f"wide K: expert {e} ({counts[e]} rows) differs from gated in {(diff > 0).float().mean().item():.1%} "
                f"of values, max |diff| {diff.max().item()}"
            )
            continue
        assert torch.equal(gated[e], non_gated[e]), (
            f"expert {e} ({counts[e]} rows): non-gated differs from gated in {(diff > 0).sum().item()} values, "
            f"max |diff| {diff.max().item()}"
        )
        assert torch.isfinite(gated[e].float()).all(), f"expert {e}: non-finite output"

    # both programs must also be RIGHT, not just equal: float32 reference on a few experts (incl. the 2-chunk one)
    for e in sorted(range(NUM_EXPERTS), key=lambda i: -counts[i])[:3] + [i for i in range(NUM_EXPERTS) if counts[i]][:1]:
        ref = _reference(s, e)
        ok, pcc = comp_pcc(ref, non_gated[e].float(), 0.99)
        _, pcc_gated = comp_pcc(ref, gated[e].float(), 0.99)
        logger.info(f"expert {e} ({counts[e]} rows): PCC vs float32 reference non-gated {pcc}, gated {pcc_gated}")
        assert ok, f"expert {e}: PCC {pcc} vs float32 reference"
    if not wide_k:
        logger.info(
            f"non-gated == gated bit-exactly on all {sum(counts)} routed rows ({sum(1 for c in counts if c)} experts)"
        )


@pytest.mark.skipif(not is_blackhole(), reason="unified_routed_expert op is Blackhole-only")
@pytest.mark.parametrize(
    "mesh_device, device_params", SINGLE_CHIP_MESH_PARAMS, indirect=["mesh_device", "device_params"]
)
def test_non_gated_rejects_gated_activation(mesh_device, device_params):
    s = _Setup(mesh_device, COUNTS_TYPICAL)
    with pytest.raises(Exception, match="non_gated"):
        ttnn.experimental.deepseek_prefill.unified_routed_expert_moe(
            s.xb,
            s.regions_t,
            s.counts_t,
            s.gidx_t,
            s.gates,
            s.gates,
            s.downs,
            max_dispatched_tokens_per_expert=MAX_TOKENS_PER_EXPERT,
            compute_kernel_config=s.cfg,
            activation=ttnn.RoutedExpertActivation.SituGlu,
            non_gated=True,
        )


@pytest.mark.skipif(not is_blackhole(), reason="unified_routed_expert op is Blackhole-only")
@pytest.mark.parametrize("counts", [COUNTS_SKEWED, COUNTS_TYPICAL], ids=["skewed", "typical"])
@pytest.mark.parametrize(
    "mesh_device, device_params", SINGLE_CHIP_MESH_PARAMS, indirect=["mesh_device", "device_params"]
)
def test_non_gated_perf(mesh_device, device_params, counts):
    s = _Setup(mesh_device, counts)
    iters = int(os.environ.get("NG_PERF_ITERS", "20"))
    try:  # the L1 the op's fitter sizes its blocking against
        base = ttnn.device.GetAllocatorBaseAddress(mesh_device, ttnn.BufferType.L1)
        logger.info(f"L1 allocator base {base}, L1 per core {mesh_device.l1_size_per_core()}")
    except Exception as ex:  # informational only
        logger.info(f"L1 geometry not available: {ex}")
    result = {}
    for non_gated in (False, True):
        for _ in range(3):  # compile + warm the program cache
            ttnn.deallocate(s.run(non_gated))
        ttnn.synchronize_device(mesh_device)
        t0 = time.perf_counter()
        for _ in range(iters):
            ttnn.deallocate(s.run(non_gated))
        ttnn.synchronize_device(mesh_device)
        result[non_gated] = (time.perf_counter() - t0) / iters * 1e3
    writer_mcast = os.environ.get("DS_NO_WRITER_MCAST") is None
    wide_k = os.environ.get("DS_NON_GATED_WIDE_K") is not None
    logger.info(
        f"PERF counts={'skewed' if counts is COUNTS_SKEWED else 'typical'} rows={sum(counts)} "
        f"writer_mcast={writer_mcast} wide_k={wide_k}: gated {result[False]:.3f} ms, non-gated {result[True]:.3f} ms "
        f"({result[False] / result[True]:.2f}x)"
    )
