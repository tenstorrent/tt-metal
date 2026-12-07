# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

# Reruns the original moe_fused_swiglu tests against the Quasar copy, plus a multi-expert case. The copy binds its own
# RoutedExpertActivation enum, so the swap below translates the original's enum by name.

import pytest
import torch
import ttnn

from models.demos.deepseek_v3_d_p.reference.tt.moe.expert import ACTIVATION_SILU, apply_glu_activation
from tests.ttnn.nightly.unit_tests.operations.experimental.deepseek_prefill.test_moe_fused_swiglu import *  # noqa: F403
from tests.ttnn.utils_for_testing import comp_pcc
from tt_py_test_utils_common.utility_functions import is_blackhole

QUASAR = ttnn.experimental.quasar.deepseek_prefill
QUASAR_ACTIVATION = ttnn._ttnn.operations.experimental.quasar.RoutedExpertActivation


def _quasar_moe_fused_swiglu(*args, activation=ttnn.RoutedExpertActivation.Silu, **kwargs):
    return QUASAR.moe_fused_swiglu(*args, activation=getattr(QUASAR_ACTIVATION, activation.name), **kwargs)


@pytest.fixture(scope="module", autouse=True)
def quasar_moe_fused_swiglu():
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(ttnn.experimental.deepseek_prefill, "moe_fused_swiglu", _quasar_moe_fused_swiglu)
        yield


# Several local experts in one program: each reads its own region of a shared x buffer and writes the same region of
# a shared output, so a wrong per-expert weight (or region) binding shows up as that region's mismatch. The second call
# hits the program cache with every expert's weights rotated to another expert.
@pytest.mark.parametrize("counts", [[96, 0, 300], [256, 67, 128, 32]], ids=["e3", "e4"])
@pytest.mark.skipif(not is_blackhole(), reason="moe_fused_swiglu is Blackhole-only")
def test_moe_fused_swiglu_experts(device, counts):
    emb_dim, hidden_dim, region_rows = 2048, 1024, 320
    torch.manual_seed(0)
    num_experts = len(counts)
    x = torch.randn(num_experts * region_rows, emb_dim)
    weights = [
        [torch.randn(k, n) * 0.02 for k, n in ((emb_dim, hidden_dim), (emb_dim, hidden_dim), (hidden_dim, emb_dim))]
        for _ in range(num_experts)
    ]

    def to_device(tensor, dtype, layout):
        return ttnn.from_torch(tensor, dtype=dtype, layout=layout, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    def uint32_tensor(values):
        return to_device(torch.tensor(values, dtype=torch.int32), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)

    device_weights = [[to_device(w, ttnn.bfloat8_b, ttnn.TILE_LAYOUT) for w in expert] for expert in weights]
    x_device = to_device(x.reshape(1, 1, *x.shape), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)
    counts_device = uint32_tensor(counts)
    idx_device = uint32_tensor(list(range(num_experts)))
    offsets_device = uint32_tensor([e * region_rows for e in range(num_experts)])
    for rotation in range(2):
        order = [(e + rotation) % num_experts for e in range(num_experts)]
        output = to_device(torch.zeros(1, 1, *x.shape), ttnn.bfloat8_b, ttnn.TILE_LAYOUT)
        entries = device.num_program_cache_entries()
        QUASAR.moe_fused_swiglu(
            x_device,
            *([device_weights[e][i] for e in order] for i in range(3)),
            counts_device,
            idx_device,
            input_m_tiles=region_rows // 32,
            core_grid=ttnn.CoreCoord(8, 8),
            output=output,
            expert_region_offsets=offsets_device,
            read_x_at_offset=True,
        )
        if rotation:
            assert device.num_program_cache_entries() == entries
        tt_output = ttnn.to_torch(output)[0, 0].float()
        for e, count in enumerate(counts):
            if count == 0:
                continue
            rows = slice(e * region_rows, e * region_rows + count)
            w_gate, w_up, w_down = weights[order[e]]
            golden = apply_glu_activation(x[rows] @ w_gate, x[rows] @ w_up, activation=ACTIVATION_SILU) @ w_down
            _, pcc = comp_pcc(golden, tt_output[rows])
            assert pcc >= 0.99, f"call {rotation}, expert {e}: PCC {pcc:.6f}"
