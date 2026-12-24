# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Acceptance test for relu2_expert_ffn (frozen once committed).

y[r] = relu(16 * tanh((x[r] @ W1[e]) / 16))^2 @ W2[e] for r in each expert's region; rows outside every region are
don't-care. The reference runs in fp32 on the device's own (bfloat8_b-dequantized) weights and the bf16 x.
"""

import pytest
import torch
import ttnn

from eval.metrics import check_output
from ttnn.operations.relu2_expert_ffn import relu2_expert_ffn

N_EXPERTS = 16
TOLERANCE = (0.995, 0.06)  # PCC >=, relative RMS <= (task precision contract)


def region_offsets(counts):
    offs, o = [], 0
    for c in counts:
        offs.append(o)
        o += -(-int(c) // 32) * 32
    return offs, max(o, 32)


def pytorch_reference(x, w1s, w2s, counts, offs):
    y = torch.zeros(x.shape[0], w2s[0].shape[1], dtype=torch.float32)
    for e, (o, c) in enumerate(zip(offs, counts)):
        if c == 0:
            continue
        h = x[o : o + c].float() @ w1s[e]
        a = torch.relu(16.0 * torch.tanh(h / 16.0)) ** 2
        y[o : o + c] = a @ w2s[e]
    return y


def _run(device, L, I, counts):
    torch.manual_seed(42)
    offs, R = region_offsets(counts)
    x = torch.randn(R, L, dtype=torch.float32).to(torch.bfloat16)
    w1_dev, w2_dev, w1_ref, w2_ref = [], [], [], []
    for _ in range(N_EXPERTS):
        a = (torch.randn(L, I) / L**0.5).to(torch.bfloat16)
        b = (torch.randn(I, L) / I**0.5 * 4.0).to(torch.bfloat16)
        ta = ttnn.from_torch(
            a, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )
        tb = ttnn.from_torch(
            b, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )
        w1_dev.append(ta)
        w2_dev.append(tb)
        w1_ref.append(ttnn.to_torch(ta).float())
        w2_ref.append(ttnn.to_torch(tb).float())

    tx = ttnn.from_torch(
        x, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    t_off = ttnn.from_torch(
        torch.tensor(offs, dtype=torch.int32),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    t_cnt = ttnn.from_torch(
        torch.tensor(counts, dtype=torch.int32),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )

    expected = pytorch_reference(x, w1_ref, w2_ref, counts, offs)
    out = relu2_expert_ffn(tx, t_off, t_cnt, w1_dev, w2_dev)

    got = ttnn.to_torch(out).float().reshape(R, L)
    inside = torch.zeros(R, dtype=torch.bool)
    for o, c in zip(offs, counts):
        inside[o : o + c] = True
    expected = torch.where(inside[:, None], expected, got)
    check_output(
        out,
        expected,
        shape=[R, L],
        dtype=ttnn.bfloat8_b,
        expected_layout=ttnn.TILE_LAYOUT,
        tolerance=TOLERANCE,
        input_dtype=ttnn.bfloat16,
    )


@pytest.mark.parametrize(
    "L,I,counts",
    [
        # one tile-row per expert (single-tile row blocks)
        pytest.param(256, 512, [32] * 16, id="small_one_tile_row_each"),
        # ragged counts, empty experts, partial tiles
        pytest.param(256, 512, [0, 5, 32, 0, 61, 0, 0, 1, 64, 33, 0, 0, 7, 97, 0, 0], id="small_ragged"),
        # model dims, non-square weights, one tile-row per expert
        pytest.param(1536, 7168, [32] * 16, id="model_one_tile_row_each"),
        # model dims, multi-chunk hot expert (several row blocks) + idle experts
        pytest.param(1536, 7168, [300, 0, 45, 0, 0, 0, 130, 0, 0, 0, 0, 0, 0, 0, 0, 64], id="model_hot_multi_chunk"),
    ],
)
def test_relu2_expert_ffn(device, L, I, counts):
    _run(device, L, I, counts)
