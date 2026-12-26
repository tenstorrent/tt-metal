# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Flash routed experts on the production flat operator, before dispatch and combine."""
import os

import pytest
import torch

import ttnn
from models.demos.deepseek_v3_d_p.tt.moe_block.flat_gather import flat_weights_module
from models.demos.nemochonk_flash_422b_a24b_preview.reference.model import NemoChonkReference, clamped_relu2
from models.demos.nemochonk_flash_422b_a24b_preview.tt.routed_weights import CheckpointExperts


@pytest.mark.parametrize("device_params", [{"l1_small_size": 0}], indirect=True)
@pytest.mark.parametrize(
    "split_down_k,pin_two",
    [
        pytest.param(False, False, id="columns"),
        pytest.param(True, False, id="split8"),
        pytest.param(True, True, id="split8-two"),
    ],
)
def test_two_projection_experts(device, request, split_down_k, pin_two):
    fw = flat_weights_module()
    ref = NemoChonkReference(
        {"paths.hf": os.environ["M5_CHECKPOINT"], "reference.weight_dtype": "bfloat16"}, layers=[5]
    )
    request.addfinalizer(ref.ckpt.close)
    experts = CheckpointExperts(ref.w[5])
    weights = [tuple(experts.weight(e, k).T.contiguous() for k in ("w1", "w2")) for e in (0, 511)]
    # Keep all 32 local slots. Alternate two real checkpoint projections across them.
    gids = list(range(31)) + [511]
    sources = weights * 16
    op = fw.FlatRoutedExpert(
        device,
        [sources],
        m=2560,
        H=1536,
        I=7168,
        gids=[gids],
        n_global=512,
        layout={
            "relu2_softcap": True,
            "split_down_k": split_down_k,
            "pin_two_experts": pin_two,
        },
        act="relu2_softcap",
    )
    assert op.lay["nongated"] and op.lay["gate_up_pairs_per_core"] == 4
    assert op.lay["down_ksplit"] == (8 if split_down_k else 1)
    assert op.lay["pin_two_experts"] is pin_two
    print("Flash expert plan", op.lay["down_core_count"], op.lay["row_tiles_per_sub_block"])

    def quantize(w):
        return ttnn.to_torch(ttnn.from_torch(w, dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT)).float()

    packed = [tuple(quantize(w) for w in pair) for pair in weights]

    def upload(t, dt):
        return ttnn.from_torch(t, device=device, dtype=dt, layout=ttnn.ROW_MAJOR_LAYOUT)

    generator = torch.Generator().manual_seed(522)
    # One cached program must drain its partials across changing schedules.
    # Cross the 4x pin threshold, flip the hot expert, idle and then resume.
    schedules = [(33, 117), (129, 1), (384, 1), (385, 1), (31, 2257)]
    if split_down_k:
        # Hold the first long run steady as the second crosses four 128-row
        # blocks. Reverse them and return to a single long run after idle.
        schedules.extend([(1000, 384, 1, 3, 33, 97), (1000, 385, 1, 3, 33, 97), (545, 1000, *([4] * 13), 3)])
    for schedule in [*schedules, (0, 0), (2560, 0), (1, 1)]:
        x = torch.randn(2560, 1536, generator=generator).bfloat16()
        counts = torch.zeros(1, 512, dtype=torch.int32)
        regions = torch.zeros_like(counts)
        offset = 0
        checks = []
        for slot, n in zip([0, 31, *range(1, len(schedule) - 1)], schedule, strict=True):
            if not n:
                continue
            assert offset + n <= x.shape[0]
            if slot == 31:
                x[offset : offset + n] *= 32
            counts[0, gids[slot]], regions[0, gids[slot]] = n, offset
            checks.append((slot, offset, n))
            offset += ((n + 31) // 32) * 32
        y = ttnn.to_torch(
            op(
                upload(x, ttnn.bfloat16),
                upload(counts, ttnn.uint32),
                upload(regions, ttnn.uint32),
                y_row_major=True,
                down_fp32=True,
                math_fidelity=0,
            )
        ).float()
        for slot, offset, n in checks:
            up, down = packed[slot % 2]
            src = x[offset : offset + n].float()
            projected = src @ up
            if slot == 31:
                assert projected.abs().max() > 16
            expected = clamped_relu2(projected, 16.0) @ down
            actual = y[offset : offset + n]
            pcc = torch.corrcoef(torch.stack([actual.flatten(), expected.flatten()]))[0, 1]
            error = (actual - expected).norm() / expected.norm()
            print("Flash expert", offset, n, pcc.item(), error.item())
            assert pcc > 0.99 and error < 0.1
    op.close()


@pytest.mark.parametrize("device_params", [{"l1_small_size": 0}], indirect=True)
@pytest.mark.parametrize("bf16", [False, True], ids=["split8-bfp8", "columns-bf16"])
def test_flat_expert_activation(device, bf16):
    """Keep W1 and W2 exact in BFP4_B so only the activation and intermediate formats contribute."""
    rows, hidden = 2560, 1536
    # Split-K requires BFP8_B X and H. A narrower column plan fits both BF16 buffers
    # in L1 and runs the same four up tiles per worker. Only the first 1536 lanes are live.
    intermediate = 5120 if bf16 else 7168
    up = torch.zeros((hidden, intermediate), dtype=torch.bfloat16)
    up[:, :hidden].fill_diagonal_(1)
    pair = up, up.T.contiguous()
    layout = dict(relu2_softcap=True, split_down_k=not bf16, pin_two_experts=not bf16, x_bf16=bf16, h_bf16=bf16)
    op = flat_weights_module().FlatRoutedExpert(
        device,
        [[pair] * 32],
        m=rows,
        H=hidden,
        I=intermediate,
        gids=[list(range(32))],
        n_global=512,
        layout=layout,
        act="relu2_softcap",
    )
    try:
        assert op.lay["gate_up_pairs_per_core"] == 4
        assert op.lay["down_ksplit"] == (1 if bf16 else 8)
        # Test small signals independently so saturated rows cannot hide their error.
        x = torch.randn(rows, hidden, generator=torch.Generator().manual_seed(4444))
        for part, scale in zip(x.chunk(5), (32.0, 4.0, 0.125, 0.008, 1.0), strict=True):
            part.mul_(scale)
        x[-512:] = torch.linspace(-32, 32, hidden)
        x = x.bfloat16()
        counts = torch.zeros(1, 512, dtype=torch.int32)
        counts[0, 0] = rows

        def upload(t, dtype):
            return ttnn.from_torch(t, device=device, dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT)

        output = op(
            upload(x, ttnn.bfloat16),
            upload(counts, ttnn.uint32),
            upload(torch.zeros_like(counts), ttnn.uint32),
            y_row_major=True,
            down_fp32=True,
            # The BF16 diagnostic needs two exact identity matmuls. Keep production on LoFi.
            math_fidelity=4 if bf16 else 0,
        )
        actual = ttnn.to_torch(output).float()
        expected = clamped_relu2(x.float(), 16.0)
        assert torch.isfinite(actual).all() and torch.all(actual >= 0)
        assert torch.count_nonzero(actual[x <= 0]) == 0
        for y, ref in zip(actual.chunk(5), expected.chunk(5), strict=True):
            error = (y - ref).norm() / ref.norm()
            print("Flash activation", bf16, ref.max().item(), error.item())
            assert error < (0.006 if bf16 else 0.03)
    finally:
        op.close()
