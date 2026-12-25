# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Flash routed experts on the production flat operator, before dispatch and combine."""
import os

import pytest
import torch

import ttnn
from models.demos.deepseek_v3_d_p.tt.moe_block.flat_gather import flat_weights_module
from models.demos.nemochonk_flash_422b_a24b_preview.reference.model import clamped_relu2
from models.demos.nemochonk_flash_422b_a24b_preview.reference.weights import Checkpoint, RoutedExperts


@pytest.mark.parametrize("device_params", [{"l1_small_size": 0}], indirect=True)
@pytest.mark.parametrize(
    "split_down_k,pin_two,extra,blocks,down_blocks",
    [
        pytest.param(False, False, 0, 0, 0, id="columns"),
        pytest.param(True, False, 0, 0, 0, id="split8"),
        pytest.param(True, True, 0, 0, 0, id="split8-two"),
        pytest.param(True, True, 7, 0, 0, id="split8-residual"),
        pytest.param(True, True, 7, 3, 0, id="split8-prefix"),
        pytest.param(True, True, 32, 3, 0, id="split8-prefix-all"),
        pytest.param(True, False, 0, 0, 7, id="split8-down"),
        pytest.param(True, True, 32, 3, 7, id="split8-halves"),
        pytest.param(True, True, 32, 5, 12, id="split8-wide"),
        pytest.param(True, True, 32, 6, 14, id="split8-both"),
    ],
)
def test_two_projection_experts(device, split_down_k, pin_two, extra, blocks, down_blocks):
    fw = flat_weights_module()
    ckpt = Checkpoint(os.environ["M5_CHECKPOINT"])
    experts = RoutedExperts(ckpt, "layers.5", 512, torch.bfloat16, False)
    weights = [tuple(experts.weight(e, k).T.contiguous() for k in ("w1", "w2")) for e in (0, 511)]
    # Keep all 32 local slots. Alternate two real checkpoint projections across them.
    gids = list(range(31)) + [511]
    # A deliberately large negative correction catches applying the nonlinearity twice,
    # a dropped read or attributing the correction to the load index instead of the slot.
    rows = 32 * fw.KBLK * blocks if blocks else 1536
    deltas = [(-0.25 * pair[0][:rows]).contiguous() for pair in weights] if extra else []
    down_rows = down_blocks * 64
    down_deltas = [
        (-0.5 * pair[1].view(8, 896, 1536)[:, :down_rows]).reshape(-1, 1536) for pair in weights if down_rows
    ]
    # The full two-term case also checks the original checkpoint without any synthetic perturbation.
    checkpoint = None
    if down_blocks == 14:
        from models.demos.nemochonk_flash_422b_a24b_preview.scripts.routed_rounding import round_projection

        def pack(w):
            return round_projection(w.T.contiguous()).T.contiguous()

        checkpoint = weights
        weights = [(pack(a), pack(b)) for a, b in checkpoint]
        deltas = [pack(a.float() - up.float()).bfloat16() for (a, _), (up, _) in zip(checkpoint, weights, strict=True)]
        down_deltas = [
            pack(b.float() - down.float()).bfloat16() for (_, b), (_, down) in zip(checkpoint, weights, strict=True)
        ]
    sources = []
    for slot in range(32):
        up, down = weights[slot % 2]
        source = (up, deltas[slot % 2], down) if slot < extra else (up, down)
        sources.append(source + (down_deltas[slot % 2],) if down_rows else source)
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
            "up_residual_experts": extra,
            "up_residual_k_blocks": blocks,
            "down_residual_k_blocks": down_blocks,
        },
        act="relu2_softcap",
    )
    assert op.lay["nongated"] and op.lay["gate_up_pairs_per_core"] == 4
    assert op.lay["down_ksplit"] == (8 if split_down_k else 1)
    assert op.lay["pin_two_experts"] is pin_two
    assert op.lay["down_residual_k_blocks"] == down_blocks
    assert op.lay["up_residual_k_blocks"] == (blocks or (6 if extra else 0))
    print("Flash expert plan", op.lay["down_core_count"], op.lay["row_tiles_per_sub_block"])

    def quantize(w):
        return ttnn.to_torch(ttnn.from_torch(w, dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT)).float()

    packed = [tuple(quantize(w) for w in pair) for pair in weights]
    packed_deltas = [quantize(d) for d in deltas]
    if down_rows:
        for (_, down), correction in zip(packed, down_deltas, strict=True):
            down.view(8, 896, 1536)[:, :down_rows] += quantize(correction).view(8, down_rows, 1536)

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
            if slot < extra:
                up = up.clone()
                up[:rows] += packed_deltas[slot % 2]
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
            if checkpoint is not None:
                a, b = checkpoint[slot % 2]
                target = clamped_relu2(src @ a.float(), 16.0) @ b.float()
                original_error = (actual - target).norm() / target.norm()
                original_pcc = torch.corrcoef(torch.stack([actual.flatten(), target.flatten()]))[0, 1]
                print("Flash paired checkpoint", slot, n, original_pcc.item(), original_error.item())
                assert original_pcc > 0.99 and original_error < 0.1
    op.close()
    ckpt.close()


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
