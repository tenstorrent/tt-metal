# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

import pytest

from models.demos.deepseek_v3_d_p.analysis.dsv41.layouts import scenario
from models.demos.deepseek_v3_d_p.analysis.dsv41.reference import reference


def test_dj_and_whole_row_control() -> None:
    dj = scenario(5120)
    assert dj.stages[0].layers == reference(5120)
    assert dj.latency_ns == dj.interval_ns == dj.early_latency_ns
    assert dj.handoff_bytes == 0
    control = scenario(5120, tp=1).stages[0]
    assert control.layers[0]["q_b"] == dj.stages[0].layers[0]["q_b"]
    assert control.layers[0]["moe_head"].fabric_bytes == 0
    assert control.weight_bytes > dj.stages[0].weight_bytes
    # 40 snapshots, 400 BF16 KV and 1600 replicated 192-byte keys per chip.
    assert control.slot_bytes == 5959680


def test_head_groups_and_skew() -> None:
    whole = scenario(5120, tp=1).stages[0]
    split = scenario(5120, tp=4).stages[0]
    layer = split.layers[2]
    assert split.weight_bytes < whole.weight_bytes
    assert layer["q_b"].flops == whole.layers[2]["q_b"].flops
    assert layer["q_b"].read_bytes < whole.layers[2]["q_b"].read_bytes
    assert layer["output_scatter"].fabric_bytes == 4915200
    assert layer["reader_gather"].fabric_bytes == 1474560
    assert split.layers[3]["reader_gather"].fabric_bytes == 491520
    assert layer["topk_large_indices"] == whole.layers[2]["topk_large_indices"]
    hot = scenario(5120, tp=4, skew=2).stages[0]
    assert hot.weight_bytes == split.weight_bytes
    assert hot.layers[2]["routed_experts_combine"].flops == 2 * layer["routed_experts_combine"].flops
    assert hot.ns > split.ns


@pytest.mark.parametrize("tp", [1, 2, 4, 8])
@pytest.mark.parametrize("cut", [8, 10, 14])
def test_pipeline(tp: int, cut: int) -> None:
    run = scenario(5120, tp=tp, cut=cut)
    a, b = run.stages
    assert (len(a.layers), len(b.layers)) == (cut, 21 - cut)
    assert "compress" in b.layers[-1]
    assert run.interval_ns == max(a.ns, b.ns) + run.handoff_ns
    assert run.latency_ns == a.ns + b.ns + run.handoff_ns
    assert run.handoff_ns == run.handoff_bytes / 200
    assert run.latency_ns == run.early_latency_ns
    assert run.unsupported
    # Twice the per-chip authoritative cache of DJ. Snapshots stay replicated.
    assert a.slot_bytes + b.slot_bytes == 6676480


def test_cut_state_and_prefetch_deadline() -> None:
    source = scenario(8192, 917504, tp=1, cut=8, overlap=True)
    assert source.early_latency_ns < source.latency_ns
    assert source.interval_ns <= scenario(8192, 917504, tp=1, cut=8).interval_ns
    cross = scenario(5120, 5120, tp=1, cut=10)
    intact = scenario(5120, 5120, tp=1, cut=8)
    engram = scenario(5120, 5120, tp=1, cut=14)
    assert intact.handoff_bytes - engram.handoff_bytes == 50 * 2**20  # pending FFN
    assert cross.handoff_bytes - intact.handoff_bytes == 15 * 2**20  # top-k + two chunks of KV
    reader = cross.stages[1].layers[0]
    assert reader["forwarded_history"].write_bytes == 1638400
    assert "topk_large_indices" not in reader
    assert cross.latency_ns == cross.early_latency_ns


def test_residency_and_capacity() -> None:
    loaded = scenario(2048, 131072, lanes=4, slots=6)
    stage = loaded.stages[0]
    # 17 full 8192-token chunks, 10880 KV rows, 43520 keys and 40 snapshots.
    assert stage.slot_bytes == 24_739_840
    assert not scenario(2048, 131072, lanes=4, slots=6, capacity_bytes=stage.total_bytes).unsupported
    assert stage.slot_ceiling(stage.total_bytes) == 6
    replay = scenario(2048, 131072, lanes=4, slots=6, replay=True)
    assert replay.stages[0].weight_bytes == stage.weight_bytes
    assert replay.stages[0].slot_bytes == stage.slot_bytes
    assert not loaded.unsupported
    assert scenario(2048, 131072, lanes=4, slots=6, capacity_bytes=stage.total_bytes - 1).unsupported
    assert "stripe" in scenario(2560, tp=1).unsupported[0]


@pytest.mark.parametrize(
    "options",
    [
        dict(tp=3),
        dict(cut=8),
        dict(tp=1, cut=9),
        dict(skew=33),
        dict(slots=3, lanes=4),
        dict(tp=8, cut=8, lanes=4),
        dict(capacity_bytes=0),
    ],
)
def test_invalid_layout(options: dict) -> None:
    with pytest.raises(ValueError):
        scenario(5120, **options)
