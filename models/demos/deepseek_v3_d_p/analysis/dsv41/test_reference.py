# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

import pytest

from models.demos.deepseek_v3_d_p.analysis.dsv41.ops import Work
from models.demos.deepseek_v3_d_p.analysis.dsv41.reference import reference, stage_ns


def test_serving_roles() -> None:
    layers = reference(5120)
    assert len(layers) == 21
    assert [i for i, layer in enumerate(layers) if "ring_indexer_score" in layer] == [2, 8, 14]
    assert [i for i, layer in enumerate(layers) if "engram" in layer] == [1, 14]
    assert sum(dict(layer["ack"].untimed)["acks"] for layer in layers) == 40
    source, reader = layers[8:10]
    assert source["cache"].write_bytes == 143360  # 80 KV and 320 key rows
    assert source["history_new"].write_bytes == 819200
    assert source["history_old"] == Work()
    assert not {"history_old", "history_new", "compress", "cache", "topk_large_indices"} & reader.keys()
    assert reader["sdpa"] == source["sdpa"]
    for layer in layers[:20]:
        assert dict(layer["routed_experts_combine"].untimed)["SiLU"] == 2211840  # 960 picks
    assert layers[20]["cache"].write_bytes == 286720
    assert not {"q_a", "sdpa", "moe_head", "topk_large_indices"} & layers[20].keys()
    assert stage_ns(layers) == pytest.approx(sum(stage_ns([layer]) for layer in layers))
    assert stage_ns(layers, overlap=True) == stage_ns(layers)


def test_replay_keeps_reads_and_protocol() -> None:
    layers = reference(2560, 5120, replay=True)
    assert not any("cache" in layer or "compress" in layer for layer in layers)
    assert layers[8]["history_old"].write_bytes == 819200
    assert layers[8]["history_new"].write_bytes == 409600
    assert layers[8]["unpack_keys"].read_bytes == 92160
    assert "residual_ffn" in layers[19]
    assert layers[20].keys() == {"ack"}


def test_prefetch_deadline_and_contention() -> None:
    # 10 ns of attention with half its DRAM free can hide half a 10 ns transfer.
    table = Work(write_bytes=5120, fabric_bytes=500)
    layers = [{"q_a": Work(flops=6635520, read_bytes=2560), "history_old": table}, {"history_old": table}]
    assert stage_ns(layers) == 30
    assert stage_ns(layers, overlap=True) == 25
    layers[0]["q_a"] = Work(fabric_bytes=500)
    assert stage_ns(layers, overlap=True) == 30
    long = reference(8192, 917504)
    assert stage_ns(long, overlap=True) == stage_ns(long)  # every eligible phase saturates DRAM
    assert stage_ns(long, overlap=True, cores=110) < stage_ns(long, cores=110)


def test_packed_uses_one_lane_per_query_chip() -> None:
    layers = reference(2048, 131072, lanes=4)
    assert layers[8]["history_old"].write_bytes == 20971520
    assert layers[8]["ring_indexer_score"].fabric_bytes == 0
    assert layers[8]["gather_keys"].write_bytes == 9052160
    assert layers[8]["history_new"].write_bytes == 327680
    assert layers[9]["sdpa"].write_bytes == 16777216
    assert len([layer for layer in layers if "moe_tail" in layer]) == 20
    assert reference(2560, devices=16)[8]["cache"].write_bytes == 143360


@pytest.mark.parametrize("tokens,prefix", [(0, 0), (5120, -64), (64, 1), (5119, 0)])
def test_invalid_segments(tokens: int, prefix: int) -> None:
    with pytest.raises(ValueError):
        reference(tokens, prefix)
