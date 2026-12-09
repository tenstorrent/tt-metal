# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Host checks of the weight-sync wire format shared by HostWeightBridge and ThreadedWeightBridge."""

from __future__ import annotations

import copy
import json
from types import SimpleNamespace

import pytest

import ttnn
from ttml.trainers.grpo_trainer.remote_rollout import weight_wire

TP = 4
MESH = [1, TP]
NUM_LAYERS = 2
# The tensor dim TP shards for each HF weight name, as TTTRolloutSampler checks it.
SHARD_DIM = {"q_proj": 2, "k_proj": 2, "v_proj": 2, "gate_proj": 2, "up_proj": 2, "lm_head": 2, "embed_tokens": 2}
SHARD_DIM.update({"o_proj": 3, "down_proj": 3})


def fake_tensor(shape, shard_dims=()):
    placements = [ttnn.PlacementReplicate()] + [ttnn.PlacementShard(d) for d in shard_dims]
    return SimpleNamespace(
        shape=list(shape),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        tensor_topology=lambda: SimpleNamespace(placements=lambda: placements),
    )


def tiny_tp_llama_dict():
    """Per-device shapes of a two-layer Llama with hidden 128 and 2 KV heads on a [1, 4] mesh."""
    weights = {
        "model.norm.weight": fake_tensor([1, 1, 1, 128]),
        "lm_head.weight": fake_tensor([1, 1, 64, 128], [2]),
        "model.embed_tokens.weight": fake_tensor([1, 1, 64, 128], [2]),
    }
    for i in range(NUM_LAYERS):
        p = f"model.layers.{i}"
        weights.update(
            {
                f"{p}.input_layernorm.weight": fake_tensor([1, 1, 1, 128]),
                f"{p}.post_attention_layernorm.weight": fake_tensor([1, 1, 1, 128]),
                f"{p}.self_attn.q_proj.weight": fake_tensor([1, 1, 32, 128], [2]),
                f"{p}.self_attn.k_proj.weight": fake_tensor([1, 1, 16, 128], [2]),
                f"{p}.self_attn.v_proj.weight": fake_tensor([1, 1, 16, 128], [2]),
                f"{p}.self_attn.o_proj.weight": fake_tensor([1, 1, 128, 32], [3]),
                f"{p}.mlp.gate_proj.weight": fake_tensor([1, 1, 64, 128], [2]),
                f"{p}.mlp.up_proj.weight": fake_tensor([1, 1, 64, 128], [2]),
                f"{p}.mlp.down_proj.weight": fake_tensor([1, 1, 128, 64], [3]),
            }
        )
    return weights


def valid_manifest():
    return weight_wire.build_manifest(tiny_tp_llama_dict(), MESH, weight_version=7)


def test_build_manifest_replicated_entry_fields():
    entry = weight_wire.build_manifest({"n": fake_tensor([1, 1, 1, 128])}, MESH)["entries"][0]
    assert entry == {
        "key": "n",
        "placement": "replicated",
        "shape": [1, 1, 1, 128],
        "dtype": "BFLOAT16",
        "layout": "TILE",
    }


def test_build_manifest_sharded_entry_fields():
    entry = weight_wire.build_manifest({"q": fake_tensor([1, 1, 32, 128], [2])}, MESH)["entries"][0]
    assert entry == {
        "key": "q",
        "placement": "sharded",
        "shard_dim": 2,
        "shard_shape": [1, 1, 32, 128],
        "shards": [{"coord": [0, d]} for d in range(TP)],
        "dtype": "BFLOAT16",
        "layout": "TILE",
    }


def test_build_manifest_keeps_extra_fields():
    manifest = valid_manifest()
    assert manifest["weight_version"] == 7 and manifest["mesh_shape"] == MESH


def test_manifest_of_a_tp_dict_round_trips():
    manifest = weight_wire.read_manifest(json.dumps(valid_manifest()).encode("utf-8"), [SimpleNamespace(shape=MESH)])
    keys = [e["key"] for e in manifest["entries"]]
    assert keys == sorted(keys) and len(keys) == 3 + 9 * NUM_LAYERS
    messages = 0
    for e in manifest["entries"]:
        want = SHARD_DIM.get(e["key"].rsplit(".", 2)[-2])
        assert e.get("shard_dim") == want, e["key"]
        messages += len(e["shards"]) if e["placement"] == "sharded" else 1
    assert messages == TP * (2 + 7 * NUM_LAYERS) + (1 + 2 * NUM_LAYERS)


def test_manifest_without_tp_is_all_replicated():
    weights = {"a": fake_tensor([1, 1, 64, 128]), "b": fake_tensor([1, 1, 1, 128])}
    manifest = weight_wire.build_manifest(weights, [1, 1])
    assert [e["placement"] for e in manifest["entries"]] == ["replicated", "replicated"]
    weight_wire.check_manifest(manifest, [1, 1])


def _sharded(manifest):
    return next(e for e in manifest["entries"] if e["placement"] == "sharded")


def _replicated(manifest):
    return next(e for e in manifest["entries"] if e["placement"] == "replicated")


BAD_MANIFESTS = {
    "placement missing": lambda m: _replicated(m).pop("placement"),
    "placement unknown": lambda m: _sharded(m).update(placement="split"),
    "replicated with shard_dim": lambda m: _replicated(m).update(shard_dim=2),
    "replicated with shard_shape": lambda m: _replicated(m).update(shard_shape=[1, 1, 1, 32]),
    "replicated with shards": lambda m: _replicated(m).update(shards=[{"coord": [0, 0]}]),
    "replicated without shape": lambda m: _replicated(m).pop("shape"),
    "sharded with shape": lambda m: _sharded(m).update(shape=[1, 1, 64, 128]),
    "sharded without shard_dim": lambda m: _sharded(m).pop("shard_dim"),
    "sharded without shard_shape": lambda m: _sharded(m).pop("shard_shape"),
    "sharded without shards": lambda m: _sharded(m).pop("shards"),
    "shard_dim -1": lambda m: _sharded(m).update(shard_dim=-1),
    "shard_dim 4": lambda m: _sharded(m).update(shard_dim=4),
    "shard_dim string": lambda m: _sharded(m).update(shard_dim="2"),
    "shard_dim bool": lambda m: _sharded(m).update(shard_dim=True),
    "repeated coord": lambda m: _sharded(m)["shards"].__setitem__(1, {"coord": [0, 0]}),
    "missing coord": lambda m: _sharded(m)["shards"].pop(),
    "coord outside the submesh": lambda m: _sharded(m)["shards"].__setitem__(3, {"coord": [0, 4]}),
    "mesh_shape mismatch": lambda m: m.update(mesh_shape=[1, 2]),
    "extra field": lambda m: _sharded(m).update(split_dim=2),
}


@pytest.mark.parametrize("case", BAD_MANIFESTS)
def test_check_manifest_refuses(case, expect_error):
    manifest = copy.deepcopy(valid_manifest())
    BAD_MANIFESTS[case](manifest)
    with expect_error(RuntimeError, "WeightBridge: "):
        weight_wire.check_manifest(manifest, MESH)


def test_shard_dim_refuses_two_shard_axes(expect_error):
    tensor = fake_tensor([1, 1, 32, 32])
    tensor.tensor_topology = lambda: SimpleNamespace(
        placements=lambda: [ttnn.PlacementShard(2), ttnn.PlacementShard(3)]
    )
    with expect_error(ValueError, "sharded on more than one mesh axis"):
        weight_wire.shard_dim("w", tensor)


def test_entry_messages_read_every_shard_on_the_queue_without_blocking(monkeypatch):
    calls = []
    mesh = SimpleNamespace(shape=[1, 2])
    tensor = SimpleNamespace(
        cpu_shards=lambda coords, blocking, cq_id: calls.append(
            ("cpu_shards", [tuple(c) for c in coords], blocking, cq_id)
        )
        or ["c0", "c1"],
        device=lambda: mesh,
    )
    monkeypatch.setattr(ttnn, "record_event", lambda m, cq_id: calls.append(("record", m, cq_id)) or "E1")
    monkeypatch.setattr(ttnn, "event_synchronize", lambda event: calls.append(("synchronize", event)))
    monkeypatch.setattr(ttnn, "to_torch", lambda chunk: calls.append(("to_torch", chunk)) or chunk)
    monkeypatch.setattr(weight_wire, "torch_save_bytes", lambda t: t.encode())
    entry = {"placement": "sharded", "shards": [{"coord": [0, 0]}, {"coord": [0, 1]}]}

    assert list(weight_wire.entry_messages(tensor, entry, cq_id=1)) == [b"c0", b"c1"]
    assert calls == [
        ("cpu_shards", [(0, 0), (0, 1)], False, 1),
        ("record", mesh, 1),
        ("synchronize", "E1"),
        ("to_torch", "c0"),
        ("to_torch", "c1"),
    ]
