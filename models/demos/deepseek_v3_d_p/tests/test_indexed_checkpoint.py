# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""Host contracts for the indexed shard reader and its existing callers."""

import json
import os
import shutil
from types import SimpleNamespace
from unittest.mock import Mock

import torch
from safetensors.torch import save_file

from models.demos.deepseek_v3_d_p.utils import checkpoint


def write_shards(root, shards):
    index = {}
    for shard, tensors in shards.items():
        save_file(tensors, root / shard)
        index.update(dict.fromkeys(tensors, shard))
    (root / checkpoint.CHECKPOINT_INDEX).write_text(json.dumps({"weight_map": index}))


def test_aliases_open_only_requested_shards_once(tmp_path, monkeypatch):
    write_shards(
        tmp_path,
        {
            "a": {"left": torch.tensor([1]), "right": torch.tensor([2])},
            "b": {"scale": torch.tensor([3.0], dtype=torch.bfloat16)},
            "unused": {"other": torch.tensor([4])},
        },
    )
    opened = Mock(wraps=checkpoint.safe_open)
    monkeypatch.setattr(checkpoint, "safe_open", opened)
    values = checkpoint.load_tensors(tmp_path, {"a": "left", "s": "scale", "b": "right", "again": "left"})
    assert sorted(call.args[0].name for call in opened.call_args_list) == ["a", "b"]
    assert {k: t.item() for k, t in values.items()} == {"a": 1, "s": 3, "b": 2, "again": 1}
    assert values["s"].dtype == torch.bfloat16


def test_missing_key_precedes_shard_io(tmp_path, expect_error):
    (tmp_path / checkpoint.CHECKPOINT_INDEX).write_text(json.dumps({"weight_map": {"a": "unavailable"}}))
    with expect_error(ValueError, "absent.weight"):
        checkpoint.load_tensors(tmp_path, {"present": "a", "alias": "absent.weight"})


def test_replace_index_preserving_mtime(tmp_path, monkeypatch):
    write_shards(tmp_path, {"a": {"w": torch.tensor([1])}})
    save_file({"w": torch.tensor([2])}, tmp_path / "b")
    index = tmp_path / checkpoint.CHECKPOINT_INDEX
    replacement = tmp_path / "replacement"
    replacement.write_text(json.dumps({"weight_map": {"w": "b"}}))
    os.utime(replacement, ns=(index.stat().st_atime_ns, index.stat().st_mtime_ns))
    reads = Mock(wraps=json.load)
    monkeypatch.setattr(json, "load", reads)
    assert set(checkpoint.checkpoint_keys(tmp_path)) == {"w"}
    assert checkpoint.load_tensors(tmp_path, {"x": "w"})["x"].item() == 1
    assert reads.call_count == 1
    replacement.replace(index)
    assert checkpoint.load_tensors(tmp_path, {"x": "w"})["x"].item() == 2
    assert reads.call_count == 2


def test_kimi_expert_aliases(tmp_path):
    from models.demos.deepseek_v3_d_p.tt.kimi_k3.weights import load_routed_expert_weights

    p = "language_model.model.layers.3.block_sparse_moe.experts.0."
    write_shards(tmp_path, {"experts": {f"{p}w{i}.weight": torch.tensor([i]) for i in (1, 2, 3)}})
    (expert,) = load_routed_expert_weights(tmp_path, 3, 1)
    assert {k: t.item() for k, t in expert.items()} == {"gate_proj": 1, "up_proj": 3, "down_proj": 2}


def test_glm_router_and_shared_expert(tmp_path, monkeypatch):
    from models.demos.deepseek_v3_d_p.tt.runners.adapters.glm_5_3 import GLM53Adapter

    prefix = "model.layers.2.mlp."
    gate = prefix + "gate.weight"
    write_shards(
        tmp_path,
        {
            "router": {
                gate: torch.tensor([[2.0]]).to(torch.float8_e4m3fn),
                prefix + "gate.e_score_correction_bias": torch.tensor([1.0]),
            },
            "shared": {
                prefix + f"shared_experts.{name}_proj.weight": torch.tensor([[float(i)]])
                for i, name in enumerate(("gate", "up", "down"), 1)
            },
            "scale": {gate + "_scale_inv": torch.tensor([[3.0]])},
        },
    )
    monkeypatch.setenv("GLM53_HF_MODEL", str(tmp_path))
    cfg = SimpleNamespace(quantization_config={"weight_block_size": [1, 1]})
    result = GLM53Adapter().moe_block_nonrouted_weights(2, cfg)
    assert {k: t.item() for k, t in result.items()} == {
        "router_weight": 6,
        "router_bias": 1,
        "gate": 1,
        "up": 2,
        "down": 3,
    }


def test_glm54_mxfp8_scales_are_biased_exponents_per_row_and_32_columns(tmp_path):
    from models.demos.deepseek_v3_d_p.reference.glm_5_4.checkpoint import GLM54Checkpoint

    key = "model.language_model.layers.0.self_attn.q_a_proj.weight"
    # The first element and scale are from the published GLM-5.4 checkpoint.
    payload = torch.ones(2, 64)
    payload[0, 0] = -288
    write_shards(
        tmp_path,
        {
            "weights": {key: payload.to(torch.float8_e4m3fn)},
            "scales": {key + "_scale_inv": torch.tensor([[112, 127], [128, 126]], dtype=torch.uint8)},
        },
    )
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "model_type": "glm_loop",
                "text_config": {},
                "quantization_config": {"quant_method": "mxfp8", "scale_fmt": "ue8m0", "weight_block_size": [1, 32]},
            }
        )
    )
    weight = GLM54Checkpoint(tmp_path).tensors({"w": key})["w"]
    assert weight.dtype == torch.bfloat16
    assert weight[0, [0, 31, 32]].tolist() == [-0.0087890625, 2**-15, 1.0]
    assert weight[1, [0, 31, 32]].tolist() == [2.0, 2.0, 0.5]


def test_glm54_bf16_preserves_native_weights_and_fp32_router_bias(tmp_path):
    from models.demos.deepseek_v3_d_p.reference.glm_5_4.checkpoint import GLM54Checkpoint

    (tmp_path / "config.json").write_text(json.dumps({"model_type": "glm_loop", "text_config": {"dtype": "bfloat16"}}))
    gate = torch.tensor([[1.125]], dtype=torch.bfloat16)
    bias = torch.tensor([1.0001], dtype=torch.float32)
    names = {"gate": "mlp.gate.weight", "bias": "mlp.gate.e_score_correction_bias"}
    write_shards(tmp_path, {"weights": {names["gate"]: gate, names["bias"]: bias}})
    source = GLM54Checkpoint(tmp_path)
    torch.testing.assert_close(source.tensors(names), {"gate": gate, "bias": bias}, rtol=0, atol=0)
    cast = source.tensors(names, dtype=torch.float32)
    torch.testing.assert_close(cast, {"gate": gate.float(), "bias": bias}, rtol=0, atol=0)


def test_glm54_bf16_rejects_quantized_weights(tmp_path, expect_error):
    from models.demos.deepseek_v3_d_p.reference.glm_5_4.checkpoint import GLM54Checkpoint

    config = {"model_type": "glm_loop", "text_config": {"dtype": "bfloat16"}}
    (tmp_path / "config.json").write_text(json.dumps(config))
    weights = {"w": torch.ones(1, 32).to(torch.float8_e4m3fn)}
    write_shards(tmp_path, {"weights": weights})
    with expect_error(ValueError, "unexpected torch.float8"):
        GLM54Checkpoint(tmp_path).tensors({"w": "w"}, dtype=torch.float32)
    weights["w_scale_inv"] = torch.tensor([[127]], dtype=torch.uint8)
    write_shards(tmp_path, {"weights": weights})
    with expect_error(ValueError, "Unexpected quantization scales"):
        GLM54Checkpoint(tmp_path)
    for quant in (
        {"quant_method": "fp8"},
        {"quant_method": "mxfp8", "scale_fmt": "ue8m0", "weight_block_size": [128, 128]},
    ):
        (tmp_path / "config.json").write_text(json.dumps({**config, "quantization_config": quant}))
        with expect_error(ValueError, "Expected a GLM-5.4"):
            GLM54Checkpoint(tmp_path)


def test_glm54_cache_matches_checkpoint_contents_across_copies(tmp_path, expect_error):
    from models.demos.deepseek_v3_d_p.reference.glm_5_4.checkpoint import GLM54Checkpoint

    original = tmp_path / "original"
    original.mkdir()
    write_shards(original, {"weights.safetensors": {"w": torch.ones(2)}})
    (original / "config.json").write_text(
        json.dumps(
            {
                "model_type": "glm_loop",
                "text_config": {},
                "quantization_config": {"quant_method": "mxfp8", "scale_fmt": "ue8m0", "weight_block_size": [1, 32]},
            }
        )
    )
    source = GLM54Checkpoint(original)
    identity = source.generation()
    source.assert_generation(identity)
    copied = tmp_path / "copy"
    shutil.copytree(original, copied)
    replica = GLM54Checkpoint(copied)
    replica.assert_generation(identity)
    shard = copied / "weights.safetensors"
    with shard.open("r+b") as stream:
        stream.seek(-1, 2)
        stream.write(b"\0")
    with expect_error(ValueError, "checkpoint weights.safetensors differs"):
        replica.assert_generation(identity)


def test_glm54_mxfp8_fp64_and_invalid_scales(tmp_path, expect_error):
    from models.demos.deepseek_v3_d_p.reference.glm_5_4.checkpoint import GLM54Checkpoint

    key = "model.language_model.layers.78.eh_proj.weight"
    config = {
        "model_type": "glm_loop",
        "text_config": {"num_hidden_layers": 78},
        "quantization_config": {"quant_method": "mxfp8", "scale_fmt": "ue8m0", "weight_block_size": [1, 32]},
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    payload = torch.ones(2, 64)
    payload[1, 0] = 448

    def read(scales):
        write_shards(tmp_path, {"params": {key: payload.to(torch.float8_e4m3fn), key + "_scale_inv": scales}})
        return GLM54Checkpoint(tmp_path).tensors({"eh_proj": key}, dtype=torch.float64)["eh_proj"]

    scales = torch.tensor([[126, 127], [254, 128]], dtype=torch.uint8)
    result = read(scales)
    assert result.dtype == torch.float64
    assert result[:, [31, 32]].tolist() == [[0.5, 1.0], [2.0**127, 2.0]]
    assert result[1, 0].item() == 448 * 2.0**127
    scales[1, 1] = 255
    assert read(scales)[1, 32:].isnan().all()
    for bad in (scales[:1].clone(), scales.float()):
        with expect_error(ValueError, "UE8M0"):
            read(bad)
