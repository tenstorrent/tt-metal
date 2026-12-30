# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Host-only checks of ModelArgs.weight_cache_is_complete for the batched dense MoE weights (dense_moe=True).

A marker that records the dense MoE weight set is not enough: the dense_decode_* cache files of every layer must be
there too, else the HF weights load so the build writes them (CI's shared cache, 2026-11-24: a marker with the set and
no files made the batched model fail in ttnn.as_tensor(None, ...)). No device is needed.
"""

import json
import types

from models.demos.gpt_oss.tt.model_config import ModelArgs

N_LAYERS = 2


def _args(monkeypatch, cache_path):
    args = ModelArgs.__new__(ModelArgs)  # no mesh device: only what the check reads
    args.model_name = "gpt-oss-20b"
    args.n_layers = N_LAYERS
    args.hf_config = types.SimpleNamespace(intermediate_size=2880)  # gpt-oss-20b: 720 per device at TP 4, padded 736
    monkeypatch.setattr(ModelArgs, "weight_cache_path", lambda self, dtype: cache_path)
    monkeypatch.setattr(ModelArgs, "_routed_prefill_weights_version", lambda self, *_: None)
    monkeypatch.delenv("GPT_OSS_FORCE_MODEL_LOAD", raising=False)
    for name in ModelArgs.DENSE_SETTING_VARS:  # the GPTQ dense weights are a marker setting: none here
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv("GPT_OSS_DECODE_SPLIT_ROUND_DIR", raising=False)  # checkpoint dense MoE weights
    return args


def _dense_moe_entry():
    """The dense MoE entry a build writes in the marker (ModelArgs._dense_moe_decode_version)."""
    return ModelArgs._dense_moe_decode_version(ModelArgs.__new__(ModelArgs))


def _marker(cache_path, dense_moe):
    (cache_path / ModelArgs.WEIGHT_CACHE_MARKER).write_text(
        json.dumps(
            {
                "format_version": ModelArgs.WEIGHT_CACHE_FORMAT_VERSION,
                "model_name": "gpt-oss-20b",
                "n_layers": N_LAYERS,
                "fused_decode_weights": False,
                "dense_moe_decode_weights": _dense_moe_entry() if dense_moe else False,
                "routed_prefill_weights": False,
            }
        )
    )
    (cache_path / "embedding_dtype_BFLOAT16_layout_ROW_MAJOR.tensorbin").write_bytes(b"")


# The names experts/weights.py load_dense_decode_expert_weights gives the checkpoint-valued weights and biases.
WEIGHTS = ("dense_decode_i736_gate", "dense_decode_i736_up", "dense_decode_i736_down")


def _dense_files(cache_path, layers, names=WEIGHTS):
    for i in layers:
        experts = cache_path / f"model.layers.{i}" / "mlp" / "experts"
        experts.mkdir(parents=True, exist_ok=True)
        for name in names:
            (experts / f"{name}_dtype_BFLOAT4_B_layout_TILE.tensorbin").write_bytes(b"")


def test_marker_without_dense_files_is_incomplete(monkeypatch, tmp_path):
    args = _args(monkeypatch, tmp_path)
    _marker(tmp_path, dense_moe=True)
    assert args.weight_cache_is_complete(None, dense_moe=False)  # models without the dense MoE are unaffected
    assert not args.weight_cache_is_complete(None, dense_moe=True)


def test_dense_files_on_every_layer_are_complete(monkeypatch, tmp_path):
    args = _args(monkeypatch, tmp_path)
    _marker(tmp_path, dense_moe=True)
    _dense_files(tmp_path, range(N_LAYERS))
    assert args.weight_cache_is_complete(None, dense_moe=True)


def test_one_layer_or_weight_missing_is_incomplete(monkeypatch, tmp_path):
    args = _args(monkeypatch, tmp_path)
    _marker(tmp_path, dense_moe=True)
    _dense_files(tmp_path, range(N_LAYERS - 1))
    assert not args.weight_cache_is_complete(None, dense_moe=True)
    _dense_files(tmp_path, [N_LAYERS - 1], names=WEIGHTS[:2])
    assert not args.weight_cache_is_complete(None, dense_moe=True)
    _dense_files(tmp_path, [N_LAYERS - 1])
    assert args.weight_cache_is_complete(None, dense_moe=True)


def test_bias_files_do_not_count_as_weights(monkeypatch, tmp_path):
    args = _args(monkeypatch, tmp_path)
    _marker(tmp_path, dense_moe=True)
    _dense_files(tmp_path, range(N_LAYERS), names=("dense_decode_i736_gate_bias_t32", "dense_decode_i736_up_bias_t32"))
    _dense_files(tmp_path, range(N_LAYERS), names=WEIGHTS[2:])
    assert not args.weight_cache_is_complete(None, dense_moe=True)


def test_marker_without_the_dense_set_is_still_incomplete(monkeypatch, tmp_path):
    args = _args(monkeypatch, tmp_path)
    _marker(tmp_path, dense_moe=False)
    _dense_files(tmp_path, range(N_LAYERS))
    assert not args.weight_cache_is_complete(None, dense_moe=True)


def test_older_layouts_do_not_count(monkeypatch, tmp_path):
    """Files of the earlier dense layouts (unpadded, expert-contiguous) are not the weights this build reads."""
    args = _args(monkeypatch, tmp_path)
    _marker(tmp_path, dense_moe=True)
    _dense_files(tmp_path, range(N_LAYERS), names=("dense_decode_gate", "dense_decode_up", "dense_decode_down"))
    _dense_files(tmp_path, range(N_LAYERS), names=("dense_decode_p736_gate", "dense_decode_p736_up"))
    _dense_files(tmp_path, range(N_LAYERS), names=("dense_decode_p736_down",))
    assert not args.weight_cache_is_complete(None, dense_moe=True)


def test_gptq_weights_are_named_by_source(monkeypatch, tmp_path):
    """With GPT_OSS_DECODE_SPLIT_ROUND_DIR the GPTQ weights have their own names (a hash of the source): the
    checkpoint-valued files do not count, and those of another source neither."""
    args = _args(monkeypatch, tmp_path)
    monkeypatch.setenv("GPT_OSS_DECODE_SPLIT_ROUND_DIR", "hf://o/r@rev1/experts")
    _marker(tmp_path, dense_moe=True)
    _dense_files(tmp_path, range(N_LAYERS))
    assert not args.weight_cache_is_complete(None, dense_moe=True)
    gptq = args._dense_moe_weight_names()
    assert all(n.startswith("dense_decode_i736_gptq_tt_") for n in gptq), gptq
    _dense_files(tmp_path, range(N_LAYERS), names=gptq)
    assert args.weight_cache_is_complete(None, dense_moe=True)
    monkeypatch.setenv("GPT_OSS_DECODE_SPLIT_ROUND_DIR", "hf://o/r@rev2/experts")
    _marker(tmp_path, dense_moe=True)
    assert not args.weight_cache_is_complete(None, dense_moe=True)
