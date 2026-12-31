# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Host and device tests for GRPO LoRA training and HuggingFace PEFT export."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import pytest
import torch
import ttml
import ttnn
from datasets import Dataset
from transformers import LlamaConfig as HFLlamaConfig, LlamaForCausalLM, Qwen3Config, Qwen3ForCausalLM

from ttml.common.config import DeviceConfig, TransformerConfig
from ttml.models.llama import Llama
from ttml.models.llama import LlamaConfig as TtmlLlamaConfig
from ttml.models.qwen3 import Qwen3, Qwen3Config as TtmlQwen3Config
from ttml.modules.lora import LoraBlocks, LoraConfig, LoraModel
from ttml.trainers import GRPOConfig, GRPOTrainer, get_grpo_config
from ttml.trainers.grpo_trainer import grpo_ttml_model
from ttml.trainers.grpo_trainer.peft_export import (
    ADAPTER_CONFIG_NAME,
    ADAPTER_WEIGHTS_NAME,
    ALL_LINEAR_PROJECTIONS,
    resolve_lora_targets,
)

_BASE_GRPO_DICT = {
    "epsilon": 0.2,
    "num_iterations": 1,
    "per_device_train_batch_size": 2,
    "gradient_accumulation_steps": 1,
    "logging_steps": 1,
    "output_dir": "",
    "checkpointing": False,
    "checkpoint_interval": 1,
    "prompts_to_train": 2,
    "temperature": 1.0,
    "max_completion_length": 4,
    "num_generations": 2,
    "warmup_steps": 0,
    "rollout_backend": "ttml_in_process_sync",
}

MAX_DELTA_ERROR = 0.06


# ---------------------------------------------------------------------------
# Host unit tests
# ---------------------------------------------------------------------------


def test_resolve_lora_targets_uses_hf_spec_and_lora_blocks():
    qwen_spec = Qwen3.hf_spec(
        TtmlQwen3Config(
            vocab_size=256,
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=64,
            max_position_embeddings=128,
        )
    )
    all_targets, all_blocks = resolve_lora_targets(qwen_spec, "all-linear")
    assert len(all_targets) == 12  # 2 layers x 6 modules (q_proj, kv_proj, o_proj, gate, up, down)
    assert len(all_blocks) == 2  # 2 layers' fused kv_proj
    for blk in all_blocks.values():
        assert isinstance(blk, LoraBlocks)
        assert blk.adapted == (True, True)

    # Partial fused subset ["q_proj", "v_proj"] must NOT adapt k_proj!
    sub_targets, sub_blocks = resolve_lora_targets(qwen_spec, ["q_proj", "v_proj"])
    assert len(sub_targets) == 4  # 2 layers x (q_proj, kv_proj)
    assert len(sub_blocks) == 2
    for blk in sub_blocks.values():
        assert blk.adapted == (False, True)

    # Raw regex passes through unchanged
    raw_targets, raw_blocks = resolve_lora_targets(qwen_spec, [r"blocks\.0\.self_attn\.q_proj"])
    assert raw_targets == [r"blocks\.0\.self_attn\.q_proj"]
    assert raw_blocks == {}

    # Llama fused projections (qkv_linear, w_gate_up) also get per-projection LoraBlocks
    llama_spec = Llama.hf_spec(
        TtmlLlamaConfig(
            vocab_size=256,
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            max_position_embeddings=128,
        )
    )
    llama_sub_t, llama_sub_b = resolve_lora_targets(llama_spec, ["q_proj", "up_proj"])
    assert len(llama_sub_t) == 4  # 2 layers x (qkv_linear, w_gate_up)
    qkv_blocks = [b for pat, b in llama_sub_b.items() if "qkv_linear" in pat]
    gu_blocks = [b for pat, b in llama_sub_b.items() if "w_gate_up" in pat]
    assert all(b.adapted == (True, False, False) for b in qkv_blocks)
    assert all(b.adapted == (False, True) for b in gu_blocks)


def test_grpo_config_peft_validation_roundtrip_and_yaml(expect_error):
    blocks = {r"^blocks\.0\.self_attn\.kv_proj$": LoraBlocks((64, 64), (False, True))}
    cfg = GRPOConfig(
        **{
            **_BASE_GRPO_DICT,
            "peft_config": LoraConfig(rank=16, alpha=32.0, target_modules=["q_proj", "v_proj"], target_blocks=blocks),
        }
    )
    # asdict() round-trip must deserialize target_blocks back into LoraBlocks.
    restored = GRPOConfig(**asdict(cfg))
    assert isinstance(restored.peft_config, LoraConfig)
    assert restored.peft_config.target_blocks == blocks

    yaml_cfg = {
        "training_config": {"grpo_config": dict(_BASE_GRPO_DICT)},
        "peft_config": {"rank": 8, "alpha": 16.0, "target_modules": list(ALL_LINEAR_PROJECTIONS)},
    }
    parsed = get_grpo_config(yaml_cfg)
    assert isinstance(parsed.peft_config, LoraConfig)
    assert parsed.peft_config.rank == 8

    # Setting peft_config in both places must raise ValueError.
    dual_yaml = {
        "training_config": {
            "grpo_config": {**_BASE_GRPO_DICT, "peft_config": {"rank": 4, "target_modules": ["q_proj"]}}
        },
        "peft_config": {"rank": 8, "target_modules": ["q_proj"]},
    }
    with expect_error(ValueError, "both at top-level and under training_config.grpo_config"):
        get_grpo_config(dual_yaml)

    with expect_error(TypeError, "'peft_config' must be a LoraConfig, dict, or None"):
        GRPOConfig(**{**_BASE_GRPO_DICT, "peft_config": "bad"})

    with expect_error(TypeError, "'export_peft_on_checkpoint' must be a bool"):
        GRPOConfig(**{**_BASE_GRPO_DICT, "export_peft_on_checkpoint": "false"})

    # Fast-fail in GRPOTrainer.__init__ when kl_coef > 0 without ref_model, ref_model_factory, or peft_config.
    with expect_error(ValueError, "kl_coef > 0"):
        GRPOTrainer(
            transformer_config=TransformerConfig(
                {"transformer_config": {"model_type": "qwen3", "dropout_prob": 0.0, "max_sequence_length": 64}}
            ),
            device_config=DeviceConfig({"device_config": {"mesh_shape": [1, 1]}}),
            model_source="unused",
            dataset_func=lambda: None,
            config=GRPOConfig(**{**_BASE_GRPO_DICT, "kl_coef": 0.01}),
            reward_func=lambda completions, **_: [0.0] * len(completions),
            optimizer_dict={"type": "AdamW", "lr": 1e-3},
        )

    # _init_ref_model must reject non-LoRA trainable params (e.g. trainable_modules / is_bias_trainable)
    # when kl_coef > 0 relies on disable_adapters().
    stub = object.__new__(GRPOTrainer)
    stub.config = GRPOConfig(
        **{
            **_BASE_GRPO_DICT,
            "kl_coef": 0.01,
            "peft_config": LoraConfig(rank=4, target_modules=["q_proj"]),
        }
    )

    class _FakeParam:
        def __init__(self, req: bool) -> None:
            self._req = req

        def get_requires_grad(self) -> bool:
            return self._req

    class _FakeLoraWithBias:
        def disable_adapters(self):
            raise NotImplementedError

        def parameters(self):
            return {
                "LoraModel/model/blocks/0/self_attn/q_proj/weight": _FakeParam(False),
                "LoraModel/model/blocks/0/self_attn/q_proj/lora_A": _FakeParam(True),
                "LoraModel/model/blocks/0/self_attn/q_proj/lora_B": _FakeParam(True),
                "LoraModel/model/blocks/0/self_attn/q_proj/bias": _FakeParam(True),
            }

    stub.model = _FakeLoraWithBias()
    with expect_error(ValueError, "requires all non-LoRA parameters to be frozen"):
        stub._init_ref_model()


# ---------------------------------------------------------------------------
# Helpers for tiny HF model + deterministic tokenizer
# ---------------------------------------------------------------------------


def _save_tiny_tokenizer(directory: Path, vocab_size: int = 256) -> None:
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast

    vocab = {"<pad>": 0, "<eos>": 1}
    for i in range(2, vocab_size):
        vocab[f"tok{i}"] = i
    tok = Tokenizer(WordLevel(vocab=vocab, unk_token="<pad>"))
    tok.pre_tokenizer = Whitespace()
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, pad_token="<pad>", eos_token="<eos>")
    fast.save_pretrained(directory)


def _make_tiny_qwen3_hf_dir(directory: Path) -> Path:
    torch.manual_seed(42)
    cfg = Qwen3Config(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=64,
        max_position_embeddings=256,
        tie_word_embeddings=True,
    )
    hf_model = Qwen3ForCausalLM(cfg)
    hf_model.save_pretrained(directory)
    _save_tiny_tokenizer(directory, vocab_size=256)
    return directory


def _make_tiny_llama_hf_dir(directory: Path) -> Path:
    torch.manual_seed(43)
    cfg = HFLlamaConfig(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        max_position_embeddings=256,
        tie_word_embeddings=True,
    )
    hf_model = LlamaForCausalLM(cfg)
    hf_model.save_pretrained(directory)
    _save_tiny_tokenizer(directory, vocab_size=256)
    return directory


def _hf_merged_logits(auto_cls, base_dir: Path, adapter_dir: Path, input_ids_np: np.ndarray) -> np.ndarray:
    peft = pytest.importorskip("peft")
    hf_model = auto_cls.from_pretrained(str(base_dir), torch_dtype=torch.float32)
    merged = peft.PeftModel.from_pretrained(hf_model, str(adapter_dir)).merge_and_unload()
    merged.eval()
    with torch.no_grad():
        return merged(torch.tensor(input_ids_np, dtype=torch.long)).logits[0].numpy()


def _reset_and_close_device() -> None:
    ctx = ttml.autograd.AutoContext.get_instance()
    ctx.reset_graph()
    ctx.close_device()


# ---------------------------------------------------------------------------
# Real device end-to-end tests
# ---------------------------------------------------------------------------


@pytest.mark.requires_device
def test_grpo_lora_e2e_training_kl_disable_adapters_merged_export_and_peft_parity(
    tmp_path, release_metal_env, monkeypatch
):
    """End-to-end device test covering LoRA GRPO, KL-to-base, merged/streaming export, and HF PEFT delta parity."""
    pytest.importorskip("peft")
    release_metal_env()
    hf_dir = _make_tiny_qwen3_hf_dir(tmp_path / "hf_tiny_qwen3")
    out_dir = tmp_path / "grpo_run"

    tf_cfg = TransformerConfig(
        {
            "transformer_config": {
                "model_type": "qwen3",
                "dropout_prob": 0.0,
                "max_sequence_length": 128,
                "runner_type": "default",
            }
        }
    )
    dev_cfg = DeviceConfig(
        {
            "device_config": {
                "enable_ddp": False,
                "enable_tp": False,
                "enable_fsdp": False,
                "mesh_shape": [1, 1],
                "device_ids": [],
            }
        }
    )
    lora_cfg = LoraConfig(
        rank=8,
        alpha=16.0,
        target_modules=list(ALL_LINEAR_PROJECTIONS),
        lora_dropout=0.0,
    )
    grpo_cfg = GRPOConfig(
        **{
            **_BASE_GRPO_DICT,
            "output_dir": str(out_dir),
            "checkpointing": True,
            "checkpoint_interval": 2,
            "prompts_to_train": 2,
            "per_device_train_batch_size": 2,
            "num_generations": 2,
            "num_iterations": 2,
            "max_completion_length": 4,
            "epsilon": 0.2,
            "epsilon_high": 0.28,
            "loss_type": "token_mean",
            "kl_coef": 0.01,
            "ratio_mask_min": 0.5,
            "ratio_mask_max": 2.0,
            "precision": {"master_dtype": "float32"},
            "peft_config": lora_cfg,
            "use_clip_grad_norm": True,
            "clip_grad_norm_max_norm": 1.0,
        }
    )

    prompts = ["tok2 tok3 tok4 tok5", "tok6 tok7 tok8 tok9"]
    ds = Dataset.from_dict({"prompt": prompts})

    def reward_fn(completions, **_):
        return [1.0 if i % 2 == 0 else 0.0 for i in range(len(completions))]

    metrics_by_step = {}

    class _Capture:
        def on_train_begin(self, trainer):
            pass

        def on_before_optimizer_step(self, trainer):
            pass

        def on_step_end(self, trainer, step, **kwargs):
            metrics_by_step[step] = dict(kwargs)

        def on_save(self, trainer, step, path):
            pass

        def on_train_end(self, trainer):
            pass

    try:
        trainer = GRPOTrainer(
            transformer_config=tf_cfg,
            device_config=dev_cfg,
            model_source=str(hf_dir),
            dataset_func=lambda: ds,
            config=grpo_cfg,
            reward_func=reward_fn,
            optimizer_dict={"type": "AdamW", "lr": 1e-2, "beta1": 0.9, "beta2": 0.999, "weight_decay": 0.01},
            callbacks=[_Capture()],
        )

        assert isinstance(trainer.model, LoraModel)
        all_params = trainer.model.parameters()
        base_names = [k for k, v in all_params.items() if not v.get_requires_grad()]
        lora_names = [k for k, v in all_params.items() if v.get_requires_grad()]
        assert len(base_names) > 0 and len(lora_names) > 0
        assert all(("lora_A" in k or "lora_B" in k) for k in lora_names)

        # Verify precision={"master_dtype": "float32"} keeps frozen base weights in BF16 while LoRA is FP32.
        for k in base_names:
            native_dt = all_params[k].get_value(ttml.autograd.PreferredPrecision.NATIVE).dtype
            assert native_dt == ttnn.DataType.BFLOAT16, f"Frozen base weight {k} promoted to {native_dt}!"
        for k in lora_names:
            native_dt = all_params[k].get_value(ttml.autograd.PreferredPrecision.NATIVE).dtype
            assert native_dt == ttnn.DataType.FLOAT32, f"Trainable LoRA weight {k} stayed {native_dt}!"

        base_before = {k: all_params[k].to_numpy(ttnn.DataType.FLOAT32) for k in base_names}
        lora_b_before = {k: all_params[k].to_numpy(ttnn.DataType.FLOAT32) for k in lora_names if "lora_B" in k}

        trainer.train()

        # 1. Frozen base weights are bit-for-bit unchanged.
        for k, before in base_before.items():
            after = trainer.model.parameters()[k].to_numpy(ttnn.DataType.FLOAT32)
            np.testing.assert_array_equal(before, after, err_msg=f"Frozen base weight {k} mutated!")

        # 2. Every LoRA B matrix updated during training.
        moved = sum(
            not np.array_equal(before, trainer.model.parameters()[k].to_numpy(ttnn.DataType.FLOAT32))
            for k, before in lora_b_before.items()
        )
        assert moved == len(lora_b_before)

        # 3. KL-to-base via disable_adapters(): step 1 starts at lora_B=0 (kl ~ 0), later steps have kl > 0.
        assert len(metrics_by_step) == 4
        assert metrics_by_step[1]["kl_mean"] == pytest.approx(0.0, abs=1e-4)
        assert any(metrics_by_step[s]["kl_mean"] > 0.0 for s in (2, 3, 4))

        # 4. disable_adapters() re-entrancy and base-vs-adapted forward check.
        test_ids = np.array([[2, 3, 4, 5, 6, 7, 8, 9] + [0] * 24], dtype=np.uint32)
        x_tt = ttml.autograd.Tensor.from_numpy(
            test_ids.reshape(1, 1, 1, 32), ttnn.Layout.ROW_MAJOR, ttnn.DataType.UINT32
        )
        with ttml.common.utils.run_mode(trainer.model, ttml.modules.RunMode.EVAL), ttml.common.utils.no_grad():
            logits_adapted = trainer.model(x_tt, None).to_numpy(ttnn.DataType.FLOAT32)[0, 0, :8, :]
            with trainer.model.disable_adapters():
                with trainer.model.disable_adapters():
                    logits_nested = trainer.model(x_tt, None).to_numpy(ttnn.DataType.FLOAT32)[0, 0, :8, :]
                logits_base = trainer.model(x_tt, None).to_numpy(ttnn.DataType.FLOAT32)[0, 0, :8, :]
            logits_after = trainer.model(x_tt, None).to_numpy(ttnn.DataType.FLOAT32)[0, 0, :8, :]
        np.testing.assert_array_equal(logits_nested, logits_base)
        np.testing.assert_array_equal(logits_after, logits_adapted)
        assert not np.allclose(logits_adapted, logits_base, atol=1e-5)

        # 5. Merged rollout export: check q_proj, fused kv_proj (k_proj/v_proj with LoraBlocks), MLP, streaming view,
        #    merge_lora=False metadata view, and base-weight non-mutation.
        exported_hf = grpo_ttml_model.weights_ref_hf_dict(trainer.model)
        stream_hf = grpo_ttml_model.weights_ref_hf_view(trainer.model)
        unmerged_hf = grpo_ttml_model.weights_ref_hf_dict(trainer.model, merge_lora=False)
        assert set(stream_hf.keys()) == set(exported_hf.keys()) == set(unmerged_hf.keys())

        blk0 = trainer.model.model.blocks[0]
        # q_proj
        q_layer = blk0.self_attn.q_proj
        q_w0 = q_layer.weight.tensor.to_numpy(ttnn.DataType.FLOAT32)[0, 0]
        q_a0 = q_layer.lora_A.tensor.to_numpy(ttnn.DataType.FLOAT32)[0, 0]
        q_b0 = q_layer.lora_B.tensor.to_numpy(ttnn.DataType.FLOAT32)[0, 0]
        q_expected = q_w0 + q_layer.scaling * (q_b0 @ q_a0)
        q_eff = ttnn.to_torch(exported_hf["model.layers.0.self_attn.q_proj.weight"]).float().numpy()[0, 0]
        q_stream = ttnn.to_torch(stream_hf["model.layers.0.self_attn.q_proj.weight"]).float().numpy()[0, 0]
        np.testing.assert_allclose(q_eff, q_expected, rtol=2e-2, atol=2e-2)
        np.testing.assert_array_equal(q_stream, q_eff)
        # Unmerged view equals raw base weight
        q_unmerged = ttnn.to_torch(unmerged_hf["model.layers.0.self_attn.q_proj.weight"]).float().numpy()[0, 0]
        np.testing.assert_array_equal(q_unmerged, q_w0)

        # Fused kv_proj with LoraBlocks (2 slots: slot 0 -> k_proj, slot 1 -> v_proj)
        kv_layer = blk0.self_attn.kv_proj
        kv_w0 = kv_layer.weight.tensor.to_numpy(ttnn.DataType.FLOAT32)[0, 0]
        kv_a = kv_layer.lora_A.tensor.to_numpy(ttnn.DataType.FLOAT32)[0, 0]
        kv_b = kv_layer.lora_B.tensor.to_numpy(ttnn.DataType.FLOAT32)[0, 0]
        r = kv_layer.rank
        kv_dim = kv_w0.shape[0] // 2
        k_expected = kv_w0[:kv_dim] + kv_layer.scaling * (kv_b[:kv_dim] @ kv_a[:r])
        v_expected = kv_w0[kv_dim:] + kv_layer.scaling * (kv_b[kv_dim:] @ kv_a[r : 2 * r])
        k_eff = ttnn.to_torch(exported_hf["model.layers.0.self_attn.k_proj.weight"]).float().numpy()[0, 0]
        v_eff = ttnn.to_torch(exported_hf["model.layers.0.self_attn.v_proj.weight"]).float().numpy()[0, 0]
        np.testing.assert_allclose(k_eff, k_expected, rtol=2e-2, atol=2e-2)
        np.testing.assert_allclose(v_eff, v_expected, rtol=2e-2, atol=2e-2)

        # MLP gate_proj / down_proj
        for leaf in ("gate_proj", "up_proj", "down_proj"):
            layer = getattr(blk0.mlp, leaf)
            lw = layer.weight.tensor.to_numpy(ttnn.DataType.FLOAT32)[0, 0]
            la = layer.lora_A.tensor.to_numpy(ttnn.DataType.FLOAT32)[0, 0]
            lb = layer.lora_B.tensor.to_numpy(ttnn.DataType.FLOAT32)[0, 0]
            got = ttnn.to_torch(exported_hf[f"model.layers.0.mlp.{leaf}.weight"]).float().numpy()[0, 0]
            np.testing.assert_allclose(got, lw + layer.scaling * (lb @ la), rtol=2e-2, atol=2e-2)

        stream_hf.close()
        for k, before in base_before.items():
            np.testing.assert_array_equal(before, trainer.model.parameters()[k].to_numpy(ttnn.DataType.FLOAT32))

        # 6. PEFT export (auto-checkpoint + explicit with base_model_name_or_path override) & adapter-delta parity.
        ckpt_dir = out_dir / "checkpoints" / "grpo_step_2"
        ckpt_peft_dir = ckpt_dir / "peft_adapter"
        assert (ckpt_peft_dir / ADAPTER_CONFIG_NAME).is_file()
        assert (ckpt_peft_dir / ADAPTER_WEIGHTS_NAME).is_file()

        final_peft_dir = trainer.export_peft(
            tmp_path / "final_peft", dtype=np.float32, base_model_name_or_path="org/custom-base-id"
        )
        acfg = json.loads((final_peft_dir / ADAPTER_CONFIG_NAME).read_text(encoding="utf-8"))
        assert acfg["r"] == 8
        assert acfg["lora_alpha"] == 16
        assert acfg["base_model_name_or_path"] == "org/custom-base-id"
        assert set(acfg["target_modules"]) == set(ALL_LINEAR_PROJECTIONS)

        # Export with actual hf_dir for PeftModel.from_pretrained delta parity verification
        parity_peft_dir = trainer.export_peft(tmp_path / "parity_peft", dtype=np.float32)
        hf_base = Qwen3ForCausalLM.from_pretrained(str(hf_dir), torch_dtype=torch.float32)
        hf_base.eval()
        with torch.no_grad():
            hf_base_logits = hf_base(torch.tensor(test_ids[:, :8], dtype=torch.long)).logits[0].numpy()
        hf_adapted_logits = _hf_merged_logits(Qwen3ForCausalLM, hf_dir, parity_peft_dir, test_ids[:, :8])

        ttml_delta = logits_adapted - logits_base
        hf_delta = hf_adapted_logits - hf_base_logits
        assert np.linalg.norm(hf_delta) > 1e-3, "premise: training moved the logits"
        rel_delta_err = float(np.linalg.norm(ttml_delta - hf_delta) / np.linalg.norm(hf_delta))
        assert rel_delta_err < MAX_DELTA_ERROR, f"Adapter logit delta off by {rel_delta_err:.2%}"

        # 7. Legacy LoRA checkpoint.pkl detection & resume preserves BF16 base + FP32 trained LoRA weights.
        assert grpo_ttml_model._is_lora_legacy_checkpoint(str(ckpt_dir / grpo_ttml_model.CHECKPOINT_FILE))
        monkeypatch.setattr(
            grpo_ttml_model,
            "open_device",
            lambda *_a, **_kw: ttml.autograd.AutoContext.get_instance().get_device(),
        )
        resumed_model, _ = grpo_ttml_model.setup_ttml_model(
            tf_cfg,
            dev_cfg,
            str(ckpt_dir),
            precision={"master_dtype": "float32"},
            peft_config=lora_cfg,
        )
        assert isinstance(resumed_model, LoraModel)
        resumed_params = resumed_model.parameters()
        resumed_lora_b_moved = 0
        for k, t in resumed_params.items():
            native_dt = t.get_value(ttml.autograd.PreferredPrecision.NATIVE).dtype
            expected_dt = ttnn.DataType.FLOAT32 if t.get_requires_grad() else ttnn.DataType.BFLOAT16
            assert native_dt == expected_dt, f"Resumed param {k} has dtype {native_dt}, expected {expected_dt}"
            if not t.get_requires_grad():
                np.testing.assert_array_equal(base_before[k], t.to_numpy(ttnn.DataType.FLOAT32))
            elif "lora_B" in k and np.any(t.to_numpy(ttnn.DataType.FLOAT32) != 0):
                resumed_lora_b_moved += 1
        assert resumed_lora_b_moved == len(lora_b_before), "Resumed LoRA checkpoint should restore non-zero lora_B"
        del resumed_model, resumed_params
    finally:
        _reset_and_close_device()


@pytest.mark.requires_device
def test_grpo_lora_subset_targets_rslora_and_llama_peft_parity(tmp_path, release_metal_env):
    """Covers subset target_modules (partial fused kv_proj/qkv_linear), use_rslora=True, and Llama PEFT parity."""
    pytest.importorskip("peft")
    release_metal_env()
    llama_dir = _make_tiny_llama_hf_dir(tmp_path / "hf_tiny_llama")

    tf_cfg = TransformerConfig(
        {
            "transformer_config": {
                "model_type": "llama",
                "dropout_prob": 0.0,
                "max_sequence_length": 128,
                "runner_type": "default",
            }
        }
    )
    dev_cfg = DeviceConfig(
        {
            "device_config": {
                "enable_ddp": False,
                "enable_tp": False,
                "enable_fsdp": False,
                "mesh_shape": [1, 1],
                "device_ids": [],
            }
        }
    )
    lora_cfg = LoraConfig(
        rank=4,
        alpha=8.0,
        use_rslora=True,
        target_modules=["q_proj", "v_proj", "up_proj"],
        lora_dropout=0.0,
    )
    grpo_cfg = GRPOConfig(
        **{
            **_BASE_GRPO_DICT,
            "prompts_to_train": 2,
            "per_device_train_batch_size": 2,
            "num_generations": 2,
            "num_iterations": 1,
            "max_completion_length": 4,
            "kl_coef": 0.01,
            "peft_config": lora_cfg,
        }
    )
    ds = Dataset.from_dict({"prompt": ["tok2 tok3 tok4", "tok5 tok6 tok7"]})

    try:
        trainer = GRPOTrainer(
            transformer_config=tf_cfg,
            device_config=dev_cfg,
            model_source=str(llama_dir),
            dataset_func=lambda: ds,
            config=grpo_cfg,
            reward_func=lambda completions, **_: [1.0 if i % 2 == 0 else 0.0 for i in range(len(completions))],
            optimizer_dict={"type": "AdamW", "lr": 1e-2, "beta1": 0.9, "beta2": 0.999, "weight_decay": 0.0},
        )
        trainer.train()

        # Verify unadapted fused blocks (k_proj in qkv_linear, gate_proj in w_gate_up) stay untouched in merged export.
        exported = grpo_ttml_model.weights_ref_hf_dict(trainer.model)
        unmerged = grpo_ttml_model.weights_ref_hf_dict(trainer.model, merge_lora=False)
        k_merged = ttnn.to_torch(exported["model.layers.0.self_attn.k_proj.weight"]).float().numpy()
        k_base = ttnn.to_torch(unmerged["model.layers.0.self_attn.k_proj.weight"]).float().numpy()
        np.testing.assert_array_equal(k_merged, k_base)

        gate_merged = ttnn.to_torch(exported["model.layers.0.mlp.gate_proj.weight"]).float().numpy()
        gate_base = ttnn.to_torch(unmerged["model.layers.0.mlp.gate_proj.weight"]).float().numpy()
        np.testing.assert_array_equal(gate_merged, gate_base)

        peft_dir = trainer.export_peft(tmp_path / "llama_peft", dtype=np.float32)
        acfg = json.loads((peft_dir / ADAPTER_CONFIG_NAME).read_text(encoding="utf-8"))
        assert acfg["use_rslora"] is True
        assert acfg["target_modules"] == ["q_proj", "up_proj", "v_proj"]

        # Verify adapter-delta parity against HF PeftModel on Llama.
        test_ids = np.array([[2, 3, 4, 5, 6, 7] + [0] * 26], dtype=np.uint32)
        x_tt = ttml.autograd.Tensor.from_numpy(
            test_ids.reshape(1, 1, 1, 32), ttnn.Layout.ROW_MAJOR, ttnn.DataType.UINT32
        )
        with ttml.common.utils.run_mode(trainer.model, ttml.modules.RunMode.EVAL), ttml.common.utils.no_grad():
            logits_adapted = trainer.model(x_tt, None).to_numpy(ttnn.DataType.FLOAT32)[0, 0, :6, :]
            with trainer.model.disable_adapters():
                logits_base = trainer.model(x_tt, None).to_numpy(ttnn.DataType.FLOAT32)[0, 0, :6, :]

        hf_base = LlamaForCausalLM.from_pretrained(str(llama_dir), torch_dtype=torch.float32)
        hf_base.eval()
        with torch.no_grad():
            hf_base_logits = hf_base(torch.tensor(test_ids[:, :6], dtype=torch.long)).logits[0].numpy()
        hf_adapted_logits = _hf_merged_logits(LlamaForCausalLM, llama_dir, peft_dir, test_ids[:, :6])

        ttml_delta = logits_adapted - logits_base
        hf_delta = hf_adapted_logits - hf_base_logits
        assert np.linalg.norm(hf_delta) > 1e-3
        rel_delta_err = float(np.linalg.norm(ttml_delta - hf_delta) / np.linalg.norm(hf_delta))
        assert rel_delta_err < MAX_DELTA_ERROR, f"Llama subset rslora delta off by {rel_delta_err:.2%}"
    finally:
        _reset_and_close_device()


@pytest.mark.requires_device
@pytest.mark.multi_device
def test_grpo_lora_fsdp_multi_device_training_merge_and_peft_export(tmp_path, fresh_device_mesh, monkeypatch):
    """Multi-device FSDP LoRA GRPO test covering merge_lora_weight under FSDP and canonical PEFT export."""
    pytest.importorskip("peft")
    hf_dir = _make_tiny_qwen3_hf_dir(tmp_path / "hf_tiny_qwen3_fsdp")

    tf_cfg = TransformerConfig(
        {
            "transformer_config": {
                "model_type": "qwen3",
                "dropout_prob": 0.0,
                "max_sequence_length": 128,
                "runner_type": "default",
            }
        }
    )
    dev_cfg = DeviceConfig(
        {
            "device_config": {
                "enable_ddp": False,
                "enable_tp": False,
                "enable_fsdp": True,
                "mesh_shape": [1, 2],
                "device_ids": [],
            }
        }
    )
    lora_cfg = LoraConfig(rank=4, alpha=8.0, target_modules=["q_proj", "v_proj", "o_proj"], lora_dropout=0.0)
    grpo_cfg = GRPOConfig(
        **{
            **_BASE_GRPO_DICT,
            "prompts_to_train": 2,
            "per_device_train_batch_size": 2,
            "num_generations": 2,
            "num_iterations": 1,
            "max_completion_length": 4,
            "kl_coef": 0.01,
            "peft_config": lora_cfg,
        }
    )
    ds = Dataset.from_dict({"prompt": ["tok2 tok3 tok4", "tok5 tok6 tok7"]})

    with fresh_device_mesh((1, 2), ("dp", "fsdp"), what="GRPO LoRA FSDP"):
        monkeypatch.setattr(
            grpo_ttml_model,
            "open_device",
            lambda *_a, **_kw: ttml.autograd.AutoContext.get_instance().get_device(),
        )
        trainer = GRPOTrainer(
            transformer_config=tf_cfg,
            device_config=dev_cfg,
            model_source=str(hf_dir),
            dataset_func=lambda: ds,
            config=grpo_cfg,
            reward_func=lambda completions, **_: [1.0 if i % 2 == 0 else 0.0 for i in range(len(completions))],
            optimizer_dict={"type": "AdamW", "lr": 1e-2, "beta1": 0.9, "beta2": 0.999, "weight_decay": 0.0},
        )
        trainer.train()

        # Verify merge_lora_weight works cleanly on FSDP-sharded base weights (gathers FSDP axis).
        from ttml.modules.lora import merge_lora_weight

        q_layer = trainer.model.model.blocks[0].self_attn.q_proj
        merged_q = merge_lora_weight(q_layer)
        assert tuple(merged_q.shape) == (1, 1, 128, 128)
        ttnn.deallocate(merged_q)

        # Verify PEFT export succeeds under FSDP and produces valid HF adapter files.
        peft_dir = trainer.export_peft(tmp_path / "fsdp_peft", dtype=np.float32)
        acfg = json.loads((peft_dir / ADAPTER_CONFIG_NAME).read_text(encoding="utf-8"))
        assert acfg["target_modules"] == ["o_proj", "q_proj", "v_proj"]
        assert (peft_dir / ADAPTER_WEIGHTS_NAME).is_file()


def test_adapter_reload_weight_sync_and_private_peft_surface(tmp_path, expect_error, monkeypatch):
    """Covers AdapterReloadWeightSync, private PEFT helper surface, and removal of _TrainableModelView."""
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    import ttml.trainers.grpo_trainer as grpo_pkg
    from ttml.trainers.grpo_trainer import AdapterReloadWeightSyncConfig, HttpRolloutConfig, grpo_trainer as grpo_mod
    from ttml.trainers.grpo_trainer.remote_rollout.http_rollout_client import (
        AdapterReloadWeightSync,
        HttpRolloutClient,
    )

    # 1. PEFT helpers stay private; _TrainableModelView / _trainable_parameters removed.
    assert not hasattr(grpo_pkg, "export_peft_adapter")
    assert not hasattr(grpo_pkg, "resolve_lora_targets")
    assert not hasattr(grpo_mod, "_TrainableModelView")
    assert not hasattr(grpo_mod, "_trainable_parameters")

    # 2. adapter_reload weight_sync requires peft_config.
    ws_cfg = AdapterReloadWeightSyncConfig(adapter_dir=str(tmp_path / "adapters"), keep_last=2)
    with expect_error(ValueError, "requires 'peft_config'"):
        GRPOConfig(
            **{
                **_BASE_GRPO_DICT,
                "rollout_backend": "http_remote_sync",
                "http_rollout": HttpRolloutConfig(worker_url="http://127.0.0.1:8000", weight_sync=ws_cfg),
            }
        )

    # 3. AdapterReloadWeightSync + push_weights never merges full weights and reloads PEFT dir in place.
    requests_seen = []

    class _H(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0") or "0")
            body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
            requests_seen.append((self.path, body))
            if self.path in ("/pause_generation", "/flush_cache"):
                # Simulate an OpenAI/vLLM server without SGLang pause/flush endpoints.
                self.send_response(404)
                self.end_headers()
                return
            raw = json.dumps({"status": "ok"}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _H)
    thr = threading.Thread(target=srv.serve_forever, daemon=True)
    thr.start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        from ttml.trainers.grpo_trainer import peft_export

        def _fake_export(model, out_dir, base_model, **_k):
            p = Path(out_dir)
            p.mkdir(parents=True, exist_ok=True)
            (p / ADAPTER_CONFIG_NAME).write_text("{}", encoding="utf-8")
            return p

        monkeypatch.setattr(peft_export, "export_peft_adapter", _fake_export)
        monkeypatch.setattr(
            grpo_ttml_model,
            "weights_ref_hf_view",
            lambda _m: (_ for _ in ()).throw(AssertionError("merged weights_ref_hf_view must not be called")),
        )

        adapter_root = tmp_path / "sync_adapters"
        ws = AdapterReloadWeightSync(
            worker_url=f"{base}/v1/completions",
            adapter_dir=str(adapter_root),
            base_model_name_or_path="dummy/model",
            adapter_name="policy_lora",
            protocol="openai",
            keep_last=2,
        )
        client = HttpRolloutClient(
            worker_url=f"{base}/v1/completions",
            weight_sync=ws,
            num_generations=2,
            max_completion_length=8,
            protocol="openai",
        )
        assert client.uses_adapter_reload is True

        for v in (0, 1, 2):
            grpo_ttml_model.push_weights(client, object(), version=v)

        reload_calls = [(p, b) for p, b in requests_seen if p == "/v1/load_lora_adapter"]
        assert len(reload_calls) == 3
        assert reload_calls[-1][1]["lora_name"] == "policy_lora"
        assert reload_calls[-1][1]["load_inplace"] is True
        assert reload_calls[-1][1]["lora_path"].endswith("/v2")
        # keep_last=2 pruned v0 while keeping v1 and v2.
        assert not (adapter_root / "v0").exists()
        assert (adapter_root / "v1").is_dir()
        assert (adapter_root / "v2").is_dir()
    finally:
        srv.shutdown()
        srv.server_close()
        thr.join(timeout=5.0)
