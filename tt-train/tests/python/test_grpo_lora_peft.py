# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Host and device tests for GRPO LoRA training (#69965) and PEFT export (#69967)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import ttml
import ttnn
from datasets import Dataset
from safetensors.torch import load_file as load_safetensors_torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from ttml.common.config import DeviceConfig, TransformerConfig
from ttml.models.qwen3.weights import unpermute_proj_rows
from ttml.modules.lora import LoraConfig, LoraModel
from ttml.trainers import GRPOConfig, GRPOTrainer, get_grpo_config
from ttml.trainers.grpo_trainer import grpo_ttml_model
from ttml.trainers.grpo_trainer.peft_export import (
    ADAPTER_CONFIG_NAME,
    ADAPTER_WEIGHTS_NAME,
    ALL_LINEAR_PROJECTIONS,
    PEFT_PREFIX,
    build_adapter_config,
    export_peft_adapter,
    resolve_lora_target_modules,
    rope_ttml_to_hf_rows,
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


# ---------------------------------------------------------------------------
# Host unit tests
# ---------------------------------------------------------------------------


def test_resolve_lora_target_modules_qwen3_and_llama():
    qwen_all = resolve_lora_target_modules("qwen3", ALL_LINEAR_PROJECTIONS)
    assert qwen_all == [
        r"\bq_proj$",
        r"\bkv_proj$",
        r"\bo_proj$",
        r"\bgate_proj$",
        r"\bup_proj$",
        r"\bdown_proj$",
    ]
    assert resolve_lora_target_modules("qwen3", "all-linear") == qwen_all
    assert resolve_lora_target_modules("qwen3", ["q_proj", "o_proj"]) == [r"\bq_proj$", r"\bo_proj$"]
    # Raw regex passes through unchanged
    assert resolve_lora_target_modules("qwen3", [r"blocks\.0\.self_attn\.q_proj"]) == [r"blocks\.0\.self_attn\.q_proj"]

    llama_all = resolve_lora_target_modules("llama", ALL_LINEAR_PROJECTIONS)
    assert llama_all == [r"\bqkv_linear$", r"\bout_linear$", r"\bw_gate_up$", r"\bw2$"]


def test_rope_ttml_to_hf_rows_is_exact_inverse_of_unpermute_proj_rows():
    rng = np.random.default_rng(7)
    for num_heads, head_dim, cols in ((2, 64, 128), (8, 128, 32), (1, 32, 8)):
        hf_w = rng.normal(size=(num_heads * head_dim, cols)).astype(np.float32)
        ttml_w = unpermute_proj_rows(torch.from_numpy(hf_w), num_heads).numpy()
        roundtrip = rope_ttml_to_hf_rows(ttml_w, num_heads)
        np.testing.assert_array_equal(roundtrip, hf_w)


def test_grpo_config_parses_peft_config_from_dict_and_yaml(expect_error):
    cfg = GRPOConfig(
        **{
            **_BASE_GRPO_DICT,
            "peft_config": {"rank": 16, "alpha": 32.0, "target_modules": ["q_proj", "v_proj"]},
        }
    )
    assert isinstance(cfg.peft_config, LoraConfig)
    assert cfg.peft_config.rank == 16
    assert cfg.peft_config.alpha == 32.0
    assert cfg.peft_config.target_modules == ["q_proj", "v_proj"]

    yaml_cfg = {
        "training_config": {"grpo_config": dict(_BASE_GRPO_DICT)},
        "peft_config": {"rank": 8, "alpha": 16.0, "target_modules": list(ALL_LINEAR_PROJECTIONS)},
    }
    parsed = get_grpo_config(yaml_cfg)
    assert isinstance(parsed.peft_config, LoraConfig)
    assert parsed.peft_config.rank == 8
    assert parsed.peft_config.target_modules == list(ALL_LINEAR_PROJECTIONS)

    with expect_error(TypeError, "'peft_config' must be a LoraConfig, dict, or None"):
        GRPOConfig(**{**_BASE_GRPO_DICT, "peft_config": "bad"})


def test_build_adapter_config_matches_hf_peft_schema():
    lora_cfg = LoraConfig(rank=32, alpha=64.0, target_modules=list(ALL_LINEAR_PROJECTIONS), lora_dropout=0.05)
    out = build_adapter_config(lora_cfg, ALL_LINEAR_PROJECTIONS, "Qwen/Qwen3-0.6B")
    assert out["peft_type"] == "LORA"
    assert out["task_type"] == "CAUSAL_LM"
    assert out["base_model_name_or_path"] == "Qwen/Qwen3-0.6B"
    assert out["r"] == 32
    assert out["lora_alpha"] == 64
    assert out["lora_dropout"] == pytest.approx(0.05)
    assert out["target_modules"] == list(ALL_LINEAR_PROJECTIONS)
    assert out["bias"] == "none"
    assert out["use_rslora"] is False
    assert out["inference_mode"] is True


# ---------------------------------------------------------------------------
# Real device end-to-end tests (Blackhole / Wormhole)
# ---------------------------------------------------------------------------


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
    # Minimal deterministic tokenizer matching cfg.vocab_size=256 (never load a larger vocab).
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast

    vocab = {"<pad>": 0, "<eos>": 1}
    for i in range(2, 256):
        vocab[f"tok{i}"] = i
    tok = Tokenizer(WordLevel(vocab=vocab, unk_token="<pad>"))
    tok.pre_tokenizer = Whitespace()
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, pad_token="<pad>", eos_token="<eos>")
    fast.save_pretrained(directory)
    return directory


def _apply_peft_to_hf_qwen3(hf_model: Qwen3ForCausalLM, adapter_dir: Path) -> Qwen3ForCausalLM:
    """Apply exported PEFT adapter weights to an HF Qwen3ForCausalLM (uses `peft` if installed, else exact math)."""
    try:
        from peft import PeftModel

        peft_model = PeftModel.from_pretrained(hf_model, str(adapter_dir))
        return peft_model.merge_and_unload()
    except ImportError:
        pass

    with open(adapter_dir / ADAPTER_CONFIG_NAME, encoding="utf-8") as f:
        cfg = json.load(f)
    scaling = float(cfg["lora_alpha"]) / (float(cfg["r"]) ** 0.5 if cfg.get("use_rslora") else float(cfg["r"]))
    adapter_sd = load_safetensors_torch(str(adapter_dir / ADAPTER_WEIGHTS_NAME))
    sd = {k: v.clone().float() for k, v in hf_model.state_dict().items()}
    for key in list(adapter_sd.keys()):
        if not key.endswith(".lora_A.weight"):
            continue
        mod_prefix = key[len(PEFT_PREFIX) : -len(".lora_A.weight")]
        a = adapter_sd[key].float()
        b = adapter_sd[f"{PEFT_PREFIX}{mod_prefix}.lora_B.weight"].float()
        sd[f"{mod_prefix}.weight"] = sd[f"{mod_prefix}.weight"] + scaling * (b @ a)
    hf_model.load_state_dict({k: v.to(hf_model.state_dict()[k].dtype) for k, v in sd.items()})
    return hf_model


@pytest.mark.requires_device
def test_grpo_lora_e2e_training_kl_disable_adapters_merged_export_and_peft_parity(tmp_path, release_metal_env):
    """End-to-end device test covering #69965 (LoRA GRPO + KL-to-base + merged rollout export) and #69967 (PEFT export + HF parity)."""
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
            "peft_config": lora_cfg,
            "use_clip_grad_norm": True,
            "clip_grad_norm_max_norm": 1.0,
        }
    )

    prompts = ["tok2 tok3 tok4 tok5", "tok6 tok7 tok8 tok9"]
    ds = Dataset.from_dict({"prompt": prompts})

    # Alternate rewards within each group of 2 so advantages are strictly non-zero (+/- 0.5).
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
    assert len(base_names) > 0
    assert len(lora_names) > 0
    assert all(("lora_A" in k or "lora_B" in k) for k in lora_names)

    # Snapshot every frozen base weight and every LoRA B before training.
    base_before = {k: all_params[k].to_numpy(ttnn.DataType.FLOAT32) for k in base_names}
    lora_b_before = {k: all_params[k].to_numpy(ttnn.DataType.FLOAT32) for k in lora_names if "lora_B" in k}

    trainer.train()

    # 1. Verify frozen base weights are bit-for-bit unchanged after 4 optimizer steps (2 batches x 2 iters).
    for k, before in base_before.items():
        after = trainer.model.parameters()[k].to_numpy(ttnn.DataType.FLOAT32)
        np.testing.assert_array_equal(before, after, err_msg=f"Frozen base weight {k} mutated!")

    # 2. Verify LoRA adapter parameters actually moved during GRPO training.
    moved = sum(
        not np.array_equal(before, trainer.model.parameters()[k].to_numpy(ttnn.DataType.FLOAT32))
        for k, before in lora_b_before.items()
    )
    assert moved == len(
        lora_b_before
    ), f"Expected all {len(lora_b_before)} lora_B tensors to update, only {moved} moved"

    # 3. Verify KL-to-base via disable_adapters(): step 1 starts at lora_B=0 (kl ~ 0), later steps have kl > 0.
    assert len(metrics_by_step) == 4
    assert metrics_by_step[1]["kl_mean"] == pytest.approx(0.0, abs=1e-4)
    assert any(metrics_by_step[s]["kl_mean"] > 0.0 for s in (2, 3, 4))

    # 4. Verify disable_adapters() returns exact base output while default forward reflects adapters.
    test_ids = np.array([[2, 3, 4, 5, 6, 7, 8, 9] + [0] * 24], dtype=np.uint32)
    x_tt = ttml.autograd.Tensor.from_numpy(test_ids.reshape(1, 1, 1, 32), ttnn.Layout.ROW_MAJOR, ttnn.DataType.UINT32)
    with ttml.common.utils.run_mode(trainer.model, ttml.modules.RunMode.EVAL), ttml.common.utils.no_grad():
        logits_adapted = trainer.model(x_tt, None).to_numpy(ttnn.DataType.FLOAT32)[0, 0, :8, :]
        with trainer.model.disable_adapters():
            logits_base = trainer.model(x_tt, None).to_numpy(ttnn.DataType.FLOAT32)[0, 0, :8, :]
    assert not np.allclose(logits_adapted, logits_base, atol=1e-5), "Adapters had no effect on forward logits!"

    # 5. Verify merged rollout weight export (`weights_ref_hf_dict`) includes LoRA delta without mutating base W.
    exported_hf = grpo_ttml_model.weights_ref_hf_dict(trainer.model)
    q_eff = ttnn.to_torch(exported_hf["model.layers.0.self_attn.q_proj.weight"]).float().numpy()[0, 0]
    q_layer = trainer.model.model.blocks[0].self_attn.q_proj
    w0 = q_layer.weight.tensor.to_numpy(ttnn.DataType.FLOAT32)[0, 0]
    a0 = q_layer.lora_A.tensor.to_numpy(ttnn.DataType.FLOAT32)[0, 0]
    b0 = q_layer.lora_B.tensor.to_numpy(ttnn.DataType.FLOAT32)[0, 0]
    np.testing.assert_allclose(q_eff, w0 + q_layer.scaling * (b0 @ a0), rtol=2e-2, atol=2e-2)

    # 6. Verify PEFT export (both checkpoint auto-export and direct trainer.export_peft) & HF numerical parity.
    ckpt_peft_dir = out_dir / "checkpoints" / "grpo_step_2" / "peft_adapter"
    assert (ckpt_peft_dir / ADAPTER_CONFIG_NAME).is_file()
    assert (ckpt_peft_dir / ADAPTER_WEIGHTS_NAME).is_file()

    final_peft_dir = trainer.export_peft(tmp_path / "final_peft", dtype=np.float32)
    with open(final_peft_dir / ADAPTER_CONFIG_NAME, encoding="utf-8") as f:
        acfg = json.load(f)
    assert acfg["r"] == 8
    assert acfg["lora_alpha"] == 16
    assert set(acfg["target_modules"]) == set(ALL_LINEAR_PROJECTIONS)

    hf_base = Qwen3ForCausalLM.from_pretrained(str(hf_dir), torch_dtype=torch.float32)
    hf_base.eval()
    with torch.no_grad():
        hf_base_logits = hf_base(torch.tensor(test_ids[:, :8], dtype=torch.long)).logits[0].numpy()
    base_pcc = float(np.corrcoef(logits_base.ravel(), hf_base_logits.ravel())[0, 1])
    assert base_pcc >= 0.995, f"Base HF parity PCC too low: {base_pcc:.6f}"
    np.testing.assert_allclose(logits_base, hf_base_logits, rtol=5e-2, atol=1e-1)

    hf_adapted = _apply_peft_to_hf_qwen3(hf_base, final_peft_dir)
    hf_adapted.eval()
    with torch.no_grad():
        hf_adapted_logits = hf_adapted(torch.tensor(test_ids[:, :8], dtype=torch.long)).logits[0].numpy()
    adapted_pcc = float(np.corrcoef(logits_adapted.ravel(), hf_adapted_logits.ravel())[0, 1])
    mean_adapted_diff = float(np.mean(np.abs(logits_adapted - hf_adapted_logits)))
    max_adapted_diff = float(np.max(np.abs(logits_adapted - hf_adapted_logits)))
    assert adapted_pcc >= 0.995, f"PEFT HF parity PCC too low: {adapted_pcc:.6f}"
    assert mean_adapted_diff < 3e-2, f"PEFT HF parity MAE too high: {mean_adapted_diff:.5f}"
    np.testing.assert_allclose(logits_adapted, hf_adapted_logits, rtol=5e-2, atol=2e-1)
    print(
        f"[PASS] Stage 2 LoRA + PEFT Blackhole parity: base_pcc={base_pcc:.6f}, "
        f"adapted_pcc={adapted_pcc:.6f}, mae={mean_adapted_diff:.5f}, max_diff={max_adapted_diff:.5f}"
    )

    ttml.autograd.AutoContext.get_instance().reset_graph()
    ttml.autograd.AutoContext.get_instance().close_device()
