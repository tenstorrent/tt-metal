# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Host and device tests for GRPO DCP checkpointing and exact resuming."""

from __future__ import annotations

import csv
import gc
import json
import random
import shutil
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import numpy as np
import pytest
import torch
import ttml
import ttnn
from datasets import Dataset
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import AutoConfig, AutoModelForCausalLM, PreTrainedTokenizerFast

import ttml.distributed_checkpointing as dcp
from ttml.common.config import DeviceConfig
from ttml.modules.lora import LoraConfig
from ttml.trainers.callback import TrainerCallback
from ttml.trainers.grpo_trainer import (
    GRPOConfig,
    GRPOTrainer,
    RemoteRolloutConfig,
    RolloutBatch,
    RolloutSampler,
    get_grpo_config,
)
from ttml.trainers.grpo_trainer import grpo_ttml_model
from ttml.trainers.grpo_trainer.dcp_io import DCP_STATE_SUBDIR, find_latest_grpo_checkpoint, resolve_dcp_ranks
from ttml.trainers.grpo_trainer.remote_rollout.async_http_rollout_client import AsyncHttpRolloutClient
from ttml.trainers.grpo_trainer.remote_rollout.async_remote_rollout_batch_source import AsyncRemoteRolloutBatchSource
from ttml.trainers.grpo_trainer.remote_rollout.http_rollout_client import HttpRolloutClient
from ttml.trainers.grpo_trainer.remote_rollout.sync_remote_rollout_batch_source import SyncRemoteRolloutBatchSource
from ttml.trainers.grpo_trainer.rollout_batch_source import InProcessRolloutBatchSource

_BASE_CFG = dict(
    epsilon=0.2,
    per_device_train_batch_size=2,
    num_iterations=1,
    gradient_accumulation_steps=1,
    logging_steps=1,
    output_dir="/tmp/grpo_dcp_test",
    checkpointing=False,
    checkpoint_interval=1,
    prompts_to_train=4,
    temperature=1.0,
    max_completion_length=4,
    num_generations=2,
    warmup_steps=1,
    rollout_backend="ttml_in_process_sync",
)


def _cfg(**overrides: Any) -> GRPOConfig:
    params = {**_BASE_CFG, **overrides}
    return GRPOConfig(**params)


class _DummyTokenizer:
    def decode(self, ids: List[int], skip_special_tokens: bool = True) -> str:
        return " ".join(str(i) for i in ids)


class _EchoSampler(RolloutSampler):
    def __init__(self) -> None:
        self._version = 0

    @property
    def weight_version(self) -> int:
        return self._version

    def update_weights(self, weights: Any, version: int) -> None:
        self._version = int(version)

    def generate(self, prompts: List[List[int]]) -> RolloutBatch:
        repeated = [p for p in prompts for _ in range(2)]
        comps = [[p[0] + 100, p[1] + 100] for p in repeated]
        return RolloutBatch(
            weight_version=self._version,
            prompts=repeated,
            completions=comps,
            logprobs=np.full((len(repeated), 4), -0.5, dtype=np.float32),
        )


def _const_reward(completions: List[str], **_kw: Any) -> List[float]:
    return [float(len(c)) for c in completions]


# ---------------------------------------------------------------------------
# Host unit tests
# ---------------------------------------------------------------------------


def test_grpo_config_checkpoint_format_and_resume_validation(tmp_path: Path, expect_error):
    cfg = _cfg()
    assert cfg.checkpoint_format == "dcp"
    assert cfg.resume_from_checkpoint is None

    assert _cfg(checkpoint_format="legacy").checkpoint_format == "legacy"
    assert _cfg(resume_from_checkpoint="  latest  ").resume_from_checkpoint == "latest"
    assert _cfg(resume_from_checkpoint="/tmp/ckpt").resume_from_checkpoint == "/tmp/ckpt"

    # YAML loading via get_grpo_config
    yaml_cfg = {
        "training_config": {
            "grpo_config": {
                **_BASE_CFG,
                "checkpoint_format": "dcp",
                "resume_from_checkpoint": "latest",
                "num_iterations": 2,
                "checkpointing": True,
                "checkpoint_interval": 2,
            }
        }
    }
    parsed = get_grpo_config(yaml_cfg)
    assert parsed.checkpoint_format == "dcp"
    assert parsed.resume_from_checkpoint == "latest"

    with expect_error(ValueError, "checkpoint_format"):
        _cfg(checkpoint_format="pickle")
    with expect_error(TypeError, "resume_from_checkpoint"):
        _cfg(resume_from_checkpoint=123)  # type: ignore[arg-type]
    with expect_error(ValueError, "resume_from_checkpoint"):
        _cfg(resume_from_checkpoint="   ")
    with expect_error(ValueError, "checkpoint_format='dcp'"):
        _cfg(checkpoint_format="legacy", resume_from_checkpoint="latest")
    with expect_error(ValueError, "non-empty 'output_dir'"):
        _cfg(output_dir="", resume_from_checkpoint="latest")
    with expect_error(ValueError, "multiple of 'num_iterations'"):
        _cfg(checkpointing=True, checkpoint_format="dcp", num_iterations=2, checkpoint_interval=3)
    with expect_error(ValueError, "ttt_remote_async"):
        _cfg(
            rollout_backend="ttt_remote_async",
            remote_rollout=RemoteRolloutConfig(mesh_shape=[1, 1], max_batch_size=4, max_seq_len=64),
            resume_from_checkpoint="latest",
        )

    # Missing explicit resume path fails fast in GRPOTrainer.__init__ before opening any device.
    missing = str(tmp_path / "does_not_exist")
    with expect_error(FileNotFoundError, "does not exist"):
        GRPOTrainer(
            transformer_config=SimpleNamespace(model_type="qwen3"),
            device_config=DeviceConfig({"mesh_shape": [1, 1]}),
            model_source="unused",
            dataset_func=lambda: None,
            config=_cfg(resume_from_checkpoint=missing),
            reward_func=_const_reward,
            optimizer_dict={"type": "AdamW", "lr": 1e-3},
        )


def test_rollout_batch_source_state_dict_round_trip(expect_error):
    prompts = [[1, 2], [3, 4], [5, 6], [7, 8]]
    extra = {"tag": ["a", "b", "c", "d"]}
    tok = _DummyTokenizer()

    # 1. InProcessRolloutBatchSource
    src = InProcessRolloutBatchSource(
        sampler=_EchoSampler(),
        prompts=prompts,
        extra_columns=extra,
        batch_prompts=1,
        tokenizer=tok,
        reward_funcs=[_const_reward],
        num_generations=2,
        max_completion_length=4,
    )
    it = iter(src)
    b0 = next(it)
    b1 = next(it)
    assert b0.rollout.prompts[0] == [1, 2]
    assert b1.rollout.prompts[0] == [3, 4]
    saved = src.get_state_dict()
    assert saved == {"next_batch_idx": 2}

    resumed = InProcessRolloutBatchSource(
        sampler=_EchoSampler(),
        prompts=prompts,
        extra_columns=extra,
        batch_prompts=1,
        tokenizer=tok,
        reward_funcs=[_const_reward],
        num_generations=2,
        max_completion_length=4,
    )
    resumed.set_state_dict(saved)
    rest = [b.rollout.prompts[0] for b in resumed]
    assert rest == [[5, 6], [7, 8]]
    # Epoch completion resets cursor to 0 for repeat epochs (e.g. AsyncRolloutServer).
    assert resumed.get_state_dict() == {"next_batch_idx": 0}

    with expect_error(ValueError, "out of range"):
        resumed.set_state_dict({"next_batch_idx": 99})

    # 2. SyncRemoteRolloutBatchSource resets _pushed_version on resume so fresh worker receives weights
    sync_src = SyncRemoteRolloutBatchSource(
        client=SimpleNamespace(),
        prompts=prompts,
        extra_columns=extra,
        batch_prompts=1,
        tokenizer=tok,
        reward_funcs=[_const_reward],
        num_generations=2,
        max_completion_length=4,
        weight_sync_every=1,
    )
    sync_src._next_batch_idx = 3
    sync_src._pushed_version = 3
    s_state = sync_src.get_state_dict()
    assert s_state["next_batch_idx"] == 3
    sync_resumed = SyncRemoteRolloutBatchSource(
        client=SimpleNamespace(),
        prompts=prompts,
        extra_columns=extra,
        batch_prompts=1,
        tokenizer=tok,
        reward_funcs=[_const_reward],
        num_generations=2,
        max_completion_length=4,
        weight_sync_every=1,
    )
    sync_resumed.set_state_dict(s_state)
    assert sync_resumed._next_batch_idx == 3
    assert sync_resumed._pushed_version is None

    # 3. AsyncRemoteRolloutBatchSource + AsyncHttpRolloutClient cursor round-trip
    http_client = HttpRolloutClient(
        worker_url="http://127.0.0.1:9999",
        weight_sender=SimpleNamespace(),
        num_generations=2,
        max_completion_length=4,
    )
    async_http_cli = AsyncHttpRolloutClient(
        http_client=http_client,
        prompts=prompts,
        extra_columns=extra,
        batch_prompts=1,
        tokenizer=tok,
        reward_funcs=[_const_reward],
        num_generations=2,
        max_completion_length=4,
    )
    http_async = AsyncRemoteRolloutBatchSource(
        client=async_http_cli,
        num_batches=4,
        batch_prompts=1,
        num_generations=2,
        max_completion_length=4,
        weight_sync_every=1,
        max_staleness=1,
    )
    http_async._batches_left = 2
    async_http_cli._prompt_cursor = 2
    async_http_cli._initial_pushed = True
    http_async._step = 2
    http_async._pushed_version = 2
    ha_state = http_async.get_state_dict()

    async_http_cli_resumed = AsyncHttpRolloutClient(
        http_client=http_client,
        prompts=prompts,
        extra_columns=extra,
        batch_prompts=1,
        tokenizer=tok,
        reward_funcs=[_const_reward],
        num_generations=2,
        max_completion_length=4,
    )
    http_async_resumed = AsyncRemoteRolloutBatchSource(
        client=async_http_cli_resumed,
        num_batches=4,
        batch_prompts=1,
        num_generations=2,
        max_completion_length=4,
        weight_sync_every=1,
        max_staleness=1,
    )
    http_async_resumed.set_state_dict(ha_state)
    assert http_async_resumed._batches_left == 2
    assert http_async_resumed._step == 2
    assert http_async_resumed._pushed_version is None
    assert async_http_cli_resumed._prompt_cursor == 2
    assert async_http_cli_resumed._initial_pushed is False


def test_resolve_dcp_ranks_mpi_integration():
    in_proc = _cfg(rollout_backend="ttml_in_process_sync")
    assert resolve_dcp_ranks(in_proc) is None

    mpi_sync = _cfg(
        rollout_backend="ttt_remote_sync",
        remote_rollout=RemoteRolloutConfig(mesh_shape=[1, 1], max_batch_size=4, max_seq_len=64),
    )
    assert resolve_dcp_ranks(mpi_sync) == [0]

    mpi_async = _cfg(
        rollout_backend="ttt_remote_async",
        remote_rollout=RemoteRolloutConfig(mesh_shape=[1, 1], max_batch_size=4, max_seq_len=64),
    )
    assert resolve_dcp_ranks(mpi_async) == [0]


def test_find_latest_grpo_checkpoint_ignores_incomplete_dirs(tmp_path: Path):
    assert find_latest_grpo_checkpoint(tmp_path) is None
    ckpts = tmp_path / "checkpoints"
    for step, complete in [(2, True), (4, True), (6, False), (10, False)]:
        state_dir = ckpts / f"grpo_step_{step}" / DCP_STATE_SUBDIR
        state_dir.mkdir(parents=True)
        if complete:
            (state_dir / "index.json").write_text(json.dumps({"version": 1, "state": {}}), encoding="utf-8")
    assert find_latest_grpo_checkpoint(tmp_path) == str(ckpts / "grpo_step_4")
    assert find_latest_grpo_checkpoint(ckpts) is None


# ---------------------------------------------------------------------------
# Helpers for real device end-to-end tests
# ---------------------------------------------------------------------------


def _build_tiny_hf_qwen3_dir(root: Path, seed: int = 1234) -> Path:
    torch.manual_seed(seed)
    vocab_size = 128
    vocab = {"<pad>": 0, "<bos>": 1, "<eos>": 2}
    for i in range(3, vocab_size):
        vocab[f"tok{i}"] = i
    raw_tok = Tokenizer(WordLevel(vocab=vocab, unk_token="<pad>"))
    raw_tok.pre_tokenizer = Whitespace()
    hf_tok = PreTrainedTokenizerFast(
        tokenizer_object=raw_tok,
        pad_token="<pad>",
        bos_token="<bos>",
        eos_token="<eos>",
    )
    hf_cfg = AutoConfig.for_model(
        "qwen3",
        vocab_size=vocab_size,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        max_position_embeddings=64,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        tie_word_embeddings=False,
        attention_bias=False,
    )
    hf_model = AutoModelForCausalLM.from_config(hf_cfg)
    hf_model.to(torch.bfloat16)
    hf_dir = root / "hf_qwen3"
    hf_dir.mkdir(parents=True, exist_ok=True)
    hf_model.save_pretrained(hf_dir)
    hf_tok.save_pretrained(hf_dir)
    return hf_dir


def _seed_all(seed: int = 2026) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    ttml.init.manual_seed(seed)
    ttml.autograd.AutoContext.get_instance().set_seed(seed)


class _StepRecorder(TrainerCallback):
    def __init__(self) -> None:
        self.steps: List[int] = []
        self.lrs: Dict[int, float] = {}
        self.rewards: Dict[int, float] = {}
        self.kl_means: Dict[int, float] = {}
        self.prompt_batches: Dict[int, List[str]] = {}
        self.completions: Dict[int, List[str]] = {}
        self.saved_opt_states: Dict[int, tuple[Dict[str, Any], Dict[str, np.ndarray]]] = {}

    def on_step_end(self, trainer: Any, step: int, **metrics: Any) -> None:
        self.steps.append(int(step))
        self.lrs[int(step)] = float(metrics["lr"])
        self.rewards[int(step)] = float(metrics["reward_mean"])
        self.kl_means[int(step)] = float(metrics.get("kl_mean", float("nan")))
        self.prompt_batches[int(step)] = list(metrics.get("prompts", []))
        self.completions[int(step)] = list(metrics.get("completions", []))

    def on_save(self, trainer: Any, step: int, path: str) -> None:
        if getattr(trainer, "_optimizer", None) is not None:
            self.saved_opt_states[int(step)] = _snapshot_optimizer_state(trainer._optimizer)


def _snapshot_optimizer_state(optimizer: Any) -> tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    """Return ``(scalars, tensors)`` flattened from ``optimizer.get_state_dict()``."""
    scalars: Dict[str, Any] = {}
    tensors: Dict[str, np.ndarray] = {}
    dev = ttml.autograd.AutoContext.get_instance().get_device()
    composer = ttnn.ConcatMeshToTensor(dev, dim=0) if dev is not None and dev.get_num_devices() > 1 else None

    def _to_np(t: ttnn.Tensor) -> np.ndarray:
        arr = ttnn.to_torch(t, mesh_composer=composer) if composer is not None else ttnn.to_torch(t)
        return arr.float().numpy().copy()

    def _walk(node: Any, prefix: str) -> None:
        if isinstance(node, ttml.NamedParameters):
            for fqn, tensor in node.items():
                key = f"{prefix}/{fqn}" if prefix else str(fqn)
                tensors[key] = _to_np(tensor.get_value())
        elif isinstance(node, dict):
            for k, v in node.items():
                _walk(v, f"{prefix}/{k}" if prefix else str(k))
        elif isinstance(node, (bool, int, float, str)):
            scalars[prefix] = node
        elif hasattr(node, "get_value"):
            tensors[prefix] = _to_np(node.get_value())
        elif isinstance(node, ttnn.Tensor):
            tensors[prefix] = _to_np(node)

    _walk(optimizer.get_state_dict(), "")
    return scalars, tensors


def _snapshot_params(model: Any, *, trainable_only: bool = False, mesh_device: Any = None) -> Dict[str, np.ndarray]:
    composer = ttnn.ConcatMeshToTensor(mesh_device, dim=0) if mesh_device is not None else None
    snap: Dict[str, np.ndarray] = {}
    for name, param in model.parameters().items():
        if trainable_only and not param.get_requires_grad():
            continue
        t = param.get_value()
        arr = ttnn.to_torch(t, mesh_composer=composer) if composer is not None else ttnn.to_torch(t)
        snap[name] = arr.float().numpy().copy()
    return snap


def _build_qwen3_transformer_cfg() -> SimpleNamespace:
    return SimpleNamespace(
        model_type="qwen3",
        max_sequence_length=64,
        runner_type="default",
        use_composite_sdpa=False,
    )


def _deterministic_dataset() -> Dataset:
    return Dataset.from_dict({"prompt": [f"tok{10 + i} tok{20 + i} tok{30 + i}" for i in range(8)]})


def _token_hash_reward(completions: List[str], prompts: List[str], **_kw: Any) -> List[float]:
    """Token-content-sensitive reward so different sampled tokens produce distinct advantages."""
    return [float(sum(ord(ch) for ch in c) % 17) / 10.0 - 0.1 * float(idx % 2) for idx, c in enumerate(completions)]


def _reset_and_close_device() -> None:
    ctx = ttml.autograd.AutoContext.get_instance()
    ctx.reset_graph()
    ctx.close_device()


# ---------------------------------------------------------------------------
# Real device end-to-end tests
# ---------------------------------------------------------------------------


@pytest.mark.requires_device
@pytest.mark.parametrize("use_lora", [False, True], ids=["dense", "lora_trainable_only"])
def test_grpo_dcp_exact_resume_on_device(monkeypatch, tmp_path: Path, release_metal_env, use_lora: bool):
    """Uninterrupted 4-step GRPO vs step-2 DCP crash-resume: proves RNG, AdamW, LR, cursor, CSV, and model parity."""
    release_metal_env()
    hf_dir = _build_tiny_hf_qwen3_dir(tmp_path)
    device_cfg = DeviceConfig({"mesh_shape": [1, 1], "enable_ddp": False, "enable_tp": False})
    opt_dict = {"type": "AdamW", "lr": 5e-3, "weight_decay": 0.0}
    peft_cfg = (
        LoraConfig(
            rank=4,
            alpha=8.0,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
        if use_lora
        else None
    )

    try:
        mesh = grpo_ttml_model.build_mesh(device_cfg)
        ttml.open_device_mesh(mesh, None, 1)
        dev = ttml.autograd.AutoContext.get_instance().get_device()
        monkeypatch.setattr(grpo_ttml_model, "open_device", lambda *args, **kwargs: dev)

        run_a_dir = tmp_path / f"run_a_{'lora' if use_lora else 'dense'}"
        cfg_a = GRPOConfig(
            epsilon=0.2,
            epsilon_high=0.28,
            loss_type="token_mean" if use_lora else "per_completion",
            kl_coef=0.01 if use_lora else 0.0,
            per_device_train_batch_size=4,
            num_iterations=1,
            gradient_accumulation_steps=1,
            logging_steps=1,
            output_dir=str(run_a_dir),
            checkpointing=True,
            checkpoint_interval=2,
            checkpoint_format="dcp",
            resume_from_checkpoint="latest",  # fresh-start path when no checkpoints exist yet
            prompts_to_train=8,
            temperature=1.0,
            max_completion_length=4,
            num_generations=2,
            warmup_steps=2,
            lr_scheduler_type="cosine_with_min_lr",
            min_lr_rate=0.1,
            rollout_backend="ttml_in_process_sync",
            log_completions=True,
            num_completions_to_print=4,
            peft_config=peft_cfg,
        )

        # ---- Run A: uninterrupted 4 steps ----
        _seed_all(2026)
        rec_a = _StepRecorder()
        trainer_a = GRPOTrainer(
            _build_qwen3_transformer_cfg(),
            device_cfg,
            str(hf_dir),
            _deterministic_dataset,
            cfg_a,
            reward_func=_token_hash_reward,
            optimizer_dict=opt_dict,
            callbacks=[rec_a],
        )
        init_trainable = _snapshot_params(trainer_a.model, trainable_only=True)
        trainer_a.train()
        assert trainer_a.global_step == 4
        assert rec_a.steps == [1, 2, 3, 4]
        final_params_a = _snapshot_params(trainer_a.model)
        # Prove trainable weights actually moved meaningfully (> 1e-3) during training.
        max_move = max(float(np.max(np.abs(final_params_a[k] - init_trainable[k]))) for k in init_trainable)
        assert (
            max_move > 1e-3
        ), f"Trainable weights barely moved (max_move={max_move}); equivalence test would be vacuous"
        del trainer_a
        gc.collect()

        # Verify DCP layout and trainable-only LoRA checkpointing
        step2_ckpt = run_a_dir / "checkpoints" / "grpo_step_2"
        step2_state = step2_ckpt / DCP_STATE_SUBDIR
        assert dcp.is_complete(str(step2_state))
        index_json = json.loads((step2_state / "index.json").read_text())
        saved_model_keys = [k for k in index_json["state"] if k.startswith("model/")]
        saved_opt_keys = [k for k in index_json["state"] if k.startswith("optimizer/")]
        assert saved_opt_keys, "DCP checkpoint must persist AdamW optimizer moments"
        if use_lora:
            assert saved_model_keys
            assert all(("lora_A" in k or "lora_B" in k) for k in saved_model_keys)
            assert (step2_ckpt / "peft_adapter" / "adapter_model.safetensors").is_file()
        else:
            assert len(saved_model_keys) > 10

        # ---- Run B: simulate crash AFTER step 4 with only step-2 checkpoint saved ----
        # Copy the ENTIRE 4-step grpo_metrics.csv (including post-checkpoint steps 3 & 4) so
        # GRPOMonitor.on_train_begin must truncate stale rows > 2 without producing duplicates.
        run_b_dir = tmp_path / f"run_b_{'lora' if use_lora else 'dense'}"
        shutil.copytree(step2_ckpt, run_b_dir / "checkpoints" / "grpo_step_2")
        run_b_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(run_a_dir / "grpo_metrics.csv", run_b_dir / "grpo_metrics.csv")

        cfg_b = GRPOConfig(
            epsilon=0.2,
            epsilon_high=0.28,
            loss_type="token_mean" if use_lora else "per_completion",
            kl_coef=0.01 if use_lora else 0.0,
            per_device_train_batch_size=4,
            num_iterations=1,
            gradient_accumulation_steps=1,
            logging_steps=1,
            output_dir=str(run_b_dir),
            checkpointing=True,
            checkpoint_interval=2,
            checkpoint_format="dcp",
            resume_from_checkpoint="latest",
            prompts_to_train=8,
            temperature=1.0,
            max_completion_length=4,
            num_generations=2,
            warmup_steps=2,
            lr_scheduler_type="cosine_with_min_lr",
            min_lr_rate=0.1,
            rollout_backend="ttml_in_process_sync",
            log_completions=True,
            num_completions_to_print=4,
            peft_config=peft_cfg,
        )

        # Scramble all RNGs before resume to prove DCP restores them bit-for-bit!
        _seed_all(99999)
        rec_b = _StepRecorder()
        trainer_b = GRPOTrainer(
            _build_qwen3_transformer_cfg(),
            device_cfg,
            str(hf_dir),
            _deterministic_dataset,
            cfg_b,
            reward_func=_token_hash_reward,
            optimizer_dict=opt_dict,
            callbacks=[rec_b],
        )
        assert trainer_b.global_step == 2
        assert trainer_b.rollout_sampler.weight_version == 2
        # Verify AdamW optimizer scalars and moment tensors match step-2 save directly (and moments are non-zero).
        saved_opt_scalars, saved_opt_tensors = rec_a.saved_opt_states[2]
        resumed_opt_scalars, resumed_opt_tensors = _snapshot_optimizer_state(trainer_b._optimizer)
        assert saved_opt_tensors, "Expected non-empty AdamW moment tensors at step 2"
        assert max(float(np.max(np.abs(v))) for v in saved_opt_tensors.values()) > 0.0
        assert resumed_opt_scalars == saved_opt_scalars
        assert set(resumed_opt_tensors.keys()) == set(saved_opt_tensors.keys())
        for k in saved_opt_tensors:
            np.testing.assert_array_equal(
                resumed_opt_tensors[k],
                saved_opt_tensors[k],
                err_msg=f"AdamW moment mismatch after DCP resume on {k}",
            )

        trainer_b.train()
        assert trainer_b.global_step == 4
        assert rec_b.steps == [3, 4]

        # Exact parity on prompt batches, sampled completions (proving RNG restore!), LR, rewards, KL, and weights.
        for s in (3, 4):
            assert rec_b.prompt_batches[s] == rec_a.prompt_batches[s]
            assert rec_b.completions[s] == rec_a.completions[s], f"Sampled completions diverged at step {s}"
            np.testing.assert_allclose(rec_b.lrs[s], rec_a.lrs[s], rtol=1e-7, atol=1e-9)
            np.testing.assert_allclose(rec_b.rewards[s], rec_a.rewards[s], rtol=1e-6, atol=1e-6)
            if use_lora:
                np.testing.assert_allclose(rec_b.kl_means[s], rec_a.kl_means[s], rtol=1e-4, atol=1e-4)

        final_params_b = _snapshot_params(trainer_b.model)
        assert set(final_params_b.keys()) == set(final_params_a.keys())
        for name in final_params_a:
            np.testing.assert_allclose(
                final_params_b[name],
                final_params_a[name],
                rtol=1e-4,
                atol=1e-4,
                err_msg=f"Final weight mismatch after DCP resume on {name}",
            )

        # CSV cleanly truncated stale post-checkpoint rows and now contains [1, 2, 3, 4] with no duplicates.
        with open(run_b_dir / "grpo_metrics.csv", "r", newline="") as f:
            rows_b = list(csv.reader(f))
        assert [int(r[0]) for r in rows_b[1:]] == [1, 2, 3, 4]

        # Verify setup_ttml_model can also load a DCP checkpoint directory directly as model_source.
        reloaded_model, _ = grpo_ttml_model.setup_ttml_model(
            _build_qwen3_transformer_cfg(), device_cfg, str(step2_ckpt), peft_config=peft_cfg
        )
        assert len(reloaded_model.parameters()) == len(final_params_a)

        # Verify convert_ttml_ckpt_to_hf.py converts a dense DCP checkpoint directory to HF safetensors.
        if not use_lora:
            import importlib.util

            conv_path = (
                Path(__file__).resolve().parents[2]
                / "sources"
                / "examples"
                / "grpo"
                / "convert_ttml_ckpt_to_hf.py"
            )
            spec = importlib.util.spec_from_file_location("convert_ttml_ckpt_to_hf", conv_path)
            assert spec is not None and spec.loader is not None
            conv_mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(conv_mod)
            hf_out = tmp_path / "converted_hf_step2"
            conv_mod.convert(step2_ckpt, hf_out, dtype=torch.bfloat16, root_prefix="Qwen3")
            assert (hf_out / "model.safetensors").is_file()
            assert (hf_out / "config.json").is_file()
    finally:
        _reset_and_close_device()


@pytest.mark.requires_device
def test_grpo_dcp_exact_resume_num_iterations_2_and_explicit_path(monkeypatch, tmp_path: Path, release_metal_env):
    """Exact DCP resume with num_iterations=2 (batch-aligned checkpoint_interval=2) and explicit resume path."""
    release_metal_env()
    hf_dir = _build_tiny_hf_qwen3_dir(tmp_path)
    device_cfg = DeviceConfig({"mesh_shape": [1, 1], "enable_ddp": False, "enable_tp": False})
    opt_dict = {"type": "AdamW", "lr": 5e-3, "weight_decay": 0.0}

    try:
        mesh = grpo_ttml_model.build_mesh(device_cfg)
        ttml.open_device_mesh(mesh, None, 1)
        dev = ttml.autograd.AutoContext.get_instance().get_device()
        monkeypatch.setattr(grpo_ttml_model, "open_device", lambda *args, **kwargs: dev)

        run_a_dir = tmp_path / "run_a_iter2"
        base_kw = dict(
            epsilon=0.2,
            per_device_train_batch_size=4,
            num_iterations=2,
            gradient_accumulation_steps=1,
            logging_steps=1,
            checkpointing=True,
            checkpoint_interval=2,
            checkpoint_format="dcp",
            prompts_to_train=4,  # 2 batches x 2 iters = 4 steps
            temperature=1.0,
            max_completion_length=4,
            num_generations=2,
            warmup_steps=1,
            rollout_backend="ttml_in_process_sync",
        )
        _seed_all(77)
        rec_a = _StepRecorder()
        trainer_a = GRPOTrainer(
            _build_qwen3_transformer_cfg(),
            device_cfg,
            str(hf_dir),
            _deterministic_dataset,
            GRPOConfig(output_dir=str(run_a_dir), **base_kw),
            reward_func=_token_hash_reward,
            optimizer_dict=opt_dict,
            callbacks=[rec_a],
        )
        trainer_a.train()
        assert rec_a.steps == [1, 2, 3, 4]
        params_a = _snapshot_params(trainer_a.model)
        del trainer_a
        gc.collect()

        # Resume explicitly from step 2 (end of batch 0) and finish batch 1 (steps 3 & 4).
        explicit_ckpt = str(run_a_dir / "checkpoints" / "grpo_step_2")
        _seed_all(12345)
        rec_b = _StepRecorder()
        trainer_b = GRPOTrainer(
            _build_qwen3_transformer_cfg(),
            device_cfg,
            str(hf_dir),
            _deterministic_dataset,
            GRPOConfig(output_dir=str(tmp_path / "run_b_iter2"), resume_from_checkpoint=explicit_ckpt, **base_kw),
            reward_func=_token_hash_reward,
            optimizer_dict=opt_dict,
            callbacks=[rec_b],
        )
        assert trainer_b.global_step == 2
        trainer_b.train()
        assert rec_b.steps == [3, 4]
        assert rec_b.completions[3] == rec_a.completions[3]
        params_b = _snapshot_params(trainer_b.model)
        for name in params_a:
            np.testing.assert_allclose(params_b[name], params_a[name], rtol=1e-4, atol=1e-4)
    finally:
        _reset_and_close_device()


@pytest.mark.requires_device
@pytest.mark.multi_device
def test_grpo_dcp_exact_resume_fsdp_multi_device(monkeypatch, tmp_path: Path, fresh_device_mesh):
    """Multi-device FSDP DCP save and exact resume over a [1, 2] mesh."""
    hf_dir = _build_tiny_hf_qwen3_dir(tmp_path)
    device_cfg = DeviceConfig(
        {"mesh_shape": [1, 2], "enable_ddp": False, "enable_tp": False, "enable_fsdp": True, "device_ids": []}
    )
    opt_dict = {"type": "AdamW", "lr": 5e-3, "weight_decay": 0.0}
    peft_cfg = LoraConfig(rank=4, alpha=8.0, target_modules=["q_proj", "v_proj", "o_proj"])

    with fresh_device_mesh((1, 2), ("dp", "fsdp"), what="GRPO DCP FSDP"):
        dev = ttml.autograd.AutoContext.get_instance().get_device()
        monkeypatch.setattr(grpo_ttml_model, "open_device", lambda *args, **kwargs: dev)

        run_a_dir = tmp_path / "fsdp_a"
        base_kw = dict(
            epsilon=0.2,
            per_device_train_batch_size=2,
            num_iterations=1,
            gradient_accumulation_steps=1,
            logging_steps=1,
            checkpointing=True,
            checkpoint_interval=1,
            checkpoint_format="dcp",
            prompts_to_train=4,  # 2 batches on 2 devices
            temperature=1.0,
            max_completion_length=4,
            num_generations=2,
            warmup_steps=0,
            kl_coef=0.01,
            peft_config=peft_cfg,
            rollout_backend="ttml_in_process_sync",
        )
        _seed_all(314)
        rec_a = _StepRecorder()
        trainer_a = GRPOTrainer(
            _build_qwen3_transformer_cfg(),
            device_cfg,
            str(hf_dir),
            _deterministic_dataset,
            GRPOConfig(output_dir=str(run_a_dir), **base_kw),
            reward_func=_token_hash_reward,
            optimizer_dict=opt_dict,
            callbacks=[rec_a],
        )
        trainer_a.train()
        assert rec_a.steps == [1, 2]
        lora_a = _snapshot_params(trainer_a.model, trainable_only=True, mesh_device=dev)
        del trainer_a
        gc.collect()

        # Resume from step 1 and run step 2 under FSDP.
        _seed_all(9999)
        rec_b = _StepRecorder()
        trainer_b = GRPOTrainer(
            _build_qwen3_transformer_cfg(),
            device_cfg,
            str(hf_dir),
            _deterministic_dataset,
            GRPOConfig(
                output_dir=str(tmp_path / "fsdp_b"),
                resume_from_checkpoint=str(run_a_dir / "checkpoints" / "grpo_step_1"),
                **base_kw,
            ),
            reward_func=_token_hash_reward,
            optimizer_dict=opt_dict,
            callbacks=[rec_b],
        )
        assert trainer_b.global_step == 1
        trainer_b.train()
        assert rec_b.steps == [2]
        assert rec_b.completions[2] == rec_a.completions[2]
        lora_b = _snapshot_params(trainer_b.model, trainable_only=True, mesh_device=dev)
        for name in lora_a:
            np.testing.assert_allclose(lora_b[name], lora_a[name], rtol=1e-4, atol=1e-4)


def test_dcp_checkpointing_reuse_trainer_hooks_and_private_exports(tmp_path: Path):
    """Covers DcpCheckpointing reuse, GRPOTrainer save/load hooks, shared sidecars, and private exports."""
    import ttml.trainers.grpo_trainer as grpo_pkg
    from ttml.trainers import DcpCheckpointing
    from ttml.trainers.grpo_trainer.dcp_io import _write_checkpoint_sidecars

    # 1. Internal DCP helpers are NOT publicly exported from ttml.trainers.grpo_trainer.
    for name in (
        "save_dcp_checkpoint",
        "load_dcp_checkpoint",
        "find_latest_grpo_checkpoint",
        "resolve_dcp_ranks",
    ):
        assert not hasattr(grpo_pkg, name), f"{name} should stay private out of grpo_trainer.__init__"

    # 2. DcpCheckpointing accepts ranks=[0] cleanly.
    cp = DcpCheckpointing(header={"run": "grpo"}, trainable_only=True, ranks=[0])
    assert cp.ranks == [0]

    # 3. GRPOTrainer.save_checkpoint / load_checkpoint honor checkpoint_saver / checkpoint_loader hooks.
    events = []
    stub = object.__new__(GRPOTrainer)
    stub.config = _cfg(output_dir=str(tmp_path), checkpointing=True, checkpoint_interval=1, num_iterations=1)
    stub.global_step = 3
    stub.metrics = {"lr": 1e-4}
    stub.model = object()
    stub._optimizer = None
    stub._lr_scheduler = None
    stub.rollout_batch_source = None
    stub.rollout_sampler = None
    stub.tokenizer = None
    stub.model_source = "dummy/model"
    stub._checkpoint_saver = lambda trainer, path: (events.append(("save", trainer.step, path)), path)[1]
    stub._checkpoint_loader = lambda trainer, path: (events.append(("load", path)), 7)[1]

    saved_path = stub.save_checkpoint()
    assert saved_path == str(tmp_path / "checkpoints" / "grpo_step_3")
    restored = stub.load_checkpoint(saved_path)
    assert restored == 7
    assert stub.global_step == 7
    assert stub.step == 7
    assert events == [("save", 3, saved_path), ("load", saved_path)]

    # 4. Shared _write_checkpoint_sidecars writes generation_config.json and timestamp.txt.
    sidecar_dir = tmp_path / "sidecars"
    _write_checkpoint_sidecars(sidecar_dir, grpo_config=stub.config)
    gen_cfg = json.loads((sidecar_dir / "generation_config.json").read_text(encoding="utf-8"))
    assert gen_cfg["temperature"] == stub.config.temperature
    assert gen_cfg["max_new_tokens"] == stub.config.max_completion_length
    assert (sidecar_dir / "timestamp.txt").is_file()


def test_legacy_checkpoint_format_and_async_mpi_load_guard(monkeypatch, tmp_path: Path, expect_error):
    """Covers checkpoint_format='legacy' saving to default/custom paths and ttt_remote_async load_checkpoint guard."""
    from ttml.trainers.grpo_trainer import grpo_trainer as grpo_mod

    written: list[str] = []

    def _fake_save(path, **_kw):
        Path(path).write_bytes(b"pkl")
        written.append(str(path))

    monkeypatch.setattr(grpo_mod.checkpointing, "save_checkpoint", _fake_save)

    stub = object.__new__(GRPOTrainer)
    stub.config = _cfg(output_dir=str(tmp_path), checkpoint_format="legacy", checkpointing=True)
    stub.global_step = 5
    stub.metrics = {"lr": 1e-4}
    stub.model = SimpleNamespace(parameters=lambda: {})
    stub._optimizer = None
    stub._lr_scheduler = None
    stub.rollout_batch_source = None
    stub.rollout_sampler = None
    stub.tokenizer = None
    stub.model_source = None
    stub._checkpoint_saver = None
    stub._checkpoint_loader = None

    custom_dir = tmp_path / "custom_legacy"
    out = stub.save_checkpoint(custom_dir)
    assert out == str(custom_dir)
    assert written == [str(custom_dir / "checkpoint.pkl")]
    assert (custom_dir / "generation_config.json").is_file()
    assert (custom_dir / "timestamp.txt").is_file()

    # Direct load_checkpoint on ttt_remote_async is rejected cleanly.
    async_stub = object.__new__(GRPOTrainer)
    async_stub.config = _cfg(
        rollout_backend="ttt_remote_async",
        remote_rollout=RemoteRolloutConfig(mesh_shape=[1, 1], max_batch_size=4, max_seq_len=64),
    )
    async_stub._checkpoint_loader = None
    with expect_error(ValueError, "ttt_remote_async"):
        async_stub.load_checkpoint(tmp_path / "any_ckpt")
