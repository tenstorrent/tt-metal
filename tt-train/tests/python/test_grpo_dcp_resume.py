# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Host and device tests for GRPO DCP checkpointing and exact resuming (#69969)."""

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
from transformers import AutoConfig, AutoModelForCausalLM, PreTrainedTokenizerFast
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

import ttml.distributed_checkpointing as dcp
from ttml.common.config import DeviceConfig
from ttml.modules.lora import LoraConfig, LoraModel
from ttml.trainers.callback import TrainerCallback
from ttml.trainers.grpo_trainer import (
    GRPOConfig,
    GRPOTrainer,
    RemoteRolloutConfig,
    RolloutBatch,
    RolloutSampler,
    find_latest_grpo_checkpoint,
    load_dcp_checkpoint,
    resolve_dcp_ranks,
    save_dcp_checkpoint,
)
from ttml.trainers.grpo_trainer.dcp_io import DCP_STATE_SUBDIR, _TrainableDcpModelView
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


def test_grpo_config_checkpoint_format_and_resume_validation(expect_error):
    cfg = _cfg()
    assert cfg.checkpoint_format == "dcp"
    assert cfg.resume_from_checkpoint is None

    assert _cfg(checkpoint_format="legacy").checkpoint_format == "legacy"
    assert _cfg(resume_from_checkpoint="latest").resume_from_checkpoint == "latest"
    assert _cfg(resume_from_checkpoint="/tmp/ckpt").resume_from_checkpoint == "/tmp/ckpt"

    with expect_error(ValueError, "checkpoint_format"):
        _cfg(checkpoint_format="pickle")
    with expect_error(TypeError, "resume_from_checkpoint"):
        _cfg(resume_from_checkpoint=123)  # type: ignore[arg-type]
    with expect_error(ValueError, "resume_from_checkpoint"):
        _cfg(resume_from_checkpoint="   ")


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

    # 3. AsyncRemoteRolloutBatchSource
    async_src = AsyncRemoteRolloutBatchSource(
        client=SimpleNamespace(),
        num_batches=4,
        batch_prompts=1,
        num_generations=2,
        max_completion_length=4,
        weight_sync_every=1,
        max_staleness=1,
    )
    async_src._batches_left = 2
    async_src._step = 2
    async_src._pushed_version = 2
    a_state = async_src.get_state_dict()
    async_resumed = AsyncRemoteRolloutBatchSource(
        client=SimpleNamespace(),
        num_batches=4,
        batch_prompts=1,
        num_generations=2,
        max_completion_length=4,
        weight_sync_every=1,
        max_staleness=1,
    )
    async_resumed.set_state_dict(a_state)
    assert async_resumed._batches_left == 2
    assert async_resumed._step == 2
    assert async_resumed._pushed_version is None

    # 4. SyncRemoteRolloutBatchSource with HttpRolloutClient
    http_client = HttpRolloutClient(
        worker_url="http://127.0.0.1:9999",
        weight_sender=SimpleNamespace(),
        num_generations=2,
        max_completion_length=4,
    )
    http_sync_src = SyncRemoteRolloutBatchSource(
        client=http_client,
        prompts=prompts,
        extra_columns=extra,
        batch_prompts=1,
        tokenizer=tok,
        reward_funcs=[_const_reward],
        num_generations=2,
        max_completion_length=4,
        weight_sync_every=1,
    )
    http_sync_src._next_batch_idx = 2
    http_sync_src._pushed_version = 2
    hs_state = http_sync_src.get_state_dict()
    http_sync_resumed = SyncRemoteRolloutBatchSource(
        client=HttpRolloutClient(
            worker_url="http://127.0.0.1:9999",
            weight_sender=SimpleNamespace(),
            num_generations=2,
            max_completion_length=4,
        ),
        prompts=prompts,
        extra_columns=extra,
        batch_prompts=1,
        tokenizer=tok,
        reward_funcs=[_const_reward],
        num_generations=2,
        max_completion_length=4,
        weight_sync_every=1,
    )
    http_sync_resumed.set_state_dict(hs_state)
    assert http_sync_resumed._next_batch_idx == 2
    assert http_sync_resumed._pushed_version is None

    # 5. AsyncRemoteRolloutBatchSource with AsyncHttpRolloutClient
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
    assert async_http_cli_resumed._prompt_cursor == 2
    assert async_http_cli_resumed._initial_pushed is False
    assert http_async_resumed._step == 2
    assert http_async_resumed._pushed_version is None


def test_resolve_dcp_ranks_andy_67866_mpi_integration(expect_error):
    def fn_without_ranks(path, *, model=None):
        pass

    def fn_with_ranks(path, *, model=None, ranks=None):
        pass

    non_mpi_cfg = _cfg(rollout_backend="ttml_in_process_sync")
    assert resolve_dcp_ranks(non_mpi_cfg, fn_without_ranks) is None
    assert resolve_dcp_ranks(non_mpi_cfg, fn_with_ranks) is None

    mpi_cfg = _cfg(
        rollout_backend="ttt_remote_sync",
        remote_rollout=RemoteRolloutConfig(mesh_shape=[1, 1], max_batch_size=4, max_seq_len=64),
    )
    assert resolve_dcp_ranks(mpi_cfg, fn_with_ranks) == [0]
    with expect_error(RuntimeError, "#67866"):
        resolve_dcp_ranks(mpi_cfg, fn_without_ranks)


def test_dcp_io_forwards_ranks_trainable_only_and_finds_latest(monkeypatch, tmp_path):
    calls: List[tuple[str, Dict[str, Any]]] = []

    def fake_save_native(
        path,
        *,
        model=None,
        optimizer=None,
        scheduler=None,
        dataloader=None,
        header=None,
        rng=True,
        overwrite=False,
        trainable_only=False,
        ranks=None,
    ):
        Path(path).mkdir(parents=True, exist_ok=True)
        (Path(path) / "complete").write_text("ok")
        calls.append(
            (
                "save_native",
                dict(path=str(path), model=model, trainable_only=trainable_only, ranks=ranks, header=header),
            )
        )

    def fake_load_native(
        path,
        *,
        model=None,
        optimizer=None,
        scheduler=None,
        dataloader=None,
        rng=True,
        strict=True,
        trainable_only=False,
        ranks=None,
    ):
        calls.append(("load_native", dict(path=str(path), model=model, trainable_only=trainable_only, ranks=ranks)))

    monkeypatch.setattr(dcp, "save", fake_save_native)
    monkeypatch.setattr(dcp, "load", fake_load_native)
    monkeypatch.setattr(dcp, "read_header", lambda p: {"global_step": 4})
    monkeypatch.setattr(dcp, "is_complete", lambda p: (Path(p) / "complete").exists())

    from ttml.trainers.grpo_trainer import dcp_io

    class _FakeLora:
        pass

    monkeypatch.setattr(dcp_io, "LoraModel", _FakeLora)
    fake_lora = _FakeLora()
    mpi_cfg = _cfg(
        output_dir=str(tmp_path),
        rollout_backend="ttt_remote_async",
        remote_rollout=RemoteRolloutConfig(mesh_shape=[1, 1], max_batch_size=4, max_seq_len=64),
    )
    ckpt2 = save_dcp_checkpoint(fake_lora, 2, str(tmp_path), grpo_config=mpi_cfg, learning_rate=1e-4)
    ckpt4 = save_dcp_checkpoint(fake_lora, 4, str(tmp_path), grpo_config=mpi_cfg, learning_rate=5e-5)
    # Create an incomplete step 6 checkpoint that must be ignored by find_latest_grpo_checkpoint
    (tmp_path / "checkpoints" / "grpo_step_6" / DCP_STATE_SUBDIR).mkdir(parents=True)

    assert calls[0][1]["ranks"] == [0]
    assert calls[0][1]["trainable_only"] is True
    assert calls[0][1]["model"] is fake_lora
    assert find_latest_grpo_checkpoint(tmp_path) == ckpt4
    assert Path(ckpt2).name == "grpo_step_2"

    hdr = load_dcp_checkpoint(ckpt4, model=fake_lora, grpo_config=mpi_cfg)
    assert hdr["global_step"] == 4
    assert calls[-1][1]["ranks"] == [0]
    assert calls[-1][1]["trainable_only"] is True

    # Fallback when dcp.save/load do NOT accept trainable_only: wraps LoraModel in _TrainableDcpModelView
    def fake_save_compat(
        path, *, model=None, optimizer=None, scheduler=None, dataloader=None, header=None, rng=True, overwrite=False
    ):
        calls.append(("save_compat", dict(model=model)))

    monkeypatch.setattr(dcp, "save", fake_save_compat)
    save_dcp_checkpoint(fake_lora, 8, str(tmp_path), grpo_config=_cfg(output_dir=str(tmp_path)))
    assert isinstance(calls[-1][1]["model"], _TrainableDcpModelView)


# ---------------------------------------------------------------------------
# Real Blackhole HW exact-resume tests (dense + LoRA trainable-only)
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

    def on_step_end(self, trainer: Any, step: int, **metrics: Any) -> None:
        self.steps.append(int(step))
        self.lrs[int(step)] = float(metrics["lr"])
        self.rewards[int(step)] = float(metrics["reward_mean"])
        self.kl_means[int(step)] = float(metrics.get("kl_mean", 0.0))
        self.prompt_batches[int(step)] = list(metrics.get("prompts", []))


def _snapshot_params(model: Any, *, trainable_only: bool = False) -> Dict[str, np.ndarray]:
    snap: Dict[str, np.ndarray] = {}
    for name, param in model.parameters().items():
        if trainable_only and not param.get_requires_grad():
            continue
        snap[name] = ttnn.to_torch(param.get_value()).float().numpy().copy()
    return snap


def _build_qwen3_transformer_cfg() -> SimpleNamespace:
    return SimpleNamespace(
        model_type="qwen3",
        max_sequence_length=64,
        runner_type="default",
        use_composite_sdpa=False,
    )


def _ensure_single_device_mesh(monkeypatch, device_cfg: DeviceConfig) -> Any:
    """Open a 1x1 named mesh once for the pytest process and override ``grpo_ttml_model.open_device`` to reuse it."""
    from ttml.trainers.grpo_trainer import grpo_ttml_model

    if ttml.maybe_mesh() is None:
        ttml.close_device_mesh()
        mesh = grpo_ttml_model.build_mesh(device_cfg)
        ttml.open_device_mesh(mesh, None, 1)
    dev = ttml.autograd.AutoContext.get_instance().get_device()
    monkeypatch.setattr(grpo_ttml_model, "open_device", lambda *args, **kwargs: dev)
    return dev


def _deterministic_dataset() -> Dataset:
    return Dataset.from_dict({"prompt": [f"tok{10 + i} tok{20 + i} tok{30 + i}" for i in range(8)]})


def _length_reward(completions: List[str], prompts: List[str], **_kw: Any) -> List[float]:
    return [float(len(c.split())) - 0.1 * float(idx % 2) for idx, c in enumerate(completions)]


@pytest.mark.requires_device
@pytest.mark.parametrize("use_lora", [False, True], ids=["dense", "lora_trainable_only"])
def test_grpo_dcp_exact_resume_on_device(monkeypatch, tmp_path: Path, use_lora: bool):
    """Uninterrupted 4-step GRPO vs 2 steps + DCP save + fresh GRPOTrainer exact resume + 2 steps on Blackhole."""
    hf_dir = _build_tiny_hf_qwen3_dir(tmp_path)
    device_cfg = DeviceConfig({"mesh_shape": [1, 1], "enable_ddp": False, "enable_tp": False})
    _ensure_single_device_mesh(monkeypatch, device_cfg)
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

    # ---- Run A: uninterrupted 4 steps (saves DCP checkpoint at step 2 & step 4) ----
    _seed_all(2026)
    rec_a = _StepRecorder()
    trainer_a = GRPOTrainer(
        _build_qwen3_transformer_cfg(),
        device_cfg,
        str(hf_dir),
        _deterministic_dataset,
        cfg_a,
        reward_func=_length_reward,
        optimizer_dict=opt_dict,
        callbacks=[rec_a],
    )
    trainer_a.train()
    assert trainer_a.global_step == 4
    assert rec_a.steps == [1, 2, 3, 4]
    final_params_a = _snapshot_params(trainer_a.model)
    del trainer_a
    gc.collect()

    # Verify DCP state layout and trainable-only LoRA checkpointing
    step2_ckpt = run_a_dir / "checkpoints" / "grpo_step_2"
    step2_state = step2_ckpt / DCP_STATE_SUBDIR
    assert dcp.is_complete(str(step2_state))
    index_json = json.loads((step2_state / "index.json").read_text())
    saved_model_keys = [k for k in index_json["state"] if k.startswith("model/")]
    if use_lora:
        assert saved_model_keys, "LoRA DCP checkpoint must save adapter parameters"
        assert all(("lora_A" in k or "lora_B" in k) for k in saved_model_keys), (
            f"Expected trainable-only LoRA DCP checkpoint, found non-LoRA keys: "
            f"{[k for k in saved_model_keys if 'lora_' not in k][:5]}"
        )
        assert (step2_ckpt / "peft_adapter" / "adapter_model.safetensors").is_file()
    else:
        assert len(saved_model_keys) > 10

    # ---- Run B: fresh trainer resuming from Run A's step-2 DCP checkpoint ----
    # Copy step-2 checkpoint + steps 1..2 CSV into run_b_dir so resume_from_checkpoint="latest" picks step 2.
    run_b_dir = tmp_path / f"run_b_{'lora' if use_lora else 'dense'}"
    shutil.copytree(step2_ckpt, run_b_dir / "checkpoints" / "grpo_step_2")
    with open(run_a_dir / "grpo_metrics.csv", "r", newline="") as f:
        rows_a = list(csv.reader(f))
    run_b_dir.mkdir(parents=True, exist_ok=True)
    with open(run_b_dir / "grpo_metrics.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(rows_a[0])
        writer.writerows(rows_a[1:3])  # steps 1 & 2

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

    # Deliberately scramble RNGs before constructing trainer_b to prove DCP restores them!
    _seed_all(99999)
    rec_b = _StepRecorder()
    trainer_b = GRPOTrainer(
        _build_qwen3_transformer_cfg(),
        device_cfg,
        str(hf_dir),
        _deterministic_dataset,
        cfg_b,
        reward_func=_length_reward,
        optimizer_dict=opt_dict,
        callbacks=[rec_b],
    )
    assert trainer_b.global_step == 2
    assert trainer_b.rollout_sampler.weight_version == 2

    trainer_b.train()
    assert trainer_b.global_step == 4
    assert rec_b.steps == [3, 4]

    # Exact parity on prompt batches, LR schedule, rewards, KL, and final weights
    for s in (3, 4):
        assert rec_b.prompt_batches[s] == rec_a.prompt_batches[s], f"Prompt batch mismatch at step {s}"
        np.testing.assert_allclose(rec_b.lrs[s], rec_a.lrs[s], rtol=1e-7, atol=1e-9)
        np.testing.assert_allclose(rec_b.rewards[s], rec_a.rewards[s], rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(rec_b.kl_means[s], rec_a.kl_means[s], rtol=1e-4, atol=1e-4)

    final_params_b = _snapshot_params(trainer_b.model)
    assert set(final_params_b.keys()) == set(final_params_a.keys())
    for name in final_params_a:
        np.testing.assert_allclose(
            final_params_b[name],
            final_params_a[name],
            rtol=1e-3,
            atol=1e-3,
            err_msg=f"Final weight mismatch after DCP resume on {name}",
        )

    # CSV cleanly contains all 4 steps [1, 2, 3, 4] without clobbering pre-resume rows
    with open(run_b_dir / "grpo_metrics.csv", "r", newline="") as f:
        rows_b = list(csv.reader(f))
    assert [int(r[0]) for r in rows_b[1:]] == [1, 2, 3, 4]
