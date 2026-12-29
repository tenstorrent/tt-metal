# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Shared fixtures and builders for ``ttml.jobs`` unit and device tests."""

from __future__ import annotations

import importlib
from typing import Any

import numpy as np

import ttml
from ttml.jobs import InMemoryProvider, JobCallback, TrainingJob

SEQ = 32
SFT_KEYS = ("eval_on_start", "eval_on_end")


def examples(n: int, seed: int, vocab: int = 128) -> list[dict]:
    """Prompt/response examples of varying lengths up to SEQ."""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        length = SEQ - 3 * (i % 4)
        ids = rng.integers(1, vocab, length + 1).tolist()
        prompt = 8
        labels = [-100] * (prompt - 1) + ids[prompt:]
        out.append({"input_ids": ids[:-1], "labels": labels[:length]})
    return out


def provider(vocab: int = 128) -> InMemoryProvider:
    return InMemoryProvider(examples(8, seed=0, vocab=vocab), examples(3, seed=1, vocab=vocab))


def job_config(model_source="org/dummy", out=None, lora=True, fmt=None, **keys) -> dict:
    """A small SFT run in train.py's YAML layout."""
    sft: dict[str, Any] = {"data": {"provider": "in_memory"}}
    if lora:
        sft["lora"] = {"r": 4, "alpha": 8, "target_modules": ["q_proj", "v_proj"]}
    training: dict[str, Any] = {
        "model_source": str(model_source) if model_source is not None else None,
        "seed": 0,
        "batch_size": 2,
        "validation_batch_size": 2,
        "max_steps": 4,
        "eval_every": 0,
        "optimizer": {"type": "AdamW", "lr": 1e-3},
        "sft_config": sft,
    }
    if out is not None:
        training.update(checkpoint_dir=str(out), model_save_interval=2)
        sft["checkpoint"] = {"format": fmt or ("peft" if lora else "hf")}
    for key, value in keys.items():
        (sft if key in SFT_KEYS else training)[key] = value
    return {"training_config": training, "transformer_config": {"max_sequence_length": SEQ}}


def sft_block(config: dict) -> dict:
    return config["training_config"]["sft_config"]


class Record(JobCallback):
    """Records every TrainerCallback and JobCallback event and per-step losses."""

    def __init__(self) -> None:
        self.events: list[tuple] = []
        self.step_losses: dict[int, float] = {}

    def on_step_end(self, trainer, step, *args, **kwargs):
        self.events.append(("step", step, trainer.epoch))
        if args:
            self.step_losses[step] = float(args[0])

    def on_eval_end(self, trainer, step, eval_loss):
        self.events.append(("eval", step, eval_loss))

    def on_save(self, trainer, step, path):
        self.events.append(("save", step, path))

    def on_train_end(self, trainer):
        self.events.append(("end",))

    def on_setup_error(self, job, exception):
        self.events.append(("setup_error", type(exception).__name__))

    def on_train_error(self, trainer, exception):
        self.events.append(("train_error", str(exception)))

    def of(self, kind: str) -> list[tuple]:
        return [event[1:] for event in self.events if event[0] == kind]


class KeepWeights(JobCallback):
    """Snapshots canonical parameter bytes when training ends."""

    def __init__(self, into: dict[str, bytes]) -> None:
        self.into = into

    def on_train_end(self, trainer):
        from sft_test_helpers import canonical_param_bytes

        self.into.update(canonical_param_bytes(trainer.model))


def run_job(job: TrainingJob, config: Any) -> None:
    try:
        job.setup(config)
        job.train()
    finally:
        job.cleanup()


_DEFAULT_DATASET = object()


def refused_before_device(
    config: Any, error: type[BaseException], message: str, expect_error, dataset: Any = _DEFAULT_DATASET
) -> Record:
    """Set *config* up and expect *error*, reported to ``on_setup_error``, with no device opened."""
    record = Record()
    resolved_dataset = provider() if dataset is _DEFAULT_DATASET else dataset
    job = TrainingJob([record], dataset=resolved_dataset)
    try:
        with expect_error(error, message):
            job.setup(config)
        assert record.events == [("setup_error", error.__name__)] and not job._mesh_open
    finally:
        job.cleanup()
    return record


def assert_weight_deltas_match(
    ref_init: dict[str, np.ndarray],
    ref_final: dict[str, np.ndarray],
    got_init: dict[str, np.ndarray],
    got_final: dict[str, np.ndarray],
    *,
    max_rel_l2: float,
) -> float:
    """Compare parameter updates (final - init) via relative L2; returns the largest measured relative L2 error."""
    expected_keys = set(ref_init)
    assert set(ref_final) == expected_keys, f"ref_final key mismatch: {set(ref_final) ^ expected_keys}"
    assert set(got_init) == expected_keys, f"got_init key mismatch: {set(got_init) ^ expected_keys}"
    assert set(got_final) == expected_keys, f"got_final key mismatch: {set(got_final) ^ expected_keys}"
    worst = 0.0
    moved_any = False
    for name in ref_init:
        d_ref = ref_final[name] - ref_init[name]
        d_got = got_final[name] - got_init[name]
        ref_norm = float(np.linalg.norm(d_ref))
        if ref_norm == 0.0:
            assert float(np.linalg.norm(d_got)) == 0.0, f"{name}: unexpected non-zero update"
            continue
        moved_any = True
        rel_l2 = float(np.linalg.norm(d_got - d_ref) / ref_norm)
        worst = max(worst, rel_l2)
        assert rel_l2 <= max_rel_l2, f"{name}: weight-delta rel_l2={rel_l2:.4f} > {max_rel_l2}"
    assert moved_any, "no parameter moved during training"
    return worst


def snapshot_registries() -> list[tuple[Any, Any]]:
    model = importlib.import_module("ttml.jobs.model")
    data = importlib.import_module("ttml.jobs.data")
    sft = importlib.import_module("ttml.jobs.strategies.sft")
    strategy = importlib.import_module("ttml.jobs.strategies")
    presets_mod = importlib.import_module("ttml.jobs.presets")
    return [
        (model._MODEL_PROVIDERS._factories, dict(model._MODEL_PROVIDERS._factories)),
        (data._DATASET_PROVIDERS._factories, dict(data._DATASET_PROVIDERS._factories)),
        (sft._LOSSES._factories, dict(sft._LOSSES._factories)),
        (strategy._STRATEGIES, dict(strategy._STRATEGIES)),
        (strategy._BY_CONFIG_KEY, dict(strategy._BY_CONFIG_KEY)),
        (ttml.optimizers._py_optimizer_registry, dict(ttml.optimizers._py_optimizer_registry)),
        (presets_mod._MODELS, dict(presets_mod._MODELS)),
        (presets_mod._PRESETS, dict(presets_mod._PRESETS)),
        (
            presets_mod,
            {
                "_builtin_models_loaded": presets_mod._builtin_models_loaded,
                "_builtins_loaded": presets_mod._builtins_loaded,
            },
        ),
    ]


def restore_registries(saved: list[tuple[Any, Any]]) -> None:
    for registry, before in saved:
        if isinstance(registry, dict):
            registry.clear()
            registry.update(before)
        else:
            for attr, val in before.items():
                setattr(registry, attr, val)


def write_minimal_dcp_state(state_dir, user_header: dict) -> None:
    """Write a real minimal DCP index.json + header.json on disk (host-only, no mocks)."""
    import ttml.distributed_checkpointing as dcp
    from ttml.distributed_checkpointing import _index

    state_dir.mkdir(parents=True, exist_ok=True)
    _index.write_index(
        str(state_dir),
        dcp.Index(checkpoint_id=state_dir.name, world={"group_size": 1, "ranks": []}, files=[], entries={}, scalars={}),
    )
    _index.write_header(
        str(state_dir),
        {
            "format": _index.FORMAT,
            "version": _index.VERSION,
            "checkpoint_id": state_dir.name,
            "user": user_header,
            "train_state": {},
        },
    )
