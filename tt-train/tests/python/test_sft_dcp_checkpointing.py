# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""``ttml.trainers.DcpCheckpointing``: SFTTrainer runs saved and resumed with ``ttml.distributed_checkpointing``.

A run interrupted after a save and resumed into a freshly built model must end where the uninterrupted run ends, bit
for bit: the parameters, the optimizer state, the data order and the generators all come back. A run saved with tensor
parallel over two devices resumes on one, its state resharded.
"""

from __future__ import annotations

import logging
import os
from functools import partial
from types import SimpleNamespace

import numpy as np
import pytest

import ttml
import ttml.distributed_checkpointing as dcp
from ttml.datasets import InMemoryDataloader, causal_lm_collate_fn
from ttml.models.llama import Llama, LlamaConfig
from ttml.modules import LoraConfig, LoraModel
from ttml.parallel import TPStrategy
from ttml.trainers import DcpCheckpointing, SFTConfig, SFTTrainer, TrainerCallback

pytestmark = pytest.mark.requires_device

VOCAB = 64
SEQ = 32
BATCH = 2
STEPS = 4


def _dataset(n: int = 24) -> list[dict]:
    rng = np.random.default_rng(0)
    tokens = rng.integers(0, VOCAB, (n, SEQ + 1))
    return [{"input_ids": row[:-1].tolist(), "labels": row[1:].tolist()} for row in tokens]


def _model(seed: int, lora: bool = False, tp_strategy: TPStrategy = TPStrategy.NONE):
    ttml.manual_seed(seed)
    np.random.seed(seed)  # LoRA's A is drawn from numpy's global generator
    model = Llama(
        LlamaConfig(
            hidden_size=64,
            num_attention_heads=2,
            num_key_value_heads=2,  # one per device under tensor parallel over two
            num_hidden_layers=2,
            intermediate_size=64,
            vocab_size=VOCAB,
            max_position_embeddings=SEQ,
            tp_strategy=tp_strategy,
        )
    )
    if lora:
        model = LoraModel(model, LoraConfig(rank=4, alpha=8, target_modules=["qkv_linear", "w2"]))
    return model


def _trainer(
    model,
    checkpoint_dir,
    io: DcpCheckpointing | None,
    save_interval: int = 0,
    callbacks=None,
    max_steps: int = STEPS,
    eval_interval: int = 0,
):
    collate = partial(causal_lm_collate_fn, seq_len=SEQ)
    loader = InMemoryDataloader(_dataset(), collate, batch_size=BATCH, shuffle=True, seed=1)
    evals = InMemoryDataloader(_dataset(4), collate, batch_size=BATCH, shuffle=False) if eval_interval else None
    return SFTTrainer(
        model,
        loader,
        evals,
        SFTConfig(
            max_steps=max_steps,
            eval_interval=eval_interval,
            save_interval=save_interval,
            checkpoint_dir=str(checkpoint_dir),
            disable_progress_bar=True,
        ),
        optimizer={"type": "AdamW", "lr": 1e-2},
        compute_loss_func=lambda logits, batch: ttml.parallel.cross_entropy_loss(
            logits, batch.labels, ttml.ops.ReduceType.MEAN
        ),
        checkpoint_saver=io.saver if io else None,
        checkpoint_loader=io.loader if io else None,
        callbacks=callbacks,
    )


def _state(model) -> dict[str, bytes]:
    return {name: array.tobytes() for name, array in dcp.canonical_parameters(model)}


@pytest.mark.parametrize("lora", [False, True], ids=["full", "lora"])
def test_a_resumed_run_ends_where_the_uninterrupted_one_does(tmp_path, lora):
    straight = _model(seed=0, lora=lora)
    _trainer(straight, tmp_path / "unused", None).train()

    io = DcpCheckpointing(header={"run": "test"}, trainable_only=lora)
    first = _model(seed=0, lora=lora)
    _trainer(first, tmp_path / "ckpt", io, save_interval=2, max_steps=2).train()

    # A fresh process would rebuild the model (and, for LoRA, reload its base) before resuming.
    resumed = _model(seed=1 if not lora else 0, lora=lora)
    trainer = _trainer(resumed, tmp_path / "ckpt", io)
    latest = io.latest(str(tmp_path / "ckpt"))
    assert latest is not None and latest.endswith("step_0000002")
    assert trainer.load_checkpoint(latest) == 2
    trainer.train()
    assert _state(resumed) == _state(straight)


def test_lora_checkpoints_hold_only_what_trains(tmp_path):
    io = DcpCheckpointing(trainable_only=True)
    model = _model(seed=0, lora=True)
    trainer = _trainer(model, tmp_path, io, save_interval=2)
    trainer.train()
    keys = set(dcp.read_index(str(tmp_path / "step_0000002")).entries)
    params = {k for k in keys if k.startswith("model/")}
    assert params and all(k.endswith(("/lora_A", "/lora_B")) for k in params), sorted(params)
    assert any(k.startswith("optimizer/") for k in keys)


def test_the_header_names_the_step_and_the_tt_metal_build(tmp_path):
    io = DcpCheckpointing(header={"model_config": {"hidden_size": 64}})
    trainer = _trainer(_model(seed=0), tmp_path, io, save_interval=2)
    trainer.train()
    header = dcp.read_header(str(tmp_path / "step_0000004"))
    assert header["step"] == 4 and header["model_config"] == {"hidden_size": 64}
    assert header["tt_metal_version"] not in ("", "unknown")


def test_keep_last_rotates_and_a_save_cut_short_is_skipped(tmp_path):
    saves = []

    class Saves(TrainerCallback):
        def on_save(self, trainer, step, path):
            saves.append(path)

    io = DcpCheckpointing(keep_last=2)
    _trainer(_model(seed=0), tmp_path, io, save_interval=1, callbacks=[Saves()]).train()
    assert sorted(os.listdir(tmp_path)) == ["step_0000003", "step_0000004"]
    assert saves == [str(tmp_path / dcp.step_dir_name(step)) for step in range(1, STEPS + 1)], "on_save gets the dir"
    (tmp_path / "step_0000009").mkdir()  # a save that died before writing its index
    assert io.latest(str(tmp_path)).endswith("step_0000004")


def test_on_save_reports_the_path_a_saver_returns(tmp_path):
    """A saver that writes somewhere else returns where, as a ``str`` or a ``pathlib.Path``; ``on_save`` gets a str."""
    saves = []

    class Saves(TrainerCallback):
        def on_save(self, trainer, step, path):
            saves.append(path)

    def saver(trainer, path):
        return tmp_path / f"elsewhere-{trainer.step}"

    _trainer(
        _model(seed=0), tmp_path, SimpleNamespace(saver=saver, loader=None), save_interval=2, callbacks=[Saves()]
    ).train()
    assert saves == [str(tmp_path / "elsewhere-2"), str(tmp_path / "elsewhere-4")]


class _Losses(TrainerCallback):
    def __init__(self) -> None:
        self.train: dict[int, float] = {}
        self.val: dict[int, float] = {}

    def on_step_end(self, trainer, step, loss, lr):
        self.train[step] = loss

    def on_eval_end(self, trainer, step, eval_loss):
        self.val[step] = eval_loss


def test_the_header_records_the_trainer_metrics(tmp_path):
    losses = _Losses()
    _trainer(_model(seed=0), tmp_path, DcpCheckpointing(), save_interval=1, callbacks=[losses], eval_interval=2).train()
    assert sorted(losses.val) == [2, 4]
    for step in range(1, STEPS + 1):
        metrics = dcp.read_header(str(tmp_path / dcp.step_dir_name(step)))["metrics"]
        validated = max((s for s in losses.val if s <= step), default=None)
        expected = {"train_loss": losses.train[step]}
        if validated is not None:  # the last validation so far, with the step it measured
            expected.update(val_loss=losses.val[validated], val_step=validated)
        assert metrics == expected, step


def test_keep_best_ranks_the_validation_loss_only_where_it_was_measured(tmp_path):
    losses = _Losses()
    io = DcpCheckpointing(keep_best=1)
    _trainer(_model(seed=0), tmp_path, io, save_interval=1, callbacks=[losses], eval_interval=2).train()
    best = min(losses.val, key=losses.val.get)
    # Steps 1 and 3 hold no validation of their own (3 carries step 2's), so they never rank.
    assert sorted(os.listdir(tmp_path)) == sorted({dcp.step_dir_name(best), dcp.step_dir_name(STEPS)})


def test_keep_best_ranks_by_a_metric_a_callback_sets(tmp_path):
    scores = {1: 5.0, 2: 9.0, 3: 1.0, 4: 2.0}

    class Score(TrainerCallback):
        def on_step_end(self, trainer, step, loss, lr):
            trainer.metrics["score"] = np.float32(scores[step])  # a numpy scalar is recorded as a number

    io = DcpCheckpointing(keep_last=1, keep_best=1, best_metric="score", best_mode="max")
    _trainer(_model(seed=0), tmp_path, io, save_interval=1, callbacks=[Score()]).train()
    assert sorted(os.listdir(tmp_path)) == ["step_0000002", "step_0000004"]
    assert dcp.read_header(str(tmp_path / "step_0000002"))["metrics"]["score"] == 9.0


def test_keep_best_by_a_metric_the_trainer_does_not_record_is_warned_about_once(tmp_path, caplog):
    io = DcpCheckpointing(keep_best=1, best_metric="val_los")
    with caplog.at_level(logging.WARNING, logger="ttml.trainers.dcp_checkpointing"):
        _trainer(_model(seed=0), tmp_path, io, save_interval=1, eval_interval=2).train()
    warned = [r.getMessage() for r in caplog.records if "best_metric 'val_los' is not a metric" in r.getMessage()]
    assert len(warned) == 1, warned
    assert os.listdir(tmp_path) == [dcp.step_dir_name(STEPS)], "nothing ranks: only the newest stays"


def test_the_pickle_default_is_deprecated(tmp_path):
    trainer = _trainer(_model(seed=0), tmp_path, None, save_interval=STEPS)
    with pytest.warns(DeprecationWarning, match="DcpCheckpointing"):
        trainer.train()


def _optimizer_state(checkpoint: str) -> dict[str, bytes]:
    return {name: a.tobytes() for name, a in dcp.iter_canonical(checkpoint, "optimizer/", role="optimizer_state")}


def _run_with_tensor_parallel(checkpoint_dir, io: DcpCheckpointing) -> tuple[dict[str, bytes], dict]:
    """Two steps with tensor parallel over the open two-device mesh, saved at step 2: the canonical parameters and the
    dataloader's state at the save. Nothing on the device outlives the call, so the mesh can close after it."""
    model = _model(seed=0, tp_strategy=TPStrategy.TENSOR)
    trainer = _trainer(model, checkpoint_dir, io, save_interval=2, max_steps=2)
    trainer.train()
    return _state(model), trainer.train_dataloader.get_state_dict()


def _resume_on_one_device(checkpoint_dir, io: DcpCheckpointing, resaved_dir) -> tuple[int, dict[str, bytes], dict, int]:
    """A fresh model on the open single device resumed from the newest checkpoint: the step it resumed at, its
    canonical parameters and dataloader state right after the load, and the step it then trained to. It also saves its
    state as loaded to *resaved_dir*, so the caller can compare the optimizer state it holds."""
    model = _model(seed=1)
    trainer = _trainer(model, checkpoint_dir, io)
    step = trainer.load_checkpoint(io.latest(str(checkpoint_dir)))
    state, position = _state(model), trainer.train_dataloader.get_state_dict()
    io.save(trainer, resaved_dir)
    trainer.train()
    return step, state, position, trainer.step


@pytest.mark.timeout(1800)
def test_a_run_saved_with_tensor_parallel_resumes_on_one_device(tmp_path, fresh_device_mesh):
    """Saved with tensor parallel over two devices, resumed on one: dcp reshards the parameters and the optimizer state,
    which come back bit for bit with the data position, and the run trains on to its last step."""
    io = DcpCheckpointing()
    ckpt, resaved = tmp_path / "ckpt", tmp_path / "resaved"
    with fresh_device_mesh((1, 2), ("dp", "tp"), what="tensor parallel over two devices"):
        saved, saved_position = _run_with_tensor_parallel(ckpt, io)
    with fresh_device_mesh((1, 1), ("dp", "tp"), what="one device"):
        step, state, position, last = _resume_on_one_device(ckpt, io, resaved)
    assert step == 2 and last == STEPS
    assert saved and state.keys() == saved.keys()
    assert [name for name in saved if state[name] != saved[name]] == [], "parameters that changed in the resharding"
    assert position == saved_position, "the data position"
    optimizer_state = _optimizer_state(str(ckpt / dcp.step_dir_name(2)))
    assert optimizer_state, "premise: the checkpoint holds the optimizer state"
    assert _optimizer_state(str(resaved)) == optimizer_state, "the optimizer state, as the resumed model holds it"
