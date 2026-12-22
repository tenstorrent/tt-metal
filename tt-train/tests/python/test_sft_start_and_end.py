# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""``SFTConfig.eval_on_start``, ``eval_on_end`` and ``save_on_end``; and ``SFTTrainer.epoch``.

Exercises real ``Llama`` + ``ttml.autograd.Tensor`` training/eval/checkpointing on device (with one device-free config
guard test).
"""

from __future__ import annotations

import math
from functools import partial

import numpy as np
import pytest

import ttml
from ttml.datasets import Batch, InMemoryDataloader, causal_lm_collate_fn
from ttml.models.llama import Llama, LlamaConfig
from ttml.trainers import SFTConfig, SFTTrainer, TrainerCallback

VOCAB = 64
SEQ = 32
ON_START_AND_END = {"eval_on_start": True, "eval_on_end": True, "save_on_end": True}


class _Events(TrainerCallback):
    """The run's events in order, and its validation losses by step."""

    def __init__(self) -> None:
        self.events: list[tuple] = []
        self.val_losses: dict[int, float] = {}

    def on_train_begin(self, trainer):
        self.events.append(("begin",))

    def on_step_end(self, trainer, step, *args, **kwargs):
        self.events.append(("step", step))

    def on_eval_end(self, trainer, step, eval_loss):
        self.events.append(("eval", step))
        self.val_losses[step] = eval_loss

    def on_save(self, trainer, step, path):
        self.events.append(("save", step))

    def on_train_end(self, trainer):
        self.events.append(("end",))

    def steps(self, kind: str) -> list[int]:
        return [event[1] for event in self.events if event[0] == kind]


class _NoEpochs:
    """A train dataloader that counts no epochs."""

    def __init__(self, loader) -> None:
        self.loader = loader

    def __iter__(self):
        return iter(self.loader)


def _noop_saver(trainer, path):
    return None


@pytest.fixture(autouse=True)
def _reset_graph_after_device_test(request):
    yield
    if request.node.get_closest_marker("requires_device") is not None:
        ttml.autograd.AutoContext.get_instance().reset_graph()


def test_save_on_end_requires_checkpoint_dir(expect_error):
    with expect_error(ValueError, "checkpoint_dir must be a non-empty path"):
        SFTTrainer(
            object(),
            [],
            None,
            SFTConfig(max_steps=1, save_interval=0, save_on_end=True, checkpoint_dir=""),
        )


# ── Device: real Llama start/end eval, save, and epoch ──


def _device_llama() -> Llama:
    ttml.manual_seed(0)
    return Llama(
        LlamaConfig(
            hidden_size=64,
            num_attention_heads=2,
            num_key_value_heads=1,
            num_hidden_layers=1,
            intermediate_size=64,
            vocab_size=VOCAB,
            max_position_embeddings=SEQ,
        )
    )


def _causal_loader(seed: int, n: int = 8, batch_size: int = 2) -> InMemoryDataloader:
    tokens = np.random.default_rng(seed).integers(0, VOCAB, (n, SEQ + 1))
    data = [{"input_ids": row[:-1].tolist(), "labels": row[1:].tolist()} for row in tokens]
    return InMemoryDataloader(data, partial(causal_lm_collate_fn, seq_len=SEQ), batch_size=batch_size, shuffle=False)


def _make_trainer(
    tmp_path,
    *,
    max_steps: int = 3,
    eval_interval: int = 2,
    save_interval: int = 0,
    eval_data: bool = True,
    loaders=None,
    resume_at: int | None = None,
    callbacks=(),
    gradient_accumulation_steps: int = 1,
    disable_progress_bar: bool = True,
    checkpoint_saver=_noop_saver,
    compute_loss_func=None,
    **flags,
) -> tuple[SFTTrainer, _Events]:
    train_loader, eval_loader = loaders or (_causal_loader(seed=0), _causal_loader(seed=1) if eval_data else None)
    record = _Events()
    trainer = SFTTrainer(
        _device_llama(),
        train_loader,
        eval_loader,
        SFTConfig(
            max_steps=max_steps,
            eval_interval=eval_interval,
            save_interval=save_interval,
            gradient_accumulation_steps=gradient_accumulation_steps,
            checkpoint_dir=str(tmp_path),
            disable_progress_bar=disable_progress_bar,
            **flags,
        ),
        optimizer={"type": "AdamW", "lr": 1e-2},
        compute_loss_func=compute_loss_func,
        callbacks=[record, *callbacks],
        checkpoint_saver=checkpoint_saver,
        checkpoint_loader=(lambda trainer, path: resume_at) if resume_at is not None else None,
    )
    if resume_at is not None:
        trainer.load_checkpoint(str(tmp_path / "resume"))
    return trainer, record


@pytest.mark.requires_device
def test_default_intervals_and_start_end_event_ordering(tmp_path):
    trainer, record = _make_trainer(tmp_path, save_interval=2)
    trainer.train()
    assert record.events == [("begin",), ("step", 1), ("step", 2), ("eval", 2), ("save", 2), ("step", 3), ("end",)]

    trainer, record = _make_trainer(tmp_path, **ON_START_AND_END)
    trainer.train()
    assert record.events == [
        ("begin",),
        ("eval", 0),
        ("step", 1),
        ("step", 2),
        ("eval", 2),
        ("step", 3),
        ("eval", 3),
        ("save", 3),
        ("end",),
    ]
    assert all(np.isfinite(record.val_losses[s]) for s in (0, 2, 3))

    # Final step on both intervals: validated and saved once, eval strictly before save.
    trainer, record = _make_trainer(tmp_path, max_steps=4, eval_interval=2, save_interval=2, **ON_START_AND_END)
    trainer.train()
    assert record.steps("eval") == [0, 2, 4] and record.steps("save") == [2, 4]
    assert record.events[-3:] == [("eval", 4), ("save", 4), ("end",)]

    # Final step on save_interval but NOT eval_interval: eval_on_end must still run BEFORE save_interval saves step 4.
    trainer, record = _make_trainer(tmp_path, max_steps=4, eval_interval=3, save_interval=2, **ON_START_AND_END)
    trainer.train()
    assert record.steps("eval") == [0, 3, 4] and record.steps("save") == [2, 4]
    assert record.events[-3:] == [("eval", 4), ("save", 4), ("end",)]
    assert all(np.isfinite(record.val_losses[s]) for s in (0, 3, 4))

    # Without eval_dataloader, nothing is validated.
    trainer, record = _make_trainer(tmp_path, eval_data=False, **ON_START_AND_END)
    trainer.train()
    assert record.events == [("begin",), ("step", 1), ("step", 2), ("step", 3), ("save", 3), ("end",)]

    # Each flag works independently for max_steps > 0 without triggering the others.
    for kw, expected_evals, expected_saves in (
        ({"eval_on_start": True}, [0], []),
        ({"eval_on_end": True}, [3], []),
        ({"save_on_end": True}, [], [3]),
    ):
        trainer, record = _make_trainer(tmp_path, eval_interval=0, save_interval=0, **kw)
        trainer.train()
        assert record.steps("eval") == expected_evals and record.steps("save") == expected_saves, kw


@pytest.mark.requires_device
def test_max_steps_zero_and_resume_boundary_conditions(tmp_path):
    # max_steps=0: eval_on_start deduplicates eval_on_end (evaluated once), and save_on_end does not save step 0.
    trainer, record = _make_trainer(tmp_path, max_steps=0, **ON_START_AND_END)
    trainer.train()
    assert record.events == [("begin",), ("eval", 0), ("end",)]

    # Resuming at step 2 skips eval_on_start; resuming at max_steps skips save_on_end.
    trainer, record = _make_trainer(tmp_path, resume_at=2, **ON_START_AND_END)
    trainer.train()
    assert record.events == [("begin",), ("step", 3), ("eval", 3), ("save", 3), ("end",)]

    finished, record = _make_trainer(tmp_path, resume_at=3, **ON_START_AND_END)
    finished.train()
    assert record.events == [("begin",), ("eval", 3), ("end",)]

    # Resuming from a step-0 checkpoint also counts as resumed (eval_on_start does not fire).
    resumed_zero, record = _make_trainer(tmp_path, max_steps=1, resume_at=0, **ON_START_AND_END)
    resumed_zero.train()
    assert record.events == [("begin",), ("step", 1), ("eval", 1), ("save", 1), ("end",)]

    # Default load_checkpoint also records _saved_step so save_on_end does not re-save that step.
    writer, _ = _make_trainer(tmp_path, max_steps=3, checkpoint_saver=None)
    writer.step = 3
    ckpt_path = writer._save_checkpoint()
    default_loader_trainer, record = _make_trainer(tmp_path, max_steps=3, **ON_START_AND_END)
    assert default_loader_trainer.load_checkpoint(ckpt_path) == 3
    default_loader_trainer.train()
    assert record.events == [("begin",), ("eval", 3), ("end",)]


@pytest.mark.requires_device
def test_eval_reshards_fsdp_updates_progress_bar_and_handles_empty_and_none_mask(tmp_path, monkeypatch):
    # Empty eval dataloader returns NaN without warning.
    trainer, record = _make_trainer(tmp_path, max_steps=0, loaders=(_causal_loader(seed=0), []), eval_on_end=True)
    trainer.train()
    assert math.isnan(record.val_losses[0])

    # Default _compute_loss handles loss_mask=None on real device tensors and reshards FSDP submodules before on_eval_end.
    order: list[str] = []
    block0 = None

    def _no_mask_collate(examples):
        b = causal_lm_collate_fn(examples, seq_len=SEQ)
        return Batch(input_ids=b.input_ids, labels=b.labels, loss_mask=None)

    tokens = np.random.default_rng(2).integers(0, VOCAB, (4, SEQ + 1))
    no_mask_loader = InMemoryDataloader(
        [{"input_ids": row[:-1].tolist(), "labels": row[1:].tolist()} for row in tokens],
        _no_mask_collate,
        batch_size=2,
        shuffle=False,
    )

    class _OnEval(TrainerCallback):
        def on_eval_end(self, trainer, step, eval_loss):
            order.append(f"on_eval_end:{step}")

    trainer, record = _make_trainer(
        tmp_path, max_steps=0, loaders=(no_mask_loader, no_mask_loader), eval_on_end=True, callbacks=[_OnEval()]
    )
    block0 = trainer.model.blocks[0]
    block0._fsdp_state = object()
    block0.reshard = lambda: order.append("reshard")
    trainer.train()
    assert order == ["reshard", "on_eval_end:0"]
    assert np.isfinite(record.val_losses[0])

    # Final-step eval_on_end updates the progress bar postfix BEFORE firing on_eval_end.
    bar_order: list[tuple] = []

    class _Bar:
        def __init__(self, *a, **k):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def set_postfix(self, values):
            if "val_loss" in values:
                bar_order.append(("postfix", values["val_loss"]))

        def update(self, n):
            pass

    class _Observe(TrainerCallback):
        def on_eval_end(self, trainer, step, eval_loss):
            bar_order.append(("on_eval_end", step))

    monkeypatch.setattr("ttml.trainers.sft_trainer.tqdm", _Bar)
    trainer, record = _make_trainer(
        tmp_path,
        max_steps=2,
        eval_interval=0,
        eval_on_end=True,
        callbacks=[_Observe()],
        disable_progress_bar=False,
    )
    trainer.train()
    assert bar_order == [("postfix", f"{record.val_losses[2]:.4f}"), ("on_eval_end", 2)]


@pytest.mark.requires_device
def test_trainer_epoch_tracks_dataloader_across_accumulation_and_no_epochs(tmp_path):
    class _Epochs(TrainerCallback):
        def __init__(self) -> None:
            self.at_begin = None
            self.by_step: list = []

        def on_train_begin(self, trainer):
            self.at_begin = trainer.epoch

        def on_step_end(self, trainer, step, *args, **kwargs):
            self.by_step.append(trainer.epoch)

    # 4 batches an epoch (n=8, batch_size=2). With 3 a step, step 2 ends on epoch 1 and step 3 on epoch 2.
    for accumulation, expected in [(1, [0, 0, 0, 0, 1, 1]), (3, [0, 1, 2])]:
        epochs = _Epochs()
        trainer, _ = _make_trainer(
            tmp_path,
            max_steps=len(expected),
            eval_interval=0,
            gradient_accumulation_steps=accumulation,
            callbacks=[epochs],
        )
        trainer.train()
        assert (epochs.at_begin, epochs.by_step) == (0, expected), f"{accumulation} batches a step"

    epochs = _Epochs()
    trainer, _ = _make_trainer(
        tmp_path,
        max_steps=1,
        eval_interval=0,
        loaders=(_NoEpochs(_causal_loader(seed=0)), None),
        callbacks=[epochs],
    )
    trainer.train()
    assert (epochs.at_begin, epochs.by_step) == (None, [None])
