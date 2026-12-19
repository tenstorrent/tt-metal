# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""``SFTConfig.eval_on_start``, ``eval_on_end`` and ``save_on_end``: a validation before a run's first step, and a
validation and a save after its last. And the validation pass itself: its loss, and the mode it leaves the model in. And
``SFTTrainer.epoch``, the epoch of the data the last step trained on."""

from __future__ import annotations

from functools import partial

import numpy as np
import pytest

import ttml
from ttml.datasets import InMemoryDataloader, causal_lm_collate_fn, sft_collate_fn
from ttml.models.llama import Llama, LlamaConfig
from ttml.modules import RunMode
from ttml.trainers import SFTConfig, SFTTrainer, TrainerCallback

pytestmark = pytest.mark.requires_device

VOCAB = 64
SEQ = 32
ON_START_AND_END = {"eval_on_start": True, "eval_on_end": True, "save_on_end": True}


def _loader(seed: int, n: int = 8) -> InMemoryDataloader:
    tokens = np.random.default_rng(seed).integers(0, VOCAB, (n, SEQ + 1))
    data = [{"input_ids": row[:-1].tolist(), "labels": row[1:].tolist()} for row in tokens]
    return InMemoryDataloader(data, partial(causal_lm_collate_fn, seq_len=SEQ), batch_size=2, shuffle=False)


def _cross_entropy(logits, batch):
    return ttml.parallel.cross_entropy_loss(logits, batch.labels, ttml.ops.ReduceType.MEAN)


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


def _trainer(
    tmp_path,
    *,
    max_steps=3,
    eval_interval=2,
    save_interval=0,
    eval_data=True,
    loaders=None,
    compute_loss=_cross_entropy,
    resume_at=None,
    callbacks=(),
    **flags,
):
    """A tiny Llama's trainer. *loaders* (train, eval) replace the random token loaders; *compute_loss* None is the
    trainer's own masked loss."""
    ttml.manual_seed(0)
    model = Llama(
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
    train_loader, eval_loader = loaders or (_loader(seed=0), _loader(seed=1) if eval_data else None)
    record = _Events()
    trainer = SFTTrainer(
        model,
        train_loader,
        eval_loader,
        SFTConfig(
            max_steps=max_steps,
            eval_interval=eval_interval,
            save_interval=save_interval,
            checkpoint_dir=str(tmp_path),
            disable_progress_bar=True,
            **flags,
        ),
        optimizer={"type": "AdamW", "lr": 1e-2},
        compute_loss_func=compute_loss,
        callbacks=[record, *callbacks],
        checkpoint_saver=lambda trainer, path: None,  # writes nothing; on_save reports the path
        checkpoint_loader=lambda trainer, path: resume_at,
    )
    if resume_at is not None:
        trainer.load_checkpoint(str(tmp_path / "resume"))
    return trainer, record


def test_by_default_a_run_validates_and_saves_only_at_its_intervals(tmp_path):
    trainer, record = _trainer(tmp_path, save_interval=2)
    trainer.train()
    assert record.events == [("begin",), ("step", 1), ("step", 2), ("eval", 2), ("save", 2), ("step", 3), ("end",)]


def test_a_run_validates_its_first_and_last_steps_and_saves_its_last(tmp_path):
    trainer, record = _trainer(tmp_path, **ON_START_AND_END)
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

    every_step, by_the_loop = _trainer(tmp_path, eval_interval=1)
    every_step.train()
    assert [record.val_losses[step] for step in (2, 3)] == [by_the_loop.val_losses[step] for step in (2, 3)]


def test_the_end_of_a_run_repeats_neither_the_loops_validation_nor_its_save(tmp_path):
    trainer, record = _trainer(tmp_path, max_steps=4, save_interval=2, **ON_START_AND_END)
    trainer.train()
    assert record.steps("eval") == [0, 2, 4] and record.steps("save") == [2, 4]
    assert record.events[-3:] == [("eval", 4), ("save", 4), ("end",)]


def test_a_resumed_run_neither_validates_its_start_nor_saves_its_step_again(tmp_path):
    trainer, record = _trainer(tmp_path, resume_at=2, **ON_START_AND_END)
    trainer.train()
    assert record.events == [("begin",), ("step", 3), ("eval", 3), ("save", 3), ("end",)]

    finished, record = _trainer(tmp_path, resume_at=3, **ON_START_AND_END)
    finished.train()
    assert record.events == [("begin",), ("eval", 3), ("end",)], "validated again (was it? unknown), not saved again"


def test_without_eval_data_a_run_validates_nothing(tmp_path):
    trainer, record = _trainer(tmp_path, eval_data=False, **ON_START_AND_END)
    trainer.train()
    assert record.events == [("begin",), ("step", 1), ("step", 2), ("step", 3), ("save", 3), ("end",)]


def _scored(rng, prompt: int) -> dict:
    """An SFT example of SEQ positions (whole tiles, as device attention takes them); the loss scores the last
    ``SEQ + 1 - prompt``."""
    ids = rng.integers(1, VOCAB, SEQ + 1).tolist()
    return {"input_ids": ids[:-1], "labels": [-100] * (prompt - 1) + ids[prompt:]}


def _sft_loader(examples, batch_size) -> InMemoryDataloader:
    collate = partial(sft_collate_fn, max_seq_len=SEQ, pad_token_id=0)
    return InMemoryDataloader(examples, collate, batch_size=batch_size, shuffle=False, drop_last=False)


def test_the_validation_loss_is_the_mean_over_the_scored_tokens_however_they_are_batched(tmp_path):
    rng = np.random.default_rng(3)
    learned, unseen = _scored(rng, prompt=4), _scored(rng, prompt=30)  # 29 and 3 scored tokens
    trainer, record = _trainer(
        tmp_path,
        max_steps=30,
        eval_interval=0,
        loaders=(_sft_loader([learned], 1), None),
        compute_loss=None,
        eval_on_end=True,
    )
    trainer.train()  # learns `learned`, whose tokens then score far lower than `unseen`'s

    def validate(examples, batch_size):
        trainer.eval_dataloader = _sft_loader(examples, batch_size)
        trainer.train()  # at its last step already: only the end's validation runs
        return record.val_losses[30]

    low, high = validate([learned], 1), validate([unseen], 1)
    by_token, by_example = (29 * low + 3 * high) / 32, (low + high) / 2
    assert by_example - by_token > 0.1 * by_token, "the test needs examples that weigh differently"
    assert validate([learned, unseen], 1) == pytest.approx(by_token, rel=1e-6), "two batches of one"
    assert validate([learned, unseen], 2) == pytest.approx(by_token, rel=2e-2), "one batch of two"
    short_last = (29 * low + 6 * high) / 35
    assert validate([unseen, learned, unseen], 2) == pytest.approx(short_last, rel=2e-2), "a short last batch"


def test_a_validation_that_fails_leaves_the_model_in_train_mode(tmp_path, expect_error):
    def fails(logits, batch):
        raise RuntimeError("no loss for this batch")

    trainer, _ = _trainer(tmp_path, compute_loss=fails, eval_on_start=True)
    try:
        with expect_error(RuntimeError, "no loss for this batch"):
            trainer.train()  # fails in the validation before the first step
        assert trainer.model.get_run_mode() == RunMode.TRAIN
    finally:
        ttml.autograd.AutoContext.get_instance().reset_graph()


class _NoEpochs:
    """A train dataloader that counts no epochs."""

    def __init__(self, loader) -> None:
        self.loader = loader

    def __iter__(self):
        return iter(self.loader)


def test_the_epoch_is_that_of_the_data_the_last_step_trained_on(tmp_path):
    class Epochs(TrainerCallback):
        def __init__(self) -> None:
            self.at_begin = None
            self.by_step: list = []

        def on_train_begin(self, trainer):
            self.at_begin = trainer.epoch

        def on_step_end(self, trainer, step, *args, **kwargs):
            self.by_step.append(trainer.epoch)

    # 4 batches an epoch. With 3 a step, step 2 ends on the first two of epoch 1 and step 3 on the first of epoch 2.
    for accumulation, expected in [(1, [0, 0, 0, 0, 1, 1]), (3, [0, 1, 2])]:
        epochs = Epochs()
        trainer, _ = _trainer(
            tmp_path,
            max_steps=len(expected),
            eval_interval=0,
            gradient_accumulation_steps=accumulation,
            callbacks=[epochs],
        )
        trainer.train()
        assert (epochs.at_begin, epochs.by_step) == (0, expected), f"{accumulation} batches a step"

    epochs = Epochs()
    trainer, _ = _trainer(tmp_path, max_steps=1, loaders=(_NoEpochs(_loader(seed=0)), None), callbacks=[epochs])
    trainer.train()
    assert (epochs.at_begin, epochs.by_step) == (None, [None])
