# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""``SFTConfig.eval_on_start``, ``eval_on_end`` and ``save_on_end``; and ``SFTTrainer.epoch``.

Exercises real ``Llama`` + ``ttml.autograd.Tensor`` training/eval/checkpointing on device, plus device-free config and
per-split mask-validation guards.
"""

from __future__ import annotations

import logging

import numpy as np
import pytest
from sft_test_helpers import causal_lm_loader, tiny_llama

import ttml
from ttml.datasets import Batch
from ttml.modules import AbstractModuleBase
from ttml.trainers import SFTConfig, SFTTrainer, TrainerCallback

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


class _NoEpochs:
    """A train dataloader that counts no epochs."""

    def __init__(self, loader) -> None:
        self.loader = loader

    def __iter__(self):
        return iter(self.loader)


def _noop_saver(trainer, path):
    return None


@pytest.mark.parametrize(
    "save_interval, save_on_end, checkpoint_dir",
    [
        (0, True, ""),
        (1, False, ""),
        (0, True, "   "),
        (1, False, "   "),
    ],
    ids=["save_on_end_empty", "save_interval_empty", "save_on_end_whitespace", "save_interval_whitespace"],
)
def test_saving_requires_non_empty_checkpoint_dir(save_interval, save_on_end, checkpoint_dir, expect_error):
    with expect_error(ValueError, "checkpoint_dir must be a non-empty path"):
        SFTTrainer(
            object(),
            [],
            None,
            SFTConfig(
                max_steps=1,
                save_interval=save_interval,
                save_on_end=save_on_end,
                checkpoint_dir=checkpoint_dir,
            ),
        )


def test_empty_checkpoint_dir_is_allowed_when_saving_disabled():
    class _NoParamsModel(AbstractModuleBase):
        def forward(self, input_ids, attention_mask):
            return None

    class _MockOpt(ttml.optimizers.OptimizerBase):
        def __init__(self):
            super().__init__(ttml.NamedParameters())

        def zero_grad(self):
            pass

        def step(self):
            pass

        def get_group_lrs(self):
            return [1e-3]

        def set_group_lrs(self, lrs):
            pass

    trainer = SFTTrainer(
        _NoParamsModel(),
        [],
        None,
        SFTConfig(max_steps=0, save_interval=0, save_on_end=False, checkpoint_dir=""),
        optimizer=_MockOpt(),
        loss_composer=object(),
    )
    assert trainer.config.checkpoint_dir == ""


def test_eval_on_start_does_not_suppress_train_loss_mask_warning(monkeypatch, caplog):
    """Validating an eval batch on ``eval_on_start`` must still validate ``train_dataloader``'s first ``loss_mask``."""

    class _FakeArr:
        def __init__(self, arr: np.ndarray) -> None:
            self._arr = arr

        def to_numpy(self, *_a, **_kw) -> np.ndarray:
            return self._arr

        def __mul__(self, other):
            return self

        def backward(self, _retain):
            pass

    class _NoParamsModel(AbstractModuleBase):
        def forward(self, input_ids, attention_mask):
            return _FakeArr(np.ones((1, 1, 2, 1), dtype=np.float32))

    class _MockOpt(ttml.optimizers.OptimizerBase):
        def __init__(self):
            super().__init__(ttml.NamedParameters())

        def zero_grad(self):
            pass

        def step(self):
            pass

        def get_group_lrs(self):
            return [1e-3]

        def set_group_lrs(self, lrs):
            pass

    monkeypatch.setattr("ttml.trainers.sft_trainer.profiler_marker", lambda *_a, **_kw: None)
    monkeypatch.setattr(ttml, "sync_gradients", lambda _p: None)
    monkeypatch.setattr(ttml.parallel, "cross_entropy_loss", lambda logits, _labels, _red: logits)
    monkeypatch.setattr(ttml.ops.unary, "mean", lambda x: x)

    # Eval mask is normalized (sum == B*T == 2); train mask is unnormalized (sum == 1 != 2).
    eval_batch = Batch(input_ids=None, labels=None, loss_mask=_FakeArr(np.ones((1, 1, 2, 1), dtype=np.float32)))
    train_batch = Batch(input_ids=None, labels=None, loss_mask=_FakeArr(np.array([[[[1.0], [0.0]]]], dtype=np.float32)))
    trainer = SFTTrainer(
        _NoParamsModel(),
        [train_batch],
        [eval_batch],
        SFTConfig(
            max_steps=1,
            eval_interval=0,
            save_interval=0,
            eval_on_start=True,
            disable_progress_bar=True,
        ),
        optimizer=_MockOpt(),
        loss_composer=object(),
    )
    with caplog.at_level(logging.WARNING, logger="ttml.trainers.sft_trainer"):
        trainer.train()
    warnings = [r.message for r in caplog.records if "loss_mask sum" in r.message]
    assert len(warnings) == 1


# ── Device: real Llama start/end eval, save, and epoch ──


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
    checkpoint_saver=_noop_saver,
    **flags,
) -> tuple[SFTTrainer, _Events]:
    train_loader, eval_loader = loaders or (
        causal_lm_loader(n=8, seed=0),
        causal_lm_loader(n=8, seed=1) if eval_data else None,
    )
    record = _Events()
    trainer = SFTTrainer(
        tiny_llama(seed=0, num_hidden_layers=1, num_key_value_heads=1),
        train_loader,
        eval_loader,
        SFTConfig(
            max_steps=max_steps,
            eval_interval=eval_interval,
            save_interval=save_interval,
            gradient_accumulation_steps=gradient_accumulation_steps,
            checkpoint_dir=str(tmp_path),
            disable_progress_bar=True,
            **flags,
        ),
        optimizer={"type": "AdamW", "lr": 1e-2},
        callbacks=[record, *callbacks],
        checkpoint_saver=checkpoint_saver,
        checkpoint_loader=(lambda trainer, path: resume_at) if resume_at is not None else None,
    )
    if resume_at is not None:
        trainer.load_checkpoint(str(tmp_path / "resume"))
    return trainer, record


START_END_CASES = [
    pytest.param(
        dict(save_interval=2),
        [("begin",), ("step", 1), ("step", 2), ("eval", 2), ("save", 2), ("step", 3), ("end",)],
        id="default_intervals",
    ),
    pytest.param(
        dict(**ON_START_AND_END),
        [
            ("begin",),
            ("eval", 0),
            ("step", 1),
            ("step", 2),
            ("eval", 2),
            ("step", 3),
            ("eval", 3),
            ("save", 3),
            ("end",),
        ],
        id="all_flags",
    ),
    pytest.param(
        dict(max_steps=4, eval_interval=2, save_interval=2, **ON_START_AND_END),
        [
            ("begin",),
            ("eval", 0),
            ("step", 1),
            ("step", 2),
            ("eval", 2),
            ("save", 2),
            ("step", 3),
            ("step", 4),
            ("eval", 4),
            ("save", 4),
            ("end",),
        ],
        id="last_on_both_intervals",
    ),
    pytest.param(
        dict(max_steps=4, eval_interval=3, save_interval=2, **ON_START_AND_END),
        [
            ("begin",),
            ("eval", 0),
            ("step", 1),
            ("step", 2),
            ("save", 2),
            ("step", 3),
            ("eval", 3),
            ("step", 4),
            ("eval", 4),
            ("save", 4),
            ("end",),
        ],
        id="last_on_save_interval_only",
    ),
    pytest.param(
        dict(eval_data=False, **ON_START_AND_END),
        [("begin",), ("step", 1), ("step", 2), ("step", 3), ("save", 3), ("end",)],
        id="no_eval_loader",
    ),
    pytest.param(
        dict(eval_interval=0, save_interval=0, eval_on_start=True),
        [("begin",), ("eval", 0), ("step", 1), ("step", 2), ("step", 3), ("end",)],
        id="only_eval_on_start",
    ),
    pytest.param(
        dict(eval_interval=0, save_interval=0, eval_on_end=True),
        [("begin",), ("step", 1), ("step", 2), ("step", 3), ("eval", 3), ("end",)],
        id="only_eval_on_end",
    ),
    pytest.param(
        dict(eval_interval=0, save_interval=0, save_on_end=True),
        [("begin",), ("step", 1), ("step", 2), ("step", 3), ("save", 3), ("end",)],
        id="only_save_on_end",
    ),
    pytest.param(
        dict(max_steps=0, **ON_START_AND_END),
        [("begin",), ("eval", 0), ("end",)],
        id="max_steps_zero",
    ),
    pytest.param(
        dict(resume_at=2, **ON_START_AND_END),
        [("begin",), ("step", 3), ("eval", 3), ("save", 3), ("end",)],
        id="resume_mid_run",
    ),
    pytest.param(
        dict(resume_at=3, **ON_START_AND_END),
        [("begin",), ("end",)],
        id="resume_already_finished",
    ),
]


@pytest.mark.requires_device
@pytest.mark.parametrize("kwargs, expected_events", START_END_CASES)
def test_start_and_end_event_ordering(tmp_path, kwargs, expected_events):
    trainer, record = _make_trainer(tmp_path, **kwargs)
    trainer.train()
    assert record.events == expected_events
    assert all(np.isfinite(loss) for loss in record.val_losses.values())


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
        loaders=(_NoEpochs(causal_lm_loader(n=8, seed=0)), None),
        callbacks=[epochs],
    )
    trainer.train()
    assert (epochs.at_begin, epochs.by_step) == (None, [None])
