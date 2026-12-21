# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""``SFTConfig.eval_on_start``, ``eval_on_end`` and ``save_on_end``; validation exception cleanup; and
``SFTTrainer.epoch``.

Pure-Python control-flow, error-recovery, mask-validation, and epoch tests run device-free; one focused
``requires_device`` test pins the real ``Llama`` start/end eval+save and exception-recovery path end to end.
"""

from __future__ import annotations

import logging
import math
import pickle
from functools import partial

import numpy as np
import pytest

import ttml
from ttml.datasets import Batch, InMemoryDataloader, causal_lm_collate_fn
from ttml.models.llama import Llama, LlamaConfig
from ttml.modules import AbstractModuleBase, RunMode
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


# ── Device-free: control flow, error recovery, mask validation, epoch ──


class _FakeTensor:
    """Minimal tensor stub supporting scalar/array ``to_numpy``, ``shape``, and ``backward``."""

    def __init__(self, value, shape: tuple[int, ...] | None = None) -> None:
        self._arr = np.asarray(value, dtype=np.float32)
        self._shape = shape if shape is not None else self._arr.shape

    def shape(self) -> list[int]:
        return list(self._shape)

    def to_numpy(self, dtype=None, composer=None) -> np.ndarray:
        return self._arr

    def backward(self, retain_graph: bool = False) -> None:
        pass


class _StubModel(AbstractModuleBase):
    def forward(self, input_ids, attention_mask):
        return input_ids


class _MockOptimizer(ttml.optimizers.OptimizerBase):
    def __init__(self, lr: float = 1e-2) -> None:
        super().__init__(ttml.NamedParameters())
        self.lr = lr

    def zero_grad(self) -> None:
        pass

    def step(self) -> None:
        pass

    def get_group_lrs(self) -> list[float]:
        return [self.lr]

    def set_group_lrs(self, lrs: list[float]) -> None:
        (self.lr,) = lrs


class _NoEpochs:
    """A train dataloader that counts no epochs."""

    def __init__(self, loader) -> None:
        self.loader = loader

    def __iter__(self):
        return iter(self.loader)


def _stub_batch(val: float = 1.0, *, seq: int = 4, batch_size: int = 1, mask: np.ndarray | None = None) -> Batch:
    return Batch(
        input_ids=_FakeTensor(np.full((batch_size, 1, 1, seq), val, dtype=np.float32)),
        labels=_FakeTensor(np.zeros((batch_size, seq), dtype=np.float32)),
        loss_mask=_FakeTensor(mask) if mask is not None else None,
    )


def _stub_loader(n: int = 8, batch_size: int = 2) -> InMemoryDataloader:
    data = [{"v": float(i + 1)} for i in range(n)]
    return InMemoryDataloader(
        data,
        lambda exs: _stub_batch(float(np.mean([e["v"] for e in exs])), batch_size=len(exs)),
        batch_size=batch_size,
        shuffle=False,
    )


def _stub_trainer(
    tmp_path,
    monkeypatch,
    *,
    max_steps: int = 3,
    eval_interval: int = 2,
    save_interval: int = 0,
    eval_data: bool = True,
    loaders=None,
    compute_loss=None,
    resume_at: int | None = None,
    callbacks=(),
    gradient_accumulation_steps: int = 1,
    disable_progress_bar: bool = True,
    **flags,
):
    monkeypatch.setattr("ttml.trainers.sft_trainer.profiler_marker", lambda *a, **k: None)
    monkeypatch.setattr(ttml, "sync_gradients", lambda *a, **k: None)
    if gradient_accumulation_steps > 1:
        monkeypatch.setattr(
            ttml.ops.binary, "mul", lambda loss, scale: _FakeTensor(float(loss.to_numpy().mean()) * scale)
        )
    model = _StubModel()
    train_loader, eval_loader = loaders or (_stub_loader(), _stub_loader() if eval_data else None)
    loss_fn = (
        (lambda logits, batch: _FakeTensor(float(logits.to_numpy().mean()))) if compute_loss is None else compute_loss
    )
    record = _Events()
    trainer = SFTTrainer(
        model,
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
        optimizer=_MockOptimizer(),
        compute_loss_func=loss_fn,
        loss_composer=object(),
        callbacks=[record, *callbacks],
        checkpoint_saver=lambda trainer, path: None,
        checkpoint_loader=(lambda trainer, path: resume_at) if resume_at is not None else None,
    )
    if resume_at is not None:
        trainer.load_checkpoint(str(tmp_path / "resume"))
    return trainer, record


def test_default_intervals_and_start_end_event_ordering(tmp_path, monkeypatch):
    trainer, record = _stub_trainer(tmp_path, monkeypatch, save_interval=2)
    trainer.train()
    assert record.events == [("begin",), ("step", 1), ("step", 2), ("eval", 2), ("save", 2), ("step", 3), ("end",)]

    trainer, record = _stub_trainer(tmp_path, monkeypatch, **ON_START_AND_END)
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
    assert np.isfinite(record.val_losses[0])

    # Final step on both intervals: validated and saved once, eval strictly before save.
    trainer, record = _stub_trainer(
        tmp_path, monkeypatch, max_steps=4, eval_interval=2, save_interval=2, **ON_START_AND_END
    )
    trainer.train()
    assert record.steps("eval") == [0, 2, 4] and record.steps("save") == [2, 4]
    assert record.events[-3:] == [("eval", 4), ("save", 4), ("end",)]

    # Final step on save_interval but NOT eval_interval: eval_on_end must still run BEFORE save_interval saves step 4.
    trainer, record = _stub_trainer(
        tmp_path, monkeypatch, max_steps=4, eval_interval=3, save_interval=2, **ON_START_AND_END
    )
    trainer.train()
    assert record.steps("eval") == [0, 3, 4] and record.steps("save") == [2, 4]
    assert record.events[-3:] == [("eval", 4), ("save", 4), ("end",)]

    # Without eval_dataloader, nothing is validated.
    trainer, record = _stub_trainer(tmp_path, monkeypatch, eval_data=False, **ON_START_AND_END)
    trainer.train()
    assert record.events == [("begin",), ("step", 1), ("step", 2), ("step", 3), ("save", 3), ("end",)]


def test_max_steps_zero_and_resume_boundary_conditions(tmp_path, monkeypatch):
    # max_steps=0: eval_on_start deduplicates eval_on_end (evaluated once), and save_on_end does not save step 0.
    trainer, record = _stub_trainer(tmp_path, monkeypatch, max_steps=0, **ON_START_AND_END)
    trainer.train()
    assert record.events == [("begin",), ("eval", 0), ("end",)]

    # Resuming at step 2 skips eval_on_start; resuming at max_steps skips save_on_end.
    trainer, record = _stub_trainer(tmp_path, monkeypatch, resume_at=2, **ON_START_AND_END)
    trainer.train()
    assert record.events == [("begin",), ("step", 3), ("eval", 3), ("save", 3), ("end",)]

    finished, record = _stub_trainer(tmp_path, monkeypatch, resume_at=3, **ON_START_AND_END)
    finished.train()
    assert record.events == [("begin",), ("eval", 3), ("end",)]

    # Resuming from a step-0 checkpoint also counts as resumed (eval_on_start does not fire).
    resumed_zero, record = _stub_trainer(tmp_path, monkeypatch, max_steps=1, resume_at=0, **ON_START_AND_END)
    resumed_zero.train()
    assert record.events == [("begin",), ("step", 1), ("eval", 1), ("save", 1), ("end",)]

    # Default load_checkpoint also records _saved_step so save_on_end does not re-save that step.
    ckpt_path = tmp_path / "step_3.pkl"
    with open(ckpt_path, "wb") as f:
        pickle.dump({"step": 3, "model_state": {}}, f)
    default_loader_trainer, record = _stub_trainer(tmp_path, monkeypatch, max_steps=3, **ON_START_AND_END)
    assert default_loader_trainer.load_checkpoint(str(ckpt_path)) == 3
    default_loader_trainer.train()
    assert record.events == [("begin",), ("eval", 3), ("end",)]


def test_progress_bar_report_runs_strictly_before_on_eval_end(tmp_path, monkeypatch):
    order: list[tuple[str, object]] = []

    class _FakeBar:
        def __init__(self, iterable, **_kw):
            self._it = list(iterable)

        def __iter__(self):
            return iter(self._it)

        def set_postfix(self, payload, refresh=False):
            if "val_loss" in payload:
                order.append(("postfix", payload["val_loss"]))

    class _RecordEval(TrainerCallback):
        def on_eval_end(self, trainer, step, eval_loss):
            order.append(("on_eval_end", step))

    monkeypatch.setattr("ttml.trainers.sft_trainer.tqdm", _FakeBar)
    trainer, _ = _stub_trainer(
        tmp_path,
        monkeypatch,
        max_steps=2,
        eval_interval=2,
        callbacks=[_RecordEval()],
        disable_progress_bar=False,
    )
    trainer.train()
    assert order == [("postfix", "4.5000"), ("on_eval_end", 2)]


def test_empty_eval_loss_mask_none_and_train_mask_validation_isolation(tmp_path, monkeypatch, caplog):
    # Empty eval dataloader returns NaN rather than raising or warning on np.mean([]).
    trainer, record = _stub_trainer(tmp_path, monkeypatch, max_steps=0, loaders=(_stub_loader(), []), eval_on_end=True)
    trainer.train()
    assert math.isnan(record.val_losses[0])

    # Default _compute_loss path: loss_mask=None works, eval_on_start does not consume/trigger training mask checks,
    # an all-zero training batch leaves _mask_validated unset, and negative/NaN training masks warn once.
    def _run_default(eval_batches, losses_by_idx, *, train_batches=None, max_steps=0, **cfg_flags):
        monkeypatch.setattr("ttml.trainers.sft_trainer.profiler_marker", lambda *a, **k: None)
        monkeypatch.setattr(ttml, "sync_gradients", lambda *a, **k: None)
        idx = {"i": 0}
        record = _Events()

        def _fake_ce(logits, labels, reduce_type):
            i = idx["i"]
            idx["i"] += 1
            return _FakeTensor(losses_by_idx[i])

        monkeypatch.setattr(ttml.parallel, "cross_entropy_loss", _fake_ce)
        monkeypatch.setattr(
            ttml.ops.unary,
            "mean",
            lambda x: _FakeTensor(float(np.mean(x.to_numpy() if isinstance(x, _FakeTensor) else x))),
        )
        monkeypatch.setattr(
            _FakeTensor, "__mul__", lambda self, other: self.to_numpy() * other.to_numpy(), raising=False
        )
        t = SFTTrainer(
            _StubModel(),
            train_batches or [_stub_batch(seq=4, mask=np.ones((1, 1, 4, 1), dtype=np.float32))],
            eval_batches,
            SFTConfig(max_steps=max_steps, eval_interval=0, save_interval=0, disable_progress_bar=True, **cfg_flags),
            optimizer=_MockOptimizer(),
            compute_loss_func=None,
            loss_composer=object(),
            callbacks=[record],
        )
        t.train()
        return record.val_losses

    # loss_mask=None works on default _compute_loss without TypeError.
    val = _run_default(
        [_stub_batch(seq=4), _stub_batch(seq=4)],
        [np.full((1, 1, 4, 1), 1.0, dtype=np.float32), np.full((1, 1, 4, 1), 3.0, dtype=np.float32)],
        eval_on_end=True,
    )
    assert val[0] == pytest.approx(2.0, rel=1e-12)

    # eval_on_start with all-masked eval batch + all-zero step-1 train batch still warns on step-2 broken train batch.
    zero_batch = _stub_batch(seq=4, mask=np.zeros((1, 1, 4, 1), dtype=np.float32))
    bad_train = _stub_batch(seq=4, mask=np.full((1, 1, 4, 1), 0.25, dtype=np.float32))
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="ttml.trainers.sft_trainer"):
        _run_default(
            [zero_batch],
            [np.ones((1, 1, 4, 1), dtype=np.float32)] * 3,
            train_batches=[zero_batch, bad_train],
            max_steps=2,
            eval_on_start=True,
        )
    warns = [r.getMessage() for r in caplog.records if "loss_mask sum" in r.getMessage()]
    assert len(warns) == 1 and "1.00" in warns[0]

    # Negative-sum and NaN training masks warn once and latch _mask_validated so later steps do not re-sync.
    neg_calls = []

    class _CountingMask(_FakeTensor):
        def to_numpy(self, dtype=None, composer=None) -> np.ndarray:
            neg_calls.append(1)
            return super().to_numpy(dtype, composer)

    neg_train = Batch(
        input_ids=_FakeTensor(np.ones((1, 1, 1, 4), dtype=np.float32)),
        labels=_FakeTensor(np.zeros((1, 4), dtype=np.float32)),
        loss_mask=_CountingMask(np.full((1, 1, 4, 1), -1.0, dtype=np.float32)),
    )
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="ttml.trainers.sft_trainer"):
        _run_default(
            [], [np.ones((1, 1, 4, 1), dtype=np.float32)] * 2, train_batches=[neg_train, neg_train], max_steps=2
        )
    neg_warns = [r.getMessage() for r in caplog.records if "loss_mask sum" in r.getMessage()]
    assert len(neg_warns) == 1 and "-4.00" in neg_warns[0]
    assert len(neg_calls) == 3  # 1 validation check on step 1 + 2 __mul__ calls, NOT 2 validation checks

    nan_train = _stub_batch(seq=4, mask=np.full((1, 1, 4, 1), np.nan, dtype=np.float32))
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="ttml.trainers.sft_trainer"):
        _run_default([], [np.ones((1, 1, 4, 1), dtype=np.float32)], train_batches=[nan_train], max_steps=1)
    nan_warns = [r.getMessage() for r in caplog.records if "loss_mask sum" in r.getMessage()]
    assert len(nan_warns) == 1 and "nan" in nan_warns[0]


def test_failed_eval_restores_train_mode_resets_graph_and_preserves_eval_dataloader_state(
    tmp_path, monkeypatch, expect_error
):
    reset_calls = []
    real_ctx = ttml.autograd.AutoContext.get_instance()

    class _CtxProxy:
        def __getattr__(self, name):
            return getattr(real_ctx, name)

        def reset_graph(self):
            reset_calls.append(1)
            return real_ctx.reset_graph()

    class _AutoContextStub:
        @staticmethod
        def get_instance():
            return _CtxProxy()

    monkeypatch.setattr(ttml.autograd, "AutoContext", _AutoContextStub)

    eval_loader = _stub_loader(n=6, batch_size=2)  # 3 batches: mean values 1.5, 3.5, 5.5 -> overall mean 3.5
    seen_mode_at_fail = []
    should_fail = {"flag": True}

    def _loss_fn(logits, batch):
        if should_fail["flag"]:
            seen_mode_at_fail.append(trainer.model.get_run_mode())
            raise RuntimeError("boom on batch 0")
        return _FakeTensor(float(logits.to_numpy().mean()))

    trainer, record = _stub_trainer(
        tmp_path,
        monkeypatch,
        max_steps=1,
        eval_interval=0,
        loaders=(_stub_loader(), eval_loader),
        compute_loss=_loss_fn,
        eval_on_start=True,
    )
    with expect_error(RuntimeError, "boom on batch 0"):
        trainer.train()

    # Non-vacuous: proves _eval entered EVAL mode before raising, restored TRAIN, reset graph, did not fire
    # on_eval_end, and restored eval_loader._position to 0 so a retry sees all 3 batches.
    assert seen_mode_at_fail == [RunMode.EVAL]
    assert trainer.model.get_run_mode() == RunMode.TRAIN
    assert len(reset_calls) >= 1
    assert record.events == [("begin",)]
    assert eval_loader.get_state_dict()["position"] == 0

    should_fail["flag"] = False
    assert trainer._eval() == pytest.approx(3.5, rel=1e-12)


def test_trainer_epoch_tracks_dataloader_across_accumulation_and_no_epochs(tmp_path, monkeypatch):
    class _Epochs(TrainerCallback):
        def __init__(self) -> None:
            self.at_begin = None
            self.by_step: list = []

        def on_train_begin(self, trainer):
            self.at_begin = trainer.epoch

        def on_step_end(self, trainer, step, *args, **kwargs):
            self.by_step.append(trainer.epoch)

    # 4 batches an epoch. With 3 a step, step 2 ends on epoch 1 and step 3 on epoch 2.
    for accumulation, expected in [(1, [0, 0, 0, 0, 1, 1]), (3, [0, 1, 2])]:
        epochs = _Epochs()
        trainer, _ = _stub_trainer(
            tmp_path,
            monkeypatch,
            max_steps=len(expected),
            eval_interval=0,
            gradient_accumulation_steps=accumulation,
            callbacks=[epochs],
        )
        trainer.train()
        assert (epochs.at_begin, epochs.by_step) == (0, expected), f"{accumulation} batches a step"

    epochs = _Epochs()
    trainer, _ = _stub_trainer(
        tmp_path,
        monkeypatch,
        max_steps=1,
        eval_interval=0,
        loaders=(_NoEpochs(_stub_loader()), None),
        callbacks=[epochs],
    )
    trainer.train()
    assert (epochs.at_begin, epochs.by_step) == (None, [None])


# ── Device: real Llama start/end eval+save and exception recovery ──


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


def _causal_loader(seed: int, n: int = 8) -> InMemoryDataloader:
    tokens = np.random.default_rng(seed).integers(0, VOCAB, (n, SEQ + 1))
    data = [{"input_ids": row[:-1].tolist(), "labels": row[1:].tolist()} for row in tokens]
    return InMemoryDataloader(data, partial(causal_lm_collate_fn, seq_len=SEQ), batch_size=2, shuffle=False)


@pytest.mark.requires_device
def test_device_eval_and_save_on_start_and_end_and_error_recovery(tmp_path, expect_error):
    record = _Events()
    trainer = SFTTrainer(
        _device_llama(),
        _causal_loader(seed=0),
        _causal_loader(seed=1),
        SFTConfig(
            max_steps=4,
            eval_interval=3,
            save_interval=2,
            checkpoint_dir=str(tmp_path),
            disable_progress_bar=True,
            **ON_START_AND_END,
        ),
        optimizer={"type": "AdamW", "lr": 1e-2},
        compute_loss_func=lambda logits, batch: ttml.parallel.cross_entropy_loss(
            logits, batch.labels, ttml.ops.ReduceType.MEAN
        ),
        callbacks=[record],
        checkpoint_saver=lambda trainer, path: None,
    )
    trainer.train()
    # Step 4 hits save_interval=2 and eval_on_end=True (not eval_interval=3): eval must still precede save.
    assert record.events[-3:] == [("eval", 4), ("save", 4), ("end",)]
    assert record.steps("eval") == [0, 3, 4] and record.steps("save") == [2, 4]
    assert all(np.isfinite(record.val_losses[s]) for s in (0, 3, 4))

    # A failing validation pass on device enters EVAL, restores TRAIN, and resets the graph internally.
    seen_mode = []

    def _fails(logits, batch):
        seen_mode.append(failing.model.get_run_mode())
        raise RuntimeError("device eval failure")

    fail_record = _Events()
    failing = SFTTrainer(
        _device_llama(),
        _causal_loader(seed=0),
        _causal_loader(seed=1),
        SFTConfig(
            max_steps=1,
            eval_interval=0,
            checkpoint_dir=str(tmp_path),
            disable_progress_bar=True,
            eval_on_start=True,
        ),
        optimizer={"type": "AdamW", "lr": 1e-2},
        compute_loss_func=_fails,
        callbacks=[fail_record],
    )
    with expect_error(RuntimeError, "device eval failure"):
        failing.train()
    assert seen_mode == [RunMode.EVAL]
    assert failing.model.get_run_mode() == RunMode.TRAIN
    assert fail_record.events == [("begin",)]
