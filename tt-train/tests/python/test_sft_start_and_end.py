# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""``SFTConfig.eval_on_start``, ``eval_on_end`` and ``save_on_end``; token-weighted validation loss; exception cleanup;
and ``SFTTrainer.epoch``.

Pure-Python control-flow, loss-weighting, error-recovery, and epoch tests run device-free; two focused
``requires_device`` tests pin the real ``Llama`` + ``sft_collate_fn`` + ``ttml.autograd.Tensor`` path end to end.
"""

from __future__ import annotations

import logging
import math
from functools import partial

import ml_dtypes
import numpy as np
import pytest

import ttml
from ttml.datasets import Batch, InMemoryDataloader, causal_lm_collate_fn, sft_collate_fn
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


# ── Device-free: control flow, loss weighting, error recovery, epoch ──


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


def _noop_saver(trainer, path):
    return None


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
    checkpoint_saver=_noop_saver,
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
        checkpoint_saver=checkpoint_saver,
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
    writer, _ = _stub_trainer(tmp_path, monkeypatch, max_steps=3, checkpoint_saver=None)
    writer.step = 3
    ckpt_path = writer._save_checkpoint()
    default_loader_trainer, record = _stub_trainer(tmp_path, monkeypatch, max_steps=3, **ON_START_AND_END)
    assert default_loader_trainer.load_checkpoint(ckpt_path) == 3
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


def test_eval_loss_weighting_custom_loss_bf16_mask_cancellation_and_edge_cases(
    tmp_path, monkeypatch, caplog, expect_error
):
    # 1) Custom compute_loss_func bypasses batch.loss_mask: variable-length padded causal-LM batches (whose unused
    #    loss_mask has different nonzero counts) are weighted by input_ids positions, unused zero masks are NOT dropped,
    #    and Batch(input_ids=None, loss_mask=None) does not crash.
    padded_eval = [
        _stub_batch(9.0, seq=32, mask=np.array([1.0] * 4 + [0.0] * 28, dtype=np.float32).reshape(1, 1, 32, 1)),
        _stub_batch(1.0, seq=32, mask=np.ones((1, 1, 32, 1), dtype=np.float32)),
    ]
    trainer, record = _stub_trainer(
        tmp_path, monkeypatch, max_steps=0, loaders=(_stub_loader(), padded_eval), eval_on_end=True
    )
    trainer.train()
    assert record.val_losses[0] == pytest.approx(5.0, rel=1e-12)

    zero_mask_custom = [
        _stub_batch(2.5, seq=8, mask=np.zeros((1, 1, 8, 1), dtype=np.float32)),
        Batch(input_ids=None, labels=None, loss_mask=None),
    ]
    trainer, record = _stub_trainer(
        tmp_path,
        monkeypatch,
        max_steps=0,
        loaders=(_stub_loader(), zero_mask_custom),
        compute_loss=lambda logits, batch: _FakeTensor(2.5 if logits is not None else 4.5),
        eval_on_end=True,
    )
    trainer.train()
    # Batch 0 has 8 input positions (loss 2.5); Batch 1 has input_ids=None -> fallback weight 1 (loss 4.5).
    assert record.val_losses[0] == pytest.approx((8 * 2.5 + 1 * 4.5) / 9, rel=1e-12)

    # 2) Default masked-mean path (compute_loss_func=None):
    #    - Cancels bf16 loss_mask scale quantization ((B*T)/K rounded to bf16) to fp64 precision.
    #    - Skips 0-token batches even if their batch loss is NaN.
    #    - Weights loss_mask=None batches by np.prod(input_ids.shape()).
    #    - Returns NaN for empty or all-masked eval dataloaders.
    #    - eval_on_start with an all-masked batch neither emits a false normalization warning nor disables step-1 check.
    def _bf16_sft_mask(seq: int, scored: int) -> np.ndarray:
        m = np.zeros((1, 1, seq, 1), dtype=np.float32)
        if scored > 0:
            w = float(np.asarray(seq / scored, dtype=ml_dtypes.bfloat16))
            m[0, 0, :scored, 0] = w
        return m

    def _run_default_eval(eval_batches, losses_by_idx, *, train_batches=None, max_steps=0, **cfg_flags):
        monkeypatch.setattr("ttml.trainers.sft_trainer.profiler_marker", lambda *a, **k: None)
        monkeypatch.setattr(ttml, "sync_gradients", lambda *a, **k: None)
        idx = {"i": 0}
        model = _StubModel()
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
        # Stub multiplication on _FakeTensor for `loss * batch.loss_mask`.
        monkeypatch.setattr(
            _FakeTensor, "__mul__", lambda self, other: self.to_numpy() * other.to_numpy(), raising=False
        )
        trainer = SFTTrainer(
            model,
            train_batches or [_stub_batch(seq=4, mask=np.ones((1, 1, 4, 1), dtype=np.float32))],
            eval_batches,
            SFTConfig(max_steps=max_steps, eval_interval=0, save_interval=0, disable_progress_bar=True, **cfg_flags),
            optimizer=_MockOptimizer(),
            compute_loss_func=None,
            loss_composer=object(),
            callbacks=[record],
        )
        trainer.train()
        return record.val_losses

    # 2a) bf16 scale cancellation + 0-token NaN batch skipped:
    #     Batch 0: 29 tokens with true CE 1.0 (bf16 weight 32/29 -> 1.1015625, -0.171% raw bias)
    #     Batch 1: 0 scored tokens with NaN CE -> skipped cleanly
    #     Batch 2: 3 tokens with true CE 5.0 (bf16 weight 32/3 -> 10.6875, +0.195% raw bias)
    b0 = _stub_batch(seq=32, mask=_bf16_sft_mask(32, 29))
    b1 = _stub_batch(seq=32, mask=_bf16_sft_mask(32, 0))
    b2 = _stub_batch(seq=32, mask=_bf16_sft_mask(32, 3))
    val = _run_default_eval(
        [b0, b1, b2],
        [
            np.full((1, 1, 32, 1), 1.0, dtype=np.float32),
            np.full((1, 1, 32, 1), np.nan, dtype=np.float32),
            np.full((1, 1, 32, 1), 5.0, dtype=np.float32),
        ],
        eval_on_end=True,
    )
    assert val[0] == pytest.approx((29 * 1.0 + 3 * 5.0) / 32, rel=1e-6)

    # 2b) Empty and all-masked eval dataloaders return NaN; negative / mixed-sign / non-finite masks raise ValueError.
    assert math.isnan(_run_default_eval([], [], eval_on_end=True)[0])
    assert math.isnan(_run_default_eval([b1], [np.zeros((1, 1, 32, 1), dtype=np.float32)], eval_on_end=True)[0])
    for bad_mask in (
        np.array([1.0, -2.0, 0.0, 0.0], dtype=np.float32).reshape(1, 1, 4, 1),
        np.array([np.inf, 1.0, 0.0, 0.0], dtype=np.float32).reshape(1, 1, 4, 1),
        np.array([np.nan, 0.0, 0.0, 0.0], dtype=np.float32).reshape(1, 1, 4, 1),
    ):
        with expect_error(ValueError, "non-negative loss_mask"):
            _run_default_eval(
                [_stub_batch(seq=4, mask=bad_mask)],
                [np.array([10.0, 1.0, 0.0, 0.0], dtype=np.float32).reshape(1, 1, 4, 1)],
                eval_on_end=True,
            )

    # 2c) loss_mask=None weights by np.prod(input_ids.shape()), and non-callable .shape (e.g. np.ndarray) works too.
    no_mask_eval = [_stub_batch(seq=8, batch_size=2), _stub_batch(seq=8, batch_size=1)]
    val = _run_default_eval(
        no_mask_eval,
        [np.full((2, 1, 8, 1), 1.0, dtype=np.float32), np.full((1, 1, 8, 1), 4.0, dtype=np.float32)],
        eval_on_end=True,
    )
    assert val[0] == pytest.approx((16 * 1.0 + 8 * 4.0) / 24, rel=1e-6)
    assert SFTTrainer._tensor_num_elements(np.zeros((2, 1, 1, 32), dtype=np.uint32)) == 64

    # 2d) eval_on_start with all-masked eval batch does NOT warn on eval, an all-zero training batch leaves
    #     _mask_validated unset so the next nonzero broken training batch warns once, and a negative-sum training
    #     batch warns once and latches _mask_validated so step 2 does not re-sync.
    all_zero_train = _stub_batch(seq=4, mask=np.zeros((1, 1, 4, 1), dtype=np.float32))
    bad_train = _stub_batch(seq=4, mask=np.full((1, 1, 4, 1), 0.25, dtype=np.float32))
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="ttml.trainers.sft_trainer"):
        _run_default_eval(
            [b1],
            [
                np.zeros((1, 1, 32, 1), dtype=np.float32),
                np.ones((1, 1, 4, 1), dtype=np.float32),
                np.ones((1, 1, 4, 1), dtype=np.float32),
            ],
            train_batches=[all_zero_train, bad_train],
            max_steps=2,
            eval_on_start=True,
        )
    mask_warns = [r.getMessage() for r in caplog.records if "loss_mask sum" in r.getMessage()]
    assert len(mask_warns) == 1 and "1.00" in mask_warns[0]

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
        _run_default_eval(
            [],
            [np.ones((1, 1, 4, 1), dtype=np.float32), np.ones((1, 1, 4, 1), dtype=np.float32)],
            train_batches=[neg_train, neg_train],
            max_steps=2,
        )
    neg_warns = [r.getMessage() for r in caplog.records if "loss_mask sum" in r.getMessage()]
    assert len(neg_warns) == 1 and "-4.00" in neg_warns[0]
    # 1 validation call on step 1 + 2 __mul__ calls (one per step), NOT 2 validation calls.
    assert len(neg_calls) == 3

    # A NaN training mask must still emit the normalization warning once instead of silently skipping it.
    nan_train = _stub_batch(seq=4, mask=np.full((1, 1, 4, 1), np.nan, dtype=np.float32))
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="ttml.trainers.sft_trainer"):
        _run_default_eval(
            [],
            [np.ones((1, 1, 4, 1), dtype=np.float32)],
            train_batches=[nan_train],
            max_steps=1,
        )
    nan_warns = [r.getMessage() for r in caplog.records if "loss_mask sum" in r.getMessage()]
    assert len(nan_warns) == 1 and "nan" in nan_warns[0]

    # 2e) Multi-device Sharding.from_tensor branch: uses global_shape (DDP) and gather() (no TP duplication).
    class _FakeAutogradTensor:
        def __init__(self, global_shape: tuple[int, ...], gathered: np.ndarray) -> None:
            self._global_shape = global_shape
            self._gathered = gathered

    class _FakeSharding:
        @staticmethod
        def from_tensor(t: _FakeAutogradTensor):
            return type(
                "_S",
                (),
                {"global_shape": t._global_shape, "gather": staticmethod(lambda x: x._gathered)},
            )()

    monkeypatch.setattr(ttml.autograd, "Tensor", _FakeAutogradTensor)
    monkeypatch.setattr(ttml, "Sharding", _FakeSharding)
    stub = object.__new__(SFTTrainer)
    stub._compute_loss_override = None
    stub._loss_composer = None
    gathered_mask = _bf16_sft_mask(32, 29)  # logical global mask (TP replicas dropped by Sharding.gather)
    sharded_batch = Batch(
        input_ids=_FakeAutogradTensor((4, 1, 1, 32), np.zeros((4, 1, 1, 32))),
        labels=None,
        loss_mask=_FakeAutogradTensor((1, 1, 32, 1), gathered_mask),
    )
    assert SFTTrainer._tensor_num_elements(sharded_batch.input_ids) == 128
    # batch_loss on default path with bf16 weight w=1.1015625 and true CE=2.0: (29 * 2.0 * 1.1015625) / 32
    raw_batch_loss = float((29 * 2.0 * gathered_mask[0, 0, 0, 0]) / 32)
    weighted_sum, n_tok = stub._eval_batch_contribution(sharded_batch, raw_batch_loss)
    assert n_tok == 29 and weighted_sum == pytest.approx(29 * 2.0, rel=1e-6)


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

    # Non-vacuous: proves _eval actually entered EVAL mode before raising, restored TRAIN, reset graph, did not fire
    # on_eval_end, and restored eval_loader._position to 0 so a subsequent eval sees all 3 batches.
    assert seen_mode_at_fail == [RunMode.EVAL]
    assert trainer.model.get_run_mode() == RunMode.TRAIN
    assert len(reset_calls) >= 1
    assert record.events == [("begin",)]
    assert eval_loader.get_state_dict()["position"] == 0

    should_fail["flag"] = False
    val_loss = trainer._eval()
    assert val_loss == pytest.approx(3.5, rel=1e-12)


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


# ── Device: real Llama + sft_collate_fn + ttml.autograd.Tensor end to end ──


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


def _scored(rng, prompt: int) -> dict:
    """An SFT example of SEQ positions; the loss scores the last ``SEQ + 1 - prompt`` tokens."""
    ids = rng.integers(1, VOCAB, SEQ + 1).tolist()
    return {"input_ids": ids[:-1], "labels": [-100] * (prompt - 1) + ids[prompt:]}


def _sft_loader(examples, batch_size) -> InMemoryDataloader:
    collate = partial(sft_collate_fn, max_seq_len=SEQ, pad_token_id=0)
    return InMemoryDataloader(examples, collate, batch_size=batch_size, shuffle=False, drop_last=False)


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
            max_steps=1, eval_interval=0, checkpoint_dir=str(tmp_path), disable_progress_bar=True, eval_on_start=True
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


@pytest.mark.requires_device
def test_device_validation_loss_is_the_mean_over_scored_tokens_however_batched(tmp_path):
    rng = np.random.default_rng(3)
    learned, unseen = _scored(rng, prompt=4), _scored(rng, prompt=30)  # 29 and 3 scored tokens
    record = _Events()
    trainer = SFTTrainer(
        _device_llama(),
        _sft_loader([learned], 1),
        None,
        SFTConfig(
            max_steps=30,
            eval_interval=0,
            save_interval=0,
            checkpoint_dir=str(tmp_path),
            disable_progress_bar=True,
            eval_on_end=True,
        ),
        optimizer={"type": "AdamW", "lr": 1e-2},
        compute_loss_func=None,
        callbacks=[record],
    )
    trainer.train()  # learns `learned`, whose tokens then score far lower than `unseen`'s

    def validate(examples, batch_size):
        trainer.eval_dataloader = _sft_loader(examples, batch_size)
        trainer.train()  # already at max_steps=30: only post-loop eval_on_end runs
        return record.val_losses[30]

    low, high = validate([learned], 1), validate([unseen], 1)
    by_token, by_example = (29 * low + 3 * high) / 32, (low + high) / 2
    assert by_example - by_token > 0.1 * by_token, "premise: the two examples weigh differently"
    # Same batch_size=1 runs identical BF16 kernels per example -> exact float64 combination (whereas unweighted
    # batch averaging gives by_example, >400% off: ~3.24 vs ~0.61).
    assert validate([learned, unseen], 1) == pytest.approx(by_token, rel=1e-6), "two batches of one"
    # Batching B=1 vs B=2 changes BF16 matmul/softmax tiling and 64-vs-32 unary.mean reduction order (~0.5–1.5%
    # drift); rel=2e-2 bounds BF16 batching drift (for short_last below, unweighted batch mean is ~218% off).
    assert validate([learned, unseen], 2) == pytest.approx(by_token, rel=2e-2), "one batch of two"
    short_last = (29 * low + 6 * high) / 35
    assert validate([unseen, learned, unseen], 2) == pytest.approx(short_last, rel=2e-2), "a short last batch"
