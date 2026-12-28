# SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Smoke tests for ttml.datasets and ttml.trainers (only the checkpoint round trip needs a device)."""

from types import SimpleNamespace

import numpy as np
import pytest
from sft_test_helpers import FakeTensor, MockOptimizer, NoParamsModel

import ttml
import ttnn

from ttml.datasets.dataloader import Batch, TTMLDataloader
from ttml.datasets.hf_dataloader import InMemoryDataloader, sft_collate_fn
from tp_block import device_slices, fresh_tp


# ---------------------------------------------------------------------------
# Patch ttml.autograd.Tensor.from_numpy to return a plain numpy wrapper so
# these tests do not require an initialized Tenstorrent device.
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def patch_tensor(monkeypatch):
    """Replace Tensor.from_numpy with a device-free stub for every test."""
    monkeypatch.setattr(ttml.autograd.Tensor, "from_numpy", staticmethod(FakeTensor.from_numpy))


# ---------------------------------------------------------------------------
# Batch
# ---------------------------------------------------------------------------


def test_batch_fields():
    b = Batch(input_ids="ids", labels="lbs", loss_mask="mask")
    assert b.input_ids == "ids"
    assert b.labels == "lbs"
    assert b.loss_mask == "mask"


# ---------------------------------------------------------------------------
# TTMLDataloader (abstract)
# ---------------------------------------------------------------------------


def test_ttml_dataloader_is_abstract(expect_error):
    with expect_error(TypeError, "abstract class TTMLDataloader"):
        TTMLDataloader(dataset=[], collate_fn=lambda x: x, batch_size=1)


def test_ttml_dataloader_concrete_subclass():
    class SimpleLoader(TTMLDataloader):
        def __iter__(self):
            for i in range(0, len(self.dataset), self.batch_size):
                yield self.collate_fn(self.dataset[i : i + self.batch_size])

        def __len__(self):
            return len(self.dataset) // self.batch_size

    loader = SimpleLoader(dataset=list(range(10)), collate_fn=list, batch_size=2)
    batches = list(loader)
    assert len(batches) == 5
    assert batches[0] == [0, 1]


# ---------------------------------------------------------------------------
# sft_collate_fn
# ---------------------------------------------------------------------------


def _make_examples():
    return [
        {"input_ids": [1, 2, 3, 4, 5], "labels": [-100, -100, 3, 4, 5]},
        {"input_ids": [10, 20, 30], "labels": [-100, 20, 30]},
    ]


def test_sft_collate_fn_returns_batch():
    batch = sft_collate_fn(_make_examples(), max_seq_len=8, pad_token_id=0)
    assert isinstance(batch, Batch)


def test_sft_collate_fn_loss_mask_normalized():
    """mask.sum() == B * T so mean(loss * mask) == per-completion-token loss."""
    examples = [
        {"input_ids": [1, 2, 10, 11, 12], "labels": [-100, -100, 10, 11, 12]},
    ]
    batch = sft_collate_fn(examples, max_seq_len=8, pad_token_id=0)
    mask = batch.loss_mask._arr  # [B, 1, T, 1] via _FakeTensor
    B, _, T, _ = mask.shape
    assert abs(mask.sum() - B * T) < 1e-3, f"expected sum={B * T}, got {mask.sum()}"


def test_sft_collate_fn_prompt_zeroed_completion_nonzero():
    # 4-token sequence (2 prompt + 2 completion), padded to max_seq_len=6
    # Batch of 2 so shorter sequence gets padded
    examples = [
        {"input_ids": [1, 2, 10, 11], "labels": [-100, -100, 10, 11]},
        {"input_ids": [1, 2, 3, 10, 11, 12], "labels": [-100, -100, -100, 10, 11, 12]},
    ]
    batch = sft_collate_fn(examples, max_seq_len=8, pad_token_id=0)
    mask = batch.loss_mask._arr  # [2, 1, 6, 1]

    # First example: positions 0-1 are prompt, 2-3 are completion, 4-5 are padding
    assert mask[0, 0, 0, 0] == 0.0, "prompt token should be masked"
    assert mask[0, 0, 1, 0] == 0.0, "prompt token should be masked"
    assert mask[0, 0, 2, 0] > 0.0, "completion token should be unmasked"
    assert mask[0, 0, 3, 0] > 0.0, "completion token should be unmasked"
    assert mask[0, 0, 4, 0] == 0.0, "padding should be masked"
    assert mask[0, 0, 5, 0] == 0.0, "padding should be masked"


def test_sft_collate_fn_pads_short_batch_and_max_seq_len():
    examples = [{"input_ids": [1, 2, 3, 4], "labels": [-100, 3, 4, 5]} for _ in range(3)]
    batch = sft_collate_fn(examples, max_seq_len=32, pad_token_id=99, batch_size=4)
    ids, labels, mask = batch.input_ids._arr, batch.labels._arr, batch.loss_mask._arr
    assert ids.shape == (4, 1, 1, 4) and labels.shape == (4, 4) and mask.shape == (4, 1, 4, 1)
    assert (ids[3] == 99).all() and (labels[3] == 99).all()
    assert not mask[3].any() and not mask[:3, 0, 0, 0].any() and mask[:3, 0, 1:, 0].all()
    assert mask.sum() == pytest.approx(4 * 4, rel=1e-3)

    # batch_size and pad_to_max_seq_len combine into one fixed [batch_size, max_seq_len] shape.
    combined = sft_collate_fn(examples, max_seq_len=32, pad_token_id=99, batch_size=4, pad_to_max_seq_len=True)
    c_ids, c_mask = combined.input_ids._arr, combined.loss_mask._arr
    assert c_ids.shape == (4, 1, 1, 32) and c_mask.shape == (4, 1, 32, 1)
    assert not c_mask[3].any() and not c_mask[:3, 0, 0, 0].any() and not c_mask[:3, 0, 4:, 0].any()
    assert c_mask[:3, 0, 1:4, 0].all() and c_mask.sum() == pytest.approx(4 * 32, rel=1e-3)

    # pad_to_max_seq_len pads a single short example to max_seq_len with masked tail.
    padded = sft_collate_fn(
        [{"input_ids": [1, 2, 3], "labels": [2, 3, 4]}], max_seq_len=64, pad_token_id=99, pad_to_max_seq_len=True
    )
    p_ids, p_labels, p_mask = padded.input_ids._arr, padded.labels._arr, padded.loss_mask._arr
    assert p_ids.shape == (1, 1, 1, 64) and p_labels.shape == (1, 64) and p_mask.shape == (1, 1, 64, 1)
    assert (p_ids[0, 0, 0, 3:] == 99).all() and (p_labels[0, 3:] == 99).all()
    assert not p_mask[0, 0, 3:].any() and (p_mask[0, 0, :3] > 0).all()
    assert p_mask.sum() == pytest.approx(64, rel=1e-3)

    # All-ignored labels stay zero without divide-by-zero when padded.
    all_ignored = sft_collate_fn(
        [{"input_ids": [1, 2, 3], "labels": [-100, -100, -100]}],
        max_seq_len=8,
        pad_token_id=0,
        batch_size=2,
        pad_to_max_seq_len=True,
    )
    assert all_ignored.loss_mask._arr.shape == (2, 1, 8, 1) and not all_ignored.loss_mask._arr.any()


def test_sft_collate_fn_option_guards(expect_error):
    examples = [{"input_ids": [1, 2, 3], "labels": [2, 3, 4]}]
    with expect_error(ValueError, "examples must be non-empty"):
        sft_collate_fn([], 32, 0)
    with expect_error(ValueError, "3 input_ids and 5 labels"):
        sft_collate_fn([{"input_ids": [1, 2, 3], "labels": [2, 3, 4, 5, 6]}], 32, 0, pad_to_max_seq_len=True)
    with expect_error(ValueError, "at least one token"):
        sft_collate_fn([{"input_ids": [], "labels": []}], 32, 0)
    with expect_error(ValueError, "at least one token"):
        sft_collate_fn([{"input_ids": [], "labels": []}], 32, 0, pad_to_max_seq_len=True)
    with expect_error(ValueError, "max_seq_len must be positive"):
        sft_collate_fn(examples, 0, 0)
    with expect_error(TypeError, "positional"):
        sft_collate_fn(examples, 32, 0, None)
    with expect_error(ValueError, "for a batch of"):
        sft_collate_fn(examples * 3, 32, 0, batch_size=2)
    with expect_error(TypeError, "batch_size must be int"):
        sft_collate_fn(examples, 32, 0, batch_size=True)
    with expect_error(ValueError, "batch_size must be positive"):
        sft_collate_fn(examples, 32, 0, batch_size=0)
    with expect_error(TypeError, "pad_to_max_seq_len must be bool"):
        sft_collate_fn(examples, 32, 0, pad_to_max_seq_len=32)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# InMemoryDataloader
# ---------------------------------------------------------------------------


def _sft_examples(n):
    return [{"input_ids": list(range(i, i + 4)), "labels": [-100, i + 1, i + 2, i + 3]} for i in range(n)]


def _collate(examples):
    return sft_collate_fn(examples, max_seq_len=8, pad_token_id=0)


def _lead_token(batch):
    """First token of a batch's lead example — a per-batch identifier (assumes the identity `lambda x: x` collate)."""
    return batch[0]["input_ids"][0]


def _batch_order(loader):
    """Sequence of per-batch lead tokens — a fingerprint of the loader's iteration order."""
    return [_lead_token(batch) for batch in loader]


def test_in_memory_dataloader_len():
    loader = InMemoryDataloader(_sft_examples(10), _collate, batch_size=3)
    assert len(loader) == 3  # drop_last=True


def test_in_memory_dataloader_yields_batch_objects():
    loader = InMemoryDataloader(_sft_examples(6), _collate, batch_size=2)
    batches = list(loader)
    assert len(batches) == 3
    for b in batches:
        assert isinstance(b, Batch)


def test_in_memory_dataloader_shuffle_changes_order():
    """Order is a pure function of the loader's seed — independent of the global np.random."""
    data = _sft_examples(20)

    order_a = _batch_order(InMemoryDataloader(data, lambda x: x, batch_size=1, shuffle=True, seed=0))
    order_b = _batch_order(InMemoryDataloader(data, lambda x: x, batch_size=1, shuffle=True, seed=99))
    order_a_again = _batch_order(InMemoryDataloader(data, lambda x: x, batch_size=1, shuffle=True, seed=0))

    assert order_a != order_b  # different seed -> different order
    assert order_a == order_a_again  # same seed -> reproducible epoch-0 order


def test_in_memory_dataloader_resume_matches_uninterrupted():
    """Saving (epoch, position) mid-epoch and restoring into a fresh loader reproduces the exact
    remaining batch sequence — first_k + resumed_remainder == one uninterrupted epoch."""
    data = _sft_examples(20)

    uninterrupted = _batch_order(InMemoryDataloader(data, lambda x: x, batch_size=2, shuffle=True, seed=7))

    k = 3
    partial_loader = InMemoryDataloader(data, lambda x: x, batch_size=2, shuffle=True, seed=7)
    it = iter(partial_loader)
    first = [_lead_token(next(it)) for _ in range(k)]
    state = partial_loader.get_state_dict()

    # Built with a deliberately wrong seed: set_state_dict must restore seed=7 from the state, or the
    # resumed order wouldn't line up with the uninterrupted run.
    resumed = InMemoryDataloader(data, lambda x: x, batch_size=2, shuffle=True, seed=999)
    resumed.set_state_dict(state)
    remainder = _batch_order(resumed)

    assert first + remainder == uninterrupted


def test_dataloader_state_dict_roundtrip():
    """get_state_dict -> set_state_dict carries (seed, epoch, position) onto a fresh loader."""
    loader = InMemoryDataloader(_sft_examples(8), lambda x: x, batch_size=2, shuffle=True, seed=5)
    it = iter(loader)
    next(it)
    state = loader.get_state_dict()
    assert state == {"seed": 5, "epoch": 0, "position": 1}

    restored = InMemoryDataloader(_sft_examples(8), lambda x: x, batch_size=2, seed=0)
    restored.set_state_dict(state)
    assert restored.get_state_dict() == state


def test_in_memory_dataloader_epoch_property():
    """``epoch`` starts at 0, stays at 0 on the last yielded batch, advances only on exhaustion, and restores via
    ``set_state_dict``."""
    loader = InMemoryDataloader(_sft_examples(4), lambda x: x, batch_size=2, shuffle=False)
    assert loader.epoch == 0
    it = iter(loader)
    next(it)
    assert loader.epoch == 0
    next(it)
    assert loader.epoch == 0  # still epoch 0 on the last batch before exhaustion
    assert next(it, None) is None
    assert loader.epoch == 1

    restored = InMemoryDataloader(_sft_examples(4), lambda x: x, batch_size=2, shuffle=False)
    restored.set_state_dict({"seed": 0, "epoch": 3, "position": 1})
    assert restored.epoch == 3

    # Resuming from the last batch of an epoch leaves epoch at 0 until exhaustion advances it to 1.
    at_boundary = InMemoryDataloader(_sft_examples(4), lambda x: x, batch_size=2, shuffle=False)
    at_boundary.set_state_dict({"seed": 0, "epoch": 0, "position": 2})
    assert at_boundary.epoch == 0
    assert next(iter(at_boundary), None) is None
    assert at_boundary.epoch == 1
    assert next(iter(at_boundary)) is not None
    assert at_boundary.epoch == 1


# ---------------------------------------------------------------------------
# LoraConfig re-export
# ---------------------------------------------------------------------------


def test_lora_config_import():
    """LoraConfig is accessible from ttml.trainers."""
    from ttml.trainers import LoraConfig

    cfg = LoraConfig(rank=4, alpha=8.0, target_modules=[".*q_proj.*"])
    assert cfg.rank == 4
    assert cfg.alpha == 8.0
    assert cfg.target_modules == [".*q_proj.*"]


# ---------------------------------------------------------------------------
# TrainerCallback
# ---------------------------------------------------------------------------


def test_trainer_callback_import():
    """TrainerCallback is accessible from ttml.trainers."""
    from ttml.trainers import TrainerCallback

    cb = TrainerCallback()
    # All hooks are no-ops by default — just verify they're callable.
    cb.on_train_begin(None)
    cb.on_step_end(None, 0, 0.0, 1e-5)
    cb.on_eval_end(None, 0, 0.0)
    cb.on_save(None, 0, "/tmp/ckpt")
    cb.on_train_end(None)


# ---------------------------------------------------------------------------
# SFTConfig new fields
# ---------------------------------------------------------------------------


def test_sft_config_defaults():
    """New SFTConfig fields have sensible defaults."""
    from ttml.trainers import SFTConfig

    cfg = SFTConfig()
    assert cfg.max_grad_norm == 0.0
    assert cfg.log_interval == 1
    assert cfg.max_steps == 1000
    assert cfg.learning_rate == 2e-5
    assert cfg.warmup_steps == 0
    assert cfg.eval_on_start is False
    assert cfg.eval_on_end is False
    assert cfg.save_on_end is False


def test_sft_config_custom_values():
    """SFTConfig accepts custom values for new fields."""
    from ttml.trainers import SFTConfig

    cfg = SFTConfig(max_grad_norm=1.0, log_interval=10)
    assert cfg.max_grad_norm == 1.0
    assert cfg.log_interval == 10


# ---------------------------------------------------------------------------
# SFTTrainer LR schedule
# ---------------------------------------------------------------------------


def _run_fake_trainer(monkeypatch, *, start_step=0, lr=1.0, config=None, **trainer_kwargs):
    """Run ``SFTTrainer`` on a zero-parameter stub model and mock optimizer; returns ``(trainer, optimizer)``."""
    from ttml.trainers import SFTConfig, SFTTrainer

    monkeypatch.setattr("ttml.trainers.sft_trainer.profiler_marker", lambda *args, **kwargs: None)
    optimizer = MockOptimizer(lr=lr)
    cfg = config or SFTConfig(max_steps=4, eval_interval=0, save_interval=0, disable_progress_bar=True)
    trainer = SFTTrainer(
        NoParamsModel(),
        [Batch(input_ids=None, labels=None, loss_mask=None)],
        None,
        cfg,
        optimizer=optimizer,
        compute_loss_func=lambda logits, batch: FakeTensor(1.0),
        loss_composer=object(),
        **trainer_kwargs,
    )
    trainer.step = start_step
    trainer.train()
    return trainer, optimizer


def _stepped_lrs(monkeypatch, start_step=0, lr=1.0, **lr_kwargs):
    """LRs a 4-step SFTTrainer run steps its optimizer with, from start_step on (as after load_checkpoint)."""
    _, optimizer = _run_fake_trainer(monkeypatch, start_step=start_step, lr=lr, **lr_kwargs)
    return optimizer.stepped_lrs


def test_sft_trainer_lr_lambda_per_step_and_on_resume(monkeypatch):
    """Each step trains with lr_lambda(step), also after a resume, and never calls it with max_steps."""
    factors = [0.25, 0.5, 0.75, 1.0]  # defined on [0, max_steps) only
    lr_lambda = lambda step: factors[step]
    assert _stepped_lrs(monkeypatch, lr_lambda=lr_lambda) == factors
    assert _stepped_lrs(monkeypatch, start_step=2, lr_lambda=lr_lambda) == factors[2:]
    assert _stepped_lrs(monkeypatch, start_step=4, lr_lambda=lr_lambda) == []


def test_sft_trainer_deprecated_lr_schedule(monkeypatch, expect_error):
    """The deprecated lr_schedule gives the same LRs, warns, and can't be combined with lr_lambda."""
    factors = [0.25, 0.5, 0.75, 1.0]
    absolute_lrs = [0.5 * f for f in factors]
    with pytest.warns(DeprecationWarning, match="lr_schedule"):
        assert _stepped_lrs(monkeypatch, lr=0.5, lr_schedule=lambda step: absolute_lrs[step]) == absolute_lrs
    with expect_error(ValueError, "not both"):
        _stepped_lrs(monkeypatch, lr_lambda=lambda step: 1.0, lr_schedule=lambda step: 1.0)


def test_sft_save_checkpoint_custom_return(tmp_path, monkeypatch, expect_error):
    """Custom ``checkpoint_saver`` return values (``str``/``Path``/``None``) are forwarded to ``on_save``, and
    non-str paths are rejected."""
    from ttml.trainers import SFTConfig, SFTTrainer, TrainerCallback

    def _make_stub(saver):
        stub = object.__new__(SFTTrainer)
        stub.config = SFTConfig(checkpoint_dir=str(tmp_path), checkpoint_prefix="run")
        stub.step = 3
        stub._checkpoint_saver = saver
        return stub

    default_path = str(tmp_path / "run_step_3.pkl")
    assert _make_stub(lambda _t, _p: str(tmp_path / "custom"))._save_checkpoint() == str(tmp_path / "custom")
    assert _make_stub(lambda _t, _p: tmp_path / "path_obj")._save_checkpoint() == str(tmp_path / "path_obj")
    assert _make_stub(lambda _t, _p: None)._save_checkpoint() == default_path
    with expect_error(TypeError, "expected str, bytes or os.PathLike"):
        _make_stub(lambda _t, _p: SimpleNamespace(path="not_a_path"))._save_checkpoint()
    with expect_error(TypeError, r"checkpoint_saver return value must be str or os.PathLike\[str\]"):
        _make_stub(lambda _t, _p: b"/tmp/bytes_path")._save_checkpoint()

    # SFTTrainer.train() forwards the custom saver's returned Path (or default path on None) to on_save.
    saves: list[str] = []

    class _RecordSaves(TrainerCallback):
        def on_save(self, trainer, step, path):
            saves.append(path)

    returns = [tmp_path / "elsewhere-2", None]
    _run_fake_trainer(
        monkeypatch,
        config=SFTConfig(
            max_steps=4, eval_interval=0, save_interval=2, checkpoint_dir=str(tmp_path), disable_progress_bar=True
        ),
        checkpoint_saver=lambda trainer, _path: returns[trainer.step // 2 - 1],
        callbacks=[_RecordSaves()],
    )
    assert saves == [str(tmp_path / "elsewhere-2"), str(tmp_path / "step_4.pkl")]


@pytest.mark.requires_device
def test_checkpoint_round_trip_on_one_device(monkeypatch, tmp_path):
    """The default saver and loader restore a real parameter's values (needs a device)."""
    from ttml.trainers import SFTConfig, SFTTrainer

    monkeypatch.undo()  # this test builds a real module, so drop the device-free Tensor stub

    params = ttml.modules.LinearLayer(64, 96).parameters()

    def read():
        return {name: np.asarray(param.to_numpy(ttnn.DataType.FLOAT32)) for name, param in params.items()}

    trainer = object.__new__(SFTTrainer)
    trainer.config = SFTConfig(checkpoint_dir=str(tmp_path))
    trainer._checkpoint_saver = None
    trainer._checkpoint_loader = None
    trainer.model = SimpleNamespace(parameters=lambda: params)
    trainer.step = 2
    saved = read()

    path = str(tmp_path / "step_2.pkl")
    assert trainer._save_checkpoint() == path
    for name, param in params.items():
        ttml.autograd.assign_numpy(param, np.zeros_like(saved[name]))
    trainer.step = 0
    assert trainer.load_checkpoint(path) == 2
    assert trainer.step == 2

    for name, array in read().items():
        np.testing.assert_array_equal(array, saved[name])


@pytest.mark.requires_device
def test_checkpoint_round_trip_tensor_parallel(monkeypatch, tmp_path, tp_mesh):
    """The default saver and loader restore every device's slice of a tensor-parallel block."""
    from ttml.trainers import SFTConfig, SFTTrainer

    monkeypatch.undo()  # this test builds real modules, so drop the device-free Tensor stub

    def trainer_for(model):
        trainer = object.__new__(SFTTrainer)
        trainer.config = SFTConfig(checkpoint_dir=str(tmp_path))
        trainer._checkpoint_saver = None
        trainer._checkpoint_loader = None
        trainer.model = model
        trainer.step = 0
        return trainer

    def read(params):
        return {name: device_slices(p.get_value(ttml.autograd.PreferredPrecision.NATIVE)) for name, p in params.items()}

    model, params, _ = fresh_tp(64)
    saver = trainer_for(model)
    saver.step = 2
    saver._save_checkpoint()
    saved = read(params)

    restored_model, restored_params, _ = fresh_tp(64)
    before = read(restored_params)
    assert any(
        not np.array_equal(a, b) for name in saved for a, b in zip(saved[name], before[name])
    ), "the fresh block already equals the saved one"

    assert trainer_for(restored_model).load_checkpoint(str(tmp_path / "step_2.pkl")) == 2

    for name, slices in read(restored_params).items():
        for device, (got, expected) in enumerate(zip(slices, saved[name], strict=True)):
            np.testing.assert_array_equal(got, expected, err_msg=f"{name} on device {device}")
