# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""``ttml.trainers.DcpCheckpointing``: SFTTrainer runs saved and resumed with ``ttml.distributed_checkpointing``.

The device-free tests pin configuration validation, stateless-loader detection (including ``TTMLDataloader`` subclasses
inheriting the base no-ops) and warnings, collective pre-load header validation (step + caller identity), ``latest()`` /
prefix / path validation, and ``SFTTrainer._save_checkpoint`` return/default behavior. The device tests verify that a
run interrupted after a save and resumed into a freshly built model ends where the uninterrupted run ends, bit for bit
(with warmup, gradient accumulation, dropout RNG, and epoch-boundary wrapping), and that a run saved with tensor
parallel over two devices resumes on one, its state resharded.
"""

from __future__ import annotations

import logging
from enum import IntEnum
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import ttml
import ttml.distributed_checkpointing as dcp
from ttml.common.utils import tt_metal_version
from ttml.datasets import InMemoryDataloader, TTMLDataloader, causal_lm_collate_fn
from ttml.distributed_checkpointing import _index, _load
from ttml.models.llama import Llama, LlamaConfig
from ttml.modules import LoraConfig, LoraModel
from ttml.parallel import TPStrategy
from ttml.trainers import DcpCheckpointing, SFTConfig, SFTTrainer, TrainerCallback
from ttml.trainers.dcp_checkpointing import _stateful

VOCAB = 64
SEQ = 32
BATCH = 2
STEPS = 4


class _RecordSaves(TrainerCallback):
    def __init__(self, out: list[str]) -> None:
        self._out = out

    def on_save(self, trainer, step, path):
        self._out.append(path)


class _StatelessTTMLDataloader(TTMLDataloader):
    def __iter__(self):
        return iter(())

    def __len__(self):
        return 0


class _HalfStatefulTTMLDataloader(_StatelessTTMLDataloader):
    def get_state_dict(self) -> dict:
        return {"pos": 1}


class _CustomPathLike:
    def __init__(self, path: str) -> None:
        self._path = path

    def __fspath__(self) -> str:
        return self._path

    def __str__(self) -> str:
        return "<opaque-pathlike>"


# ── Device-free unit tests ──


def test_dcp_checkpointing_validates_config_and_copies_header(expect_error):
    class _Mode(IntEnum):
        FAST = 2

    raw = {"run": "a", "nested": {"k": _Mode.FAST, "mesh": (1, 2), "lr": np.float64(0.5)}}
    io = DcpCheckpointing(header=raw, trainable_only=True, overwrite=False)
    raw["run"] = "mutated"
    raw["nested"]["k"] = 999
    assert io.header == {"run": "a", "nested": {"k": 2, "mesh": [1, 2], "lr": 0.5}}
    assert type(io.header["nested"]["k"]) is int and type(io.header["nested"]["lr"]) is float
    assert io.overwrite is False

    with expect_error(TypeError, "mapping"):
        DcpCheckpointing(header=["bad"])  # type: ignore[arg-type]
    with expect_error(TypeError, "keys must be str"):
        DcpCheckpointing(header={1: "a"})  # type: ignore[dict-item]
    with expect_error(TypeError, "JSON-encodable"):
        DcpCheckpointing(header={"bad": object()})
    with expect_error(ValueError, "non-finite float"):
        DcpCheckpointing(header={"bad": float("nan")})
    with expect_error(TypeError, "trainable_only must be a bool"):
        DcpCheckpointing(trainable_only=1)  # type: ignore[arg-type]
    with expect_error(TypeError, "overwrite must be a bool"):
        DcpCheckpointing(overwrite=1)  # type: ignore[arg-type]


def test_latest_skips_incomplete_and_validates_path(tmp_path, expect_error):
    def _make_complete(name: str) -> Path:
        p = tmp_path / name
        p.mkdir()
        (p / "index.json").write_text("{}", encoding="utf-8")
        return p

    _make_complete(dcp.step_dir_name(2, "run"))
    _make_complete(dcp.step_dir_name(4, "run"))
    _make_complete(dcp.step_dir_name(1, "other"))
    _make_complete(dcp.step_dir_name(3, ""))
    (tmp_path / dcp.step_dir_name(9, "run")).mkdir()  # incomplete (no index.json)

    assert DcpCheckpointing.latest(tmp_path, "run") == str(tmp_path / dcp.step_dir_name(4, "run"))
    assert DcpCheckpointing.latest(tmp_path, "other") == str(tmp_path / dcp.step_dir_name(1, "other"))
    assert DcpCheckpointing.latest(tmp_path, None) == str(tmp_path / dcp.step_dir_name(3, ""))
    assert DcpCheckpointing.latest(tmp_path / "missing") is None

    regular_file = tmp_path / "not_a_dir.pkl"
    regular_file.write_text("hi", encoding="utf-8")
    with expect_error(NotADirectoryError, "Not a directory"):
        DcpCheckpointing.latest(regular_file)
    with expect_error(TypeError, "checkpoint_dir must be str or os.PathLike"):
        DcpCheckpointing.latest(str(tmp_path).encode())  # type: ignore[arg-type]
    with expect_error(TypeError, "prefix must be str"):
        DcpCheckpointing.latest(tmp_path, 123)  # type: ignore[arg-type]
    with expect_error(ValueError, "path separators"):
        DcpCheckpointing.latest(tmp_path, "sub/run")
    for bad_prefix in ("exp.partial-1", "exp.replaced-1"):
        with expect_error(ValueError, "reserved markers"):
            DcpCheckpointing.latest(tmp_path, bad_prefix)
        with expect_error(ValueError, "reserved markers"):
            dcp.step_dir_name(1, bad_prefix)
    with expect_error(ValueError, "path separators"):
        dcp.step_dir_name(1, "../escape")


def test_save_saver_directory_header_precedence_stateless_warning_and_version_fallback(
    tmp_path, monkeypatch, caplog, expect_error
):
    import importlib.metadata

    calls: list[tuple[tuple, dict]] = []

    def _fake_save(*args, **kwargs):
        calls.append((args, kwargs))
        p = Path(args[0])
        p.mkdir(parents=True, exist_ok=True)
        (p / "index.json").write_text("{}", encoding="utf-8")
        return SimpleNamespace(path=str(p))

    monkeypatch.setattr(dcp, "save", _fake_save)

    io = DcpCheckpointing(
        header={"step": 999, "tt_metal_version": "override", "run": "exp"},
        trainable_only=True,
        overwrite=False,
    )
    stateless_ttml = _StatelessTTMLDataloader(dataset=[], collate_fn=lambda x: x, batch_size=1)
    trainer = SimpleNamespace(
        model="m",
        optimizer="opt",
        train_dataloader=stateless_ttml,
        step=2,
        config=SimpleNamespace(checkpoint_dir=str(tmp_path), checkpoint_prefix="run"),
    )
    assert io.directory(trainer) == str(tmp_path / dcp.step_dir_name(2, "run"))

    # Invalid trainer.step, checkpoint_dir, and checkpoint_prefix are rejected cleanly.
    for bad_step in (-1, True, 1.5):
        bad_trainer = SimpleNamespace(**{**trainer.__dict__, "step": bad_step})
        with expect_error(ValueError, "trainer.step"):
            io.directory(bad_trainer)
        with expect_error(dcp.CheckpointError, "trainer.step") as exc:
            io.save(bad_trainer, tmp_path / "bad")
        assert isinstance(exc.value.__cause__, ValueError)

    bad_prefix_trainer = SimpleNamespace(
        **{**trainer.__dict__, "config": SimpleNamespace(checkpoint_dir=str(tmp_path), checkpoint_prefix="sub/run")}
    )
    with expect_error(ValueError, "path separators"):
        io.directory(bad_prefix_trainer)
    with expect_error(dcp.CheckpointError, "path separators") as exc:
        io.saver(bad_prefix_trainer)
    assert isinstance(exc.value.__cause__, ValueError)

    # Authoritative step & tt_metal_version override caller header; stateless TTMLDataloader warns once and becomes None.
    with caplog.at_level(logging.WARNING, logger="ttml.trainers.dcp_checkpointing"):
        out = io.save(trainer, tmp_path / "custom_dir")
        s2 = io.saver(trainer, str(tmp_path / "ignored.pkl"))
    assert out == str(tmp_path / "custom_dir") and Path(s2).is_dir()
    warnings = [r.message for r in caplog.records if "will not record dataloader position" in r.message]
    assert len(warnings) == 1, "stateless dataloader warning should fire once per DcpCheckpointing instance"
    assert calls[0][1]["header"]["step"] == 2
    assert calls[0][1]["header"]["tt_metal_version"] != "override"
    assert calls[0][1]["header"]["run"] == "exp"
    assert calls[0][1]["dataloader"] is None
    assert calls[0][1]["overwrite"] is False and calls[0][1]["trainable_only"] is True

    # _stateful distinguishes real stateful loaders from inherited TTMLDataloader no-ops and half-overrides.
    stateful_loader = InMemoryDataloader(dataset=[], collate_fn=lambda x: x, batch_size=1)
    duck_stateful = SimpleNamespace(get_state_dict=lambda: {}, set_state_dict=lambda _s: None)
    non_callable_loader = SimpleNamespace(get_state_dict=None, set_state_dict=None)
    half_loader = _HalfStatefulTTMLDataloader(dataset=[], collate_fn=lambda x: x, batch_size=1)
    assert _stateful([1, 2]) is None
    assert _stateful(non_callable_loader) is None
    assert _stateful(stateless_ttml) is None
    assert _stateful(half_loader) is None
    assert _stateful(stateful_loader) is stateful_loader
    assert _stateful(duck_stateful) is duck_stateful

    # tt_metal_version() falls back to "unknown" when ttnn metadata is unavailable.
    monkeypatch.setattr(
        importlib.metadata,
        "version",
        lambda _pkg: (_ for _ in ()).throw(importlib.metadata.PackageNotFoundError("ttnn")),
    )
    assert tt_metal_version() == "unknown"


def test_load_validates_step_and_header_identity_before_mutating_state(tmp_path, monkeypatch, caplog, expect_error):
    stateless_ttml = _StatelessTTMLDataloader(dataset=[], collate_fn=lambda x: x, batch_size=1)
    trainer = SimpleNamespace(model="m", optimizer="opt", train_dataloader=stateless_ttml)
    io = DcpCheckpointing(
        header={
            "model": "llama-1b",
            "mesh": (1, 2),
            "lora": None,
            "use_bias": False,
            "nested": {"flag": True, "layers": 4},
            "step": 999,
            "tt_metal_version": "old",
        },
        trainable_only=True,
    )

    def _write_ckpt(name: str, user_header: dict, train_state: dict | None = None) -> Path:
        ckpt = tmp_path / name
        ckpt.mkdir()
        _index.write_index(
            str(ckpt),
            dcp.Index(checkpoint_id=name, world={"group_size": 1, "ranks": []}, files=[], entries={}, scalars={}),
        )
        _index.write_header(
            str(ckpt),
            {
                "format": _index.FORMAT,
                "version": _index.VERSION,
                "checkpoint_id": name,
                "user": user_header,
                "train_state": {} if train_state is None else train_state,
            },
        )
        return ckpt

    valid_user = {
        "step": 7,
        "tt_metal_version": "new",
        "model": "llama-1b",
        "mesh": [1, 2],
        "lora": None,
        "use_bias": False,
        "nested": {"flag": True, "layers": 4},
    }
    resharded: list[str] = []
    monkeypatch.setattr(_load, "reshard_fsdp_modules", lambda _model: resharded.append("reshard") or [])

    # Missing, non-int, and negative 'step' fail inside dcp.load()'s collective pre-load check before device work.
    with expect_error(dcp.CheckpointError, "missing required 'step'") as exc:
        io.load(trainer, _write_ckpt("no_step", {k: v for k, v in valid_user.items() if k != "step"}))
    assert isinstance(exc.value.__cause__, ValueError) and not resharded

    with expect_error(dcp.CheckpointError, "must be an int") as exc:
        io.load(trainer, _write_ckpt("bool_step", {**valid_user, "step": True}))
    assert isinstance(exc.value.__cause__, ValueError) and not resharded

    with expect_error(dcp.CheckpointError, "non-negative") as exc:
        io.load(trainer, _write_ckpt("neg_step", {**valid_user, "step": -1}))
    assert isinstance(exc.value.__cause__, ValueError) and not resharded

    # Mismatched value, missing None-expected key, nested bool/int conflation, multi-key mismatch, and custom PathLike
    # error formatting all fail collectively before resharding.
    wrong_model_dir = _write_ckpt("wrong_model", {**valid_user, "model": "llama-8b", "use_bias": 0})
    with expect_error(
        dcp.CheckpointError,
        rf"{wrong_model_dir!s}.*model: saved 'llama-8b' != expected 'llama-1b'; use_bias: saved 0 != expected False",
    ) as exc:
        io.load(trainer, _CustomPathLike(str(wrong_model_dir)))
    assert isinstance(exc.value.__cause__, ValueError) and "<opaque-pathlike>" not in str(exc.value) and not resharded

    with expect_error(dcp.CheckpointError, r"lora: missing \(expected None\)") as exc:
        io.load(trainer, _write_ckpt("missing_none_key", {k: v for k, v in valid_user.items() if k != "lora"}))
    assert isinstance(exc.value.__cause__, ValueError) and not resharded

    with expect_error(dcp.CheckpointError, r"nested: saved") as exc:
        io.load(trainer, _write_ckpt("nested_bool_int", {**valid_user, "nested": {"flag": 1, "layers": 4}}))
    assert isinstance(exc.value.__cause__, ValueError) and not resharded

    # Missing/incomplete checkpoint directories still fail through dcp.load()'s collective error handling.
    with expect_error(dcp.IncompleteCheckpointError, "not a complete checkpoint"):
        io.load(trainer, tmp_path / "missing")
    assert not resharded

    # Tuple->list round-trip and ignored step/tt_metal_version pass validate_header; even with a stateless dataloader,
    # load() requests RNG restoration (rng=True), so a checkpoint lacking train_state/rng fails with MissingKeyError.
    with expect_error(dcp.MissingKeyError, "train_state/rng"):
        io.load(trainer, _write_ckpt("valid_header_no_rng", valid_user))
    assert not resharded

    # Verify load()/loader() forward kwargs and warn once when saved dataloader or dataloader_ranks state is skipped.
    load_calls: list[tuple[object, dict]] = []
    fake_train_state: dict = {"dataloader": {"epoch": 1, "position": 2}}

    def _fake_load(directory, **kw):
        load_calls.append((directory, kw))
        kw["validate_header"](valid_user)
        return dcp.LoadResult(str(directory), valid_user, {}, [], [], [], train_state=dict(fake_train_state))

    monkeypatch.setattr(dcp, "load", _fake_load)
    with caplog.at_level(logging.WARNING, logger="ttml.trainers.dcp_checkpointing"):
        assert io.load(trainer, tmp_path / "fake_ckpt") == 7
        assert io.loader(trainer, tmp_path / "fake_ckpt") == 7
    load_warnings = [r.message for r in caplog.records if "holds saved dataloader state" in r.message]
    assert len(load_warnings) == 1
    assert load_calls[0][1]["model"] == "m"
    assert load_calls[0][1]["optimizer"] == "opt"
    assert load_calls[0][1]["dataloader"] is None
    assert load_calls[0][1]["rng"] is True
    assert load_calls[0][1]["trainable_only"] is True

    # Per-rank dataloader_ranks also triggers the once-per-instance stateless-load warning.
    caplog.clear()
    fake_train_state = {"dataloader_ranks": {"0": {"epoch": 1}}}
    io_ranks = DcpCheckpointing(header=io.header, trainable_only=True)
    with caplog.at_level(logging.WARNING, logger="ttml.trainers.dcp_checkpointing"):
        assert io_ranks.load(trainer, tmp_path / "fake_ckpt") == 7
    assert len([r.message for r in caplog.records if "holds saved dataloader state" in r.message]) == 1


def test_sft_save_checkpoint_custom_return_and_default_round_trip(tmp_path, monkeypatch, expect_error):
    class _FakeParam:
        def __init__(self, arr: np.ndarray) -> None:
            self._arr = arr

        def to_numpy(self, _dtype, composer=None) -> np.ndarray:
            return self._arr

        def shape(self) -> list[int]:
            return list(self._arr.shape)

    def _make_stub(saver):
        stub = object.__new__(SFTTrainer)
        stub.config = SFTConfig(checkpoint_dir=str(tmp_path), checkpoint_prefix="run")
        stub.step = 3
        stub._checkpoint_saver = saver
        stub._checkpoint_loader = None
        stub._loss_composer = None
        arr = np.arange(6, dtype=np.float32).reshape(2, 3)
        stub.model = SimpleNamespace(parameters=lambda: {"w": _FakeParam(arr)})
        return stub

    default_path = str(tmp_path / "run_step_3.pkl")
    assert _make_stub(lambda _t, _p: str(tmp_path / "custom"))._save_checkpoint() == str(tmp_path / "custom")
    assert _make_stub(lambda _t, _p: tmp_path / "path_obj")._save_checkpoint() == str(tmp_path / "path_obj")
    assert _make_stub(lambda _t, _p: None)._save_checkpoint() == default_path
    with expect_error(TypeError, "expected str, bytes or os.PathLike"):
        _make_stub(lambda _t, _p: SimpleNamespace(path="not_a_path"))._save_checkpoint()
    with expect_error(TypeError, "checkpoint_saver must return str, os.PathLike\\[str\\], or None"):
        _make_stub(lambda _t, _p: b"/tmp/bytes_path")._save_checkpoint()

    # SFTTrainer.train() forwards the custom saver's returned str/Path (or default path on None) to on_save.
    from ttml.modules import AbstractModuleBase

    class _NoParamsModel(AbstractModuleBase):
        def forward(self, input_ids, attention_mask):
            return None

    class _FakeLoss:
        def to_numpy(self, *_a, **_kw):
            return np.array([1.0], dtype=np.float32)

        def backward(self, _retain):
            pass

    class _FakeOpt(ttml.optimizers.OptimizerBase):
        def __init__(self):
            super().__init__(ttml.NamedParameters())
            self._lr = 1e-3

        def zero_grad(self):
            pass

        def step(self):
            pass

        def get_group_lrs(self):
            return [self._lr]

        def set_group_lrs(self, lrs):
            (self._lr,) = lrs

    monkeypatch.setattr("ttml.trainers.sft_trainer.profiler_marker", lambda *_a, **_kw: None)
    monkeypatch.setattr(ttml, "sync_gradients", lambda _p: None)

    saves: list[str] = []
    returns = [tmp_path / "elsewhere-2", None]

    def _custom_saver(trainer, _path):
        return returns[trainer.step // 2 - 1]

    trainer = SFTTrainer(
        model=_NoParamsModel(),
        train_dataloader=[SimpleNamespace(input_ids=None, labels=None, loss_mask=None)],
        eval_dataloader=None,
        config=SFTConfig(max_steps=4, save_interval=2, checkpoint_dir=str(tmp_path), disable_progress_bar=True),
        optimizer=_FakeOpt(),
        compute_loss_func=lambda _logits, _batch: _FakeLoss(),
        loss_composer=object(),
        checkpoint_saver=_custom_saver,
        callbacks=[_RecordSaves(saves)],
    )
    trainer.train()
    assert saves == [str(tmp_path / "elsewhere-2"), str(tmp_path / "step_4.pkl")]

    # Default saver writes a checkpoint that SFTTrainer.load_checkpoint restores.
    written = _make_stub(None)._save_checkpoint()
    assert written == default_path

    restored: list[tuple[object, np.ndarray]] = []
    monkeypatch.setattr(ttml.autograd, "assign_numpy", lambda param, arr: restored.append((param, arr)))
    target = _FakeParam(np.zeros((2, 3), dtype=np.float32))
    reader = _make_stub(None)
    reader.step = 0
    reader.model = SimpleNamespace(parameters=lambda: {"w": target})
    assert reader.load_checkpoint(written) == 3
    assert reader.step == 3
    assert len(restored) == 1 and restored[0][0] is target
    np.testing.assert_array_equal(restored[0][1], np.arange(6, dtype=np.float32).reshape(2, 3))


# ── Device tests ──


def _dataset(n: int = 24) -> list[dict]:
    rng = np.random.default_rng(0)
    tokens = rng.integers(0, VOCAB, (n, SEQ + 1))
    return [{"input_ids": row[:-1].tolist(), "labels": row[1:].tolist()} for row in tokens]


def _model(
    seed: int,
    lora: bool = False,
    tp_strategy: TPStrategy = TPStrategy.NONE,
    dropout: float = 0.0,
    lora_seed: int | None = None,
):
    ttml.manual_seed(seed)
    np.random.seed(seed if lora_seed is None else lora_seed)  # LoRA's A is drawn from numpy's global generator
    model = Llama(
        LlamaConfig(
            hidden_size=64,
            num_attention_heads=2,
            num_key_value_heads=2,  # one per device under tensor parallel over two
            num_hidden_layers=2,
            intermediate_size=64,
            vocab_size=VOCAB,
            max_position_embeddings=SEQ,
            attention_dropout=dropout,
            mlp_dropout=dropout,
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
    *,
    dataset_size: int = 24,
    gradient_accumulation_steps: int = 1,
    warmup_steps: int = 0,
):
    loader = InMemoryDataloader(
        _dataset(dataset_size), partial(causal_lm_collate_fn, seq_len=SEQ), batch_size=BATCH, shuffle=True, seed=1
    )
    return SFTTrainer(
        model,
        loader,
        None,
        SFTConfig(
            max_steps=max_steps,
            gradient_accumulation_steps=gradient_accumulation_steps,
            warmup_steps=warmup_steps,
            eval_interval=0,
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


@pytest.mark.requires_device
@pytest.mark.parametrize("lora", [False, True], ids=["full", "lora"])
def test_a_resumed_run_ends_where_the_uninterrupted_one_does(tmp_path, lora):
    """Bit-exact resume mid-warmup (warmup_steps=4 -> factors 0.25, 0.50 | 0.75, 1.00), with gradient accumulation
    (GA=2), dropout RNG, and epoch boundaries (3 batches/epoch -> 4 steps consume 8 batches across 3 epochs)."""
    run_kwargs = dict(dataset_size=3 * BATCH, gradient_accumulation_steps=2, warmup_steps=STEPS)
    straight = _model(seed=0, lora=lora, dropout=0.1)
    _trainer(straight, tmp_path / "unused", None, **run_kwargs).train()

    io = DcpCheckpointing(header={"run": "test"}, trainable_only=lora)
    first = _model(seed=0, lora=lora, dropout=0.1)
    _trainer(first, tmp_path / "ckpt", io, save_interval=2, max_steps=2, **run_kwargs).train()

    # A fresh process rebuilds the model with fresh trainable init (and, for LoRA, reloads its frozen base) before resume.
    resumed = _model(seed=1 if not lora else 0, lora=lora, dropout=0.1, lora_seed=1 if lora else None)
    trainer = _trainer(resumed, tmp_path / "ckpt", io, **run_kwargs)
    latest = io.latest(str(tmp_path / "ckpt"))
    assert latest is not None and latest.endswith("step_0000002")
    before_load = _state(resumed)
    assert trainer.load_checkpoint(latest) == 2
    after_load = _state(resumed)
    assert after_load != before_load, "premise: loading the checkpoint must replace the fresh weights"
    trainer.train()
    after_train = _state(resumed)
    assert after_train != after_load, "premise: resumed training steps must update weights"
    assert after_train == _state(straight)


@pytest.mark.requires_device
def test_lora_checkpoints_hold_only_what_trains(tmp_path):
    io = DcpCheckpointing(trainable_only=True)
    model = _model(seed=0, lora=True)
    trainer = _trainer(model, tmp_path, io, save_interval=2, max_steps=2)
    trainer.train()
    keys = set(dcp.read_index(str(tmp_path / "step_0000002")).entries)
    params = {k for k in keys if k.startswith("model/")}
    opt_keys = {k for k in keys if k.startswith("optimizer/")}
    assert params and all(k.endswith(("/lora_A", "/lora_B")) for k in params), sorted(params)
    assert opt_keys and all(
        "/lora_A/" in k or "/lora_B/" in k or k.endswith(("/lora_A", "/lora_B")) for k in opt_keys
    ), sorted(opt_keys)


@pytest.mark.requires_device
def test_the_header_names_the_step_and_the_tt_metal_build(tmp_path):
    saves: list[str] = []
    io = DcpCheckpointing(header={"model_config": {"hidden_size": 64}})
    trainer = _trainer(_model(seed=0), tmp_path, io, save_interval=2, max_steps=2, callbacks=[_RecordSaves(saves)])
    trainer.train()
    expected_dir = str(tmp_path / "step_0000002")
    assert saves == [expected_dir]
    header = dcp.read_header(expected_dir)
    assert header["step"] == 2 and header["model_config"] == {"hidden_size": 64}
    assert header["tt_metal_version"] not in ("", "unknown")


def _optimizer_state(checkpoint: str) -> dict[str, bytes]:
    return {name: a.tobytes() for name, a in dcp.iter_canonical(checkpoint, "optimizer/", role="optimizer_state")}


def _run_with_tensor_parallel(checkpoint_dir, io: DcpCheckpointing) -> tuple[dict[str, bytes], dict]:
    """Two steps with tensor parallel over the open two-device mesh, saved at step 2: the canonical parameters and the
    dataloader's state at the save. Nothing on the device outlives the call, so the mesh can close after it."""
    model = _model(seed=0, tp_strategy=TPStrategy.TENSOR)
    trainer = _trainer(model, checkpoint_dir, io, save_interval=2, max_steps=2)
    trainer.train()
    return _state(model), trainer.train_dataloader.get_state_dict()


def _resume_on_one_device(
    checkpoint_dir, io: DcpCheckpointing, resaved_dir
) -> tuple[int, dict[str, bytes], dict, int, dict[str, bytes], bool]:
    """A fresh model on the open single device resumed from the newest checkpoint: the step it resumed at, its
    canonical parameters and dataloader state right after the load, the step it then trained to, its post-resume
    parameters, and whether every post-resume parameter remained finite. It also saves its state as loaded to
    *resaved_dir*, so the caller can compare the optimizer state it holds."""
    model = _model(seed=1)
    trainer = _trainer(model, checkpoint_dir, io)
    step = trainer.load_checkpoint(io.latest(str(checkpoint_dir)))
    state, position = _state(model), trainer.train_dataloader.get_state_dict()
    io.save(trainer, resaved_dir)
    trainer.train()
    final_arrays = dict(dcp.canonical_parameters(model))
    all_finite = all(bool(np.all(np.isfinite(arr.astype(np.float32)))) for arr in final_arrays.values())
    final_state = {name: arr.tobytes() for name, arr in final_arrays.items()}
    return step, state, position, trainer.step, final_state, all_finite


@pytest.mark.requires_device
@pytest.mark.timeout(1800)
def test_a_run_saved_with_tensor_parallel_resumes_on_one_device(tmp_path, fresh_device_mesh):
    """Saved with tensor parallel over two devices, resumed on one: dcp reshards the parameters and the optimizer state,
    which come back bit for bit with the data position, and the run trains on to its last step."""
    io = DcpCheckpointing()
    ckpt, resaved = tmp_path / "ckpt", tmp_path / "resaved"
    with fresh_device_mesh((1, 2), ("dp", "tp"), what="tensor parallel over two devices"):
        saved, saved_position = _run_with_tensor_parallel(ckpt, io)
    with fresh_device_mesh((1, 1), ("dp", "tp"), what="one device"):
        step, state, position, last, final_state, all_finite = _resume_on_one_device(ckpt, io, resaved)
    assert step == 2 and last == STEPS
    assert saved and state.keys() == saved.keys()
    assert [name for name in saved if state[name] != saved[name]] == [], "parameters that changed in the resharding"
    assert position == saved_position, "the data position"
    step_dir = str(ckpt / dcp.step_dir_name(2))
    optimizer_state = _optimizer_state(step_dir)
    assert optimizer_state, "premise: the checkpoint holds the optimizer state"
    assert _optimizer_state(str(resaved)) == optimizer_state, "the optimizer state, as the resumed model holds it"
    assert dcp.read_index(str(resaved)).scalars == dcp.read_index(step_dir).scalars, "optimizer scalars"
    assert all_finite and final_state != state, "post-resume training updated parameters finitely"
