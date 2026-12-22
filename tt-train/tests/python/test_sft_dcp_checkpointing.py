# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""``ttml.trainers.DcpCheckpointing``: SFTTrainer runs saved and resumed with ``ttml.distributed_checkpointing``.

The device-free tests pin configuration validation, coordinator-only rotation (including split distributed launches),
pre-load header validation, and ``SFTTrainer._save_checkpoint`` return/default behavior. The device tests verify that
a run interrupted after a save and resumed into a freshly built model ends where the uninterrupted run ends, bit for
bit, and that a run saved with tensor parallel over two devices resumes on one, its state resharded.
"""

from __future__ import annotations

import os
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import ttml
import ttml.distributed_checkpointing as dcp
import ttnn
from ttml.datasets import InMemoryDataloader, causal_lm_collate_fn
from ttml.distributed_checkpointing import _index, _load
from ttml.models.llama import Llama, LlamaConfig
from ttml.modules import LoraConfig, LoraModel
from ttml.parallel import TPStrategy
from ttml.trainers import DcpCheckpointing, SFTConfig, SFTTrainer, TrainerCallback
from ttml.trainers.utils import tt_metal_version
from ttml.trainers.utils.dcp_checkpointing import _stateful

VOCAB = 64
SEQ = 32
BATCH = 2
STEPS = 4


class _RecordSaves(TrainerCallback):
    def __init__(self, out: list[str]) -> None:
        self._out = out

    def on_save(self, trainer, step, path):
        self._out.append(path)


@pytest.fixture(autouse=True)
def _reset_graph_after_device_test(request):
    yield
    if request.node.get_closest_marker("requires_device") is not None:
        ttml.autograd.AutoContext.get_instance().reset_graph()


# ── Device-free unit tests ──


def test_dcp_checkpointing_validates_config_and_copies_header(expect_error):
    raw = {"run": "a", "nested": {"k": 1}}
    io = DcpCheckpointing(header=raw, trainable_only=True, keep_last=2)
    raw["run"] = "mutated"
    raw["nested"]["k"] = 999
    assert io.header == {"run": "a", "nested": {"k": 1}}

    with expect_error(TypeError, "mapping"):
        DcpCheckpointing(header=["bad"])  # type: ignore[arg-type]
    with expect_error(TypeError, "bool"):
        DcpCheckpointing(trainable_only=1)  # type: ignore[arg-type]
    with expect_error(TypeError, "positive int"):
        DcpCheckpointing(keep_last=True)  # type: ignore[arg-type]
    with expect_error(TypeError, "positive int"):
        DcpCheckpointing(keep_last=2.5)  # type: ignore[arg-type]
    with expect_error(ValueError, "at least 1"):
        DcpCheckpointing(keep_last=0)
    with expect_error(ValueError, "at least 1"):
        DcpCheckpointing(keep_last=-3)


def test_rotate_uses_active_context_coordinator_and_skips_incomplete_or_other_prefixes(
    tmp_path, monkeypatch, expect_error
):
    def _make_complete(name: str, parent: Path = tmp_path) -> Path:
        p = parent / name
        p.mkdir()
        (p / "index.json").write_text("{}", encoding="utf-8")
        return p

    for step in (1, 2, 3, 4):
        _make_complete(dcp.step_dir_name(step, "run"))
    _make_complete(dcp.step_dir_name(1, "other"))
    (tmp_path / dcp.step_dir_name(9, "run")).mkdir()  # incomplete (no index.json)
    # A symlinked complete checkpoint must not count toward keep_last or get passed to rmtree.
    ext = tmp_path / "external"
    ext.mkdir()
    ext_ckpt = _make_complete("ext_ckpt", parent=ext)
    link_ckpt = tmp_path / dcp.step_dir_name(99, "run")
    link_ckpt.symlink_to(ext_ckpt)

    io = DcpCheckpointing(keep_last=2)

    # Non-coordinator rank in the active distributed context must not delete anything.
    monkeypatch.setattr(ttnn, "distributed_context_is_initialized", lambda: True)
    monkeypatch.setattr(ttnn, "distributed_context_get_rank", lambda: 1)
    io._rotate(str(tmp_path), "run")
    assert len(os.listdir(tmp_path)) == 8

    # Context rank 0 rotates even in a split launch where MPI world rank is nonzero.
    monkeypatch.setattr(ttnn, "distributed_context_get_rank", lambda: 0)
    monkeypatch.setattr(ttnn, "distributed_context_world_rank", lambda: 4)
    io._rotate(str(tmp_path), "run")
    remaining = sorted(os.listdir(tmp_path))
    assert remaining == [
        "external",
        dcp.step_dir_name(1, "other"),
        dcp.step_dir_name(3, "run"),
        dcp.step_dir_name(4, "run"),
        dcp.step_dir_name(9, "run"),
        dcp.step_dir_name(99, "run"),
    ]
    assert link_ckpt.is_symlink() and ext_ckpt.is_dir()

    # Preserves keep= even when higher-step checkpoints already exist (e.g. restarting a run in the same dir).
    just_saved = _make_complete(dcp.step_dir_name(1, "run"))
    io._rotate(str(tmp_path), "run", keep=just_saved)
    assert just_saved.is_dir()

    # latest() returns None for missing dirs, propagates NotADirectoryError for files, and rejects bytes paths.
    assert io.latest(tmp_path / "missing") is None
    assert io.latest(tmp_path, "other") == str(tmp_path / dcp.step_dir_name(1, "other"))
    regular_file = tmp_path / "not_a_dir.pkl"
    regular_file.write_text("hi", encoding="utf-8")
    with expect_error(NotADirectoryError, "Not a directory"):
        io.latest(regular_file)
    with expect_error(TypeError, "checkpoint_dir must be str or os.PathLike"):
        io.latest(str(tmp_path).encode())  # type: ignore[arg-type]


def test_save_saver_loader_directory_header_precedence_and_version_fallback(tmp_path, monkeypatch, expect_error):
    import importlib.metadata

    calls: list[tuple[tuple, dict]] = []

    def _fake_save(*args, **kwargs):
        calls.append((args, kwargs))
        p = Path(args[0])
        p.mkdir(parents=True, exist_ok=True)
        (p / "index.json").write_text("{}", encoding="utf-8")
        return SimpleNamespace(path=str(p))

    monkeypatch.setattr(dcp, "save", _fake_save)
    monkeypatch.setattr(ttnn, "distributed_context_is_initialized", lambda: False)

    io = DcpCheckpointing(
        header={"step": 999, "tt_metal_version": "override", "run": "exp"},
        trainable_only=True,
        keep_last=None,
    )
    trainer = SimpleNamespace(
        model="m",
        optimizer="opt",
        train_dataloader=[1, 2, 3],
        step=2,
        config=SimpleNamespace(checkpoint_dir=str(tmp_path), checkpoint_prefix="run"),
    )
    assert io.directory(trainer) == str(tmp_path / dcp.step_dir_name(2, "run"))

    # Invalid trainer.step values are rejected cleanly.
    for bad_step in (-1, True, 1.5):
        bad_trainer = SimpleNamespace(**{**trainer.__dict__, "step": bad_step})
        with expect_error(ValueError, "trainer.step"):
            io.directory(bad_trainer)
        with expect_error(ValueError, "trainer.step"):
            io.save(bad_trainer, tmp_path / "bad")

    # Authoritative step & tt_metal_version override caller header; non-stateful dataloader becomes None.
    out = io.save(trainer, tmp_path / "custom_dir")
    assert out == str(tmp_path / "custom_dir")
    assert calls[-1][1]["header"]["step"] == 2
    assert calls[-1][1]["header"]["tt_metal_version"] != "override"
    assert calls[-1][1]["header"]["run"] == "exp"
    assert calls[-1][1]["dataloader"] is None
    assert calls[-1][1]["overwrite"] is True and calls[-1][1]["trainable_only"] is True

    # saver() ignores proposed path and keeps all checkpoints when keep_last=None.
    s2 = io.saver(trainer, str(tmp_path / "ignored.pkl"))
    trainer.step = 4
    s4 = io.saver(trainer, str(tmp_path / "ignored2.pkl"))
    assert Path(s2).is_dir() and Path(s4).is_dir()

    # saver() with keep_last=1 never deletes the just-saved lower-step checkpoint when higher-step ckpts exist.
    io_keep = DcpCheckpointing(keep_last=1)
    trainer.step = 1
    s1 = io_keep.saver(trainer)
    assert Path(s1).is_dir() and Path(s4).is_dir() and not Path(s2).exists()

    # save() and load() pass directory straight to dcp (no pre-fspath crash on None, preserving collective check).
    seen_none: list[object] = []
    monkeypatch.setattr(
        dcp, "load", lambda d, **kw: (seen_none.append(d), dcp.LoadResult(str(d), {"step": 5}, {}, [], [], []))[1]
    )
    assert io.loader(trainer, Path(s1)) == 5
    io.load(trainer, None)  # type: ignore[arg-type]
    assert seen_none[-1] is None

    # tt_metal_version() falls back to "unknown" when ttnn metadata is unavailable.
    monkeypatch.setattr(
        importlib.metadata,
        "version",
        lambda _pkg: (_ for _ in ()).throw(importlib.metadata.PackageNotFoundError("ttnn")),
    )
    assert tt_metal_version() == "unknown"


def test_load_validates_step_header_before_mutating_state(tmp_path, monkeypatch, expect_error):
    trainer = SimpleNamespace(model="m", optimizer="opt", train_dataloader=[1, 2, 3])
    io = DcpCheckpointing(trainable_only=True)

    def _write_ckpt(name: str, user_header: dict) -> Path:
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
                "train_state": {},
            },
        )
        return ckpt

    resharded: list[str] = []
    monkeypatch.setattr(_load, "reshard_fsdp_modules", lambda _model: resharded.append("reshard") or [])

    # Missing, non-int, and negative 'step' fail inside dcp.load()'s collective pre-load check before device work.
    with expect_error(dcp.CheckpointError, "missing required 'step'") as exc:
        io.load(trainer, _write_ckpt("no_step", {"run": "no_step"}))
    assert isinstance(exc.value.__cause__, ValueError)
    assert not resharded

    with expect_error(dcp.CheckpointError, "must be an int") as exc:
        io.load(trainer, _write_ckpt("bool_step", {"step": True}))
    assert isinstance(exc.value.__cause__, ValueError)
    assert not resharded

    with expect_error(dcp.CheckpointError, "non-negative") as exc:
        io.load(trainer, _write_ckpt("neg_step", {"step": -1}))
    assert isinstance(exc.value.__cause__, ValueError)
    assert not resharded

    # Missing/incomplete checkpoint directories still fail through dcp.load()'s collective error handling.
    with expect_error(dcp.IncompleteCheckpointError, "not a complete checkpoint"):
        io.load(trainer, tmp_path / "missing")
    assert not resharded

    # Even with a plain (non-stateful) iterable dataloader, load() explicitly requests RNG restoration (rng=True),
    # so a checkpoint missing train_state/rng fails with MissingKeyError before touching device state.
    with expect_error(dcp.MissingKeyError, "train_state/rng"):
        io.load(trainer, _write_ckpt("valid_step_no_rng", {"step": 7}))
    assert not resharded

    # Happy path forwards rng=True, trainable_only, _stateful(dataloader), and validate_header, returning int step.
    loaded: list[tuple[tuple, dict]] = []

    def _fake_load(*args, **kwargs):
        loaded.append((args, kwargs))
        kwargs["validate_header"]({"step": 7})
        return dcp.LoadResult(str(tmp_path), {"step": 7}, {}, [], [], [])

    monkeypatch.setattr(dcp, "load", _fake_load)
    assert io.load(trainer, tmp_path) == 7
    assert loaded[0][1]["dataloader"] is None
    assert loaded[0][1]["rng"] is True
    assert loaded[0][1]["trainable_only"] is True
    assert callable(loaded[0][1]["validate_header"])

    loaded.clear()
    stateful_loader = SimpleNamespace(get_state_dict=lambda: {}, set_state_dict=lambda _s: None)
    assert _stateful([1, 2]) is None and _stateful(stateful_loader) is stateful_loader
    trainer_stateful = SimpleNamespace(model="m", optimizer="opt", train_dataloader=stateful_loader)
    assert io.load(trainer_stateful, tmp_path) == 7
    assert loaded[0][1]["dataloader"] is stateful_loader
    assert loaded[0][1]["rng"] is True
    assert loaded[0][1]["trainable_only"] is True


def test_sft_save_checkpoint_custom_return_and_default_round_trip(tmp_path, monkeypatch):
    class _BytesPath:
        def __fspath__(self) -> bytes:
            return b"/tmp/bytes_path"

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
    assert _make_stub(lambda _t, _p: _BytesPath())._save_checkpoint() == default_path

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
    model, checkpoint_dir, io: DcpCheckpointing | None, save_interval: int = 0, callbacks=None, max_steps: int = STEPS
):
    loader = InMemoryDataloader(
        _dataset(), partial(causal_lm_collate_fn, seq_len=SEQ), batch_size=BATCH, shuffle=True, seed=1
    )
    return SFTTrainer(
        model,
        loader,
        None,
        SFTConfig(
            max_steps=max_steps,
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
    io = DcpCheckpointing(header={"model_config": {"hidden_size": 64}})
    trainer = _trainer(_model(seed=0), tmp_path, io, save_interval=2, max_steps=2)
    trainer.train()
    header = dcp.read_header(str(tmp_path / "step_0000002"))
    assert header["step"] == 2 and header["model_config"] == {"hidden_size": 64}
    assert header["tt_metal_version"] not in ("", "unknown")


@pytest.mark.requires_device
def test_keep_last_rotates_and_a_save_cut_short_is_skipped(tmp_path):
    saves: list[str] = []
    io = DcpCheckpointing(keep_last=2)
    _trainer(_model(seed=0), tmp_path, io, save_interval=1, callbacks=[_RecordSaves(saves)]).train()
    assert sorted(os.listdir(tmp_path)) == ["step_0000003", "step_0000004"]
    assert saves == [str(tmp_path / dcp.step_dir_name(step)) for step in range(1, STEPS + 1)], "on_save gets the dir"
    (tmp_path / "step_0000009").mkdir()  # a save that died before writing its index
    assert io.latest(str(tmp_path)).endswith("step_0000004")


@pytest.mark.requires_device
def test_on_save_reports_the_path_a_saver_returns(tmp_path):
    """A saver that writes somewhere else returns where, as a ``str`` or a ``pathlib.Path``; ``on_save`` gets a str."""
    saves: list[str] = []

    def saver(trainer, path):
        return tmp_path / f"elsewhere-{trainer.step}"

    _trainer(
        _model(seed=0),
        tmp_path,
        SimpleNamespace(saver=saver, loader=None),
        save_interval=2,
        callbacks=[_RecordSaves(saves)],
    ).train()
    assert saves == [str(tmp_path / "elsewhere-2"), str(tmp_path / "elsewhere-4")]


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
        step, state, position, last = _resume_on_one_device(ckpt, io, resaved)
    assert step == 2 and last == STEPS
    assert saved and state.keys() == saved.keys()
    assert [name for name in saved if state[name] != saved[name]] == [], "parameters that changed in the resharding"
    assert position == saved_position, "the data position"
    optimizer_state = _optimizer_state(str(ckpt / dcp.step_dir_name(2)))
    assert optimizer_state, "premise: the checkpoint holds the optimizer state"
    assert _optimizer_state(str(resaved)) == optimizer_state, "the optimizer state, as the resumed model holds it"
