# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""``ttml.jobs.TrainingJob`` with the SFT strategy, on small Llama checkpoints ``transformers`` saves.

``TrainingJob`` holds no loop: a short run through it must equal the same run built by hand with ``SFTTrainer``.
Around the loop it owns the checks before a device opens, the plug-ins, the error hooks, validation at the ends of
the run, the checkpoints and resuming from them, and cleanup.
"""

from __future__ import annotations

import importlib
import json
import logging
import math
import shutil
import subprocess
import sys
import uuid
from functools import partial
from importlib import metadata
from types import SimpleNamespace

import numpy as np
import pytest

import ttml
import ttml.distributed_checkpointing as dcp
import ttnn
from ttml.jobs import (
    InMemoryProvider,
    JobCallback,
    PluginError,
    RunSettings,
    TrainingJob,
    load_plugins,
    read_config,
    register_model_provider,
    registered_components,
)
from ttml.jobs.config import lr_lambda, run_length
from ttml.trainers import TrainerCallback

SEQ = 32


@pytest.fixture(scope="module", autouse=True)
def _no_open_device(release_metal_env):
    """``TrainingJob`` opens and closes its own device: start and end the module with none open."""
    release_metal_env()
    yield
    release_metal_env()


@pytest.fixture(autouse=True)
def _isolate_plugin_env(monkeypatch):
    """Ambient $TTML_JOBS_PLUGINS must never pollute unit tests."""
    monkeypatch.delenv("TTML_JOBS_PLUGINS", raising=False)


@pytest.fixture(scope="module")
def hf_dir(tmp_path_factory):
    from llama_safetensors_helpers import hf_llama

    directory = tmp_path_factory.mktemp("llama")
    hf_llama(directory, tied=False)
    return directory


@pytest.fixture(scope="module")
def tied_hf_dir(tmp_path_factory):
    from llama_safetensors_helpers import hf_llama

    directory = tmp_path_factory.mktemp("llama_tied")
    hf_llama(directory, tied=True)
    return directory


@pytest.fixture(scope="module")
def qwen3_hf_dir(tmp_path_factory):
    from hf_io_test_helpers import hf_qwen3

    directory = tmp_path_factory.mktemp("qwen3")
    hf_qwen3(directory, tied=True)
    return directory


@pytest.fixture
def registries():
    """Every registry as the test found it, afterwards: what a test registers doesn't outlive it."""
    model = importlib.import_module("ttml.jobs.model")
    data = importlib.import_module("ttml.jobs.data")
    sft = importlib.import_module("ttml.jobs.strategies.sft")
    plugins = importlib.import_module("ttml.jobs.plugins")
    strategy = importlib.import_module("ttml.jobs.strategies")
    saved = [
        (model._MODEL_PROVIDERS._factories, dict(model._MODEL_PROVIDERS._factories)),
        (data._DATASET_PROVIDERS._factories, dict(data._DATASET_PROVIDERS._factories)),
        (sft._LOSSES._factories, dict(sft._LOSSES._factories)),
        (strategy._STRATEGIES, dict(strategy._STRATEGIES)),
        (strategy._BY_CONFIG_KEY, dict(strategy._BY_CONFIG_KEY)),
        (plugins._loaded, dict(plugins._loaded)),
        (ttml.optimizers._py_optimizer_registry, dict(ttml.optimizers._py_optimizer_registry)),
    ]
    yield
    for registry, before in saved:
        registry.clear()
        registry.update(before)


@pytest.fixture
def plugin(tmp_path, monkeypatch, registries):
    """``plugin(source)``: the name of a new module holding *source*, importable from ``sys.path`` (as a bring-up's
    repository would be)."""
    directory = tmp_path / "plugins"
    directory.mkdir()
    monkeypatch.syspath_prepend(str(directory))
    names = []

    def write(source: str) -> str:
        name = f"bringup_{uuid.uuid4().hex[:8]}"
        (directory / f"{name}.py").write_text(source)
        names.append(name)
        return name

    yield write
    for name in names:
        sys.modules.pop(name, None)


def _examples(n: int, seed: int, vocab: int = 128) -> list[dict]:
    """Prompt/response examples of different lengths, up to SEQ: every batch is padded to SEQ."""
    rng = np.random.default_rng(seed)
    examples = []
    for i in range(n):
        length = SEQ - 3 * (i % 4)
        ids = rng.integers(1, vocab, length + 1).tolist()
        prompt = 8
        labels = [-100] * (prompt - 1) + ids[prompt:]
        examples.append({"input_ids": ids[:-1], "labels": labels[:length]})
    return examples


def _provider(vocab: int = 128) -> InMemoryProvider:
    return InMemoryProvider(_examples(8, seed=0, vocab=vocab), _examples(3, seed=1, vocab=vocab))


SFT_KEYS = ("eval_on_start", "eval_on_end")


def _config(model_source="org/dummy", out=None, lora=True, fmt=None, **keys) -> dict:
    """A small run in train.py's YAML layout; with *out*, checkpoints every 2 steps in *fmt* (by default the adapter of
    a LoRA run, the model of a full fine-tune). *keys* set ``training_config`` keys (``max_steps=2``), or
    ``sft_config``'s ``eval_on_start`` and ``eval_on_end``."""
    sft = {"data": {"provider": "in_memory"}}
    if lora:
        sft["lora"] = {"r": 4, "alpha": 8, "target_modules": ["q_proj", "v_proj"]}
    training = {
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


def _sft(config) -> dict:
    return config["training_config"]["sft_config"]


def _run_settings(**fields) -> RunSettings:
    defaults = dict(
        max_steps=None,
        num_epochs=None,
        gradient_accumulation_steps=1,
        max_grad_norm=0.0,
        seed=0,
        eval_interval=0,
        eval_on_start=True,
        eval_on_end=True,
        scheduler_type="identity",
        warmup_steps=None,
        warmup_ratio=0.1,
        min_lr_ratio=0.01,
        lr_schedule_steps=0,
    )
    return RunSettings(**{**defaults, **fields})


class Record(JobCallback):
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


def _run(job: TrainingJob, config) -> None:
    try:
        job.setup(config)
        job.train()
    finally:
        job.cleanup()


def _refused_before_a_device_opens(config, error, message, expect_error, dataset=None) -> Record:
    """Set *config* up and expect *error*, reported to ``on_setup_error``, with no device opened."""
    record = Record()
    job = TrainingJob([record], dataset=dataset or _provider())
    try:
        with expect_error(error, message):
            job.setup(config)
        assert record.events == [("setup_error", error.__name__)] and not job._mesh_open
    finally:
        job.cleanup()
    return record


# ── Device-free: the config, and a setup that fails before a device opens ──


def test_the_config_is_checked_field_by_field(expect_error):
    with expect_error(ValueError, "set training_config.max_steps or training_config.num_epochs"):
        read_config(_config(max_steps=0))
    config = _config()
    config["transformer_config"]["max_sequence_length"] = 50
    with expect_error(ValueError, r"transformer_config.max_sequence_length \(50\) must be a multiple of 32"):
        read_config(config)
    config = _config()
    _sft(config)["learning_rate"] = 1e-3
    with expect_error(ValueError, "training_config.sft_config.learning_rate: Extra inputs are not permitted"):
        read_config(config)
    with expect_error(ValueError, r"training_config.scheduler_type 'cosine': ttml.jobs runs \['identity'"):
        read_config(_config(scheduler_type="cosine"))
    with expect_error(ValueError, r"transformer_config.runner_type 'fast': it is one of \['default'"):
        read_config({**_config(), "transformer_config": {"runner_type": "fast"}})
    with expect_error(ValueError, "training_config.model_source must name the model"):
        read_config(_config(model_source=None))
    with expect_error(ValueError, "training_config.model_source must name the model"):
        read_config(_config(model_source="   "))
    with expect_error(ValueError, "training_config.optimizer must name its type"):
        read_config(_config(optimizer={"lr": 1e-3}))
    with expect_error(ValueError, "training_config has no strategy block: ttml.jobs runs sft_config"):
        read_config({"training_config": {"max_steps": 2}})
    with expect_error(ValueError, "ttml.jobs doesn't run GRPO yet"):
        read_config({"training_config": {"grpo_config": {}}})

    # Explicit null caps work cleanly (no TrainingConfig int(None) TypeError).
    epochs_only = read_config(_config(max_steps=None, num_epochs=2))
    assert (epochs_only.run.max_steps, epochs_only.run.num_epochs) == (None, 2)
    steps_only = read_config(_config(max_steps=3, num_epochs=None))
    assert (steps_only.run.max_steps, steps_only.run.num_epochs) == (3, None)
    null_save = read_config(_config(out="out", model_save_interval=None))
    assert null_save.checkpoint.every is None

    # Unknown top-level, training_config, and device_config keys, null/non-mapping blocks, and non-bool device flags.
    with expect_error(ValueError, "unknown top-level config key"):
        read_config({**_config(), "device_confg": {"mesh_shape": [1, 2]}})
    with expect_error(ValueError, "unknown training_config key"):
        read_config(_config(eval_interval=10))
    with expect_error(ValueError, "ttml.jobs doesn't run GRPO yet"):
        cfg_both = _config()
        cfg_both["training_config"]["grpo_config"] = {}
        read_config(cfg_both)
    with expect_error(ValueError, "unknown device_config key"):
        read_config({**_config(), "device_config": {"enable_dp": True}})
    with expect_error(ValueError, "device_config.enable_tp must be true or false"):
        read_config({**_config(), "device_config": {"enable_tp": "false"}})
    with expect_error(ValueError, "device_config must be a mapping"):
        read_config({**_config(), "device_config": []})
    with expect_error(ValueError, "transformer_config must be a mapping"):
        read_config({**_config(), "transformer_config": []})
    assert read_config({**_config(), "device_config": None}).device.mesh_shape == [1, 1]
    assert read_config({**_config(), "device_config": {"moe_axis": None}}).device.moe_axis == -1
    # Normalized mesh_shape / device_ids are stored back on DeviceConfig as plain ints.
    norm_dev = read_config(
        {**_config(), "device_config": {"mesh_shape": (1, 2), "enable_ddp": True, "device_ids": (0, 1)}}
    ).device
    assert norm_dev.mesh_shape == [1, 2] and norm_dev.device_ids == [0, 1]


@pytest.mark.parametrize(
    "mutate,message",
    [
        (lambda c: c["training_config"].update(batch_size=True), "training_config.batch_size"),
        (lambda c: c["training_config"].update(batch_size=2.9), "training_config.batch_size"),
        (lambda c: c["training_config"].update(seed=True), "training_config.seed"),
        (
            lambda c: c["training_config"].update(gradient_accumulation_steps=1.5),
            "training_config.gradient_accumulation_steps",
        ),
        (lambda c: c["training_config"].update(eval_every=1.5), "training_config.eval_every"),
        (lambda c: c["training_config"].update(max_steps=float("inf")), "training_config.max_steps"),
        (lambda c: c["training_config"].update(min_lr_ratio=float("nan")), "training_config.min_lr_ratio"),
        (lambda c: c["training_config"].update(warmup_ratio=float("inf")), "training_config.warmup_ratio"),
        (
            lambda c: c["training_config"].update(use_clip_grad_norm=True, clip_grad_norm_max_norm=float("nan")),
            "training_config.clip_grad_norm_max_norm",
        ),
        (lambda c: c["training_config"].update(use_clip_grad_norm="yes"), "use_clip_grad_norm must be true or false"),
        (lambda c: c["transformer_config"].update(model_type="   "), "transformer_config.model_type"),
        (lambda c: _sft(c)["lora"].update(r=True), r"sft_config\.lora\.r"),
        (lambda c: _sft(c)["lora"].update(alpha=float("inf")), r"sft_config\.lora\.alpha"),
        (lambda c: _sft(c)["lora"].update(alpha=True), r"sft_config\.lora\.alpha"),
        (lambda c: _sft(c)["lora"].update(dropout=False), r"sft_config\.lora\.dropout"),
        (lambda c: _sft(c)["lora"].update(use_rslora="yes"), r"sft_config\.lora\.use_rslora"),
        (lambda c: _sft(c)["lora"].update(target_modules=["   "]), r"sft_config\.lora\.target_modules"),
        (lambda c: _sft(c)["checkpoint"].update(keep_last=True), r"sft_config\.checkpoint\.keep_last"),
        (
            lambda c: _sft(c)["checkpoint"].update(base_model_name_or_path="   "),
            r"sft_config\.checkpoint\.base_model_name_or_path",
        ),
        (
            lambda c: _sft(c)["checkpoint"].update(base_model_name_or_path=b"org/model"),
            r"sft_config\.checkpoint\.base_model_name_or_path",
        ),
        (lambda c: c["training_config"].update(checkpoint_dir="   "), "training_config.checkpoint_dir"),
        (lambda c: c["training_config"].update(warmup_ratio=1.5), "training_config.warmup_ratio must be at most 1.0"),
        (lambda c: c["training_config"].update(min_lr_ratio=2.0), "training_config.min_lr_ratio must be at most 1.0"),
        (
            lambda c: c["training_config"].update(use_clip_grad_norm=True, clip_grad_norm_max_norm=0.0),
            "clip_grad_norm_max_norm must be a finite number greater than 0.0",
        ),
        (lambda c: c["training_config"].update(model_config=123), "training_config.model_config must be a file path"),
        (lambda c: c["training_config"].update(model_config=""), "training_config.model_config must be a file path"),
        (lambda c: c.update(multihost_config=True), "multihost_config must be a mapping or file path"),
        (
            lambda c: c["training_config"].update(multihost_config=["h1"]),
            "training_config.multihost_config must be a mapping or file path",
        ),
        (
            lambda c: c.update(device_config={"mesh_shape": [1, 2]}),
            "opens 2 devices with no parallelism enabled",
        ),
        (
            lambda c: c.update(device_config={"mesh_shape": [1, 1], "device_ids": "0"}),
            "device_config.device_ids must be a sequence",
        ),
        (
            lambda c: c.update(device_config={"mesh_shape": [1, 1], "device_ids": [-1]}),
            "device_config.device_ids must be a whole number of at least 0",
        ),
        (
            lambda c: c.update(device_config={"mesh_shape": [1, 2], "enable_ddp": True, "device_ids": [0, 0]}),
            "device_config.device_ids must not contain duplicates",
        ),
        (lambda c: c["training_config"].update(seed=2**32), "training_config.seed must be at most"),
        (
            lambda c: c.update(multihost_config={"enabled": "yes"}),
            "multihost_config.enabled must be true or false",
        ),
        (
            lambda c: c.update(device_config={"mesh_shape": [1, 1], "device_ids": [0, 1]}),
            r"device_config.device_ids has 2 device\(s\), expected 1",
        ),
    ],
    ids=[
        "batch_size_bool",
        "batch_size_float",
        "seed_bool",
        "grad_accum_float",
        "eval_every_float",
        "max_steps_inf",
        "min_lr_ratio_nan",
        "warmup_ratio_inf",
        "clip_grad_norm_nan",
        "clip_grad_norm_str",
        "model_type_blank",
        "lora_r_bool",
        "lora_alpha_inf",
        "lora_alpha_bool",
        "lora_dropout_bool",
        "lora_rslora_str",
        "lora_target_blank",
        "keep_last_bool",
        "base_model_blank",
        "base_model_bytes",
        "checkpoint_dir_blank",
        "warmup_ratio_gt1",
        "min_lr_ratio_gt1",
        "clip_grad_norm_zero",
        "model_config_int",
        "model_config_empty",
        "multihost_bool",
        "multihost_list",
        "mesh_no_parallel",
        "device_ids_str",
        "device_ids_neg",
        "device_ids_dup",
        "seed_gt_u32",
        "multihost_enabled_str",
        "device_ids_count",
    ],
)
def test_strict_config_types_reject_bools_non_finite_and_blank_strings(mutate, message, expect_error):
    config = _config(out="out")
    if "model_config" in message:
        del config["transformer_config"]
    mutate(config)
    with expect_error(ValueError, message):
        read_config(config)


def test_a_key_the_config_leaves_out_means_what_it_means_to_train_py():
    """``TrainingConfig``'s defaults, as every tool that reads the block has them; the run ends at whichever of
    max_steps and num_epochs comes first."""
    config = _config(max_steps=5, num_epochs=1)
    for key in ("seed", "validation_batch_size", "eval_every"):
        del config["training_config"][key]
    del config["transformer_config"]
    settings = read_config(config)
    assert settings.run.seed == 42 and settings.run.eval_interval == 200
    assert settings.data.validation_batch_size == 1, "half of batch_size"
    assert settings.model.max_sequence_length == 128 and settings.model.runner_type is None
    assert (settings.run.max_steps, settings.run.num_epochs) == (5, 1)
    assert settings.checkpoint is None and settings.precision is None
    clipped = read_config(_config(use_clip_grad_norm=True, clip_grad_norm_max_norm=0.5))
    assert clipped.run.max_grad_norm == 0.5 and settings.run.max_grad_norm == 0.0


def test_the_model_file_gives_the_transformer_config(tmp_path, expect_error):
    """``training_config.model_config`` names a file of it, as in GRPO; its sizes are the checkpoint's to give."""
    (tmp_path / "model.yaml").write_text(
        "transformer_config:\n  model_type: llama\n  runner_type: memory_efficient\n  max_sequence_length: 64\n"
        "  embedding_placement: vocab\n  num_blocks: 99\n"
    )
    config = _config(model_config=str(tmp_path / "model.yaml"))
    del config["transformer_config"]
    model = read_config(config).model
    assert (model.model_type, model.runner_type, model.max_sequence_length, model.embedding_placement) == (
        "llama",
        "memory_efficient",
        64,
        "vocab_parallel",
    )
    with expect_error(ValueError, "set transformer_config or training_config.model_config, not both"):
        read_config(_config(model_config=str(tmp_path / "model.yaml")))


def test_the_checkpoint_format_is_named_and_suits_the_run(expect_error):
    for lora, fmt in [(True, "peft"), (True, "tt"), (False, "hf"), (False, "tt")]:
        checkpoint = read_config(_config(out="out", lora=lora, fmt=fmt)).checkpoint
        assert (checkpoint.format, checkpoint.output_dir, checkpoint.every) == (fmt, "out", 2)
    with expect_error(ValueError, "'peft' writes a LoRA adapter, so it needs training_config.sft_config.lora"):
        read_config(_config(out="out", lora=False, fmt="peft"))
    with expect_error(ValueError, "adapters are not merged"):
        read_config(_config(out="out", lora=True, fmt="hf"))
    unnamed = _config(out="out")
    del _sft(unnamed)["checkpoint"]["format"]
    with expect_error(ValueError, "training_config.sft_config.checkpoint.format: Field required"):
        read_config(unnamed)
    with expect_error(ValueError, "'peft', 'hf' or 'tt'"):
        read_config(_config(out="out", fmt="auto"))


def test_the_run_length_counts_epochs_as_train_py_does():
    """Epochs of batches at gradient_accumulation_steps a step, rounded up once over the run; the run ends at
    whichever of max_steps and num_epochs comes first."""
    assert run_length(_run_settings(max_steps=7), batches_per_epoch=5) == 7
    assert run_length(_run_settings(num_epochs=2), batches_per_epoch=5) == 10
    assert run_length(_run_settings(num_epochs=2, gradient_accumulation_steps=2), batches_per_epoch=5) == 5
    assert run_length(_run_settings(num_epochs=1, gradient_accumulation_steps=4), batches_per_epoch=5) == 2
    assert run_length(_run_settings(max_steps=7, num_epochs=1), batches_per_epoch=5) == 5
    assert run_length(_run_settings(max_steps=3, num_epochs=1), batches_per_epoch=5) == 3


@pytest.mark.parametrize(
    "keys",
    [
        {},
        {"scheduler_type": "warmup_linear"},
        {"scheduler_type": "warmup_linear", "warmup_steps": 2, "min_lr_ratio": 0.0},
        {"scheduler_type": "warmup_linear", "warmup_ratio": 0.25, "lr_schedule_steps": 12},
    ],
    ids=["identity", "warmup_linear", "warmup_steps", "warmup_ratio_longer_curve"],
)
def test_the_learning_rate_follows_train_pys_schedule(keys):
    train_py = pytest.importorskip("test_train_helpers")  # it imports examples/train/train.py
    total = 8
    ours = lr_lambda(read_config(_config(**keys)).run, total)
    theirs = train_py.build_lr_lambda(
        train_py.TrainingConfig({"training_config": keys}), keys.get("lr_schedule_steps", total)
    )
    assert [ours(step) for step in range(total)] == pytest.approx([theirs(step) for step in range(total)])


def test_a_missing_model_is_refused_before_a_device_opens(expect_error):
    config = _config(model_source="/does/not/exist")
    _refused_before_a_device_opens(config, FileNotFoundError, "is not a directory", expect_error)


def test_resolve_hf_dir_expands_tilde_local_directory(tmp_path, monkeypatch, expect_error):
    from ttml.jobs.model import resolve_hf_dir

    model_dir = tmp_path / "local_model"
    model_dir.mkdir()
    local_file = tmp_path / "config.json"
    local_file.write_text("{}\n")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    assert resolve_hf_dir("~/local_model") == str(model_dir)
    assert resolve_hf_dir("  ~/local_model  ") == str(model_dir)
    with expect_error(ValueError, "is a local directory"):
        resolve_hf_dir("~/local_model", revision="main")
    with expect_error(FileNotFoundError, "is not a directory"):
        resolve_hf_dir("config.json")


def test_a_revision_of_a_local_directory_is_refused(hf_dir, expect_error):
    config = _config(hf_dir)
    _sft(config)["model"] = {"revision": "main"}
    _refused_before_a_device_opens(config, ValueError, "is a local directory", expect_error)


def test_an_unknown_data_provider_is_refused_before_a_device_opens(hf_dir, expect_error):
    job = TrainingJob()
    try:
        with expect_error(ValueError, "no dataset provider named 'in_memory'"):
            job.setup(_config(hf_dir))
        assert not job._mesh_open
    finally:
        job.cleanup()


@pytest.mark.parametrize(
    "change,message",
    [
        (lambda c: _sft(c).update(model={"provider": "store"}), "no model provider named 'store'"),
        (
            lambda c: c["training_config"].update(optimizer={"type": "Lion"}),
            "training_config.optimizer.type 'Lion' is not an optimizer ttml has",
        ),
        (lambda c: _sft(c).update(loss={"type": "focal"}), "no loss named 'focal'"),
        (lambda c: c["transformer_config"].update(model_type="mamba"), "model_type 'mamba' is not supported"),
    ],
    ids=["model provider", "optimizer", "loss", "model type"],
)
def test_an_unknown_component_is_refused_before_a_device_opens(hf_dir, change, message, expect_error):
    config = _config(hf_dir)
    change(config)
    _refused_before_a_device_opens(config, ValueError, message, expect_error)


def test_cheap_checks_fail_before_model_provider_runs(monkeypatch, expect_error):
    """Typos in optimizer/loss/provider/DP batch fail before build_model_provider touches disk or downloads weights."""
    sft_mod = importlib.import_module("ttml.jobs.strategies.sft")
    called = []
    monkeypatch.setattr(sft_mod, "build_model_provider", lambda *a, **kw: called.append(a))

    for bad, msg in [
        (_config(optimizer={"type": "Lion"}), "not an optimizer ttml has"),
        (
            {
                **_config(),
                "device_config": {"mesh_shape": [1, 2], "enable_ddp": True},
                "training_config": {**_config()["training_config"], "batch_size": 3},
            },
            "must divide by the 2 data-parallel devices",
        ),
    ]:
        _refused_before_a_device_opens(bad, ValueError, msg, expect_error)
    assert called == []


def test_a_tensor_parallel_split_the_model_cannot_take_is_refused_before_a_device_opens(hf_dir, expect_error):
    config = {**_config(hf_dir), "device_config": {"mesh_shape": [1, 4], "enable_tp": True}}  # 2 key/value heads
    _refused_before_a_device_opens(config, ValueError, "key/value heads must be divisible by TP size", expect_error)


def test_tied_llama_defaults_to_vocab_parallel_under_tp(tied_hf_dir, expect_error):
    """Tied-embedding Llama (like Llama-3.2-1B) runs on TP out of the box, while explicit replicated is refused."""
    from ttml.jobs.device import plan_mesh
    from ttml.jobs.model import HfModelProvider

    settings = read_config({**_config(tied_hf_dir), "device_config": {"mesh_shape": [1, 2], "enable_tp": True}})
    provider = HfModelProvider(settings.model, plan_mesh(settings.device))
    assert provider.overrides["embedding_placement"] == ttml.models.EmbeddingPlacement.VocabParallel

    explicit_replicated = {
        **_config(tied_hf_dir),
        "transformer_config": {"max_sequence_length": SEQ, "embedding_placement": "replicated"},
        "device_config": {"mesh_shape": [1, 2], "enable_tp": True},
    }
    _refused_before_a_device_opens(explicit_replicated, ValueError, "VocabParallel", expect_error)

    # embedding_placement is rejected cleanly for non-Llama models and for sharded placement without TP.
    sharded_no_tp = {
        **_config(tied_hf_dir),
        "transformer_config": {"max_sequence_length": SEQ, "embedding_placement": "vocab_parallel"},
    }
    _refused_before_a_device_opens(sharded_no_tp, ValueError, "requires device_config.enable_tp: true", expect_error)
    qwen_placement = {
        **_config(tied_hf_dir),
        "transformer_config": {"max_sequence_length": SEQ, "model_type": "qwen3", "embedding_placement": "replicated"},
    }
    _refused_before_a_device_opens(qwen_placement, ValueError, "only supported for 'llama' models", expect_error)


@pytest.mark.parametrize(
    "patch,message",
    [
        (
            lambda c: c.update(device_config={"mesh_shape": [1, 2], "enable_fsdp": True}),
            "LoRA under FSDP isn't supported yet",
        ),
        (
            lambda c: c.update(device_config={"mesh_shape": [1, 2], "enable_cp": True}),
            "doesn't run device_config.enable_cp yet",
        ),
        (
            lambda c: c.update(device_config={"mesh_shape": [1, 2], "enable_tp": True, "enable_sp": True}),
            "doesn't run device_config.enable_sp yet",
        ),
        (
            lambda c: c.update(device_config={"mesh_shape": [1, 2], "moe_axis": 0}),
            "doesn't run device_config.moe_axis yet",
        ),
        (lambda c: c.update(multihost_config={"enabled": True}), "doesn't run multihost_config yet"),
        (lambda c: c["training_config"].update(multihost_config={"enabled": True}), "doesn't run multihost_config yet"),
        (
            lambda c: c.update(device_config={"mesh_shape": [2]}),
            r"device_config.mesh_shape must be two sizes, got \[2\]",
        ),
    ],
    ids=[
        "lora under fsdp",
        "context parallel",
        "sequence parallel",
        "moe_axis",
        "multihost_top",
        "multihost_nested",
        "mesh shape",
    ],
)
def test_parallelism_ttml_jobs_does_not_run_is_refused_before_a_device_opens(hf_dir, patch, message, expect_error):
    config = _config(hf_dir)
    patch(config)
    _refused_before_a_device_opens(config, ValueError, message, expect_error)


def test_active_multi_rank_world_is_refused_before_a_device_opens(monkeypatch, expect_error):
    # Initialized multi-rank ttnn distributed context is refused.
    monkeypatch.setattr(ttnn, "distributed_context_is_initialized", lambda: True)
    monkeypatch.setattr(ttnn, "distributed_context_get_size", lambda: 2)
    with expect_error(ValueError, "multi-rank distributed context"):
        read_config(_config())

    # Uninitialized context still detects MPI launch env unless TT_METAL_MPI_INIT=never, and ignores non-ASCII digits.
    monkeypatch.setattr(ttnn, "distributed_context_is_initialized", lambda: False)
    monkeypatch.delenv("TT_METAL_MPI_INIT", raising=False)
    monkeypatch.delenv("PMIX_SIZE", raising=False)
    monkeypatch.setenv("OMPI_COMM_WORLD_SIZE", "²")
    assert read_config(_config()).run.max_steps == 4
    monkeypatch.setenv("OMPI_COMM_WORLD_SIZE", "2")
    with expect_error(ValueError, "multi-rank distributed context"):
        read_config(_config())
    monkeypatch.setenv("TT_METAL_MPI_INIT", "never")
    assert read_config(_config()).run.max_steps == 4


@pytest.mark.parametrize("flag", ["enable_ddp", "enable_fsdp"], ids=["ddp", "fsdp"])
@pytest.mark.parametrize(
    "batches,message",
    [
        ({"batch_size": 3}, r"training_config.batch_size \(3\) must divide by the 2 data-parallel devices"),
        ({"validation_batch_size": 3}, r"training_config.validation_batch_size .* \(3\) must divide by the 2"),
    ],
    ids=["training", "validation"],
)
def test_a_batch_the_data_parallel_devices_cannot_split_is_refused_before_a_device_opens(
    hf_dir, flag, batches, message, expect_error
):
    config = {**_config(hf_dir, lora=(flag == "enable_ddp")), "device_config": {"mesh_shape": [1, 2], flag: True}}
    config["training_config"].update(batches)
    _refused_before_a_device_opens(config, ValueError, message, expect_error)


def _make_stub_strategy(
    name: str,
    config_key: str,
    *,
    events: list[str],
    trainer_factory,
    resume_path: str | None = None,
    weakref_box: list | None = None,
    alive_at_close: list[bool] | None = None,
):
    """Reusable minimal JobStrategy + MeshPlan stub for device-free lifecycle and GC tests."""
    import weakref

    from ttml.jobs import BuiltModel, PreparedRun

    class _StubMesh:
        def open(self):
            events.append("open_mesh")

        def close(self):
            if alive_at_close is not None and weakref_box:
                alive_at_close.append(weakref_box[-1]() is not None)
            events.append("close_mesh")

    class _StubProvider:
        tokenizer = None

        def build(self):
            return BuiltModel(model="stub_model", base="stub_model")

    class _StubStrategy:
        def __init__(self) -> None:
            self.name = name
            self.config_key = config_key

        def read_config(self, yaml_config):
            return SimpleNamespace(strategy=self.name, raw=yaml_config["training_config"][self.config_key])

        def resume_identity(self, config):
            return {"strategy": self.name}

        def prepare(self, config, *, dataset=None):
            events.append("prepare")
            return PreparedRun(
                strategy=self,
                config=config,
                seed=0,
                mesh=_StubMesh(),
                model_provider=_StubProvider(),
                total_steps=3,
                resume_path=resume_path,
            )

        def build_trainer(self, prepared, built, callbacks):
            events.append("build_trainer")
            tr = trainer_factory(prepared, built, callbacks)
            if weakref_box is not None:
                weakref_box.append(weakref.ref(tr))
            return tr

    return _StubStrategy()


def test_lifecycle_guards_mid_setup_cleanup_and_callback_fault_isolation(registries, expect_error):
    """train() requires setup(), runs once; failed resume leaves trainer unset and closes mesh on cleanup();
    callbacks are fault-isolated and mutation-safe."""
    from ttml.jobs import register_strategy

    job = TrainingJob()
    with expect_error(RuntimeError, r"TrainingJob\.setup\(config\) must succeed before train\(\)"):
        job.train()

    class BrokenCb(JobCallback):
        def on_setup_error(self, job, exception):
            raise RuntimeError("broken setup callback must not mask original error")

        def on_train_error(self, trainer, exception):
            raise RuntimeError("broken train callback must not mask original error")

    events: list[str] = []
    trainer_refs: list = []
    alive_at_close: list[bool] = []

    class _FailingResumeTrainer:
        step = 0

        def load_checkpoint(self, path):
            raise RuntimeError("corrupt checkpoint chunk")

    register_strategy(
        _make_stub_strategy(
            "fail_resume",
            "fail_resume_config",
            events=events,
            trainer_factory=lambda *_: _FailingResumeTrainer(),
            resume_path="/fake/ckpt-step-2",
            weakref_box=trainer_refs,
            alive_at_close=alive_at_close,
        )
    )

    record = Record()
    job = TrainingJob([BrokenCb(), TrainerCallback(), record])
    # Unwind through `finally: job.cleanup()` BEFORE catching, matching real caller unwinding.
    with expect_error(RuntimeError, "corrupt checkpoint chunk"):
        try:
            job.setup({"training_config": {"fail_resume_config": {}}})
        finally:
            job.cleanup()
    assert record.events == [("setup_error", "RuntimeError")]
    assert job.trainer is None, "failed load_checkpoint must not expose a half-restored trainer"
    assert alive_at_close == [False], "trainer must be GC'd before mesh.close() runs"
    assert events == ["prepare", "open_mesh", "build_trainer", "close_mesh"]
    with expect_error(RuntimeError, r"TrainingJob\.setup\(config\) must succeed before train\(\)"):
        job.train()

    # Happy-path + consecutive setup() auto-cleanup + on_train_error isolation + train() once-per-setup.
    events.clear()
    fail_next = [False]

    class _RunTrainer:
        step = 0

        def __init__(self, fail: bool) -> None:
            self.fail = fail

        def train(self) -> None:
            if self.fail:
                pinned_local = self
                raise RuntimeError(f"boom in train {type(pinned_local).__name__}")

    reuse_refs: list = []
    reuse_alive: list[bool] = []
    register_strategy(
        _make_stub_strategy(
            "lifecycle_ok",
            "lifecycle_ok_config",
            events=events,
            trainer_factory=lambda *_: _RunTrainer(fail_next[0]),
            weakref_box=reuse_refs,
            alive_at_close=reuse_alive,
        )
    )
    record2 = Record()
    job2 = TrainingJob([BrokenCb(), TrainerCallback(), record2])
    retained_err = None
    try:
        job2.setup({"training_config": {"lifecycle_ok_config": {}}})
        job2.train()
        with expect_error(RuntimeError, r"train\(\) runs once per setup\(\)"):
            job2.train()
        # Consecutive setup() closes the previous mesh first.
        fail_next[0] = True
        job2.setup({"training_config": {"lifecycle_ok_config": {}}})
        assert events.count("close_mesh") == 1
        try:
            job2.train()
        except RuntimeError as err:
            retained_err = err  # retained outside except so sys.exc_info()[1] is None during reuse setup()
        assert ("train_error", "boom in train _RunTrainer") in record2.events
        # Reusing TrainingJob via setup() after a train() failure must still clear _failed_exc before mesh.close().
        fail_next[0] = False
        job2.setup({"training_config": {"lifecycle_ok_config": {}}})
        assert reuse_alive[-1] is False, "setup() auto-cleanup must clear prior _failed_exc frames before mesh.close()"
        assert job2._failed_exc is None
    finally:
        job2.cleanup()
    del retained_err
    assert events.count("close_mesh") == 3

    # JobCallback mutating job.callbacks inside an error hook does not skip remaining callbacks.
    fired: list[str] = []

    class _MutatingCb(JobCallback):
        def on_setup_error(self, job, exc):
            fired.append("first")
            job.callbacks.clear()

    class _SecondCb(JobCallback):
        def on_setup_error(self, job, exc):
            fired.append("second")

    mut_job = TrainingJob([_MutatingCb(), _SecondCb()])
    with expect_error(ValueError, "no strategy block"):
        mut_job.setup({"training_config": {}})
    assert fired == ["first", "second"]


def _write_minimal_dcp_state(state_dir, user_header: dict) -> None:
    """Write a real minimal DCP index.json + header.json on disk (host-only, no mocks)."""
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


def test_checkpoints_rotation_and_find_resume_guards(tmp_path, monkeypatch, expect_error):
    """Device-free checks on Checkpoints: symlink/Unicode safety, keep_last protection, stale state cleanup,
    committed-only latest_state, and real-filesystem DCP header resume validation."""
    from ttml.jobs.checkpoint import Checkpoints, IDENTITY, STATE_DIR, TRAINER_STATE
    from ttml.jobs.strategies.sft import sft_resume_identity

    def make_ckpts(cfg, provider):
        return Checkpoints(
            cfg.checkpoint,
            sft_resume_identity(cfg),
            provider,
            lora=cfg.model.lora,
            revision=cfg.model.revision,
            provider_name=cfg.model.provider,
        )

    fake_provider = SimpleNamespace(base_model="org/base", exports_hf=True)
    base_peft = _config(out=tmp_path, fmt="peft")
    _sft(base_peft)["model"] = {"provider": "hf", "revision": "rev-123"}
    _sft(base_peft)["lora"].update(use_rslora=True, dropout=0.1)
    _sft(base_peft)["checkpoint"]["keep_last"] = 1
    _sft_cfg = read_config(base_peft)

    # Symlinks and non-ASCII digits are ignored by checkpoints().
    (tmp_path / "ckpt-step-²").mkdir()
    (tmp_path / "notes.txt").write_text("ignore")
    real_other = tmp_path / "other"
    real_other.mkdir()
    (tmp_path / "ckpt-step-99").symlink_to(real_other)
    # Stale state/ inside an overwritten step dir must be removed when resume_state=False.
    (tmp_path / "ckpt-step-2" / STATE_DIR).mkdir(parents=True)
    (tmp_path / "ckpt-step-2" / STATE_DIR / "stale.txt").write_text("old")
    # Pre-existing higher-step incomplete AND complete dirs must NOT cause keep_last=1 to delete newly saved ckpt-step-2.
    (tmp_path / "ckpt-step-10").mkdir()
    (tmp_path / "ckpt-step-20").mkdir()
    (tmp_path / "ckpt-step-20" / TRAINER_STATE).write_text("{}\n")
    # Pre-existing lower-step complete dir SHOULD be rotated out.
    (tmp_path / "ckpt-step-1").mkdir()
    (tmp_path / "ckpt-step-1" / TRAINER_STATE).write_text("{}\n")

    exported = {}

    def fake_export_peft(*args, **kwargs):
        out_dir = args[2]
        out_dir.mkdir(parents=True, exist_ok=True)
        exported.update(kwargs)

    peft_mod = importlib.import_module("ttml.formats.peft")
    monkeypatch.setattr(peft_mod, "export_peft", fake_export_peft)

    ckpts = make_ckpts(_sft_cfg, fake_provider)
    ckpts.built = SimpleNamespace(model=object(), base=object(), hf_spec=object(), hf_source_dir=None)
    trainer = SimpleNamespace(step=2, epoch=0, metrics={"train_loss": float("nan")})

    saved_path = ckpts.save(trainer)
    assert saved_path == str(tmp_path / "ckpt-step-2")
    assert (tmp_path / "ckpt-step-2" / TRAINER_STATE).is_file(), "just-saved checkpoint preserved despite ckpt-step-20"
    assert not (tmp_path / "ckpt-step-2" / STATE_DIR).exists(), "stale state/ removed when resume_state=False"
    assert (tmp_path / "ckpt-step-20" / TRAINER_STATE).is_file()
    assert not (tmp_path / "ckpt-step-1").exists(), "older complete checkpoint rotated"
    assert (tmp_path / "ckpt-step-10").exists(), "incomplete higher-step dir untouched"
    assert (tmp_path / "ckpt-step-99").is_symlink(), "symlink never deleted"
    assert exported["revision"] == "rev-123"
    assert exported["use_rslora"] is True and exported["lora_dropout"] == pytest.approx(0.1)
    written = json.loads((tmp_path / "ckpt-step-2" / TRAINER_STATE).read_text())
    assert written["train_loss"] is None and written["metrics"]["train_loss"] is None

    # find_resume: uses real DCP index/header files on disk; skips uncommitted state/ (missing trainer_state.json)
    # and incomplete state/ (missing index.json).
    assert ckpts.find_resume(10) is None  # peft with resume_state=False

    tt_dir = tmp_path / "tt_runs"
    tt_cfg = read_config(_config(out=tt_dir, fmt="tt"))
    tt_ckpts = make_ckpts(tt_cfg, fake_provider)
    # Step 6: DCP state complete, but trainer_state.json missing (e.g. export failed) -> must NOT resume from it.
    _write_minimal_dcp_state(tt_dir / "ckpt-step-6" / STATE_DIR, {"step": 6, IDENTITY: tt_ckpts.identity})
    # Step 4: trainer_state.json present, but DCP state incomplete (no index.json) -> skipped.
    (tt_dir / "ckpt-step-4" / STATE_DIR).mkdir(parents=True)
    (tt_dir / "ckpt-step-4" / TRAINER_STATE).write_text("{}\n")
    # Step 2: both state/ and trainer_state.json present -> selected.
    _write_minimal_dcp_state(tt_dir / "ckpt-step-2" / STATE_DIR, {"step": 2, IDENTITY: tt_ckpts.identity})
    (tt_dir / "ckpt-step-2" / TRAINER_STATE).write_text("{}\n")
    assert tt_ckpts.latest_state() == str(tt_dir / "ckpt-step-2")
    assert tt_ckpts.find_resume(10) == str(tt_dir / "ckpt-step-2")

    # _state_io() caches DcpCheckpointing across calls and bases trainable_only on self.lora.
    io1 = tt_ckpts._state_io(SimpleNamespace())
    io2 = tt_ckpts._state_io(SimpleNamespace())
    assert io1 is io2 and io1.trainable_only is True

    # Missing identity key and malformed step in header fail cleanly pre-device.
    _write_minimal_dcp_state(tt_dir / "ckpt-step-2" / STATE_DIR, {"step": 2})
    with expect_error(ValueError, "no ttml.jobs run saved it"):
        tt_ckpts.find_resume(10)
    for bad_step in (None, True, -1):
        _write_minimal_dcp_state(tt_dir / "ckpt-step-2" / STATE_DIR, {"step": bad_step, IDENTITY: tt_ckpts.identity})
        with expect_error(ValueError, "invalid 'step'"):
            tt_ckpts.find_resume(10)

    # Canonical identity: defaults (amsgrad=False, precision={}) match omitted; grad_accum, SGD momentum, precision,
    # and amsgrad mismatches are refused.
    _write_minimal_dcp_state(tt_dir / "ckpt-step-2" / STATE_DIR, {"step": 2, IDENTITY: tt_ckpts.identity})
    default_eq_raw = _config(out=tt_dir, fmt="tt", optimizer={"type": "AdamW", "lr": 1e-4, "amsgrad": False})
    default_eq_raw["training_config"]["precision"] = {}
    assert make_ckpts(read_config(default_eq_raw), fake_provider).find_resume(10) == str(tt_dir / "ckpt-step-2")

    accum_cfg = read_config(_config(out=tt_dir, fmt="tt", gradient_accumulation_steps=2))
    with expect_error(ValueError, r"training_config\.gradient_accumulation_steps"):
        make_ckpts(accum_cfg, fake_provider).find_resume(10)

    prec_raw = _config(out=tt_dir, fmt="tt")
    prec_raw["training_config"]["precision"] = {"master_dtype": "float32"}
    with expect_error(ValueError, r"training_config\.precision"):
        make_ckpts(read_config(prec_raw), fake_provider).find_resume(10)

    amsgrad_cfg = read_config(_config(out=tt_dir, fmt="tt", optimizer={"type": "AdamW", "lr": 1e-3, "amsgrad": True}))
    with expect_error(ValueError, r"training_config\.optimizer\.amsgrad"):
        make_ckpts(amsgrad_cfg, fake_provider).find_resume(10)

    sgd_plain = make_ckpts(
        read_config(_config(out=tt_dir, fmt="tt", optimizer={"type": "SGD", "lr": 1e-3})), fake_provider
    )
    _write_minimal_dcp_state(tt_dir / "ckpt-step-2" / STATE_DIR, {"step": 2, IDENTITY: sgd_plain.identity})
    sgd_mom = make_ckpts(
        read_config(_config(out=tt_dir, fmt="tt", optimizer={"type": "SGD", "lr": 1e-3, "momentum": 0.9})),
        fake_provider,
    )
    with expect_error(ValueError, r"training_config\.optimizer\.has_momentum"):
        sgd_mom.find_resume(10)


def test_checkpoints_load_reapplies_allowlisted_hparams_and_preserves_progress(tmp_path, monkeypatch):
    """Checkpoints.load re-applies allowlisted mutable scalars (incl. nested sub-optimizers) while preserving
    restored steps, param_groups.0.steps, loss_scale, and moments, and skips set_state_dict on no-op reloads."""
    from ttml.jobs.checkpoint import Checkpoints
    from ttml.jobs.strategies.sft import sft_resume_identity

    tt_cfg = read_config(_config(out=tmp_path, fmt="tt"))
    tt_ckpts = Checkpoints(
        tt_cfg.checkpoint,
        sft_resume_identity(tt_cfg),
        SimpleNamespace(exports_hf=True, base_model="org/model", tokenizer=None),
        lora=tt_cfg.model.lora,
    )

    class FakeOpt:
        def __init__(self, state):
            self.state = json.loads(json.dumps(state))
            self.set_calls = 0

        def get_state_dict(self):
            return json.loads(json.dumps(self.state))

        def set_state_dict(self, d):
            self.set_calls += 1
            self.state = json.loads(json.dumps(d))

    opt = FakeOpt(
        {
            "steps": 0,
            "loss_scale": 1024.0,
            "stochastic_rounding": True,
            "param_groups.0.steps": 0,  # per-group progress counter in custom optimizers must NOT be reset
            "param_groups.0.lr": 1e-4,
            "param_groups.0.initial_lr": 1e-4,
            "param_groups.0.weight_decay": 0.05,
            "param_groups.0.params": "w",
            "exp_avg": {"w": "fresh"},
            "muon": {"steps": 0, "ns_steps": 7, "nesterov": False, "param_groups.0.lr": 2e-2},
        }
    )
    fake_trainer = SimpleNamespace(optimizer=opt, model=SimpleNamespace(parameters=lambda: {}))

    class FakeStateIO:
        def __init__(self, restored):
            self.restored = restored

        def load(self, tr, p):
            tr.optimizer.set_state_dict(self.restored)
            return 2

    restored_state = {
        "steps": 2,
        "loss_scale": 512.0,
        "stochastic_rounding": False,
        "param_groups.0.steps": 2,
        "param_groups.0.lr": 1e-3,
        "param_groups.0.initial_lr": 1e-3,
        "param_groups.0.weight_decay": 0.01,
        "param_groups.0.params": "w",
        "exp_avg": {"w": "restored_moment"},
        "muon": {"steps": 2, "ns_steps": 5, "nesterov": True, "param_groups.0.lr": 1e-2},
    }
    monkeypatch.setattr(tt_ckpts, "_state_io", lambda *_: FakeStateIO(restored_state))
    assert tt_ckpts.load(fake_trainer, str(tmp_path / "ckpt-step-2")) == 2
    assert opt.set_calls == 2
    assert opt.state["steps"] == 2 and opt.state["muon"]["steps"] == 2
    assert opt.state["param_groups.0.steps"] == 2, "per-group progress counter preserved on resume"
    assert opt.state["loss_scale"] == pytest.approx(512.0)
    assert opt.state["exp_avg"] == {"w": "restored_moment"}
    assert opt.state["stochastic_rounding"] is True
    assert opt.state["param_groups.0.lr"] == pytest.approx(1e-4)
    assert opt.state["param_groups.0.initial_lr"] == pytest.approx(1e-4)
    assert opt.state["param_groups.0.weight_decay"] == pytest.approx(0.05)
    assert opt.state["muon"]["ns_steps"] == 7 and opt.state["muon"]["nesterov"] is False
    assert opt.state["muon"]["param_groups.0.lr"] == pytest.approx(2e-2)

    opt_same = FakeOpt(restored_state)
    monkeypatch.setattr(tt_ckpts, "_state_io", lambda *_: FakeStateIO(restored_state))
    assert (
        tt_ckpts.load(SimpleNamespace(optimizer=opt_same, model=fake_trainer.model), str(tmp_path / "ckpt-step-2")) == 2
    )
    assert opt_same.set_calls == 1


def test_provider_registry_and_helper_guards(hf_dir, registries, expect_error):
    from ttml.jobs import register_dataset_provider
    from ttml.jobs._block import Block
    from ttml.jobs._registry import Registry
    from ttml.jobs.checkpoint import Checkpoints
    from ttml.jobs.data import DataSettings, load_examples
    from ttml.jobs.device import plan_mesh
    from ttml.jobs.model import HfModelProvider, ModelSettings
    from ttml.jobs.strategies import get_strategy
    from ttml.jobs.strategies.sft import _pad_token_id, sft_resume_identity

    # InMemoryProvider & load_examples guards.
    with expect_error(TypeError, "sequence of examples"):
        InMemoryProvider({"input_ids": [1, 2], "labels": [2, 3]})  # type: ignore[arg-type]
    with expect_error(TypeError, "sequence of examples or None"):
        InMemoryProvider(_examples(2, seed=0), {"input_ids": [1], "labels": [2]})  # type: ignore[arg-type]
    with expect_error(ValueError, "at least one training example"):
        InMemoryProvider([])
    with expect_error(ValueError, "do not fill one batch"):
        load_examples(
            InMemoryProvider(_examples(2, seed=0)), DataSettings("in_memory", batch_size=4, validation_batch_size=2)
        )

    # Registry guards (including unhashable lookup, non-BaseModel Options, and non-Mapping options).
    reg: Registry = Registry("widget", "cfg.widget")
    with expect_error(ValueError, "non-empty name"):
        reg.register("   ", lambda: None)
    with expect_error(TypeError, "callable factory"):
        reg.register("w", 123)  # type: ignore[arg-type]
    reg.register("w", lambda: None)
    with expect_error(ValueError, "already registered"):
        reg.register("w", lambda: None)
    with expect_error(ValueError, "no widget named"):
        reg.get(["unhashable"])  # type: ignore[arg-type]

    def bad_opt_factory():
        return None

    bad_opt_factory.Options = dict  # type: ignore[attr-defined]
    reg.register("bad_opt", bad_opt_factory)
    with expect_error(TypeError, "expected a pydantic BaseModel subclass"):
        reg.options_schema("bad_opt")
    with expect_error(ValueError, "must be a mapping"):
        reg.validate_options("w", "not-a-mapping", "cfg.options")

    # Provider Options schemas are validated before build_model_provider touches disk/network.
    class _StrictOpts(Block):
        tag: str

    class _OptModelProvider:
        Options = _StrictOpts

        def __init__(self, settings, mesh):
            raise AssertionError("options validation must run before __init__")

    class _OptDataProvider:
        Options = _StrictOpts

        def __init__(self, options, tokenizer, max_len):
            raise AssertionError("options validation must run before __init__")

    register_model_provider("strict_model", _OptModelProvider)
    register_dataset_provider("strict_data", _OptDataProvider)
    bad_m_cfg = _config()
    _sft(bad_m_cfg)["model"] = {"provider": "strict_model", "options": {"wrong": 1}}
    _refused_before_a_device_opens(bad_m_cfg, ValueError, r"model\.options\.wrong: Extra inputs", expect_error)
    bad_d_cfg = _config()
    _sft(bad_d_cfg)["model"] = {"provider": "strict_model", "options": {"tag": "ok"}}
    _sft(bad_d_cfg)["data"] = {"provider": "strict_data", "options": {"wrong": 1}}
    job_no_ds = TrainingJob()
    try:
        with expect_error(ValueError, r"data\.options\.wrong: Extra inputs"):
            job_no_ds.setup(bad_d_cfg)
        assert not job_no_ds._mesh_open
    finally:
        job_no_ds.cleanup()

    # HfModelProvider refuses options; _pad_token_id handles None and uint32 bounds.
    settings = read_config(_config(hf_dir))
    bad_model = ModelSettings("hf", str(hf_dir), SEQ, options={"extra": 1})
    with expect_error(ValueError, "takes no model.options"):
        HfModelProvider(bad_model, plan_mesh(settings.device))
    assert _pad_token_id(SimpleNamespace(pad_token_id=None, eos_token_id=None)) == 0
    assert _pad_token_id(SimpleNamespace()) == 0
    assert _pad_token_id(SimpleNamespace(pad_token_id=None, eos_token_id=7)) == 7
    with expect_error(ValueError, r"must be in \[0,"):
        _pad_token_id(SimpleNamespace(pad_token_id=-1, eos_token_id=None))
    with expect_error(ValueError, r"must be in \[0,"):
        _pad_token_id(SimpleNamespace(pad_token_id=2**32, eos_token_id=None))

    assert set(registered_components()) == {
        "strategies",
        "trainable_models",
        "model_providers",
        "dataset_providers",
        "losses",
        "optimizers",
        "presets",
    }
    assert "cross_entropy" in registered_components()["losses"]
    assert ttml.jobs.register_loss is importlib.import_module("ttml.jobs.strategies.sft").register_loss

    # Built-in cross_entropy validates empty options pre-device with clean "(it takes no fields)" phrasing.
    bad_ce = _config()
    _sft(bad_ce)["loss"] = {"type": "cross_entropy", "options": {"bogus": 1}}
    _refused_before_a_device_opens(
        bad_ce, ValueError, r"loss\.options\.bogus: Extra inputs are not permitted \(it takes no fields\)", expect_error
    )

    # Checkpoints defensive guards: peft needs lora & base_model, hf allows base_model=None, tt rejects blank base_model.
    with expect_error(ValueError, "no strategy named"):
        get_strategy(["unhashable"])

    peft_cfg = read_config(_config(out="out", fmt="peft"))
    no_base_hf = SimpleNamespace(exports_hf=True, base_model=None)
    with expect_error(ValueError, "needs lora settings"):
        Checkpoints(peft_cfg.checkpoint, sft_resume_identity(peft_cfg), no_base_hf, lora=None, provider_name="my_store")
    with expect_error(ValueError, "base_model_name_or_path"):
        Checkpoints(
            peft_cfg.checkpoint,
            sft_resume_identity(peft_cfg),
            no_base_hf,
            lora=peft_cfg.model.lora,
            provider_name="my_store",
        )
    hf_cfg = read_config(_config(out="out", lora=False, fmt="hf"))
    assert Checkpoints(hf_cfg.checkpoint, sft_resume_identity(hf_cfg), no_base_hf).base_model is None
    tt_cfg = read_config(_config(out="out", fmt="tt"))
    with expect_error(ValueError, "non-empty string"):
        Checkpoints(tt_cfg.checkpoint, sft_resume_identity(tt_cfg), SimpleNamespace(exports_hf=False, base_model="   "))
    valid_hf = SimpleNamespace(exports_hf=True, base_model="org/base")
    unbuilt = Checkpoints(peft_cfg.checkpoint, sft_resume_identity(peft_cfg), valid_hf, lora=peft_cfg.model.lora)
    with expect_error(RuntimeError, r"Checkpoints\.built must be set"):
        unbuilt.save(SimpleNamespace(step=1))


def test_custom_strategy_plugs_into_training_job_and_autoloads(registries, plugin, monkeypatch, expect_error):
    """A custom strategy registers cleanly, runs through TrainingJob, and auto-loads via $TTML_JOBS_PLUGINS."""
    from ttml.jobs import register_strategy
    from ttml.jobs.strategies import strategy_config_keys, strategy_names

    events: list[str] = []

    class _CustomTrainer:
        def load_checkpoint(self, path):
            events.append(f"load:{path}")
            return 2

        def train(self):
            events.append("train")

    strat = _make_stub_strategy(
        "custom_sft",
        "custom_sft_config",
        events=events,
        trainer_factory=lambda *_: _CustomTrainer(),
        resume_path="/fake/ckpt-step-2",
    )
    register_strategy(strat)
    assert "custom_sft" in strategy_names() and "custom_sft_config" in strategy_config_keys()

    with expect_error(ValueError, "already registered"):
        register_strategy(strat)
    with expect_error(ValueError, "more than one strategy block"):
        read_config({"training_config": {"sft_config": {}, "custom_sft_config": {}}})

    class _BadStrategy:
        name = "bad_strat"
        config_key = "bad_strat_config"

        def read_config(self, yaml_config):
            return SimpleNamespace()

        def resume_identity(self, c):
            return {}

        def prepare(self, c, *, dataset=None):
            raise AssertionError

        def build_trainer(self, p, b, cb):
            raise AssertionError

    register_strategy(_BadStrategy())
    with expect_error(ValueError, r"must return settings with \.strategy == 'bad_strat'"):
        read_config({"training_config": {"bad_strat_config": {}}})

    job = TrainingJob()
    try:
        job.setup({"training_config": {"custom_sft_config": {}}})
        assert job.total_steps == 3 and job.model == "stub_model"
        job.train()
    finally:
        job.cleanup()
    assert events == ["prepare", "open_mesh", "build_trainer", "load:/fake/ckpt-step-2", "train", "close_mesh"]

    # Standalone read_config() auto-loads plug-in strategies via $TTML_JOBS_PLUGINS, but not on empty training_config.
    plug = plugin(
        "from types import SimpleNamespace\n"
        "from ttml.jobs import register_strategy\n"
        "class AutoStrat:\n"
        "    name = 'auto_strat'\n"
        "    config_key = 'auto_strat_config'\n"
        "    def read_config(self, y): return SimpleNamespace(strategy='auto_strat')\n"
        "    def resume_identity(self, c): return {}\n"
        "    def prepare(self, c, *, dataset=None): raise AssertionError\n"
        "    def build_trainer(self, p, b, cb): raise AssertionError\n"
        "register_strategy(AutoStrat())\n"
    )
    broken_plug = plugin("raise ImportError('broken')\n")
    monkeypatch.setenv("TTML_JOBS_PLUGINS", broken_plug)
    with expect_error(ValueError, "training_config has no strategy block"):
        read_config({"training_config": {}})
    monkeypatch.setenv("TTML_JOBS_PLUGINS", plug)
    assert read_config({"training_config": {"auto_strat_config": {}}}).strategy == "auto_strat"


def test_non_hf_model_provider_allows_omitted_model_source_and_tt_or_no_checkpoints(tmp_path, registries, expect_error):
    """Non-HF providers (exports_hf=False, base_model=None) can omit model_source and use format='tt' or no checkpoints."""
    from ttml.jobs.checkpoint import Checkpoints
    from ttml.jobs.strategies.sft import sft_resume_identity

    class CustomNonHfProvider:
        tokenizer = None
        base_model = None
        exports_hf = False

        def __init__(self, settings, mesh):
            self.settings = settings

        def build(self):
            raise AssertionError("device-free test")

    register_model_provider("custom_non_hf", CustomNonHfProvider)

    base = {
        "training_config": {
            "max_steps": 2,
            "batch_size": 2,
            "optimizer": {"type": "AdamW", "lr": 1e-3},
            "sft_config": {
                "model": {"provider": "custom_non_hf"},
                "data": {"provider": "in_memory"},
            },
        },
        "transformer_config": {"max_sequence_length": SEQ},
    }
    no_ckpt = read_config(base)
    assert no_ckpt.model.name is None and no_ckpt.checkpoint is None

    tt_cfg = read_config(
        {
            **base,
            "training_config": {
                **base["training_config"],
                "checkpoint_dir": str(tmp_path),
                "sft_config": {**base["training_config"]["sft_config"], "checkpoint": {"format": "tt"}},
            },
        }
    )
    provider = CustomNonHfProvider(tt_cfg.model, None)
    ckpts = Checkpoints(tt_cfg.checkpoint, sft_resume_identity(tt_cfg), provider, provider_name="custom_non_hf")
    assert ckpts.base_model == "custom_non_hf"

    hf_cfg = read_config(
        {
            **base,
            "training_config": {
                **base["training_config"],
                "checkpoint_dir": str(tmp_path),
                "sft_config": {**base["training_config"]["sft_config"], "checkpoint": {"format": "hf"}},
            },
        }
    )
    with expect_error(ValueError, "save 'tt' checkpoints"):
        Checkpoints(hf_cfg.checkpoint, sft_resume_identity(hf_cfg), provider, provider_name="custom_non_hf")


def test_checkpoint_identity_validation_and_filesystem_guards(tmp_path, expect_error):
    """Identity helpers, direct Checkpoints.__init__ guards, and symlink/non-dir checks."""
    from ttml.jobs.checkpoint import (
        Checkpoints,
        CheckpointSettings,
        _differences,
        optimizer_identity,
        precision_identity,
    )
    from ttml.modules import LoraConfig

    # precision_identity strips None-valued fields so {reduce_dtype: None} matches None.
    assert precision_identity({"reduce_dtype": None}) is None
    assert precision_identity({"master_dtype": "float32", "reduce_dtype": None}) == {"master_dtype": "float32"}

    # _differences distinguishes missing key vs None, bool vs int, and list element changes.
    assert _differences({"a": None}, {}) == ["a: None when it was saved, missing now"]
    assert _differences({}, {"a": None}) == ["a: missing when it was saved, None now"]
    assert _differences({"flag": True}, {"flag": 1}) == ["flag: True when it was saved, 1 now"]
    assert _differences({"xs": [1, 2]}, {"xs": [1, 3]}) == ["xs[1]: 2 when it was saved, 3 now"]

    # optimizer_identity covers kahan_summation, param_groups, SGD momentum, and MuonWithAdamW defaults.
    assert optimizer_identity({"type": "AdamW", "lr": 1e-3, "kahan_summation": True}) == {
        "type": "AdamW",
        "kahan_summation": True,
    }
    assert optimizer_identity({"type": "SGD", "lr": 1e-2, "param_groups": [{"momentum": 0.9}, {"momentum": 0.0}]}) == {
        "type": "SGD",
        "param_groups": [
            {"modules": None, "has_momentum": True},
            {"modules": None, "has_momentum": False},
        ],
    }
    assert optimizer_identity(
        {
            "type": "MuonWithAdamW",
            "adamw": {"type": "SGD", "lr": 1e-3, "momentum": 0.9},
            "muon": {"lr": 2e-2, "param_groups": [{"modules": ["q_proj"]}]},
            "adamw_modules": ["lm_head", "embed", "lm_head"],
        }
    ) == {
        "type": "MuonWithAdamW",
        "adamw": {"type": "SGD", "has_momentum": True},
        "muon": {"param_groups": [["q_proj"]]},
        "adamw_modules": ["embed", "lm_head"],
    }
    # MuonWithAdamW supplies default momentum=0.95 to muon sub-optimizer (muon_optimizer.py:85).
    assert optimizer_identity({"type": "MuonWithAdamW", "muon": {"type": "SGD"}}) == optimizer_identity(
        {"type": "MuonWithAdamW", "muon": {"type": "SGD", "momentum": 0.95}}
    )
    assert optimizer_identity({"type": "MuonWithAdamW", "muon": {"type": "SGD"}}) != optimizer_identity(
        {"type": "MuonWithAdamW", "muon": {"type": "SGD", "momentum": 0.0}}
    )

    fake_provider = SimpleNamespace(exports_hf=True, base_model="org/model", tokenizer=None)
    lora = LoraConfig(rank=4, alpha=8, target_modules=["q_proj"])

    # Direct Checkpoints.__init__ validates output_dir, format, format+LoRA, keep_last, and strict JSON identity.
    for bad_dir in ("", "   "):
        with expect_error(ValueError, "non-empty"):
            Checkpoints(CheckpointSettings(output_dir=bad_dir, format="tt"), {}, fake_provider)
    with expect_error(ValueError, "checkpoint.format must be one of"):
        Checkpoints(CheckpointSettings(output_dir=str(tmp_path), format="bogus"), {}, fake_provider)
    with expect_error(ValueError, "format 'hf' writes a full model"):
        Checkpoints(CheckpointSettings(output_dir=str(tmp_path), format="hf"), {}, fake_provider, lora=lora)
    for bad_keep, pattern in [
        (0, "keep_last must be positive"),
        (-1, "keep_last must be positive"),
        (True, "keep_last must be a positive integer"),
    ]:
        with expect_error(ValueError, pattern):
            Checkpoints(
                CheckpointSettings(output_dir=str(tmp_path), format="tt", keep_last=bad_keep), {}, fake_provider
            )
    file_not_dir = tmp_path / "a_file"
    file_not_dir.write_text("x")
    with expect_error(ValueError, "exists and is not a directory"):
        Checkpoints(CheckpointSettings(output_dir=str(file_not_dir), format="tt"), {}, fake_provider)
    for bad_identity, pattern in [
        ({"bad": float("nan")}, "not finite"),
        ({1: "a"}, "would turn into a string"),
        ({"n": np.int64(4)}, "has no JSON form"),
        ({"tags": {"a", "b"}}, "has no JSON form"),
    ]:
        with expect_error(ValueError, pattern):
            Checkpoints(CheckpointSettings(output_dir=str(tmp_path), format="tt"), bad_identity, fake_provider)

    # format="hf" refuses wrapped models (built.model is not built.base) even when lora=None.
    hf_ckpts = Checkpoints(CheckpointSettings(output_dir=str(tmp_path / "hf_out"), format="hf"), {}, fake_provider)
    hf_ckpts.built = SimpleNamespace(model=object(), base=object(), hf_spec=object(), hf_source_dir=None)
    with expect_error(ValueError, "does not export wrapped/LoRA models"):
        hf_ckpts.save(SimpleNamespace(step=1))

    # Symlink ckpt-step-N target is refused before writing.
    outside = tmp_path / "outside"
    outside.mkdir()
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    (out_dir / "ckpt-step-1").symlink_to(outside)
    ckpts = Checkpoints(CheckpointSettings(output_dir=str(out_dir), format="tt"), {"ok": 1}, fake_provider)
    with expect_error(ValueError, "exists and is a file or symlink"):
        ckpts.save(SimpleNamespace(step=1))


def test_resolve_hf_dir_yaml_env_expansion_and_null_defaults(tmp_path, monkeypatch, expect_error):
    """resolve_hf_dir guards, absolute YAML loading with ${VAR} expansion & no TT_METAL_RUNTIME_ROOT, and null defaults."""
    from ttml.jobs.model import resolve_hf_dir

    with expect_error(ValueError, "must be a non-empty"):
        resolve_hf_dir("   ")
    with expect_error(FileNotFoundError, "is not a directory"):
        resolve_hf_dir("missing_dir/")
    with expect_error(FileNotFoundError, "is not a directory"):
        resolve_hf_dir(str(tmp_path / "missing_dir") + "/")

    monkeypatch.delenv("TT_METAL_RUNTIME_ROOT", raising=False)
    monkeypatch.setenv("TEST_JOBS_SEQ", "64")
    model_yaml = tmp_path / "m.yaml"
    model_yaml.write_text("transformer_config:\n  max_sequence_length: ${TEST_JOBS_SEQ}\n")
    no_inline = _config(model_config=str(model_yaml))
    del no_inline["transformer_config"]
    assert read_config(no_inline).model.max_sequence_length == 64

    mh_null = tmp_path / "mh_null.yaml"
    mh_null.write_text("multihost_config: null\n")
    assert read_config({**_config(), "multihost_config": str(mh_null)}).run.max_steps == 4
    assert read_config({**_config(), "multihost_config": {"enabled": False, "num_workers": None}}).run.max_steps == 4
    mh_bad = tmp_path / "mh_bad.yaml"
    mh_bad.write_text("multihost_config: [1, 2]\n")
    with expect_error(ValueError, "multihost_config must be a mapping"):
        read_config({**_config(), "multihost_config": str(mh_bad)})

    # Explicit YAML null falls back to defaults consistently across optional defaulted keys.
    null_defaults = _config(
        out="out",
        scheduler_type=None,
        use_clip_grad_norm=None,
        warmup_ratio=None,
        min_lr_ratio=None,
        lr_schedule_steps=None,
        checkpoint_dir=None,
    )
    null_defaults["transformer_config"]["max_sequence_length"] = None
    parsed_nulls = read_config(null_defaults)
    assert parsed_nulls.run.scheduler_type == "identity" and parsed_nulls.run.max_grad_norm == 0.0
    assert parsed_nulls.run.warmup_ratio == pytest.approx(0.1) and parsed_nulls.run.min_lr_ratio == pytest.approx(0.01)
    assert parsed_nulls.run.lr_schedule_steps == 0 and parsed_nulls.model.max_sequence_length == 128
    assert parsed_nulls.checkpoint.output_dir == "checkpoints"

    # save_last=False and model_save_interval=0 + save_last=True wire through SFTSettings.checkpoint.
    no_save_last = _config(out=tmp_path, model_save_interval=0)
    _sft(no_save_last)["checkpoint"]["save_last"] = False
    assert (
        read_config(no_save_last).checkpoint.save_last is False and read_config(no_save_last).checkpoint.every is None
    )
    only_last = _config(out=tmp_path, model_save_interval=0)
    assert read_config(only_last).checkpoint.save_last is True and read_config(only_last).checkpoint.every is None


def test_load_examples_accepts_arrays_and_rejects_bad_rows(expect_error):
    """load_examples accepts map-style datasets, 1-D np.ndarray, and np.integer, while rejecting invalid shapes/ranges."""
    from ttml.jobs.data import DataSettings, load_examples

    data_cfg = DataSettings(provider="in_memory", batch_size=1, validation_batch_size=1)

    class MapDataset:
        def __init__(self, rows):
            self._rows = rows

        def __len__(self):
            return len(self._rows)

        def __getitem__(self, idx):
            return self._rows[idx]

    ok_ds = MapDataset(
        [
            {"input_ids": np.array([1, 2], dtype=np.int64), "labels": np.array([-100, 2], dtype=np.int64)},
            {"input_ids": [np.int64(3), np.int32(4)], "labels": [np.int64(-100), np.uint32(4)]},
        ]
    )
    loaded = load_examples(SimpleNamespace(train_examples=lambda: ok_ds, validation_examples=lambda: None), data_cfg)
    assert loaded.batches_per_epoch == 2

    with expect_error(TypeError, "training examples must be a sequence"):
        load_examples(
            SimpleNamespace(train_examples=lambda: "not-a-sequence", validation_examples=lambda: None), data_cfg
        )
    for bad_examples, err_cls, pattern in [
        ([123], TypeError, r"training example\[0\] must be a mapping"),
        ([{"input_ids": [1, 2], "labels": [1]}], ValueError, "2 input_ids and 1 labels"),
        ([{"input_ids": [], "labels": []}], ValueError, "must be non-empty"),
        ([{"input_ids": [-1], "labels": [1]}], ValueError, "ints in \\[0,"),
        ([{"input_ids": [2**32], "labels": [1]}], ValueError, "ints in \\[0,"),
        ([{"input_ids": [1], "labels": [-2]}], ValueError, "must contain -100 or ints"),
        ([{"input_ids": np.array([[1, 2]]), "labels": [1]}], TypeError, "1-D integer sequence or array"),
        ([{"input_ids": np.array([True, False]), "labels": [1, 2]}], TypeError, "1-D integer sequence or array"),
    ]:
        with expect_error(err_cls, pattern):
            load_examples(InMemoryProvider(bad_examples), data_cfg)
    with expect_error(ValueError, r"validation example\[0\]"):
        load_examples(
            InMemoryProvider([{"input_ids": [1], "labels": [1]}], [{"input_ids": [1], "labels": [1, 2]}]), data_cfg
        )


def test_clear_exception_frames_and_reentrant_plugin_guards(plugin, monkeypatch, expect_error):
    """_clear_exception_frames clears __context__ alongside __cause__; load_plugins validates modules early and
    handles re-entrant module:function registration."""
    import weakref

    from ttml.jobs.job import _clear_exception_frames

    ctx_ref: list[weakref.ref] = []

    class _Pin:
        pass

    def _raise_with_fresh_cause():
        try:
            pinned = _Pin()
            ctx_ref.append(weakref.ref(pinned))
            raise ValueError("inner")
        except ValueError:
            raise RuntimeError("outer") from TypeError("fresh cause")

    try:
        _raise_with_fresh_cause()
    except RuntimeError as err:
        _clear_exception_frames(err)
    assert ctx_ref[0]() is None, "__context__ frame must be cleared even when __cause__ is set"

    side_effect_plug = plugin("RAN = True\n")
    monkeypatch.setenv("TTML_JOBS_PLUGINS", side_effect_plug)
    with expect_error(TypeError, "iterable of plug-in specs"):
        load_plugins(123)  # type: ignore[arg-type]
    assert side_effect_plug not in sys.modules, "non-iterable modules must fail before loading env plugins"

    reent = plugin(
        "from ttml.jobs.plugins import load_plugins\n"
        "COUNT = 0\n"
        "def register():\n"
        "    global COUNT\n"
        "    COUNT += 1\n"
        "    load_plugins()\n"
    )
    monkeypatch.setenv("TTML_JOBS_PLUGINS", f"{reent}:register")
    load_plugins()
    assert sys.modules[reent].COUNT == 1


def test_import_ttml_stays_decoupled_from_jobs():
    # Verify in a clean subprocess that `import ttml` does not transitively import ttml.jobs.
    probe = (
        "import os, sys, traceback\n"
        "code = 0\n"
        "try:\n"
        "    import ttml\n"
        "    leaked = [m for m in sys.modules if m == 'ttml.jobs' or m.startswith('ttml.jobs.')]\n"
        "    assert not leaked, f'leaked modules: {leaked}'\n"
        "except BaseException:\n"
        "    traceback.print_exc()\n"
        "    code = 1\n"
        "finally:\n"
        "    sys.stdout.flush()\n"
        "    sys.stderr.flush()\n"
        "    os._exit(code)\n"
    )
    proc = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stderr or proc.stdout


@pytest.mark.parametrize(
    "keys, validation, why",
    [
        ({"eval_every": 0, "eval_on_end": False}, True, "it never validates"),
        (
            {"eval_every": 3, "eval_on_end": False},
            True,
            "none of the steps it saves in its 4 steps is one it validates",
        ),
        ({}, False, "the data has no validation examples"),
    ],
    ids=["never_validated", "validated_between_saves", "no_validation_data"],
)
def test_keep_best_by_val_loss_needs_a_saved_step_it_validates(hf_dir, tmp_path, keys, validation, why, expect_error):
    config = _config(hf_dir, tmp_path, **keys)  # 4 steps, saving every 2 and the last
    _sft(config)["checkpoint"]["keep_best"] = 1
    _refused_before_a_device_opens(
        config,
        ValueError,
        rf"keep_best ranks checkpoints by val_loss, but no checkpoint this run saves is validated \({why}",
        expect_error,
        dataset=None if validation else InMemoryProvider(_examples(8, seed=0)),
    )


# ── Device-free: plug-ins ──


def _registers(name: str) -> str:
    """A plug-in's source that registers a dataset provider *name*: in a function ``register`` it also defines."""
    return (
        "from ttml.jobs import InMemoryProvider, register_dataset_provider\n"
        "def register():\n"
        f"    register_dataset_provider({name!r}, lambda options, tokenizer, max_len: InMemoryProvider([{{}}]))\n"
    )


def test_plugins_load_from_the_caller_the_environment_and_installed_packages(plugin, monkeypatch, expect_error):
    from ttml.jobs import dataset_provider_names

    by_caller = plugin(_registers("by_caller") + "register()\n")  # a module: importing it registers
    by_environment = plugin(_registers("by_environment"))  # a function: calling it registers
    installed = plugin(_registers("installed"))
    not_callable = plugin("CONST = 42\n")
    entry_point = metadata.EntryPoint(name="bringup", value=f"{installed}:register", group="ttml.jobs.plugins")
    plugins = importlib.import_module("ttml.jobs.plugins")
    monkeypatch.setattr(
        plugins.metadata, "entry_points", lambda group: [entry_point] if group == entry_point.group else []
    )
    monkeypatch.setenv("TTML_JOBS_PLUGINS", f" {by_environment} : register ,")

    loaded = load_plugins([by_caller])
    assert {by_caller, f"{by_environment}:register", f"{installed}:register"} <= set(loaded)
    assert {"by_caller", "by_environment", "installed"} <= set(dataset_provider_names())
    assert load_plugins([by_caller, f"{by_environment}:register"]) == loaded, "each loads once"

    with expect_error(TypeError, "iterable of plug-in specs"):
        load_plugins("bare.module.string")  # type: ignore[arg-type]
    with expect_error(PluginError, "invalid plug-in spec"):
        load_plugins([f"{by_caller}:"])
    with expect_error(PluginError, "non-empty"):
        load_plugins(["   "])
    with expect_error(PluginError, "neither a module nor a function"):
        load_plugins([f"{not_callable}:CONST"])


def test_a_plugin_that_fails_to_load_fails_the_setup_naming_itself(hf_dir, plugin, monkeypatch, expect_error):
    broken = plugin("raise ImportError('needs a package this machine lacks')\n")
    with expect_error(PluginError, f"plug-in '{broken}' \\(named by the caller\\) failed to load: needs a package"):
        load_plugins([broken])
    monkeypatch.setenv("TTML_JOBS_PLUGINS", broken)
    _refused_before_a_device_opens(_config(hf_dir), PluginError, r"\$TTML_JOBS_PLUGINS", expect_error)


def test_a_model_provider_without_a_huggingface_form_saves_tt_checkpoints_only(
    hf_dir, tmp_path, registries, expect_error
):
    from ttml.jobs.model import HfModelProvider

    class NoHfForm(HfModelProvider):
        exports_hf = False

    register_model_provider("no_hf_form", NoHfForm)
    config = _config(hf_dir, tmp_path)
    _sft(config)["model"] = {"provider": "no_hf_form"}
    _refused_before_a_device_opens(config, ValueError, "save 'tt' checkpoints", expect_error)


# ── Device ──


@pytest.mark.requires_device
@pytest.mark.parametrize("steps", [4, 5], ids=["last_step_on_the_interval", "last_step_off_it"])
def test_a_lora_run_validates_and_saves_peft_adapters_with_their_losses(hf_dir, tmp_path, steps):
    record = Record()
    _run(TrainingJob([record], dataset=_provider()), _config(hf_dir, tmp_path, eval_every=2, max_steps=steps))

    evals = dict(record.of("eval"))
    last = [steps] if steps % 2 else []
    assert list(evals) == [0, 2, 4, *last], "the first step, every 2, the last once"
    saves = record.of("save")
    assert [step for step, _ in saves] == [2, 4, *last]
    assert record.events[-2][:2] == ("save", steps) and record.events[-1] == ("end",)
    for step, path in saves:
        files = sorted(p.name for p in (tmp_path / f"ckpt-step-{step}").iterdir())
        assert files == ["adapter_config.json", "adapter_model.safetensors", "trainer_state.json"]
        state = json.loads((tmp_path / f"ckpt-step-{step}" / "trainer_state.json").read_text())
        assert state["step"] == step and state["val_loss"] == pytest.approx(evals[step])
        assert math.isfinite(state["train_loss"]) and state["train_loss"] == pytest.approx(record.step_losses[step])
        assert state["epoch"] == (step - 1) // 4, "4 batches an epoch"
        assert path == str(tmp_path / f"ckpt-step-{step}")
    adapter = json.loads((tmp_path / "ckpt-step-4" / "adapter_config.json").read_text())
    assert adapter["base_model_name_or_path"] == str(hf_dir) and adapter["r"] == 4


@pytest.mark.requires_device
def test_epochs_run_as_train_py_counts_them_and_the_epoch_comes_from_the_data(hf_dir, tmp_path):
    """4 batches an epoch at 2 a step: 2 epochs are 4 steps, and steps 3 and 4 train on the second epoch."""
    record = Record()
    job = TrainingJob([record], dataset=_provider())
    config = _config(
        hf_dir,
        tmp_path,
        fmt="tt",
        eval_on_start=False,
        eval_on_end=False,
        gradient_accumulation_steps=2,
        max_steps=0,
        num_epochs=2,
        model_save_interval=1,
    )
    _sft(config)["checkpoint"]["keep_last"] = 2
    _run(job, config)

    assert record.of("step") == [(1, 0), (2, 0), (3, 1), (4, 1)]
    assert record.of("eval") == []
    assert sorted(p.name for p in tmp_path.iterdir()) == ["ckpt-step-3", "ckpt-step-4"], "keep_last 2"
    for step in (3, 4):
        assert json.loads((tmp_path / f"ckpt-step-{step}" / "trainer_state.json").read_text())["epoch"] == 1


@pytest.mark.requires_device
def test_the_validation_batch_size_batches_validation_alone(hf_dir):
    """``validation_batch_size`` rebatches validation without changing the training loader or the scored loss."""
    rng = np.random.default_rng(1)
    # 6 equal-length validation examples divide evenly by both batch_size=2 (3 batches) and batch_size=3 (2 batches).
    val = []
    for _ in range(6):
        ids = rng.integers(1, 128, SEQ + 1).tolist()
        val.append({"input_ids": ids[:-1], "labels": [-100] * 7 + ids[8:]})
    provider = InMemoryProvider(_examples(8, seed=0), val)

    by_two, by_three = Record(), Record()
    j2 = TrainingJob([by_two], dataset=provider)
    try:
        j2.setup(_config(hf_dir, max_steps=1, eval_on_end=False))
        assert j2.trainer.train_dataloader.batch_size == 2
        assert j2.trainer.eval_dataloader.batch_size == 2 and len(j2.trainer.eval_dataloader) == 3
        j2.train()
    finally:
        j2.cleanup()

    j3 = TrainingJob([by_three], dataset=provider)
    try:
        j3.setup(_config(hf_dir, max_steps=1, eval_on_end=False, validation_batch_size=3))
        assert j3.trainer.train_dataloader.batch_size == 2
        assert j3.trainer.eval_dataloader.batch_size == 3 and len(j3.trainer.eval_dataloader) == 2
        j3.train()
    finally:
        j3.cleanup()

    # Different batch groupings reduce the same 6 examples in different bf16 order (~1e-2 max relative drift).
    assert [s for s, _ in by_two.of("eval")] == [0] and [s for s, _ in by_three.of("eval")] == [0]
    assert by_three.step_losses[1] == pytest.approx(by_two.step_losses[1], rel=1e-4)
    assert by_three.of("eval")[0][1] == pytest.approx(by_two.of("eval")[0][1], rel=2e-2)


@pytest.mark.requires_device
def test_a_validation_interval_without_validation_data_is_reported(hf_dir, caplog):
    with caplog.at_level(logging.WARNING, logger="ttml.jobs"):
        _run(TrainingJob(dataset=InMemoryProvider(_examples(8, seed=0))), _config(hf_dir, max_steps=1, eval_every=1))
    assert "the data has no validation examples: the run won't validate" in caplog.text


@pytest.mark.requires_device
def test_a_callback_failure_reaches_on_train_error_and_skips_on_train_end(hf_dir, expect_error):
    class Fails(JobCallback):
        def on_step_end(self, trainer, step, *args, **kwargs):
            if step == 2:
                raise RuntimeError("cancelled at step 2")

    record = Record()
    job = TrainingJob([Fails(), record], dataset=_provider())
    try:
        job.setup(_config(hf_dir))
        with expect_error(RuntimeError, "cancelled at step 2"):
            job.train()
        assert ("train_error", "cancelled at step 2") in record.events and ("end",) not in record.events
    finally:
        job.cleanup()
        job.cleanup()


@pytest.mark.requires_device
def test_one_training_job_runs_one_config_after_another(hf_dir):
    record = Record()
    job = TrainingJob([record], dataset=_provider())
    _run(job, _config(hf_dir, max_steps=1))
    _run(job, _config(hf_dir, lora=False, max_steps=1))
    assert record.events.count(("end",)) == 2


class _KeepWeights(JobCallback):
    def __init__(self, into: dict[str, bytes]) -> None:
        self.into = into

    def on_train_end(self, trainer):
        from sft_test_helpers import canonical_param_bytes

        self.into.update(canonical_param_bytes(trainer.model))


@pytest.mark.requires_device
@pytest.mark.parametrize("accumulation", [1, 2])
def test_a_run_is_the_trainer_built_by_hand(hf_dir, accumulation):
    """Full fine-tuning (including built-in loss: cross_entropy): matches a hand-built SFTTrainer bit-for-bit."""
    from sft_test_helpers import canonical_param_bytes
    from ttml.common.utils import set_seed
    from ttml.datasets import InMemoryDataloader, sft_collate_fn
    from ttml.models import from_hf
    from ttml.trainers import SFTConfig, SFTTrainer

    final: dict[str, bytes] = {}
    job_cfg = _config(
        hf_dir,
        lora=False,
        max_steps=2,
        eval_on_start=False,
        eval_on_end=False,
        gradient_accumulation_steps=accumulation,
    )
    if accumulation == 1:
        _sft(job_cfg)["loss"] = {"type": "cross_entropy"}
    _run(TrainingJob([_KeepWeights(final)], dataset=_provider()), job_cfg)

    ttml.open_device_mesh((1, 1))
    try:
        set_seed(0)
        built = from_hf(hf_dir, max_sequence_length=SEQ)
        loader = InMemoryDataloader(
            _examples(8, seed=0),
            partial(sft_collate_fn, max_seq_len=SEQ, pad_token_id=0, pad_to_max_seq_len=True),
            batch_size=2,
            shuffle=True,
            seed=0,
        )
        trainer = SFTTrainer(
            built.model,
            loader,
            None,
            SFTConfig(
                max_steps=2,
                gradient_accumulation_steps=accumulation,
                eval_interval=0,
                save_interval=0,
                disable_progress_bar=True,
            ),
            optimizer=ttml.optimizers.create_optimizer({"type": "AdamW", "lr": 1e-3}, built.model.parameters()),
            lr_lambda=lambda step: 1.0,
        )
        trainer.train()
        assert canonical_param_bytes(built.model) == final
    finally:
        ttml.autograd.AutoContext.get_instance().reset_graph()
        ttml.close_device_mesh()


@pytest.mark.requires_device
@pytest.mark.parametrize(
    "fmt,lora",
    [("peft", True), ("tt", True), ("hf", False)],
    ids=["peft_with_resume_state", "tt_lora", "hf_full_with_resume_state"],
)
def test_a_run_resumes_from_its_last_state(hf_dir, tmp_path, fmt, lora):
    straight: dict[str, bytes] = {}

    def config(out, steps):
        c = _config(hf_dir, out, lora=lora, fmt=fmt, max_steps=steps, eval_on_start=False, eval_on_end=False)
        if fmt != "tt":  # a tt checkpoint is the state
            _sft(c)["checkpoint"]["resume_state"] = True
        return c

    _run(TrainingJob([_KeepWeights(straight)], dataset=_provider()), config(tmp_path / "straight", 4))
    _run(TrainingJob(dataset=_provider()), config(tmp_path / "resumed", 2))
    resumed: dict[str, bytes] = {}
    job = TrainingJob([_KeepWeights(resumed)], dataset=_provider())
    try:
        job.setup(config(tmp_path / "resumed", 4))
        assert job.trainer.step == 2, "picked up the step-2 state"
        job.train()
        assert job.trainer.step == 4
    finally:
        job.cleanup()
    if lora:
        keys = {name for name in straight if name.endswith(("lora_A", "lora_B"))}
        assert keys and {n: straight[n] for n in keys} == {n: resumed[n] for n in keys}
    else:
        assert straight == resumed


@pytest.mark.requires_device
def test_a_run_resumes_only_a_state_its_config_matches(hf_dir, tmp_path, expect_error, caplog):
    def config(**keys):
        return _config(hf_dir, tmp_path, fmt="tt", max_steps=2, eval_on_start=False, eval_on_end=False, **keys)

    _run(TrainingJob(dataset=_provider()), config())
    rank_8 = config()
    _sft(rank_8)["lora"]["r"] = 8
    for changed, message in [
        (rank_8, r"training_config.sft_config.lora.r: 4 when it was saved, 8 now"),
        (
            config(optimizer={"type": "MorehAdamW", "lr": 1e-3}),
            r"training_config.optimizer.type: 'AdamW' when it was saved, 'MorehAdamW' now",
        ),
        (config(batch_size=4), r"training_config.batch_size: 2 when it was saved, 4 now"),
        (
            config(precision={"master_dtype": "float32"}),
            r"training_config.precision: None when it was saved, \{'master_dtype': 'float32'\} now",
        ),
    ]:
        _refused_before_a_device_opens(changed, ValueError, message, expect_error)

    job = TrainingJob(dataset=_provider())
    try:
        with caplog.at_level(logging.WARNING, logger="ttml.jobs"):
            job.setup(config(optimizer={"type": "AdamW", "lr": 1e-4}))  # new LR re-applied over restored state
        assert job.trainer.step == 2 and "has nothing left to train" in caplog.text
        assert job.trainer.optimizer.get_group_lrs() == pytest.approx([1e-4])
        assert job.trainer.optimizer.get_initial_group_lrs() == pytest.approx([1e-4])
    finally:
        job.cleanup()


@pytest.mark.requires_device
def test_checkpoints_record_the_trainer_metrics_and_keep_the_best(hf_dir, tmp_path):
    scores = {1: 9.0, 2: 1.0, 3: 2.0, 4: 3.0}

    class Score(JobCallback):
        def on_step_end(self, trainer, step, loss, lr):
            trainer.metrics["score"] = scores[step]

    record = Record()
    config = _config(hf_dir, tmp_path, eval_every=2, model_save_interval=1)
    _sft(config)["checkpoint"].update(resume_state=True, keep_last=1, keep_best=1, best_metric="score", best_mode="max")
    _run(TrainingJob([Score(), record], dataset=_provider()), config)

    assert sorted(p.name for p in tmp_path.iterdir()) == ["ckpt-step-1", "ckpt-step-4"], "the best and the newest"
    evals = dict(record.of("eval"))
    first = json.loads((tmp_path / "ckpt-step-1" / "trainer_state.json").read_text())
    assert first["val_loss"] is None, "step 1 wasn't validated"
    assert first["metrics"]["score"] == 9.0 and first["metrics"]["val_step"] == 0
    last = json.loads((tmp_path / "ckpt-step-4" / "trainer_state.json").read_text())
    assert last["val_loss"] == pytest.approx(evals[4]) and last["metrics"]["val_step"] == 4
    assert last["metrics"]["train_loss"] == last["train_loss"]
    assert dcp.read_header(str(tmp_path / "ckpt-step-4" / "state"))["metrics"] == last["metrics"]


@pytest.mark.requires_device
def test_keep_best_by_a_metric_the_trainer_does_not_record_is_warned_about_once(hf_dir, tmp_path, caplog):
    config = _config(hf_dir, tmp_path, eval_every=2, model_save_interval=1)
    _sft(config)["checkpoint"].update(keep_best=1, best_metric="scroe")
    with caplog.at_level(logging.WARNING, logger="ttml.jobs.checkpoint"):
        _run(TrainingJob(dataset=_provider()), config)
    warned = [r.getMessage() for r in caplog.records if "best_metric 'scroe' is not a metric" in r.getMessage()]
    assert len(warned) == 1, warned
    assert sorted(p.name for p in tmp_path.iterdir()) == ["ckpt-step-4"], "nothing ranks: only the newest stays"


@pytest.mark.requires_device
def test_a_full_fine_tune_saves_a_huggingface_model(hf_dir, tmp_path):
    record = Record()
    _run(TrainingJob([record], dataset=_provider()), _config(hf_dir, tmp_path, lora=False, max_steps=2))
    losses = [record.step_losses[step] for step, _ in record.of("step")]
    assert len(losses) == 2 and all(math.isfinite(x) for x in losses)
    ckpt_dir = tmp_path / "ckpt-step-2"
    files = {p.name for p in ckpt_dir.iterdir()}
    assert {"model.safetensors", "config.json", "trainer_state.json"} <= files
    ttml.models.check_hf(str(ckpt_dir), max_sequence_length=SEQ)


@pytest.mark.requires_device
@pytest.mark.parametrize("lora", [True, False], ids=["lora", "full"])
def test_a_tt_checkpoint_is_the_dcp_state_alone(hf_dir, tmp_path, lora):
    _run(TrainingJob(dataset=_provider()), _config(hf_dir, tmp_path, lora=lora, fmt="tt", max_steps=2))
    directory = tmp_path / "ckpt-step-2"
    assert sorted(p.name for p in directory.iterdir()) == ["state", "trainer_state.json"]
    assert json.loads((directory / "trainer_state.json").read_text())["format"] == "tt"
    entries = dcp.read_index(str(directory / "state")).entries
    weights = {key for key, entry in entries.items() if key.startswith("model/") and entry.role == "param"}
    adapters = {key for key in weights if key.endswith(("lora_A", "lora_B"))}
    if lora:
        assert adapters and weights == adapters, "a LoRA run saves its adapters, not the frozen base"
    else:
        assert weights and not adapters, "a full fine-tune saves every weight"


@pytest.mark.requires_device
@pytest.mark.parametrize(
    "precision,dtype", [(None, ttnn.bfloat16), ({"master_dtype": "float32"}, ttnn.float32)], ids=["none", "float32"]
)
def test_the_precision_block_sets_the_dtype_the_weights_train_in(hf_dir, precision, dtype):
    """``training_config.precision``, as train.py has it: the trainer applies it before it creates the optimizer."""
    config = _config(hf_dir, lora=False, max_steps=1, eval_on_start=False, eval_on_end=False)
    if precision is not None:
        config["training_config"]["precision"] = precision
    record = Record()
    job = TrainingJob([record], dataset=_provider())
    try:
        job.setup(config)
        stored = {t.dtype() for t in job.model.parameters().values() if t.get_requires_grad()}
        assert stored == {dtype}, "the dtype each weight is stored in; forward and backward run in bf16"
        job.train()
    finally:
        job.cleanup()
    assert len(record.step_losses) == 1 and math.isfinite(record.step_losses[1])


@pytest.mark.requires_device
def test_gradient_checkpointing_trains_as_the_default_runner_does(hf_dir):
    """``transformer_config.runner_type: memory_efficient`` recomputes each block in the backward pass."""
    runners = {"default": ttml.models.RunnerType.Default, "memory_efficient": ttml.models.RunnerType.MemoryEfficient}
    losses: dict[str, list[float]] = {}

    for runner, expected in runners.items():
        config = _config(hf_dir, lora=False, max_steps=3, eval_on_start=False, eval_on_end=False)
        config["transformer_config"]["runner_type"] = runner
        rec = Record()
        job = TrainingJob([rec], dataset=_provider())
        try:
            job.setup(config)
            assert job.built.base.config.runner_type == expected
            job.train()
        finally:
            job.cleanup()
        losses[runner] = [rec.step_losses[step] for step, _ in rec.of("step")]
    assert len(losses["memory_efficient"]) == 3
    # Recomputed forward/backward uses bf16 activations across 3 steps; allow up to 1e-2 relative drift.
    assert losses["memory_efficient"] == pytest.approx(losses["default"], rel=1e-2)


PLUGIN = '''
"""A bring-up's plug-in, as its own repository would hold it: a custom model store provider, the data, the loss
and the optimizer."""

from dataclasses import replace

import numpy as np

import ttml
from ttml.jobs import InMemoryProvider, register_dataset_provider, register_model_provider
from ttml.jobs.model import HfModelProvider
from ttml.jobs.strategies.sft import register_loss

calls = []


class Store(HfModelProvider):
    """Models from the bring-up's store: training_config.model_source is a key in it, sft_config.model.options["root"]
    the store."""

    def __init__(self, settings, mesh):
        calls.append(("model", settings.name, dict(settings.options)))
        located = replace(settings, name=f"{settings.options['root']}/{settings.name}", options={})
        super().__init__(located, mesh)
        self.base_model = settings.name


register_model_provider("store", Store)


def _examples(n, seed):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        ids = rng.integers(1, 128, 33 - 3 * (i % 4)).tolist()
        out.append({"input_ids": ids[:-1], "labels": [-100] * 7 + ids[8:]})
    return out


def examples(options, tokenizer, max_sequence_length):
    calls.append(("data", dict(options)))
    return InMemoryProvider(_examples(options["train"], 0), _examples(options["validation"], 1))


register_dataset_provider("bringup_examples", examples)


def scaled_cross_entropy(options, context):
    calls.append(("loss", dict(options), type(context.model).__name__))

    def loss(logits, batch):
        calls.append(("loss_call",))
        tokens = ttml.parallel.cross_entropy_loss(logits, batch.labels, ttml.ops.ReduceType.NONE) * batch.loss_mask
        return ttml.ops.binary.mul(ttml.ops.unary.mean(tokens), float(options["scale"]))

    return loss


register_loss("scaled_cross_entropy", scaled_cross_entropy)


def adamw(config, parameters):
    calls.append(("optimizer", dict(config)))
    return ttml.optimizers.create_optimizer({"type": "AdamW", "lr": config["lr"]}, parameters)


ttml.optimizers.register_optimizer("BringupAdamW", adamw)
'''


@pytest.mark.requires_device
def test_a_bring_ups_plugin_provides_the_model_the_data_the_loss_and_the_optimizer(
    hf_dir, tmp_path, plugin, monkeypatch
):
    """Everything outside ttml, loaded through $TTML_JOBS_PLUGINS: a model kept in a bring-up's store trains on its
    data with its loss and optimizer, and saves a PEFT adapter."""
    store = tmp_path / "store"
    shutil.copytree(hf_dir, store / "tiny")
    name = plugin(PLUGIN)
    monkeypatch.setenv("TTML_JOBS_PLUGINS", name)
    config = {
        "training_config": {
            "model_source": "tiny",
            "batch_size": 2,
            "validation_batch_size": 2,
            "max_steps": 2,
            "eval_every": 0,
            "optimizer": {"type": "BringupAdamW", "lr": 1e-3},
            "checkpoint_dir": str(tmp_path / "out"),
            "sft_config": {
                "model": {"provider": "store", "options": {"root": str(store)}},
                "lora": {"r": 4, "alpha": 8, "target_modules": ["q_proj", "v_proj"]},
                "data": {"provider": "bringup_examples", "options": {"train": 8, "validation": 3}},
                "loss": {"type": "scaled_cross_entropy", "options": {"scale": 2.0}},
                "checkpoint": {"format": "peft"},
            },
        },
        "transformer_config": {"max_sequence_length": SEQ},
    }
    record = Record()
    _run(TrainingJob([record]), config)

    calls = sys.modules[name].calls
    assert [call for call in calls if call[0] != "loss_call"] == [
        ("model", "tiny", {"root": str(store)}),
        ("data", {"train": 8, "validation": 3}),
        ("loss", {"scale": 2.0}, "LoraModel"),
        ("optimizer", {"type": "BringupAdamW", "lr": 1e-3}),
    ]
    # 2 steps of one batch, and the validations before the first and after the last, of 2 batches each.
    assert calls.count(("loss_call",)) == 2 + 2 * 2 and record.of("end") == [()]
    adapter = json.loads((tmp_path / "out" / "ckpt-step-2" / "adapter_config.json").read_text())
    assert adapter["base_model_name_or_path"] == "tiny" and adapter["r"] == 4


@pytest.mark.timeout(1800)
@pytest.mark.requires_device
def test_a_data_parallel_run_trains_as_one_device_does(hf_dir, fresh_metal_env, skip_if_host_too_small):
    """Two devices with half of every batch each give the losses one device gives: the collate splits each batch,
    pads the short last validation batch so that it splits too, and the trainer averages the gradients."""
    skip_if_host_too_small((1, 2), "a data-parallel run")

    class Losses(JobCallback):
        def __init__(self) -> None:
            self.train: list[float] = []
            self.val: list[float] = []
            self.rows: set[tuple[int, ...]] = set()  # each device's rows of a training batch

        def on_after_forward(self, trainer, batch, loss):
            self.rows.add(tuple(shard.shape[0] for shard in ttnn.get_device_tensors(batch.input_ids.get_value())))

        def on_step_end(self, trainer, step, loss, lr):
            self.train.append(loss)

        def on_eval_end(self, trainer, step, eval_loss):
            self.val.append(eval_loss)

    one, two = Losses(), Losses()
    _run(TrainingJob([one], dataset=_provider()), _config(hf_dir, max_steps=3))  # batches of 2, 3 validation examples
    config = {**_config(hf_dir, max_steps=3), "device_config": {"mesh_shape": [1, 2], "enable_ddp": True}}
    with fresh_metal_env((1, 2), what="a data-parallel run"):
        _run(TrainingJob([two], dataset=_provider()), config)
    assert one.rows == {(2,)} and two.rows == {(1, 1)}, "each of the two devices holds half of every batch"
    assert len(two.train) == 3 and len(two.val) == 2, "three steps, validated before the first and after the last"
    # All-reduce gradient averaging across 2 bf16 replicas accumulates ~1-2% relative drift over 3 steps.
    assert two.train == pytest.approx(one.train, rel=2e-2)
    assert two.val == pytest.approx(one.val, rel=2e-2)


@pytest.mark.requires_device
def test_a_non_hf_model_trains_with_tt_and_without_checkpoints(tmp_path, registries):
    """A custom non-HF ModelProvider (exports_hf=False, hf_spec=None, no model_source) trains with format='tt'
    (saving and resuming DCP state only) and with no checkpoints."""
    from sft_test_helpers import tiny_llama
    from ttml.jobs import BuiltModel

    class RandomLlamaProvider:
        tokenizer = None
        base_model = None
        exports_hf = False

        def __init__(self, settings, mesh):
            self.seq = settings.max_sequence_length

        def build(self):
            model = tiny_llama(num_hidden_layers=1, vocab_size=128, seq_len=self.seq)
            return BuiltModel(model=model, base=model, hf_spec=None, hf_source_dir=None)

    register_model_provider("random_llama", RandomLlamaProvider)

    base = {
        "training_config": {
            "seed": 0,
            "batch_size": 2,
            "validation_batch_size": 2,
            "max_steps": 2,
            "eval_every": 0,
            "optimizer": {"type": "AdamW", "lr": 1e-3},
            "sft_config": {
                "model": {"provider": "random_llama"},
                "data": {"provider": "in_memory"},
                "eval_on_start": False,
                "eval_on_end": False,
            },
        },
        "transformer_config": {"max_sequence_length": SEQ},
    }
    # 1) No checkpoints at all.
    record = Record()
    _run(TrainingJob([record], dataset=_provider()), base)
    losses = [record.step_losses[step] for step, _ in record.of("step")]
    assert len(losses) == 2 and all(math.isfinite(x) for x in losses)
    assert record.of("end") == [()] and record.of("save") == []

    # 2) format='tt' saves DCP state only (no HF/PEFT files) and resumes cleanly.
    tt_cfg = {
        **base,
        "training_config": {
            **base["training_config"],
            "checkpoint_dir": str(tmp_path),
            "model_save_interval": 2,
            "sft_config": {**base["training_config"]["sft_config"], "checkpoint": {"format": "tt"}},
        },
    }
    _run(TrainingJob(dataset=_provider()), tt_cfg)
    ckpt_dir = tmp_path / "ckpt-step-2"
    assert sorted(p.name for p in ckpt_dir.iterdir()) == ["state", "trainer_state.json"]

    resumed_cfg = {**tt_cfg, "training_config": {**tt_cfg["training_config"], "max_steps": 3}}
    job = TrainingJob(dataset=_provider())
    try:
        job.setup(resumed_cfg)
        assert job.trainer.step == 2
        job.train()
    finally:
        job.cleanup()
    assert (tmp_path / "ckpt-step-3" / "trainer_state.json").is_file()


@pytest.mark.requires_device
def test_a_qwen3_lora_run_validates_and_saves_peft_adapters(qwen3_hf_dir, tmp_path):
    """Built-in Qwen3 trains through TrainingJob, validates, and writes a PEFT adapter."""
    from hf_io_test_helpers import QWEN3_VOCAB

    record = Record()
    config = _config(qwen3_hf_dir, tmp_path, max_steps=2, eval_every=2)
    _run(TrainingJob([record], dataset=_provider(vocab=QWEN3_VOCAB)), config)
    step_losses = [record.step_losses[step] for step, _ in record.of("step")]
    eval_losses = [loss for _, loss in record.of("eval")]
    assert len(step_losses) == 2 and all(math.isfinite(x) for x in step_losses + eval_losses)
    assert [step for step, _ in record.of("eval")] == [0, 2]
    assert [step for step, _ in record.of("save")] == [2]
    files = sorted(p.name for p in (tmp_path / "ckpt-step-2").iterdir())
    assert files == ["adapter_config.json", "adapter_model.safetensors", "trainer_state.json"]
    adapter = json.loads((tmp_path / "ckpt-step-2" / "adapter_config.json").read_text())
    assert adapter["base_model_name_or_path"] == str(qwen3_hf_dir) and adapter["r"] == 4


@pytest.mark.timeout(1800)
@pytest.mark.requires_device
def test_a_tied_llama_runs_tensor_parallel_with_auto_vocab_parallel(
    tied_hf_dir, tmp_path, fresh_metal_env, skip_if_host_too_small
):
    """Tied-embedding Llama (like Llama-3.2-1B) trains under enable_tp: true via auto-VocabParallel."""
    skip_if_host_too_small((1, 2), "a tensor-parallel run")
    one_record = Record()
    _run(
        TrainingJob([one_record], dataset=_provider()),
        _config(tied_hf_dir, max_steps=2, eval_on_start=False, eval_on_end=False),
    )
    one_losses = [one_record.step_losses[step] for step, _ in one_record.of("step")]

    record = Record()
    config = {
        **_config(tied_hf_dir, tmp_path, max_steps=2, eval_on_start=False, eval_on_end=False),
        "device_config": {"mesh_shape": [1, 2], "enable_tp": True},
    }
    with fresh_metal_env((1, 2), what="a tensor-parallel run"):
        job = TrainingJob([record], dataset=_provider())
        try:
            job.setup(config)
            assert job.built.base.config.embedding_placement == ttml.models.EmbeddingPlacement.VocabParallel
            job.train()
        finally:
            job.cleanup()
    tp_losses = [record.step_losses[step] for step, _ in record.of("step")]
    assert len(tp_losses) == 2 and all(math.isfinite(x) for x in tp_losses)
    # 2-chip TP all-reduce bf16 reduction order across 2 steps; allow up to 2e-2 relative drift.
    assert tp_losses == pytest.approx(one_losses, rel=2e-2)
    assert record.of("end") == [()]
    assert (tmp_path / "ckpt-step-2" / "adapter_model.safetensors").is_file()
