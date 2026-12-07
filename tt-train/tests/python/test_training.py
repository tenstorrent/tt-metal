# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""``ttml.training.Training`` with the SFT strategy, on small Llama checkpoints ``transformers`` saves.

``Training`` holds no loop: a short run through it must equal the same run built by hand with ``SFTTrainer``. Around
the loop it owns the checks before a device opens, the plug-ins, the error hooks, validation at the ends of the run,
the checkpoints and resuming from them, and cleanup.
"""

from __future__ import annotations

import importlib
import json
import logging
import shutil
import sys
import uuid
from functools import partial
from importlib import metadata

import numpy as np
import pytest

import ttnn
import ttml
import ttml.distributed_checkpointing as dcp
from ttml.training import (
    Training,
    TrainingCallback,
    InMemoryProvider,
    PluginError,
    RunSettings,
    load_plugins,
    read_config,
    register_model_provider,
)
from ttml.training.config import lr_lambda, run_length

SEQ = 32


@pytest.fixture(scope="module", autouse=True)
def _no_open_device(release_metal_env):
    """``Training`` opens and closes its own device: start the module with none open."""
    release_metal_env()
    yield


@pytest.fixture(scope="module")
def hf_dir(tmp_path_factory):
    from test_llama_safetensors_loader import hf_llama

    directory = tmp_path_factory.mktemp("llama")
    hf_llama(directory, tied=False)
    return directory


@pytest.fixture
def registries():
    """Every registry as the test found it, afterwards: what a test registers doesn't outlive it."""
    model = importlib.import_module("ttml.training.model")
    data = importlib.import_module("ttml.training.data")
    sft = importlib.import_module("ttml.training.sft")
    plugins = importlib.import_module("ttml.training.plugins")
    from_hf = importlib.import_module("ttml.models.from_hf")
    saved = [
        (model._MODEL_PROVIDERS._factories, dict(model._MODEL_PROVIDERS._factories)),
        (data._DATASET_PROVIDERS._factories, dict(data._DATASET_PROVIDERS._factories)),
        (sft._LOSSES._factories, dict(sft._LOSSES._factories)),
        (from_hf._ARCHITECTURES, dict(from_hf._ARCHITECTURES)),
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


def _examples(n: int, seed: int) -> list[dict]:
    """Prompt/response examples of different lengths, up to SEQ: every batch is padded to SEQ."""
    rng = np.random.default_rng(seed)
    examples = []
    for i in range(n):
        length = SEQ - 3 * (i % 4)
        ids = rng.integers(1, 128, length + 1).tolist()
        prompt = 8
        labels = [-100] * (prompt - 1) + ids[prompt:]
        examples.append({"input_ids": ids[:-1], "labels": labels[:length]})
    return examples


def _provider() -> InMemoryProvider:
    return InMemoryProvider(_examples(8, seed=0), _examples(3, seed=1))


SFT_KEYS = ("eval_on_start", "eval_on_end")


def _config(hf_dir, out=None, lora=True, fmt=None, **keys) -> dict:
    """A small run in train.py's YAML layout; with *out*, checkpoints every 2 steps in *fmt* (by default the adapter of
    a LoRA run, the model of a full fine-tune). *keys* set ``training_config`` keys (``max_steps=2``), or
    ``sft_config``'s ``eval_on_start`` and ``eval_on_end``."""
    sft = {"data": {"provider": "in_memory"}}
    if lora:
        sft["lora"] = {"r": 4, "alpha": 8, "target_modules": ["q_proj", "v_proj"]}
    training = {
        "model_source": str(hf_dir),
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


class Record(TrainingCallback):
    def __init__(self) -> None:
        self.events: list[tuple] = []

    def on_step_end(self, trainer, step, *args, **kwargs):
        self.events.append(("step", step, trainer.epoch))

    def on_eval_end(self, trainer, step, eval_loss):
        self.events.append(("eval", step, eval_loss))

    def on_save(self, trainer, step, path):
        self.events.append(("save", step, path))

    def on_train_end(self, trainer):
        self.events.append(("end",))

    def on_setup_error(self, training, exception):
        self.events.append(("setup_error", type(exception).__name__))

    def on_train_error(self, trainer, exception):
        self.events.append(("train_error", str(exception)))

    def of(self, kind: str) -> list[tuple]:
        return [event[1:] for event in self.events if event[0] == kind]


def _run(training: Training, config) -> None:
    try:
        training.setup(config)
        training.train()
    finally:
        training.cleanup()


def _refused_before_a_device_opens(config, error, message, expect_error, dataset=None) -> Record:
    """Set *config* up and expect *error*, reported to ``on_setup_error``, with no device opened."""
    record = Record()
    training = Training([record], dataset=dataset or _provider())
    with expect_error(error, message):
        training.setup(config)
    assert record.events == [("setup_error", error.__name__)] and not training._mesh_open
    training.cleanup()
    return record


# ── Device-free: the config, and a setup that fails before a device opens ──


def test_the_config_is_checked_field_by_field(hf_dir, expect_error):
    with expect_error(ValueError, "set training_config.max_steps or training_config.num_epochs"):
        read_config(_config(hf_dir, max_steps=0))
    config = _config(hf_dir)
    config["transformer_config"]["max_sequence_length"] = 50
    with expect_error(ValueError, r"transformer_config.max_sequence_length \(50\) must be a multiple of 32"):
        read_config(config)
    config = _config(hf_dir)
    _sft(config)["learning_rate"] = 1e-3
    with expect_error(ValueError, "training_config.sft_config.learning_rate: Extra inputs are not permitted"):
        read_config(config)
    with expect_error(ValueError, r"training_config.scheduler_type 'cosine': ttml.training runs \['identity'"):
        read_config(_config(hf_dir, scheduler_type="cosine"))
    with expect_error(ValueError, r"transformer_config.runner_type 'fast': it is one of \['default'"):
        read_config({**_config(hf_dir), "transformer_config": {"runner_type": "fast"}})
    with expect_error(ValueError, "training_config.model_source must name the model"):
        read_config(_config(hf_dir, model_source=None))
    with expect_error(ValueError, "training_config.optimizer must name its type"):
        read_config(_config(hf_dir, optimizer={"lr": 1e-3}))
    with expect_error(ValueError, "training_config has no strategy block: ttml.training runs sft_config"):
        read_config({"training_config": {"max_steps": 2}})
    with expect_error(ValueError, "ttml.training doesn't run GRPO yet"):
        read_config({"training_config": {"grpo_config": {}}})


def test_a_key_the_config_leaves_out_means_what_it_means_to_train_py(hf_dir):
    """``TrainingConfig``'s defaults, as every tool that reads the block has them; the run ends at whichever of
    max_steps and num_epochs comes first."""
    config = _config(hf_dir, max_steps=5, num_epochs=1)
    for key in ("seed", "validation_batch_size", "eval_every"):
        del config["training_config"][key]
    del config["transformer_config"]
    settings = read_config(config)
    assert settings.run.seed == 42 and settings.run.eval_interval == 200
    assert settings.data.validation_batch_size == 1, "half of batch_size"
    assert settings.model.max_sequence_length == 128 and settings.model.runner_type is None
    assert (settings.run.max_steps, settings.run.num_epochs) == (5, 1)
    assert settings.checkpoint is None and settings.precision is None
    clipped = read_config(_config(hf_dir, use_clip_grad_norm=True, clip_grad_norm_max_norm=0.5))
    assert clipped.run.max_grad_norm == 0.5 and settings.run.max_grad_norm == 0.0


def test_the_model_file_gives_the_transformer_config(hf_dir, tmp_path, expect_error):
    """``training_config.model_config`` names a file of it, as in GRPO; its sizes are the checkpoint's to give."""
    (tmp_path / "model.yaml").write_text(
        "transformer_config:\n  model_type: llama\n  runner_type: memory_efficient\n  max_sequence_length: 64\n"
        "  num_blocks: 99\n"
    )
    config = _config(hf_dir, model_config=str(tmp_path / "model.yaml"))
    del config["transformer_config"]
    model = read_config(config).model
    assert (model.model_type, model.runner_type, model.max_sequence_length) == ("llama", "memory_efficient", 64)
    with expect_error(ValueError, "set transformer_config or training_config.model_config, not both"):
        read_config(_config(hf_dir, model_config=str(tmp_path / "model.yaml")))


def test_the_checkpoint_format_is_named_and_suits_the_run(hf_dir, expect_error):
    for lora, fmt in [(True, "peft"), (True, "tt"), (False, "hf"), (False, "tt")]:
        checkpoint = read_config(_config(hf_dir, "out", lora=lora, fmt=fmt)).checkpoint
        assert (checkpoint.format, checkpoint.output_dir, checkpoint.every) == (fmt, "out", 2)
    with expect_error(ValueError, "'peft' writes a LoRA adapter, so it needs training_config.sft_config.lora"):
        read_config(_config(hf_dir, "out", lora=False, fmt="peft"))
    with expect_error(ValueError, "adapters are not merged"):
        read_config(_config(hf_dir, "out", lora=True, fmt="hf"))
    unnamed = _config(hf_dir, "out")
    del _sft(unnamed)["checkpoint"]["format"]
    with expect_error(ValueError, "training_config.sft_config.checkpoint.format: Field required"):
        read_config(unnamed)
    with expect_error(ValueError, "'peft', 'hf' or 'tt'"):
        read_config(_config(hf_dir, "out", fmt="auto"))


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
def test_the_learning_rate_follows_train_pys_schedule(hf_dir, keys):
    train_py = pytest.importorskip("test_train_helpers")  # it imports examples/train/train.py
    total = 8
    ours = lr_lambda(read_config(_config(hf_dir, **keys)).run, total)
    theirs = train_py.build_lr_lambda(
        train_py.TrainingConfig({"training_config": keys}), keys.get("lr_schedule_steps", total)
    )
    assert [ours(step) for step in range(total)] == pytest.approx([theirs(step) for step in range(total)])


def test_a_missing_model_is_refused_before_a_device_opens(hf_dir, expect_error):
    config = _config(hf_dir, model_source="/does/not/exist")
    _refused_before_a_device_opens(config, FileNotFoundError, "is not a directory", expect_error)


def test_a_revision_of_a_local_directory_is_refused(hf_dir, expect_error):
    config = _config(hf_dir)
    _sft(config)["model"] = {"revision": "main"}
    _refused_before_a_device_opens(config, ValueError, "is a local directory", expect_error)


def test_an_unknown_data_provider_is_refused_before_a_device_opens(hf_dir, expect_error):
    training = Training()
    with expect_error(ValueError, "no dataset provider named 'in_memory'"):
        training.setup(_config(hf_dir))
    assert not training._mesh_open
    training.cleanup()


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


def test_a_tensor_parallel_split_the_model_cannot_take_is_refused_before_a_device_opens(hf_dir, expect_error):
    config = {**_config(hf_dir), "device_config": {"mesh_shape": [1, 4], "enable_tp": True}}  # 2 key/value heads
    _refused_before_a_device_opens(config, ValueError, "key/value heads must be divisible by TP size", expect_error)


@pytest.mark.parametrize(
    "device,message",
    [
        ({"enable_fsdp": True}, "LoRA under FSDP isn't supported yet"),
        ({"enable_cp": True}, "doesn't run device_config.enable_cp yet"),
        ({"enable_tp": True, "enable_sp": True}, "doesn't run device_config.enable_sp yet"),
        ({"mesh_shape": [2]}, r"device_config.mesh_shape must be two sizes, got \[2\]"),
    ],
    ids=["lora under fsdp", "context parallel", "sequence parallel", "mesh shape"],
)
def test_parallelism_ttml_training_does_not_run_is_refused_before_a_device_opens(hf_dir, device, message, expect_error):
    config = {**_config(hf_dir), "device_config": {"mesh_shape": [1, 2], **device}}
    _refused_before_a_device_opens(config, ValueError, message, expect_error)


@pytest.mark.parametrize(
    "batches,message",
    [
        ({"batch_size": 3}, r"training_config.batch_size \(3\) must divide by the 2 data-parallel devices"),
        ({"validation_batch_size": 3}, r"training_config.validation_batch_size .* \(3\) must divide by the 2"),
    ],
    ids=["training", "validation"],
)
def test_a_batch_the_data_parallel_devices_cannot_split_is_refused_before_a_device_opens(
    hf_dir, batches, message, expect_error
):
    config = {**_config(hf_dir), "device_config": {"mesh_shape": [1, 2], "enable_ddp": True}}
    config["training_config"].update(batches)
    _refused_before_a_device_opens(config, ValueError, message, expect_error)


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
        "from ttml.training import InMemoryProvider, register_dataset_provider\n"
        "def register():\n"
        f"    register_dataset_provider({name!r}, lambda options, tokenizer, max_len: InMemoryProvider([{{}}]))\n"
    )


def test_plugins_load_from_the_caller_the_environment_and_installed_packages(plugin, monkeypatch):
    from ttml.training import dataset_provider_names

    by_caller = plugin(_registers("by_caller") + "register()\n")  # a module: importing it registers
    by_environment = plugin(_registers("by_environment"))  # a function: calling it registers
    installed = plugin(_registers("installed"))
    entry_point = metadata.EntryPoint(name="bringup", value=f"{installed}:register", group="ttml.training.plugins")
    plugins = importlib.import_module("ttml.training.plugins")
    monkeypatch.setattr(
        plugins.metadata, "entry_points", lambda group: [entry_point] if group == entry_point.group else []
    )
    monkeypatch.setenv("TTML_TRAINING_PLUGINS", f" {by_environment}:register ,")

    loaded = load_plugins([by_caller])
    assert {by_caller, f"{by_environment}:register", f"{installed}:register"} <= set(loaded)
    assert {"by_caller", "by_environment", "installed"} <= set(dataset_provider_names())
    assert load_plugins([by_caller]) == loaded, "each loads once: registering again would raise"
    assert plugins.loaded_plugins()[f"{installed}:register"] == "entry point 'bringup'"


def test_a_plugin_that_fails_to_load_fails_the_setup_naming_itself(hf_dir, plugin, monkeypatch, expect_error):
    broken = plugin("raise ImportError('needs a package this machine lacks')\n")
    with expect_error(PluginError, f"plug-in '{broken}' \\(named by the caller\\) failed to load: needs a package"):
        load_plugins([broken])
    monkeypatch.setenv("TTML_TRAINING_PLUGINS", broken)
    _refused_before_a_device_opens(_config(hf_dir), PluginError, r"\$TTML_TRAINING_PLUGINS", expect_error)


def test_a_model_provider_without_a_huggingface_form_saves_tt_checkpoints_only(
    hf_dir, tmp_path, registries, expect_error
):
    from ttml.training.model import HfModelProvider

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
    _run(Training([record], dataset=_provider()), _config(hf_dir, tmp_path, eval_every=2, max_steps=steps))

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
        assert state["step"] == step and state["val_loss"] == pytest.approx(evals[step]) and state["train_loss"]
        assert state["epoch"] == (step - 1) // 4, "4 batches an epoch"
        assert path == str(tmp_path / f"ckpt-step-{step}")
    adapter = json.loads((tmp_path / "ckpt-step-4" / "adapter_config.json").read_text())
    assert adapter["base_model_name_or_path"] == str(hf_dir) and adapter["r"] == 4


@pytest.mark.requires_device
def test_epochs_run_as_train_py_counts_them_and_the_epoch_comes_from_the_data(hf_dir, tmp_path):
    """4 batches an epoch at 2 a step: 2 epochs are 4 steps, and steps 3 and 4 train on the second epoch."""
    record = Record()
    training = Training([record], dataset=_provider())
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
    _run(training, config)

    assert record.of("step") == [(1, 0), (2, 0), (3, 1), (4, 1)]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["ckpt-step-3", "ckpt-step-4"], "keep_last 2"
    for step in (3, 4):
        assert json.loads((tmp_path / f"ckpt-step-{step}" / "trainer_state.json").read_text())["epoch"] == 1


@pytest.mark.requires_device
def test_the_validation_batch_size_batches_validation_alone(hf_dir):
    """The validation before the first step scores the same tokens however they are batched."""
    by_two, by_three = Record(), Record()
    _run(Training([by_two], dataset=_provider()), _config(hf_dir, max_steps=1, eval_on_end=False))
    config = _config(hf_dir, max_steps=1, eval_on_end=False, validation_batch_size=3)
    _run(Training([by_three], dataset=_provider()), config)
    assert by_three.of("eval")[0][1] == pytest.approx(by_two.of("eval")[0][1], rel=2e-2)


@pytest.mark.requires_device
def test_a_validation_interval_without_validation_data_is_reported(hf_dir, caplog):
    with caplog.at_level(logging.WARNING, logger="ttml.training"):
        _run(Training(dataset=InMemoryProvider(_examples(8, seed=0))), _config(hf_dir, max_steps=1, eval_every=1))
    assert "the data has no validation examples: the run won't validate" in caplog.text


@pytest.mark.requires_device
def test_a_callback_failure_reaches_on_train_error_and_skips_on_train_end(hf_dir, expect_error):
    class Fails(TrainingCallback):
        def on_step_end(self, trainer, step, *args, **kwargs):
            if step == 2:
                raise RuntimeError("cancelled at step 2")

    record = Record()
    training = Training([Fails(), record], dataset=_provider())
    training.setup(_config(hf_dir))
    with expect_error(RuntimeError, "cancelled at step 2"):
        training.train()
    assert ("train_error", "cancelled at step 2") in record.events and ("end",) not in record.events
    training.cleanup()
    training.cleanup()


@pytest.mark.requires_device
def test_one_training_runs_one_config_after_another(hf_dir):
    record = Record()
    training = Training([record], dataset=_provider())
    _run(training, _config(hf_dir, max_steps=1))
    _run(training, _config(hf_dir, lora=False, max_steps=1))
    assert record.events.count(("end",)) == 2


def _canonical(model) -> dict[str, bytes]:
    return {name: array.tobytes() for name, array in dcp.canonical_parameters(model)}


@pytest.mark.requires_device
@pytest.mark.parametrize("accumulation", [1, 2])
def test_a_run_is_the_trainer_built_by_hand(hf_dir, accumulation):
    """Full fine-tuning: the run and SFTTrainer's on the same pieces end on the same weights."""
    from ttml.datasets import InMemoryDataloader, sft_collate_fn
    from ttml.models import from_hf
    from ttml.trainers import SFTConfig, SFTTrainer

    final = {}

    class Keep(TrainingCallback):
        def on_train_end(self, trainer):
            final.update(_canonical(trainer.model))

    _run(
        Training([Keep()], dataset=_provider()),
        _config(
            hf_dir,
            lora=False,
            max_steps=2,
            eval_on_start=False,
            eval_on_end=False,
            gradient_accumulation_steps=accumulation,
        ),
    )

    ttml.open_device_mesh((1, 1))
    try:
        ttml.manual_seed(0)
        np.random.seed(0)
        built = from_hf(hf_dir, max_sequence_length=SEQ)
        loader = InMemoryDataloader(
            _examples(8, seed=0),
            partial(sft_collate_fn, max_seq_len=SEQ, pad_token_id=0, pad_to=SEQ),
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
        assert _canonical(built.model) == final
    finally:
        ttml.autograd.AutoContext.get_instance().reset_graph()
        ttml.close_device_mesh()


@pytest.mark.requires_device
@pytest.mark.parametrize("fmt", ["peft", "tt"], ids=["peft_with_resume_state", "tt"])
def test_a_run_resumes_from_its_last_state(hf_dir, tmp_path, fmt):
    straight = {}

    class Keep(TrainingCallback):
        def __init__(self, into):
            self.into = into

        def on_train_end(self, trainer):
            self.into.update(_canonical(trainer.model))

    def config(out, steps):
        c = _config(hf_dir, out, fmt=fmt, max_steps=steps, eval_on_start=False, eval_on_end=False)
        if fmt != "tt":  # a tt checkpoint is the state
            _sft(c)["checkpoint"]["resume_state"] = True
        return c

    _run(Training([Keep(straight)], dataset=_provider()), config(tmp_path / "straight", 4))
    _run(Training(dataset=_provider()), config(tmp_path / "resumed", 2))
    resumed = {}
    training = Training([Keep(resumed)], dataset=_provider())
    try:
        training.setup(config(tmp_path / "resumed", 4))
        assert training.trainer.step == 2, "picked up the step-2 state"
        training.train()
    finally:
        training.cleanup()
    lora = {name for name in straight if name.endswith(("lora_A", "lora_B"))}
    assert lora and {n: straight[n] for n in lora} == {n: resumed[n] for n in lora}


@pytest.mark.requires_device
def test_a_run_resumes_only_a_state_its_config_matches(hf_dir, tmp_path, expect_error, caplog):
    def config(**keys):
        return _config(hf_dir, tmp_path, fmt="tt", max_steps=2, eval_on_start=False, eval_on_end=False, **keys)

    _run(Training(dataset=_provider()), config())
    rank_8 = config()
    _sft(rank_8)["lora"]["r"] = 8
    for changed, message in [
        (rank_8, r"training_config.sft_config.lora.r: 4 when it was saved, 8 now"),
        (
            config(optimizer={"type": "MorehAdamW", "lr": 1e-3}),
            r"training_config.optimizer.type: 'AdamW' when it was saved, 'MorehAdamW' now",
        ),
        (config(batch_size=4), r"training_config.batch_size: 2 when it was saved, 4 now"),
    ]:
        _refused_before_a_device_opens(changed, ValueError, message, expect_error)

    training = Training(dataset=_provider())
    try:
        with caplog.at_level(logging.WARNING, logger="ttml.training"):
            training.setup(config(optimizer={"type": "AdamW", "lr": 1e-4}))  # its hyperparameters may change
        assert training.trainer.step == 2 and "has nothing left to train" in caplog.text
    finally:
        training.cleanup()


@pytest.mark.requires_device
def test_checkpoints_record_the_trainer_metrics_and_keep_the_best(hf_dir, tmp_path):
    scores = {1: 9.0, 2: 1.0, 3: 2.0, 4: 3.0}

    class Score(TrainingCallback):
        def on_step_end(self, trainer, step, loss, lr):
            trainer.metrics["score"] = scores[step]

    record = Record()
    config = _config(hf_dir, tmp_path, eval_every=2, model_save_interval=1)
    _sft(config)["checkpoint"].update(resume_state=True, keep_last=1, keep_best=1, best_metric="score", best_mode="max")
    _run(Training([Score(), record], dataset=_provider()), config)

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
    with caplog.at_level(logging.WARNING, logger="ttml.training.checkpoint"):
        _run(Training(dataset=_provider()), config)
    warned = [r.getMessage() for r in caplog.records if "best_metric 'scroe' is not a metric" in r.getMessage()]
    assert len(warned) == 1, warned
    assert sorted(p.name for p in tmp_path.iterdir()) == ["ckpt-step-4"], "nothing ranks: only the newest stays"


@pytest.mark.requires_device
def test_a_full_fine_tune_saves_a_huggingface_model(hf_dir, tmp_path):
    _run(Training(dataset=_provider()), _config(hf_dir, tmp_path, lora=False, max_steps=2))
    files = {p.name for p in (tmp_path / "ckpt-step-2").iterdir()}
    assert {"model.safetensors", "config.json", "trainer_state.json"} <= files


@pytest.mark.requires_device
@pytest.mark.parametrize("lora", [True, False], ids=["lora", "full"])
def test_a_tt_checkpoint_is_the_dcp_state_alone(hf_dir, tmp_path, lora):
    _run(Training(dataset=_provider()), _config(hf_dir, tmp_path, lora=lora, fmt="tt", max_steps=2))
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
    training = Training(dataset=_provider())
    try:
        training.setup(config)
        stored = {t.dtype() for t in training.model.parameters().values() if t.get_requires_grad()}
        assert stored == {dtype}, "the dtype each weight is stored in; forward and backward run in bf16"
        training.train()
    finally:
        training.cleanup()


@pytest.mark.requires_device
def test_gradient_checkpointing_trains_as_the_default_runner_does(hf_dir):
    """``transformer_config.runner_type: memory_efficient`` recomputes each block in the backward pass."""
    runners = {"default": ttml.models.RunnerType.Default, "memory_efficient": ttml.models.RunnerType.MemoryEfficient}
    losses: dict[str, list[float]] = {}

    class Losses(TrainingCallback):
        def __init__(self, into: list) -> None:
            self.into = into

        def on_step_end(self, trainer, step, loss, lr):
            self.into.append(loss)

    for runner, expected in runners.items():
        config = _config(hf_dir, lora=False, max_steps=3, eval_on_start=False, eval_on_end=False)
        config["transformer_config"]["runner_type"] = runner
        training = Training([Losses(losses.setdefault(runner, []))], dataset=_provider())
        try:
            training.setup(config)
            assert training.built.base.config.runner_type == expected
            training.train()
        finally:
            training.cleanup()
    assert len(losses["memory_efficient"]) == 3
    assert losses["memory_efficient"] == pytest.approx(losses["default"], rel=1e-2)


PLUGIN = '''
"""A bring-up's plug-in, as its own repository would hold it: the model type and where it is stored, the data, the
loss and the optimizer."""

from dataclasses import replace

import numpy as np

import ttml
from ttml.training import InMemoryProvider, register_dataset_provider, register_model_provider
from ttml.training.model import HfModelProvider
from ttml.training.sft import register_loss
from ttml.models import HfArchitecture, hf_architecture, register_hf_model

calls = []

# A HuggingFace model type ttml doesn't build: Llama's pieces under another name, loaded by the shared loader.
llama = hf_architecture("llama")
register_hf_model(
    "bringup_llama",
    HfArchitecture(
        config=lambda hf_config, max_len, **overrides: llama.config({**hf_config, "model_type": "llama"}, max_len),
        model=llama.model,
        layout=llama.layout,
    ),
)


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
    """Everything outside ttml, loaded through $TTML_TRAINING_PLUGINS: a model type ttml doesn't build, kept in a
    store of the bring-up's, trains on its data with its loss and optimizer, and saves a PEFT adapter."""
    store = tmp_path / "store"
    shutil.copytree(hf_dir, store / "tiny")
    hf_config = json.loads((store / "tiny" / "config.json").read_text())
    (store / "tiny" / "config.json").write_text(json.dumps({**hf_config, "model_type": "bringup_llama"}))
    name = plugin(PLUGIN)
    monkeypatch.setenv("TTML_TRAINING_PLUGINS", name)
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
    _run(Training([record]), config)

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


@pytest.mark.requires_device
def test_a_data_parallel_run_trains_as_one_device_does(hf_dir, fresh_metal_env):
    """Two devices with half of every batch each give the losses one device gives: the collate splits each batch,
    pads the short last validation batch so that it splits too, and the trainer averages the gradients."""

    class Losses(TrainingCallback):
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
    _run(Training([one], dataset=_provider()), _config(hf_dir, max_steps=3))  # batches of 2, 3 validation examples
    config = {**_config(hf_dir, max_steps=3), "device_config": {"mesh_shape": [1, 2], "enable_ddp": True}}
    with fresh_metal_env((1, 2), what="a data-parallel run"):
        _run(Training([two], dataset=_provider()), config)
    assert one.rows == {(2,)} and two.rows == {(1, 1)}, "each of the two devices holds half of every batch"
    assert len(two.train) == 3 and len(two.val) == 2, "three steps, validated before the first and after the last"
    assert two.train == pytest.approx(one.train, rel=2e-2)
    assert two.val == pytest.approx(one.val, rel=2e-2)
