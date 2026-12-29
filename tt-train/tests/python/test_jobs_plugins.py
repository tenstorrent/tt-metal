# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Plug-in discovery for ``ttml.jobs``: installed package entry points, ``$TTML_JOBS_PLUGINS``, caller-supplied specs,
re-entrancy, error reporting, and end-to-end external bring-up plug-in execution."""

from __future__ import annotations

import importlib
import json
import shutil
import sys
import uuid
from importlib import metadata
from types import SimpleNamespace

import pytest

from jobs_test_helpers import (
    SEQ,
    Record,
    job_config,
    refused_before_device,
    restore_registries,
    run_job,
    snapshot_registries,
)
from ttml.jobs import (
    PluginError,
    TrainingJob,
    dataset_provider_names,
    load_plugins,
    read_config,
    registered_components,
)


@pytest.fixture(scope="module", autouse=True)
def _no_open_device(release_metal_env):
    release_metal_env()
    yield
    release_metal_env()


@pytest.fixture(autouse=True)
def _isolate_plugin_env(monkeypatch):
    monkeypatch.delenv("TTML_JOBS_PLUGINS", raising=False)


@pytest.fixture(scope="module")
def hf_dir(tmp_path_factory):
    from llama_safetensors_helpers import hf_llama

    directory = tmp_path_factory.mktemp("llama")
    hf_llama(directory, tied=False)
    return directory


@pytest.fixture
def registries():
    saved = snapshot_registries(include_plugins=True)
    yield
    restore_registries(saved)


@pytest.fixture
def plugin(tmp_path, monkeypatch, registries):
    directory = tmp_path / "plugins"
    directory.mkdir()
    monkeypatch.syspath_prepend(str(directory))
    names: list[str] = []

    def write(source: str) -> str:
        name = f"bringup_{uuid.uuid4().hex[:8]}"
        (directory / f"{name}.py").write_text(source)
        names.append(name)
        return name

    yield write
    for name in names:
        sys.modules.pop(name, None)


def _registers(name: str) -> str:
    return (
        "from ttml.jobs import InMemoryProvider, register_dataset_provider\n"
        "def register():\n"
        f"    register_dataset_provider({name!r}, lambda options, tokenizer, max_len: InMemoryProvider([{{}}]))\n"
    )


def test_plugins_load_from_caller_env_and_entry_points_with_extras_dedup(plugin, monkeypatch, expect_error):
    by_caller = plugin(_registers("by_caller") + "register()\n")
    by_env = plugin(_registers("by_environment"))
    installed = plugin(_registers("installed"))
    not_callable = plugin("CONST = 42\n")

    def fake_entry_points(*, group):
        if group != "ttml.jobs.plugins":
            return []
        ep = SimpleNamespace(
            name="installed_plug",
            value=f"{installed}:register [extra]",
            dist=SimpleNamespace(name="my-bringup"),
            load=lambda: importlib.import_module(installed).register,
        )
        return [ep]

    monkeypatch.setattr(metadata, "entry_points", fake_entry_points)
    # Also list the same spec without [extra] in $TTML_JOBS_PLUGINS to verify PEP 508 extras dedup (no double register).
    monkeypatch.setenv("TTML_JOBS_PLUGINS", f"{by_env}:register, {installed}:register")

    loaded = load_plugins([by_caller])
    assert {by_caller, f"{by_env}:register", f"{installed}:register"} <= set(loaded)
    assert {"by_caller", "by_environment", "installed"} <= set(dataset_provider_names())
    # Idempotent reload does not re-execute registrations.
    assert load_plugins([by_caller]) == loaded

    components = registered_components()
    assert "sft" in components["strategies"] and "hf" in components["model_providers"]
    assert "cross_entropy" in components["losses"] and "AdamW" in components["optimizers"]

    with expect_error(PluginError, r"neither a module nor a function"):
        load_plugins([f"{not_callable}:CONST"])
    with expect_error(TypeError, "iterable of plug-in specs"):
        load_plugins("not_a_list")  # type: ignore[arg-type]


def test_a_plugin_failure_reaches_on_setup_error_and_reentrant_plugin_loads_once(plugin, monkeypatch, expect_error):
    broken = plugin("raise RuntimeError('boom on import')\n")
    monkeypatch.setenv("TTML_JOBS_PLUGINS", broken)
    refused_before_device(job_config(), PluginError, rf"{broken}.*boom on import", expect_error)

    # Re-entrant plug-in calling read_config() inside register() does not recurse or double-register.
    monkeypatch.delenv("TTML_JOBS_PLUGINS", raising=False)
    reentrant = plugin(
        "from types import SimpleNamespace\n"
        "from ttml.jobs import load_plugins, register_strategy\n"
        "calls = 0\n"
        "def register():\n"
        "    global calls\n"
        "    calls += 1\n"
        "    load_plugins()\n"
        "    register_strategy(SimpleNamespace(\n"
        "        name='reentrant_strat', config_key='reentrant_config',\n"
        "        read_config=lambda c: SimpleNamespace(strategy='reentrant_strat'),\n"
        "        resume_identity=lambda c: {}, prepare=lambda c, dataset=None: None, build_trainer=lambda *a: None,\n"
        "    ))\n"
    )
    monkeypatch.setenv("TTML_JOBS_PLUGINS", f"{reentrant}:register")
    assert read_config({"training_config": {"reentrant_config": {}}}).strategy == "reentrant_strat"
    assert sys.modules[reentrant].calls == 1


PLUGIN = '''
"""External bring-up plug-in providing model store, dataset, loss, and optimizer."""

from dataclasses import replace

import numpy as np

import ttml
from ttml.jobs import InMemoryProvider, register_dataset_provider, register_loss, register_model_provider
from ttml.jobs.model import HfModelProvider

calls = []


class Store(HfModelProvider):
    Options = None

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
    """Everything outside ttml loaded via $TTML_JOBS_PLUGINS trains and saves a PEFT adapter."""
    store = tmp_path / "store"
    shutil.copytree(hf_dir, store / "tiny")
    name = plugin(PLUGIN)
    monkeypatch.setenv("TTML_JOBS_PLUGINS", name)
    cfg = {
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
    run_job(TrainingJob([record]), cfg)

    calls = sys.modules[name].calls
    assert [call for call in calls if call[0] != "loss_call"] == [
        ("model", "tiny", {"root": str(store)}),
        ("data", {"train": 8, "validation": 3}),
        ("loss", {"scale": 2.0}, "LoraModel"),
        ("optimizer", {"type": "BringupAdamW", "lr": 1e-3}),
    ]
    assert calls.count(("loss_call",)) == 2 + 2 * 2 and record.of("end") == [()]
    adapter = json.loads((tmp_path / "out" / "ckpt-step-2" / "adapter_config.json").read_text())
    assert adapter["base_model_name_or_path"] == "tiny" and adapter["r"] == 4
