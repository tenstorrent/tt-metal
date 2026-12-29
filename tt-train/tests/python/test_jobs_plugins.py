# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Plug-in discovery for ``ttml.jobs``: installed package entry points, ``$TTML_JOBS_PLUGINS``, caller-supplied specs,
re-entrancy, error reporting, and end-to-end external bring-up plug-in execution."""

from __future__ import annotations

import importlib
import json
import math
import shutil
import sys
import threading
import uuid
from importlib import metadata
from types import SimpleNamespace

import numpy as np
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
    monkeypatch.setattr(metadata, "entry_points", lambda *, group=None: [])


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
        importlib.invalidate_caches()
        names.append(name)
        return name

    yield write
    for name in names:
        sys.modules.pop(name, None)
    sys.path_importer_cache.pop(str(directory), None)


def _registers(name: str) -> str:
    return (
        "from ttml.jobs import EmptyOptions, InMemoryProvider, register_dataset_provider\n"
        "def _factory(options, tokenizer, max_len):\n"
        "    return InMemoryProvider([{}])\n"
        "_factory.Options = EmptyOptions\n"
        "def register():\n"
        f"    register_dataset_provider({name!r}, _factory)\n"
    )


def test_plugins_load_from_caller_env_and_entry_points_with_extras_dedup(plugin, monkeypatch, expect_error):
    by_caller = plugin(_registers("by_caller") + "register()\n")
    by_env = plugin(_registers("by_environment"))
    installed_a = plugin(_registers("installed_a"))
    installed_b = plugin(_registers("installed_b"))
    dotted = plugin(
        "from ttml.jobs import EmptyOptions, InMemoryProvider, register_dataset_provider\n"
        "def _dot_factory(*a):\n"
        "    return InMemoryProvider([{}])\n"
        "_dot_factory.Options = EmptyOptions\n"
        "class Holder:\n"
        "    @staticmethod\n"
        "    def register():\n"
        "        register_dataset_provider('by_dotted', _dot_factory)\n"
    )
    not_callable = plugin("CONST = 42\n")
    ep_order: list[str] = []

    def fake_entry_points(*, group):
        if group != "ttml.jobs.plugins":
            return []
        # Return unsorted to verify deterministic (name, value) sorting.
        return [
            SimpleNamespace(
                name="z_plug",
                value=f"{installed_b}:register",
                dist=SimpleNamespace(name="my-bringup"),
                load=lambda: (ep_order.append("z_plug"), importlib.import_module(installed_b).register)[1],
            ),
            SimpleNamespace(
                name="a_plug",
                value=f"{installed_a}:register [extra]",
                dist=SimpleNamespace(name="my-bringup"),
                load=lambda: (ep_order.append("a_plug"), importlib.import_module(installed_a).register)[1],
            ),
        ]

    monkeypatch.setattr(metadata, "entry_points", fake_entry_points)
    # Also list the same spec without [extra] in $TTML_JOBS_PLUGINS to verify PEP 508 extras dedup (no double register).
    monkeypatch.setenv("TTML_JOBS_PLUGINS", f"{by_env}:register, {installed_a}:register")

    loaded = load_plugins([by_caller, f"{dotted}:Holder.register"])
    assert ep_order == ["a_plug", "z_plug"]
    assert {by_caller, f"{dotted}:Holder.register", f"{by_env}:register", f"{installed_a}:register"} <= set(loaded)
    assert {"by_caller", "by_dotted", "by_environment", "installed_a", "installed_b"} <= set(dataset_provider_names())
    # Idempotent reload does not re-execute registrations.
    assert load_plugins([by_caller]) == loaded

    components = registered_components()
    assert {"strategies", "model_providers", "dataset_providers", "losses", "optimizers"} <= set(components)
    assert "sft" in components["strategies"] and "hf" in components["model_providers"]
    assert {"by_caller", "by_dotted", "by_environment", "installed_a", "installed_b"} <= set(
        components["dataset_providers"]
    )
    assert "cross_entropy" in components["losses"] and "AdamW" in components["optimizers"]

    with expect_error(PluginError, r"neither a module nor a function"):
        load_plugins([f"{not_callable}:CONST"])
    with expect_error(TypeError, "iterable of plug-in specs"):
        load_plugins("not_a_list")  # type: ignore[arg-type]

    # Malformed specs are refused with PluginError across caller, env, and entry-point sources.
    monkeypatch.delenv("TTML_JOBS_PLUGINS", raising=False)
    monkeypatch.setattr(metadata, "entry_points", lambda *, group=None: [])
    for bad_spec in ("", "   ", ":fn", "mod:", "mod:a:b", "mod:a..b", "mod:.a", "mod:a.", 123):
        with expect_error(PluginError, "failed to load"):
            load_plugins([bad_spec])  # type: ignore[list-item]
    monkeypatch.setenv("TTML_JOBS_PLUGINS", "bad:spec:extra")
    with expect_error(PluginError, r"\$TTML_JOBS_PLUGINS"):
        load_plugins()
    monkeypatch.delenv("TTML_JOBS_PLUGINS", raising=False)

    # Entry-point failures format cleanly when dist is None or dist.name is None.
    for dist_obj in (None, SimpleNamespace(name=None)):
        monkeypatch.setattr(
            metadata,
            "entry_points",
            lambda *, group=None, _d=dist_obj: [
                SimpleNamespace(
                    name="bad_ep",
                    value="broken_ep:register",
                    dist=_d,
                    load=lambda: (_ for _ in ()).throw(RuntimeError("ep load fail")),
                )
            ],
        )
        with expect_error(PluginError, r"entry point 'bad_ep'\) failed to load: ep load fail"):
            load_plugins()
    monkeypatch.setattr(metadata, "entry_points", lambda *, group=None: [])

    # Partial-load retention: [good, failing] keeps good loaded and failing unloaded; duplicate registration wraps in PluginError.
    good = plugin(_registers("partial_good"))
    failing = plugin("raise RuntimeError('mid-batch boom')\n")
    with expect_error(PluginError, rf"{failing}.*mid-batch boom"):
        load_plugins([f"{good}:register", failing])
    loaded_after = load_plugins()
    assert f"{good}:register" in loaded_after and failing not in loaded_after
    assert "partial_good" in dataset_provider_names()

    dup_second = plugin(_registers("partial_good"))
    with expect_error(PluginError, r"already registered"):
        load_plugins([f"{dup_second}:register"])


def test_a_plugin_failure_reaches_on_setup_error_and_reentrant_plugin_loads_once(plugin, monkeypatch, expect_error):
    broken = plugin("raise RuntimeError('boom on import')\n")
    monkeypatch.setenv("TTML_JOBS_PLUGINS", broken)
    refused_before_device(job_config(), PluginError, rf"{broken}.*boom on import", expect_error)

    # Re-entrant plug-in calling read_config() inside register() does not recurse or double-register.
    monkeypatch.delenv("TTML_JOBS_PLUGINS", raising=False)
    reentrant = plugin(
        "from types import SimpleNamespace\n"
        "from ttml.jobs import read_config, register_strategy\n"
        "calls = 0\n"
        "def register():\n"
        "    global calls\n"
        "    calls += 1\n"
        "    read_config({'training_config': {'max_steps': 1, 'optimizer': {'type': 'AdamW', 'lr': 1e-3}, "
        "'sft_config': {'data': {'provider': 'x'}, 'model': {'provider': 'custom'}}}})\n"
        "    register_strategy(SimpleNamespace(\n"
        "        name='reentrant_strat', config_key='reentrant_config',\n"
        "        read_config=lambda c: SimpleNamespace(strategy='reentrant_strat'),\n"
        "        resume_identity=lambda c: {}, prepare=lambda c, dataset=None: None, build_trainer=lambda *a: None,\n"
        "    ))\n"
    )
    monkeypatch.setenv("TTML_JOBS_PLUGINS", f"{reentrant}:register")
    # Empty training_config still triggers load_plugins() so plug-in strategy keys appear in the error message.
    with expect_error(ValueError, "reentrant_config"):
        read_config({"training_config": {}})
    assert read_config({"training_config": {"reentrant_config": {}}}).strategy == "reentrant_strat"
    assert sys.modules[reentrant].calls == 1

    # TrainingJob.setup(pre_parsed_settings) loads plug-ins before looking up the strategy.
    preparsed_plug = plugin(
        "from types import SimpleNamespace\n"
        "from ttml.jobs import register_strategy\n"
        "prepared_called = []\n"
        "def _prepare(cfg, *, dataset=None):\n"
        "    prepared_called.append(cfg)\n"
        "    raise ValueError('reached plugin strategy prepare')\n"
        "register_strategy(SimpleNamespace(\n"
        "    name='preparsed_strat', config_key='preparsed_config',\n"
        "    read_config=lambda c: SimpleNamespace(strategy='preparsed_strat'),\n"
        "    resume_identity=lambda c: {}, prepare=_prepare, build_trainer=lambda *a: None,\n"
        "))\n"
    )
    monkeypatch.setenv("TTML_JOBS_PLUGINS", preparsed_plug)
    refused_before_device(
        {"training_config": {"preparsed_config": {}}}, ValueError, "reached plugin strategy prepare", expect_error
    )
    assert len(sys.modules[preparsed_plug].prepared_called) == 1

    # Concurrent loading of independent plug-ins does not deadlock when a plug-in spawns a worker calling load_plugins.
    monkeypatch.delenv("TTML_JOBS_PLUGINS", raising=False)
    helper_plug = plugin(_registers("from_worker_thread"))
    spawner_plug = plugin(
        "import threading\n"
        "from ttml.jobs import load_plugins\n"
        "worker_errors = []\n"
        "def register():\n"
        "    def _work():\n"
        "        try:\n"
        f"            load_plugins([{helper_plug + ':register'!r}])\n"
        "        except BaseException as exc:\n"
        "            worker_errors.append(exc)\n"
        "    t = threading.Thread(target=_work)\n"
        "    t.start()\n"
        "    t.join(timeout=5.0)\n"
        "    assert not t.is_alive(), 'deadlock waiting on plugins._lock across thread boundary'\n"
    )
    load_plugins([f"{spawner_plug}:register"])
    assert not sys.modules[spawner_plug].worker_errors
    assert "from_worker_thread" in dataset_provider_names()

    # Two threads racing to load the same spec wait on its completion event and execute it once.
    slow_plug = plugin(
        "import time\n"
        "from ttml.jobs import EmptyOptions, InMemoryProvider, register_dataset_provider\n"
        "calls = 0\n"
        "def _raced(*a):\n"
        "    return InMemoryProvider([{}])\n"
        "_raced.Options = EmptyOptions\n"
        "def register():\n"
        "    global calls\n"
        "    time.sleep(0.02)\n"
        "    calls += 1\n"
        "    register_dataset_provider('raced_ds', _raced)\n"
    )
    results: list[list[str]] = []
    errors: list[BaseException] = []

    def _race():
        try:
            results.append(load_plugins([f"{slow_plug}:register"]))
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=_race) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5.0)
        assert not t.is_alive()
    assert not errors and len(results) == 2 and sys.modules[slow_plug].calls == 1
    assert all(f"{slow_plug}:register" in r for r in results)


PLUGIN = '''
"""External bring-up plug-in providing model store, dataset, loss, and optimizer."""

from dataclasses import replace

import numpy as np

import ttml
from ttml.jobs import Block, InMemoryProvider, register_dataset_provider, register_loss, register_model_provider
from ttml.jobs.model import HfModelProvider

calls = []


class StoreOptions(Block):
    root: str


class Store(HfModelProvider):
    Options = StoreOptions

    def __init__(self, settings, mesh):
        calls.append(("model", settings.name, settings.options.model_dump()))
        located = replace(settings, name=f"{settings.options.root}/{settings.name}", options={})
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


class ExamplesOptions(Block):
    train: int
    validation: int


def examples(options, tokenizer, max_sequence_length):
    calls.append(("data", options.model_dump()))
    return InMemoryProvider(_examples(options.train, 0), _examples(options.validation, 1))


examples.Options = ExamplesOptions
register_dataset_provider("bringup_examples", examples)


class ScaledLossOptions(Block):
    scale: float = 1.0


def scaled_cross_entropy(options, context):
    calls.append(("loss", options.model_dump(), type(context.model).__name__))

    def loss(logits, batch):
        calls.append(("loss_call",))
        tokens = ttml.parallel.cross_entropy_loss(logits, batch.labels, ttml.ops.ReduceType.NONE) * batch.loss_mask
        return ttml.ops.binary.mul(ttml.ops.unary.mean(tokens), float(options.scale))

    return loss


scaled_cross_entropy.Options = ScaledLossOptions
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
    assert len(record.step_losses) == 2 and all(math.isfinite(v) and v > 0 for v in record.step_losses.values())
    eval_losses = [v for _, v in record.of("eval")]
    assert len(eval_losses) == 2 and all(math.isfinite(v) and v > 0 for v in eval_losses)
    ckpt_dir = tmp_path / "out" / "ckpt-step-2"
    adapter = json.loads((ckpt_dir / "adapter_config.json").read_text())
    assert adapter["base_model_name_or_path"] == "tiny" and adapter["r"] == 4
    from safetensors.numpy import load_file

    weights = load_file(str(ckpt_dir / "adapter_model.safetensors"))
    assert weights and all(np.all(np.isfinite(arr.astype(np.float32))) for arr in weights.values())
    assert any(np.max(np.abs(arr.astype(np.float32))) > 0 for k, arr in weights.items() if "lora_B" in k)
