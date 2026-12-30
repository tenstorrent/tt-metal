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


_REAL_ENTRY_POINTS = metadata.entry_points


@pytest.fixture(autouse=True)
def _isolate_plugin_env(monkeypatch):
    monkeypatch.delenv("TTML_JOBS_PLUGINS", raising=False)
    monkeypatch.setattr(
        metadata,
        "entry_points",
        lambda *args, **kwargs: []
        if kwargs.get("group") == "ttml.jobs.plugins"
        else _REAL_ENTRY_POINTS(*args, **kwargs),
    )


@pytest.fixture(scope="module")
def hf_dir(tmp_path_factory):
    from llama_safetensors_helpers import hf_llama

    directory = tmp_path_factory.mktemp("llama")
    hf_llama(directory, tied=False)
    return directory


@pytest.fixture
def registries():
    saved = snapshot_registries()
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
        f"register_dataset_provider({name!r}, _factory)\n"
    )


def test_plugins_load_from_caller_env_and_entry_points_with_extras_dedup(tmp_path, plugin, monkeypatch, expect_error):
    by_caller = plugin(_registers("by_caller"))
    by_env = plugin(_registers("by_environment"))
    installed_a = plugin(_registers("installed_a"))
    installed_b = plugin(_registers("installed_b"))
    real_eps = metadata.entry_points

    def fake_entry_points(*args, **kwargs):
        if kwargs.get("group") != "ttml.jobs.plugins":
            return real_eps(*args, **kwargs)
        # Return unsorted to verify deterministic (name, value) sorting.
        return [
            SimpleNamespace(name="z_plug", value=installed_b, dist=SimpleNamespace(name="my-bringup")),
            SimpleNamespace(name="a_plug", value=f"{installed_a} [extra]", dist=SimpleNamespace(name="my-bringup")),
        ]

    monkeypatch.setattr(metadata, "entry_points", fake_entry_points)
    # Also list the same module without [extra] in $TTML_JOBS_PLUGINS to verify PEP 508 extras dedup.
    monkeypatch.setenv("TTML_JOBS_PLUGINS", f"{by_env}, {installed_a}")

    loaded = load_plugins([by_caller])
    assert [m for m in loaded if m in (installed_a, installed_b)] == [installed_a, installed_b]
    assert {by_caller, by_env, installed_a, installed_b} <= set(loaded)
    assert {"by_caller", "by_environment", "installed_a", "installed_b"} <= set(dataset_provider_names())
    # Idempotent reload does not re-execute registrations.
    assert load_plugins([by_caller]) == loaded

    components = registered_components()
    assert {"strategies", "model_providers", "dataset_providers", "losses", "optimizers"} <= set(components)
    assert "sft" in components["strategies"] and "hf" in components["model_providers"]
    assert {"by_caller", "by_environment", "installed_a", "installed_b"} <= set(components["dataset_providers"])
    assert "cross_entropy" in components["losses"] and "AdamW" in components["optimizers"]

    for bad_iterable in ("not_a_list", {"a": 1}, b"abc", 42):
        with expect_error(TypeError, "iterable of plug-in module names"):
            load_plugins(bad_iterable)  # type: ignore[arg-type]

    # Real importlib.metadata.entry_points discovery from an on-disk *.dist-info/entry_points.txt on sys.path.
    monkeypatch.delenv("TTML_JOBS_PLUGINS", raising=False)
    dist_site = tmp_path / "dist_site"
    dist_site.mkdir()
    real_mod = f"dist_plug_{uuid.uuid4().hex[:8]}"
    (dist_site / f"{real_mod}.py").write_text(_registers("from_real_dist_info"))
    dist_info = dist_site / "my_real_pkg-0.1.0.dist-info"
    dist_info.mkdir()
    (dist_info / "METADATA").write_text("Metadata-Version: 2.1\nName: my-real-pkg\nVersion: 0.1.0\n")
    (dist_info / "entry_points.txt").write_text(f"[ttml.jobs.plugins]\nreal_ep = {real_mod} [extra]\n")
    monkeypatch.syspath_prepend(str(dist_site))
    importlib.invalidate_caches()
    try:
        with monkeypatch.context() as mp:
            mp.setattr(metadata, "entry_points", _REAL_ENTRY_POINTS)
            assert real_mod in load_plugins()
            assert "from_real_dist_info" in dataset_provider_names()
    finally:
        sys.modules.pop(real_mod, None)
        sys.path_importer_cache.pop(str(dist_site), None)

    # Malformed specs (including module:function, relative, trailing/double dots, non-strings) are refused across
    # caller, env, and entry-point sources WITHOUT importing parent packages.
    monkeypatch.setattr(metadata, "entry_points", lambda *a, **kw: [])
    sidefx_pkg = f"sidefx_pkg_{uuid.uuid4().hex[:8]}"
    pkg_dir = tmp_path / "plugins" / sidefx_pkg
    pkg_dir.mkdir(parents=True)
    (pkg_dir / "__init__.py").write_text("raise AssertionError('parent __init__ must not run on malformed spec')\n")
    importlib.invalidate_caches()
    for bad_spec in ("", "   ", "mod:register", ":fn", "mod:", ".foo", f"{sidefx_pkg}.", "a..b", "a b", 123):
        with expect_error(PluginError, "failed to load"):
            load_plugins([bad_spec])  # type: ignore[list-item]
    assert sidefx_pkg not in sys.modules
    with expect_error(PluginError, r"no_such_plugin_xyz.*No module named"):
        load_plugins(["no_such_plugin_xyz"])

    monkeypatch.setenv("TTML_JOBS_PLUGINS", "bad:register")
    with expect_error(PluginError, r"\$TTML_JOBS_PLUGINS.*not 'module:function'"):
        load_plugins()
    monkeypatch.delenv("TTML_JOBS_PLUGINS", raising=False)

    # Malformed entry-point spec with non-None dist.name formats "of <dist_name>".
    monkeypatch.setattr(
        metadata,
        "entry_points",
        lambda *a, **kw: [SimpleNamespace(name="bad_ep", value="bad:register", dist=SimpleNamespace(name="my-bringup"))]
        if kw.get("group") == "ttml.jobs.plugins"
        else [],
    )
    with expect_error(PluginError, r"entry point 'bad_ep' of my-bringup.*not 'module:function'"):
        load_plugins()

    # Entry-point import failures format cleanly when dist is None or dist.name is None.
    broken_ep_mod = plugin("raise RuntimeError('ep load fail')\n")
    for dist_obj in (None, SimpleNamespace(name=None)):
        sys.modules.pop(broken_ep_mod, None)
        monkeypatch.setattr(
            metadata,
            "entry_points",
            lambda *a, _d=dist_obj, **kw: [SimpleNamespace(name="bad_ep", value=broken_ep_mod, dist=_d)]
            if kw.get("group") == "ttml.jobs.plugins"
            else [],
        )
        with expect_error(PluginError, r"entry point 'bad_ep'\) failed to load: ep load fail"):
            load_plugins()
    monkeypatch.setattr(metadata, "entry_points", lambda *a, **kw: [])

    # Partial-load retention: [good, failing] keeps good loaded and failing unloaded; duplicate registration wraps in PluginError.
    good = plugin(_registers("partial_good"))
    failing = plugin("raise RuntimeError('mid-batch boom')\n")
    with expect_error(PluginError, rf"{failing}.*mid-batch boom"):
        load_plugins([good, failing])
    assert good in sys.modules and failing not in sys.modules
    assert load_plugins([good]) == [good]
    assert "partial_good" in dataset_provider_names()

    dup_second = plugin(_registers("partial_good"))
    with expect_error(PluginError, r"already registered"):
        load_plugins([dup_second])

    # Registry and strategy lookup errors mention ttml.jobs.plugins cleanly.
    from ttml.jobs.model import _MODEL_PROVIDERS
    from ttml.jobs.strategies import get_strategy

    with expect_error(ValueError, r"a plug-in can register more \(see ttml\.jobs\.plugins\)"):
        _MODEL_PROVIDERS.get("missing_provider_xyz")
    with expect_error(ValueError, r"ttml\.jobs\.plugins"):
        get_strategy("missing_strategy_xyz")


def test_a_plugin_failure_reaches_on_setup_error_and_reentrant_plugin_loads_once(plugin, monkeypatch, expect_error):
    broken = plugin("raise RuntimeError('boom on import')\n")
    monkeypatch.setenv("TTML_JOBS_PLUGINS", broken)
    refused_before_device(job_config(), PluginError, rf"{broken}.*boom on import", expect_error)

    # Re-entrant plug-in calling read_config() on import does not recurse or double-register.
    monkeypatch.delenv("TTML_JOBS_PLUGINS", raising=False)
    reentrant = plugin(
        "from types import SimpleNamespace\n"
        "from ttml.jobs import read_config, register_strategy\n"
        "calls = 0\n"
        "calls += 1\n"
        "read_config({'training_config': {'max_steps': 1, 'optimizer': {'type': 'AdamW', 'lr': 1e-3}, "
        "'sft_config': {'data': {'provider': 'x'}, 'model': {'provider': 'custom'}}}})\n"
        "register_strategy(SimpleNamespace(\n"
        "    name='reentrant_strat', config_key='reentrant_config',\n"
        "    read_config=lambda c: SimpleNamespace(strategy='reentrant_strat'),\n"
        "    resume_identity=lambda c: {}, prepare=lambda c, dataset=None: None, build_trainer=lambda *a: None,\n"
        "))\n"
    )
    monkeypatch.setenv("TTML_JOBS_PLUGINS", reentrant)
    # Empty training_config still triggers load_plugins() so plug-in strategy keys appear in the error message.
    with expect_error(ValueError, "reentrant_config"):
        read_config({"training_config": {}})
    assert read_config({"training_config": {"reentrant_config": {}}}).strategy == "reentrant_strat"
    assert sys.modules[reentrant].calls == 1

    # Plug-in registering grpo_config overrides the unregistered-GRPO refusal in standalone read_config().
    grpo_plug = plugin(
        "from types import SimpleNamespace\n"
        "from ttml.jobs import register_strategy\n"
        "register_strategy(SimpleNamespace(\n"
        "    name='custom_grpo', config_key='grpo_config',\n"
        "    read_config=lambda c: SimpleNamespace(strategy='custom_grpo'),\n"
        "    resume_identity=lambda c: {}, prepare=lambda c, dataset=None: None, build_trainer=lambda *a: None,\n"
        "))\n"
    )
    monkeypatch.setenv("TTML_JOBS_PLUGINS", grpo_plug)
    assert read_config({"training_config": {"grpo_config": {}}}).strategy == "custom_grpo"

    # TrainingJob.setup(config) loads plug-ins before resolving and preparing a plug-in strategy.
    strategy_plug = plugin(
        "from types import SimpleNamespace\n"
        "from ttml.jobs import register_strategy\n"
        "prepared_called = []\n"
        "def _prepare(cfg, *, dataset=None):\n"
        "    prepared_called.append(cfg)\n"
        "    raise ValueError('reached plugin strategy prepare')\n"
        "register_strategy(SimpleNamespace(\n"
        "    name='plugin_strat', config_key='plugin_config',\n"
        "    read_config=lambda c: SimpleNamespace(strategy='plugin_strat'),\n"
        "    resume_identity=lambda c: {}, prepare=_prepare, build_trainer=lambda *a: None,\n"
        "))\n"
    )
    monkeypatch.setenv("TTML_JOBS_PLUGINS", strategy_plug)
    refused_before_device(
        {"training_config": {"plugin_config": {}}}, ValueError, "reached plugin strategy prepare", expect_error
    )
    assert len(sys.modules[strategy_plug].prepared_called) == 1

    # Direct import re-entering load_plugins() racing with concurrent load_plugins() does not deadlock (CPython
    # per-module import lock handles synchronization without an external Event cycle).
    monkeypatch.delenv("TTML_JOBS_PLUGINS", raising=False)
    raced_direct = plugin(
        "import time\n"
        "from ttml.jobs import load_plugins\n"
        "time.sleep(0.02)\n"
        "load_plugins([__name__])\n"
        "ran = True\n"
    )
    barrier = threading.Barrier(2)
    race_errors: list[BaseException] = []

    def _direct_import():
        try:
            barrier.wait(timeout=5.0)
            importlib.import_module(raced_direct)
        except BaseException as exc:
            race_errors.append(exc)

    def _via_load_plugins():
        try:
            barrier.wait(timeout=5.0)
            load_plugins([raced_direct])
        except BaseException as exc:
            race_errors.append(exc)

    t_imp = threading.Thread(target=_direct_import)
    t_load = threading.Thread(target=_via_load_plugins)
    t_imp.start()
    t_load.start()
    t_imp.join(timeout=5.0)
    t_load.join(timeout=5.0)
    assert not t_imp.is_alive() and not t_load.is_alive(), "import/load_plugins AB-BA deadlock"
    assert not race_errors and sys.modules[raced_direct].ran is True

    # Two threads racing to load the same slow plug-in module execute it once.
    slow_plug = plugin(
        "import time\n"
        "from ttml.jobs import EmptyOptions, InMemoryProvider, register_dataset_provider\n"
        "calls = 0\n"
        "def _raced(*a):\n"
        "    return InMemoryProvider([{}])\n"
        "_raced.Options = EmptyOptions\n"
        "time.sleep(0.02)\n"
        "calls += 1\n"
        "register_dataset_provider('raced_ds', _raced)\n"
    )
    results: list[list[str]] = []
    errors: list[BaseException] = []

    def _race():
        try:
            results.append(load_plugins([slow_plug]))
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=_race) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5.0)
        assert not t.is_alive()
    assert not errors and len(results) == 2 and sys.modules[slow_plug].calls == 1
    assert all(slow_plug in r for r in results)

    # Re-entrant load_plugins() followed by a later import error must leave the module unloaded and fail again.
    reentrant_fail = plugin(
        "from ttml.jobs import load_plugins\nload_plugins([__name__])\nraise RuntimeError('late boom')\n"
    )
    with expect_error(PluginError, rf"{reentrant_fail}.*late boom"):
        load_plugins([reentrant_fail])
    assert reentrant_fail not in sys.modules
    with expect_error(PluginError, rf"{reentrant_fail}.*late boom"):
        load_plugins([reentrant_fail])

    # A second thread racing with a plug-in that re-enters load_plugins() BEFORE registering must still wait on
    # CPython's module import lock until the registration finishes (not skip import via premature _loaded entry).
    reentrant_gate = threading.Event()
    reentrant_release = threading.Event()
    reentrant_waiter = plugin(
        "from ttml.jobs import EmptyOptions, InMemoryProvider, load_plugins, register_dataset_provider\n"
        "def _late_ds(*a):\n"
        "    return InMemoryProvider([{}])\n"
        "_late_ds.Options = EmptyOptions\n"
        "load_plugins([__name__])\n"
        f"import sys as _sys\n"
        f"_t = _sys.modules[{__name__!r}]\n"
        "_t._REENTRANT_GATE.set()\n"
        "_t._REENTRANT_RELEASE.wait(timeout=5.0)\n"
        "register_dataset_provider('after_reentrant_wait', _late_ds)\n"
    )
    monkeypatch.setattr(sys.modules[__name__], "_REENTRANT_GATE", reentrant_gate, raising=False)
    monkeypatch.setattr(sys.modules[__name__], "_REENTRANT_RELEASE", reentrant_release, raising=False)
    waiter_saw: list[bool] = []
    waiter_errs: list[BaseException] = []

    def _loader():
        try:
            load_plugins([reentrant_waiter])
        except BaseException as exc:
            waiter_errs.append(exc)

    def _observer():
        try:
            assert reentrant_gate.wait(timeout=5.0)
            load_plugins([reentrant_waiter])
            waiter_saw.append("after_reentrant_wait" in dataset_provider_names())
        except BaseException as exc:
            waiter_errs.append(exc)

    t_loader = threading.Thread(target=_loader)
    t_obs = threading.Thread(target=_observer)
    t_loader.start()
    t_obs.start()
    assert reentrant_gate.wait(timeout=5.0)
    # Give observer thread a brief window to hit load_plugins() while t_loader is parked post-reentry.
    import time

    time.sleep(0.05)
    assert not waiter_saw, "observer must still be waiting on module import lock before registration completes"
    reentrant_release.set()
    t_loader.join(timeout=5.0)
    t_obs.join(timeout=5.0)
    assert not t_loader.is_alive() and not t_obs.is_alive()
    assert not waiter_errs and waiter_saw == [True]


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
