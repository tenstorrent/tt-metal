# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Plug-ins: components from outside ttml (a bring-up's repository, a service's) that a config can then name.

A plug-in is a module that registers components when it is imported, or a function that registers them when called:

- a training strategy (including fused/specialized trainers): ``ttml.jobs.register_strategy``;
- how a model is provided: ``ttml.jobs.register_model_provider``;
- a dataset: ``ttml.jobs.register_dataset_provider``;
- a loss: ``ttml.jobs.register_loss``;
- an optimizer: ``ttml.optimizers.register_optimizer``.

``load_plugins`` loads them from three places, each plug-in once per process:

- the entry points of installed packages in the ``ttml.jobs.plugins`` group, so that installing the package (in a
  service's image, say) is all it takes::

      # the plug-in package's pyproject.toml
      [project.entry-points."ttml.jobs.plugins"]
      my_bringup = "my_bringup.ttml_plugin"   # a module; "my_bringup.ttml_plugin:register" names a function in it

- ``$TTML_JOBS_PLUGINS``: ``module`` or ``module:function`` entries, comma-separated, for code on ``sys.path``
  that isn't installed;
- the ones a caller names: ``load_plugins(["my_bringup.ttml_plugin"])``, ``--plugin`` on the command line.

``TrainingJob.setup`` loads them before anything else, so a plug-in that fails to load fails the setup, naming itself,
and every name a config uses is looked up before a device opens.
"""

from __future__ import annotations

import importlib
import inspect
import os
import threading
from collections.abc import Iterable, Iterator
from importlib import metadata
from typing import Any, Callable

from ttml.common.utils import NON_SEQ_ITERABLES

ENTRY_POINT_GROUP = "ttml.jobs.plugins"
ENVIRONMENT_VARIABLE = "TTML_JOBS_PLUGINS"

_loaded: dict[str, str] = {}  # plug-in -> where it was named
_in_progress: dict[str, tuple[int, threading.Event]] = {}  # spec -> (owner_tid, done_event)
_lock = threading.Lock()


class PluginError(ImportError):
    """A plug-in that failed to load."""


def _normalize_spec(raw: object) -> str:
    """Normalize a ``module`` or ``module:attr`` spec, rejecting blank or malformed entries."""
    if not isinstance(raw, str):
        raise TypeError(f"plug-in spec must be a string, got {type(raw).__name__}")
    spec = raw.strip()
    if not spec:
        raise ValueError("plug-in spec must be a non-empty 'module' or 'module:function' string")
    if ":" not in spec:
        return spec
    module_name, _, attribute = spec.partition(":")
    module_name = module_name.strip()
    attribute = attribute.strip()
    if not module_name or not attribute or ":" in attribute or any(not part for part in attribute.split(".")):
        raise ValueError(f"invalid plug-in spec {raw!r}: expected 'module' or 'module:function'")
    return f"{module_name}:{attribute}"


def _import(spec: str) -> Callable[[], object]:
    """A loader of normalized *spec*, ``module`` or ``module:function``."""

    def load() -> object:
        module_name, sep, attribute = spec.partition(":")
        target: object = importlib.import_module(module_name)
        if sep:
            for part in attribute.split("."):
                target = getattr(target, part)
        return target

    return load


def _entry_point_spec(entry_point: Any) -> str:
    """Normalize an entry point's ``value`` spec, stripping any PEP 508 ``[extras]`` suffix."""
    raw = entry_point.value
    if isinstance(raw, str) and "[" in raw and raw.rstrip().endswith("]"):
        raw = raw.split("[", 1)[0]
    return _normalize_spec(raw)


def _named(modules: Iterable[str]) -> Iterator[tuple[str, str, Callable]]:
    if isinstance(modules, NON_SEQ_ITERABLES) or not isinstance(modules, Iterable):
        raise TypeError(f"modules must be an iterable of plug-in specs, not {type(modules).__name__}")
    entry_points = sorted(
        metadata.entry_points(group=ENTRY_POINT_GROUP),
        key=lambda ep: (getattr(ep, "name", ""), str(getattr(ep, "value", ""))),
    )
    for entry_point in entry_points:
        dist = getattr(entry_point, "dist", None)
        dist_name = getattr(dist, "name", None)
        source = f"entry point {entry_point.name!r}" + (f" of {dist_name}" if dist_name else "")
        try:
            spec = _entry_point_spec(entry_point)
        except (TypeError, ValueError) as error:
            raise PluginError(
                f"the ttml.jobs plug-in {entry_point.value!r} ({source}) failed to load: {error}"
            ) from error
        yield spec, source, entry_point.load
    for raw in os.environ.get(ENVIRONMENT_VARIABLE, "").split(","):
        if raw.strip():
            try:
                spec = _normalize_spec(raw)
            except (TypeError, ValueError) as error:
                raise PluginError(
                    f"the ttml.jobs plug-in {raw!r} (${ENVIRONMENT_VARIABLE}) failed to load: {error}"
                ) from error
            yield spec, f"${ENVIRONMENT_VARIABLE}", _import(spec)
    for raw in modules:
        try:
            spec = _normalize_spec(raw)
        except (TypeError, ValueError) as error:
            raise PluginError(f"the ttml.jobs plug-in {raw!r} (named by the caller) failed to load: {error}") from error
        yield spec, "named by the caller", _import(spec)


def load_plugins(modules: Iterable[str] = ()) -> list[str]:
    """Load the plug-ins not loaded yet: the installed packages' entry points, ``$TTML_JOBS_PLUGINS``, and
    *modules* (``module`` or ``module:function``). A module registers its components when imported; a function is
    called with no arguments. Returns every plug-in loaded so far. Raises ``PluginError`` naming the plug-in that
    failed; the ones before it stay loaded (and partial side effects inside a failing plug-in are not rolled back)."""
    for spec, source, load in _named(modules):
        me = threading.get_ident()
        done: threading.Event | None = None
        should_load = False
        while True:
            with _lock:
                if spec in _loaded:
                    break
                inflight = _in_progress.get(spec)
                if inflight is None:
                    done = threading.Event()
                    _in_progress[spec] = (me, done)
                    should_load = True
                    break
                owner_tid, wait_event = inflight
                if owner_tid == me:
                    break
            wait_event.wait()
        if not should_load:
            continue
        succeeded = False
        try:
            target = load()
            if not inspect.ismodule(target):
                if not callable(target):
                    raise TypeError(f"it names a {type(target).__name__}, neither a module nor a function")
                target()
            succeeded = True
        except Exception as error:
            raise PluginError(f"the ttml.jobs plug-in {spec!r} ({source}) failed to load: {error}") from error
        finally:
            with _lock:
                _in_progress.pop(spec, None)
                if succeeded:
                    _loaded[spec] = source
            assert done is not None
            done.set()
    with _lock:
        return list(_loaded)


def registered_components() -> dict[str, list[str]]:
    """What a config can name now, by component kind: for a service's log, say."""
    import ttml

    from .data import dataset_provider_names
    from .model import model_provider_names
    from .strategies import sft, strategy_names

    return {
        "strategies": strategy_names(),
        "model_providers": model_provider_names(),
        "dataset_providers": dataset_provider_names(),
        "losses": sft.loss_names(),
        "optimizers": list(ttml.optimizers.registered_optimizer_types()),
    }
