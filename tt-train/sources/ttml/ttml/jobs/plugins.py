# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Plug-ins: components from outside ttml (a bring-up's repository, a service's) that a config can then name.

A plug-in is a Python module that registers components when it is imported:

- a training strategy (including fused/specialized trainers): ``ttml.jobs.register_strategy``;
- how a model is provided: ``ttml.jobs.register_model_provider``;
- a dataset: ``ttml.jobs.register_dataset_provider``;
- a loss: ``ttml.jobs.register_loss``;
- an optimizer: ``ttml.optimizers.register_optimizer``;
- a trainable model and its presets: ``ttml.jobs.register_trainable_model`` and ``ttml.jobs.register_preset``
  (``python -m ttml.jobs --preset``, a service's deployment).

``load_plugins`` imports them from three places, each module once per process (relying on Python's per-module import
lock for re-entrancy and cross-thread synchronization):

- the entry points of installed packages in the ``ttml.jobs.plugins`` group, so that installing the package (in a
  service's image, say) is all it takes::

      # the plug-in package's pyproject.toml
      [project.entry-points."ttml.jobs.plugins"]
      my_bringup = "my_bringup.ttml_plugin"

- ``$TTML_JOBS_PLUGINS``: comma-separated module names, for code on ``sys.path`` that isn't installed;
- the ones a caller names: ``load_plugins(["my_bringup.ttml_plugin"])``.

``TrainingJob.setup`` and ``read_config`` load plug-ins before validating a config, so a plug-in that fails to load
fails fast before a device opens.
"""

from __future__ import annotations

import importlib
import os
from collections.abc import Iterable, Iterator
from importlib import metadata
from typing import Any

from ttml.common.utils import NON_SEQ_ITERABLES

ENTRY_POINT_GROUP = "ttml.jobs.plugins"
ENVIRONMENT_VARIABLE = "TTML_JOBS_PLUGINS"


class PluginError(ImportError):
    """A plug-in that failed to load."""


def _normalize_spec(raw: object) -> str:
    """Normalize a dotted module name, rejecting blank, ``module:function``, relative, or non-identifier entries."""
    if not isinstance(raw, str):
        raise TypeError(f"plug-in spec must be a string, got {type(raw).__name__}")
    spec = raw.strip()
    if not spec:
        raise ValueError("plug-in spec must be a non-empty module name")
    if ":" in spec:
        raise ValueError(
            f"invalid plug-in spec {raw!r}: plug-ins are module names (e.g. 'my_bringup.ttml_plugin'), "
            "not 'module:function'"
        )
    if not all(part.isidentifier() for part in spec.split(".")):
        raise ValueError(f"invalid plug-in spec {raw!r}: expected a dotted Python module name")
    return spec


def _entry_point_spec(entry_point: Any) -> str:
    """Normalize an entry point's ``value`` module name, stripping any PEP 508 ``[extras]`` suffix."""
    raw = entry_point.value
    if isinstance(raw, str) and "[" in raw and raw.rstrip().endswith("]"):
        raw = raw.split("[", 1)[0]
    return _normalize_spec(raw)


def _named(modules: Iterable[str]) -> Iterator[tuple[str, str]]:
    if isinstance(modules, NON_SEQ_ITERABLES) or not isinstance(modules, Iterable):
        raise TypeError(f"modules must be an iterable of plug-in module names, not {type(modules).__name__}")
    entry_points = sorted(
        metadata.entry_points(group=ENTRY_POINT_GROUP),
        key=lambda ep: (str(getattr(ep, "name", "") or ""), str(getattr(ep, "value", "") or "")),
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
        yield spec, source
    for raw in os.environ.get(ENVIRONMENT_VARIABLE, "").split(","):
        if raw.strip():
            try:
                spec = _normalize_spec(raw)
            except (TypeError, ValueError) as error:
                raise PluginError(
                    f"the ttml.jobs plug-in {raw!r} (${ENVIRONMENT_VARIABLE}) failed to load: {error}"
                ) from error
            yield spec, f"${ENVIRONMENT_VARIABLE}"
    for raw in modules:
        try:
            spec = _normalize_spec(raw)
        except (TypeError, ValueError) as error:
            raise PluginError(f"the ttml.jobs plug-in {raw!r} (named by the caller) failed to load: {error}") from error
        yield spec, "named by the caller"


def load_plugins(modules: Iterable[str] = ()) -> list[str]:
    """Import plug-in modules from installed packages' entry points, ``$TTML_JOBS_PLUGINS``, and *modules*.

    Each module registers its components on import; Python's per-module import lock handles once-per-process execution,
    same-thread re-entrancy, and cross-thread synchronization. Returns the deduplicated module names loaded in this
    call. Raises ``PluginError`` naming the plug-in that failed; the ones before it stay loaded (and partial side
    effects inside a failing module are not rolled back).
    """
    loaded: list[str] = []
    seen: set[str] = set()
    for spec, source in _named(modules):
        if spec in seen:
            continue
        seen.add(spec)
        try:
            importlib.import_module(spec)
        except Exception as error:
            raise PluginError(f"the ttml.jobs plug-in {spec!r} ({source}) failed to load: {error}") from error
        loaded.append(spec)
    return loaded


def registered_components() -> dict[str, list[str]]:
    """What a config can name now, by component kind: for a service's log, say."""
    import ttml

    from .data import dataset_provider_names
    from .model import model_provider_names
    from .presets import presets, trainable_models
    from .strategies import sft, strategy_names

    return {
        "strategies": strategy_names(),
        "trainable_models": [model.id for model in trainable_models()],
        "model_providers": model_provider_names(),
        "dataset_providers": dataset_provider_names(),
        "losses": sft.loss_names(),
        "optimizers": list(ttml.optimizers.registered_optimizer_types()),
        "presets": [preset.name for preset in presets()],
    }
