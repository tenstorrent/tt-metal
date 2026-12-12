# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Plug-ins: components from outside ttml (a bring-up's repository, a service's) that a config can then name.

A plug-in is a module that registers components when it is imported, or a function that registers them when called:

- how a model is provided: ``ttml.training.register_model_provider`` (``training_config.sft_config.model.provider``);
- a HuggingFace model type: ``ttml.models.register_hf_model`` (the checkpoint's ``model_type``, or
  ``transformer_config.model_type``);
- a dataset: ``ttml.training.register_dataset_provider`` (``training_config.sft_config.data.provider``);
- an SFT loss: ``ttml.training.sft.register_loss`` (``training_config.sft_config.loss.type``);
- an optimizer: ``ttml.optimizers.register_optimizer`` (``training_config.optimizer.type``);
- a preset: ``ttml.training.register_preset`` (``python -m ttml.training --preset``, a service's deployment).

``load_plugins`` loads them from three places, each plug-in once per process:

- the entry points of installed packages in the ``ttml.training.plugins`` group, so that installing the package (in
  a service's image, say) is all it takes::

      # the plug-in package's pyproject.toml
      [project.entry-points."ttml.training.plugins"]
      my_bringup = "my_bringup.ttml_plugin"   # a module; "my_bringup.ttml_plugin:register" names a function in it

- ``$TTML_TRAINING_PLUGINS``: ``module`` or ``module:function`` entries, comma-separated, for code on ``sys.path``
  that isn't installed;
- the ones a caller names: ``load_plugins(["my_bringup.ttml_plugin"])``, ``--plugin`` on the command line.

``Training.setup`` loads them before anything else, so a plug-in that fails to load fails the setup, naming itself,
and every name a config uses is looked up before a device opens.
"""

from __future__ import annotations

import importlib
import inspect
import os
from importlib import metadata
from typing import Callable, Iterable, Iterator

ENTRY_POINT_GROUP = "ttml.training.plugins"
ENVIRONMENT_VARIABLE = "TTML_TRAINING_PLUGINS"

_loaded: dict[str, str] = {}  # plug-in -> where it was named


class PluginError(ImportError):
    """A plug-in that failed to load."""


def _import(spec: str) -> Callable[[], object]:
    """A loader of *spec*, ``module`` or ``module:function``."""

    def load() -> object:
        module_name, _, attribute = spec.partition(":")
        target = importlib.import_module(module_name)
        for part in filter(None, attribute.split(".")):
            target = getattr(target, part)
        return target

    return load


def _named(modules: Iterable[str], entry_points: bool, environment: bool) -> Iterator[tuple[str, str, Callable]]:
    if entry_points:
        for entry_point in metadata.entry_points(group=ENTRY_POINT_GROUP):
            dist = getattr(entry_point, "dist", None)
            source = f"entry point {entry_point.name!r}" + (f" of {dist.name}" if dist is not None else "")
            yield entry_point.value.replace(" ", ""), source, entry_point.load
    if environment:
        for spec in os.environ.get(ENVIRONMENT_VARIABLE, "").split(","):
            if spec := spec.strip():
                yield spec, f"${ENVIRONMENT_VARIABLE}", _import(spec)
    for spec in modules:
        yield spec.strip(), "named by the caller", _import(spec.strip())


def load_plugins(modules: Iterable[str] = (), *, entry_points: bool = True, environment: bool = True) -> list[str]:
    """Load the plug-ins not loaded yet: the installed packages' entry points, ``$TTML_TRAINING_PLUGINS``, and
    *modules* (``module`` or ``module:function``). A module registers its components when imported; a function is
    called with no arguments. Returns every plug-in loaded so far. Raises ``PluginError`` naming the plug-in that
    failed; the ones before it stay loaded."""
    for spec, source, load in _named(modules, entry_points, environment):
        if spec in _loaded:
            continue
        try:
            target = load()
            if not inspect.ismodule(target):
                if not callable(target):
                    raise TypeError(f"it names a {type(target).__name__}, neither a module nor a function")
                target()
        except Exception as error:
            raise PluginError(f"the ttml.training plug-in {spec!r} ({source}) failed to load: {error}") from error
        _loaded[spec] = source
    return list(_loaded)


def loaded_plugins() -> dict[str, str]:
    """The plug-ins loaded so far, with where each was named."""
    return dict(_loaded)


def registered_components() -> dict[str, list[str]]:
    """What a config can name now, by the field that names it: for a service's log, say."""
    import ttml
    from ttml.models import hf_model_types

    from . import sft
    from .data import dataset_provider_names
    from .model import model_provider_names
    from .presets import presets

    return {
        "training_config.sft_config.model.provider": model_provider_names(),
        "transformer_config.model_type (hf provider)": hf_model_types(),
        "training_config.sft_config.data.provider": dataset_provider_names(),
        "training_config.sft_config.loss.type": sft.loss_names(),
        "training_config.optimizer.type": list(ttml.optimizers.registered_optimizer_types()),
        "presets": [preset.name for preset in presets()],
    }
