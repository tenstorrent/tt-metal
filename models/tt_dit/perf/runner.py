# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""The runner interface, and the registry that maps a spec to its runner.

A runner builds and runs one (model, component) for one spec; each model's runners live in
`runners/<model>.py` and register themselves with `register`. A model's module is imported only when
one of its specs runs, so loading specs never pulls in model code.
"""

from __future__ import annotations

import importlib
from typing import Any

from .spec import ReferenceFreeModelPerfSpec, SpecError, is_tt_machine

# model_name -> the module that registers its runners
MODEL_MODULES = {
    "wan2.2": "models.tt_dit.perf.runners.wan2_2",
    "minimax-h3": "models.tt_dit.perf.runners.minimax_h3",
}

_RUNNERS: dict[tuple[str, str], type[Runner]] = {}


class Runner:
    """Builds and runs one (model, component) for one spec.

    Subclasses set the class attributes and implement `build` and `run`. The harness calls, in order:
    `validate()` (no device), `device_params()`, `build(mesh_device)`, `run()`, `close()`.
    `mesh_device` is None when the spec's machine is not Tenstorrent, which means the torch model.
    """

    # accuracy_mode keys the tt side and the torch side accept; "name" is always allowed.
    TT_ACCURACY_KEYS: frozenset[str] = frozenset()
    TORCH_ACCURACY_KEYS: frozenset[str] = frozenset()
    # input_spec keys this runner reads; "case" is always allowed.
    INPUT_KEYS: frozenset[str] = frozenset()
    # Implementation slots `model_component["overrides"]` may set. Empty until a model exposes them.
    OVERRIDES: dict[str, frozenset[str]] = {}
    SUPPORTS_TORCH = False

    def __init__(self, spec: ReferenceFreeModelPerfSpec) -> None:
        self.spec = spec
        self.is_tt = is_tt_machine(spec.machine_spec)

    def validate(self) -> None:
        where = self.spec.source or self.spec.id
        if not self.is_tt and not self.SUPPORTS_TORCH:
            raise SpecError(f"{where}: {self.spec.model_name} {self.spec.model_component['name']} has no torch runner")
        allowed = (self.TT_ACCURACY_KEYS if self.is_tt else self.TORCH_ACCURACY_KEYS) | {"name"}
        unknown = set(self.spec.accuracy_mode) - allowed
        if unknown:
            raise SpecError(f"{where}: accuracy_mode keys {sorted(unknown)} not accepted; accepted: {sorted(allowed)}")
        unknown = set(self.spec.input_spec) - self.INPUT_KEYS - {"case"}
        if unknown:
            raise SpecError(
                f"{where}: input_spec keys {sorted(unknown)} not accepted; accepted: {sorted(self.INPUT_KEYS)}"
            )
        for slot, choice in self.spec.overrides.items():
            if choice not in self.OVERRIDES.get(slot, ()):
                raise SpecError(
                    f"{where}: override {slot}={choice!r} is not supported "
                    f"(supported: {({k: sorted(v) for k, v in self.OVERRIDES.items()}) or 'none yet'})"
                )

    def device_params(self) -> dict[str, Any]:
        """Device parameters for opening this spec's mesh (fabric, router payload, trace region, ...)."""
        return {}

    def build(self, mesh_device: Any) -> None:
        raise NotImplementedError

    def run(self) -> Any:
        """Warm up, run the timed generations, and return an `Output`."""
        raise NotImplementedError

    def resolved_accuracy_mode(self) -> dict[str, Any]:
        """The accuracy settings that actually ran, defaults included, for result.json."""
        return dict(self.spec.accuracy_mode)

    def close(self) -> None:
        """Release anything that must go before the mesh closes, such as captured traces."""


def register(model_name: str, component: str):
    def decorator(cls: type[Runner]) -> type[Runner]:
        _RUNNERS[(model_name, component)] = cls
        return cls

    return decorator


def runner_for(spec: ReferenceFreeModelPerfSpec) -> Runner:
    if not any(model == spec.model_name for model, _ in _RUNNERS):
        module = MODEL_MODULES.get(spec.model_name)
        if module is None:
            raise SpecError(f"no runners for model {spec.model_name!r}; known models: {sorted(MODEL_MODULES)}")
        importlib.import_module(module)
    key = (spec.model_name, spec.model_component["name"])
    if key not in _RUNNERS:
        known = sorted(c for m, c in _RUNNERS if m == spec.model_name)
        raise SpecError(f"{spec.model_name} has no {key[1]!r} runner; components: {known}")
    runner = _RUNNERS[key](spec)
    runner.validate()
    return runner
