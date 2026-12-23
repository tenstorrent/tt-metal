# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Strategy contract for ``TrainingJob``: how a training method (SFT, GRPO, or a fused specialized trainer) plugs in.

``TrainingJob`` owns only the run lifecycle (plug-ins, device open/close, seeding, resume, ``train()``, error hooks,
cleanup). Everything specific to a training method lives behind a :class:`JobStrategy`:

- ``read_config(yaml_config)`` parses and validates the config with no device open;
- ``resume_identity(config)`` returns the JSON-serializable dict recorded in DCP checkpoint headers;
- ``prepare(config, dataset=...)`` runs all pre-device checks (mesh, providers, data, run length, resume header) and
  returns a :class:`PreparedRun`;
- ``build_trainer(prepared, built, callbacks)`` builds the trainer on the open device (a composable trainer such as
  ``SFTTrainer``, or a specialized/fused trainer owning its own forward+loss step).
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Mapping, Optional, Protocol, Sequence

if TYPE_CHECKING:
    from ..checkpoint import Checkpoints
    from ..device import MeshPlan
    from ..model import BuiltModel


@dataclass
class PreparedRun:
    """Everything checked and resolved before opening the device mesh."""

    strategy: "JobStrategy"
    config: Any
    mesh: "MeshPlan"
    model_provider: Any
    seed: int
    total_steps: Optional[int] = None
    checkpoints: Optional["Checkpoints"] = None
    resume_path: Optional[str] = None
    state: Any = None  # strategy-owned payload passed to build_trainer (e.g. SFT Examples)


class JobStrategy(Protocol):
    """Contract every training method registered with ``ttml.jobs`` implements."""

    name: str
    config_key: str  # block under training_config that selects this strategy (e.g. "sft_config")

    def read_config(self, yaml_config: Mapping[str, Any]) -> Any:
        ...

    def resume_identity(self, config: Any) -> dict[str, Any]:
        ...

    def prepare(self, config: Any, *, dataset: Any = None) -> PreparedRun:
        ...

    def build_trainer(self, prepared: PreparedRun, built: "BuiltModel", callbacks: Sequence[Any]) -> Any:
        ...


_STRATEGIES: dict[str, JobStrategy] = {}
_BY_CONFIG_KEY: dict[str, JobStrategy] = {}
_LOCK = threading.RLock()


def register_strategy(strategy: JobStrategy) -> None:
    """Register *strategy* under ``strategy.name`` and ``strategy.config_key``."""
    name = getattr(strategy, "name", None)
    config_key = getattr(strategy, "config_key", None)
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"a strategy needs a non-empty name, got {name!r}")
    if not isinstance(config_key, str) or not config_key.strip():
        raise ValueError(f"strategy {name!r} needs a non-empty config_key, got {config_key!r}")
    for method in ("read_config", "resume_identity", "prepare", "build_trainer"):
        if not callable(getattr(strategy, method, None)):
            raise TypeError(f"strategy {name!r} must implement callable {method}()")
    with _LOCK:
        if name in _STRATEGIES:
            raise ValueError(f"a strategy named {name!r} is already registered")
        if config_key in _BY_CONFIG_KEY:
            raise ValueError(
                f"config key {config_key!r} is already registered by strategy {_BY_CONFIG_KEY[config_key].name!r}"
            )
        _STRATEGIES[name] = strategy
        _BY_CONFIG_KEY[config_key] = strategy


def strategy_names() -> list[str]:
    with _LOCK:
        return sorted(_STRATEGIES)


def strategy_config_keys() -> list[str]:
    with _LOCK:
        return sorted(_BY_CONFIG_KEY)


def get_strategy(name: str) -> JobStrategy:
    with _LOCK:
        try:
            return _STRATEGIES[name]
        except KeyError:
            registered = sorted(_STRATEGIES)
    raise ValueError(f"no strategy named {name!r}; registered: {registered} (see ttml.jobs.plugins)")


def strategy_for_block(training_block: Mapping[str, Any]) -> Optional[JobStrategy]:
    """Return the single registered strategy whose ``config_key`` appears in *training_block*, or ``None``."""
    with _LOCK:
        matches = [strategy for key, strategy in _BY_CONFIG_KEY.items() if key in training_block]
    if len(matches) > 1:
        keys = sorted(strategy.config_key for strategy in matches)
        raise ValueError(f"training_config has more than one strategy block: {keys}; pass only one")
    return matches[0] if matches else None
