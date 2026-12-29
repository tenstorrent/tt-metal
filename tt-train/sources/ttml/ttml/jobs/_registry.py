# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Components a config picks by name: the model providers, the dataset providers and the losses.

Each kind has a ``Registry``: components register by name, a config names one, and ``TrainingJob`` looks every name up
(and validates any declared strict Pydantic ``Options`` schema) before downloading models or opening a device.
"""

from __future__ import annotations

import threading
from typing import Any, Callable, Generic, Mapping, Optional, TypeVar

from pydantic import BaseModel

from ._block import read_block

Factory = TypeVar("Factory", bound=Callable)


def _check_options_schema(kind: str, name: str, factory: Any) -> Optional[type[BaseModel]]:
    schema = getattr(factory, "Options", None)
    if schema is None:
        return None
    if not (isinstance(schema, type) and issubclass(schema, BaseModel)):
        raise TypeError(f"{kind} {name!r} defines Options={schema!r}, expected a pydantic BaseModel subclass or None")
    if schema.model_config.get("extra") != "forbid" or schema.model_config.get("allow_inf_nan") is not False:
        raise TypeError(
            f"{kind} {name!r} Options schema {schema.__name__} must subclass ttml.jobs.Block "
            "(extra='forbid', allow_inf_nan=False)"
        )
    return schema


class Registry(Generic[Factory]):
    """Factories of one kind of component, by name.

    Args:
        kind: What the factories make, for messages ("dataset provider").
        key: The config field that names one, for messages ("data.provider").
    """

    def __init__(self, kind: str, key: str) -> None:
        self.kind, self.key = kind, key
        self._factories: dict[str, Factory] = {}
        self._lock = threading.RLock()

    def register(self, name: str, factory: Factory) -> None:
        """Make ``<key>: <name>`` pick *factory*. A name is registered once: registering it again raises
        ``ValueError``."""
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"a {self.kind} needs a non-empty name, got {name!r}")
        if not callable(factory):
            raise TypeError(f"the {self.kind} {name!r} needs a callable factory, got {type(factory).__name__}")
        _check_options_schema(self.kind, name, factory)
        with self._lock:
            if name in self._factories:
                raise ValueError(f"a {self.kind} named {name!r} is already registered")
            self._factories[name] = factory

    def names(self) -> list[str]:
        with self._lock:
            return sorted(self._factories)

    def get(self, name: str) -> Factory:
        """The factory registered as *name*; ``ValueError`` naming the registered ones when there is none."""
        with self._lock:
            if isinstance(name, str) and name in self._factories:
                return self._factories[name]
            registered = sorted(self._factories)
        raise ValueError(f"no {self.kind} named {name!r}; registered: {registered} ({self.key})")

    def options_schema(self, name: str) -> Optional[type[BaseModel]]:
        """The Pydantic ``Options`` model declared by *name*'s factory, or ``None``."""
        return _check_options_schema(self.kind, name, self.get(name))

    def validate_options(self, name: str, options: Any, where: str) -> None:
        """Verify *name* is registered, *options* is a mapping, and *options* matches its ``Options`` schema."""
        schema = self.options_schema(name)
        if not isinstance(options, Mapping):
            raise ValueError(f"{where} must be a mapping, got {options!r}")
        if schema is not None:
            read_block(schema, options, where)
