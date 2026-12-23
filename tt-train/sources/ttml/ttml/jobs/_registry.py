# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Components a config picks by name: the model providers, the dataset providers and the losses.

Each kind has a ``Registry``: a plug-in registers its components from its own module (``ttml.jobs.plugins``),
a config names one, and ``TrainingJob`` looks every name up (and validates any declared Pydantic ``Options`` schema)
before downloading models or opening a device.
"""

from __future__ import annotations

import threading
from typing import Any, Callable, Generic, Mapping, Optional, TypeVar

from pydantic import BaseModel

from ._block import read_block

Factory = TypeVar("Factory", bound=Callable)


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
            try:
                return self._factories[name]
            except KeyError:
                registered = sorted(self._factories)
        raise ValueError(
            f"no {self.kind} named {name!r}; registered: {registered}. {self.key} names one a plug-in "
            "registers (see ttml.jobs.plugins)"
        )

    def options_schema(self, name: str) -> Optional[type[BaseModel]]:
        """The Pydantic ``Options`` model declared by *name*'s factory, or ``None``."""
        factory = self.get(name)
        schema = getattr(factory, "Options", None)
        if schema is None:
            return None
        if not (isinstance(schema, type) and issubclass(schema, BaseModel)):
            raise TypeError(
                f"{self.kind} {name!r} defines Options={schema!r}, expected a pydantic BaseModel subclass or None"
            )
        return schema

    def validate_options(self, name: str, options: Any, where: str) -> None:
        """Verify *name* is registered, *options* is a mapping, and *options* matches its ``Options`` schema."""
        schema = self.options_schema(name)
        if not isinstance(options, Mapping):
            raise ValueError(f"{where} must be a mapping, got {options!r}")
        if schema is not None:
            read_block(schema, options, where)

    def __contains__(self, name: object) -> bool:
        with self._lock:
            return name in self._factories
