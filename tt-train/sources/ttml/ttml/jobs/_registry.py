# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Provisional component registry for ``ttml.jobs``: model providers, dataset providers, and losses.

Each kind has a ``Registry``: every registered factory must declare a strict Pydantic ``Options`` schema
(:class:`~ttml.jobs.Block` subclass, or :class:`~ttml.jobs.EmptyOptions` when it takes no options). ``TrainingJob``
validates options before downloading models or opening a device and passes the parsed ``Options`` instance to the
factory.

Note: Provisional until layer-level registries (#71311, #71312, #71313) finalize the public contract.
"""

from __future__ import annotations

import threading
from typing import Any, Callable, Generic, Mapping, TypeVar

from pydantic import BaseModel

from ._block import read_block

Factory = TypeVar("Factory", bound=Callable)


def _check_options_schema(kind: str, name: str, factory: Any) -> type[BaseModel]:
    schema = getattr(factory, "Options", None)
    if schema is None:
        raise TypeError(
            f"{kind} {name!r} must declare an Options schema (a ttml.jobs.Block subclass, or "
            "ttml.jobs.EmptyOptions when it takes no options)"
        )
    if not (isinstance(schema, type) and issubclass(schema, BaseModel)):
        raise TypeError(f"{kind} {name!r} defines Options={schema!r}, expected a ttml.jobs.Block subclass")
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
        raise ValueError(
            f"no {self.kind} named {name!r}; registered: {registered}. {self.key} names one of the registered "
            "entries; a plug-in can register more (see ttml.jobs.plugins)"
        )

    def options_schema(self, name: str) -> type[BaseModel]:
        """The strict Pydantic ``Options`` model declared by *name*'s factory."""
        return _check_options_schema(self.kind, name, self.get(name))

    def validate_options(self, name: str, options: Any, where: str) -> BaseModel:
        """Verify *name* is registered and parse *options* with its ``Options`` schema, returning the parsed model."""
        schema = self.options_schema(name)
        if isinstance(options, schema):
            return options
        if not isinstance(options, Mapping):
            raise ValueError(f"{where} must be a mapping, got {options!r}")
        return read_block(schema, options, where)
