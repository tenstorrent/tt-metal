# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Runs eltwise ops with programs that serve every row count of a tensor.

Unary ops on DRAM pick a read flow from the pages each core gets, and typecast picks its cores
from the page count when there are fewer pages than cores. Both choices are compiled in, so each
new size builds new programs. `ttnn.CONFIG.size_dependent_eltwise_programs` turns them off.
Models that serve any size without compiling turn it off around their calls, and so it also
covers the unary ops inside shared layers and ttnn composites.
"""

from __future__ import annotations

import functools
import inspect
from collections.abc import Callable
from typing import Any, TypeVar

import ttnn

_F = TypeVar("_F", bound=Callable[..., Any])


def size_free_eltwise_programs(when: Callable[[Any], bool]) -> Callable[[_F], _F]:
    """Decorates a method so that it runs with size-dependent eltwise programs turned off whenever
    `when(self)` holds. A generator method has them turned off while it runs between its yields."""

    def decorate(method: _F) -> _F:
        if inspect.isgeneratorfunction(method):

            @functools.wraps(method)
            def generator_wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
                generator = method(self, *args, **kwargs)
                if not when(self):
                    yield from generator
                    return
                try:
                    sent = None
                    while True:
                        with ttnn.manage_config("size_dependent_eltwise_programs", False):
                            try:
                                item = generator.send(sent)
                            except StopIteration as stop:
                                return stop.value
                        sent = yield item
                finally:
                    # On close or an exception at a yield, the inner generator is closed with it.
                    generator.close()

            return generator_wrapper  # type: ignore[return-value]

        @functools.wraps(method)
        def wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
            if not when(self):
                return method(self, *args, **kwargs)
            with ttnn.manage_config("size_dependent_eltwise_programs", False):
                return method(self, *args, **kwargs)

        return wrapper  # type: ignore[return-value]

    return decorate
