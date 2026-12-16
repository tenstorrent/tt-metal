# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""The golden half of the split stimuli runs, ``--stimuli-only`` and ``--use-stimuli``.

``--stimuli-only`` computes each test's golden and leaves it in
``GeneratorProxy.TEMP_RESULT``, which ``StimuliConfig.save_to_cache`` writes
beside the stimuli. ``--use-stimuli`` loads that file in place of computing.

Kept apart from both golden families so either can use it. The registered
goldens reach it through ``GeneratorProxy``, and a golden a test builds itself,
such as a heavyweight one, through ``through_cache``.
"""

import os
from enum import Enum
from hashlib import sha256
from pathlib import Path
from typing import Callable, ClassVar, Optional, TypeVar

import torch

from .logger import logger

T = TypeVar("T")


class ProxyMode(Enum):
    LOAD_GOLDEN = 1
    CACHE_GOLDEN = 2


def _current_test() -> str:
    return os.environ.get("PYTEST_CURRENT_TEST", "")


def _bypasses_cache() -> bool:
    """Fused tests and ``test_zzz_pack`` compute their goldens in every mode."""
    return _current_test().startswith(("test_fused", "test_zzz_pack"))


def through_cache(compute: Callable[[], T]) -> T:
    """The golden `compute` returns, saved or loaded as the run's stimuli mode says.

    With no mode set it just calls `compute`.
    """
    mode = GeneratorProxy.MODE
    logger.debug(f"Golden through the cache with mode {mode}")
    if mode is None or _bypasses_cache():
        return compute()
    if mode == ProxyMode.LOAD_GOLDEN:
        stimuli_id = sha256(_current_test().encode()).hexdigest()
        return torch.load(GeneratorProxy.STIMULI_CACHE_ROOT / stimuli_id / "golden.pt")
    result = compute()
    GeneratorProxy.TEMP_RESULT = result
    return result


class GeneratorProxy:
    """A registered golden whose every call goes through `through_cache`.

    Also holds the cache's state, which the harness sets in ``setup_mode``.
    """

    TEMP_RESULT: ClassVar = None
    MODE: ClassVar[Optional[ProxyMode]] = None

    STIMULI_CACHE_ROOT: ClassVar[Path]

    def __init__(self, wrapped_generator):
        self.wrapped_generator = wrapped_generator

    def __call__(self, *args, **kwds):
        return through_cache(lambda: self.wrapped_generator(*args, **kwds))

    def __getattr__(self, name):
        attr = getattr(self.wrapped_generator, name)
        if callable(attr):
            return lambda *args, **kwargs: through_cache(lambda: attr(*args, **kwargs))
        return attr

    def __str__(self):
        return str(self.wrapped_generator)

    def __repr__(self):
        return repr(self.wrapped_generator)
