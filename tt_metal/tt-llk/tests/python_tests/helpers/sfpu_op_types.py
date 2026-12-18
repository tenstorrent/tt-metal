# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Quasar: the SFPU tests a second time, through the op types.

The tests in quasar/test_eltwise_unary_sfpu_quasar.py and quasar/test_eltwise_binary_sfpu_quasar.py run the
named kernels (calculate_*). ``op_types_twin(test)`` is the same test with the same cases, built with
SFPU_OP_TYPES: sfpu_operations_quasar.h then runs every op that has an op type through it.
"""

import functools
from contextlib import contextmanager

from helpers.test_variant_parameters import SFPU_OP_TYPES

_op_types = False


@contextmanager
def op_types():
    """While open, the SFPU test runners build with SFPU_OP_TYPES."""
    global _op_types
    _op_types = True
    try:
        yield
    finally:
        _op_types = False


def op_types_templates() -> list:
    """What an SFPU test runner adds to its templates: SFPU_OP_TYPES inside ``op_types()``, nothing outside."""
    return [SFPU_OP_TYPES(True)] if _op_types else []


def op_types_twin(test):
    """*test* with the same parametrization, run inside ``op_types()``."""

    @functools.wraps(test)
    def twin(*args, **kwargs):
        with op_types():
            return test(*args, **kwargs)

    return twin
