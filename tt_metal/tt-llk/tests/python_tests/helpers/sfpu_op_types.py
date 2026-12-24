# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Quasar: the SFPU tests a second time, through the op types.

The tests in quasar/test_eltwise_unary_sfpu_quasar.py and quasar/test_eltwise_binary_sfpu_quasar.py run the
named kernels (calculate_*). ``op_types_twin(test)`` is the same test built with SFPU_OP_TYPES:
sfpu_operations_quasar.h then runs every op through its op type. Such a build never runs a named kernel in
place of an op type: an op with no op type does not build, and an op on a Dest family its op type does not
serve stops at an LLK_ASSERT. A twin of a test that has such cases leaves them out with *keep*.
"""

import functools
from contextlib import contextmanager

import pytest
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


def _kept_cases(mark, keep):
    """The parametrize *mark* with the cases ``keep(**params)`` accepts."""
    names = [name.strip() for name in mark.args[0].split(",")]
    kept = [
        (values, case_id)
        for values, case_id in zip(mark.args[1], mark.kwargs["ids"])
        if keep(**dict(zip(names, values)))
    ]
    if not kept:
        raise ValueError("op_types_twin: keep leaves no case")
    return pytest.mark.parametrize(
        mark.args[0],
        [values for values, _ in kept],
        ids=[case_id for _, case_id in kept],
    ).mark


def op_types_twin(test, keep=None):
    """*test* run inside ``op_types()``: with the same cases or, given *keep*, with those ``keep(**params)``
    accepts (the cases whose op has an op type on the Dest family of the case).
    """

    @functools.wraps(test)
    def twin(*args, **kwargs):
        with op_types():
            return test(*args, **kwargs)

    if keep is not None:
        twin.pytestmark = [
            _kept_cases(mark, keep) if mark.name == "parametrize" else mark
            for mark in test.pytestmark
        ]
    return twin
