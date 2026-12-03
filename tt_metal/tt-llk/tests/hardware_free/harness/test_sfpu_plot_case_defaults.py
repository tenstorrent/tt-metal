# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Host-only guard for the ``Case`` dataclasses of the SFPU plot tests. Python 3.11+
``dataclasses`` rejects a field default whose class is unhashable (``__hash__ is None``),
which fails collection of the whole module. Apply the same rule on any Python version.
"""

import importlib
from dataclasses import MISSING, fields

import pytest

PLOT_MODULES = ["test_sfpu_plot", "quasar.test_sfpu_plot_quasar"]


@pytest.mark.parametrize("module_name", PLOT_MODULES)
def test_sfpu_plot_case_defaults_hashable(module_name):
    # On Python 3.11+ an unhashable default already fails here, at import.
    module = importlib.import_module(module_name)
    case_cls = module.Case

    for f in fields(case_cls):
        if f.default is not MISSING:
            assert (
                type(f.default).__hash__ is not None
            ), f"{module_name}.Case.{f.name} default {f.default!r} is unhashable; use default_factory"

    case = case_cls(
        module.MathOperation.Exp, module.StimuliSpec.ramp(low=-1.0, high=1.0)
    )
    assert case.fmt == module.BF16
