# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Host-only guard: Python 3.11+ rejects unhashable ``Case`` defaults at import, so
the same rule is checked here on any Python version."""

from dataclasses import MISSING, fields

import pytest
import test_sfpu_plot as wh_bh
from helpers.llk_params import MathOperation
from helpers.stimuli_generator import StimuliSpec
from quasar import test_sfpu_plot_quasar as qsr

HARNESSES = {"wh_bh": wh_bh, "quasar": qsr}


@pytest.mark.parametrize("harness", sorted(HARNESSES))
def test_case_field_defaults_hashable(harness):
    module = HARNESSES[harness]
    for f in fields(module.Case):
        assert f.default is MISSING or type(f.default).__hash__ is not None, (
            f"{module.__name__}.Case.{f.name} has an unhashable default "
            f"{f.default!r}; use field(default_factory=...)"
        )
    case = module.Case(op=MathOperation.Exp, spec=StimuliSpec.ramp(low=-1.0, high=1.0))
    assert case.fmt == module.BF16
