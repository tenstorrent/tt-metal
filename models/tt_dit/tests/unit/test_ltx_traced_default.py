# SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Pure test for the LTX e2e traced-by-default rule (no device)."""

import pytest

from models.tt_dit.utils.ltx import traced_default


@pytest.mark.parametrize(
    "traced_by_default,env,expected",
    [
        (True, None, True),  # the row runs traced by default
        (False, None, False),
        (True, "0", False),  # explicit override wins either way
        (True, "false", False),
        (False, "1", True),
        (False, "true", True),
        (True, "", False),  # set but empty is an explicit "no"
    ],
)
def test_traced_default_derivation(traced_by_default, env, expected):
    assert traced_default(traced_by_default, env) is expected
