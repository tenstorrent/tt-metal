# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Host-only check of the decode QSA step guard (Qwen4Generator._qsa_guard): rows sharing a long prefix whose summed
compressed-key tile rows pass the stack's QSA limit raise QsaCapacityError; every step under the limit passes.
Expected limits on 59 QSA cores: B1 ~1.87M, B2 ~1.80M, B4 ~1.67M tokens summed over the active rows."""
import types

import pytest

from models.autoports.qwen_qwen4_35b_a3b.tt import generator as G
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.qsa_stage import qsa_step_fits


def _gen(B, nc, pos):
    h = types.SimpleNamespace(qsa=types.SimpleNamespace(cores=list(range(nc))))
    ds = types.SimpleNamespace(B=B, handles={L: h for L in G.QSA_LAYERS})
    g = G.Qwen4Generator.__new__(G.Qwen4Generator)
    g.ds, g.pos = ds, list(pos) + [-1] * (32 - len(pos))
    return g


@pytest.mark.parametrize(
    "B,pos,ok",
    [
        (1, [1048000], True),
        (2, [1048000, -1], True),
        (2, [900000, 900000], True),  # 1.80M summed: at the B2 limit
        (2, [1000000, 1000000], False),  # 2 x 1M on one shared prefix
        (4, [400000, 400000, 400000, 400000], True),  # 1.6M
        (4, [512000, 512000, 512000, 512000], False),  # A's 512K x 4 repro
        (4, [1000000, 1000000, -1, -1], False),  # A's 1M x 2 repro
        (4, [1000000, -1, -1, -1], True),
        (4, [131000, 200000, 300000, 2000], True),
    ],
)
def test_guard(B, pos, ok, expect_error):
    g = _gen(B, 59, pos)
    assert qsa_step_fits(g.pos[:B], B, 59) == ok
    if ok:
        g._qsa_guard(B)
    else:
        with expect_error(G.QsaCapacityError, "QSA batch-sum limit"):
            g._qsa_guard(B)
