# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""b2-tinytile: BConfig derivation (host only, no ttnn import). Run: env -u TT_VISIBLE_DEVICES python -m pytest --noconftest -p no:cacheprovider <this file>"""
import importlib.util
import sys
from pathlib import Path

import pytest

_p = (
    Path(__file__).resolve().parents[1] / "ttnn" / "bconfig.py"
)  # file-loaded: the ttnn package __init__ would import the device stack
_s = importlib.util.spec_from_file_location("bconfig", _p)
bc = importlib.util.module_from_spec(_s)
sys.modules["bconfig"] = bc  # dataclasses resolve cls.__module__
_s.loader.exec_module(bc)


@pytest.mark.parametrize(
    "users,r,tile,tiles_m,stock,custom",
    [
        (4, 1, 4, 1, 16, True),
        (8, 1, 8, 1, 16, True),
        (16, 1, 16, 1, 16, False),
        (32, 1, 32, 1, 32, False),
        (4, 2, 8, 1, 16, True),
        (8, 2, 16, 1, 16, False),
        (16, 2, 32, 1, 32, False),
        (32, 2, 32, 2, 32, False),
    ],
)
def test_derivation(users, r, tile, tiles_m, stock, custom):
    c = bc.BConfig(users, r)
    assert (c.rows_tile, c.tiles_m, c.stock_mm_tile, c.custom_mm_ok) == (tile, tiles_m, stock, custom)
    assert c.padded_rows == tile * tiles_m >= c.rows and c.eltwise_tile == 32 and c.ids_rows % 32 == 0
    assert c.qsa_users_per_pair * 2 == users


def test_wire_payload_and_faces():
    assert [bc.BConfig(b).act_bytes() // 1024 for b in (4, 8, 16, 32)] == [16, 32, 64, 128]
    assert [bc.BConfig(b).num_faces for b in (4, 8, 16, 32)] == [2, 2, 2, 4]


def test_rejects():
    for bad in ((3, 1), (2, 1), (64, 1), (32, 3)):
        with pytest.raises(ValueError):  # allow-pytest.raises: --noconftest, no fixture
            bc.BConfig(*bad)


def test_t1_properties():
    c = {b: bc.BConfig(b) for b in (4, 8, 16, 32)}
    assert [c[b].pipeline_mm_tile for b in c] == [32, 32, 32, 32]
    assert [c[b].sdpa_split_k for b in c] == [16, 8, 8, 1]
    # MTP rounds: lanes (tokens) per chip = rows / 2 = B (two rows per user)
    assert [bc.BConfig(b, 2).sdpa_split_k for b in (4, 8, 16, 32)] == [8, 8, 1, 1]
    assert [c[b].idx_tail4_ok for b in c] == [True, True, True, True]  # F-QSA b: key-less query-only pairs
