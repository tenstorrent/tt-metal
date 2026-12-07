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
        (1, 1, 4, 1, 16, True),
        (2, 1, 4, 1, 16, True),
        (1, 2, 4, 1, 16, True),
        (2, 2, 4, 1, 16, True),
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
    assert (
        c.qsa_users_per_pair == -(-users // 2) and 2 * c.qsa_users_per_pair >= users
    )  # every user on a pair (B = 1: pair 1 runs dead lanes)


def test_wire_payload_and_faces():
    assert [bc.BConfig(b).act_bytes() // 1024 for b in (1, 2, 4, 8, 16, 32)] == [
        16,
        16,
        16,
        32,
        64,
        128,
    ]  # B = 1 / 2 use the 4-row tile
    assert [bc.BConfig(b).num_faces for b in (1, 2, 4, 8, 16, 32)] == [2, 2, 2, 2, 2, 4]


def test_rejects():
    for bad in ((0, 1), (3, 1), (6, 1), (64, 1), (32, 3)):
        with pytest.raises(ValueError):  # allow-pytest.raises: --noconftest, no fixture
            bc.BConfig(*bad)


def test_t1_properties():
    c = {b: bc.BConfig(b) for b in (4, 8, 16, 32)}
    assert [c[b].pipeline_mm_tile for b in c] == [32, 32, 32, 32]
    assert [c[b].sdpa_split_k for b in c] == [16, 8, 8, 1]
    # MTP rounds: lanes (tokens) per chip = rows / 2 = B (two rows per user)
    assert [bc.BConfig(b, 2).sdpa_split_k for b in (4, 8, 16, 32)] == [8, 8, 1, 1]
    # B = 1 / 2: one lane per pair (B = 1, B = 2 plain, B = 1 MTP) = no split; B = 2 MTP = two lanes = the B = 4 plain figure
    assert [
        bc.BConfig(1).sdpa_split_k,
        bc.BConfig(2).sdpa_split_k,
        bc.BConfig(1, 2).sdpa_split_k,
        bc.BConfig(2, 2).sdpa_split_k,
    ] == [1, 1, 1, 16]
    assert [c[b].idx_tail4_ok for b in c] == [True, True, True, True]  # F-QSA b: key-less query-only pairs
