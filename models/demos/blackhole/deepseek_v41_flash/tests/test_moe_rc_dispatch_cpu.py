# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""CPU check of DSV41_MOE_RC_DISPATCH=sparse (tt/moe_rc.py Plan.disp_mapping + all_to_all_dispatch_metadata's sparse
bidirectional writer): with the rc dispatch mapping, every chip that runs an expert after the replica choice has the
token. The writer's entry decoding is mirrored here (dest_chips).

Env: RC_TABLE (npz with rep_r<R>, default the moebal hot set), RC_ROUTES (moebal_emul.py npz, off_k<k>_s<s> [L, T, 6]).
"""

import os

import numpy as np
import pytest

from models.demos.blackhole.deepseek_v41_flash.tt import moe_rc

P = "/mnt/tt-data/ssinghal/dsv4-logs/program/decode_opt/moebal"
TABLE = os.environ.get("RC_TABLE", f"{P}/rc/rc_tables_agentfit.npz")
ROUTES = os.environ.get("RC_ROUTES", f"{P}/emul/routes_b8.npz")


def dest_chips(entry, src):
    """chips the writer sends a token to for one expert entry, from source chip src (axis = the mesh column)"""
    home, rows = (entry & 0xFF, (entry >> 8) & 0xF) if (entry >> 12) == 0x5 else (entry, 0)
    out = {home} | {r * moe_rc.COLS + home % moe_rc.COLS for r in range(4) if rows >> r & 1}
    return {c for c in out if c % moe_rc.COLS == src % moe_rc.COLS}


@pytest.mark.parametrize("R", [1, 2, 4])
def test_entries(R):
    if not os.path.exists(TABLE):
        pytest.skip(TABLE)
    p = moe_rc.Plan.load(TABLE, R)
    plain = p.mapping()
    for l in range(p.L):
        assert p.disp_mapping(l, "plain") == plain
        rc, al = p.disp_mapping(l, "rc"), p.disp_mapping(l, "all")
        assert rc[moe_rc.E_ALL :] == plain[moe_rc.E_ALL :] and al[moe_rc.E_ALL :] == plain[moe_rc.E_ALL :]
        for e in range(moe_rc.E_ALL):
            h = plain[e]
            for src in range(32):
                want = {h} if h % 8 == src % 8 else set()
                assert dest_chips(plain[e], src) == want
                if p.rep[l, e] >= 0:
                    want_rc = want | ({int(p.rep[l, e])} if want else set())
                else:
                    want_rc = want
                assert dest_chips(rc[e], src) == want_rc, (l, e, src)
                assert dest_chips(al[e], src) == ({r * 8 + h % 8 for r in range(4)} if want else set())


@pytest.mark.parametrize("R", [1, 2])
def test_runner_has_token(R):
    """after the choice (Plan.choice_ref), the chip whose mapping holds a token's (renamed) id got the token"""
    if not (os.path.exists(TABLE) and os.path.exists(ROUTES)):
        pytest.skip("tables / routes")
    p = moe_rc.Plan.load(TABLE, R)
    plain = np.array(p.mapping())
    z = np.load(ROUTES)
    keys = sorted(k for k in z.files if k.startswith("off_k"))
    checked = moved = 0
    for key in keys:
        ids_all = z[key]  # [L, T, 6]
        for l in range(p.L):
            rc = p.disp_mapping(l, "rc")
            ids = ids_all[l].astype(np.int64)
            ren = p.choice_ref(l, ids)
            for col in range(moe_rc.COLS):
                x = ren[col]
                moved += int((x != ids).sum())
                for t in range(ids.shape[0]):
                    for src in range(col, 32, 8):
                        sent = set()
                        for e in ids[t]:
                            sent |= dest_chips(rc[int(e)], src)
                        for e2 in x[t]:
                            c = int(plain[int(e2)])
                            if c % 8 == col:
                                assert c in sent, (key, l, col, t, src, int(e2), c, sorted(sent))
                                checked += 1
    assert checked > 0 and moved > 0, (checked, moved)
