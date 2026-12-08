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


def tilize_lists(page, ids, chip, tokens_per_chunk=32):
    """mirror of moe_compute's tilize copy choice (kernels/tilize_rc_choice.hpp + the tilize scan) on one chip: the
    (token, k) list of every local slot that runs, after the drain's drop"""
    cols = moe_rc.COLS
    group, pos = chip % cols, chip // cols
    epc, ng, c0 = int(page[1]), int(page[2]), int(page[8 + group])
    slot = {pos * epc + j: j for j in range(epc)}
    reps = []
    for li in range(ng):
        v = int(page[moe_rc.C_HDR + c0 + li])
        if v != 0xFFFF:
            reps.append((li, v >> 8, v & 0xFF))
            if v >> 8 == pos:
                slot[li] = v & 0xFF
    hist = np.zeros(ng, np.int64)
    lists = {}
    for t in range(ids.shape[0]):
        for k in range(ids.shape[1]):
            li = int(ids[t, k]) - c0
            if 0 <= li < ng:
                hist[li] += 1
                if li in slot:
                    lists.setdefault(slot[li], []).append((t, k))
    units = -(-hist // tokens_per_chunk)
    load = np.zeros(4, np.int64)
    has_copy = {li for li, _, _ in reps}
    for li in range(ng):
        if li not in has_copy:
            load[li // epc] += units[li]
    drop = set()
    for li, cp, cs in reps:
        if units[li] == 0:
            continue
        home = li // epc
        if load[cp] < load[home]:
            load[cp] += units[li]
            if home == pos:
                drop.add(li - home * epc)
        else:
            load[home] += units[li]
            if cp == pos:
                drop.add(cs)
    return {s: v for s, v in lists.items() if s not in drop}


def renamed_lists(plain, x, chip):
    """the stock tilize scan on one chip over the rc_choice op's renamed ids x: (token, k) list of every local slot"""
    local = [e for e in range(len(plain)) if plain[e] == chip]
    lists = {}
    for t in range(x.shape[0]):
        for k in range(x.shape[1]):
            e = int(x[t, k])
            if plain[e] == chip:
                lists.setdefault(local.index(e), []).append((t, k))
    return lists


@pytest.mark.parametrize("R", [1, 2])
def test_tilize_choice_matches_op(R):
    """DSV41_MOE_RC_CHOICE=tilize runs every expert on the chip the rc_choice op picks, with the same tokens, order and k"""
    if not (os.path.exists(TABLE) and os.path.exists(ROUTES)):
        pytest.skip("tables / routes")
    p = moe_rc.Plan.load(TABLE, R)
    plain = p.mapping()
    z = np.load(ROUTES)
    keys = sorted(k for k in z.files if k.startswith("off_k"))
    checked = moved = 0
    for key in keys[:2]:
        ids_all = z[key]
        for l in range(p.L):
            page = p.cmp_page(l)
            assert len(page) == len(plain) and int(page[0]) == sum(1 for e in range(moe_rc.E_ALL) if p.rep[l, e] >= 0)
            assert int(p.cmp_page(l, on=False)[0]) == 0
            ids = ids_all[l].astype(np.int64)
            ren = p.choice_ref(l, ids)
            for chip in range(32):
                x = ren[chip % moe_rc.COLS]
                want = {s: v for s, v in renamed_lists(plain, x, chip).items() if v}
                got = {s: v for s, v in tilize_lists(page, ids, chip).items() if v}
                assert got == want, (key, l, chip)
                checked += 1
                moved += int((x != ids).sum())
    assert checked > 0 and moved > 0, (checked, moved)
