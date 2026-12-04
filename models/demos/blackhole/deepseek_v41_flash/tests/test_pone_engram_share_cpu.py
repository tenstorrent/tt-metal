# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""CPU (no device): pone Engram sharing (DSV41_PONE_ENGRAM_SHARE=1, tail 12-03, relpf/pone/audit_tail.md "Engram sharing").

- one history: P's tail at every chunk start taken from rel7's n-gram history (written as the wire's chunk writes and the APC restore
  write it) equals P's own tail (from its raw-id history as note_tokens / seed_history write it): text, image spans (P's sentinel vs
  rel7's DEAD), a chunk right after an image, a resume at h;
- the composition: the flag forces DS41_ENGRAM_TABLE=shared over the catalog's resident (logged), check_env refuses the device tables;
- install_shared_engram: P's provider returns rel7's table bytes (same memory) and follows a table that moved into RAM; refused without
  rel7's host table or with another DEAD;
- DSV41_ENGRAM_RAM_BG: start_load_ram_background loads every table on one background thread.
"""

import types

import numpy as np
import pytest
import torch

from models.demos.blackhole.deepseek_v41_flash.tt import pone_wire as PW
from models.demos.deepseek_v41_flash_d_p.tt.engram import tail_from_history

V, DEAD, SENTINEL = 5000, -1, 5000


def _token_map():
    tm = (torch.arange(V + 1, dtype=torch.int64) * 7) % 4093  # (a compressing map: several ids share a compressed id)
    tm[SENTINEL] = DEAD  # (vision_p.enable_engram_sentinel)
    return tm


def _prompt(n, spans, seed):
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, V, (n,), generator=g)
    mask = torch.zeros(n, dtype=torch.bool)
    for o, ln in spans:
        mask[o : o + ln] = True
    return ids, mask


def _grid(lo, n, chunk):
    out, p = [], lo
    while p < n:
        out.append((p, min(p + chunk, n)))
        p = min(p + chunk, n)
    return out


@pytest.mark.parametrize(
    "n, spans, h, chunk",
    [
        (9000, [], 0, 2048),  # text
        (
            9000,
            [(100, 300), (4094, 10), (6000, 2049)],
            0,
            2048,
        ),  # images, one ending at a chunk start, one spanning a chunk
        (12000, [(2040, 520)], 0, 2560),  # an image right before a chunk boundary: the next chunk's tail is all DEAD
        (
            12000,
            [(100, 300), (8190, 40)],
            8192,
            2048,
        ),  # resume at h (APC): [0, h) restored, image spans inside the hit DEAD
        (5000, [(0, 64)], 4096, 512),  # resume after an image at the very start
    ],
)
def test_shared_tail_equals_own_tail_at_every_chunk_start(n, spans, h, chunk):
    tm = _token_map()
    ids, mask = _prompt(n, spans, seed=n + h)
    u, B = 3, 8
    cache = torch.full((B, n + 1024), 12345, dtype=torch.int64)  # (stale content of an earlier request of the user)
    history = torch.zeros(n + 1024, dtype=torch.int64)
    hist_ids = torch.where(
        mask, torch.full_like(ids, SENTINEL), ids
    )  # (P's host ids: vision_p.engram_ids -> the sentinel)
    if h:
        # rel7: apc_paged_model.engram_history (token map of the tokens, DEAD on the image spans inside the hit);
        # P: resume.seed_history (the raw ids, the sentinel on the image spans)
        cache[u, :h] = torch.where(mask[:h], torch.full_like(ids[:h], DEAD), tm[ids[:h]])
        history[:h] = hist_ids[:h]
    for lo, hi in _grid(h, n, chunk):
        own = tail_from_history(history, lo, torch.full((3,), DEAD, dtype=torch.int64), tm)
        shared = PW.rel7_tail(cache, u, lo, 3, DEAD)
        assert torch.equal(own, shared), (lo, own.tolist(), shared.tolist())
        # after the chunk: P's note_tokens writes its history, the wire's _engram writes rel7's (DEAD at the chunk's image rows)
        history[lo:hi] = hist_ids[lo:hi]
        cache[u, lo:hi] = torch.where(mask[lo:hi], torch.full_like(ids[lo:hi], DEAD), tm[ids[lo:hi]])


def test_rel7_tail_edges():
    cache = torch.arange(40).reshape(2, 20)
    assert PW.rel7_tail(cache, 1, 0, 3).tolist() == [-1, -1, -1]
    assert PW.rel7_tail(cache, 1, 2, 3).tolist() == [-1, 20, 21]
    assert PW.rel7_tail(cache, 1, 10, 3).tolist() == [27, 28, 29]
    assert PW.rel7_tail(np.arange(40).reshape(2, 20), 0, 5, 3).tolist() == [2, 3, 4]  # (the fast hasher's numpy view)


def test_compose_forces_the_shared_table_and_check_env():
    base = {"DSV41_PONE": "1", "DS41_ENGRAM_TABLE": "resident"}  # (the catalog's PONE_P value)
    env = dict(base, DSV41_PONE_ENGRAM_SHARE="0")  # (wire 12-04: SHARE is composed on; an explicit 0 keeps P's own table)
    logs = []
    PW.compose_env(env, log=logs.append)
    assert env["DS41_ENGRAM_TABLE"] == "resident" and not PW.engram_share_on(env)  # (flag off: untouched)
    env = dict(base)  # (composed on by default: coordinator 12-04)
    PW.compose_env(env, log=logs.append)
    assert env["DSV41_PONE_ENGRAM_SHARE"] == "1" and env["DSV41_ENGRAM_RAM_BG"] == "1" and env["DS41_ENGRAM_TABLE"] == "shared"
    env = dict(base, DSV41_PONE_ENGRAM_SHARE="1")
    PW.compose_env(env, log=logs.append)
    assert env["DS41_ENGRAM_TABLE"] == "shared" and any("DS41_ENGRAM_TABLE" in x and "resident" in x for x in logs)
    PW.check_env(env)
    with pytest.raises(ValueError, match="ENGRAM_DEVICE"):  # allow-pytest.raises: host error, G0
        PW.check_env(dict(env, DS41_ENGRAM_DEVICE="on"))
    with pytest.raises(ValueError, match="DS41_ENGRAM_TABLE=shared"):  # allow-pytest.raises: host error, G0
        PW.check_env(dict(env, DS41_ENGRAM_TABLE="resident"))


def _rel7(dead=-1):
    w = torch.randint(0, 255, (64, 256), dtype=torch.int64).to(torch.uint8)
    s = torch.randint(120, 130, (64, 8), dtype=torch.int64).to(torch.uint8)
    t = types.SimpleNamespace(w=w.view(torch.float8_e4m3fn), s=s.view(torch.float8_e8m0fnu), in_ram=False)
    return types.SimpleNamespace(
        host_rows=types.SimpleNamespace(tables={1: t, 14: t}),
        hasher=types.SimpleNamespace(st=types.SimpleNamespace(DEAD=dead, cache=torch.zeros(2, 8, dtype=torch.int64))),
    )


def test_install_shared_engram_gives_rel7s_bytes():
    from models.demos.deepseek_v41_flash_d_p.tt import engram as PE

    m = _rel7()
    try:
        PW.install_shared_engram(m, log=lambda *a: None)
        w, s = PE._SHARED(1)
        t = m.host_rows.tables[1]
        assert w.dtype == torch.uint8 and w.data_ptr() == t.w.data_ptr() and s.data_ptr() == t.s.data_ptr()  # (no copy)
        new = t.w.view(torch.uint8).clone()
        t.w, t.in_ram = new.view(torch.float8_e4m3fn), True  # (rel7's load_ram swaps its tensors)
        assert PE._SHARED(1)[0].data_ptr() == new.data_ptr()
        with pytest.raises(ValueError, match="DEAD"):  # allow-pytest.raises: host error, G0
            PW.install_shared_engram(_rel7(dead=7), log=lambda *a: None)
        with pytest.raises(ValueError, match="no host Engram table"):  # allow-pytest.raises: host error, G0
            PW.install_shared_engram(types.SimpleNamespace(host_rows=None), log=lambda *a: None)
    finally:
        PE.install_shared(None)


def test_load_ram_background(monkeypatch):
    import threading

    from models.demos.blackhole.deepseek_v41_flash.tt import engram as E7

    seen = []

    class FakeTable:
        def __init__(self, sh, lid):
            self.lid, self.in_ram = lid, False

        def load_ram(self):
            seen.append((self.lid, threading.current_thread().name))
            self.in_ram = True

    monkeypatch.setattr(E7, "_MappedTable", FakeTable)
    assert E7.start_load_ram_background(None, []) is None
    tables, fut = E7.start_load_ram_background(None, [1, 14])
    assert fut.result(timeout=30) >= 0 and all(t.in_ram for t in tables.values())
    assert [x[0] for x in seen] == [1, 14] and all(x[1].startswith("engram_ram_bg") for x in seen)


def test_bind_engram_tail_only_while_the_wire_writes_rels_history():
    """es 12-03 18:42Z: PoneBackend.warm turns the wire's rel7-history writes off for its junk requests; P must keep its own tails there
    (the shared source read an unwritten history: CHECK raised at boot)"""
    st = types.SimpleNamespace(cache=torch.arange(40).reshape(2, 20), DEAD=-1)
    pst = types.SimpleNamespace(tail_src=None, tail_check=False)
    PW.bind_engram_tail(pst, True, st, 1, check=True)
    assert pst.tail_src(10, 3).tolist() == [27, 28, 29] and pst.tail_check is True
    PW.bind_engram_tail(pst, False, st, 1, check=True)  # (warm: no writes -> P's own tails, no check)
    assert pst.tail_src is None and pst.tail_check is False


def test_compose_prepack_on_top_of_share():
    env = {
        "DSV41_PONE": "1",
        "DS41_ENGRAM_TABLE": "resident",
        "DSV41_PONE_ENGRAM_SHARE": "1",
        "DSV41_PONE_ENGRAM_PREPACK": "1",
    }
    PW.compose_env(env, log=lambda *a: None)
    assert env["DS41_ENGRAM_TABLE"] == "shared" and env["DS41_ENGRAM_PREPACK"] == "on"
    PW.check_env(env)
    lone = {"DSV41_PONE": "1", "DSV41_PONE_ENGRAM_PREPACK": "1", "DSV41_PONE_ENGRAM_SHARE": "0"}  # (SHARE is composed on unless set 0)
    PW.compose_env(lone, log=lambda *a: None)
    assert "DS41_ENGRAM_PREPACK" not in lone  # (no SHARE: nothing composed, and refused)
    with pytest.raises(ValueError, match="PREPACK=1 needs"):  # allow-pytest.raises: host error, G0
        PW.check_env(lone)
