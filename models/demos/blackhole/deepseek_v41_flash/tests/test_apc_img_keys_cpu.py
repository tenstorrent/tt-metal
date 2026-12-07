# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""CPU tests (no device) of the image-aware prefix cache keys: text literal, vLLM image identifiers in the chain, hit snap, flags off. Run (from the worktree root):
python_env/bin/python -m pytest --noconftest -c /dev/null --rootdir=/tmp models/demos/blackhole/deepseek_v41_flash/tests/test_apc_img_keys_cpu.py -q
"""

import numpy as np
import pytest
import torch

from models.demos.blackhole.deepseek_v41_flash.tt import apc_paged as AP
from models.demos.blackhole.deepseek_v41_flash.tt import image_keys as IK
from models.demos.blackhole.deepseek_v41_flash.tt.prefix_cache import PrefixCache, PrefixSnapshot
from models.demos.blackhole.deepseek_v41_flash.tt.vision_state import VisionBook, VisionSeq

C, IMG = 512, 129264


def toks(seed, n):
    return np.random.default_rng(seed).integers(1, 100000, size=n, dtype=np.int64)


def with_img(t, o, n):
    t = t.copy()
    t[o : o + n] = IMG
    return t


def mk(**kw):
    d = dict(rows=2, users_per_row=2, pages_per_row=400, halo_a=16, halo_b=8, key_slots=64, zone=2560)
    d.update(kw)
    return AP.BlockIndex(**d)


def run(idx, rid, key, e, mm=None, salt=b"", user=None):
    """one request as the model drives it; ``key`` = key tokens (the hook's answer). -> hit"""
    plan = idx.plan_hit(rid, key, e, salt=salt, spans=[(o, n) for o, n, *_ in mm] if mm else None)
    if plan.hit_tokens:
        idx.bind(rid, plan.hit_tokens)
    else:
        user = next(u for r in range(idx.rows) for u in idx.free_users(r))
        idx.bind(rid, 0, user=user)
    idx.restored(rid)
    idx.page_table(rid, e)
    for st in range(plan.hit_tokens, e // C * C, C):
        cp = idx.begin_chunk(rid, st, st + C, key, e, salt=salt)
        if cp is not None:
            idx.finish_chunk(cp)
    idx.release(rid)
    return plan.hit_tokens


# ---- key tokens ------------------------------------------------------------------------------------------------------
def test_key_tokens_substitution_and_plain():
    t = with_img(toks(1, 3000), 600, 300)
    a = IK.key_tokens_from_mm(t, [(600, 300, "A")])
    assert (a[600:900] == IK.span_value("A")).all() and (a[:600] == t[:600]).all() and (a[900:] == t[900:]).all()
    assert IK.span_value("A") < 0 and IK.span_value("A") != IK.span_value("B")
    assert (IK.key_tokens_from_mm(t, []) == t).all()  # no images: the plain tokens (the literal stays a token)
    assert IK.key_tokens_from_mm(t, [(600, 300, None)]) is None  # image without identifier: not keyable


def test_text_literal_is_plain_in_the_chain():
    t = toks(2, 2600)
    t[700] = IMG  # the literal in plain text
    key = IK.key_tokens_from_mm(t, None)
    assert key[700] == IMG and AP.chain_digests(key) == AP.chain_digests(t)
    idx = mk()
    assert run(idx, "a", key, 2600) == 0
    assert run(idx, "b", IK.key_tokens_from_mm(t, []), 2600) == 2048  # hits (margin 128: 2600 - 128 -> 2048)


def test_same_text_two_images_never_share_a_block_same_image_hits():
    base = with_img(toks(3, 4200), 600, 300)
    mmA, mmB = [(600, 300, "A")], [(600, 300, "B")]
    idx = mk()
    assert run(idx, "a", IK.key_tokens_from_mm(base, mmA), 4200, mmA) == 0
    # blocks before the image (0..512) are shared, from the one that overlaps the image on they differ
    assert run(idx, "b", IK.key_tokens_from_mm(base, mmB), 4200, mmB) == 512
    h = run(idx, "a2", IK.key_tokens_from_mm(base, mmA), 4200, mmA)
    assert (
        h >= 3584 and h % C == 0
    )  # (halo records of the zone rule decide the exact point); the image 600..900 lies fully inside the hit


def test_image_after_the_hit_does_not_matter_and_other_position_differs():
    t = toks(4, 4200)
    mm1, mm2 = [(2600, 300, "A")], [(2700, 300, "A")]
    idx = mk()
    run(idx, "a", IK.key_tokens_from_mm(with_img(t, 2600, 300), mm1), 4200, mm1)
    other = IK.key_tokens_from_mm(with_img(t, 2700, 300), mm2)
    assert run(idx, "b", other, 4200, mm2) == 2560  # the blocks that end before either image (<= 2560) are shared


def test_hit_inside_an_image_snaps_back_to_before_it():
    base = with_img(toks(5, 3000), 1100, 700)  # image 1100..1800 crosses 1536
    mm = [(1100, 700, "A")]
    idx = mk(strict_spans=True)  # DSV41_APC_IMG_KEYS: the hit lookup passes the spans
    key = IK.key_tokens_from_mm(base, mm)
    run(idx, "a", key, 3000, mm)
    # the deepest resident hit would be 2560 (>= span end): fine
    assert run(idx, "b", key, 3000, mm) == 2560 - 2560 % C
    assert run(mk(), "z", key, 3000, mm) == 0  # (fresh index, nothing cached)
    # a prompt that ends inside the image: cap the hit by the prompt length, boundaries 1536 is inside -> snap to 1024
    short = base[: 1700 + 128]
    mm2 = [(1100, 700, "A")]
    h = run(idx, "c", IK.key_tokens_from_mm(short, mm2), len(short), mm2)
    assert h == 1024  # 1536 would end inside the span 1100..1800
    idx2 = mk()  # without the spans rule the deepest resident block wins (documents the difference)
    run(idx2, "a", key, 3000, mm)
    assert run(idx2, "c", IK.key_tokens_from_mm(short, mm2), len(short), mm2) == 1536


def test_snap_function():
    assert IK.snap_hit(1536, [(1100, 700)], 512) == 1024
    assert IK.snap_hit(2048, [(1100, 700)], 512) == 2048
    assert IK.snap_hit(1100, [(1100, 700)], 512) == 1024  # (a grid point at or before the span start)
    assert IK.snap_hit(1536, [(1100, 700), (1300, 400)], 512) == 1024
    assert IK.snap_hit(2048, [(1100, 700)], 512) == 2048
    # two close images: the boundary below the second lies inside the first
    assert IK.snap_hit(1536, [(1000, 300), (1300, 400)], 512) == 512
    assert IK.cut_end_spans([(1000, 300), (1300, 400)], 1536, 512) == 512


def test_dead_mask():
    m = IK.dead_mask([(2, 3, "A"), (8, 5, "B")], 10)
    assert m.tolist() == [False, False, True, True, True, False, False, False, True, True]


def test_salt_in_first_block_only():
    t = toks(6, 3000)
    idx = mk()
    run(idx, "a", t, 3000, salt=IK.salt_bytes("s1"))
    assert run(idx, "b", t, 3000, salt=IK.salt_bytes("s2")) == 0
    assert run(idx, "c", t, 3000, salt=IK.salt_bytes("s1")) == 2560 - 2560 % C
    assert run(idx, "d", t, 3000, salt=b"") == 0


def test_flag_off_digests_unchanged():
    t = toks(7, 3000)
    assert AP.chain_digests(IK.key_tokens_from_mm(t, [])) == AP.chain_digests(t)


# ---- host tier ---------------------------------------------------------------------------------------------------------
def host(monkeypatch, literal=True):
    monkeypatch.setenv("DSV41_APC_IMAGES", "1")
    monkeypatch.setenv("DSV41_APC_LITERAL", "1" if literal else "0")
    c = PrefixCache(None, 512, 10**7)
    c.image_token_id = IMG
    return c


def put(c, kt, t, s):
    snap = PrefixSnapshot(
        s=s, toks=torch.as_tensor(t[:s]).long().clone(), pool={0: torch.zeros(100, dtype=torch.bfloat16)}
    )
    snap.ktoks = None if kt is t else torch.as_tensor(kt[:s]).long().clone()
    return c.store.put(snap)


def test_host_literal_text_prompt_hits(monkeypatch):
    c = host(monkeypatch)
    t = torch.as_tensor(toks(8, 4000))
    t[300] = IMG
    c.set_mm(0, [])  # text-only request
    assert c._keyed(t, 4000, None, None, 0) is t
    assert put(c, t, t, 1024)
    assert c.lookup(0, t, 4000).s == 1024
    # flag off: the old bypass
    c2 = host(monkeypatch, literal=False)
    assert c2._keyed(t, 4000, None, None, 0) is None and c2.lookup(0, t, 4000) is None


def vseq(t, spans, keys):
    types = torch.full((t.numel(),), -1, dtype=torch.int64)
    rows = []
    for s, k in spans:
        types[s : s + k] = 0
        rows.append((s, torch.zeros(k, 4, dtype=torch.bfloat16)))
    return VisionSeq(types, rows, keys)


def test_host_image_prompt_with_literal_in_text_is_not_confused(monkeypatch):
    c = host(monkeypatch)
    t = torch.as_tensor(with_img(toks(9, 4000), 600, 100))
    t[10] = IMG  # a literal before the image
    c.set_mm(0, [(600, 100, "x")])
    vs = vseq(t, [(600, 100)], ["aa" * 20])
    assert c._keyed(t, 1024, vs, 1024, 0) is None  # the literal is not explained by a span: never cached (safe)
    c.set_mm(1, [(600, 100, "x")])
    assert c._has_image(t, 1024, vs, 1) and not c._has_image(t, 500, None, 1)  # no image starts before 500


def test_restore_dead_uses_the_key_tokens(monkeypatch):
    # the DEAD rule of ``restore_users``: positions with negative key tokens only (the literal is not dead)
    kt = torch.as_tensor(IK.key_tokens_from_mm(with_img(toks(10, 1024), 600, 100), [(600, 100, "A")]))
    assert int((kt < 0).sum()) == 100


def test_locate_spans_breaks_on_a_literal_before_the_image_but_offsets_do_not():
    from models.demos.blackhole.deepseek_v41_flash.tt import vision_state as VSt

    t = with_img(toks(11, 400), 100, 30)
    t[5] = IMG
    try:  # the old token search picks the literal at 5 (documents the defect; update_many(mm_spans=) avoids it)
        VSt.locate_spans(torch.as_tensor(t), [30], IMG)
        raised = False
    except ValueError:
        raised = True
    assert raised


class _FakeVision:
    a = type("A", (), {"ratio": 1, "patch": 14, "dim": 8})()

    def image_rows_many(self, jobs):
        return [torch.zeros(types.numel(), 8, dtype=torch.bfloat16) for _p, _h, _w, types in jobs]


def _book_inputs(n_stripped):
    t = torch.as_tensor(toks(12, 400))
    t[5] = IMG  # a literal before the images
    t[100:122] = IMG  # image 1 (4 x 4 patches -> 4 * 5 + 2 = 22 tokens)
    t[200:222] = IMG  # image 2
    pv = torch.zeros(16, 588, dtype=torch.bfloat16)
    grids = torch.tensor([[1, 4, 4]])
    mm = [(100, 22, "a"), (200, 22, "b")][2 - (1 + n_stripped) :]
    return t, pv, grids, mm


def test_vision_book_places_spans_from_vllm_offsets_with_a_stripped_image():
    t, pv, grids, mm = _book_inputs(1)  # image 1 inside the prefix hit: no pixels; only image 2 has them
    book = VisionBook(_FakeVision(), IMG, cache_images=0)
    out = book.update_many([(0, t, 300, pv, grids, 256)], mm_spans={0: [(100, 22, "a"), (200, 22, "b")]})[0]
    assert [s for s, _ in out.spans] == [200]  # located by offset, not by the literal at 5
    assert bool((out.types[100:122] >= 0).all()) and bool((out.types[200:222] >= 0).all()) and int(out.types[5]) < 0


def test_vision_book_falls_back_to_token_search_when_lengths_disagree():
    t, pv, grids, _ = _book_inputs(1)
    t[5] = 1  # no literal: the old search works
    book = VisionBook(_FakeVision(), IMG, cache_images=0)
    out = book.update_many([(0, t, 300, pv, grids, 0)], mm_spans={0: [(100, 22, "a"), (200, 30, "b")]})[0]
    assert [s for s, _ in out.spans] == [100]  # the grid says 22 tokens for the first image: found by search, no crash


def _stub():
    from models.demos.blackhole.deepseek_v41_flash.tt import apc_paged_model as APM

    class _P(APM.PagedApc):
        def __init__(self):
            self.info, self.ktok, self.rid, self.auto, self.noc, self.plen = {}, {}, {}, set(), set(), {}

            class _I:
                def release_user(self, u):
                    pass

                def release(self, r):
                    pass

            self.idx = _I()

    return _P()


def test_request_info_lifecycle(monkeypatch):
    # device run 2026-11-25 (.45): the adapter calls set_info before the model's pool.release(b) -> drop_user; dropping the info there made every salted / image request commit with
    # the plain key tokens and no salt while the hook planned with them: no hit at all. Rules now: a fresh entry survives the release of the user's OLD request, is consumed by the bind of
    # the new one, a later drop (finish / abort / preempt) removes it, a new set_info always overwrites.
    monkeypatch.setenv("DSV41_APC_IMG_KEYS", "1")
    p = _stub()
    # request A: set_info -> release of the old request (drop) -> bind -> pieces -> finish
    p.set_info(3, [(100, 22, "a")], "saltA", "A")
    p.drop_user(3)
    assert p.info[3][1] == b"saltA" and p.info[3][0] == [(100, 22, "a")]
    p.rid[3] = "A"
    p._consume_info(3)
    p.set_info(3, [(100, 22, "a")], "saltA", "A")  # a continuation piece of the same request
    assert p.info[3][2] is False  # still consumed: the finish below must clear it
    p.drop_user(3)  # request A finished
    assert 3 not in p.info and p._salt(3) == b""
    # request B on the same user: its own keys, never A's
    p.set_info(3, [(200, 30, "b")], "saltB", "B")
    p.drop_user(3)
    assert p._salt(3) == b"saltB" and p.info[3][0] == [(200, 30, "b")]
    p.rid[3] = "B"
    p._consume_info(3)
    p.drop_user(3)  # aborted
    assert 3 not in p.info


def test_request_info_overwritten_and_prefix_hit_start(monkeypatch):
    monkeypatch.setenv("DSV41_APC_IMG_KEYS", "1")
    p = _stub()
    p.set_info(1, [(10, 5, "x")], "s1", "R1")  # R1 never bound (aborted while waiting)
    p.set_info(1, [], "s2", "R2")  # R2 on the same user overwrites it
    assert p.info[1][1] == b"s2" and p.info[1][0] == []
    # a prefix hit start: no drop_user at its start (pool.release only runs for start 0), the hit bind consumes the entry
    p._consume_info(1)
    p.drop_user(1)
    assert 1 not in p.info


def _agentx_like_prompts(n_conv=60, max_len=60000):
    """prompts shaped like the AgentX traces (semianalysisai cc-traces-weka: per request the list of 64-token block ids ``hash_ids``; the client turns each block id into a fixed token block): the tokens
    of block id h are drawn from a RNG seeded with h, so prompts of one conversation share a prefix exactly like the real ones. Skipped when the dataset is not on this host.
    """
    import glob
    import json

    import pyarrow as pa

    fs = sorted(
        glob.glob(
            "/mnt/tt-data/ssinghal/hy4-logs/program/dsH/agentx_hf/datasets/semianalysisai___cc-traces-weka-062126/default/0.0.0/*/*00000-of*.arrow"
        )
    )
    if not fs:
        pytest.skip("AgentX trace dataset not available")
    try:
        t = pa.ipc.open_stream(open(fs[0], "rb")).read_all()
    except Exception:
        t = pa.ipc.open_file(open(fs[0], "rb")).read_all()
    out = []
    for row in t.slice(0, n_conv).to_pylist():
        for r in row["requests"][:12]:
            ids = json.loads(r).get("hash_ids") or []
            if not ids:
                continue
            toks = np.concatenate([np.random.default_rng(h).integers(1, 100000, size=64, dtype=np.int64) for h in ids])
            if 0 < len(toks) <= max_len:
                out.append(toks)
    return out


def test_image_key_flags_change_nothing_for_text_only_prompts(monkeypatch):
    # text-only prompts without the literal: the hook's key tokens and every block key of the chain are identical with the flags off and on (the hit behaviour of the text path is unchanged)
    from models.demos.blackhole.deepseek_v41_flash.tt import apc_paged_model as APM

    class _H(APM.PagedApc):
        def __init__(self):
            self.image_token_id = IMG

    prompts = _agentx_like_prompts()
    assert len(prompts) >= 30
    h = _H()
    keys_off, keys_on = [], []
    for fl in ("0", "1"):
        monkeypatch.setenv("DSV41_APC_IMG_KEYS", fl)
        monkeypatch.setenv("DSV41_APC_LITERAL", fl)
        monkeypatch.delenv("TT_MM_PREFIX_CACHE", raising=False)
        for t in prompts:
            kt = h._key_tokens(t, None)
            assert kt is not None
            (keys_off if fl == "0" else keys_on).append(AP.chain_digests(kt))
    assert keys_off == keys_on
    assert keys_on[0] == AP.chain_digests(prompts[0])  # and equal to the chain of the plain tokens
