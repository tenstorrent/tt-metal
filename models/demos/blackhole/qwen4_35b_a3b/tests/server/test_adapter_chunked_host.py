# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""CPU, no device (D-628): chunked prefill THROUGH the plugin adapter.  The plugin gives ``prefill_forward`` one chunk of a long prompt per call (``prompt_lens`` = the chunk end, ``start_pos`` = its start,
``next_token_ids`` = the next chunk's first token, -1 on the last) with a decode step possibly in between; the adapter takes the full prompt from the admission hold, keeps a resumable driver job per request and
returns the first token with the LAST chunk.  Same toy driver as ``test_adapter_prefix_host`` plus ``begin_job`` (a job = the toy prefill loop, stepped)."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_adapter_prefix_host as t  # noqa: E402

fk = t.fk
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server import adapter as ad  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.admission import ADMIT  # noqa: E402

CH, CONTEXT = t.CH, t.CONTEXT
prompt, first, cold_first, idle = t.prompt, t.first, t.cold_first, t.idle


class Job:
    """The toy driver's prefill loop as a resumable job (grid CH, like ``PDriver.prefill_forward``)."""

    def __init__(self, drv, ids, tag, user, start, restore, on_chunk, reserve_rows):
        self.d, self.ids, self.tag, self.user, self.on_chunk, self.closed = drv, ids, tag, user, on_chunk, False
        self.b, self.n = SimpleNamespace(user=user), len(ids)
        pg = drv.model.paged
        pg.reserve(user, t.CONTEXT + 128 if reserve_rows is None else reserve_rows)
        if start:
            drv.st[user] = None
            restore(self.b)
        else:
            drv.st[user] = 0
        self.pos = start
        drv.bound[tag] = user

    def boundaries(self):
        out, p = [], self.pos
        while p < self.n:
            p = min(self.n, (p // CH + 1) * CH)
            out.append(p)
        return out

    @property
    def done(self):
        return self.pos >= self.n

    def step(self, until=None):
        if self.closed:
            raise ValueError("closed")
        if until is not None and until < self.pos:
            return 0
        if until is not None and until != self.pos and until not in self.boundaries():
            raise ValueError(f"cut at {until} is not a chunk boundary")
        d, pg = self.d, self.d.model.paged
        pair, u = pg.where(self.user)
        while self.pos < self.n and (until is None or min(self.n, (self.pos // CH + 1) * CH) <= until):
            end = min(self.n, (self.pos // CH + 1) * CH)
            if d.fail_at is not None and end >= d.fail_at:
                self.abort()
                raise RuntimeError("device error")
            d.model.kv[pair][pg.rowmaps[pair].rows(u, np.arange(self.pos, end))] = t.kv_val(
                self.ids[self.pos : end], self.pos
            )
            for tok in self.ids[self.pos : end]:
                d.st[self.user] = fk.upd(d.st[self.user], tok)
            d.ran.append((self.pos, end))
            if self.on_chunk is not None:
                self.on_chunk(self.b, end)
            self.pos = end

    def finish(self):
        d, pg = self.d, self.d.model.paged
        pair, u = pg.where(self.user)
        got = d.model.kv[pair][pg.rowmaps[pair].rows(u, np.arange(self.n))]
        assert (got == t.kv_val(self.ids)).all(), "the lane's KV rows are not the prompt's"
        d.model.s[self.user] = d.st[self.user]
        d.model.parts.ple_host.contexts[self.user] = ([0, 0] + list(self.ids))[-2:]
        d.log.append((self.tag, self.user, self.n))
        self.closed = True
        return SimpleNamespace(first_token=fk.nxt(int(d.st[self.user])))

    def abort(self):
        if not self.closed:
            self.closed = True
            self.d.bound.pop(self.tag, None)
            self.d.model.paged.release(self.user)
            self.d.aborted.append(self.tag)


class JDriver(t.PDriver):
    def __init__(self, model):
        super().__init__(model)
        self.aborted, self.jobs = [], 0

    def begin_job(
        self, ids, tag, user=None, start=0, restore=None, on_chunk=None, vision=None, reserve_rows=None, splits=()
    ):
        if user in self.bound.values():
            raise RuntimeError(f"SlotBusy: lane {user}")
        self.jobs += 1
        return Job(self, ids, tag, user, start, restore, on_chunk, reserve_rows)


def chunked(monkeypatch, **kw):
    monkeypatch.setenv("QWEN4_ADMISSION", "1")
    monkeypatch.setenv(
        "QWEN4_PREFIX_CACHE", "1"
    )  # the capability helper reads the env (the toy builds its cache by hand)
    monkeypatch.setenv("QWEN4_CHUNKED_PREFILL", "1")
    a, model, drv, pg = t.make(**kw)
    jd = JDriver(model)
    jd.model = model
    a.driver = jd
    a.prefix.store.drv = jd
    assert a.gate is not None
    return a, model, jd, pg


def chunk_call(a, rid, p, start, end, slot, final):
    """One plugin step of request ``rid``: tokens[:end], start_pos start, the next token id (or -1 on the last chunk)."""
    toks = torch.tensor([p[:end]], dtype=torch.int64)
    nxt = torch.tensor([-1 if final else p[end]], dtype=torch.int64)
    return a.prefill_forward(
        toks,
        None,
        None,
        prompt_lens=np.array([end]),
        start_pos=np.array([start]),
        empty_slots=[slot],
        request_ids=[rid],
        next_token_ids=nxt,
    )


def admit(a, rid, p, max_tokens=64):
    adm = a.admit_request(rid, p, max_tokens, ())
    assert adm.verdict == ADMIT, adm
    return adm


def test_capabilities_follow_the_flag_and_need_the_cache_and_the_gate(monkeypatch):
    monkeypatch.delenv("QWEN4_CHUNKED_PREFILL", raising=False)
    monkeypatch.setenv("QWEN4_ADMISSION", "1")
    off = t.fresh(monkeypatch, QWEN4_PREFIX_CACHE="1")
    assert (
        off.model_capabilities["supports_chunked_prefill"] is False
        and "prefill_next_token_ids" not in off.model_capabilities
    )
    on = t.fresh(monkeypatch, QWEN4_PREFIX_CACHE="1", QWEN4_CHUNKED_PREFILL="1")
    assert (
        on.model_capabilities["supports_chunked_prefill"] is True
        and on.model_capabilities["prefill_next_token_ids"] is True
    )
    monkeypatch.delenv("QWEN4_ADMISSION")
    nogate = t.fresh(
        monkeypatch, QWEN4_PREFIX_CACHE="1", QWEN4_CHUNKED_PREFILL="1"
    )  # no gate: the hold cannot carry the prompt
    assert nogate.model_capabilities["supports_chunked_prefill"] is False


def test_a_prompt_in_three_chunks_equals_the_one_call_and_decode_lanes_are_untouched(monkeypatch):
    a, model, drv, pg = chunked(monkeypatch)
    P = prompt(1, 1000)  # CH 256: chunks end at 512, 768, 1000
    admit(a, "long", P)
    assert (
        first(chunk_call(a, "long", P, 0, 512, 5, False)) == [0] and drv.jobs == 1 and not a.gate.holds
    )  # the hold is over after the first call
    lane = a._chunk["long"].lane
    assert lane in a._tags and a._chunk["long"].job.pos == 512 and a._occupied_lanes() == [lane]
    # a short request prefills whole on another lane while the long one waits for its next chunk: it must not be routed onto the long one's lane
    S = prompt(2, 300)
    adm = admit(a, "short", S)
    res = t.call(a, [S], slots=[2], request_ids=["short"])
    assert (
        first(res) == [cold_first(S)]
        and a.lanes.lane[2] != lane
        and sorted(a._occupied_lanes()) == sorted({lane, a.lanes.lane[2]})
    )
    assert first(chunk_call(a, "long", P, 512, 768, 5, False)) == [0]
    assert first(chunk_call(a, "long", P, 768, 1000, 5, True)) == [cold_first(P)]  # == the one-call prefill
    assert not a._chunk and a._tags[lane] and a.stats.prefills >= 2
    a.release_request(5)
    a.release_request(2)
    idle(a, pg)
    assert {(0, 256), (256, 512), (512, 768), (768, 1000)} <= set(
        drv.ran
    )  # the long prompt ran as its four plan chunks


def test_a_chunk_resumes_at_a_prefix_hit_and_the_hit_equals_cold(monkeypatch):
    a, model, drv, pg = chunked(monkeypatch)
    P = prompt(3, 1000)
    admit(a, "c", P)
    assert first(chunk_call(a, "c", P, 0, 1000, 0, True)) == [cold_first(P)]  # a whole prompt in one call: the old path
    a.release_request(0)
    Q = P[:900] + prompt(30, 700)  # shares 768 tokens (3 records) with P: a hit resumes at 768, then two chunks
    adm = admit(a, "h", Q)
    assert adm.hit_tokens == 768
    assert first(chunk_call(a, "h", Q, 768, 1024, 1, False)) == [0]
    assert first(chunk_call(a, "h", Q, 1024, len(Q), 1, True)) == [cold_first(Q)]
    a.release_request(1)
    idle(a, pg)


def test_scheduler_cuts_below_the_hit_resume_position_are_noops_and_the_request_completes(monkeypatch):
    # D-673: the scheduler counted no hit (stage A starts at 0) but the model resumes at 768: the cut [0, 512) is already served, [512, 1024) runs from 768
    a, model, drv, pg = chunked(monkeypatch)
    P = prompt(3, 1000)
    admit(a, "c", P)
    assert first(chunk_call(a, "c", P, 0, 1000, 0, True)) == [cold_first(P)]
    a.release_request(0)
    Q = P[:900] + prompt(30, 700)
    assert admit(a, "h", Q).hit_tokens == 768
    ran0 = len(drv.ran)
    assert (
        first(chunk_call(a, "h", Q, 0, 512, 1, False)) == [0] and len(drv.ran) == ran0
    )  # nothing ran, the job was not restarted
    assert first(chunk_call(a, "h", Q, 512, 1024, 1, False)) == [0] and drv.ran[ran0:] == [(768, 1024)]
    assert first(chunk_call(a, "h", Q, 1024, len(Q), 1, True)) == [cold_first(Q)]
    a.release_request(1)
    idle(a, pg)


def test_a_restart_with_the_same_id_drops_the_old_job_and_a_release_gives_the_lane_back(monkeypatch):
    a, model, drv, pg = chunked(monkeypatch)
    P = prompt(4, 1000)
    admit(a, "r", P)
    chunk_call(a, "r", P, 0, 512, 0, False)
    lane = a._chunk["r"].lane
    a.release_admission("r")
    admit(a, "r", P)  # preempted and re-admitted: the call starts at 0 again
    assert first(chunk_call(a, "r", P, 0, 512, 0, False)) == [0] and drv.jobs == 2 and len(drv.aborted) == 1
    a.release_request(0)  # the plugin aborts the request mid-prefill
    assert not a._chunk and not a._tags and len(drv.aborted) == 2
    idle(a, pg)
    assert lane in range(8)


def test_a_device_error_in_a_later_chunk_gives_everything_back(monkeypatch):
    a, model, drv, pg = chunked(monkeypatch)
    P = prompt(5, 1000)
    admit(a, "f", P)
    chunk_call(a, "f", P, 0, 512, 0, False)
    drv.fail_at = 700
    with pytest.raises(RuntimeError, match="device error"):  # allow-pytest.raises: --noconftest
        chunk_call(a, "f", P, 512, 768, 0, False)
    assert not a._chunk and not a._tags
    idle(a, pg)
    drv.fail_at = None
    admit(a, "g", P)
    assert first(chunk_call(a, "g", P, 0, 1000, 0, True)) == [cold_first(P)]  # the lane and pages are reusable


def test_an_intermediate_chunk_without_the_hold_and_a_token_mismatch_are_refused(monkeypatch):
    a, model, drv, pg = chunked(monkeypatch)
    P = prompt(6, 1000)
    with pytest.raises(ad.Qwen4RequestError, match="admission hold"):  # allow-pytest.raises: --noconftest
        chunk_call(a, "nohold", P, 0, 512, 0, False)
    idle(a, pg)
    admit(a, "m", P)
    Q = P[:300] + [x + 1 for x in P[300:]]
    with pytest.raises(ValueError, match="differ from the admitted prompt"):  # allow-pytest.raises: --noconftest
        chunk_call(a, "m", Q, 0, 512, 0, False)
    a.release_admission("m")
    idle(a, pg)


def test_the_flag_off_path_never_enters_the_chunked_code(monkeypatch):
    monkeypatch.setenv("QWEN4_ADMISSION", "1")
    monkeypatch.setenv("QWEN4_PREFIX_CACHE", "1")
    monkeypatch.delenv("QWEN4_CHUNKED_PREFILL", raising=False)
    a, model, drv, pg = t.make()
    P = prompt(7, 600)
    admit(a, "w", P)
    res = t.call(a, [P], slots=[0], request_ids=["w"], next_token_ids=torch.tensor([-1]))
    assert first(res) == [cold_first(P)] and not a._chunk
    a.release_request(0)
    idle(a, pg)


def test_a_call_mixing_an_intermediate_chunk_and_a_last_chunk_returns_one_hot_logits(monkeypatch):
    """The plugin host-samples such a call and reads [rows, 1, vocab]; (N, 1) token ids were refused as 'malformed logits' (run C, mnbt 8192)."""
    a, model, drv, pg = chunked(monkeypatch)
    a._vocab = fk.VOCAB
    P, S = prompt(1, 1000), prompt(2, 300)
    admit(a, "long", P)
    admit(a, "short", S)
    toks = torch.zeros(2, 512, dtype=torch.int64)
    toks[0, :512], toks[1, :300] = torch.tensor(P[:512]), torch.tensor(S)
    res = a.prefill_forward(
        toks,
        None,
        None,
        prompt_lens=np.array([512, 300]),
        start_pos=np.array([0, 0]),
        empty_slots=[5, 2],
        request_ids=["long", "short"],
        next_token_ids=torch.tensor([P[512], -1]),
    )
    res = res[0] if isinstance(res, tuple) else res  # (logits, rope_deltas) when the model is an mrope one (the toy is)
    assert tuple(res.shape) == (2, 1, fk.VOCAB) and res.dtype == torch.float32
    assert int(res[1, 0].argmax()) == cold_first(S) and not res[0].any()  # the intermediate row samples nothing
    assert first(chunk_call(a, "long", P, 512, 768, 5, False)) == [0]  # the long prompt goes on
    assert first(chunk_call(a, "long", P, 768, 1000, 5, True)) == [cold_first(P)]
    a.release_request(5)
    a.release_request(2)
    idle(a, pg)
