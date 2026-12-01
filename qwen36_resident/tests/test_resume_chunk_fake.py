# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Host-only tests of (다-1) vllm_rows RESIDENT_RESUME_CHUNK: a cached prefix's resumed prefill (load_prefix + run_from,
a fresh pipeline) runs at the PP chunk PPPrefill.pick_resume_chunk gives for its own tokens and restored context, not
the whole prompt's; with the flag off, at the whole prompt's (the released behaviour). On the fakes of
test_answer_cache_fake (a prompt's boundary stored on the way, the answer's entry, the next turn's hit)."""
import pytest

pytest.importorskip("vllm_tt_plugin.spec_decode")

import qwen36_resident.tests.test_adaptive_fake as AF
import qwen36_resident.tests.test_answer_cache_fake as AC
import qwen36_resident.tests.test_vllm_rows_fake as F
from qwen36_resident import vllm_adaptive as A
from qwen36_resident import vllm_rows as VR


class ResumePP(AC.PrefixPP):
    """PrefixPP + pick_resume_chunk (a chunk no whole prompt runs at, so a run at it is told apart) and a record of
    the run_from calls"""

    RESUME = 3

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.asks, self.resumes = [], []

    def pick_resume_chunk(self, T, h):
        self.asks.append((T, h))
        return self.RESUME

    def run_from(self, ids, h, chunk=None, drain=True):
        self.resumes.append((len(ids), h, chunk, drain))
        super().run_from(ids, h, chunk=chunk, drain=drain)


def _chat(monkeypatch):
    monkeypatch.setattr(AC, "PrefixPP", ResumePP)
    monkeypatch.setattr(F, "PP_API", F.PP_API + ("pick_resume_chunk",))
    m, pf = AC.make(monkeypatch)
    monkeypatch.setattr(A, "PLAIN_HOLD", 10**6)
    run = AF.Runner(m)
    prompt = [(7 * i + 3) % V for i in range(40)]
    toks = AC._turn(run, 0, prompt, 30, plain=True)
    run.finish(0)
    turn2 = toks[:-1] + [(5 * i + 1) % V for i in range(9)]
    AC._turn(run, 0, turn2, 6, plain=True)
    return m, pf, prompt, turn2


V = F.V


def test_resumed_runs_at_their_own_chunk(monkeypatch):
    """the miss's run past its stored boundary (32) and the next turn's run past the answer entry (64) both ask
    pick_resume_chunk with their own (tokens, restored prefix) and run at its answer"""
    m, pf, prompt, turn2 = _chat(monkeypatch)
    pp = m.engine.pp._obj
    # turn 1: prefill to 32, store, load_prefix(32), the rest (39 prompt tokens: all but the last); turn 2: hit at 64
    assert [(n, h) for n, h, _, _ in pp.resumes] == [(39, 32), (len(turn2) - 1, 64)], pp.resumes
    assert pp.asks == [(39 - 32, 32), (len(turn2) - 1 - 64, 64)], pp.asks
    assert all(c == ResumePP.RESUME and drain for _, _, c, drain in pp.resumes), pp.resumes
    assert m.engine.prefix_cache.stats["hit_tokens"] >= 64, m.engine.prefix_cache.stats


def test_flag_off_keeps_the_whole_prompts_chunk(monkeypatch):
    """RESIDENT_RESUME_CHUNK=0: every resumed run at the whole prompt's chunk (pick_chunk of its length), no ask"""
    monkeypatch.setattr(VR, "RESUME_CHUNK", False)
    m, pf, prompt, turn2 = _chat(monkeypatch)
    pp = m.engine.pp._obj
    assert not pp.asks, pp.asks
    assert [c for _, _, c, _ in pp.resumes] == [pp.pick_chunk(39), pp.pick_chunk(len(turn2) - 1)], pp.resumes


def test_pp_without_the_method_keeps_the_whole_prompts_chunk(monkeypatch):
    """a PP without pick_resume_chunk (an older prefill): the whole prompt's chunk, as before"""
    m, pf = AC.make(monkeypatch)
    assert m.engine.resume_chunk(7, 32, 64) == 64
