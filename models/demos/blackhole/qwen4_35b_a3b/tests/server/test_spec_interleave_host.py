# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""CPU, no device: spec-path prefill/decode interleave (QWEN4_SPEC_CHUNKED_PREFILL).  (1) The VLM class keeps the base class's chunked-prefill capability only behind the flag (default: the old False override).
(2) A lane that is half prefilled (chunk-hook ring partially filled, driver lane bound, no request in the verify block) rides K = 7 rounds of the other lanes untouched: parked by the model, no ring append,
no cold start at the hand-off (``_bind_done`` -> ``lane_prefilled``), and every stream, the late one included, equals its reference chain.  Run (repo root):
  PYTHONPATH=. python_env/bin/python -m pytest -p no:cacheprovider --confcutdir=models/demos/blackhole/qwen4_35b_a3b/tests -q <this file>"""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fake_mtp as fk  # noqa: E402
import fake_wide as fw  # noqa: E402
from test_adapter_serve_drafter_host import build, fr, prompt, spec  # noqa: E402,F401 (spec = fixture)

from models.demos.blackhole.qwen4_35b_a3b.ttnn.server import vlm  # noqa: E402


class _Base:
    model_capabilities = {"supports_chunked_prefill": True, "prefill_next_token_ids": True, "x": 1}


@pytest.mark.parametrize("flag,want", [(None, False), ("0", False), ("1", True)])
def test_vlm_capability_follows_the_flag(monkeypatch, flag, want):
    if flag is None:
        monkeypatch.delenv("QWEN4_SPEC_CHUNKED_PREFILL", raising=False)
    else:
        monkeypatch.setenv("QWEN4_SPEC_CHUNKED_PREFILL", flag)
    caps = vlm.declare_multimodal_class(_Base).model_capabilities
    assert caps["supports_chunked_prefill"] is want and caps["prefill_next_token_ids"] is want and caps["x"] == 1


def test_a_half_prefilled_lane_rides_k7_rounds_untouched_and_hands_off_warm(monkeypatch, spec):
    a, model, ring, sd = build(monkeypatch, B=4, K=7, cls=fr.ParkWide, folds=True)
    sim = fw.PluginSimK(a, spec, layout="slots")
    sL = 3
    sim._slot_for_new = lambda: next(s for s in range(a.B) if s != sL and s not in {r.slot for r in sim.reqs})
    lane = a.lanes.lane[sL]
    P = prompt(900, 300)
    a._tags[
        lane
    ] = "half"  # chunk 1 of 2 done: lane bound, ring holds [0, 256) (DraftChunkHook flush), no request row in any verify block
    a.driver.bound["half"] = lane
    ring.ring[lane], ring.dlen[lane], ring.lo[lane] = {p: 0 for p in range(256)}, 256, 0
    done = [sim.prefill(prompt(700 + i, 20 + i), 40) for i in range(3)]
    for _ in range(6):
        sim.step()  # K = 7 rounds + propose + flush-style commits with the half lane parked
        assert ring.dlen[lane] == 256 and sorted(ring.ring[lane]) == list(range(256))
        assert all(e[1] != lane for e in ring.log if e[0] in ("start", "reset"))
    first = fk.nxt(fk.prompt_state(P))  # final chunk: hand-off + the adapter's lane_prefilled
    ring.ring[lane], ring.dlen[lane] = {p: 0 for p in range(300)}, 300
    model.s[lane] = fk.prompt_state(P)
    model.parts.ple_host.contexts[lane] = ([0, 0] + list(P))[-2:]
    assert a._bind_done(lane, "half", None, SimpleNamespace(first_token=first, timings={}), 300) == first
    assert ("start", lane, 300) not in ring.log and sd.stats["ring_starts"] >= 1 and sd.stats["cold_starts"] == 0
    late = fw.ReqK(prompt=P, max_new=30, out=[first], x=first, pos=300, slot=sL)
    sim.reqs.append(late)
    done.append(late)
    sim.run()
    for r in done:
        assert r.out == fk.chain(r.prompt, r.max_new)
