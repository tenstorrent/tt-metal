# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""DG.1 (OWNER 2026-12-02): the bounded-replay path with the engram tail ids FROM THE CHUNK HEADER, stateless.

tt-d-gen jazpur/dsv4-disag (05e483801) sends every chunk record with the 3 prompt ids before actual_start
(prefill_token_window 3: engine/include/engine/pipeline/prefill_wire.hpp:52-75, PAD_ID below position 0) and the
slot's cached prefix (replay_window: PrefillReplayMetadata, pipeline_types.hpp:58-63). The runner hands them to
runtime.prefill_chunk(prev_token_ids=, global_write_start=) (common/prefill prefill_runner.py; DS41PrefillRuntime
._run -> DS41DeviceState.take_engram_tail). ST.1 (tests/test_stateless.py) proved the replay path stateless with the
tail ids fed through the slot's id history (note_tokens, DS41-455: no header input then); this test drives the same
chunks through the header input instead, on the serving entry (single request, chunk = target.chunk):
    header/intact   R's N_CHUNKS replay chunks ([0, L), then [P_k - 128, P_k - 128 + L) with global_write_start
                    P_k), each with prev_token_ids = R's ids [s - 3, s) (PAD_ID below 0); nothing else feeds the slot
    header/other    as ST.1's "other": a prefix-hit request Q in R's slot between R's chunks (Q with its own header ids)
    header/wiped    as ST.1's "wiped": Q, then the slot's state freed, rebuilt and every device carry scrambled
    history/intact  ST.1's path (feed_tail -> note_tokens), no header ids: the reference the header must equal
Compared per chunk (test_stateless._compare: every computed layer's output and every served record of the slot):
each header world vs header/intact, and header/intact vs history/intact (the two tail sources give the same bytes).
Control (recorded, never gated): header/wiped with prev_token_ids = PAD_ID x 3 on every chunk (no tail) must differ.
Metrics: header_tail_mismatch_<world> (== 0), header_tail_compared_<world> (> 0), header_tail_control_noids.

    PYTHONPATH=$PWD BRINGUP_CHUNK=5120 scripts/run_safe_pytest.sh --run-all --no-precompile \\
        models/demos/deepseek_v41_flash_d_p/tests/test_header_tail.py
"""

from __future__ import annotations

import hashlib
import time

import pytest
import torch

import ttnn
from models.demos.common.bringup.core import metrics
from models.demos.common.bringup.reference.golden import Golden
from models.demos.common.bringup.testing.harness import device_timeout, mesh_parametrize, spec
from models.demos.deepseek_v41_flash_d_p.tests import test_stateless as ST

S = spec()
pytestmark = device_timeout(S)
BATCH_SHARED = True  # (the gate's one model load: testing/batch.device_model through adapter.load_model)
BATCH_MAX_SEQ = 147456  # (as test_stateless: the runtime's slot capacity; a literal, DS41-450)
MAX_SEQ = 147456
TOKEN_WINDOW = 3  # tt-d-gen's prefill_token_window for DeepSeek-V4.1 (the engram n-gram tail)
PAD_ID = 0xFFFFFFFF
SLOT = 20  # (slots 0-7 hold runtime.compile's warm-up junk; ST.1's single case slot)


def header_ids(ids: torch.Tensor, s: int) -> list[int]:
    """The record's token window: the prompt's ids at the TOKEN_WINDOW positions before ``s``, PAD_ID below 0."""
    got = [int(x) for x in ids[max(0, s - TOKEN_WINDOW) : s].tolist()]
    return [PAD_ID] * (TOKEN_WINDOW - len(got)) + got


class HeaderCase(ST.Case):
    """ST.Case's single request with the tail source chosen: ``mode`` header (prev_token_ids), history (ST.1's
    note_tokens) or none (PAD_ID x 3 in the header: the control)."""

    def __init__(self, bench, text, L: int, mode: str):
        super().__init__(bench, text, "single", 1, L, SLOT, False)
        self.mode = mode
        self.feed = mode == "history"

    def _call(self, slot, s, e, ws, ids_all, prev, record: bool) -> dict:
        ic = ST._ic()
        rt, model = self.b.runtime, self.b.model
        outs = {}
        layer = model.layer

        def wrapped(i, h, *a, **k):
            out = layer(i, h, *a, **k)
            if record and out is not h and getattr(out, "streams", None) is not None:
                st_b = b"".join(p.contiguous().view(torch.uint8).numpy().tobytes() for p in ic.chips(out.streams))
                pr_b = b"".join(p.contiguous().view(torch.uint8).numpy().tobytes() for p in ic.chips(out.pre))
                outs[int(i)] = hashlib.sha256(st_b + pr_b).hexdigest()
            return out

        inp = rt.make_chunk_input(ids_all[s:e].tolist(), s)
        kw = {} if prev is None else {"prev_token_ids": prev}
        model.layer = wrapped
        try:
            rt.prefill_chunk(inp, self.b.kv, slot_id=slot, actual_start=s, actual_end=e, global_write_start=ws, **kw)
            model.sync()
        finally:
            del model.layer
        ttnn.deallocate(inp)
        return outs

    def run(self, ids_of, k: int, slots=None, record: bool = True) -> list:
        from models.demos.deepseek_v41_flash_d_p.tt.packed import Segment

        s, e, ws = self.bounds[k]
        slot = (slots or self.slots)[0]
        ids = ids_of[0]
        prev = None
        if self.mode == "history":
            ST.feed_tail(self.b.runtime.state(self.b.kv, slot), ids, s, self.T)
        elif self.mode == "header":
            prev = header_ids(ids, s)
        else:
            prev = [PAD_ID] * TOKEN_WINDOW
        outs = self._call(slot, s, e, ws, ids, prev, record)
        if not record:
            return []
        seg = Segment(slot, s, e, ws)
        served = {
            key: v
            for key, v in self.b.served(seg).items()
            if not (key[0] in self.decoder and key[1] in ("0_window_kv", "snapshot"))
        }
        return [(dict(outs), served)]


@mesh_parametrize(timeout_s=3600)
def test_header_tail(mesh_device):
    if mesh_device is None:
        pytest.skip("device test")
    t0 = time.time()
    chunk = int(S.data["target"]["chunk"])
    ic = ST._ic()
    text = Golden.for_rung(S, "s56320").tokens().reshape(-1).long()
    bench = ic.Bench(mesh_device, S, MAX_SEQ // chunk * chunk, ST.SLOTS)
    fails = []
    try:
        T = ST.tail_len(bench.model)
        print(f"[header tail] chunk {chunk}, engram tail length {T}, header window {TOKEN_WINDOW}", flush=True)
        assert 0 < T <= TOKEN_WINDOW, f"the engram tail ({T} ids) must fit tt-d-gen's {TOKEN_WINDOW}-id window"
        ref, _ = HeaderCase(bench, text, chunk, "header").world("intact", 0)
        hist, _ = HeaderCase(bench, text, chunk, "history").world("intact", 0)
        print(f"[header tail] chunks {HeaderCase(bench, text, chunk, 'header').bounds}", flush=True)
        cells = {"history": hist}
        for w in ("other", "wiped"):
            cells[w], scr = HeaderCase(bench, text, chunk, "header").world(w, 1000)
            if w == "wiped":
                metrics.record("header_tail_scrambled", len(scr), first=scr[:4])
        for w, got in cells.items():
            bad, cnt, first = ST._compare(ref, got)
            metrics.record(f"header_tail_mismatch_{w}", int(bad), first=first[:8])
            metrics.record(f"header_tail_compared_{w}", int(cnt))
            print(f"[header tail] header/intact vs {w}: {bad} of {cnt} differ {first[:6]}", flush=True)
            if bad or not cnt:
                fails.append(f"{w}: {bad} of {cnt} differ, first {first[:6]}")
        got, _ = HeaderCase(bench, text, chunk, "none").world("wiped", 2000)
        bad, cnt, first = ST._compare(ref, got)
        metrics.record("header_tail_control_noids", int(bad), first=first[:8])
        print(f"[header tail] CONTROL no tail ids in the header (wiped): {bad} of {cnt} differ {first[:4]}", flush=True)
        if not bad:
            print("[header tail] WARNING: the no-ids control shows no difference", flush=True)
    finally:
        bench.close()
    metrics.record("header_tail_test_s", round(time.time() - t0, 1))
    assert not fails, "\n".join(fails)
