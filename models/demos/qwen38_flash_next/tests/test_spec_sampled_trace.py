# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The traced sampled verify step (item 6, tt/spec_trace.py SlotVerifyTrace(sampled=True)) and the read-back of its
outputs (tt/model.py VerifySampledOutputs, _candidates_host on verify rows): host tests, no device (ttnn calls are
stubbed, the model is a stand-in).

- a sampling step replays the width's sampled variant: verify replay, wait, the candidates read, the host targets, the
  targets written as the MTP head's ids, MTP replay, wait, the drafts read; its commit replays the sampled commit trace;
- an all-greedy step on the same trace replays the greedy traces exactly as before (the sampled variant untouched);
- with the device feedback (picks_on_device) the sampled variant's greedy picks and MTP drafts are merged on device
  and read as ids (as the greedy traces'), not as each chip's (index, value) pair merged on the host;
- a sampling step on a trace captured without the sampled variant is refused;
- with the accept on device (tt/accept_device.py), a greedy step replays its accept trace and its commit only records
  the selection; a sampled step between greedy ones replays no accept trace, and its commit writes the GDN selection
  from the host (the device accept is greedy only);
- VerifySampledOutputs lays the token-major rows out as [rows, cols, n, ...] (the layout of verify_picks), and
  _candidates_host reads M rows per mesh row (cols in a decode step, n * cols in a verify step).
The device side (the sampled head's candidates on n * cols rows, the captures): Galaxy tests, not run here.
"""

from collections import deque
from types import SimpleNamespace

import pytest
import torch

from models.demos.qwen38_flash_next.tt import model as model_module
from models.demos.qwen38_flash_next.tt import spec_trace
from models.demos.qwen38_flash_next.tt.model import Qwen38FlashNextModel, VerifySampledOutputs
from models.demos.qwen38_flash_next.tt.sampling import SlotRequest, TokenSampler, UserParams
from models.demos.qwen38_flash_next.tt.spec_sampling import VerifySampling
from models.demos.qwen38_flash_next.tt.spec_trace import SAMPLED, SlotVerifyTrace

ROWS, COLS, K, VOCAB, KC = 2, 4, 3, 64, 8
N = K + 1


def _token_major(x):
    """[rows, cols, n, ...] -> [rows, n * cols, ...] (row t * cols + c)."""
    return x.transpose(1, 2).reshape(x.shape[0], -1, *x.shape[3:])


def _verify_logits():
    return torch.randn(ROWS, COLS, N, VOCAB, generator=torch.Generator().manual_seed(5)) * 3


def _chip_candidates(logits):
    part = VOCAB // COLS
    vals, idx = logits.reshape(*logits.shape[:-1], COLS, part).topk(KC, dim=-1)
    return idx + (torch.arange(COLS) * part)[:, None], vals


def _trace(monkeypatch, log, sampled=True):
    logits = _verify_logits()
    picks = logits.argmax(dim=-1)
    ids, vals = _chip_candidates(logits)
    drafts = picks + 1
    monkeypatch.setattr(
        spec_trace.ttnn, "execute_trace", lambda mesh, tid, cq_id, blocking: log.append(("replay", tid))
    )
    monkeypatch.setattr(spec_trace.ttnn, "record_event", lambda mesh, cq: "event")
    monkeypatch.setattr(spec_trace.ttnn, "event_synchronize", lambda event: log.append(("wait",)))
    monkeypatch.setattr(
        spec_trace.ttnn, "copy_host_to_device_tensor", lambda host, dev, cq_id: log.append(("write ids", dev, host))
    )
    reads = {("idx", "val"): picks, ("midx", "mval"): drafts, ("smidx", "smval"): drafts + 1}

    def candidates_host(cidx, cval):
        log.append(("read", "candidates"))
        return _token_major(ids), _token_major(vals)

    model = SimpleNamespace(
        rows=ROWS,
        cols=COLS,
        mesh=None,
        args=SimpleNamespace(max_seq_len=4096),
        slots=SimpleNamespace(position=torch.zeros(ROWS, COLS, dtype=torch.long), live=torch.ones(ROWS, COLS).bool()),
        decode_width=lambda active, positions: 512,
        verify_inputs=lambda tokens, active, inputs, width, **extra: log.append(("inputs", extra)) or [],
        check_verify_positions=lambda takes: None,
        verify_picks=lambda idx, val: log.append(("read", (idx, val))) or reads[(idx, val)],
        _candidates_host=candidates_host,
        decode_logits_read=lambda rm: log.append(("read", "logits")) or rm,
        _logits_compose=lambda host: _token_major(logits),
        _token_ids=lambda tokens, on_device: tokens,
        select_gdn_slots=lambda kept, active: log.append(("select",)),
    )
    model.verify_input_activity = Qwen38FlashNextModel.verify_input_activity.__get__(model)
    trace = SlotVerifyTrace.__new__(SlotVerifyTrace)
    trace.model, trace.k, trace.mtp, trace.sampled = model, K, True, sampled
    trace.picks_on_device, trace.sampled_replays, trace.commits = False, 0, 0
    trace._pending, trace.replays, trace.step_times, trace.drafts = None, {}, deque(), None
    trace.accept_on_device, trace.defer_chain, trace._accepted, trace.chain = False, True, False, None
    trace.masks = SimpleNamespace(write=lambda kept: log.append(("masks",)))
    entry = {
        "inputs": None,
        "verify": "verify",
        "mtp": "mtp",
        "commit": "commit",
        "rollback": True,
        "mtp_ids": "mtp ids",
        "outputs": ("idx", "val"),
        "mtp_outputs": ("midx", "mval"),
    }
    if sampled:
        entry[SAMPLED] = {
            "verify": "sampled verify",
            "mtp": "sampled mtp",
            "commit": "sampled commit",
            "rollback": True,
            "mtp_ids": "sampled mtp ids",
            "outputs": ("idx", "val", "cidx", "cval", "rm"),
            "mtp_outputs": ("smidx", "smval"),
        }
    trace.traces = {512: entry}
    return trace, picks, drafts


def _requests(params):
    return VerifySampling(
        {(r, c): SlotRequest(r * COLS + c, params) for r in range(ROWS) for c in range(COLS)}, TokenSampler(VOCAB, 0)
    )


def test_a_sampling_step_replays_the_sampled_variant(monkeypatch):
    log = []
    trace, picks, drafts = _trace(monkeypatch, log)
    tokens = torch.randint(0, VOCAB, (ROWS, COLS, N), generator=torch.Generator().manual_seed(3))
    params = UserParams(temperature=0.7, top_k=5)
    targets = trace.verify(tokens, torch.ones(ROWS, COLS, dtype=torch.bool), sampling=_requests(params))
    names = [e[0] if e[0] != "replay" else f"replay {e[1]}" for e in log]
    assert names == [
        "inputs",
        "replay sampled verify",
        "wait",
        "read",  # the candidates: every user samples, so no greedy picks and no logits are read
        "write ids",
        "replay sampled mtp",
        "wait",
        "read",
    ], names
    assert [e[1] for e in log if e[0] == "read"] == ["candidates", ("smidx", "smval")]
    written = [e for e in log if e[0] == "write ids"][0]
    assert written[1] == "sampled mtp ids" and torch.equal(written[2], targets.permute(0, 2, 1).reshape(ROWS, -1))
    assert torch.equal(trace.drafts, drafts + 1) and trace.sampled_replays == 1
    assert trace.step_times[-1]["sampled"] and trace.last_sampled_reads == ["candidates"]
    # Each user's targets: its accepted drafts, then its emitted token (one of its top-5), repeated after it.
    for r in range(ROWS):
        for c in range(COLS):
            row = targets[r, c].tolist()
            a = 0
            while a < K and row[a] == int(tokens[r, c, a + 1]):
                a += 1
            assert int(row[a]) in _verify_logits()[r, c, a].topk(5).indices.tolist()
            assert row[a:] == [row[a]] * (N - a)
    log.clear()
    trace.commit(torch.ones(ROWS, COLS, dtype=torch.long))
    assert [e for e in log if e[0] == "replay"] == [("replay", "sampled commit")]


def test_a_sampling_step_reads_device_merged_picks_and_drafts(monkeypatch):
    """picks_on_device: the sampled variant merges the greedy picks and the MTP drafts on device (_capture_sampled), so
    a mixed step reads the candidates, the greedy user's picks as ids and the drafts as ids: no (index, value) pair is
    read and merged on the host. The greedy user's targets are its picks; the drafts are the read ids."""
    log = []
    trace, picks, drafts = _trace(monkeypatch, log)
    trace.picks_on_device = True
    sub = trace.traces[512][SAMPLED]
    sub["outputs"] = (*sub["outputs"], "picks ids")
    sub["mtp_outputs"] = (*sub["mtp_outputs"], "drafts ids")
    ids_reads = {"picks ids": picks, "drafts ids": drafts + 2}
    trace.model.verify_picks_from_ids = lambda ids: log.append(("read", ids)) or ids_reads[ids]
    sampling = _requests(UserParams(temperature=0.7, top_k=5))
    sampling.requests[(0, 0)] = SlotRequest(0, UserParams())  # one greedy user: its picks are read
    tokens = torch.randint(0, VOCAB, (ROWS, COLS, N), generator=torch.Generator().manual_seed(4))
    targets = trace.verify(tokens, torch.ones(ROWS, COLS, dtype=torch.bool), sampling=sampling)
    assert [e[1] for e in log if e[0] == "read"] == ["picks ids", "candidates", "drafts ids"]
    assert torch.equal(targets[0, 0], picks[0, 0]) and torch.equal(trace.drafts, drafts + 2)
    assert trace.last_sampled_reads == ["picks", "candidates"]


def test_a_sampling_step_keeps_the_heads_candidates_for_the_draft_draw(monkeypatch):
    """A sampled variant captured with spec_sampled_drafts keeps the MTP head's candidates (mtp_candidates):
    draft_candidates() returns them as DraftCandidates, read only when asked ([rows, cols, n, chips, K]); a greedy step
    has none, and a variant without them gives none (point-mass drafts)."""
    log = []
    trace, picks, drafts = _trace(monkeypatch, log)
    trace.traces[512][SAMPLED]["mtp_candidates"] = ("mcidx", "mcval")
    tokens = torch.randint(0, VOCAB, (ROWS, COLS, N), generator=torch.Generator().manual_seed(3))
    trace.verify(tokens, torch.ones(ROWS, COLS, dtype=torch.bool), sampling=_requests(UserParams(0.7, 5)))
    reads = [e for e in log if e[0] == "read"]
    held = trace.draft_candidates()
    assert held is not None and [e for e in log if e[0] == "read"] == reads  # not read yet
    ids, vals = held.candidates()
    assert tuple(ids.shape) == (ROWS, COLS, N, COLS, KC) and log[-1] == ("read", "candidates")
    trace.commit(torch.ones(ROWS, COLS, dtype=torch.long))
    trace.verify(tokens, torch.ones(ROWS, COLS, dtype=torch.bool), sampling=_requests(UserParams()))
    assert trace.draft_candidates() is None
    trace.commit(torch.ones(ROWS, COLS, dtype=torch.long))
    del trace.traces[512][SAMPLED]["mtp_candidates"]
    trace.verify(tokens, torch.ones(ROWS, COLS, dtype=torch.bool), sampling=_requests(UserParams(0.7, 5)))
    assert trace.draft_candidates() is None


def test_an_all_greedy_step_keeps_the_greedy_traces(monkeypatch):
    log = []
    trace, picks, drafts = _trace(monkeypatch, log)
    tokens = torch.zeros(ROWS, COLS, N, dtype=torch.long)
    got = trace.verify(tokens, torch.ones(ROWS, COLS, dtype=torch.bool), sampling=_requests(UserParams()))
    assert torch.equal(got, picks) and torch.equal(trace.drafts, drafts)
    assert [e[0] for e in log] == ["inputs", "replay", "wait", "read", "write ids", "replay", "wait", "read"]
    assert [e[1] for e in log if e[0] == "replay"] == ["verify", "mtp"]
    assert trace.sampled_replays == 0 and not trace.step_times[-1]["sampled"]
    log.clear()
    trace.commit(torch.ones(ROWS, COLS, dtype=torch.long))
    assert [e for e in log if e[0] == "replay"] == [("replay", "commit")]


def test_a_sampling_step_needs_the_sampled_variant(monkeypatch, expect_error):
    trace, _, _ = _trace(monkeypatch, [], sampled=False)
    with expect_error(AssertionError, "sampled=True"):
        trace.verify(
            torch.zeros(ROWS, COLS, N, dtype=torch.long),
            torch.ones(ROWS, COLS, dtype=torch.bool),
            sampling=_requests(UserParams(temperature=1.0, top_k=4)),
        )


def test_sampled_outputs_layout():
    logits = _verify_logits()
    ids, vals = _chip_candidates(logits)
    model = SimpleNamespace(
        rows=ROWS,
        cols=COLS,
        verify_picks=lambda idx, val: logits.argmax(-1),
        _candidates_host=lambda cidx, cval: (_token_major(ids), _token_major(vals)),
        decode_logits_read=lambda rm: rm,
        _logits_compose=lambda host: _token_major(logits),
    )
    out = VerifySampledOutputs(model, "idx", "val", "cidx", "cval", "rm")
    got_ids, got_vals = out.candidates()
    assert torch.equal(got_ids, ids) and torch.equal(got_vals, vals)
    assert torch.equal(out.logits(), logits) and torch.equal(out.picks(), logits.argmax(-1))
    out.candidates()
    assert out.reads == ["candidates", "logits", "picks"]  # each read once


@pytest.mark.parametrize("m", [COLS, N * COLS])
def test_candidates_host_reads_m_rows_per_mesh_row(monkeypatch, m):
    """_candidates_host: per chip [1, 1, M, K] read chip by chip -> [rows, M, chips, K], ids offset by the chip's part."""
    k = model_module.CANDIDATES_PER_CHIP
    idx = torch.randint(0, VOCAB // COLS, (ROWS, m, COLS, k), generator=torch.Generator().manual_seed(9))
    parts = [idx[r, :, c, :].reshape(1, 1, m, k) for r in range(ROWS) for c in range(COLS)]  # row-major chips
    monkeypatch.setattr(model_module.ttnn, "get_device_tensors", lambda t: list(range(len(parts))))
    monkeypatch.setattr(model_module.ttnn, "to_torch", lambda i: parts[i])
    model = SimpleNamespace(rows=ROWS, cols=COLS, vocab=VOCAB, mesh=SimpleNamespace(shape=(ROWS, COLS)))
    model._per_chip_rows = lambda t: Qwen38FlashNextModel._per_chip_rows(model, t)
    ids, vals = Qwen38FlashNextModel._candidates_host(model, "idx", "val")
    assert ids.shape == (ROWS, m, COLS, k)
    assert torch.equal(ids, idx + (torch.arange(COLS) * (VOCAB // COLS)).reshape(1, 1, COLS, 1))


def test_a_sampled_step_between_device_accepted_greedy_steps(monkeypatch):
    """Accept on device: greedy steps replay verify, MTP, (one wait), accept; their commit writes nothing (the accept
    trace wrote the selection, the host records it). A sampled step in between replays the sampled variant only (no
    accept trace) and its commit writes the selection from the host; the next greedy step accepts on device again."""
    log = []
    trace, picks, drafts = _trace(monkeypatch, log)
    model = trace.model
    model.gdn_selection = SimpleNamespace(values=torch.zeros(ROWS, COLS, dtype=torch.long))
    model.verify_picks_and_drafts_from_ids = lambda both: log.append(("read", both)) or (picks, drafts)
    trace.picks_on_device = trace.accept_on_device = True
    entry = trace.traces[512]
    entry.update(
        accept="accept",
        rollback=False,
        outputs=("idx", "val", "picks ids"),
        mtp_outputs=("midx", "mval", "drafts ids", "both"),
    )
    entry[SAMPLED]["rollback"] = False
    active = torch.ones(ROWS, COLS, dtype=torch.bool)
    limits = torch.full((ROWS, COLS), 7)
    kept = torch.full((ROWS, COLS), 2)

    def step(sampling):
        log.clear()
        trace.verify(torch.zeros(ROWS, COLS, N, dtype=torch.long), active, limits=limits, sampling=sampling)
        verify_log = list(log)
        log.clear()
        trace.commit(kept)
        return verify_log, list(log)

    greedy = _requests(UserParams())
    verify_log, commit_log = step(greedy)
    assert [e[1] for e in verify_log if e[0] == "replay"] == ["verify", "mtp", "accept"]
    assert torch.equal(verify_log[0][1]["limits"], limits)  # set 0's state row carries them for the accept
    assert commit_log == [] and torch.equal(model.gdn_selection.values, kept - 1)
    model.gdn_selection.values.zero_()
    verify_log, commit_log = step(_requests(UserParams(temperature=0.7, top_k=5)))
    assert [e[1] for e in verify_log if e[0] == "replay"] == ["sampled verify", "sampled mtp"]
    assert not trace._accepted and commit_log == [("select",)]  # the host writes the selection
    verify_log, commit_log = step(greedy)
    assert [e[1] for e in verify_log if e[0] == "replay"] == ["verify", "mtp", "accept"] and commit_log == []


# --- the trace region the verify traces take (SlotVerifyTrace.trace_bytes, warm_up_all's log line) ------------------


class _TraceRegion:
    """A stand-in TRACE memory view: each end_trace_capture allocates the next size of `sizes` (bytes per chip)."""

    def __init__(self, sizes, banks=2):
        self.sizes, self.banks, self.used, self.total = list(sizes), banks, 0, 1 << 32

    def end(self, *args, **kwargs):
        self.used += self.sizes.pop(0)

    def view(self, mesh, kind):
        per_bank = self.used // self.banks
        free = (self.total - self.used) // self.banks
        return SimpleNamespace(
            num_banks=self.banks, total_bytes_allocated_per_bank=per_bank, largest_contiguous_bytes_free_per_bank=free
        )


def test_capture_records_each_traces_bytes_and_the_warm_up_logs_them(monkeypatch):
    """_capture_one (MTP, device feedback, accept on device, a chain, the sampled variant) records the trace region
    growth of each capture under its kind; warm_up_all's line has the per-k total, the per-kind split and the trace
    region used / free after the captures."""
    from loguru import logger

    sizes = [100, 20, 3, 1, 7, 110, 21, 2]  # in TRACE_KINDS order: the order _capture_one captures them
    region = _TraceRegion([s << 20 for s in sizes])
    ids = iter(range(100))
    monkeypatch.setattr(spec_trace.ttnn, "get_memory_view", region.view)
    monkeypatch.setattr(spec_trace.ttnn, "begin_trace_capture", lambda mesh, cq_id: next(ids))
    monkeypatch.setattr(spec_trace.ttnn, "end_trace_capture", region.end)
    monkeypatch.setattr(spec_trace.ttnn, "copy", lambda src, dst: None)
    monkeypatch.setattr(spec_trace.ttnn, "concat", lambda ts, dim: "both")
    monkeypatch.setattr(spec_trace, "commit_device", lambda model, snapshots, masks: None)
    vpass = SimpleNamespace(snapshots=[{}], ids_device="ids")
    model = SimpleNamespace(
        rows=ROWS,
        cols=COLS,
        mesh=None,
        _token_ids=lambda tokens: "token ids",
        verify_slots_device=lambda inputs, keep=False, head=None: (
            ("idx", "val", "cidx", "cval", "rm") if head else ("idx", "val")
        )
        + (vpass, "h", []),
        _verify_sampled=object(),
        _resolve_greedy_device=lambda idx, val, users: "resolved",
        mtp_verify_device=lambda h, vp, ids: ("midx", "mval"),
        accept_ops=lambda k: None,
        accept_verify_device=lambda *args, **kwargs: [],
        mtp_chain_device=lambda inputs, chain, feedback, device_positions: ("cidx", "cval", "cids"),
    )
    trace = SlotVerifyTrace.__new__(SlotVerifyTrace)
    trace.model, trace.k, trace.mtp, trace.sampled = model, K, True, True
    trace.picks_on_device = trace.accept_on_device = True
    trace.chain, trace.chain_on_device, trace.chain_token_ids, trace.masks = "chain", True, "chain ids", None
    trace.trace_bytes, trace._region_mark = {}, 0
    inputs = type("Inputs", (), {"__len__": lambda self: N, "chain_inputs": "chain inputs"})()
    entry = trace._capture_one(512, inputs)
    assert set(entry) >= {"verify", "mtp", "accept", "commit", "chain", SAMPLED}
    # picks_on_device: the sampled variant's picks and drafts are merged on device too (read as ids)
    assert entry[SAMPLED]["outputs"] == ("idx", "val", "cidx", "cval", "rm", "resolved")
    assert entry[SAMPLED]["mtp_outputs"] == ("midx", "mval", "resolved")
    assert trace.trace_bytes == {512: {kind: s << 20 for kind, s in zip(spec_trace.TRACE_KINDS, sizes)}}
    assert "mtp_candidates" not in entry[SAMPLED]  # spec_sampled_drafts off (the stand-in has none): point masses

    lines = []
    sink = logger.add(lambda message: lines.append(message.record["message"]), level="DEBUG")
    try:
        fake = SimpleNamespace(k=K, model=model, trace_bytes=trace.trace_bytes, compile=lambda: [512])
        fake.capture = lambda: [512]
        spec_trace.warm_up_all([fake])
    finally:
        logger.remove(sink)
    (line,) = [m for m in lines if m.startswith("verify traces take")]
    assert line.startswith(f"verify traces take {sum(sizes):.1f} MiB of the trace region per chip; k={K}: ")
    assert "verify 100.0 MiB, mtp 20.0 MiB, accept 3.0 MiB, commit 1.0 MiB, chain 7.0 MiB" in line
    assert "sampled verify 110.0 MiB, sampled mtp 21.0 MiB, sampled commit 2.0 MiB" in line
    assert f"trace region {sum(sizes):.1f} MiB used" in line
    assert any(m.startswith(f"verify traces (k={K}) of QSA width 512: verify 100.0 MiB") for m in lines)

    # spec_sampled_drafts on: the sampled MTP trace also keeps the head's candidates (the greedy one is unchanged),
    # released with the variant.
    region.sizes = [s << 20 for s in sizes]
    mtp_calls = []
    model.mtp_verify_device = lambda h, vp, ids, **kw: mtp_calls.append(kw) or (
        ("midx", "mval", "mcidx", "mcval") if kw.get("candidates") else ("midx", "mval")
    )
    model.spec_sampled_drafts = True
    entry = trace._capture_one(512, inputs)
    assert mtp_calls == [{}, {"candidates": True}]  # the greedy MTP trace's call, then the sampled one's
    assert entry[SAMPLED]["mtp_outputs"] == ("midx", "mval", "resolved")
    assert entry[SAMPLED]["mtp_candidates"] == ("mcidx", "mcval")
    freed = []
    monkeypatch.setattr(spec_trace.ttnn, "release_trace", lambda mesh, tid: None)
    monkeypatch.setattr(spec_trace.ttnn, "deallocate", freed.append)
    vpass.free_snapshots = lambda: None
    trace._release_entry(entry[SAMPLED])
    assert "mcidx" in freed and "mcval" in freed


@pytest.mark.parametrize("on", [False, True])
def test_the_sampled_compile_runs_the_heads_candidate_program_with_the_switch(monkeypatch, on):
    """_compile_sampled (before any capture): with spec_sampled_drafts the MTP head runs with candidates=True, so the
    candidate program on the head's verify rows exists before the sampled MTP trace captures it; off, the call of the
    point-mass variant (no extra argument). Everything it made is freed."""
    freed, calls = [], []
    monkeypatch.setattr(spec_trace.ttnn, "deallocate", freed.append)
    monkeypatch.setattr(spec_trace.ttnn, "synchronize_device", lambda mesh: None)
    monkeypatch.setattr(spec_trace, "commit_device", lambda model, snapshots, masks: None)
    vpass = SimpleNamespace(snapshots=[{}], free_snapshots=lambda: calls.append("free snapshots"))
    h = SimpleNamespace(shape=(1, 1, N * COLS, 8))
    model = SimpleNamespace(
        rows=ROWS,
        cols=COLS,
        mesh=None,
        spec_sampled_drafts=on,
        _verify_sampled=object(),
        _token_ids=lambda tokens: "ids",
        verify_slots_device=lambda inputs, keep=False, head=None: ("idx", "val", "cidx", "cval", "rm", vpass, h, []),
        mtp_verify_device=lambda h, vp, ids, **kw: calls.append(kw)
        or (("midx", "mval", "mcidx", "mcval") if kw.get("candidates") else ("midx", "mval")),
    )
    trace = SlotVerifyTrace.__new__(SlotVerifyTrace)
    trace.model, trace.k, trace.mtp, trace.picks_on_device, trace.masks = model, K, True, False, None
    trace._compile_sampled(inputs=None)
    assert calls == [{"candidates": True} if on else {}, "free snapshots"]
    assert ("mcidx" in freed) == on and "midx" in freed and any(t is h for t in freed)


def test_per_chip_candidate_read_equals_the_mesh_composer_layout(monkeypatch):
    """_per_chip_rows: per-chip [1, 1, M, K] parts stacked as ConcatMesh2dToTensor dims=(0, 3) then reshaped to
    [rows, M, cols, K] gives them (rows of the mesh along dim 0, its chips' K blocks along dim 3)."""
    import torch

    from models.demos.qwen38_flash_next.tt import model as model_module
    from models.demos.qwen38_flash_next.tt.model import Qwen38FlashNextModel

    rows, cols, m, k = 8, 4, 16, 64
    parts = [torch.randn(1, 1, m, k) for _ in range(rows * cols)]
    fake = object.__new__(Qwen38FlashNextModel)
    fake.rows, fake.cols = rows, cols
    monkeypatch.setattr(model_module.ttnn, "get_device_tensors", lambda t: list(range(len(parts))))
    monkeypatch.setattr(model_module.ttnn, "to_torch", lambda i: parts[i])
    got = fake._per_chip_rows("tensor")
    composed = torch.cat([torch.cat(parts[r * cols : (r + 1) * cols], dim=3) for r in range(rows)], dim=0)
    want = composed.reshape(rows, -1, cols, k)
    assert got.shape == want.shape and torch.equal(got, want)
