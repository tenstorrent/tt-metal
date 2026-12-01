# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The startup warm-up of a traced one-user-per-chip decode, on the host (no device).

The decode traces are never released while serving, so every program variant a prefill can run must run before they
are captured (Qwen38FlashNextModel.warm_up_prefill). Checked here without a device: the passes serving can produce, the
dummy prefills that cover every per-user variant, the QSA chunk variants (one per power of two of the scored blocks,
not one per chunk start), that any serving prefill's warm keys are among the ones warmed, and the same for the row
split of a single request (one variant per step size and QSA width, not one per prompt length). Then the capture of
the decode traces (SlotDecodeTrace.capture_all, the ttnn trace calls stubbed): all or nothing, so a later width that
fails (its step, or a trace the trace region cannot hold) leaves no trace, step output or input of the attempt, and the
trace-region estimate before a capture allows for the growth from one width to the next.
"""

from types import SimpleNamespace

import pytest
import torch

import ttnn
from models.demos.qwen38_flash_next.tt.model import (
    PREFILL_CHUNK,
    PREFILL_CHUNK_TOKENS,
    Qwen38FlashNextModel,
    prefill_passes,
    serving_passes,
    warm_prefill_calls,
    warm_prefill_lengths,
)
from models.demos.qwen38_flash_next.tt.row_split import plan_row_split, row_split_fits
from models.demos.qwen38_flash_next.tt.slot_attention import SlotQSAIndexer, decode_width
from models.demos.qwen38_flash_next.tt.slot_trace import SlotDecodeTrace
from models.demos.qwen38_flash_next.tt.slots import SlotTable

ROWS, COLS = 8, 4
ONE_M = 1 << 20


def _indexer(max_seq_len, budget=2048, ratio=4):
    """SlotQSAIndexer's prefill_shape on a stand-in with the model's indexer config and block cache rows."""
    cfg = SimpleNamespace(
        compress_ratio=ratio, block_topk=budget // ratio, dense_rows=budget + ratio - 1, budget=budget
    )
    fake = SimpleNamespace(cfg=cfg, _block_cache=SimpleNamespace(shape=(1, 1, max_seq_len // ratio, 128)))
    fake._prefill_blocks = lambda start, padded: SlotQSAIndexer._prefill_blocks(fake, start, padded)
    fake.prefill_shape = lambda start, T: SlotQSAIndexer.prefill_shape(fake, start, T)
    fake.split_shape = lambda plan: SlotQSAIndexer.split_shape(fake, plan)
    return fake


def _model(prefill_chunk, max_seq_len, budget=2048):
    """The parts of Qwen38FlashNextModel the warm keys need (its methods on a stand-in): no PLE history until a
    column's first prefill."""
    m = SimpleNamespace(
        rows=ROWS, cols=COLS, prefill_chunk=prefill_chunk, args=SimpleNamespace(max_seq_len=max_seq_len)
    )
    indexer = _indexer(max_seq_len, budget)
    m.kept = set()  # columns that have had a prefill
    m._indexer = lambda: indexer
    m._ple_history_kept = lambda c: c in m.kept
    # No slot-prefill trace (TEN-64.2, QWEN38_SLOT_PREFILL_CACHE, off by default) in these tests.
    m.slot_prefill_cache_enabled = False
    m._has_slot_prefill_trace = lambda: False
    m.serving_prefill_keys = lambda: Qwen38FlashNextModel.serving_prefill_keys(m)
    # The row split (prefill_slot_split) with the model's 2048 tokens per row and step and its QSA budget.
    m.split_fits = lambda n: row_split_fits(n, ROWS, PREFILL_CHUNK_TOKENS, max_seq_len, dense_limit=budget)
    m._row_split_plan = lambda n: plan_row_split(
        n, ROWS, PREFILL_CHUNK_TOKENS, dense_limit=budget, coarse_last=True, max_end=max_seq_len
    )
    m._split_variant = lambda plan: Qwen38FlashNextModel._split_variant(m, plan)
    m._split_step_keys = lambda steps: Qwen38FlashNextModel._split_step_keys(m, steps)
    m.serving_split_keys = lambda: Qwen38FlashNextModel.serving_split_keys(m)
    m.serving_split_min_tokens = 2048  # run_config.RunConfig.split_min_tokens
    m.split_input_frees = []  # _free_split_inputs calls (warm_up_prefill frees the split variants' inputs)
    m._free_split_inputs = lambda: m.split_input_frees.append(len(m.split_input_frees))
    return m


def _keys(m, prompts):
    """The warm keys of prefill_slots({slot: length}) (Qwen38FlashNextModel._prefill_programs)."""
    lengths = torch.zeros(ROWS, COLS, dtype=torch.long)
    new = torch.zeros(ROWS, COLS, dtype=torch.bool)
    for s, n in prompts.items():
        lengths[divmod(s, COLS)] = n
        new[divmod(s, COLS)] = True
    passes = prefill_passes(int(lengths.max()), m.prefill_chunk)
    keys = Qwen38FlashNextModel._prefill_programs(m, passes, lengths, new, False)
    m.kept |= {c for c in range(COLS) if new[:, c].any()}
    return keys


def test_every_prefill_pass_is_more_than_one_tile_row():
    """The hyper-connections tell prefill from decode by shape (tt/hyper_connection.py: one tile row = decode), so no
    prefill pass, from 0, resumed at any chunk or a row split's step, may be 32 tokens or fewer: each is a multiple of PREFILL_CHUNK.
    """
    assert PREFILL_CHUNK % 32 == 0 and PREFILL_CHUNK > 32
    for prefill_chunk in (PREFILL_CHUNK, 1024, 2048):
        for total in (1, 31, 32, 33, 127, 129, prefill_chunk + 1, 3 * prefill_chunk + 5):
            for start, n in prefill_passes(total, prefill_chunk):  # a resume runs the suffix of these (_slot_passes)
                assert n % PREFILL_CHUNK == 0 and n > 32, (total, prefill_chunk, start, n)
            for step in plan_row_split(total, 8, prefill_chunk):  # a row split: each row's chunk per step
                assert step.chunk % PREFILL_CHUNK == 0 and step.chunk > 32, (total, prefill_chunk, step)


def test_prefill_passes():
    assert prefill_passes(100, 1024) == [(0, 128)]
    assert prefill_passes(1024, 1024) == [(0, 1024)]
    assert prefill_passes(2500, 1024) == [(0, 1024), (1024, 1024), (2048, 512)]


@pytest.mark.parametrize("prefill_chunk, max_seq_len", [(128, 1024), (384, 2048), (1024, 4224), (1024, 8192)])
def test_serving_passes_are_every_pass_of_every_prompt(prefill_chunk, max_seq_len):
    brute = {p for total in range(1, max_seq_len) for p in prefill_passes(total, prefill_chunk)}
    assert set(serving_passes(prefill_chunk, max_seq_len)) == brute


@pytest.mark.parametrize(
    "max_seq_len, prompts",
    [
        (PREFILL_CHUNK, [PREFILL_CHUNK - 1]),  # no pass length fits as a prompt: the longest prompt, one pass
        (2 * PREFILL_CHUNK, [PREFILL_CHUNK, 2 * PREFILL_CHUNK - 1]),  # the 2-tile pass still runs
        (8 * PREFILL_CHUNK, [n * PREFILL_CHUNK for n in range(1, 8)] + [8 * PREFILL_CHUNK - 1]),  # the last shortened
        (16 * PREFILL_CHUNK, [n * PREFILL_CHUNK for n in range(1, 9)]),  # every pass length up to prefill_chunk
    ],
)
def test_warm_prefill_lengths_stay_below_max_seq_len(max_seq_len, prompts):
    """Every pass length a prompt can produce is warmed with a prompt shorter than max_seq_len."""
    assert warm_prefill_lengths(8 * PREFILL_CHUNK, max_seq_len) == prompts


@pytest.mark.parametrize("prefill_chunk, max_seq_len", [(128, 1024), (1024, 4224), (1024, ONE_M)])
def test_warm_up_covers_every_serving_prefill(prefill_chunk, max_seq_len):
    """The dummy prefills (warm_prefill_calls) plus one QSA pass per chunk variant run every key serving_prefill_keys
    lists, and random serving prefills (any slots, lengths, several chunks) need no other key."""
    m = _model(prefill_chunk, max_seq_len)
    warmed = set()
    calls = warm_prefill_calls(ROWS, COLS, prefill_chunk, max_seq_len)
    for prompts in calls:
        assert all(n < max_seq_len for n in prompts.values())
        warmed |= _keys(m, prompts)
    # The QSA chunk variants of the later passes of long prompts (Qwen38FlashNextModel._warm_qsa_pass).
    warmed |= {m._indexer().prefill_shape(s, n) for s, n in serving_passes(prefill_chunk, max_seq_len)}
    # The row split: a one-step split into every column, then one pass per step variant (_warm_split_step).
    for c in range(COLS):
        warmed |= Qwen38FlashNextModel._split_programs(m, m._row_split_plan(1), 1, c)
    warmed |= set(m.serving_split_keys())
    required = m.serving_prefill_keys()
    assert required <= warmed, sorted(map(repr, required - warmed))[:5]
    g = torch.Generator().manual_seed(3)
    longest = min(max_seq_len - 1, 6 * prefill_chunk + 77)
    for _ in range(50):
        k = int(torch.randint(1, ROWS * COLS + 1, (1,), generator=g))
        slots = torch.randperm(ROWS * COLS, generator=g)[:k].tolist()
        prompts = {s: int(torch.randint(1, longest + 1, (1,), generator=g)) for s in slots}
        extra = _keys(m, prompts) - required
        assert not extra, (prompts, sorted(map(repr, extra)))


def test_one_m_qsa_chunk_variants_are_few():
    """1M context, 1024-token passes: ~1000 chunk starts, but the scored blocks round up to a power of two (at most
    the cache), so the QSA variants are one per power of two and pass length, plus the first chunks below the dense
    rows; each scores every block up to its end."""
    indexer = _indexer(ONE_M)
    passes = serving_passes(1024, ONE_M)
    assert len({s for s, _ in passes}) == 1024
    shapes = {indexer.prefill_shape(s, n) for s, n in passes}
    assert len(shapes) <= 100, len(shapes)
    rows = ONE_M // 4
    for s, n in passes:
        if s:
            blocks = indexer._prefill_blocks(s, n)
            assert (s + n) // 4 <= blocks <= rows
            assert blocks == rows or blocks & (blocks - 1) == 0
            assert blocks == decode_width((s + n) // 4, 512, rows)


@pytest.mark.parametrize("max_seq_len", [40960, 204800, ONE_M])
def test_split_variants_cover_every_prompt_and_are_few(max_seq_len):
    """The row-split warm keys (serving_split_keys) hold the keys of the split of every prompt length that takes it
    (every length up to 40960, a random sample beyond), each warmed by a prompt whose plan has that step; ~100 of
    them at 1M (one per step size, first / last and QSA width, not one per prompt length)."""
    m = _model(1024, max_seq_len)
    split = m.serving_split_keys()
    assert len(split) <= 130, len(split)
    required = m.serving_prefill_keys()
    assert set(split) <= required
    for key, (n, i) in split.items():
        assert m.split_fits(n) and dict(m._split_step_keys(m._row_split_plan(n)))[key] == i
    g = torch.Generator().manual_seed(5)
    lengths = range(1, max_seq_len) if max_seq_len <= 40960 else torch.randint(1, max_seq_len, (2000,), generator=g)
    for n in lengths:
        n = int(n)
        if not m.split_fits(n):
            continue
        for c in range(COLS):
            keys = Qwen38FlashNextModel._split_programs(m, m._row_split_plan(n), n, c)
            assert keys <= required, (n, sorted(map(repr, keys - required)))


@pytest.mark.parametrize("max_seq_len", [204800, ONE_M])
def test_startup_split_keys_shortest_prompt_first(max_seq_len):
    """The keys the start-up captures (startup_split_keys): every trace key of every prompt longer than
    split_min_tokens that takes the split, a step of the shortest such prompt first, and none only a shorter prompt
    needs. The coarse last chunk keeps them to ~60 at 1M (117 with every 128-token last chunk)."""
    m = _model(1024, max_seq_len)
    order = Qwen38FlashNextModel.startup_split_keys(m)
    keys = [k for k, _ in order]
    assert len(keys) == len(set(keys)) and len(keys) <= 60, len(keys)
    assert [need for _, need in order] == sorted(need for _, need in order), "shortest prompt first"
    assert all(n > m.serving_split_min_tokens for _, (n, _) in order)
    warm = {tuple(k[1:]) for k in m.serving_split_keys()}
    assert set(keys) <= warm, "every start-up key is warmed by warm_up_prefill"
    g = torch.Generator().manual_seed(7)
    for n in [2049, 2100, 4148, 8244, 16436, 32820, 131124] + torch.randint(
        2049, max_seq_len, (500,), generator=g
    ).tolist():
        if not m.split_fits(n):
            continue
        for (_, *key), _ in m._split_step_keys(m._row_split_plan(n)):
            assert tuple(key) in keys, (n, key)
    # The short sweep prompts' keys come first: with the default 8 traces, every step of a prompt up to ~18K replays.
    first8 = set(keys[:8])
    for n in (2100, 4148, 8244, 16436):
        assert {tuple(k[1:]) for k, _ in m._split_step_keys(m._row_split_plan(n))} <= first8, n


def test_failed_warm_pass_runs_again_on_retry(expect_error):
    """A QSA pass or a row-split step of the warm-up that fails is not marked warm: the retried warm-up runs it again
    (before, ensure_warm marked it before it ran, so the retry skipped it and the coverage check still passed)."""
    m = _model(1024, 8192)
    m.slots = SlotTable(ROWS, COLS)
    m.decode_trace = None
    m._trace_sets = lambda: Qwen38FlashNextModel._trace_sets(m)
    m._traces_exist = lambda: Qwen38FlashNextModel._traces_exist(m)
    m._has_slot_prefill_trace = lambda: False
    m._warm_shapes = set()
    m.slot_prefill_cache_enabled = False
    m.layers = []
    m.ensure_warm = lambda keys: Qwen38FlashNextModel.ensure_warm(m, keys)
    m._mark_warm = lambda keys: Qwen38FlashNextModel._mark_warm(m, keys)

    def prefill_slots(prompts):
        m._mark_warm(_keys(m, {s: p.numel() for s, p in prompts.items()}))

    def prefill_slot_split(c, tokens):
        n = tokens.numel()
        m._mark_warm(Qwen38FlashNextModel._split_programs(m, m._row_split_plan(n), n, c))

    runs = {"qsa": [], "split": []}
    failing = {"qsa": True, "split": True}

    def warm_pass(kind, key):
        runs[kind].append(key)
        if failing[kind]:
            failing[kind] = False
            raise RuntimeError(f"{kind} pass failed")

    m.prefill_slots = prefill_slots
    m.prefill_slot_split = prefill_slot_split
    m._warm_qsa_pass = lambda start, n: warm_pass("qsa", m._indexer().prefill_shape(start, n))
    m._warm_split_step = lambda n, i: warm_pass(
        "split", dict((i, k) for k, i in m._split_step_keys(m._row_split_plan(n)))[i]
    )

    with expect_error(RuntimeError, "qsa pass failed"):
        Qwen38FlashNextModel.warm_up_prefill(m)
    failed_qsa = runs["qsa"][0]
    assert failed_qsa not in m._warm_shapes
    assert len(m.split_input_frees) == 1, "the split inputs are freed after a failed warm-up too"
    with expect_error(RuntimeError, "split pass failed"):
        Qwen38FlashNextModel.warm_up_prefill(m)
    assert runs["qsa"].count(failed_qsa) == 2, "the failed QSA pass must run again"
    failed_split = runs["split"][0]
    assert failed_split not in m._warm_shapes
    out = Qwen38FlashNextModel.warm_up_prefill(m)
    assert runs["split"].count(failed_split) == 2, "the failed split step must run again"
    assert m.serving_prefill_keys() <= m._warm_shapes
    assert out["qsa_passes"] == 0 and out["split_passes"] >= 1
    assert len(m.split_input_frees) == 3, "once per warm-up, failed or not"


# ------------------------------------------------------------------------------------- decode trace capture
MIB = 1 << 20


class FakeDevice:
    """The trace calls of ttnn on a trace region of `region` bytes; the i-th trace of a capture_all takes sizes[i]
    bytes when it ends (ids keep counting across captures)."""

    def __init__(self, sizes, region, fail_end=None, fail_step=None):
        self.sizes, self.region = sizes, region
        self.fail_end, self.fail_step = fail_end, fail_step  # capture index whose end / step raises
        self.next_id, self.live, self.released, self.freed = 0, {}, [], []

    def begin(self, mesh, cq_id=0):
        self.next_id += 1
        return self.next_id

    def end(self, mesh, trace_id, cq_id=0):
        size = self.sizes[(trace_id - 1) % len(self.sizes)]
        if trace_id - 1 == self.fail_end or self.used() + size > self.region:
            self.live[trace_id] = 0  # the native trace exists, without its buffer
            raise RuntimeError("Out of Memory: not enough space to allocate the trace buffer")
        self.live[trace_id] = size

    def release(self, mesh, trace_id):
        self.released.append(trace_id)
        self.live.pop(trace_id)

    def used(self):
        return sum(self.live.values())

    def memory_view(self, mesh, buffer_type):
        return SimpleNamespace(
            num_banks=1,
            total_bytes_allocated_per_bank=self.used(),
            largest_contiguous_bytes_free_per_bank=self.region - self.used(),
        )


class FakeModel:
    """The parts of Qwen38FlashNextModel a capture uses: decode widths, inputs as named tensors, a step (its outputs:
    the logits and the greedy candidates), the sampling-candidate warm-up."""

    def __init__(self, device, widths):
        self.device, self.widths = device, widths
        self.rows = self.cols = 1
        self.mesh = None
        self.slots = object()
        self.layers = []
        # The token ids inside the packed inputs (tests/test_device_token_feedback.py captures with the shared ids).
        self.device_token_feedback = False
        self.steps = 0
        self._warm_shapes = set()
        self.tensors = []  # every input tensor allocated

    def decode_widths(self):
        return list(self.widths)

    def ensure_warm(self, keys):
        return set(keys)

    def _mark_warm(self, keys):
        self._warm_shapes.update(keys)

    def decode_inputs(self, tokens, active, inputs, width):
        if "packed" not in inputs.tensors:  # allocated on the first write, then written in place
            inputs.tensors["packed"] = self._tensor(f"packed {width}")

    def decode_slots_device(self, inputs):
        self.steps += 1
        if self.device.fail_step is not None and self.device.next_id - 1 == self.device.fail_step:
            raise RuntimeError("step failed")
        return (
            self._tensor("logits"),
            self._tensor("greedy index"),
            self._tensor("greedy value"),
            self._tensor("logits row-major"),
        )

    def warm_sampling_candidates(self, logits, logits_rm):
        """Its candidates are freed at once (as Qwen38FlashNextModel.warm_sampling_candidates)."""
        for t in (self._tensor("candidate index"), self._tensor("candidate value")):
            ttnn.deallocate(t)

    def _tensor(self, name):
        t = SimpleNamespace(name=name)
        self.tensors.append(t)
        return t


@pytest.fixture
def device(monkeypatch, request):
    dev = FakeDevice(**request.param)
    monkeypatch.setattr(ttnn, "begin_trace_capture", dev.begin)
    monkeypatch.setattr(ttnn, "end_trace_capture", dev.end)
    monkeypatch.setattr(ttnn, "release_trace", dev.release)
    monkeypatch.setattr(ttnn, "get_memory_view", dev.memory_view)
    monkeypatch.setattr(ttnn, "synchronize_device", lambda mesh: None)
    monkeypatch.setattr(ttnn, "deallocate", lambda t: dev.freed.append(t))
    monkeypatch.setattr(ttnn, "copy", lambda src, dst: None)
    return dev


def _assert_rolled_back(trace, model, device):
    assert trace.traces == {} and trace.trace_bytes == {} and trace.captured == []
    assert trace.events() == {"captures": 0, "releases": 0}
    assert device.live == {}, f"native traces left: {device.live}"
    assert sorted(device.released) == list(range(1, device.next_id + 1))
    leaked = [t.name for t in model.tensors if all(t is not f for f in device.freed)]
    assert not leaked, f"device tensors left: {leaked}"


@pytest.mark.parametrize(
    "device",
    [
        dict(sizes=[75 * MIB, 78 * MIB, 83 * MIB], region=1000 * MIB, fail_end=2),
        dict(sizes=[75 * MIB, 78 * MIB, 83 * MIB], region=1000 * MIB, fail_step=2),
    ],
    indirect=True,
    ids=["end_trace_capture", "step"],
)
def test_failed_later_width_rolls_back_the_whole_capture(device, expect_error):
    """The third width fails: the first two traces, the third's native trace and every input are freed."""
    model = FakeModel(device, widths=[512, 1024, 2048])
    trace = SlotDecodeTrace(model)
    with expect_error(RuntimeError, "QSA width 2048"):
        trace.capture_all()
    _assert_rolled_back(trace, model, device)


@pytest.mark.parametrize(
    "device", [dict(sizes=[75 * MIB, 83 * MIB], region=160 * MIB)], indirect=True, ids=["75_then_83_in_160"]
)
def test_traces_that_fit_are_kept_with_their_sizes(device):
    """75 + 83 MiB in 160 MiB: both captured, each with its measured size."""
    model = FakeModel(device, widths=[512, 1024])
    trace = SlotDecodeTrace(model)
    trace.capture_all()
    assert trace.trace_bytes == {512: 75 * MIB, 1024: 83 * MIB}
    trace.release()


@pytest.mark.parametrize(
    "device", [dict(sizes=[75 * MIB, 83 * MIB], region=155 * MIB)], indirect=True, ids=["75_then_83_in_155"]
)
def test_trace_region_too_small_for_a_later_width(device, expect_error):
    """The reviewer's case: 80 MiB free after a 75 MiB trace, the next one takes 83 MiB. The allocation fails, and the
    capture rolls back with an error that says how to fix it."""
    model = FakeModel(device, widths=[512, 1024])
    trace = SlotDecodeTrace(model)
    with expect_error(RuntimeError, "QWEN38_TRACE_REGION_SIZE"):
        trace.capture_all()
    _assert_rolled_back(trace, model, device)


@pytest.mark.parametrize(
    "device", [dict(sizes=[75 * MIB, 79 * MIB, 83 * MIB], region=240 * MIB)], indirect=True, ids=["growth"]
)
def test_room_estimate_allows_for_growth(device, expect_error):
    """After 75 and 79 MiB (growth 4), 86 MiB are free: the estimate asks for 79 + 4 = 83 and lets the third through;
    with 82 MiB free it fails before capturing (the region is checked, nothing is allocated)."""
    model = FakeModel(device, widths=[512, 1024, 2048])
    trace = SlotDecodeTrace(model)
    trace.capture_all()
    trace.release()
    device.region = 236 * MIB
    trace2 = SlotDecodeTrace(model)
    begun = device.next_id
    with expect_error(RuntimeError, "trace region full before the decode trace of QSA width 2048"):
        trace2.capture_all()
    assert device.next_id == begun + 2, "the third width must fail before its capture begins"
    _assert_rolled_back_since(trace2, device, begun)


def _assert_rolled_back_since(trace, device, begun):
    assert trace.traces == {} and trace.captured == []
    assert device.live == {}
    assert set(range(begun + 1, device.next_id + 1)) <= set(device.released)


@pytest.mark.parametrize(
    "device",
    [
        dict(sizes=[75 * MIB, 78 * MIB, 83 * MIB], region=1000 * MIB, fail_end=2),
        dict(sizes=[75 * MIB, 78 * MIB, 83 * MIB], region=1000 * MIB, fail_step=2),
    ],
    indirect=True,
    ids=["end_trace_capture", "step"],
)
def test_failed_capture_preserves_prepared_inputs(device, expect_error):
    """Rollback frees new inputs but retains inputs reserved before prefill capture."""
    model = FakeModel(device, widths=[512, 1024])

    trace = SlotDecodeTrace(model)
    trace.prepare_capture_inputs()

    prepared = dict(trace._prepared_capture_inputs)
    assert set(prepared) == {512, 1024}

    reserved = [tensor for inp in prepared.values() for tensor in inp.tensors.values()]
    assert reserved

    # Include a width whose inputs were not prepared.
    model.widths = [512, 1024, 2048]

    with expect_error(RuntimeError, "QSA width 2048"):
        trace.capture_all()

    # Every native decode trace and its outputs must be rolled back.
    assert trace.traces == {}
    assert trace.trace_bytes == {}
    assert trace.captured == []
    assert device.live == {}
    assert sorted(device.released) == list(range(1, device.next_id + 1))

    # Prepared inputs retain their original ownership.
    assert set(trace._prepared_capture_inputs) == set(prepared)

    for width, inp in prepared.items():
        assert trace._prepared_capture_inputs[width] is inp

    for tensor in reserved:
        assert all(tensor is not freed for freed in device.freed)

    # Only the prepared inputs may remain allocated.
    for tensor in model.tensors:
        if all(tensor is not item for item in reserved):
            assert any(tensor is freed for freed in device.freed), tensor.name

    # Startup cleanup releases the retained inputs.
    trace.release()

    assert not trace._prepared_capture_inputs

    for tensor in model.tensors:
        assert sum(tensor is freed for freed in device.freed) == 1, tensor.name


# ------------------------------------------------------------------------------------- sampling candidates
def _candidates_model(monkeypatch):
    """The parts of Qwen38FlashNextModel its sampling-candidate methods use, the device part stubbed."""
    monkeypatch.setattr(ttnn, "deallocate", lambda t: None)
    m = SimpleNamespace(_warm_shapes=set(), decode_trace=None)
    m._has_slot_prefill_trace = lambda: False
    m.ensure_warm = lambda keys: Qwen38FlashNextModel.ensure_warm(m, keys)
    m._trace_sets = lambda: Qwen38FlashNextModel._trace_sets(m)
    m._traces_exist = lambda: Qwen38FlashNextModel._traces_exist(m)
    m._mark_warm = lambda keys: Qwen38FlashNextModel._mark_warm(m, keys)
    m._program_count = lambda: 0
    m._check_no_new_programs = lambda programs, what: None
    m._candidates_device = lambda logits, logits_rm: (SimpleNamespace(name="idx"), SimpleNamespace(name="val"))
    m._candidates_host = lambda idx, val: ("ids", "values")
    m.candidates_device = lambda logits, logits_rm: Qwen38FlashNextModel.candidates_device(m, logits, logits_rm)
    m.device_sampling = False  # (tests/test_device_sampling.py warms the device draw)
    return m


def test_candidates_warmed_before_the_capture_run_after_it(monkeypatch):
    """The traces' warm-up runs the candidate programs and marks them warm, so a sampled step after the capture
    (candidates on demand, outside the trace) passes ensure_warm."""
    m = _candidates_model(monkeypatch)
    Qwen38FlashNextModel.warm_sampling_candidates(m, logits=None, logits_rm=None)
    m.decode_trace = SimpleNamespace(traces={128: object()})  # captured
    assert Qwen38FlashNextModel.sampling_candidates(m, logits=None, logits_rm=None) == ("ids", "values")


def test_candidates_never_warmed_fail_once_traces_exist(monkeypatch, expect_error):
    m = _candidates_model(monkeypatch)
    m.decode_trace = SimpleNamespace(traces={128: object()})
    with expect_error(RuntimeError, "never ran before the traces were captured"):
        Qwen38FlashNextModel.sampling_candidates(m, logits=None, logits_rm=None)


class _StartupTracer:
    """SplitStepTrace's start-up surface: each capture takes `size` bytes of a region of `total`; a capture past
    `limit` stays eager (over_budget), as SplitStepTrace.capture(limit=...)."""

    def __init__(self, total, size, max_traces=8):
        from models.demos.qwen38_flash_next.tt.split_trace import SplitStepTrace

        self._summary = SplitStepTrace.summary
        self.total, self.size, self.max_traces = total, size, max_traces
        self.traces, self.capture_stats, self.over_budget, self.unfit = {}, {}, set(), set()
        self.frozen, self.released = False, 0

    def allocated(self):
        return len(self.traces) * self.size

    def capture_key(self, key, limit):
        assert not self.frozen
        if limit is not None and self.allocated() + self.size > limit:
            self.over_budget.add(key)
            return
        self.traces[key] = object()
        self.capture_stats[key] = {"seconds": 1.0, "trace_bytes": self.size}

    def has(self, key):
        return key in self.traces

    def freeze(self):
        self.frozen = True

    def summary(self, keys, untried="max_traces"):
        return self._summary(self, keys, untried)

    def release(self):
        self.released += 1
        self.traces.clear()


def _startup_model(monkeypatch, max_seq_len, tracer, decode_widths=(512, 1024)):
    from models.demos.qwen38_flash_next.tt import model as model_module

    m = _model(1024, max_seq_len)
    m.trace_split, m.serving_row_split = True, True
    m.row_split_unsupported = lambda: None
    m.decode_trace = None
    m.decode_widths = lambda: list(decode_widths)
    m._warm_shapes = {("decode", w) for w in decode_widths}
    m.mesh = None
    m.split_trace = tracer
    m._split_tracer = lambda: tracer
    m._program_count = lambda: 0
    m._check_no_new_programs = lambda before, what: None
    m.captured = []

    def capture_key(t, key, n, i, limit):
        m.captured.append((key, n, i))
        t.capture_key(key, limit)

    m._capture_split_key = capture_key
    m.captures_split_at_startup = lambda: Qwen38FlashNextModel.captures_split_at_startup(m)
    m.startup_split_keys = lambda: Qwen38FlashNextModel.startup_split_keys(m)
    monkeypatch.setattr(
        model_module, "trace_memory", lambda mesh: {"allocated": tracer.allocated(), "total": tracer.total}
    )
    return m


def test_startup_split_capture_order_budget_and_freeze(monkeypatch):
    """capture_split_traces: the keys in startup_split_keys order, until the region minus the decode reserve is full
    (the later keys are not tried), then frozen; the summary names every key that stays eager."""
    from models.demos.qwen38_flash_next.tt.split_trace import DECODE_TRACE_BYTES_PER_WIDTH

    size = 100 << 20
    reserve = 2 * DECODE_TRACE_BYTES_PER_WIDTH  # two decode widths
    tracer = _StartupTracer(total=reserve + 3 * size + (size // 2), size=size)
    monkeypatch.delenv("QWEN38_DECODE_TRACE_RESERVE_MB", raising=False)
    m = _startup_model(monkeypatch, 204800, tracer)
    order = m.startup_split_keys()
    out = Qwen38FlashNextModel.capture_split_traces(m)
    assert [k for k, _, _ in m.captured] == [k for k, _ in order[:4]], "in order, stopping at the first over budget"
    assert out["traced"] == [k for k, _ in order[:3]] and out["trace_bytes"] == 3 * size
    assert out["eager"][order[3][0]] == "over_budget"
    assert {out["eager"][k] for k, _ in order[4:]} == {"after_over_budget"}, "not tried: the region was full"
    assert set(out["eager"]) == {k for k, _ in order[3:]}
    assert tracer.frozen


def test_startup_split_capture_needs_the_decode_widths_compiled(monkeypatch, expect_error):
    tracer = _StartupTracer(total=1 << 32, size=1 << 20)
    m = _startup_model(monkeypatch, 40960, tracer)
    m._warm_shapes = set()
    with expect_error(RuntimeError, "before the decode widths compiled"):
        Qwen38FlashNextModel.capture_split_traces(m)
    m.serving_row_split = False  # the server never splits: nothing to capture
    assert Qwen38FlashNextModel.capture_split_traces(m) is None and not m.captured


def test_decode_capture_releases_the_split_traces_when_it_does_not_fit(monkeypatch, expect_error):
    """capture_decode_traces: a decode capture that fails while split traces are live releases them and captures again
    (the server starts, its split steps run eagerly); without split traces the error propagates."""
    tracer = _StartupTracer(total=1 << 32, size=1 << 20)
    tracer.traces = {"k": object()}
    m = SimpleNamespace(split_trace=tracer)
    attempts = []

    class Decode:
        def capture_all(self):
            attempts.append(len(tracer.traces))
            if tracer.traces:
                raise RuntimeError("trace region full")
            return {"widths": [512]}

    assert Qwen38FlashNextModel.capture_decode_traces(m, Decode()) == {"widths": [512]}
    assert attempts == [1, 0] and tracer.released == 1
    tracer.traces = {"k": object()}  # the decode capture fails again, but no split traces are the model's
    with expect_error(RuntimeError, "trace region full"):
        Qwen38FlashNextModel.capture_decode_traces(SimpleNamespace(split_trace=None), Decode())


def test_a_split_key_capture_rewinds_the_mtp_heads_indexer_too(monkeypatch):
    """_capture_split_key runs the plan's first step, then jumps to step i (the steps between are skipped): every
    attention indexer that step i runs is set to step i's start first. With speculative serving the split also runs
    the MTP head (_split_runs_mtp), whose indexer must be set too; it was not, so the start-up capture of the first key
    that skips steps failed on the Galaxy ("step start 18432 does not continue the sequence at 2048")."""
    from models.demos.qwen38_flash_next.tt import model as model_module

    def attention_layer():
        return SimpleNamespace(
            is_linear=False,
            attention=SimpleNamespace(indexer=SimpleNamespace(_pos=0)),
            begin_slot_split=lambda c: None,
        )

    main, head = attention_layer(), attention_layer()
    gdn = SimpleNamespace(is_linear=True, begin_slot_split=lambda c: None)
    steps = [SimpleNamespace(start=0), SimpleNamespace(start=2048), SimpleNamespace(start=18432)]
    seen = []  # (step start, main indexer pos, head indexer pos) when each step runs
    m = SimpleNamespace(
        layers=[gdn, main],
        mtp=SimpleNamespace(layer=head),
        mtp_split_prompt=True,
        slots=object(),
        _row_split=None,
        _row_split_plan=lambda n: steps,
        _row_split_mesh=lambda: None,
        _split_variant=lambda plan: None,
        _end_slot_split=lambda begun, c, completed: [],
    )
    m._split_runs_mtp = lambda: Qwen38FlashNextModel._split_runs_mtp(m)
    m._split_layers = lambda: Qwen38FlashNextModel._split_layers(m)
    m._split_attention = lambda: Qwen38FlashNextModel._split_attention(m)

    class Step:
        def __init__(self, row_split, plan, n, *, capturing=False, **kw):
            self.plan, self.key = plan, ("key",)

        def close(self):
            pass

    def run_step(step):
        seen.append((step.plan.start, main.attention.indexer._pos, head.attention.indexer._pos))
        return "h"

    m._prefill_split_step = run_step
    monkeypatch.setattr(model_module, "RowSplitStep", Step)
    monkeypatch.setattr(model_module, "_free_prefill_caches", lambda attention: None)
    monkeypatch.setattr(model_module.ttnn, "deallocate", lambda t: None)
    tracer = SimpleNamespace(capture=lambda steps, limit=None: True, has=lambda key: True)
    assert Qwen38FlashNextModel._capture_split_key(m, tracer, ("key",), 20000, 2, None)
    assert seen == [(0, 0, 0), (18432, 18432, 18432)]


def test_startup_split_capture_stops_before_dram_headroom(monkeypatch):
    """A captured split key keeps DRAM (its inputs and output), and a served prefill needs a large free block, so
    capture_split_traces captures only while the largest free DRAM block, less the most one capture took so far,
    stays at or above the serving headroom plus the decode / verify traces' DRAM. Without a headroom (0) DRAM is not
    checked."""
    from models.demos.qwen38_flash_next.tt import model as model_module
    from models.demos.qwen38_flash_next.tt.split_trace import DECODE_TRACE_DRAM_BYTES

    mib = 1 << 20
    per_key = 300 * mib
    tracer = _StartupTracer(total=1 << 40, size=1 << 20)
    monkeypatch.delenv("QWEN38_DECODE_TRACE_RESERVE_MB", raising=False)
    m = _startup_model(monkeypatch, 204800, tracer)
    start = 5000 * mib
    monkeypatch.setattr(model_module, "dram_per_chip", lambda mesh: (0, 1 << 40, start - per_key * len(m.captured)))
    m.serving_dram_headroom = 4096 * mib
    order = m.startup_split_keys()
    out = Qwen38FlashNextModel.capture_split_traces(m)
    # floor 4096 + 512 = 4608: 5000 -> capture (4700 left), 4700 - 300 < 4608 -> stop
    assert len(m.captured) == 1 and out["traced"] == [order[0][0]]
    assert {out["eager"][k] for k, _ in order[1:]} == {"dram_headroom"}
    assert out["dram_bytes"] == per_key, "what the capture took of the largest free block, for the start-up log"
    assert start - per_key >= 4096 * mib + DECODE_TRACE_DRAM_BYTES

    tracer2 = _StartupTracer(total=1 << 40, size=1 << 20)
    m2 = _startup_model(monkeypatch, 204800, tracer2)
    monkeypatch.setattr(model_module, "dram_per_chip", lambda mesh: (0, 1 << 40, 4000 * mib))
    m2.serving_dram_headroom = 4096 * mib
    out2 = Qwen38FlashNextModel.capture_split_traces(m2)
    assert not m2.captured and not out2["traced"], "below the floor from the start: no key captured"

    tracer3 = _StartupTracer(total=1 << 40, size=1 << 20)
    m3 = _startup_model(monkeypatch, 204800, tracer3)
    m3.serving_dram_headroom = 0
    out3 = Qwen38FlashNextModel.capture_split_traces(m3)
    assert len(out3["traced"]) == min(len(m3.startup_split_keys()), tracer3.max_traces), "no headroom: no DRAM check"
