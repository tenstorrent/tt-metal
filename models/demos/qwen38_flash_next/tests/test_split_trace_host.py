# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Host test (no device) of SplitStepTrace's bookkeeping: capture only the untraced keys, replay
writes the step's inputs and applies its host side, at most max_traces live traces (least recently used released),
inputs no live trace reads are freed, and the host state is the same after the captures as before. ttnn is a fake
(test_row_split_fixed_buffers' per-row torch tensors, plus trace calls that only count)."""

import types

import pytest
import torch

import ttnn
from models.demos.qwen38_flash_next.tests.test_row_split_fixed_buffers import ROWS, _fake_ttnn, _FakeMesh, _Uploads
from models.demos.qwen38_flash_next.tt import row_split, split_trace, step_inputs
from models.demos.qwen38_flash_next.tt.row_split import RowSplitMesh, RowSplitStep, plan_row_split
from models.demos.qwen38_flash_next.tt.split_trace import SplitStepTrace

CHUNK = 128


class _Layer:
    """A decoder layer stand-in: one step input of its own, and host state as the attention + PLE layers have."""

    def __init__(self, idx):
        self.idx, self.is_linear, self.ple = idx, False, object()
        self.ple_state = types.SimpleNamespace(token_context=torch.zeros(ROWS, 2, dtype=torch.long))
        self.attention = types.SimpleNamespace(indexer=types.SimpleNamespace(_pos=0, _rope_offset=0))
        self.host_effects = []

    def forward(self, step):
        step.input(("layer", self.idx), lambda s: s.positions()[:, :1].float().reshape(s.rows, 1, 1), ttnn.float32)
        if not step.capturing:
            self.split_host_effects(step)

    def split_host_effects(self, step):
        self.host_effects.append(step.key)
        self.attention.indexer._pos = step.n if step.is_last else step.plan.end
        if step.is_last:
            self.ple_state.token_context = torch.full((ROWS, 2), step.n)


class _Model:
    def __init__(self):
        self.slots = object()
        self.mesh = _FakeMesh()
        self._row_split = RowSplitMesh(self.mesh).prepare()
        self.layers = [_Layer(0), _Layer(1)]
        self.runs = []

    def _prefill_split_step(self, step):
        self.runs.append((step.key, step.capturing))
        step.input("token_ids", lambda s: s.row_ids().float().reshape(s.rows, 1, s.chunk), ttnn.float32)
        for layer in self.layers:
            layer.forward(step)
        return "residual"

    def steps(self, n, capturing=False):
        plans = plan_row_split(n, ROWS, CHUNK)
        tokens = torch.arange(n)
        return [
            RowSplitStep(self._row_split, p, n, i == 0, i == len(plans) - 1, tokens, capturing=capturing)
            for i, p in enumerate(plans)
        ]

    def run(self, n, tracer):
        """As Qwen38FlashNextModel._run_row_split + the capture of prefill_slot_split (all keys warm)."""
        for step in self.steps(n):
            if tracer.has(step.key):
                tracer.replay(step)
            else:
                self._prefill_split_step(step)
            step.close()
        tracer.capture(self.steps(n, capturing=True))


class _TraceCalls:
    def __init__(self):
        self.next_id, self.live, self.executed = 0, set(), []
        self.region = None  # traces that fit at most (None: unlimited); end_trace_capture raises past it

    def begin_trace_capture(self, mesh, cq_id):
        self.next_id += 1
        self.live.add(self.next_id)
        return self.next_id

    def end_trace_capture(self, mesh, trace_id, cq_id):
        if self.region is not None and len(self.live) > self.region:
            raise RuntimeError("TT_FATAL: Creating trace buffers of size 1B, but only 0B is allocated for trace region")

    def execute_trace(self, mesh, trace_id, cq_id, blocking):
        assert trace_id in self.live
        self.executed.append(trace_id)

    def release_trace(self, mesh, trace_id):
        self.live.remove(trace_id)


@pytest.mark.parametrize("n", [1, ROWS * CHUNK, ROWS * CHUNK + 1, 5 * ROWS * CHUNK - 7])
def test_a_step_copies_only_its_own_tokens(n):
    """RowSplitStep.row_ids / mtp_row_ids: every row's ids (the next token's for the MTP head) with pad_id past the
    prompt, in a tensor of the step's size (not a view into a copy of the whole prompt)."""
    plans = plan_row_split(n, ROWS, CHUNK)
    tokens = torch.arange(1, n + 1)
    for i, plan in enumerate(plans):
        step = RowSplitStep(None, plan, n, i == 0, i == len(plans) - 1, tokens)
        want = torch.full((max(plan.end, n),), -1, dtype=torch.long)
        want[:n] = tokens
        ids = step.row_ids(pad_id=-1)
        assert torch.equal(ids, want[plan.start : plan.end].reshape(plan.rows, plan.chunk))
        assert ids.untyped_storage().nbytes() == plan.rows * plan.chunk * ids.element_size()
        want_mtp = torch.full((max(plan.end, n) + 1,), -1, dtype=torch.long)
        want_mtp[: n - 1] = tokens[1:n]
        mtp = step.mtp_row_ids(pad_id=-1)
        assert torch.equal(mtp, want_mtp[plan.start : plan.end].reshape(plan.rows, plan.chunk))
        assert mtp.untyped_storage().nbytes() == plan.rows * plan.chunk * mtp.element_size()


@pytest.fixture
def env(monkeypatch):
    uploads = _Uploads()
    fake_ttnn = _fake_ttnn(uploads, uploads.host_writes)
    monkeypatch.setattr(row_split, "ttnn", fake_ttnn)
    monkeypatch.setattr(step_inputs, "ttnn", fake_ttnn)
    calls = _TraceCalls()
    monkeypatch.setattr(
        split_trace,
        "ttnn",
        types.SimpleNamespace(
            begin_trace_capture=calls.begin_trace_capture,
            end_trace_capture=calls.end_trace_capture,
            execute_trace=calls.execute_trace,
            release_trace=calls.release_trace,
            deallocate=lambda t: None,
            get_memory_view=lambda mesh, buffer_type: types.SimpleNamespace(
                num_banks=8, total_bytes_per_bank=64, total_bytes_allocated_per_bank=8 * len(calls.live)
            ),
            BufferType=types.SimpleNamespace(TRACE="trace"),
        ),
    )
    return _Model(), calls


def test_eager_then_capture_then_replay(env):
    model, calls = env
    tracer = SplitStepTrace(model, max_traces=8)
    n = 3 * ROWS * CHUNK - 70  # 3 steps, the last one padded
    model.run(n, tracer)
    keys = [s.key for s in model.steps(n)]
    assert model.runs == [(k, False) for k in keys] + [(k, True) for k in keys], "eager steps, then the captures"
    assert set(tracer.traces) == set(keys) and not calls.executed
    for layer in model.layers:  # the captures left the host state as the eager run did
        assert layer.attention.indexer._pos == n and int(layer.ple_state.token_context[0, 0]) == n

    written = model._row_split.inputs.written
    assert written["token_ids"][0] == 3, "eager steps write, captures only look up"

    model.runs.clear()
    m = 3 * ROWS * CHUNK - 5  # the same keys, another prompt end: every step replays
    model.run(m, tracer)
    assert model.runs == [] and len(calls.executed) == 3
    for layer in model.layers:
        assert layer.host_effects[-3:] == keys
        assert layer.attention.indexer._pos == m and int(layer.ple_state.token_context[0, 0]) == m
    assert written["token_ids"][0] == 6 and written["token_ids"][1] > 0, "a replay's writes are counted too"
    assert tracer.events() == {"captures": 3, "replays": 3, "releases": 0, "failures": 0, "live": 3}


def test_at_most_max_traces_least_recent_released(env):
    model, calls = env
    tracer = SplitStepTrace(model, max_traces=2)
    n = 3 * ROWS * CHUNK  # 3 keys
    model.run(n, tracer)
    keys = [s.key for s in model.steps(n)]
    assert list(tracer.traces) == keys[1:] and len(calls.live) == 2, "the first key's trace was released"
    # Inputs: only what the live traces read stays allocated.
    live = {key for _, recorded, _ in tracer.traces.values() for (*_, key) in recorded.values()}
    assert set(model._row_split._inputs) == live

    tracer.release()
    assert not tracer.traces and not calls.live and tracer.events()["releases"] == 1


def test_full_trace_region_keeps_what_fits(env):
    """A full trace region: the traces that fit stay live and replay; the key that did not fit stays eager (no
    recapture, no failure on every prompt) until the kind's traces are released, which may free room."""
    model, calls = env
    calls.region = 2  # room for two traces
    tracer = SplitStepTrace(model, max_traces=8)
    n = 3 * ROWS * CHUNK  # 3 keys
    keys = [s.key for s in model.steps(n)]
    model.run(n, tracer)  # the third capture fails: no exception, the first two stay live
    assert tracer.events()["failures"] == 1 and tracer.events()["releases"] == 0
    assert list(tracer.traces) == keys[:2] and len(calls.live) == 2 and tracer.unfit == {keys[2]}

    model.runs.clear()
    model.run(n, tracer)  # the first two replay, the third runs eagerly and is not captured again
    assert model.runs == [(keys[2], False)], "only the unfit key runs, eagerly, and is not captured again"
    assert tracer.events()["replays"] == 2 and tracer.events()["failures"] == 1

    calls.region = 3  # room again after a release (e.g. before a new program variant)
    tracer.release()
    assert not tracer.unfit
    model.runs.clear()
    model.run(n, tracer)  # all eager, then all three captured
    assert len(tracer.traces) == 3 and tracer.events()["failures"] == 1


def test_trace_caps_come_from_the_env(monkeypatch):
    import importlib

    monkeypatch.setenv("QWEN38_MAX_SPLIT_TRACES", "3")
    module = importlib.reload(split_trace)
    try:
        assert module.SplitStepTrace.default_max_traces == 3
    finally:
        monkeypatch.delenv("QWEN38_MAX_SPLIT_TRACES")
        importlib.reload(split_trace)


def test_trace_memory_report(env):
    model, calls = env
    tracer = SplitStepTrace(model, max_traces=8)
    model.run(3 * ROWS * CHUNK, tracer)
    assert split_trace.trace_memory(model.mesh) == {"allocated": 8 * 8 * 3, "total": 8 * 64}


def test_capture_stats_per_key(env):
    """Each capture records its time and the trace region bytes its trace took (8 bytes per bank x 8 banks in the
    fake region); a failed capture records nothing."""
    model, calls = env
    tracer = SplitStepTrace(model, max_traces=8)
    n = 3 * ROWS * CHUNK  # 3 keys
    model.run(n, tracer)
    keys = [s.key for s in model.steps(n)]
    assert list(tracer.capture_stats) == keys
    for stats in tracer.capture_stats.values():
        assert stats["trace_bytes"] == 8 * 8 and stats["seconds"] >= 0

    calls.region = 0
    tracer.release()
    tracer.capture_stats.clear()
    model.run(n, tracer)
    assert not tracer.capture_stats, "a failed capture is not recorded"


def test_row_split_trace_is_on_by_default(monkeypatch):
    """The row-split steps are traced unless TT_QWEN38_TRACE_SPLIT=0."""
    from models.demos.qwen38_flash_next.tt.split_trace import trace_split_enabled

    monkeypatch.delenv("TT_QWEN38_TRACE_SPLIT", raising=False)
    assert trace_split_enabled()
    monkeypatch.setenv("TT_QWEN38_TRACE_SPLIT", "0")
    assert not trace_split_enabled()


TRACE = 8 * 8  # trace region bytes per trace in the fake region (8 bytes per bank x 8 banks)


def test_region_limit_keeps_room_for_the_decode_traces(env):
    """capture(limit=...): a key whose trace would leave more than limit bytes of the region allocated stays eager
    (over_budget). Before the first capture there is no estimate, so its trace is checked after the capture and
    released again when it passed the limit."""
    model, calls = env
    tracer = SplitStepTrace(model, max_traces=8)
    n = 3 * ROWS * CHUNK  # 3 keys
    keys = [s.key for s in model.steps(n)]
    for step in model.steps(n):  # eager first: allocates the step inputs a capture looks up
        model._prefill_split_step(step)
    assert not tracer.capture(model.steps(n, capturing=True), limit=2 * TRACE)
    assert list(tracer.traces) == keys[:2] and tracer.over_budget == {keys[2]} and len(calls.live) == 2
    assert tracer.events()["failures"] == 0, "a key over the limit is no failed capture"

    tracer.release()
    tracer.over_budget.clear()
    tracer.capture_stats.clear()  # no estimate: the first trace is checked after its capture
    assert not tracer.capture(model.steps(n, capturing=True), limit=TRACE // 2)
    assert not tracer.traces and not calls.live and tracer.over_budget == {keys[0]}


def test_frozen_set_captures_nothing(env):
    """After freeze (the start-up set), a prompt with a new key runs it eagerly and captures nothing; the keys with a
    trace still replay, and nothing is released to make room."""
    model, calls = env
    tracer = SplitStepTrace(model, max_traces=1)
    short = ROWS * CHUNK  # one key
    model.run(short, tracer)
    (key,) = tracer.traces
    tracer.freeze()
    model.runs.clear()
    n = 3 * ROWS * CHUNK  # 3 keys, other than the short prompt's
    model.run(n, tracer)
    assert all(not capturing for _, capturing in model.runs), "no capture once frozen"
    assert list(tracer.traces) == [key] and tracer.events()["captures"] == 1
    model.runs.clear()
    model.run(short, tracer)
    assert model.runs == [] and tracer.events()["replays"] == 1


def test_summary_names_why_a_key_is_eager(env):
    model, calls = env
    tracer = SplitStepTrace(model, max_traces=8)
    n = 3 * ROWS * CHUNK
    keys = [s.key for s in model.steps(n)]
    for step in model.steps(n):
        model._prefill_split_step(step)
    tracer.capture(model.steps(n, capturing=True)[:1])
    tracer.capture(model.steps(n, capturing=True)[1:2], limit=TRACE)  # the region already holds one trace
    out = tracer.summary(keys)
    assert out["traced"] == keys[:1]
    assert out["eager"] == {keys[1]: "over_budget", keys[2]: "max_traces"}
    assert tracer.summary(keys, "after_over_budget")["eager"][keys[2]] == "after_over_budget"


def test_decode_trace_reserve(monkeypatch):
    monkeypatch.delenv("QWEN38_DECODE_TRACE_RESERVE_MB", raising=False)
    assert split_trace.decode_trace_reserve(10) == 10 * split_trace.DECODE_TRACE_BYTES_PER_WIDTH
    # speculative serving: the verify traces of each served step width over the same QSA widths
    assert split_trace.decode_trace_reserve(10, verify_sets=1) == 10 * (
        split_trace.DECODE_TRACE_BYTES_PER_WIDTH + split_trace.VERIFY_TRACE_BYTES_PER_WIDTH
    )
    assert split_trace.decode_trace_reserve(10, verify_sets=1) >= 1604 << 20  # measured at 1M, k = 3 (M0 sweep)
    monkeypatch.setenv("QWEN38_DECODE_TRACE_RESERVE_MB", "600")
    assert split_trace.decode_trace_reserve(10) == 600 << 20
    assert split_trace.decode_trace_reserve(10, verify_sets=1) == 600 << 20


def test_log_serving_dram_reports_the_start_up_state(monkeypatch, env):
    """log_serving_dram (end of serving start-up): one line with the DRAM serving starts with and the live split
    traces -> the (allocated, total, largest free) report, or None when the device does not report DRAM."""
    from loguru import logger

    from models.demos.qwen38_flash_next.tt import model as model_module
    from models.demos.qwen38_flash_next.tt.model import Qwen38FlashNextModel

    model, _ = env
    tracer = SplitStepTrace(model, max_traces=8)
    model.run(2 * ROWS * CHUNK, tracer)
    mib = 1 << 20
    monkeypatch.setattr(model_module, "dram_per_chip", lambda mesh: (25768 * mib, 29523 * mib, 3754 * mib))
    monkeypatch.setattr(model_module, "dram_line", lambda mesh: "DRAM 25768 of 29523 MiB")
    m = types.SimpleNamespace(mesh=object(), split_trace=tracer, serving_dram_headroom=4096 * mib)
    lines = []
    sink = logger.add(lambda msg: lines.append(str(msg)), level="INFO")
    try:
        assert Qwen38FlashNextModel.log_serving_dram(m) == (25768 * mib, 29523 * mib, 3754 * mib)
    finally:
        logger.remove(sink)
    assert any(
        "serving DRAM after start-up: DRAM 25768 of 29523 MiB" in s and "2 row-split trace(s) live" in s for s in lines
    )
    monkeypatch.setattr(model_module, "dram_per_chip", lambda mesh: None)
    assert Qwen38FlashNextModel.log_serving_dram(m) is None


def test_free_split_inputs_keeps_only_what_live_traces_read(env):
    """_free_split_inputs (after the warm-up's split variants and after every served split prompt): with a
    tracer, the inputs its live traces read stay; without one, every input is freed."""
    from models.demos.qwen38_flash_next.tt.model import Qwen38FlashNextModel

    model, _ = env
    n = 3 * ROWS * CHUNK - 70
    for step in model.steps(n):  # eager only (no tracer): the inputs stay allocated per step shape
        model._prefill_split_step(step)
        step.close()
    buffers = model._row_split.inputs.buffers
    assert buffers
    m = types.SimpleNamespace(_row_split=model._row_split, split_trace=None)
    Qwen38FlashNextModel._free_split_inputs(m)
    assert not buffers

    tracer = SplitStepTrace(model, max_traces=1)
    model.run(n, tracer)  # 3 keys captured in turn, only the last trace stays live
    m.split_trace = tracer
    model.run(n, tracer)  # replays the live key, the other two run eagerly and re-allocate their inputs
    Qwen38FlashNextModel._free_split_inputs(m)
    read = step_inputs.recorded_keys(next(iter(tracer.traces.values()))[1])
    assert set(buffers) == read
    Qwen38FlashNextModel._free_split_inputs(types.SimpleNamespace(_row_split=None, split_trace=None))  # no-op


def test_dram_census_names_the_attributes_holding_device_tensors(monkeypatch):
    """device_tensor_census (QWEN38_DRAM_CENSUS): every allocated device tensor reachable through the package's
    objects, dicts and lists, once, by path; census_groups folds indices; census_diff_line names the changes."""
    from models.demos.qwen38_flash_next.tt import device_memory

    class Tensor:
        def __init__(self, pages, device=True, allocated=True):
            self.pages, self.device, self.allocated = pages, device, allocated

        def storage_type(self):
            return "device" if self.device else "host"

        def is_allocated(self):
            return self.allocated

        def buffer_num_pages(self):
            return self.pages

        def buffer_aligned_page_size(self):
            return 1 << 20

    monkeypatch.setattr(
        device_memory,
        "ttnn",
        types.SimpleNamespace(Tensor=Tensor, StorageType=types.SimpleNamespace(DEVICE="device")),
    )

    class Holder:  # an object of the package walked (this test module)
        pass

    shared = Tensor(5)
    layers = []
    for i in range(2):
        layer = Holder()
        layer.cache = Tensor(3)
        layer.host = Tensor(7, device=False)
        layer.freed = Tensor(9, allocated=False)
        layers.append(layer)
    model = Holder()
    model.layers = layers
    model.store = {"a": shared, "b": shared}  # one tensor, two paths: counted once
    model.other = object()
    census = device_memory.device_tensor_census(model, package=Holder.__module__)
    assert sorted(census.values()) == [3 << 20, 3 << 20, 5 << 20]
    groups = device_memory.census_groups(census)
    assert groups["model.layers[*].cache"] == 6 << 20
    layers[0].grown = Tensor(4)
    after = device_memory.census_groups(device_memory.device_tensor_census(model, package=Holder.__module__))
    line = device_memory.census_diff_line(groups, after)
    assert "model.layers[*].grown +4.0 MiB" in line and "(+4.0)" in line


def test_kv_cache_keeps_no_zero_heads_for_a_prefill_chunk(monkeypatch):
    """SparseKVCache.attend pads the query heads that share a KV head to a multiple of 32 with zero heads. For whole
    tiles of rows (a prefill chunk) the pad op writes them and no tensor is kept: kept per chunk size, they held 20 KiB
    per row in every cache (0.9 GiB per chip for one 2048-token chunk size) and every row-split trace kept its own.
    For fewer rows (a decode or verify step) one tile-row tensor per shape is kept and concatenated, as before."""
    from models.demos.qwen38_flash_next.tt import sparse_kv_cache

    class T:
        def __init__(self, shape, name):
            self.shape, self.name = tuple(shape), name

    ops, freed, made = [], [], []

    def concat(tensors, dim, memory_config=None):
        shape = list(tensors[0].shape)
        shape[dim] = sum(t.shape[dim] for t in tensors)
        ops.append(("concat", dim % 4, tuple(t.name for t in tensors)))
        return T(shape, "concat")

    def pad(t, padding, value, memory_config=None):
        ops.append(("pad", tuple(padding), value, memory_config))
        return T([n + before + after for n, (before, after) in zip(t.shape, padding)], "pad")

    def zeros(shape, **kw):
        made.append(tuple(shape))
        return T(shape, "kept zeros")

    def sparse_sdpa(q, rows, indices, v_dim, **kw):
        ops.append(("sparse_sdpa", q.shape))
        return T((*q.shape[:3], v_dim), "attended")

    real = sparse_kv_cache.ttnn
    monkeypatch.setattr(
        sparse_kv_cache,
        "ttnn",
        types.SimpleNamespace(
            TILE_SIZE=32,
            bfloat16=real.bfloat16,
            TILE_LAYOUT="tile",
            ROW_MAJOR_LAYOUT="row_major",
            DRAM_MEMORY_CONFIG="dram",
            zeros=zeros,
            zeros_like=lambda t: T(t.shape, "zeros_like"),
            concat=concat,
            pad=pad,
            to_layout=lambda t, layout, memory_config=None: T(t.shape, t.name),
            slice=lambda t, start, end, memory_config=None: T(end, "slice"),
            deallocate=lambda t: freed.append(t.name),
            transformer=types.SimpleNamespace(
                sparse_sdpa=sparse_sdpa, SparseKVFormat=types.SimpleNamespace(BF16="BF16")
            ),
        ),
    )
    cache = object.__new__(sparse_kv_cache.SparseKVCache)
    cache.mesh, cache.head_dim, cache.dtype, cache.rows = None, 256, real.bfloat16, T((1, 1, 4096, 512), "rows")

    def attend(heads, rows):
        del ops[:]
        out = cache.attend(T((1, heads, rows, 256), "q"), T((1, 1, rows, 64), "indices"), 0.0625)
        assert out.shape == (1, heads, rows, 256)
        assert ("sparse_sdpa", (1, 32, rows, 512)) in ops, "32 query heads of [0 | q] rows"
        return [op for op in ops if op[0] == "pad" or op[:2] == ("concat", 1)]

    for chunk in (128, 2048):  # whole tiles: one pad op of 20 zero heads, nothing kept
        assert attend(12, chunk) == [("pad", ((0, 0), (0, 20), (0, 0), (0, 0)), 0.0, "dram")]
    assert not made and "_pads" not in vars(cache)

    for rows in (1, 4, 1, 4):  # a decode step, a verify pass: the kept zero heads, made once per shape
        assert attend(12, rows) == [("concat", 1, ("concat", "kept zeros"))]
    assert made == [(1, 20, 1, 512), (1, 20, 4, 512)] and set(cache._pads) == set(made)
    assert "kept zeros" not in freed

    assert attend(32, 2048) == [] and attend(32, 1) == [], "a whole tile of heads needs no zero heads"
    assert made == [(1, 20, 1, 512), (1, 20, 4, 512)]
