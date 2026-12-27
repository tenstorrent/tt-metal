# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Check v1 reload and seed ownership with lagging host positions and row moves."""

import os
import threading
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch

from ..tt.generator import DeviceGenerator, Generator
from ..tt.generator_vllm import DeviceCascadeForCausalLM, PrefillWindow, PromptCascadeForCausalLM
from ..tt.prefix import PromptCache
from . import step_timing


class MockModel:
    def __init__(self):
        self.calls = []
        self.sampling = []
        self.sampler = SimpleNamespace(set_params=self.sample_params)

    def sample_params(self, t, p, seeds):
        self.sampling.append((t, p, seeds))

    def allocate_cache(self, pages, block):
        self.pages = pages

    def prefill(self, tokens, pos, slot, table):
        return torch.zeros(8)

    def decode_device(self, tokens, positions, slots, table, **kwargs):
        self.calls.append((slots, kwargs))
        return "resident"


def check_warmup():
    for use_bulk, intermediate, relay, minimum, isolated in (
        (False, (), 0, 33, False),
        (True, (), 0, 33, False),
        (True, (512, 256), 0, 33, False),
        (True, (512, 256), 23, 33, False),
        (True, (512, 256), 31, 33, False),
        (True, (512, 256), 31, None, False),
        (True, (512, 256), 0, 33, True),
        (True, (512, 256), 23, 33, True),
    ):
        calls = []

        def prompt(length):
            def trace(head, *, partial=False, continuation=False):
                calls.append((length, head, partial, continuation))

            return SimpleNamespace(
                length=length,
                isolated=isolated,
                full_relay=relay if length == 128 else 0,
                tail_min=minimum if length == 128 else None,
                trace=trace,
            )

        primary = prompt(32)
        primary.wide = prompt(128)
        primary.bulk = prompt(1024) if use_bulk else None
        if intermediate:
            primary.intermediate = tuple(prompt(length) for length in intermediate)
        primary.warmup = lambda: calls.append("warm prompts")
        model = SimpleNamespace(
            prompt=primary,
            traces={},
            warmup=lambda batch, sample: calls.append(("warm decode", batch, sample)),
        )
        DeviceGenerator(model, 16, 1048576).prepare_traces((1, 16), True)
        assert calls[:3] == [("warm decode", 1, True), ("warm decode", 16, True), "warm prompts"]
        expected = [32, 128, 1024] if use_bulk else [32, 128]
        expected.extend(intermediate)
        planned = []
        for n in expected:
            for head in (False, True):
                planned.append((n, head, False, False))
                if n == 128 and relay and minimum:
                    planned.append((n, head, True, False))
                if n == 128 and isolated:
                    planned.append((n, head, False, True))
        assert calls[3:] == planned


def check_runtime_threads():
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(4)
        rng = torch.get_rng_state()
        for enabled in (False, True):
            observed = []
            model = MockModel()
            adapter = PromptCascadeForCausalLM(Generator(model, 2, 1048576))
            cache = adapter.allocate_kv_cache((8208, 1, 128, 128), None, 6)
            adapter.generator.warmup_decode = lambda batches: observed.append(torch.get_num_threads())
            model._trace = lambda *a, **kw: observed.append(torch.get_num_threads())
            with patch.dict(os.environ, CASCADE_WORKER_THREADS=str(int(enabled))):
                adapter.warmup_model_decode(cache, True, False)
                assert torch.get_num_threads() == 4
                adapter.warmup_model_decode(cache, False, True)
                assert torch.get_num_threads() == 4
                adapter.warmup_model_decode(cache, True, True)
                assert observed == [4] * (1 + len(adapter.tt_supported_decode_batch_sizes) * 2)
                assert torch.get_num_threads() == (1 if enabled else 4)
                adapter.warmup_model_decode(cache, True, True)
                adapter.release_persistent_capture()
                assert torch.get_num_threads() == 4
                assert torch.equal(rng, torch.get_rng_state())
        print("Serving thread switch follows capture, preserves RNG and restores the previous setting")
    finally:
        torch.set_num_threads(previous)


def check_prompt_draw():
    model = MockModel()
    samples, heads = [], []

    def sample(logits, ids, meta, row, pos, temp, p, seed):
        samples.append((row, pos, temp, p, seed))
        return torch.tensor(57)

    def prefill(tokens, pos, slot, table, *, readout=None, project=True, **kwargs):
        heads.append(project)
        return torch.ones(131072) if readout is None else readout((tokens.numel() - 1) % 32)

    model.ids = model.meta = model.logits = None
    model.sampler.sample_prompt = sample
    model.prompt = SimpleNamespace(prefill=prefill)
    g = Generator(model, 2, 1048576)
    g.prefix = PromptCache(2, 2)
    model.traces = {}
    model.sampler.capture_prompt = lambda *args: 19
    adapter = PromptCascadeForCausalLM(g)
    cache = adapter.allocate_kv_cache((8208, 1, 128, 128), None, 6)
    with patch.dict(os.environ, CASCADE_TRACE_PROMPT_SAMPLER="1"):
        adapter.warmup_model_prefill(cache, True, False)
        assert model.traces == {("prompt_sampler",): 19}
    params = SimpleNamespace(temperature=[1.0, 1.0], top_p=[0.95, 0.0], top_k=[-1, 1], seed=[None, 7])
    tokens = torch.arange(300, dtype=torch.int32).repeat(2, 1)
    table = torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=torch.int32)
    out = adapter.prefill_forward(
        tokens,
        [0, 0],
        [128, 145],
        table,
        cache,
        empty_slots=[1, 0],
        sampling_params=params,
        prefill_sampling_mask=[False, True],
        original_prompt_lens=[300, 145],
    )
    assert heads == [False, True] and out.tolist() == [[0], [57]]
    assert samples == [(16, 144, 0.0, 1.0, 7)] and adapter.streams == [None, None]
    out = adapter.prefill_forward(
        tokens[:1],
        [128],
        [300],
        table[:1],
        cache,
        empty_slots=[1],
        sampling_params=params,
        prefill_sampling_mask=[True],
        original_prompt_lens=[300],
    )
    assert out.tolist() == [[57]] and adapter.streams[1] is not None
    assert samples[-1] == (11, 299, 1.0, 0.95, adapter.streams[1])
    out = adapter.prefill_forward(
        tokens,
        [0, 0],
        [128, 145],
        table,
        cache,
        empty_slots=[1, 0],
        sampling_params=None,
        prefill_sampling_mask=[False, True],
        original_prompt_lens=[300, 145],
    )
    assert out.shape == (2, 1, 131072) and out[0].sum() == 0 and out[1].sum() == 131072 and len(samples) == 2
    print("Prompt mask, greedy override, row selection, host logits and seed ownership passed")


def check_recorder():
    # Step 2 starts with step 1 still pending. The prefill that follows
    # does not belong to the inter-decode gap. Two host samples expose
    # a 3 ms idle interval between ready and the next submit.
    stamps = [0, 40, 50, 1000, 1040, 1050, 6000, 11000, 12000, 15000, 17000, 20000, 22000]
    with (
        TemporaryDirectory() as directory,
        patch.object(step_timing, "perf_counter_ns", side_effect=[x * 1000 for x in stamps]),
    ):
        path = Path(directory) / "step_timing.bin"
        r = step_timing.Recorder(path)
        outputs = [object(), object()]
        for i, x in enumerate(outputs, 1):
            r.mark(i, b"D", 16, 5, i == 1)
            r.mark(i, b"S")
            r.enqueue(i, x)
        for x in outputs:
            r.ready(x)
        r.mark(3, b"P")
        for i in (3, 4):
            r.mark(i, b"H", 1, 1, True)
            r.mark(i, b"R")
        r.close()
        steps = step_timing.read(path)
        device, host = list(step_timing.summarize(steps))
        assert device["overlapped"] == 1 and device["reloaded"] == 1
        assert device["period_ms"] == dict(n=1, mean=1.0, median=1.0)
        assert device["gap_ms"]["mean"] == 0 and host["gap_ms"]["mean"] == 3.0
        assert host["prefill"] == 1 and host["elapsed_ms"]["mean"] == 2.0
        print("Batched decode timing includes overlap, excludes prefill, and detects exposed host delay")


def check_window():
    mesh = object()
    log = []
    issued = []

    def record(target, cq):
        assert target is mesh and cq == 0
        marker = len(issued) + 1
        issued.append(marker)
        log.append(("issue", marker))
        return marker

    def wait(marker):
        log.append(("wait", marker))

    window = PrefillWindow(SimpleNamespace(record_event=record, event_synchronize=wait))
    assert window.submitted(mesh) == 1
    assert log == [("issue", 1)]
    assert window.submitted(mesh) == 2
    assert log == [("issue", 1), ("issue", 2), ("wait", 1)]
    assert window.submitted(mesh) == 3
    assert log[-2:] == [("issue", 3), ("wait", 2)]
    # The final readback is already synchronous. Start a new prompt, then
    # simulate shutdown following cancellation during an intermediate chunk.
    assert window.submitted(None) is None
    assert window.submitted(mesh) == 4
    window.drain()
    window.drain()
    assert log[5:] == [("issue", 4), ("wait", 4)]
    print("Two pending chunks, synchronous final draw and cancellation drain passed")


def check_accounting():
    with TemporaryDirectory() as folder:
        root = Path(folder)
        counts = step_timing.PrefillCounter(root / "sampling_counts.bin")
        counts.update(True, 1, [0, 128], [128, 178], [256, 159], 128)
        counts.update(False, 1, [128], [256], [256], 128)
        counts.close()
        got = step_timing.PREFILL_COUNTS.unpack((root / "prefill_counts.bin").read_bytes())
        assert got == (1, 1, 1, 287, 19, 128)
        gate = threading.Event()
        done = threading.Event()

        def wait(signal):
            assert signal.wait(5)
            done.set()

        api = SimpleNamespace(record_event=lambda mesh, cq: gate, event_synchronize=wait)
        path = root / "step_timing.bin"
        recorder = step_timing.Recorder(path, event_api=api)
        recorder.mark(1, b"P")
        with patch.object(api, "record_event", side_effect=AssertionError("duplicate marker")):
            recorder.finish_prefill(1, 1, 0, mesh=object(), marker=gate)
        # The serving thread has returned with an unsignaled device event.
        assert not done.is_set()
        recorder.mark(1, b"P")
        recorder.finish_prefill(1, 1, 1)
        gate.set()
        recorder.close()
        assert done.is_set()
        first, second = step_timing.prefill_intervals(path)
        assert first[0] <= second[0] <= second[1] <= first[1]
        assert not step_timing.read(path)
        print("Prompt counters and delayed asynchronous completion passed")


def check_buckets():
    sizes = (1, 2, 4, 6, 8, 16)
    model = MockModel()
    adapter = DeviceCascadeForCausalLM(Generator(model, 16, 1048576))
    assert adapter.tt_supported_decode_batch_sizes == sizes
    cache = adapter.allocate_kv_cache((8225, 1, 128, 128), None, 6)
    adapter.generator.ends = list(range(100, 116))
    rng = torch.Generator().manual_seed(173)
    visited = [0] * 16
    for active in [*range(1, 17), *range(16, 0, -1), 3, 9, 2, 6, 1]:
        n = next(b for b in sizes if b >= active)
        order = torch.randperm(16, generator=rng).tolist()
        physical = [adapter.physical[i] for i in order]
        current = torch.tensor([adapter.generator.ends[s] for s in physical[:active]] + [-1] * (n - active))
        params = SimpleNamespace(temperature=[1.0] * n, top_p=[0.95] * n, top_k=[-1] * n, seed=[None] * n)
        table = torch.ones(n, 16, dtype=torch.int32)
        tokens = torch.ones(n, 1, dtype=torch.int32)
        streams = adapter.streams.copy()
        for reload in (True, False):
            value = adapter.decode_forward(
                tokens,
                current,
                table,
                cache,
                sampling_params=params,
                read_from_device=False,
                slot_remap=order if reload else None,
                reload_inputs=reload,
                reload_sampling_params=reload,
                reset_sampling_state=reload,
            )
            assert value == ("resident", n) and adapter.physical == physical
            assert model.calls[-1][0] == physical[:n]
            for i in range(active):
                slot = physical[i]
                visited[slot] += 1
                seed = model.sampling[-1][2][i]
                assert seed == adapter.streams[slot] and seed is not None
                if streams[slot] is not None:
                    assert seed == streams[slot]
            assert adapter.generator.ends == [100 + i + v for i, v in enumerate(visited)]
    print("B1/2/4/6/8/16 compacted permutations, persistent streams and slot positions passed")


def main():
    check_runtime_threads()
    with patch.dict(os.environ, CASCADE_DIAG_B16="0"):
        os.environ.pop("CASCADE_DECODE_BUCKETS", None)
        check_buckets()
        os.environ["CASCADE_DECODE_BUCKETS"] = ""
        control = DeviceCascadeForCausalLM(Generator(MockModel(), 16, 1048576))
        assert control.tt_supported_decode_batch_sizes == (1, 16)
    check_window()
    check_accounting()
    check_recorder()
    check_warmup()
    check_prompt_draw()
    model = MockModel()
    adapter = DeviceCascadeForCausalLM(Generator(model, 2, 1048576))
    cache = adapter.allocate_kv_cache((8208, 1, 128, 128), None, 6)
    adapter.generator.ends = [45, 123]
    params = SimpleNamespace(temperature=[1.0, 1.0], top_p=[0.95, 0.95], top_k=[131072, -1], seed=[None, (1 << 62) + 7])
    table = torch.ones(2, 16, dtype=torch.int32)

    def run(pos, **commands):
        return adapter.decode_forward(
            torch.zeros(2, 1, dtype=torch.int32),
            torch.tensor(pos),
            table,
            cache,
            sampling_params=params,
            read_from_device=False,
            **commands,
        )

    assert run([45, 123], reload_sampling_params=True, reset_sampling_state=True) == ("resident", 2)
    first = model.sampling[-1][2][0]
    assert model.sampling[-1][2][1] == (1 << 62) + 7
    run([45, 123], reload_inputs=False, reload_page_table=True)
    assert model.calls[-1] == ([0, 1], dict(reload_inputs=False, reload_page_table=True))
    assert adapter.generator.ends == [47, 125]
    params.seed.reverse()
    run([125, 47], slot_remap=[1, 0], reload_sampling_params=True, reset_sampling_state=True)
    assert model.sampling[-1][2] == [(1 << 62) + 7, first]
    assert model.calls[-1][0] == [1, 0]
    adapter.release_request(1)
    assert adapter.streams[0] is None

    def reject_stale():
        try:
            run([0, 0], reload_inputs=False)
        except ValueError as error:
            assert "Steady decode" in str(error)
        else:
            raise AssertionError("Resident inputs were reused across a session change")

    reject_stale()
    params.top_k[0] = 1
    params.top_p[0] = 0.0
    run([126, -1], reload_sampling_params=True, reset_sampling_state=True)
    assert model.sampling[-1][0][0] == 0.0 and model.sampling[-1][1][0] == 1.0
    assert adapter.generator.ends == [0, 127]
    try:
        run([127, -1], reset_batch=True)
    except ValueError as error:
        assert "reload" in str(error)
    else:
        raise AssertionError("Legacy reset_batch was accepted")
    assert adapter.streams[0] is None
    adapter.prefill_forward(torch.ones((1, 3), dtype=torch.int32), [0], [3], table[:1], cache, empty_slots=[1])
    reject_stale()
    run([127, 3], reload_sampling_params=True, reset_sampling_state=True)
    assert adapter.generator.ends == [4, 128]
    assert adapter.streams[0] is not None
    assert model.sampling[-1][2][0] == (1 << 62) + 7
    print("Reload, compaction, cancellation, new owner, padding and signed 64-bit seeds passed")


if __name__ == "__main__":
    main()
