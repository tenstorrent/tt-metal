# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Flash SC1 regression and in-process producer timing. Requires a prepared Galaxy cache."""

import hashlib
import json
import os
from pathlib import Path
from time import perf_counter_ns

import pytest
import torch
from safetensors import safe_open

import ttnn
from models.demos.common.prefill.adapter import PrefillRunParams, get_adapter
from models.demos.common.prefill.prefill_chunk import PrefillChunk
from models.demos.common.prefill.runners.layer_completion_ring_writer import LayerCompletionSink
from models.demos.deepseek_v3_d_p.tests.flash41.metrics import measure, report
from models.demos.deepseek_v3_d_p.tests.flash41.payload import build_payload
from models.demos.deepseek_v3_d_p.tests.flash41.records import RecordReader, comparison_errors, decode_record
from models.demos.deepseek_v3_d_p.tests.flash41.runner import run_shared
from models.demos.deepseek_v3_d_p.tests.flash41_checkpoint import check_flash_reference
from models.demos.deepseek_v3_d_p.tt.deepseek_v41.schedule import CHUNK, RECORDS
from models.demos.deepseek_v3_d_p.tt.moe_impl import moe_block_device_params
from models.demos.deepseek_v3_d_p.tt.runners.adapters.deepseek_v41_flash import FlashConfig

pytestmark = [
    pytest.mark.skipif(
        not (os.getenv("SC1_CACHE") or os.getenv("FLASH_SC1_REQUIRED")), reason="Requires a prepared Flash SC1 cache"
    ),
    pytest.mark.timeout(2400),
    pytest.mark.parametrize("mesh_device", [(8, 4)], indirect=True),
    pytest.mark.parametrize(
        "device_params",
        [
            moe_block_device_params(
                FlashConfig,
                dict(
                    l1_small_size=24576, trace_region_size=512 << 20, fabric_config=ttnn.FabricConfig.FABRIC_2D_TORUS_XY
                ),
                moe_impl="block",
            )
        ],
        indirect=True,
    ),
    pytest.mark.parametrize("trace", [False, True], ids=["eager", "trace"]),
]


def _memory(mesh, phase):
    grid = mesh.compute_with_storage_grid_size()
    print(f"[SC1] worker_grid={grid.x}x{grid.y} workers_per_chip={grid.x*grid.y}", flush=True)
    region = ttnn.get_memory_view(mesh, ttnn.BufferType.TRACE)
    print(
        f"[SC1] {phase} trace_B_per_chip={region.total_bytes_allocated_per_bank * region.num_banks} "
        f"trace_contiguous_B_per_chip={region.largest_contiguous_bytes_free_per_bank * region.num_banks}",
        flush=True,
    )
    view = ttnn.get_memory_view(mesh, ttnn.BufferType.DRAM)
    print(
        f"[SC1] {phase} allocated_B_per_chip={view.total_bytes_allocated_per_bank*view.num_banks} "
        f"free_B_per_bank={view.total_bytes_free_per_bank} "
        f"contiguous_B_per_bank={view.largest_contiguous_bytes_free_per_bank}",
        flush=True,
    )


def _prepare(mesh, trace, monkeypatch, capacity=61440, *, defer_capture=False, forward_chunks=1):
    root = Path(os.environ["DSV41_HF"])
    check_flash_reference(root)
    monkeypatch.setenv("PREFILL_HF_MODEL", str(root))
    chunk = Path(os.environ["DSV41_GOLDEN_CHUNK"])
    assert chunk.name == "chunk_10"
    golden = chunk.parent
    ids = torch.tensor(json.loads((golden / "metadata.json").read_text())["token_ids"])
    assert len(ids) == 56320
    adapter = get_adapter("deepseek_v41_flash_d_p")
    config = adapter.load_hf_config()
    params = PrefillRunParams(
        mesh_shape=(8, 4),
        num_layers=40,
        first_layer_idx=0,
        is_first_rank=True,
        is_last_rank=True,
        max_seq_len=capacity,
        chunk_size=CHUNK,
        forward_chunks=forward_chunks,
        num_users=2,
        capacity_factor=1,
        num_links=2,
        gate_mode_name="DEVICE_FP32",
        kv_only_last_layer=False,
        weight_cache_path=adapter.weight_cache_path((8, 4)),
        use_trace=trace,
    )
    for i in range(20):
        for part in ("gate_up", "down"):
            assert (params.weight_cache_path / f"experts_{i:02d}" / part).is_file()
    runtime = adapter.build_runtime(mesh_device=mesh, hf_config=config, params=params)
    kv = adapter.allocate_kv_cache(mesh_device=mesh, hf_config=config, params=params)
    _memory(mesh, "storage")
    runtime.compile(kv)
    _memory(mesh, "warm")
    if trace and not defer_capture:
        runtime.capture_trace(kv)
        _memory(mesh, "captured")
    return runtime, kv, ids, golden


class _Sink(LayerCompletionSink):
    def __init__(self):
        self.events = []

    def chunk_failed(self, slot_id, pos_start, pos_end):
        pytest.fail(f"Slot {slot_id} failed at [{pos_start},{pos_end})")

    def layers_completed(self, layer_start, layer_end, slot_id, pos_start, pos_end):
        self.events.append((perf_counter_ns(), layer_start, layer_end, slot_id, pos_start, pos_end))


def _payload(mesh, prompt, slot, start, end, capacity=61440):
    c = PrefillChunk(slot, start, end)
    ids, meta, _ = build_payload(mesh, c, 0, prompt=prompt, capacity=capacity)
    return c, ids, meta


def _send(runtime, cache, sink, request, payload):
    c, ids, meta = payload
    sink.events.clear()
    submit = perf_counter_ns()
    runtime.prefill_chunk(
        ids,
        cache,
        slot_id=c.slot_id,
        actual_start=c.actual_start,
        actual_end=c.actual_end,
        request_id=request,
        metadata_msg=meta,
    )
    assert [r[1:] for r in sink.events] == [(i, i + 1, c.slot_id, c.actual_start, c.actual_end) for i in range(40)]
    return submit, [row[0] for row in sink.events]


def _short_turns(runtime, cache, ids, reader, sink):
    """Compare published state after split prompts with one-shot inputs in the other slot."""

    def send(slot, start, end, prompt):
        payload = _payload(runtime.mesh_device, prompt, slot, start, end)
        _send(runtime, cache, sink, 0, payload)

    def fingerprint(slot, end):
        result = {}
        for cid, r in enumerate(RECORDS):
            for layer in r.layers:
                if r.snapshot and layer >= 20:
                    continue
                pages = reader.read(cid, layer, slot, 0, 128 if r.snapshot else end)
                result[cid, layer] = hashlib.sha256(b"".join(pages)).digest()
        return result

    def compare(label, want, got):
        changed = [k for k in want if got.get(k) != want[k]]
        if changed:
            pytest.fail(f"{label} changed cache records {changed[:10]}")

    other = ids.flip(0)
    send(0, 0, 32, ids)
    send(1, 0, CHUNK, other)
    full = fingerprint(1, CHUNK)
    send(0, 32, 79, ids)
    first = fingerprint(0, 64)
    send(1, CHUNK, CHUNK + 1, other)
    compare("No new complete block", full, fingerprint(1, CHUNK))
    compare("Other slot update", first, fingerprint(0, 64))
    send(1, 0, 80, ids)
    compare("One-shot 80", first, fingerprint(1, 64))
    send(0, 0, 32, ids)
    send(0, 32, 80, ids)
    compare("Split 80", first, fingerprint(0, 64))
    # Restore the original case on the other slot without changing the graph.
    send(1, 0, 32, ids)
    send(1, 32, 79, ids)
    compare("Split 79 in other slot", first, fingerprint(1, 64))
    print("[SC1] short turns matched 9 requests, 360 acknowledgements, both slots", flush=True)


def _regression(runtime, cache, ids, golden, tmp_path):
    mesh_device = runtime.mesh_device
    reader = RecordReader(cache, tmp_path)
    drift = json.loads((golden / "drift-s56320.json").read_text())
    sink = _Sink()
    runtime.set_layer_completion_sink(sink)
    _short_turns(runtime, cache, ids, reader, sink)
    natural = [(0, a, a + CHUNK) for a in range(0, len(ids), CHUNK)]
    interleaved = [natural[0], (1, 0, 2536), natural[1], (1, 2496, 6072), *natural[2:], (1, 0, 31)]
    prior = {}
    issues = []
    # Repeat from position zero so every comparison sees the same published prefix.
    repeats = 10
    for req, (slot, start, end) in enumerate(interleaved + natural * repeats):
        payload = _payload(mesh_device, ids.flip(0) if slot else ids, slot, start, end)
        _send(runtime, cache, sink, req, payload)
        repeat = req >= len(interleaved)
        for cid, r in enumerate(RECORDS):
            for layer in r.layers:
                if r.snapshot and layer >= 20:
                    continue
                lo, hi = (0, 128) if r.snapshot else (start, end // 64 * 64)
                if lo >= hi:
                    continue
                raw = b"".join(reader.read(cid, layer, slot, lo, hi))
                if slot:
                    continue
                key = (cid, layer, start)
                digest = hashlib.sha256(raw).digest()
                if repeat:
                    if prior[key] != digest:
                        issues.append(f"Replay changed {key}")
                    continue
                prior[key] = digest
                if r.snapshot and end not in (51200, 56320):
                    continue
                kind = "window_kv" if r.snapshot else "index_k" if r.row_bytes == 192 else "compress_kv"
                got = decode_record(raw, kind == "index_k")
                issues.extend(comparison_errors(golden, drift, layer, kind, got, start // r.ratio, end // r.ratio))
        print(f"[SC1] request {req} slot {slot} [{start},{end}) 40 acks issues {len(issues)}", flush=True)
    if issues:
        pytest.fail("\n".join(issues[:30]))
    # Compare separate processes and execution modes without exporting model data.
    manifest = {f"{cid}/{layer}/{start}": digest.hex() for (cid, layer, start), digest in sorted(prior.items())}
    data = json.dumps(manifest, sort_keys=True).encode()
    fingerprint = hashlib.sha256(data).hexdigest()
    print(f"[SC1] {repeats} identical repeats of {len(manifest)} groups, fingerprint={fingerprint}", flush=True)
    if directory := os.getenv("FLASH_SC1_METRICS_DIR"):
        (Path(directory) / "records.json").write_bytes(data)
    if baseline := os.getenv("FLASH_SC1_COMPARE"):
        reference = json.loads(Path(baseline).read_text())
        changed = [k for k in reference.keys() | manifest.keys() if reference.get(k) != manifest.get(k)]
        if changed:
            pytest.fail(f"Cross-run mismatch in {len(changed)} groups, first differences {sorted(changed)[:10]}")


def test_stage_regression(mesh_device, trace, monkeypatch, tmp_path):
    runtime, cache, ids, golden = _prepare(mesh_device, trace, monkeypatch)
    try:
        _regression(runtime, cache, ids, golden, tmp_path)
    finally:
        runtime.release_trace()


def test_stage_timing(mesh_device, trace, monkeypatch, tmp_path):
    runtime, cache, ids, golden = _prepare(mesh_device, trace, monkeypatch)
    try:
        # Optional same-instance validation before both warm-up prompts.
        if os.environ.get("FLASH_SC1_PRECHECK") == "1":
            _regression(runtime, cache, ids, golden, tmp_path)
        sink = _Sink()
        runtime.set_layer_completion_sink(sink)
        prompts = [_payload(mesh_device, ids, 0, a, a + CHUNK) for a in range(0, len(ids), CHUNK)]
        samples = []
        for run in range(7):
            times = [_send(runtime, cache, sink, run, payload) for payload in prompts]
            sample = measure(times, trace)
            if run >= 2:
                samples.append(sample)
            print(
                f"[SC1] {'trace' if trace else 'eager'} {'warmup' if run<2 else 'sample'} {run} "
                f"TTFS_ms={sample['ttfs_ms']:.3f} prompt_tokens_per_s={sample['prompt_tokens_per_s']:.2f} "
                f"steady_tokens_per_s={sample['steady_tokens_per_s']:.2f} "
                f"chunk_ms={[round(x,3) for x in sample['submit_to_completion_ms']]}",
                flush=True,
            )
        report(samples, os.getenv("FLASH_SC1_METRICS_DIR"), trace)
    finally:
        runtime.release_trace()


@pytest.mark.skipif(
    os.getenv("FLASH_SC1_WORKLOAD") in (None, "", "capacity"), reason="Select one explicit SC1 workload"
)
def test_stage_workload(mesh_device, trace, monkeypatch):
    """Measure turn accounting and context length separately from the golden regression."""
    from models.demos.deepseek_v3_d_p.tests.flash41.scenarios import account, plan, summarize

    name = os.environ["FLASH_SC1_WORKLOAD"]
    out = Path(os.environ["FLASH_SC1_METRICS_DIR"])
    capacity, requests = plan(name)
    records = list(account(capacity, requests))
    path = Path(os.environ["DSV41_GOLDEN_CHUNK"]).parents[1] / "s524288_c2048_o0" / "metadata.json"
    ids = torch.tensor(json.loads(path.read_text())["token_ids"])
    assert len(ids) == 524288
    if name == "limit":
        ids = ids.repeat(2)
    prompts = [ids, ids.flip(0)]
    runtime, cache, _, _ = _prepare(mesh_device, trace, monkeypatch, capacity)
    try:
        sink = _Sink()
        runtime.set_layer_completion_sink(sink)
        payloads = [_payload(mesh_device, prompts[s], s, a, b, capacity) for s, a, b in requests]
        samples = []
        for run in range(7):
            times = []
            for j, payload in enumerate(payloads):
                times.append(_send(runtime, cache, sink, run * len(requests) + j, payload))
            summary = summarize(records, times)
            if run >= 2:
                samples.append(summary)
            print(
                f"[SC1] {name} {'warmup' if run<2 else 'sample'} {run} "
                f"TTFS_ms={summary['ttfs_ms']:.3f} useful_tokens_per_s={summary['tokens_per_s']:.2f}",
                flush=True,
            )
        result = dict(
            name=name,
            trace=trace,
            capacity=capacity,
            source=path.parent.name,
            repeated_prompt=name == "limit",
            samples=samples,
        )
        out.mkdir(parents=True, exist_ok=True)
        (out / "workload.json").write_text(json.dumps(result, allow_nan=False) + "\n")
    finally:
        runtime.release_trace()


@pytest.mark.skipif(os.getenv("FLASH_SC1_WORKLOAD") != "capacity", reason="Explicit physical capacity test")
def test_stage_capacity(mesh_device, trace, monkeypatch, tmp_path):
    """One physical boundary probe per context. Keep these separate from repeated prompt timing."""
    from models.demos.deepseek_v3_d_p.tests.flash41.scenarios import account, plan, summarize

    capacity, maximum = plan("limit")
    out = Path(os.environ["FLASH_SC1_METRICS_DIR"])
    source = Path(os.environ["DSV41_GOLDEN_CHUNK"]).parents[1] / "s524288_c2048_o0" / "metadata.json"
    tokens = torch.tensor(json.loads(source.read_text())["token_ids"])
    assert len(tokens) == 524288
    prompt = tokens.repeat(2)
    other = prompt.flip(0)
    runtime, cache, _, _ = _prepare(mesh_device, trace, monkeypatch, capacity)
    result = dict(capacity=capacity, trace=trace, source=source.parent.name, repeated_prompt=True)
    try:
        sink = _Sink()
        runtime.set_layer_completion_sink(sink)
        reader = RecordReader(cache, tmp_path)

        def check(want, got):
            changed = [key for key in want if want[key] != got.get(key)]
            if changed:
                pytest.fail(f"Cache changed at {changed[:10]}")

        for name, requests in (("turns", plan("turns")[1]), ("resumed", plan("resumed")[1]), ("limit", maximum)):
            records = list(account(capacity, requests))
            payloads = [_payload(mesh_device, other if s else prompt, s, a, b, capacity) for s, a, b in requests]
            times = []
            for i, payload in enumerate(payloads):
                times.append(_send(runtime, cache, sink, i, payload))
                if (i + 1) % 16 == 0 or i + 1 == len(requests):
                    print(f"[SC1] capacity {name} {i+1}/{len(requests)} requests, end={requests[i][2]}", flush=True)
            result[name] = summarize(records, times)
            (out / f"{name}-probe.json").write_text(json.dumps(result[name], allow_nan=False) + "\n")
            if name == "turns":
                untouched = reader.final_records(1, 8192, 8256)
            else:
                check(untouched, reader.final_records(1, 8192, 8256))
            slot, start, end = requests[-1]
            last = reader.final_records(slot, start, end)
            _send(runtime, cache, sink, len(requests), payloads[-1])
            check(last, reader.final_records(slot, start, end))
            print(f"[SC1] capacity {name} repeated final records matched", flush=True)
            _memory(mesh_device, name)
        (out / "workload.json").write_text(json.dumps(result, allow_nan=False) + "\n")
    finally:
        runtime.release_trace()


@pytest.mark.skipif(not os.getenv("FLASH_SC1_PROBE_IDS"), reason="Select the dedicated SC1 performance run")
def test_stage_probes(mesh_device, trace, monkeypatch, tmp_path):
    """GLM-5.3 SC1 probe schedule on 204 full chunks of continuous Flash-tokenized text."""
    from models.demos.deepseek_v3_d_p.tests.flash41.metrics import PROBE_COUNT, WARMUP_CHUNKS

    count = PROBE_COUNT * CHUNK
    with safe_open(os.environ["FLASH_SC1_PROBE_IDS"], framework="pt") as fixture:
        ids = fixture.get_slice("token_ids")[:count]
    assert ids.shape == (count,) and ids.min() >= 0 and ids.max() < 129280
    capacity = 1049600
    runtime, cache, _, _ = _prepare(mesh_device, trace, monkeypatch, capacity)
    try:
        sink = _Sink()
        runtime.set_layer_completion_sink(sink)
        payloads = [_payload(mesh_device, ids, 0, a, a + CHUNK, capacity) for a in range(0, count, CHUNK)]
        for i in range(WARMUP_CHUNKS):
            _send(runtime, cache, sink, i, payloads[i])
        print(f"[SC1] Excluding {WARMUP_CHUNKS} complete warmup chunks", flush=True)
        times = []
        for i, payload in enumerate(payloads):
            times.append(_send(runtime, cache, sink, WARMUP_CHUNKS + i, payload))
            if (i + 1) % 32 == 0:
                print(f"[SC1] probes {i+1}/{PROBE_COUNT}", flush=True)
        rec = measure(times, trace, probes=True)
        # Read the final published chunk only after all completion timestamps are fixed.
        RecordReader(cache, tmp_path).final_records(0, count - CHUNK, count)
        rec.update(warmup_chunks=WARMUP_CHUNKS, source=Path(os.environ["FLASH_SC1_PROBE_IDS"]).name)
        mode = "trace" if trace else "eager"
        dest = Path(os.environ["FLASH_SC1_METRICS_DIR"]) / f"{mode}.json"
        dest.write_text(json.dumps(rec, allow_nan=False) + "\n")
        for key in ("throughput_tok_s", "chunk_time_ms", "ttft_s", "ttfs_ms"):
            print(f"[SC1] {mode} {key} {rec[key]}", flush=True)
        _memory(mesh_device, "probes")
    finally:
        runtime.release_trace()


def _record_digests(reader):
    def decoder():
        # Unpublished decoder pages need not be initialized or agree across chips.
        # Compare each location to its own initial contents.
        h = hashlib.sha256()
        for slot in range(2):
            for layer in range(20, 40):
                for pos in range(0, 128, 32):
                    loc = reader.table.lookup(layer, pos, slot, 0)
                    nodes = reader.table.get_device_group(loc.device_group_index).fabric_node_ids
                    assert len(nodes) == 32
                    for node in nodes:
                        device = reader.devices[f"{int(node.mesh_id)}:{int(node.chip_id)}"]
                        h.update(
                            bytes(ttnn.experimental.disaggregation.read_dram_umd(device, loc.noc_addr, loc.size_bytes))
                        )
        return h.digest()

    def published(slot, end):
        h = hashlib.sha256()
        for cid, records in enumerate(RECORDS):
            for layer in records.layers:
                if records.snapshot and layer >= 20:
                    continue
                for page in reader.read(cid, layer, slot, 0, 128 if records.snapshot else end):
                    h.update(page)
        return h.digest()

    return decoder, published


def test_stage_isolation(mesh_device, trace, monkeypatch, tmp_path, expect_error):
    """Check both slots after each call, including decoder-owned pages on every chip."""
    from dataclasses import replace

    if not trace:
        pytest.skip("This check runs both modes on one loaded stage, starting with trace")
    runtime, cache, ids, _ = _prepare(mesh_device, trace, monkeypatch, defer_capture=True)
    reader = RecordReader(cache, tmp_path)
    sink = _Sink()
    runtime.set_layer_completion_sink(sink)

    decoder, published = _record_digests(reader)
    calls = [
        (0, 0, 32),
        (1, 0, 5120),
        (0, 32, 79),
        (1, 5120, 5121),
        (0, 32, 80),
        (1, 0, 640),
        (0, 64, 705),
        (1, 640, 1280),
    ]
    prompts = [ids, ids.flip(0)]
    reference = []
    try:
        protected = decoder()
        # Swap slots for the runner pass so a skipped write in the direct
        # comparison cannot inherit the same bytes at the same positions.
        shared = [(1 - slot, start, end) for slot, start, end in calls[:3]]
        assert run_shared(runtime, cache, sink, prompts[::-1], [[call] for call in shared]) == {1: 79, 0: 5120}
        assert cache.state.ends == [5120, 64] and cache.state.retained == [5120, 64]
        assert decoder() == protected
        runner_records = {1 - slot: published(slot, end) for slot, end in enumerate(cache.state.ends)}
        for mode in ("trace", "eager"):
            ends = {}
            previous = {}
            for i, (slot, a, b) in enumerate(calls):
                payload = _payload(mesh_device, prompts[slot], slot, a, b)
                _send(runtime, cache, sink, i, payload)
                ends[slot] = b // 64 * 64
                actual = {s: published(s, end) for s, end in ends.items()}
                assert decoder() == protected, f"Decoder snapshot changed at {mode} request {i}"
                for s in previous:
                    if s != slot:
                        assert previous[s] == actual[s], f"Inactive slot {s} changed at {mode} request {i}"
                if i == len(shared) - 1:
                    assert actual == runner_records, f"Shared runner differs from direct {mode}"
                if mode == "trace":
                    reference.append(actual)
                else:
                    assert reference[i] == actual, f"Mode mismatch at request {i}"
                previous = actual
                print(f"[SC1] {mode} isolation request {i} slot {slot} [{a},{b}) matched", flush=True)
            sink.events.clear()
            for bad_slot, start, stop, reason in (
                (2, 0, 64, "slot out of range"),
                (0, 1, 33, "start must be a multiple"),
                (0, 32, 32, "non-empty chunk"),
                (0, 0, 5121, "more than one"),
                (0, 56352, 56384, "exceeds the per-user cache"),
            ):
                with expect_error(ValueError, reason):
                    runtime.prefill_chunk(payload[1], cache, slot_id=bad_slot, actual_start=start, actual_end=stop)
            # A valid slot-0 rewrite with changed tokens must never reach the
            # device if any one of the admitted fields disagrees with it.
            _, tokens, metadata = _payload(mesh_device, prompts[1], 0, 64, 640)
            for slot, start, stop in ((1, 64, 640), (0, 32, 640), (0, 64, 576)):
                with expect_error(ValueError, "metadata does not match"):
                    runtime.prefill_chunk(
                        tokens, cache, slot_id=slot, actual_start=start, actual_end=stop, metadata_msg=metadata
                    )
            assert not sink.events and cache.state.ends == [ends[0], ends[1]]
            assert decoder() == protected and previous == {s: published(s, end) for s, end in ends.items()}
            print(f"[SC1] {mode} refused eight bad requests without changes", flush=True)
            if mode == "trace":
                runtime.release_trace()
                runtime.config = replace(runtime.config, use_trace=False)
    finally:
        runtime.release_trace()


def test_stage_packed(mesh_device, trace, monkeypatch, tmp_path):
    """One model replay per H2D forward, compared with independent single-chunk execution."""
    from dataclasses import replace

    if not trace:
        pytest.skip("The traced test also runs the independent eager reference")
    capacity = 1049600
    runtime, cache, ids, _ = _prepare(mesh_device, trace, monkeypatch, capacity, defer_capture=True, forward_chunks=2)
    decoder, published = _record_digests(RecordReader(cache, tmp_path))
    protected = decoder()
    sink = _Sink()
    runtime.set_layer_completion_sink(sink)
    prompts = [ids, ids.flip(0)]
    # The full continuation starts on a 32-token boundary between 64-token
    # blocks. Reverse the assignment, keeping each prompt in its own slot.
    turns = [
        [(1, 0, 544), (0, 0, 1280)],
        [(1, 544, 5664), (0, 1280, 1801)],
        [(0, 1792, 1905)],
    ]
    forwards = turns + [[(1 - slot, a, b) for slot, a, b in calls] for calls in turns]
    forwards.append([(0, 0, 5120), (0, 5120, 5185)])
    observed = []
    ends = [0, 0]

    def observe(index):
        for slot, _, end in forwards[index]:
            ends[slot] = end
        assert cache.state.ends == [end // 64 * 64 for end in ends]
        assert cache.state.retained == [end // 32 * 32 for end in ends]
        assert decoder() == protected
        records = [published(slot, end) for slot, end in enumerate(cache.state.ends)]
        assert records[0] != records[1]
        for slot in range(2):
            if all(s != slot for s, _, _ in forwards[index]):
                assert records[slot] == observed[-1][slot]
        observed.append(records)
        _memory(mesh_device, f"packed forward {index+1}")

    try:
        assert run_shared(runtime, cache, sink, prompts, forwards, observe=observe) == {0: 5664, 1: 5664}
    finally:
        runtime.release_trace()

    # Reuse the loaded weights. Start each direct stream at zero in the
    # opposite slot so omitted writes cannot inherit the expected prompt.
    runtime.config = replace(runtime.config, use_trace=False, forward_chunks=1)
    runtime.ids = ttnn.slice(runtime.ids, [0, 0, 0], [1, 1, CHUNK // 8])
    for slot, prompt in enumerate(prompts):
        other = 1 - slot
        for index, calls in enumerate(forwards):
            for s, start, end in calls:
                if s == slot:
                    payload = _payload(mesh_device, prompt, other, start, end, capacity)
                    _send(runtime, cache, sink, index, payload)
            assert observed[index][slot] == published(other, cache.state.ends[other]), (index, slot)
            assert decoder() == protected
        print(f"[SC1] packed slot {slot} matched independent eager records after all forwards", flush=True)


def test_flash41_clock(mesh_device, trace, monkeypatch):
    """Check that timestamp page offsets change across commands and trace replay."""
    from models.demos.deepseek_v3_d_p.tests.flash41.profile_stage import Timeline

    timeline = Timeline(mesh_device)
    timeline.install(monkeypatch)

    def stamp():
        timeline.labels.clear()
        for i in range(4):
            timeline.mark(str(i))

    stamp()
    ttnn.synchronize_device(mesh_device)
    assert len(timeline.read()) == 32
    if trace:
        capture = ttnn.begin_trace_capture(mesh_device, cq_id=0)
        try:
            stamp()
        finally:
            ttnn.end_trace_capture(mesh_device, capture, cq_id=0)
        try:
            for _ in range(2):
                ttnn.execute_trace(mesh_device, capture, cq_id=0, blocking=True)
                assert len(timeline.read()) == 32
        finally:
            ttnn.release_trace(mesh_device, capture)


def test_stage_gap(mesh_device, trace, monkeypatch, tmp_path):
    """Interleave matched controls and marked replays in one continuous probe run."""
    from models.demos.deepseek_v3_d_p.tests.flash41.metrics import PROBE_COUNT, WARMUP_CHUNKS
    from models.demos.deepseek_v3_d_p.tests.flash41.profile_stage import Timeline

    if not trace:
        pytest.skip("Trace profiling only")
    count = PROBE_COUNT * CHUNK
    with safe_open(os.environ["FLASH_SC1_PROBE_IDS"], framework="pt") as fixture:
        ids = fixture.get_slice("token_ids")[:count]
    assert ids.shape == (count,) and ids.min() >= 0 and ids.max() < 129280
    capacity = 1049600
    timeline = Timeline(mesh_device)
    runtime, cache, _, _ = _prepare(mesh_device, trace, monkeypatch, capacity, defer_capture=True)
    marked = None
    try:
        # First use owns a persistent generic-op program-cache buffer.
        # Warm it on this mesh before either trace binds temporary addresses.
        timeline.mark("warm")
        ttnn.synchronize_device(mesh_device)
        runtime.capture_trace(cache)
        _memory(mesh_device, "captured")
        marked = timeline.capture(runtime, monkeypatch)
        _memory(mesh_device, "marked")
        sink = _Sink()
        runtime.set_layer_completion_sink(sink)
        payloads = [_payload(mesh_device, ids, 0, a, a + CHUNK, capacity) for a in range(0, count, CHUNK)]
        for i in range(WARMUP_CHUNKS):
            _send(runtime, cache, sink, i, payloads[i])
        print(f"[SC1] Excluding {WARMUP_CHUNKS} complete warmup chunks", flush=True)
        dest = Path(os.environ["FLASH_SC1_METRICS_DIR"]) / "gap.json"
        data = dict(labels=timeline.labels[:-1], samples=[], submit_ms=[], digests={})
        reader = RecordReader(cache, tmp_path)
        for i, payload in enumerate(payloads):
            submit, events = _send(runtime, cache, sink, WARMUP_CHUNKS + i, payload)
            data["submit_ms"].append((events[-1] - submit) / 1e6)
            if i in (0, 9, 19, 50, 101, 203):
                end = payload[0].actual_end
                want = reader.final_records(0, end - CHUNK, end)
                data["samples"].extend(timeline.measure(runtime, marked, end))
                # The final timed pair ends with a plain replay. Verify the marked output separately.
                ttnn.execute_trace(mesh_device, marked, cq_id=0, blocking=True)
                got = reader.final_records(0, end - CHUNK, end)
                data["digests"][end] = [[k, want[k].hex(), got[k].hex()] for k in want]
                dest.write_text(json.dumps(data, allow_nan=False) + "\n")
                print(
                    f"[SC1] profile {i+1}/{PROBE_COUNT}, matching digests {sum(want[k]==got[k] for k in want)}/{len(want)}",
                    flush=True,
                )
            elif (i + 1) % 32 == 0:
                print(f"[SC1] probes {i+1}/{PROBE_COUNT}", flush=True)
    finally:
        if marked is not None:
            ttnn.release_trace(mesh_device, marked)
        runtime.release_trace()
