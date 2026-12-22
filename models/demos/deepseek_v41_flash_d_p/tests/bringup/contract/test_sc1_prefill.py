# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Check SC1 serving against the complete terminal state of the 11-chunk Flash fixture.

The short reference mirror lacks most window tensors. The long reference saves
state at 51,200 and 56,320 tokens. Compressed histories cover the entire prompt.
Every layer still gets a completion, including layers with no writes.
"""

import hashlib
import os
from pathlib import Path
from time import perf_counter_ns

import pytest
import torch
from safetensors import safe_open

from models.demos.common.bringup.reference.golden import Golden
from models.demos.common.bringup.testing.harness import device_timeout, mesh_parametrize, spec
from models.demos.common.prefill.runners.layer_completion_ring_writer import LayerCompletionSink
from models.demos.deepseek_v41_flash_d_p.tests.bringup.contract import caches as C
from models.demos.deepseek_v41_flash_d_p.tests.bringup.contract import server_rules as R

pytestmark = device_timeout(spec())


def _check_instance(runtime, layers):
    model = runtime.model
    assert model.serving_load == "prefill" and model.loaded_skip == "decode"
    assert layers == list(range(40)) and set(model.decoder) == set(range(20, 40))
    assert {i: b.part for i, b in model.blocks.items()} == {**dict.fromkeys(range(20), "full"), 20: "kv"}


def _prepare(mesh_device, monkeypatch, *, capacity=61440):
    if mesh_device is None:
        pytest.skip("device test")
    import json

    root = Path(R._spec().hf_dir)
    index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    name = "layers.1.hc_attn_scale"
    with safe_open(root / index[name], framework="pt") as f:
        assert (
            hashlib.sha256(f.get_tensor(name).view(torch.uint8).numpy()).hexdigest()
            == "c64ba77478e3624fe91a69b078839ff2accb8e6b4abb2e843b82a8857a8f8ae9"
        )
    golden = Golden.for_rung(R._spec(), "s56320")
    ids = golden.tokens().numpy()
    assert len(ids) == 56320 and R.CHUNK == 5120
    # Ratio-two compression over 32 owners requires a multiple of 2048 tokens.
    # The short fixture reserves one extra chunk to give each owner whole 32-row tiles.
    monkeypatch.setattr(R, "MAX_SEQ", capacity)
    monkeypatch.setattr(R, "GOLDEN_RUNG", "s56320")
    layers = C.served_prefix()
    _, runtime, kv = C.build(mesh_device, layers, 2)
    _check_instance(runtime, layers)
    return golden, ids, layers, runtime, kv


def _differences(before, after):
    """Summarize changed records without letting pytest expand multi-MiB byte strings."""
    errors = []
    for key in sorted(before.keys() | after.keys()):
        a, b = before.get(key, {}), after.get(key, {})
        changed = [pos for pos in sorted(a.keys() | b.keys()) if a.get(pos) != b.get(pos)]
        if changed:
            pos = changed[0]
            left, right = a.get(pos, b""), b.get(pos, b"")
            diffs = [i for i, (x, y) in enumerate(zip(left, right)) if x != y]
            errors.append(
                f"{key}: {len(changed)} records differ, first {pos}, lengths {len(left)}/{len(right)}, "
                f"changed bytes {len(diffs)}, offsets {diffs[:8]}"
            )
    return errors


@mesh_parametrize
def test_sc1_prefill(mesh_device, tmp_path, monkeypatch):
    import ttnn

    golden, ids, layers, runtime, kv = _prepare(mesh_device, monkeypatch)
    _, kvc, _ = R.harness()
    threshold = R.state_threshold()
    cfgs = C.served_configs(layers)
    path = C.export_table(runtime, kv, mesh_device, str(tmp_path / "sc1.pb"), 40)
    issues = C.table_rules(path, layers, 2)
    assert not issues, issues
    reader = C.TableReader(path, C.device_map(mesh_device, str(tmp_path / "devices.json")))
    view = ttnn.get_memory_view(mesh_device, ttnn.BufferType.DRAM)
    print(
        f"[SC1] 20 + KV, 2 x 61440 slots, {view.total_bytes_allocated_per_bank * view.num_banks} DRAM bytes per chip",
        flush=True,
    )
    received = []
    shipped = {}

    class Sink(LayerCompletionSink):
        def chunk_failed(self, slot_id, pos_start, pos_end):
            pytest.fail(f"Chunk failure in slot {slot_id} [{pos_start}, {pos_end})")

        def layers_completed(self, layer_start, layer_end, slot_id, pos_start, pos_end):
            for layer in range(layer_start, layer_end):
                received.append((layer, slot_id, pos_start, pos_end))
                for cfg in cfgs:
                    if layer in cfg["layers"] and not (cfg.get("snapshot") and layer >= 20):
                        key = (cfg["name"], layer)
                        shipped[key] = reader.records(key[0], slot_id, [layer], pos_start, pos_end)

    runtime.set_layer_completion_sink(Sink())
    # Interleave a different prompt and overwrite a fragment of its first turn.
    # Slot 0 must remain identical to the uninterrupted golden prompt.
    plan = [(0, 0, 5120), (1, 0, 2536), (0, 5120, 10240), (1, 2496, 6072)]
    plan.extend((0, a, a + 5120) for a in range(10240, len(ids), 5120))
    plan.append((1, 0, 31))
    # The source ring holds 192 rows. Rewinding 5120 discards the previous
    # window, so running the last chunk twice gives different starting states.
    # Rebuild from position zero and compare every exported record instead.
    repeat_at = len(plan)
    plan.extend((0, a, a + R.CHUNK) for a in range(0, len(ids), R.CHUNK))
    other = ids[::-1].copy()
    prior = {}
    for request, (slot, start, end) in enumerate(plan):
        received.clear()
        shipped.clear()
        prompt = other if slot else ids
        inp = C.payload_tensor(mesh_device, R.server_payload(prompt[start : start + 5120], start, end))
        runtime.prefill_chunk(
            inp,
            kv,
            slot_id=slot,
            actual_start=start,
            actual_end=end,
            request_id=request,
            last=False,
            global_write_start=start,
            d2h_service=None,
            metadata_msg=None,
        )
        ttnn.synchronize_device(mesh_device)
        assert received == [(layer, slot, start, end) for layer in layers]
        for (name, layer), sent in shipped.items():
            key = name, layer
            reread = reader.records(name, slot, [layer], start, end)
            mismatches = _differences({key: sent}, {key: reread})
            if mismatches:
                pytest.fail(f"Cache changed after acknowledgement for slot {slot} [{start}, {end}): {mismatches}")
        print(f"[SC1] slot {slot} [{start}, {end}) 40 ordered completions, stable cache bytes", flush=True)
        if not slot:
            fingerprints = {
                key: {pos: hashlib.sha256(raw).digest() for pos, raw in records.items()}
                for key, records in shipped.items()
            }
            if request >= repeat_at:
                changed = [
                    key
                    for key in prior[start].keys() | fingerprints.keys()
                    if prior[start].get(key) != fingerprints.get(key)
                ]
                print(f"[SC1] replay {start}, {len(changed)} cache groups changed", flush=True)
                issues.extend(f"replay {start} changed {key}" for key in changed)
                continue
            prior[start] = fingerprints
        for cfg in cfgs:
            name = cfg["name"]
            for layer in cfg["layers"]:
                if cfg.get("snapshot") and layer >= 20:
                    continue
                recs = shipped[name, layer]
                if cfg.get("snapshot"):
                    if slot or end not in (51200, 56320):
                        continue
                    got = C.assemble(recs, cfg, layer, 0, C.SNAP)
                    want = golden.state(layer, at=end)["window_kv"].reshape(C.SNAP, -1)
                else:
                    cap = C.served_end(end)
                    if cap <= start:
                        continue
                    if cfg.get("fp8"):
                        raw, pad = C.valid_and_pad(recs, cfg, layer, start, cap, raw_rows=True)
                        issues.extend(C.fp8_row_failures(raw, pad, cfg, layer, f"slot {slot} end {end}"))
                    if slot:
                        continue
                    got, _ = C.valid_and_pad(recs, cfg, layer, start, cap)
                    a, b = C.rows_of(cfg, start, cap)
                    src = cfg.get("of", {}).get(layer, layer)
                    tensor = "compress_kv" if cfg["kind"] == "compress" else "index_k"
                    want = golden.state(src)[tensor][a:b]
                issues.extend(C.pcc_failures(kvc, cfg, got, want.float().numpy(), layer, threshold, f"end {end}"))
        print(f"[SC1] numerical and format failures so far {len(issues)}", flush=True)
    print(f"[SC1] replica mismatch {reader.replica_mismatch}, issues {len(issues)}", flush=True)
    if reader.replica_mismatch:
        pytest.fail(f"Replica mismatch: {str(reader.replica_detail[:3])[:600]}")
    if issues:
        pytest.fail("\n".join(issues[:30]))


@mesh_parametrize
def test_sc1_host_timing(mesh_device, monkeypatch):
    """In-process producer and synchronous host acknowledgements, without cache inspection.

    Includes input upload. Excludes IPC, external KV consumers and all generation.
    Each repetition replaces the same prompt, with two full warmup prompts.
    """
    import ttnn

    _, ids, layers, runtime, kv = _prepare(mesh_device, monkeypatch)
    payloads = [R.server_payload(ids[a : a + R.CHUNK], a, a + R.CHUNK) for a in range(0, len(ids), R.CHUNK)]
    received = []

    class Sink(LayerCompletionSink):
        def chunk_failed(self, *args, **kwargs):
            pytest.fail(f"chunk failed {args} {kwargs}")

        def layers_completed(self, layer_start, layer_end, slot_id, pos_start, pos_end):
            now = perf_counter_ns()
            received.append((now, layer_start, layer_end, slot_id, pos_start, pos_end))

    runtime.set_layer_completion_sink(Sink())
    for request in range(7):
        ttnn.synchronize_device(mesh_device)
        samples = []
        for i, payload in enumerate(payloads):
            a = i * R.CHUNK
            b = a + R.CHUNK
            received.clear()
            submit = perf_counter_ns()
            inp = C.payload_tensor(mesh_device, payload)
            runtime.prefill_chunk(
                inp, kv, slot_id=0, actual_start=a, actual_end=b, request_id=request, last=False, global_write_start=a
            )
            assert [r[1:] for r in received] == [(k, k + 1, 0, a, b) for k in layers]
            samples.append((submit, received[0][0], received[-1][0]))
        submit, first, done = samples[0]
        last = samples[-1][-1]
        print(
            f"[SC1] host {'warmup' if request<2 else 'sample'} {request} TTFS_ms={(done-submit)/1e6:.3f} "
            f"first_chunk_ack_span_ms={(done-first)/1e6:.3f} "
            f"prompt_tokens_per_s={len(ids)*1e9/(last-submit):.2f} "
            f"steady_tokens_per_s={(len(ids)-R.CHUNK)*1e9/(last-done):.2f} "
            f"chunk_ms={[round((c-a)/1e6,3) for a,_,c in samples]}",
            flush=True,
        )


def _agentic_ids():
    import json

    import numpy as np

    default = Path(os.environ["BRINGUP_ART"]) / "deepseek_v41_flash_d_p/input/texts/agentic_cc.json"
    path = Path(os.getenv("DS41_AGENTIC_IDS", default))
    blob = path.read_bytes()
    digest = hashlib.sha256(blob).hexdigest()
    assert digest == "37ed90880765d117bb9878b8bfc21b3fddbd4a5a97dbc20d835f1a60d934a4da"
    ids = json.loads(blob)["token_ids"]
    token_hash = hashlib.sha256(json.dumps(ids).encode()).hexdigest()
    assert token_hash == "bffdee742ae2d1dffe91f6fde8388d87fc2d47c0cbbbff48a9e4d82d90340eaa"
    return np.asarray(ids), dict(source=path.name, sha256=digest, token_hash=token_hash, token_count=len(ids))


def _fingerprints(reader, layers, capacity, *, window15=None):
    """Read all 20 window snapshots and three separated records of each history owner after timing."""
    out = {}
    for cfg in C.served_configs(layers):
        name = cfg["name"]
        snapshot = cfg.get("snapshot")
        positions = range(0, 128, 32) if snapshot else (0, capacity // 2, capacity - 32)
        for layer in cfg["layers"]:
            if (snapshot and layer >= 20) or layer in cfg.get("of", {}):
                continue
            sha = hashlib.sha256()
            for pos in positions:
                record = reader.record(name, 0, layer, pos)
                assert len(record) == cfg["record_bytes"]
                sha.update(record)
                if snapshot and layer == 15 and window15 is not None:
                    window15[pos] = record
            out[f"{name}:{layer}"] = sha.hexdigest()
    assert not reader.replica_mismatch and len(out) == 28
    return out


def _continuous(mesh, runtime, kv, layers, payloads, mode, warmup):
    import ttnn
    from models.demos.common.bringup.testing.profile import cache_entries

    chunk = R.CHUNK
    received = []
    sink = mode in "AF"
    prestage = mode in "CDE"
    group = 3 if mode in "DE" else 1

    class Sink(LayerCompletionSink):
        def chunk_failed(self, *args, **kwargs):
            pytest.fail(f"chunk failed {args} {kwargs}")

        def layers_completed(self, layer_start, layer_end, slot_id, pos_start, pos_end):
            received.append((perf_counter_ns(), layer_start, layer_end, slot_id, pos_start, pos_end))

    runtime.set_layer_completion_sink(Sink() if sink else None)
    ttnn.synchronize_device(mesh)
    stage = perf_counter_ns()
    staged = [C.payload_tensor(mesh, payload) for payload in payloads] if prestage else []
    if prestage:
        ttnn.synchronize_device(mesh)
    staging_ns = perf_counter_ns() - stage if prestage else 0

    def run(count, offset):
        samples = []
        for i in range(0, count, group):
            received.clear()
            n = min(group, count - i)
            uploaded, returned = [], []
            submit = perf_counter_ns()
            for j in range(i, i + n):
                a, b = j * chunk, (j + 1) * chunk
                inp = staged[j] if prestage else C.payload_tensor(mesh, payloads[j])
                if not prestage:
                    uploaded.append(perf_counter_ns())
                runtime.prefill_chunk(
                    inp,
                    kv,
                    slot_id=0,
                    actual_start=a,
                    actual_end=b,
                    request_id=offset + j,
                    last=False,
                    global_write_start=a,
                )
                returned.append(perf_counter_ns())
            if sink:
                assert [r[1:] for r in received] == [(k, k + 1, 0, a, b) for k in layers]
                end = received[-1][0]
            else:
                ttnn.synchronize_device(mesh)
                end = perf_counter_ns()
                assert not received
            samples.append(
                dict(
                    start=i * chunk,
                    count=n,
                    submit_ns=submit,
                    upload_end_ns=uploaded,
                    return_ns=returned,
                    end_ns=end,
                    ack_ns=[r[0] for r in received],
                )
            )
            if (i + n) % 48 == 0 or i + n == count:
                print(f"[SC1] {mode} {i+n}/{count} chunks", flush=True)
        return samples

    try:
        warm = run(warmup, 0)
        before = cache_entries(mesh)
        samples = run(len(payloads), warmup)
        after = cache_entries(mesh)
        assert sum(s["count"] for s in samples) == len(payloads)
        return dict(
            phase="continuous",
            slot=0,
            group=group,
            sink=sink,
            prestaged=prestage,
            staging_ns=staging_ns,
            warmup=warm,
            samples=samples,
            cache_entries=[before, after],
        )
    finally:
        runtime.set_layer_completion_sink(None)
        for tensor in staged:
            ttnn.deallocate(tensor)


def _sparse_points(mesh, runtime, kv, ids):
    """PL.10 serving timing protocol on a separate slot. Incomplete history precludes checking outputs."""
    import ttnn
    from models.demos.common.bringup.testing.profile import cache_entries

    runtime.set_layer_completion_sink(None)
    model, chunk = runtime.model, R.CHUNK
    saved = model.state

    def make(start):
        return C.payload_tensor(mesh, R.server_payload(ids[start : start + chunk], start, start + chunk))

    def go(inp, start):
        try:
            runtime.prefill_chunk(
                inp, kv, slot_id=1, actual_start=start, actual_end=start + chunk, global_write_start=None
            )
        finally:
            model.state = saved

    def run(p):
        begin = perf_counter_ns()
        prev = make(p - chunk)
        try:
            go(prev, p - chunk)
            model.sync()
        finally:
            ttnn.deallocate(prev)
        stage = perf_counter_ns()
        inputs = [make(p + j * chunk) for j in range(3)]
        returned = []
        try:
            model.sync()
            submit = perf_counter_ns()
            for j, inp in enumerate(inputs):
                go(inp, p + j * chunk)
                returned.append(perf_counter_ns())
            model.sync()
            end = perf_counter_ns()
        finally:
            for inp in inputs:
                ttnn.deallocate(inp)
        return dict(
            start=p,
            count=3,
            predecessor_ns=stage - begin,
            staging_ns=submit - stage,
            submit_ns=submit,
            return_ns=returned,
            end_ns=end,
            ms_per_chunk=round((end - submit) / 3e6, 1),
        )

    points = {}
    for p in (51200, 131072, 139264, 262144, 524288, 786432, 1024000):
        warm = [run(p) for _ in range(2)]
        before = cache_entries(mesh)
        samples = [run(p) for _ in range(10)]
        after = cache_entries(mesh)
        wall = sorted(s["ms_per_chunk"] for s in samples)[5]
        new = after - before if None not in (before, after) else None
        points[p] = dict(
            warmup=warm, samples=samples, cache_entries=[before, after], new_programs=new, upper_middle_ms=wall
        )
        print(f"[SC1] G sparse p={p} {wall} ms/chunk, new programs={new}", flush=True)
    return dict(phase="sparse_spots", slot=1, group=3, sink=False, prestaged=True, points=points)


@pytest.mark.skipif("DS41_PROBE_RAW" not in os.environ, reason="Dedicated eager SC1 benchmark")
@mesh_parametrize
def test_sc1_host_probes(mesh_device, monkeypatch, tmp_path):
    """Vary host completion, uploading and sync frequency while keeping DJ serving unchanged."""
    import json
    import subprocess

    from safetensors.torch import load

    destination = Path(os.environ["DS41_PROBE_RAW"])
    assert not destination.exists()
    source = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    path = Path(os.environ["FLASH_SC1_PROBE_IDS"])
    blob = path.read_bytes()
    digest = hashlib.sha256(blob).hexdigest()
    assert digest == "8dc397f07678eaa1e530718d09fcd6653e7fc0c2d0ca227e245870c5dda194e7"
    count, warmup = 204, 10
    capacity = count * R.CHUNK
    assert capacity == 1044480 and capacity % 2048 == 0
    modes = os.getenv("DS41_SYNC_MODES", "ABCDEFG")
    assert modes and modes == "".join(m for m in "ABCDEFG" if m in modes)
    warm_repeat = os.getenv("DS41_SYNC_WARM_REPEAT", "0")
    assert warm_repeat in ("0", "1")
    if warm_repeat == "1":
        assert modes == "ABCDEFG"
    wiki = load(blob)["token_ids"][:capacity].numpy()
    agentic, provenance = _agentic_ids()
    for ids in (wiki, agentic):
        assert len(ids) >= capacity and ids.ndim == 1 and ids.min() >= 0 and ids.max() < 129280
    assert os.environ["DS41_ENGRAM_TABLE"] == "resident"
    _, _, layers, runtime, kv = _prepare(mesh_device, monkeypatch, capacity=capacity)
    assert runtime.config.max_seq_len == capacity and runtime.config.num_users == 2
    assert not runtime.config.use_trace and runtime.direct is None and runtime._d2h is None

    raw = dict(
        revision=source,
        source=path.name,
        sha256=digest,
        agentic=provenance,
        chunk_size=R.CHUNK,
        max_seq_len=capacity,
        num_users=2,
        trace=False,
        warmup_chunks=warmup,
        ids_async=runtime._ids_async(),
        modes=modes,
        variants={},
    )

    def save():
        partial = destination.with_suffix(".partial")
        partial.write_text(json.dumps(raw, allow_nan=False) + "\n")
        partial.replace(destination)

    def continuous(mode, warm):
        ids = agentic if mode == "E" else wiki
        payloads = [R.server_payload(ids[a : a + R.CHUNK], a, a + R.CHUNK) for a in range(0, capacity, R.CHUNK)]
        result = _continuous(mesh_device, runtime, kv, layers, payloads, mode, warm)
        result["source"] = provenance["source"] if mode == "E" else path.name
        return result

    reader = None
    mismatches = {}
    order = modes
    windows = {}
    if warm_repeat == "1":
        order = raw["order"] = ["A", "B", "B2", "C", "D", "E", "E2", "F", "G"]
        raw["mismatches"] = mismatches
        raw["precondition"] = {}
        for mode in "BE":
            print(f"[SC1] precondition {mode}", flush=True)
            raw["precondition"][mode] = continuous(mode, 0)
            save()
    for label in order:
        mode = label[0]
        if mode == "G":
            raw["variants"][mode] = dict(
                source=provenance["source"], **_sparse_points(mesh_device, runtime, kv, agentic)
            )
            save()
            continue
        if warm_repeat == "1":
            print(f"[SC1] measure {label}", flush=True)
        result = raw["variants"][label] = continuous(mode, warmup)
        if mode == "A":
            for key, field in (("producer_ns", "samples"), ("warmup_ns", "warmup")):
                raw[key] = [(r["submit_ns"], r["ack_ns"]) for r in result[field]]
        save()
        if reader is None:
            table = C.export_table(runtime, kv, mesh_device, str(tmp_path / "sc1.pb"), 40)
            reader = C.TableReader(table, C.device_map(mesh_device, str(tmp_path / "devices.json")))
        window = {}
        records = result["records"] = _fingerprints(reader, layers, capacity, window15=window)
        if warm_repeat == "1":
            assert sorted(window) == [0, 32, 64, 96]
            first = {"B2": "B", "E2": "E", "F": "A"}.get(label)
            if first:
                result["window15"] = dict(
                    reference=first,
                    record_bytes=len(window[0]),
                    changed_bytes={
                        pos: sum(a != b for a, b in zip(windows[first][pos], record)) for pos, record in window.items()
                    },
                )
            elif mode in "ABE":
                windows[label] = window
        reference = mode if label != mode else "A"
        if label != reference and reference in raw["variants"]:
            baseline = raw["variants"][reference]["records"]
            different = [k for k in records if records[k] != baseline[k]]
            print(f"[SC1] {label} changed {len(different)}/28 sampled records vs {reference}", flush=True)
            if bool(different) != (label == "E"):
                mismatches[label] = different
        save()
    assert not mismatches, mismatches
