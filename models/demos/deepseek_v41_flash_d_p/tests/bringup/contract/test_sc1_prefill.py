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


@pytest.mark.skipif("DS41_PROBE_RAW" not in os.environ, reason="Dedicated eager SC1 benchmark")
@mesh_parametrize
def test_sc1_host_probes(mesh_device, monkeypatch):
    """Run the same 204 full chunks as Flash SC1 and preserve the raw producer clock for its reducer."""
    import json
    import subprocess
    from contextlib import nullcontext

    from safetensors.torch import load

    import ttnn
    from models.demos.deepseek_v41_flash_d_p.tests.bringup.contract.component_clock import PROBES, ComponentClock

    destination = Path(os.environ["DS41_PROBE_RAW"])
    assert not destination.exists()
    source = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    path = Path(os.environ["FLASH_SC1_PROBE_IDS"])
    blob = path.read_bytes()
    digest = hashlib.sha256(blob).hexdigest()
    assert digest == "8dc397f07678eaa1e530718d09fcd6653e7fc0c2d0ca227e245870c5dda194e7"
    # Both the adapter's whole-chunk bound and the compressor's 2048-token
    # alignment hold at exactly 204 chunks. A capacity of 1,048,576 splits a chunk.
    count, warmup = 204, 10
    capacity = count * R.CHUNK
    assert capacity == 1044480 and capacity % 2048 == 0
    ids = load(blob)["token_ids"][:capacity].numpy()
    assert ids.shape == (capacity,) and ids.min() >= 0 and ids.max() < 129280
    _, _, layers, runtime, kv = _prepare(mesh_device, monkeypatch, capacity=capacity)
    assert runtime.config.max_seq_len == capacity and runtime.config.num_users == 2
    assert not runtime.config.use_trace and runtime.direct is None
    payloads = [R.server_payload(ids[a : a + R.CHUNK], a, a + R.CHUNK) for a in range(0, capacity, R.CHUNK)]
    received = []

    class Sink(LayerCompletionSink):
        def chunk_failed(self, *args, **kwargs):
            pytest.fail(f"chunk failed {args} {kwargs}")

        def layers_completed(self, layer_start, layer_end, slot_id, pos_start, pos_end):
            received.append((perf_counter_ns(), layer_start, layer_end, slot_id, pos_start, pos_end))

    runtime.set_layer_completion_sink(Sink())
    ttnn.synchronize_device(mesh_device)
    samples = []
    clock = ComponentClock(mesh_device, runtime.model, received)
    for request in range(warmup + count):
        i = request if request < warmup else request - warmup
        a, b = i * R.CHUNK, (i + 1) * R.CHUNK
        received.clear()
        with clock.measure(i) if request >= warmup and i in PROBES else nullcontext():
            submit = perf_counter_ns()
            inp = C.payload_tensor(mesh_device, payloads[i])
            runtime.prefill_chunk(
                inp, kv, slot_id=0, actual_start=a, actual_end=b, request_id=request, last=False, global_write_start=a
            )
        clock.waits()
        assert [r[1:] for r in received] == [(k, k + 1, 0, a, b) for k in layers]
        samples.append((submit, [r[0] for r in received]))
        if request + 1 == warmup:
            print(f"[SC1] Excluding {warmup} warmup chunks, restarting at zero", flush=True)
        elif request >= warmup and (i + 1) % 32 == 0:
            print(f"[SC1] probes {i+1}/{count}", flush=True)
    raw = dict(
        components=clock.read(),
        revision=source,
        source=path.name,
        sha256=digest,
        chunk_size=R.CHUNK,
        max_seq_len=capacity,
        num_users=runtime.config.num_users,
        trace=runtime.config.use_trace,
        warmup_chunks=warmup,
        warmup_ns=samples[:warmup],
        producer_ns=samples[warmup:],
    )
    with destination.open("x") as f:
        json.dump(raw, f, allow_nan=False)
        f.write("\n")
