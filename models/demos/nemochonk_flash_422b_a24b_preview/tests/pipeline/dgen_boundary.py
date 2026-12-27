# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Drive an existing Flash worker in d-gen's interpreter using its production engine and worker descriptor."""

import argparse
import json
import os
import socket
import tempfile
import time
from pathlib import Path


def worker(path, checkpoint):
    from tt_dynamo import config, descriptor, runtime_config
    from tt_dynamo._tt_dynamo_kv import load_model_descriptor

    raw = load_model_descriptor(str(path))
    if raw["role"] != "prefill" or Path(raw["model"]["id"]).resolve() != checkpoint.resolve():
        raise ValueError("Expected the requested Flash prefill checkpoint")
    if raw["io"]["service_id"] != os.environ["PREFILL_H2D_SERVICE_ID"]:
        raise ValueError("Refusing to attach to a different worker")
    layers = raw["kv"]
    assert (layers["layer_begin"], layers["layer_end"], layers["num_layers"]) == (0, 52, 52)
    assert raw["prefill"]["dense_layer_acks"] and raw["prefill"]["sp_factor"] == 4
    # Standalone worker. Keep the K3.1 recurrent cut and block size. The
    # descriptor supplies all physical geometry and both service endpoints.
    policy = dict(role="prefill", evict_enabled=True, max_seq_len=1 << 20, kv_block_size=64, recurrent_state=True)
    device = dict(kind="device", connect_timeout_ms=30_000, descriptor_path=str(path))
    with tempfile.TemporaryDirectory() as tmp:
        doc = Path(tmp) / "worker.json"
        doc.write_text(json.dumps(dict(runtime=policy, device=device)))
        settings = config.load(str(doc), str(checkpoint))
        settings, _ = descriptor.merge(settings, raw, socket.gethostname())
        config.validate(settings)
        cfg, pipe = runtime_config.build(settings)
    assert (cfg.max_slots, cfg.max_seq_len, cfg.prefill_kv_depth) == (
        int(os.environ["PREFILL_NUM_USERS"]),
        1 << 20,
        1064960,
    )
    assert cfg.chunk_size == 2560 and cfg.max_chunks_per_batch in (1, 4)
    assert cfg.max_chunks_per_batch * cfg.chunk_size == int(os.environ["PREFILL_FORWARD_TOKENS_BUDGET"])
    assert cfg.recurrent_state and cfg.kv_block_size == 64
    return cfg, pipe


def check_retirements(requests, events, max_slots, *, cancel=False):
    """Require one terminal per request and exclusive ownership until its terminal."""
    active = {}
    retired = set()
    used = set()
    cancelled = set()
    if cancel:
        first, *_, replacement, queued = requests
        cancelled = {first, queued}
    for event in events:
        rid, slot, kind = event.request_id, event.slot_id, event.kind.name
        assert rid in requests and rid not in retired, "Unexpected or duplicate event"
        if kind == "ADMITTED":
            assert 0 <= slot < max_slots and slot not in active and rid not in active.values(), "Overlapping ownership"
            if cancel and rid == replacement:
                assert first in retired and slot == 0 and len(used) == max_slots, "Early admission on a full worker"
            if cancel:
                assert rid != queued and (rid != first or slot == 0), "Unexpected slot assignment"
            active[slot] = rid
            used.add(slot)
            continue
        if not cancel or rid != queued:
            assert active.pop(slot, None) == rid, "Terminal for a different owner"
        if rid in cancelled:
            assert kind == "ABORTED", "A cancelled request completed"
        else:
            assert kind == "PREFILL_DONE" and event.position_id == requests[rid], "Incorrect final cut"
        retired.add(rid)
    assert retired == set(requests) and not active and used == set(range(max_slots)), "Missing terminal or slot"
    return sorted(used)


def drive(cfg, pipeline, prompts, *, full_depth=False, cancel=False):
    """Use the tick driver from d-gen's prefill tests. Distinguish queued, submitted and retired work."""
    import tt_engine as te

    count = cfg.max_slots + (2 if cancel else 0)
    if len(prompts) != count or any(not 0 < len(p) <= cfg.max_seq_len for p in prompts):
        raise ValueError("Unexpected prompt count or length")
    if cancel and (full_depth or any(len(p) != 2 * cfg.chunk_size + 1 for p in prompts[: cfg.max_slots])):
        raise ValueError("Cancellation needs two full chunks and a one-token tail in each active slot")
    rt = te.BackendRuntime(cfg, pipeline)
    try:
        rt.event_handle()
        requests = {}
        for tokens in prompts:
            request = te.InferenceRequest()
            request.token_ids = tokens.tolist() if full_depth else tokens
            request.gen.max_new_tokens = 1
            rid = rt.admit(request)
            assert rid not in requests
            requests[rid] = len(tokens)
        events = []
        expected = 2 * len(requests)
        if cancel:
            # The first tick issues one forward, leaving all user slots
            # occupied. Abort the first owner and the last queued request.
            rt.tick()
            observed = rt.telemetry_snapshot()
            assert observed.prefill_forward_chunks_total == cfg.max_chunks_per_batch
            rt.abort(next(iter(requests)))
            rt.abort(next(reversed(requests)))
            expected -= 1  # The queued abort never receives ADMITTED.
        start_ns = time.monotonic_ns()
        deadline = time.monotonic() + (3600 if full_depth else 120)
        next_log = time.monotonic() + 30
        while len(events) < expected:
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Retired only {len(events)} of {expected} events")
            progressed = rt.tick()
            events.extend(rt.drain())
            if full_depth and time.monotonic() >= next_log:
                status = rt.telemetry_snapshot()
                print(
                    f"Flash runtime submitted {status.prefill_forward_chunks_total} chunks, "
                    f"{status.prefill_inflight_chunks} in flight, {len(events)} events",
                    flush=True,
                )
                next_log = time.monotonic() + 30
            if not progressed:
                time.sleep(0.0005)
        elapsed_ns = time.monotonic_ns() - start_ns
        rt.tick()
        assert not rt.drain() and len(events) == expected
        slots = check_retirements(requests, events, cfg.max_slots, cancel=cancel)
        report = rt.telemetry_snapshot()
        assert report.prefill_runner_failed == report.prefill_runner_failure_unmatched == 0
        assert report.prefill_inflight_chunks == report.prefill_slots_queued == 0

        def chunks_for(lengths):
            return sum((n + cfg.chunk_size - 1) // cfg.chunk_size for n in lengths)

        # Admission includes the entire first prompt. Submission includes
        # only its first chunk. Neither includes the queued cancellation.
        sizes = list(requests.values())
        if cancel:
            sizes.pop()
        assert report.prefill_request_chunks_total == chunks_for(sizes)
        assert report.prefill_prompt_tokens_prefilled_total == sum(sizes)
        if cancel:
            sizes[0] = cfg.chunk_size
        chunks, tokens = chunks_for(sizes), sum(sizes)
        assert report.prefill_forward_chunks_total == chunks and report.prefill_chunk_tokens_total == tokens
        forwards = report.prefill_forwards_total
        capacity = forwards * cfg.chunk_size * cfg.max_chunks_per_batch
        assert report.prefill_pad_tokens_total == capacity - tokens
        result = dict(slots=slots, tokens=tokens, chunks=chunks, forwards=forwards, padding=capacity - tokens)
        if cancel:
            result.update(aborted=2, retired=cfg.max_slots)
        if full_depth:
            result["full_depth_ns"] = elapsed_ns
        return result
    finally:
        rt.stop()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompts", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("--mock", action="store_true", help="Exercise descriptor and admission offline")
    parser.add_argument("--cancel", action="store_true", help="Abort one active and one queued request")
    args = parser.parse_args()
    cfg, pipeline = worker(Path(os.environ["PREFILL_MODEL_DESCRIPTOR_PATH"]), Path(os.environ["PREFILL_HF_MODEL"]))
    if args.mock:
        import tt_engine as te

        pipeline = te.mock_prefill_pipeline(
            completions_per_chunk=52, auto_ack=True, sp_factor=4, chunk_occupancy_us=2000 if args.cancel else 0
        )
    elif os.getenv("M5_LIVE_BOUNDARIES") != "1" or os.getenv("TT_METAL_MOCK_CLUSTER_DESC_PATH"):
        raise RuntimeError("Requires a dedicated live Flash worker")
    full_depth = args.prompts.suffix == ".npy"
    if full_depth:
        import numpy as np

        # Map one compact file and convert just one slot at a time for nanobind.
        prompts = np.load(args.prompts, mmap_mode="r", allow_pickle=False)
        if prompts.shape != (cfg.max_slots, cfg.max_seq_len) or prompts.dtype != np.uint32:
            raise ValueError("Expected a full-depth uint32 array for all slots")
    else:
        prompts = json.loads(args.prompts.read_text())
    result = drive(cfg, pipeline, prompts, full_depth=full_depth, cancel=args.cancel)
    if full_depth:
        elapsed_ns = result.pop("full_depth_ns")
        if not args.mock:
            print(f"Flash runtime full_depth_ns={elapsed_ns}", flush=True)
    with args.report.open("x") as out:
        json.dump(dict(result, live=not args.mock), out)


if __name__ == "__main__":
    main()
