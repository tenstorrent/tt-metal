# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Qualify loaded Flash stages, D2D transfer and the merged migration table under tt-run."""

import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file

import ttnn
from models.demos.common.prefill.prefill_chunk import EMPTY_CHUNK, PrefillChunk, forward_metadata_words
from models.demos.common.prefill.runners import prefill_runner as runner
from models.demos.common.prefill.runners.migration import allgather_kv_stage_layouts
from models.demos.common.prefill.runners.stage_layout import StageLayout
from models.demos.deepseek_v3_d_p.tt.moe_block.moe_block_ffn import release_blocks
from models.demos.nemochonk_flash_422b_a24b_preview.scripts.compare_replays import metrics
from models.demos.nemochonk_flash_422b_a24b_preview.tests.layers.resident_replay import first_chunk_streams
from models.demos.nemochonk_flash_422b_a24b_preview.tests.layers.test_resident import _memory, isolate
from models.demos.nemochonk_flash_422b_a24b_preview.tests.mesh import check_worker_l1
from models.demos.nemochonk_flash_422b_a24b_preview.tests.pipeline.replay import (
    TAIL_LENGTH,
    TAIL_SEED,
    check_exact_tail,
    checked_tail_replay,
    live_tail_planes,
    run_exact_tail,
)
from models.demos.nemochonk_flash_422b_a24b_preview.tests.validation_head import validation_params
from models.demos.nemochonk_flash_422b_a24b_preview.tt.model_config import FlashConfig
from models.demos.nemochonk_flash_422b_a24b_preview.tt.stage import CHUNK


@pytest.mark.timeout(25200)
def test_blaze(tmp_path, monkeypatch):
    if not ttnn.distributed_context_is_initialized():
        ttnn.init_distributed_context()
    assert int(ttnn.distributed_context_get_size()) == 2
    rank = int(ttnn.distributed_context_get_rank())
    p = validation_params(rank, use_trace=os.getenv("M5_TIMED_TRACE") == "1")
    adapter = runner.ADAPTER
    assert adapter.name == "mistral_5_flash" and p.num_users == FlashConfig.MAX_USERS
    cfg = adapter.load_hf_config()
    cfg.max_seq_len = p.max_seq_len
    root = Path(os.environ["M5_GOLDEN"])
    tokens = json.loads((root / "manifest.json").read_text())["tokens"][:CHUNK]
    width = p.forward_chunks
    chunks = [PrefillChunk(p.num_users - 1 - i, 0, len(tokens)) for i in range(width)]

    prompts = []
    root_real = os.getenv("M5_REAL_REPLAY")
    held_out = os.getenv("M5_HELD_OUT_REPLAY")
    held_out_stored = os.getenv("M5_HELD_OUT_STORED_REPLAY")
    if held_out_stored and not held_out:
        raise ValueError("Held-out stored replay requires M5_HELD_OUT_REPLAY")
    if held_out and not root_real:
        raise ValueError("Held-out replay requires M5_REAL_REPLAY")
    stored_root = os.getenv("M5_STORED_REPLAY")
    tail = os.getenv("M5_REPLAY_TAIL_CHUNKS")
    tail = int(tail) if tail is not None else None
    if (stored_root or tail is not None) and not root_real:
        raise ValueError("Replay options require M5_REAL_REPLAY")
    if root_real:
        from models.demos.nemochonk_flash_422b_a24b_preview.scripts.stored_replay import checkpoint_replay
        from models.demos.nemochonk_flash_422b_a24b_preview.tests.pipeline.replay import ReplayCase, held_out_case

        stored = Path(stored_root) if stored_root else None
        original, digests = checkpoint_replay(Path(root_real), stored, vars(cfg), layer_tail_chunks=tail)
        text, size = original["tokens"], original["chunk_size"]
        if size != CHUNK or not text or len(text) % CHUNK:
            raise ValueError("The replay must use full 2,560-token chunks")
        prompts.append(ReplayCase(Path(root_real), text, stored, tail))
        if held_out:
            prompts.append(
                held_out_case(
                    prompts[0],
                    held_out,
                    held_out_stored,
                    vars(cfg),
                    digests=digests,
                )
            )
        print(f"Flash prompt set count={len(prompts)} trace={int(p.use_trace)}", flush=True)
    if p.use_trace:
        monkeypatch.setattr(runner, "_TRACE_REGION_SIZE", 256 << 20)
    with runner._runner_mesh(rank, 2) as mesh:
        check_worker_l1(mesh)
        runtime = adapter.build_runtime(mesh_device=mesh, hf_config=cfg, params=p)
        routed = [layer.feed_forward for layer in runtime.model.layers if layer.ffn == "moe"]
        assert len(routed) == 18
        print(f"Flash serving rank={rank} F={width} source=projected layers={len(routed)}")
        state = adapter.allocate_kv_cache(mesh_device=mesh, hf_config=cfg, params=p)
        try:
            check_lanes = width == 4 and os.environ.get("M5_CHECK_F4_LAYERS") == "1"
            if check_lanes:
                print(f"Flash F4 controls enabled rank={rank}")
            failures = isolate(mesh, runtime.model, state, runtime.weights.cfg, prepare_packed=width > 1)
            # Finish collecting checkpoint diagnostics on both ranks before reporting any numerical misses.
            isolated = ttnn.distributed_context_allgather_int(len(failures))
            print(f"Flash isolated failures per rank={isolated}")
            runtime.compile(state)
            _memory(mesh, f"compiled_rank_{rank}")
            l1 = ttnn.get_memory_view(mesh, ttnn.BufferType.L1_SMALL)
            print(
                f"Flash L1_SMALL rank={rank} allocated={l1.total_bytes_allocated_per_bank} free={l1.total_bytes_free_per_bank}"
            )
            layouts = allgather_kv_stage_layouts(mesh, runtime.kv_migration_stages(state), p.mesh_shape)
            if rank == 0:
                path = runtime.build_kv_chunk_table(state, str(tmp_path / "both.pb"), stage_layouts=layouts)
                print("Flash merged table bytes", Path(path).stat().st_size)
            ttnn.distributed_context_barrier()
            planes = adapter.pipeline_activation_planes(26)
            incoming, outgoing = runner.build_d2d_pipeline_endpoints(
                mesh, StageLayout.single_host(2), rank, width * CHUNK, 5632, planes, planes
            )
            inbound, outbound = runner.D2DBoundary(incoming), runner.D2DBoundary(outgoing)
            completed = []
            sink = SimpleNamespace(layers_completed=lambda *a: completed.append(a))
            replaying = False
            persistent = None
            saved = []
            probes = {}
            picks = {}
            last = p.first_layer_idx + 25
            composer = ttnn.ConcatMesh2dToTensor(mesh, mesh_shape=(4, 4), dims=(2, 3))

            def observe(layer, streams):
                if check_lanes:
                    # Synchronous first-chunk diagnostic only. Compare each lane
                    # with lane zero before the next layer amplifies differences.
                    values = ttnn.to_torch(streams, mesh_composer=composer)
                    lanes = first_chunk_streams(values, width, len(tokens))
                    ref = lanes[0].double()
                    scale = ref.norm().clamp_min(1e-12)
                    for lane, rows in enumerate(lanes[1:], 1):
                        delta = rows.double() - ref
                        changes = int(delta.count_nonzero())
                        error = float(delta.norm() / scale)
                        print(f"Flash lane spread layer={layer} lane={lane} changed={changes} NRMSE={error:.9g}")
                        if changes:
                            failures.append(("spread", layer, lane, changes))
                if len(tokens) <= 32:
                    # Capture lane zero. The next MoE reuses the persistent routing
                    # rows, so copy the IDs before returning control to the stage.
                    current = runtime.model.layers[layer - p.first_layer_idx]
                    if current.ffn == "moe":
                        head = current.feed_forward._block(width * CHUNK, width).last_head
                        words = ttnn.to_torch(ttnn.get_device_tensors(head.routing_rows)[0])
                        ids = words.reshape(-1, 20)[: len(tokens), :10].long() & 65535
                        picks[layer] = current.feed_forward.checkpoint_ids[ids]
                    probes[layer] = ttnn.slice(streams, [0, 0, 0, 0], [1, 1, 32, 4224])
                if layer == last:
                    saved.append(streams)

            inputs_for_trace = []

            def prepare(batch, token_rows, *, index=0):
                meta = runner._meta_from_words(forward_metadata_words(batch, width))
                x = runtime.make_forward_input(token_rows, [c.actual_start for c in batch]) if rank == 0 else None
                if replaying and rank == 0:
                    # Recorded writes can reuse a later allocation. Keep every queued input
                    # alive at its own address from before capture until the stream drains.
                    tokens, record = inputs_for_trace[index]
                    ttnn.copy(x, tokens)
                    runner._fill_send_record(record, meta)
                    x, meta["device"] = tokens, record
                return batch, meta, x

            def step(index, batch, meta, x, retain=None):
                runner._lease_grant_receive(inbound)
                if rank == 1:
                    sockets = runner.SocketBuffers(None, tokens=persistent)
                    x, extras, meta = runner._d2d_recv(incoming, sockets)
                    assert not extras and meta["chunks"] == batch
                else:
                    sockets = runner.SocketBuffers(meta.get("device"), tokens=persistent)
                runner._lease_reclaim(inbound, outbound)
                if retain is not None:
                    retain.append(x)
                compute_start = perf_counter()
                if p.use_trace and not replaying:
                    # Only the eager diagnostic needs a private forward while capture
                    # is pending. The normal path must use Blaze's socket handoff.
                    y = runtime._run(x, state, meta["chunks"], None, None)
                    if rank == 0:
                        runner._d2d_send(outgoing, y, rank, meta)
                        outgoing.release_fabric_links()
                else:
                    if replaying and rank == 0:
                        ttnn.copy(x, persistent)
                        x = persistent
                    runner._compute_and_send(runtime, state, rank, index, x, meta, outbound, sockets)
                if rank == 0:
                    runner._lease_reclaim(inbound, outbound)
                ttnn.synchronize_device(mesh)
                return perf_counter() - compute_start

            def run_stream(requests, label=None, *, clocks=None):
                # Only fence the two ranks at the edges of a stream. While rank
                # one consumes a forward, rank zero can compute the next one.
                ttnn.synchronize_device(mesh)
                ttnn.distributed_context_barrier()
                start = perf_counter()
                arrivals, stage = [], []
                for index, request in enumerate(requests):
                    stage.append(step(index, *request))
                    arrivals.append(perf_counter() - start)
                ttnn.distributed_context_barrier()
                elapsed = perf_counter() - start
                if clocks is not None:
                    clocks.append(dict(stage=stage, arrivals=arrivals, elapsed=elapsed))
                if label is not None:
                    count = sum(c.actual_end - c.actual_start for batch, *_ in requests for c in batch)
                    prefix = "trace-" if replaying else ""
                    print(
                        f"Flash pipeline rank={rank} case={prefix}{label} forwards={len(stage)} tokens={count} "
                        f"wall_ms={elapsed*1e3:.3f} tokens_per_second={count/elapsed:.2f} "
                        f"stage_median_ms={median(stage)*1e3:.3f} first_ms={arrivals[0]*1e3:.3f} "
                        f"completion_ms={[round(1000*t,2) for t in arrivals]}"
                    )
                return elapsed

            def tail_stream():
                # Retain only the last input to stage 1. Read it after the stream drains and before reusing the socket.
                received = []

                def prepare_tail(batch, rows, *, index):
                    request = prepare(batch, rows, index=index)
                    if rank == 1 and batch[-1].actual_end == TAIL_LENGTH:
                        return (*request, received)
                    return request

                run_exact_tail(runtime, prompts[-1], prepare_tail, run_stream, replaying=replaying)
                if rank == 1:
                    (planes,) = received
                    return live_tail_planes(ttnn.to_torch(planes, mesh_composer=composer), width)

            def forward(batch, token_rows):
                return run_stream([prepare(batch, token_rows)])

            runtime._on_layer_hidden = observe
            ids = (tokens * ((CHUNK + len(tokens) - 1) // len(tokens)))[:CHUNK]
            # The diagnostic uses synchronous host observation. Keep the timed
            # capture free of per-layer barriers and collect production acks separately.
            if p.use_trace:
                with monkeypatch.context() as ctx:
                    ctx.setattr(runtime, "_layer_completion_sink", sink)
                    forward(chunks, [ids] * width)
            else:
                runtime.set_layer_completion_sink(sink)
                forward(chunks, [ids] * width)
                runtime.set_layer_completion_sink(None)
            runtime._on_layer_hidden = None
            for index, probe in probes.items():
                rows = ttnn.to_torch(probe, mesh_composer=composer)
                rows = rows.reshape(-1, 4, 3, 1408)[: len(tokens)].transpose(1, 2).reshape(-1, 5632).float()
                record = load_file(root / f"0-L{index}.safetensors")
                target = record["out"].float()
                if index in picks:
                    ids = picks[index]
                    matched = int((record["router"].gather(1, ids) > 0).sum())
                    print(f"Flash routes layer={index} matched={matched} picks={ids.numel()}")
                result = metrics(rows, target)
                pcc, error = result["pcc"], result["nrmse"]
                print(f"Flash chain layer={index} PCC={pcc:.7f} NRMSE={error:.7f}")
            assert completed == [
                (i, i + 1, c.slot_id, 0, len(tokens)) for i in range(p.first_layer_idx, last + 1) for c in chunks
            ]
            out = ttnn.to_torch(saved[0], mesh_composer=composer)
            actual = first_chunk_streams(out, width, len(tokens)).reshape(width, -1, 5632).float()
            expected = load_file(root / f"0-L{last}.safetensors")["out"].float()
            for i, part in enumerate(actual):
                result = metrics(part, expected)
                pcc, error = result["pcc"], result["nrmse"]
                print(f"Flash rank={rank} lane={i} checkpoint PCC={pcc:.7f} NRMSE={error:.7f}")
                if not (pcc >= 0.99 and error <= 0.10):
                    failures.append((i, pcc, error))

            # Optional timed path uses full chunks without diagnostics or host
            # completion callbacks. The timer excludes H2D and includes the seam,
            # device fences and the completion barrier. No pipeline overlap.
            runs = int(os.getenv("M5_EAGER_TIMING_RUNS", "0"))

            def measure():
                path = "trace" if replaying else "eager"
                generator = torch.Generator().manual_seed(838)
                inputs = torch.randint(cfg.vocab_size, (width, CHUNK), generator=generator).tolist()
                for mode in ["A"] if width == 1 else ["AAAA", "AAAB", "AABB", "AABC", "ABCD"]:
                    batch = []
                    for i, letter in enumerate(mode):
                        start = mode[:i].count(letter) * CHUNK
                        batch.append(PrefillChunk(ord(letter) - ord("A"), start, start + CHUNK))
                    forward(batch, inputs)
                    seconds = [forward(batch, inputs) for _ in range(runs)]
                    if rank == 0:
                        ms = median(seconds) * 1000
                        rate = width * CHUNK * 1000 / ms
                        print(f"Flash {path} mode={mode} median_ms={ms:.3f} tokens_per_second={rate:.2f} runs={runs}")
                    if mode in ("A", "AAAA", "ABCD") and runs > 1:
                        stream = [prepare(batch, inputs, index=i) for i in range(runs + 1)]
                        run_stream(stream, label=mode)
                if os.environ.get("M5_LONG_TIMING") == "1":
                    for length in (7680, 56320):
                        n = length // CHUNK
                        stream = []
                        for first in range(0, n, width):
                            batch = [
                                PrefillChunk(5, j * CHUNK, (j + 1) * CHUNK) if j < n else EMPTY_CHUNK
                                for j in range(first, first + width)
                            ]
                            rows = torch.randint(cfg.vocab_size, (width, CHUNK), generator=generator).tolist()
                            stream.append(prepare(batch, rows, index=len(stream)))
                        run_stream(stream, label=f"cold-{length}")
                        for i in range(runs):
                            run_stream(stream, label=f"warm-{length}-{i}")
                        _memory(mesh, f"post_{length}_rank_{rank}")

            if runs > 0:
                measure()
            if prompts:
                from models.demos.nemochonk_flash_422b_a24b_preview.reference.model import NemoChonkReference
                from models.demos.nemochonk_flash_422b_a24b_preview.tests.pipeline.replay import check_real_prompt

                # Only the DSA value projections need a CPU layer. Reuse the open shards.
                ref = NemoChonkReference(runtime.weights.ckpt, layers=runtime.model.stage.layout.dsa)
            for case in prompts:
                failures.extend(
                    check_real_prompt(
                        mesh,
                        runtime,
                        state,
                        case.root,
                        case.tokens,
                        forward,
                        ref=ref,
                        slot=case.slot,
                        stored_root=case.stored,
                        layer_tail_chunks=case.tail,
                        held_out=case.held_out,
                    )
                )
            if p.use_trace:
                exact_tail = held_out and len(prompts[-1].tokens) >= TAIL_SEED
                if exact_tail:
                    print(f"Flash exact tail plan rank={rank} F={width}", flush=True)
                    expected_planes = tail_stream()
                if rank == 0:
                    if prompts and runs > 0:
                        print(f"Flash stability plan runs={runs}")
                    longest = max(
                        runs + 1,
                        max((-(-len(case.tokens) // (CHUNK * width)) for case in prompts), default=0),
                        -(-56320 // (CHUNK * width)) if runs and os.environ.get("M5_LONG_TIMING") == "1" else 0,
                    )
                    # Reserve full-width socket inputs before capture, including empty trailing lanes.
                    warm = [PrefillChunk(i, 0, CHUNK) for i in range(width)]
                    cold = runner._meta_from_words(forward_metadata_words(warm, width))
                    for _ in range(longest):
                        source = runtime._packed_warm_input(warm)
                        record = runner._device_record(runner._metadata_record_words(cold), mesh)
                        inputs_for_trace.append((source, record))
                runtime.capture_trace(state)
                persistent = runtime.claim_persistent_input()
                replaying = True
                assert persistent is not None
                if runs > 0:
                    measure()
                for case in prompts:
                    from models.demos.nemochonk_flash_422b_a24b_preview.tests.pipeline.replay import (
                        compare_replayed_state,
                    )

                    # Slots 0 and 5 belong to timing. Keep both eager requests intact
                    # and use fresh slots for the two traces on the same resident weights.
                    requests = case.requests(prepare, width=width)
                    label = "held-out" if case.held_out else "text"
                    run_stream(requests, label=label)
                    if runs > 0:
                        from models.demos.nemochonk_flash_422b_a24b_preview.tests.pipeline.stream_profile import (
                            repeat_prompt,
                        )

                        repeat_prompt(runtime, state, rank, requests, run_stream, label=label, runs=runs)
                    compare_replayed_state(
                        runtime, state, case.slot, case.trace_slot, len(case.tokens), held_out=case.held_out
                    )
                if exact_tail:
                    actual_planes = checked_tail_replay(runtime, tail_stream)
                    rows = 0
                    if rank == 1 and torch.isfinite(actual_planes).all():
                        if torch.equal(actual_planes.view(torch.int16), expected_planes.view(torch.int16)):
                            rows = actual_planes.shape[1]
                    # Both ranks must reject a changed seam before either starts reading KV.
                    _, matched = ttnn.distributed_context_allgather_int(rows)
                    assert matched > 0, "Live residual planes at 50,000 tokens differ from eager execution"
                    check_exact_tail(runtime, state, matched)
                _memory(mesh, f"after_trace_rank_{rank}")
            print(f"Flash accuracy rank={rank} failures={len(failures)}")
            counts = ttnn.distributed_context_allgather_int(len(failures))
            assert not any(counts), (counts, failures[:5])
        finally:
            runtime.release_trace()
            # The step closure also references the endpoints through the boundaries.
            # Release every service before _runner_mesh tears down its queues.
            inbound = outbound = incoming = outgoing = None
            release_blocks(mesh)
            runtime.weights.ckpt.close()
