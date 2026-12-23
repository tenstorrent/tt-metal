# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Isolate import-time runner settings from other models in this pytest process."""

import importlib.util
import os
import subprocess
import sys
import uuid
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

MANIFEST = Path(__file__).parents[2] / "tt/runners/manifests/flash41_sc1.json"


def _load(name):
    spec = importlib.util.find_spec(f"models.demos.common.prefill.runners.{name}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@contextmanager
def flash_runner(width=1, capacity=None, *, trace=True):
    with patch.dict(os.environ):
        for key in list(os.environ):
            if key.startswith("PREFILL_") and key not in ("PREFILL_HF_MODEL", "PREFILL_TTNN_CACHE"):
                del os.environ[key]
        os.environ["PREFILL_MANIFEST"] = str(MANIFEST)
        os.environ["PREFILL_USE_TRACE"] = str(int(trace))
        if capacity is not None:
            os.environ["PREFILL_MAX_SEQ_LEN"] = str(capacity)
        if width > 1:
            os.environ["PREFILL_FORWARD_TOKENS_BUDGET"] = str(width * 5120)
        runner = _load("prefill_runner")
        producer = _load("prefill_producer")
        yield runner, producer


def forward_payload(producer, pushes, pools, *, poison):
    """Use the producer's wire order for both padding offsets and layer notifications."""
    rows, mtp, metadata = producer._forward_payload(pushes, pools.__getitem__)
    ordered = producer._partial_runs_last(pushes)
    calls = [(p.slot_id, p.actual_start, p.actual_end) for p in ordered]
    if not poison:
        return (rows, mtp, metadata), calls
    size = producer.CHUNK_SIZE
    masks = []
    starts = []
    for i in range(producer.FORWARD_CHUNKS):
        start = ordered[i].actual_start if i < len(ordered) else 0
        used = ordered[i].actual_end - start if i < len(ordered) else 0
        starts.append(start)
        masks.append([0] * used + [120000 + i] * (size - used))
    poisoned_rows = producer._h2d_forward_rows(masks, starts)
    padding = poisoned_rows != 0
    assert padding.sum() == rows.size - sum(p.actual_end - p.actual_start for p in pushes)
    result = rows.copy()
    result[padding] = poisoned_rows[padding]
    assert ((rows != result) == padding).all()
    return (result, mtp, metadata), calls


def run_shared(runtime, cache, sink, prompts, forwards, *, observe=None, poison=False):
    """Serve through the production H2D socket, traced drain and request loop."""
    mesh = runtime.mesh_device
    with flash_runner(runtime.config.forward_chunks, runtime.config.max_seq_len) as (runner, producer):
        service = runner.build_h2d_service(
            mesh,
            global_spec=runner.make_h2d_spec(runner.GLOBAL_MESH_SHAPE, runner.FORWARD_TOKENS_BUDGET, 0),
            mapper_config=runner.H2D_MAPPER_CONFIG,
            worker_cores=runner.SYNC_WORKER_CORES,
            metadata_size_bytes=runner.H2D_METADATA_SIZE_BYTES,
        )
        sockets = runner.SocketBuffers(
            metadata=runner._make_socket_metadata_buffer(mesh, runner.H2D_METADATA_SIZE_BYTES),
            tokens=runtime.claim_persistent_input(),
        )

        def capture():
            runtime.capture_trace(cache)
            runner._capture_socket_ops(sockets, mesh, runtime, 0, h2d_service=service, d2d_in=None, d2d_out=None)

        pools = [prompt.tolist() for prompt in prompts]

        calls = []
        assert producer.NUM_ACK_LAYERS == 40

        def push(index):
            nonlocal calls
            if index == len(forwards):
                payload = producer._shutdown_payload()
            else:
                pushes = [
                    producer.ChunkPush(slot, start // runner.CHUNK_SIZE, start, end, end)
                    for slot, start, end in forwards[index]
                ]
                payload, calls = forward_payload(producer, pushes, pools, poison=poison)
            producer._push(service, service.payload_size_bytes(), *payload)

        # Keep only one transfer in flight, including the shutdown sentinel.
        # Count model replays separately from the socket drain's own replay.
        index = 0
        forward = runtime.prefill_forward

        def checked_forward(input_tensor, kv_cache, chunks, **kwargs):
            nonlocal index
            assert [(c.slot_id, c.actual_start, c.actual_end) for c in chunks if not c.is_empty] == calls
            selected = runtime.traces[len(calls), runtime._use_dispatch(start for _, start, _ in calls)]
            with (
                patch.object(selected, "replay", wraps=selected.replay) as replay,
                patch.object(runner.ttnn, "execute_trace", wraps=runner.ttnn.execute_trace) as execute,
            ):
                forward(input_tensor, kv_cache, chunks, **kwargs)
                if runtime.overlap is None:
                    replay.assert_called_once_with()
                    execute.assert_called_once()
                else:
                    replay.assert_called_once_with(sync=False)
                    assert execute.call_count == selected.num_segments
            assert [event[1:] for event in sink.events] == [
                (layer, layer + 1, slot, start, end)
                for layer in range(producer.NUM_ACK_LAYERS)
                for slot, start, end in calls
            ]
            sink.events.clear()
            if observe is not None:
                observe(index)
            index += 1
            push(index)

        push(0)
        try:
            with patch.object(runtime, "prefill_forward", checked_forward):
                extents = runner.run_request_loop(
                    runtime,
                    cache,
                    0,
                    1,
                    d2d_rows=0,
                    d2d_width=0,
                    h2d_service=service,
                    before_first_chunk=capture,
                    sockets=sockets,
                )
            assert index == len(forwards)
            service.barrier()
            return extents
        finally:
            sockets.release_traces()


def serve_probes(runtime, cache, prompt_dir, logs):
    """Run the production single-stage service and its device-less producer on separate processes."""
    from .metrics import PROBE_COUNT, WARMUP_CHUNKS

    cfg = runtime.config
    with flash_runner(capacity=cfg.max_seq_len, trace=cfg.use_trace) as (runner, _):
        ttnn = runner.ttnn
        if not ttnn.distributed_context_is_initialized():
            ttnn.init_distributed_context()
        assert int(ttnn.distributed_context_get_size()) == 1
        assert runner.NUM_USERS == cfg.num_users == 2 and runner.FORWARD_CHUNKS == cfg.forward_chunks == 1
        layout = runner.StageLayout.from_env(1)
        service_id = f"flash_{uuid.uuid4().hex}"
        os.environ.update(
            PREFILL_H2D_SERVICE_ID=service_id,
            PREFILL_LAYER_COMPLETION_RING=f"/tt_{service_id}",
            PREFILL_MIGRATION_TABLE_PATH=str(prompt_dir / "table.pb"),
            PREFILL_MIGRATION_DEVICE_MAP_PATH=str(prompt_dir / "map.json"),
        )
        env = dict(
            os.environ,
            PREFILL_NUM_USERS="1",  # One active slot, as in GLM's single-request perf leg.
            PREFILL_TRACE_DIR=str(prompt_dir),
            PREFILL_PRODUCER_CHUNKS=str(PROBE_COUNT),
            PREFILL_PRODUCER_WARMUP_CHUNKS=str(WARMUP_CHUNKS),
            PREFILL_PRODUCER_MAX_REQUESTS="1",
            PREFILL_PRODUCER_DRAIN_ACKS="1",
            PREFILL_H2D_CONNECT_TIMEOUT="120",
            PREFILL_SEND_SHUTDOWN="1",
        )
        # The runner normally waits indefinitely for clients. Bound a blocked socket read
        # even if the producer fails before issuing a shutdown sentinel.
        mesh = runtime.mesh_device
        saved = ttnn.device.GetOperationTimeoutSeconds(mesh)
        runner.CHUNK_TIMEOUT_SECONDS = 0
        runner._armed_op_timeout_seconds = saved or 180
        logs.mkdir()
        with (logs / "producer.log").open("x") as output:
            command = [
                sys.executable,
                "-m",
                "models.demos.common.prefill.runners.prefill_producer",
                "--manifest",
                str(MANIFEST),
            ]
            proc = subprocess.Popen(command, env=env, stdout=output, stderr=subprocess.STDOUT)
            try:
                ttnn.device.SetOperationTimeoutSeconds(mesh, runner._armed_op_timeout_seconds)
                runner._serve_request(runtime, cache, mesh, runtime.checkpoint, layout, 0, True)
                if proc.wait(timeout=60):
                    raise subprocess.CalledProcessError(proc.returncode, command)
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait(timeout=10)
                ttnn.device.SetOperationTimeoutSeconds(mesh, saved)
