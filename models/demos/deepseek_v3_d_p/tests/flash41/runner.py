# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Isolate import-time runner settings from other models in this pytest process."""

import importlib.util
import os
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
def flash_runner(width=1, capacity=None):
    with patch.dict(os.environ):
        for key in list(os.environ):
            if key.startswith("PREFILL_") and key not in ("PREFILL_HF_MODEL", "PREFILL_TTNN_CACHE"):
                del os.environ[key]
        os.environ["PREFILL_MANIFEST"] = str(MANIFEST)
        if capacity is not None:
            os.environ["PREFILL_MAX_SEQ_LEN"] = str(capacity)
        if width > 1:
            os.environ["PREFILL_FORWARD_TOKENS_BUDGET"] = str(width * 5120)
        runner = _load("prefill_runner")
        producer = _load("prefill_producer")
        yield runner, producer


def run_shared(runtime, cache, sink, prompts, forwards, *, observe=None):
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

        def push(index):
            if index == len(forwards):
                payload = producer._shutdown_payload()
            else:
                pushes = [
                    producer.ChunkPush(slot, start // runner.CHUNK_SIZE, start, end, end)
                    for slot, start, end in forwards[index]
                ]
                payload = producer._forward_payload(pushes, pools.__getitem__)
            producer._push(service, service.payload_size_bytes(), *payload)

        # Keep only one transfer in flight, including the shutdown sentinel.
        # Count model replays separately from the socket drain's own replay.
        index = 0
        forward = runtime.prefill_forward

        def checked_forward(*args, **kwargs):
            nonlocal index
            with patch.object(runner.ttnn, "execute_trace", wraps=runner.ttnn.execute_trace) as replay:
                forward(*args, **kwargs)
                calls = forwards[index]
                replay.assert_called_once_with(mesh, runtime.traces[len(calls)], cq_id=0, blocking=False)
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
