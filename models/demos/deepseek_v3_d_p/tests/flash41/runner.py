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
def flash_runner(width=1):
    with patch.dict(os.environ):
        for key in list(os.environ):
            if key.startswith("PREFILL_") and key not in ("PREFILL_HF_MODEL", "PREFILL_TTNN_CACHE"):
                del os.environ[key]
        os.environ["PREFILL_MANIFEST"] = str(MANIFEST)
        if width > 1:
            os.environ["PREFILL_FORWARD_TOKENS_BUDGET"] = str(width * 5120)
        runner = _load("prefill_runner")
        producer = _load("prefill_producer")
        yield runner, producer


def run_shared(runtime, cache, sink, prompts, calls):
    """Serve through the production H2D socket, traced drain and request loop."""
    mesh = runtime.mesh_device
    with flash_runner() as (runner, producer):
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
        # Four transfers fit the service FIFO, even with separate metadata pages.
        assert len(calls) == 3
        for slot, start, end in calls:
            push = producer.ChunkPush(slot, start // runner.CHUNK_SIZE, start, end, end)
            producer._push(service, service.payload_size_bytes(), *producer._forward_payload([push], pools.__getitem__))
        producer._push(service, service.payload_size_bytes(), *producer._shutdown_payload())
        try:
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
            assert [event[1:] for event in sink.events] == [
                (layer, layer + 1, slot, start, end)
                for slot, start, end in calls
                for layer in range(producer.NUM_ACK_LAYERS)
            ]
            service.barrier()
            return extents
        finally:
            sockets.release_traces()
