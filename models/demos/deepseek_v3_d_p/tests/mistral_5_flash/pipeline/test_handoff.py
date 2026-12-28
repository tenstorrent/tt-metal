# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Check the live producer and optionally drive the worker with an external d-gen client."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.model_config import FlashConfig
from models.demos.deepseek_v3_d_p.tt.mistral_5_flash.stage import CHUNK, DEPTH


def _shutdown_worker(producer):
    import ttnn

    # d-gen detaches from its endpoints. The dedicated test owns final shutdown.
    service = ttnn.H2DStreamService.connect(os.environ["PREFILL_H2D_SERVICE_ID"], timeout_ms=30_000)
    print("Flash sending SHUTDOWN sentinel", flush=True)
    producer._push(service, service.payload_size_bytes(), *producer._shutdown_payload())
    service.barrier()


def _write_full_depth(path, slots):
    import numpy as np

    from models.demos.common.prefill.tests.producer_inputs import slot_tokens

    prompts = np.lib.format.open_memmap(path, mode="w+", dtype=np.uint32, shape=(slots, DEPTH))
    positions = np.arange(DEPTH, dtype=np.uint32)
    for slot in range(slots):
        prompts[slot] = slot_tokens(slot, positions)
    prompts.flush()


def _drive_runtime(python, directory, producer, width, batches, lengths):
    """Run d-gen in its own environment. Never put a second consumer on the completion ring."""
    root = Path(os.environ["TT_D_GEN_HOME"])
    paths = [root / "bindings/python", root / "adapters/dynamo"]
    result = directory / "result.json"
    full = os.getenv("M5_RUNTIME_FULL_DEPTH") == "1"
    cancel = os.getenv("M5_RUNTIME_CANCEL") == "1"
    if full and cancel:
        raise ValueError("Choose one runtime workload per connection")
    extra = {}
    n = len(lengths)
    if cancel:
        import numpy as np

        from models.demos.common.prefill.tests.producer_inputs import slot_tokens

        # Submit two excess requests. Only the first one should ever own a slot.
        prompts = [slot_tokens(i, np.arange(size)).tolist() for i, size in enumerate((2 * CHUNK + 1,) * n + (65, 33))]
        requests = directory / "requests.json"
        requests.write_text(json.dumps(prompts))
        lengths = (CHUNK,) + (2 * CHUNK + 1,) * (n - 1) + (65,)
        chunks = 1 + 3 * (n - 1) + 1
        forwards = (chunks + width - 1) // width
        extra = dict(aborted=2, retired=n)
    elif full:
        if n != FlashConfig.MAX_USERS:
            raise ValueError("Full-depth qualification requires all configured user slots")
        lengths = (DEPTH,) * n
        requests = directory / "requests.npy"
        _write_full_depth(requests, n)
        chunks = n * ((DEPTH + CHUNK - 1) // CHUNK)
        forwards = chunks // width
    else:
        requests = directory / "requests.json"
        traces = os.environ["PREFILL_PRODUCER_SLOT_TRACES"].split(",")
        prompts = [list(producer.load_trace_token_ids(Path(t))) for t in traces]
        assert tuple(map(len, prompts)) == lengths
        requests.write_text(json.dumps(prompts))
        chunks = sum(not c.is_empty for forward, _ in batches for c in forward)
        forwards = len(batches)
    try:
        subprocess.run(
            [python, os.environ["M5_DGEN_BOUNDARY"], str(requests), str(result)] + (["--cancel"] if cancel else []),
            env=dict(
                os.environ,
                PYTHONPATH=os.pathsep.join(map(str, paths)),
                M5_LIVE_BOUNDARIES="1",
                PREFILL_NUM_USERS=str(n),
            ),
            check=True,
            timeout=3720 if full else 240,
        )
        summary = json.loads(result.read_text())
        if cancel and width == 4:
            # Delayed acknowledgments may leave the replacement in a separate forward.
            assert summary["forwards"] in (forwards, forwards + 1)
            forwards = summary["forwards"]
        assert summary == dict(
            live=True,
            slots=list(range(n)),
            tokens=sum(lengths),
            chunks=chunks,
            forwards=forwards,
            padding=forwards * width * CHUNK - sum(lengths),
            **extra,
        ), f"Unexpected native runtime retirement summary {summary}"
        print(f"Flash F{width} BackendRuntime", json.dumps(summary), flush=True)
    finally:
        _shutdown_worker(producer)


def _prepare_boundaries(monkeypatch, tmp_path, width):
    import numpy as np

    from models.demos.common.prefill.tests.producer_inputs import (
        boundary_forwards,
        boundary_lengths,
        slot_tokens,
        stage_wire,
    )
    from models.demos.deepseek_v3_d_p.tests.prefill_cases.mistral_5_flash import STAGE

    lengths = boundary_lengths(STAGE.slots)
    if os.getenv("TT_METAL_MOCK_CLUSTER_DESC_PATH") or os.getenv("PREFILL_MODEL") != "mistral_5_flash":
        pytest.fail("Run the boundary producer on a real Galaxy with the Flash worker")
    if os.getenv("M5_RUNTIME_FULL_DEPTH") == "1" or os.getenv("M5_RUNTIME_CANCEL") == "1":
        if not os.getenv("M5_RUNTIME_PYTHON"):
            pytest.fail("The native d-gen workload requires M5_RUNTIME_PYTHON")
        return None, lengths
    if not os.getenv("PREFILL_PRODUCER_SLOT_TRACES"):
        paths = []
        for slot, n in enumerate(lengths):
            directory = tmp_path / str(slot)
            directory.mkdir()
            tokens = slot_tokens(slot, np.arange(n)).tolist()
            (directory / "metadata.json").write_text(json.dumps({"token_ids": tokens}))
            paths.append(str(directory))
        monkeypatch.setenv("PREFILL_PRODUCER_SLOT_TRACES", ",".join(paths))

    traces = os.environ["PREFILL_PRODUCER_SLOT_TRACES"]
    with stage_wire(STAGE.name, width) as wire:
        batches = boundary_forwards(wire, lengths, traces)
    return batches, lengths


@pytest.mark.skipif(os.getenv("M5_LIVE_BOUNDARIES") != "1", reason="Requires a dedicated live Flash worker")
@pytest.mark.timeout(3900)
def test_worker_boundaries(monkeypatch, tmp_path):
    """Use the production producer/drain for the first continuation after a full trace."""
    from models.demos.common.prefill.runners import prefill_producer as producer
    from models.demos.common.prefill.tests.producer_inputs import check_boundary_completions, configure_producer
    from models.demos.deepseek_v3_d_p.tests.prefill_cases.mistral_5_flash import STAGE

    if os.getenv("M5_RUNTIME_PYTHON") and not Path(os.getenv("M5_DGEN_BOUNDARY", "")).is_file():
        pytest.fail("Set M5_DGEN_BOUNDARY to the standalone d-gen client for the native workload")
    width = configure_producer(monkeypatch, STAGE, os.getenv("M5_CHECKPOINT"))
    batches, lengths = _prepare_boundaries(monkeypatch, tmp_path, width)
    if python := os.getenv("M5_RUNTIME_PYTHON"):
        _drive_runtime(python, tmp_path, producer, width, batches, lengths)
        return
    observed = []
    clock = producer._ChunkRetireClock.on_ack

    def record(self, completion):
        clock(self, completion)
        observed.append(completion)

    monkeypatch.setattr(producer._ChunkRetireClock, "on_ack", record)
    monkeypatch.setattr(sys, "argv", ["prefill_producer"])
    for name, value in {
        "NUM_USERS": len(lengths),
        "PRODUCER_MAX_REQUESTS": len(lengths),
        "PRODUCER_WARMUP_CHUNKS": 0,
        "PRODUCER_INTERLEAVE": "round_robin",
        "PRODUCER_CHUNKS": "1,3",
        "PRODUCER_CHECK_PCC": 0,
        "PRODUCER_DRAIN_ACKS": 1,
        "SEND_SHUTDOWN": 1,
    }.items():
        monkeypatch.setenv("PREFILL_" + name, str(value))
    producer.main()
    chunks = check_boundary_completions(observed, lengths, sum(STAGE.layers))
    assert chunks == sum(not c.is_empty for forward, _ in batches for c in forward)
    print(f"Flash F{width} boundaries: {chunks} chunks, {len(observed)} ordered completions", flush=True)
