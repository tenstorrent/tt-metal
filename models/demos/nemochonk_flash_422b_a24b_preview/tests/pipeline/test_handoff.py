# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Check the live Blaze producer, worker and KV Manager handoff to a simulated receiver."""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

from models.demos.nemochonk_flash_422b_a24b_preview.scripts.check_handoff import (
    compare_worker_state,
    decode_source_layer,
    native_transfer,
    prefix_inputs,
    recording_reader,
    submit_prefix,
    verify_transfer,
    write_first_chunk,
)
from models.demos.nemochonk_flash_422b_a24b_preview.tt.stage import CHUNK, DEPTH


def _shutdown_worker(producer):
    import ttnn

    # d-gen detaches from its endpoints. The dedicated test owns final shutdown.
    service = ttnn.H2DStreamService.connect(os.environ["PREFILL_H2D_SERVICE_ID"], timeout_ms=30_000)
    print("Flash sending SHUTDOWN sentinel", flush=True)
    producer._push(service, service.payload_size_bytes(), *producer._shutdown_payload())
    service.barrier()


def _write_full_depth(path, slots):
    import numpy as np

    from models.demos.nemochonk_flash_422b_a24b_preview.tests.producer_inputs import slot_tokens

    prompts = np.lib.format.open_memmap(path, mode="w+", dtype=np.uint32, shape=(slots, DEPTH))
    positions = np.arange(DEPTH, dtype=np.uint32)
    for slot in range(slots):
        prompts[slot] = slot_tokens(slot, positions)
    prompts.flush()


def _drive_runtime(python, directory, producer, width, batches, lengths, *, reconnect=False):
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

        from models.demos.nemochonk_flash_422b_a24b_preview.tests.producer_inputs import slot_tokens

        # Submit two excess requests. Only the first one should ever own a slot.
        prompts = [slot_tokens(i, np.arange(size)).tolist() for i, size in enumerate((2 * CHUNK + 1,) * n + (65, 33))]
        requests = directory / "requests.json"
        requests.write_text(json.dumps(prompts))
        lengths = (CHUNK,) + (2 * CHUNK + 1,) * (n - 1) + (65,)
        chunks = 1 + 3 * (n - 1) + 1
        forwards = (chunks + width - 1) // width
        extra = dict(aborted=2, retired=n)
    elif full:
        if n != 16:
            raise ValueError("Full-depth qualification requires all 16 user slots")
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
    complete = False
    try:
        subprocess.run(
            [python, str(Path(__file__).with_name("dgen_boundary.py")), str(requests), str(result)]
            + (["--cancel"] if cancel else []),
            env=dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, paths)), M5_LIVE_BOUNDARIES="1"),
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
        complete = True
    finally:
        if not (complete and reconnect):
            _shutdown_worker(producer)


def _configure_producer(monkeypatch):
    """Match the reconnect client to the worker before submitting any runtime requests."""
    from models.demos.nemochonk_flash_422b_a24b_preview.tests.producer_inputs import flash_manifest

    budget = int(os.environ["PREFILL_FORWARD_TOKENS_BUDGET"])
    if budget not in (CHUNK, 4 * CHUNK):
        raise ValueError("Unexpected Flash forward token budget")
    width = budget // CHUNK
    env = json.loads(flash_manifest(width).read_text())["env"]
    for name in ("PREFILL_CHUNK_SIZE", "PREFILL_SP", "PREFILL_TP", "PREFILL_MAX_SEQ_LEN", "PREFILL_LAYER_ACK_D2H"):
        if os.environ.get(name, env[name]) != env[name]:
            raise ValueError(f"{name} does not match the Flash worker manifest")
        monkeypatch.setenv(name, env[name])
    if path := os.getenv("PREFILL_MODEL_DESCRIPTOR_PATH"):
        descriptor = json.loads(Path(path).read_text())
        prefill = descriptor["prefill"]
        if (
            descriptor["io"]["service_id"] != os.environ["PREFILL_H2D_SERVICE_ID"]
            or prefill["chunk_size"] != CHUNK
            or prefill["max_chunks_per_batch"] != width
            or prefill["sp_factor"] != int(env["PREFILL_SP"])
            or not prefill["dense_layer_acks"]
            or descriptor["capacity"]["kv_depth"] != int(env["PREFILL_MAX_SEQ_LEN"])
        ):
            raise ValueError("Flash producer does not match the live worker descriptor")
    return width


def _prepare_boundaries(monkeypatch, tmp_path, width):
    import numpy as np

    from models.demos.nemochonk_flash_422b_a24b_preview.tests.producer_inputs import (
        BOUNDARY_LENGTHS,
        boundary_requests,
        slot_tokens,
    )

    if os.getenv("TT_METAL_MOCK_CLUSTER_DESC_PATH") or os.getenv("PREFILL_MODEL") != "mistral_5_flash":
        pytest.fail("Run the boundary producer on a real Galaxy with the Flash worker")
    if os.getenv("M5_RUNTIME_FULL_DEPTH") == "1" or os.getenv("M5_RUNTIME_CANCEL") == "1":
        if not os.getenv("M5_RUNTIME_PYTHON"):
            pytest.fail("The native d-gen workload requires M5_RUNTIME_PYTHON")
        return None, BOUNDARY_LENGTHS
    if not os.getenv("PREFILL_PRODUCER_SLOT_TRACES"):
        paths = []
        for slot, n in enumerate(BOUNDARY_LENGTHS):
            directory = tmp_path / str(slot)
            directory.mkdir()
            tokens = slot_tokens(slot, np.arange(n)).tolist()
            (directory / "metadata.json").write_text(json.dumps({"token_ids": tokens}))
            paths.append(str(directory))
        monkeypatch.setenv("PREFILL_PRODUCER_SLOT_TRACES", ",".join(paths))

    batches = boundary_requests(width)
    return batches, BOUNDARY_LENGTHS


@pytest.mark.skipif(os.getenv("M5_LIVE_BOUNDARIES") != "1", reason="Requires a dedicated live Flash worker")
@pytest.mark.timeout(3900)
def test_worker_boundaries(monkeypatch, tmp_path):
    """Use the production producer/drain for the first continuation after a full trace."""
    from models.demos.common.prefill.runners import prefill_producer as producer
    from models.demos.nemochonk_flash_422b_a24b_preview.tests.producer_inputs import check_boundary_completions

    width = _configure_producer(monkeypatch)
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
    chunks = check_boundary_completions(observed)
    assert chunks == sum(not c.is_empty for forward, _ in batches for c in forward)
    print(f"Flash F{width} boundaries: {chunks} chunks, {len(observed)} ordered completions", flush=True)


def _produce_native(binary, directory, producer, slot):
    """Run d-gen as sole H2D writer and completion consumer, then reuse Blaze's UMD checks."""
    producer._load_env_config()
    cfg = producer._config_from_env()
    traces, lengths, pools = producer._resolve_slot_prompts(cfg)
    assert lengths == {0: CHUNK}
    try:
        submit_prefix(Path(binary), directory, pools[traces[0]], slot=slot)
        stats = producer.RunStats(
            resident={slot: producer._SlotFill(real_len=CHUNK)},
            total_pushes=1,
            total_chunks=1,
            push_ms=[],
            completed=1,
            wall_s=0.0,
        )
        try:
            return producer._verify_resident_slots(
                producer._read_kv_chunk_table(30), stats, cfg.pcc_threshold, {slot: traces[0]}
            )
        except ValueError as exc:
            print(f"Flash verification failed after d-gen submit: {exc}", flush=True)
            return False
    finally:
        _shutdown_worker(producer)


def _produce(monkeypatch, layout, directory, live_read=None, *, slot=0):
    from models.demos.common.prefill.runners import prefill_producer as producer

    producer_ok = True
    transferred = False
    if not 0 <= slot < layout.slots:
        raise ValueError("Prefix slot is outside the worker allocation")
    if slot and not os.getenv("M5_PREFILL_PIPELINE_BINARY"):
        raise ValueError("A high-slot prefix requires the native d-gen client")
    with monkeypatch.context() as env, (directory / "source.bin").open("xb") as stream:
        if live_read is not None:
            verify = producer._verify_resident_slots
            expected = sum(
                (CHUNK // layout.tokens(cid) if cid < 2 else layout.segments(cid)) * layout.record_bytes(cid)
                for layer in layout.layers
                for cid in ((0, 1) if layer in layout.dsa else (2, 3))
            )

            def verify_and_read(*args, **kwargs):
                # The producer catches verification errors and still sends SHUTDOWN.
                # Read only after its independent UMD capture and before releasing the worker.
                nonlocal transferred
                try:
                    return verify(*args, **kwargs)
                finally:
                    # A complete capture can miss a numerical limit and still test transport.
                    # An incomplete UMD capture must never authorize the live read.
                    if stream.tell() == expected:
                        stream.flush()
                        live_read()
                        transferred = True

            env.setattr(producer, "_verify_resident_slots", verify_and_read)
        env.setattr(sys, "argv", ["prefill_producer"])
        env.setattr(
            producer, "_read_chunks", recording_reader(layout, producer._read_chunks, stream, expected_slot=slot)
        )
        env.setenv("PREFILL_NUM_USERS", "1")
        env.setenv("PREFILL_PRODUCER_MAX_REQUESTS", "1")
        env.setenv("PREFILL_PRODUCER_SLOT_TRACES", str(directory))
        env.setenv("PREFILL_PRODUCER_CHECK_PCC", "1")
        env.setenv("PREFILL_PRODUCER_DRAIN_ACKS", "1")
        env.setenv("PREFILL_SEND_SHUTDOWN", "1")
        if binary := os.getenv("M5_PREFILL_PIPELINE_BINARY"):
            producer_ok = _produce_native(binary, directory, producer, slot)
        else:
            try:
                producer.main()
            except SystemExit as exc:
                # Preserve the independent CPU gate even when transport is bit-exact.
                if exc.code != 1:
                    raise
                producer_ok = False
    if live_read is not None and not transferred:
        raise RuntimeError("Live KV Manager read did not complete before worker shutdown")
    return producer_ok


@pytest.mark.skipif(
    not os.getenv("M5_HANDOFF_BINARY"), reason="Requires a live Flash worker and native KV Manager test"
)
@pytest.mark.timeout(7200)
def test_worker_handoff(monkeypatch):
    if os.getenv("TT_METAL_MOCK_CLUSTER_DESC_PATH") or os.getenv("PREFILL_MODEL") != "mistral_5_flash":
        pytest.fail("Run the handoff producer on a real Galaxy with the Flash worker")
    width = _configure_producer(monkeypatch)
    checkpoint, replay, binary, table, devices = (
        Path(os.environ[k]).resolve()
        for k in (
            "M5_CHECKPOINT",
            "M5_GOLDEN",
            "M5_HANDOFF_BINARY",
            "PREFILL_MIGRATION_TABLE_PATH",
            "PREFILL_MIGRATION_DEVICE_MAP_PATH",
        )
    )
    assert binary.is_file() and os.access(binary, os.X_OK)
    assert table.name == "kv.pb" and devices == table.with_name("mesh.json")
    count = int(os.getenv("M5_HANDOFF_TOKENS", "1"))
    manifest, layout = prefix_inputs(checkpoint, replay, count)
    suffix = manifest["tokens"][CHUNK : CHUNK + count]
    with tempfile.TemporaryDirectory(prefix="flash-device-state-") as scratch:
        tmp = Path(scratch)
        write_first_chunk(replay, manifest, tmp)
        live = os.getenv("M5_HANDOFF_LIVE") == "1"

        def read_worker():
            native_transfer(table.parent, binary, tmp, live_worker=True)

        if python := os.getenv("M5_RUNTIME_PYTHON"):
            from models.demos.common.prefill.runners import prefill_producer as producer

            # Retire every slot before reconnecting and overwriting one of them.
            # A stale completion must never satisfy the new prefix.
            _drive_runtime(python, tmp, producer, width, *_prepare_boundaries(monkeypatch, tmp, width), reconnect=True)
        producer_ok = _produce(monkeypatch, layout, tmp, read_worker if live else None)
        if not live:
            native_transfer(table.parent, binary, tmp)
        with (tmp / "source.bin").open("rb") as stream:
            local = [decode_source_layer(stream, layer, layout) for layer in layout.layers]
            assert not stream.read(1)
        if stored_root := os.getenv("M5_STORED_REPLAY"):
            comparisons = compare_worker_state(local, replay, Path(stored_root))
            print("Flash captured state", json.dumps(comparisons, allow_nan=False), flush=True)
        source = "Galaxy prefill via DRISC" if live else "Galaxy UMD replay"
        result = verify_transfer(checkpoint, suffix, tmp, local, layout, source=source)
        result.update(producer_gate=producer_ok, slots=layout.slots, prefix_slot=0)
        print("Flash device handoff", json.dumps(result), flush=True)
        assert producer_ok, "Producer failed its independent acknowledgment or checkpoint comparison"
