# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Host-only: the producer's PREFILL_PRODUCER_DRAIN_ACKS contract (a perf-only leg's single producer). With it, the
producer drains the layer-completion channel and fails unless one ack per layer per chunk arrived and no chunk failed,
still sending the SHUTDOWN sentinel; without it and without PCC it is a pure token feeder that never touches the
channel."""

import types
from unittest import mock

import pytest

from models.demos.common.prefill.runners import prefill_producer as producer

CHUNKS = 4
LAYERS = 3
METADATA_BYTES = 16


@pytest.fixture
def run_main(monkeypatch):
    """Run producer.main() single-rank with every device and channel boundary stubbed; return
    (exit code, whether the completion channel was connected, the pushes sent)."""
    # main() reloads these module globals from the env; set them here instead, so teardown restores the module.
    for name, value in {
        "SP_FACTOR": 1,
        "CHUNK_SIZE": 1024,
        "MAX_SEQ_LEN": CHUNKS * 1024,
        "NUM_LAYERS": LAYERS,
        "NUM_ACK_LAYERS": LAYERS,
        "MTP_LEVELS": 0,
        "MTP_DECODE_LEVELS": 0,
        "FORWARD_CHUNKS": 1,
        "H2D_METADATA_SIZE_BYTES": METADATA_BYTES,
        "MEDIA_MAX_REFS": 0,
        "MEDIA": [],
        "PASS_SCHEDULE": None,
        "ADAPTER": types.SimpleNamespace(name="glm_5_4", verify_layer_completions=False),
    }.items():
        monkeypatch.setattr(producer, name, value)  # raising: a renamed global fails here
    monkeypatch.setattr(producer, "_load_env_config", lambda: None)
    monkeypatch.setattr(producer, "check_packed_forward_support", lambda *a, **k: None)
    monkeypatch.setattr(producer, "packed_forward_capabilities", lambda adapter: {})
    monkeypatch.setattr(producer, "install_crash_diagnostics", lambda: None)
    monkeypatch.setattr(producer, "_mr_config", lambda: (0, 1))
    monkeypatch.setattr("sys.argv", ["prefill_producer"])
    for key in ("PREFILL_PRODUCER_MANIFEST", "PREFILL_NUM_USERS", "PREFILL_PRODUCER_WARMUP_CHUNKS"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("PREFILL_PRODUCER_CHUNKS", str(CHUNKS))
    monkeypatch.setenv("PREFILL_SEND_SHUTDOWN", "1")

    def run(*, drain_acks, channel=True, received=None, failed_chunks=0, chunks=(), waits=None):
        monkeypatch.setenv("PREFILL_PRODUCER_CHECK_PCC", "0")
        monkeypatch.setenv("PREFILL_PRODUCER_DRAIN_ACKS", "1" if drain_acks else "0")
        pushes = []
        stats = types.SimpleNamespace(
            total_chunks=CHUNKS,
            total_tokens=CHUNKS * 1024,
            total_pushes=CHUNKS,
            completed=1,
            wall_s=1.0,
            push_ms=[1.0],
            resident={},
        )

        def drive(cfg, push_fn):
            for chunk in chunks:
                push_fn([chunk])
            return stats

        def wait(drain, expected):
            if waits is not None:
                waits.append((len(pushes), expected))
            return 0 if drain is None else (expected if received is None else received)

        with mock.patch.object(producer.ttnn, "H2DStreamService") as service, mock.patch.object(
            producer, "connect_layer_completion_channel", return_value=object() if channel else None
        ) as connect, mock.patch.object(
            producer,
            "start_layer_completion_drain",
            side_effect=lambda ch, **kw: None
            if ch is None
            else mock.MagicMock(**{"reader.failed_chunks": failed_chunks}),
        ), mock.patch.object(
            producer,
            "wait_for_layer_completions",
            side_effect=wait,
        ), mock.patch.object(
            producer, "_resolve_slot_prompts", return_value=({0: "trace"}, None, {"trace": range(CHUNKS * 1024)})
        ), mock.patch.object(
            producer, "run_schedule", side_effect=drive
        ), mock.patch.object(
            producer, "_push", side_effect=lambda *args: pushes.append(args)
        ), mock.patch.object(
            producer, "_shutdown_payload", return_value=(None, None, b"\0" * METADATA_BYTES)
        ):
            service.connect.return_value.payload_size_bytes.return_value = 1
            try:
                producer.main()
                rc = 0
            except SystemExit as exit_:
                rc = exit_.code
        return rc, connect.called, pushes

    return run


def test_drain_acks_passes_when_every_ack_arrives(run_main):
    rc, connected, pushes = run_main(drain_acks=True)
    assert (rc, connected) == (0, True)
    assert [p[-1] for p in pushes] == [b"\0" * METADATA_BYTES]  # the SHUTDOWN sentinel


@pytest.mark.parametrize("depth", [2, 4])
def test_visits_close_warmup_rewind_and_short_final_group(run_main, monkeypatch, depth):
    import struct

    monkeypatch.setenv("PREFILL_VISIT_PLAN", "glm54_pp2")
    monkeypatch.setenv("PREFILL_INFLIGHT_DEPTH", str(depth))
    monkeypatch.setenv("PREFILL_PRODUCER_WARMUP_CHUNKS", "1")
    monkeypatch.setattr(producer, "MTP_LEVELS", 1)
    monkeypatch.setattr(producer, "MTP_DECODE_LEVELS", 4)
    monkeypatch.setattr(producer, "NUM_LAYERS", 106)
    monkeypatch.setattr(producer, "NUM_ACK_LAYERS", 106)
    pushes = [producer.ChunkPush(0, i, i * 1024, end, 1500) for i, end in enumerate((1024, 1500))] * 2
    waits = []
    rc, connected, records = run_main(drain_acks=True, chunks=pushes, waits=waits)
    assert (rc, connected) == (0, True)
    if depth == 2:
        assert waits == [(2, 110), (4, 330), (6, 550)]
        return
    assert waits == [(2, 110), (5, 330), (8, 550)]
    assert [struct.unpack("iii", r[-1]) for r in records[:-1]] == [
        (0, 0, 1024),
        (0, 0, 0),
        (0, 0, 1024),
        (0, 1024, 1500),
        (0, 0, 0),
        (0, 0, 1024),
        (0, 1024, 1500),
        (0, 0, 0),
    ]


def test_a_stream_closes_only_before_a_wait(run_main, monkeypatch):
    import struct

    monkeypatch.setenv("PREFILL_VISIT_PLAN", "glm54_pp2")
    monkeypatch.setenv("PREFILL_VISIT_INTERVAL", "2")
    monkeypatch.setattr(producer, "NUM_LAYERS", 106)
    monkeypatch.setattr(producer, "NUM_ACK_LAYERS", 106)
    monkeypatch.setattr(producer, "MTP_LEVELS", 1)
    monkeypatch.setattr(producer, "MTP_DECODE_LEVELS", 4)
    pushes = [producer.ChunkPush(0, i, i * 1024, (i + 1) * 1024, 4096) for i in range(4)]
    rc, connected, records = run_main(drain_acks=True, chunks=pushes, waits=[])
    assert (rc, connected) == (0, True)
    ends = [struct.unpack("iii", r[-1])[2] for r in records[:-1]]
    assert ends == [1024, 2048, 3072, 4096, 0]


def test_visit_warmup_requires_a_drain_and_shuts_down_on_a_short_count(run_main, monkeypatch):
    monkeypatch.setenv("PREFILL_VISIT_PLAN", "glm54_pp2")
    monkeypatch.setenv("PREFILL_PRODUCER_WARMUP_CHUNKS", "1")
    monkeypatch.setattr(producer, "NUM_ACK_LAYERS", 106)
    monkeypatch.setattr(producer, "NUM_LAYERS", 106)
    monkeypatch.setattr(producer, "MTP_LEVELS", 1)
    monkeypatch.setattr(producer, "MTP_DECODE_LEVELS", 4)
    assert run_main(drain_acks=False) == (1, False, [])
    waits = []
    rc, connected, records = run_main(drain_acks=True, received=109, waits=waits)
    assert (rc, connected, waits) == (1, True, [(2, 110)])
    assert len(records) == 3
    assert records[-1][-1] == b"\0" * METADATA_BYTES


def test_drain_acks_fails_on_a_missing_ack_and_still_shuts_the_runner_down(run_main):
    rc, connected, pushes = run_main(drain_acks=True, received=CHUNKS * LAYERS - 1)
    assert (rc, connected) == (1, True)
    assert [p[-1] for p in pushes] == [b"\0" * METADATA_BYTES]


def test_a_failed_chunk_fails_the_run_and_still_shuts_the_runner_down(run_main):
    rc, connected, pushes = run_main(drain_acks=True, failed_chunks=1)
    assert (rc, connected) == (1, True)
    assert [p[-1] for p in pushes] == [b"\0" * METADATA_BYTES]


def test_drain_acks_fails_without_a_completion_channel(run_main):
    rc, connected, pushes = run_main(drain_acks=True, channel=False)
    assert (rc, connected) == (1, True)
    assert pushes == []


def test_feeder_without_drain_acks_never_touches_the_channel(run_main):
    rc, connected, pushes = run_main(drain_acks=False, received=0)
    assert (rc, connected) == (0, False)
    assert len(pushes) == 1
