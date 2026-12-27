# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Match the Flash worker descriptor and fence d-gen slot retirement."""

import json
import os
from math import ceil
from pathlib import Path
from types import SimpleNamespace

import pytest

from models.demos.nemochonk_flash_422b_a24b_preview.tt.model_config import FlashConfig
from models.demos.nemochonk_flash_422b_a24b_preview.tt.stage import CHUNK, DEPTH

SLOTS = FlashConfig.MAX_USERS
LAST = SLOTS - 1


def _descriptor(width, checkpoint):
    from models.demos.common.prefill.runners.layer_completion_ring_reader import scheduler_shm_name
    from models.demos.common.prefill.runners.model_descriptor import prefill_descriptor

    return prefill_descriptor(
        model_id=str(checkpoint),
        max_slots=SLOTS,
        kv_depth=1064960,
        num_layers=52,
        page_tokens=32,
        chunk_size=CHUNK,
        sp_factor=4,
        max_chunks_per_batch=width,
        num_mtp_tokens=0,
        service_id="dedicated",
        ack_shm_name=scheduler_shm_name("dedicated"),
    )


@pytest.mark.parametrize("width", [1, 4])
@pytest.mark.parametrize(
    "section,key,value",
    [
        (None, "role", "decode"),
        (None, "schema_version", True),
        ("model", "id", "/wrong/snapshot"),
        ("capacity", "max_slots", SLOTS + 1),
        ("capacity", "max_slots", 0),
        ("capacity", "kv_depth", DEPTH),
        ("kv", "layer_begin", 1),
        ("kv", "layer_end", 51),
        ("kv", "num_layers", 53),
        ("kv", "page_tokens", 128),
        ("prefill", "max_chunks_per_batch", 2),
        ("prefill", "max_chunks_per_batch", True),
        ("prefill", "chunk_size", 5120),
        ("prefill", "sp_factor", 8),
        ("prefill", "num_mtp_tokens", 1),
        ("io", "service_id", ""),
        ("io", "ack_shm_name", "/previous_worker"),
    ],
)
def test_archived_worker_rejects_stale_or_missing_contract(tmp_path, expect_error, width, section, key, value):
    from models.demos.nemochonk_flash_422b_a24b_preview.scripts.audit_export import validate_descriptor

    doc = _descriptor(width, tmp_path)
    assert validate_descriptor(doc, depth=1064960, checkpoint=tmp_path) == (SLOTS, width)
    fields = doc if section is None else doc[section]
    fields[key] = value
    with expect_error(ValueError, "worker descriptor"):
        validate_descriptor(doc, depth=1064960, checkpoint=tmp_path)
    del fields[key]
    with expect_error(ValueError, "worker descriptor"):
        validate_descriptor(doc, depth=1064960, checkpoint=tmp_path)


@pytest.mark.parametrize("width", [1, 4])
def test_reconnect_uses_flash_geometry(tmp_path, monkeypatch, expect_error, width):
    from models.demos.common.prefill.runners import prefill_producer as producer
    from models.demos.nemochonk_flash_422b_a24b_preview.tests.producer_inputs import configure_producer

    path = tmp_path / "worker.json"
    doc = _descriptor(width, tmp_path)
    path.write_text(json.dumps(doc))
    # The worker manifest is applied in another process. The producer cannot
    # assume its parent shell inherited SP4 or 2,560-token chunks.
    with monkeypatch.context() as env:
        for key in ("CHUNK_SIZE", "SP", "TP", "MAX_SEQ_LEN", "LAYER_ACK_D2H"):
            env.delenv(f"PREFILL_{key}", raising=False)
        env.setenv("PREFILL_MODEL", "mistral_5_flash")
        env.setenv("PREFILL_FORWARD_TOKENS_BUDGET", str(width * CHUNK))
        env.setenv("PREFILL_H2D_SERVICE_ID", "dedicated")
        env.setenv("PREFILL_MODEL_DESCRIPTOR_PATH", str(path))
        env.setenv("PREFILL_HF_MODEL", str(tmp_path))
        assert configure_producer(env) == width
        assert producer.prefill_chunk_tokens() == CHUNK
        assert os.environ["PREFILL_SP"] == os.environ["PREFILL_TP"] == "4"
        assert os.environ["PREFILL_MAX_SEQ_LEN"] == "1064960"
        assert os.environ["PREFILL_LAYER_ACK_D2H"] == "1"
        with monkeypatch.context() as stale:
            stale.setenv("PREFILL_H2D_SERVICE_ID", "replacement")
            with expect_error(ValueError, "io.service_id"):
                configure_producer(stale)
        doc["capacity"]["max_slots"] = LAST
        path.write_text(json.dumps(doc))
        with expect_error(ValueError, "capacity.max_slots"):
            configure_producer(env)
        doc["capacity"]["max_slots"] = SLOTS
        doc["prefill"]["max_chunks_per_batch"] = 5 - width
        path.write_text(json.dumps(doc))
        with expect_error(ValueError, "live worker descriptor"):
            configure_producer(env)
        env.setenv("PREFILL_CHUNK_SIZE", "5120")
        with expect_error(ValueError, "PREFILL_CHUNK_SIZE"):
            configure_producer(env)
        env.setenv("PREFILL_FORWARD_TOKENS_BUDGET", str(CHUNK * 2))
        with expect_error(ValueError, "forward token budget"):
            configure_producer(env)


@pytest.mark.parametrize("width", [1, 4])
@pytest.mark.parametrize("mode", ["shutdown", "stale", "wrong_forwards", "mock"])
def test_native_runtime_retirement_and_shutdown(tmp_path, monkeypatch, expect_error, width, mode):
    from models.demos.common.prefill.runners import prefill_producer as producer
    from models.demos.nemochonk_flash_422b_a24b_preview.tests import producer_inputs as fixtures
    from models.demos.nemochonk_flash_422b_a24b_preview.tests.pipeline import test_handoff as worker

    monkeypatch.delenv("M5_RUNTIME_CANCEL", raising=False)
    monkeypatch.delenv("M5_RUNTIME_FULL_DEPTH", raising=False)
    paths = []
    for i, n in enumerate(fixtures.BOUNDARY_LENGTHS):
        path = tmp_path / str(i)
        path.mkdir()
        (path / "metadata.json").write_text(json.dumps({"token_ids": [i + 1] * n}))
        paths.append(str(path))
    monkeypatch.setenv("PREFILL_PRODUCER_SLOT_TRACES", ",".join(paths))
    monkeypatch.setenv("TT_D_GEN_HOME", str(tmp_path))
    batches = fixtures.boundary_requests(width)
    events = []

    def run(args, *, env, check, timeout):
        assert check and timeout > 0 and env["M5_LIVE_BOUNDARIES"] == "1"
        assert Path(args[1]).name == "dgen_boundary.py"
        assert tuple(map(len, json.loads(Path(args[2]).read_text()))) == fixtures.BOUNDARY_LENGTHS
        events.append("runtime")
        tokens = sum(fixtures.BOUNDARY_LENGTHS)
        chunks = sum(ceil(n / CHUNK) for n in fixtures.BOUNDARY_LENGTHS)
        forwards = ceil(chunks / width)
        rows = dict(
            live=mode != "mock",
            slots=list(range(LAST if mode == "stale" else SLOTS)),
            tokens=tokens,
            chunks=chunks,
            forwards=forwards + int(mode == "wrong_forwards"),
            padding=forwards * width * CHUNK - tokens,
        )
        Path(args[3]).write_text(json.dumps(rows))

    monkeypatch.setattr(worker, "subprocess", SimpleNamespace(run=run))
    monkeypatch.setattr(worker, "_shutdown_worker", lambda _: events.append("shutdown"))
    args = ("dgen-python", tmp_path, producer, width, batches, fixtures.BOUNDARY_LENGTHS)
    if mode == "shutdown":
        worker._drive_runtime(*args)
    else:
        with expect_error(AssertionError, "Unexpected native runtime retirement"):
            worker._drive_runtime(*args)
    assert events == ["runtime", "shutdown"]


@pytest.mark.parametrize("width", [1, 4])
def test_runtime_full_slots(tmp_path, monkeypatch, width):
    import numpy as np

    from models.demos.nemochonk_flash_422b_a24b_preview.tests import producer_inputs as fixtures
    from models.demos.nemochonk_flash_422b_a24b_preview.tests.pipeline import test_handoff as worker

    monkeypatch.setenv("TT_D_GEN_HOME", str(tmp_path))
    monkeypatch.delenv("M5_RUNTIME_CANCEL", raising=False)
    monkeypatch.setenv("M5_RUNTIME_FULL_DEPTH", "1")
    users = SLOTS
    monkeypatch.delenv("PREFILL_PRODUCER_SLOT_TRACES", raising=False)
    positions = np.asarray([0, CHUNK - 1, CHUNK, 409 * CHUNK, DEPTH - 1])

    def run(args, *, env, check, timeout):
        assert check and timeout > 3600 and env["M5_LIVE_BOUNDARIES"] == "1"
        data = np.load(args[2], mmap_mode="r", allow_pickle=False)
        assert data.shape == (users, DEPTH) and data.dtype == np.uint32
        for slot in range(users):
            np.testing.assert_array_equal(data[slot, positions], fixtures.slot_tokens(slot, positions))
        Path(args[3]).write_text(
            json.dumps(
                dict(
                    live=True,
                    slots=list(range(users)),
                    tokens=users * DEPTH,
                    chunks=410 * users,
                    forwards=410 * users // width,
                    padding=1024 * users,
                )
            )
        )

    monkeypatch.setattr(worker, "subprocess", SimpleNamespace(run=run))
    monkeypatch.setattr(worker, "_shutdown_worker", lambda _: None)
    worker._drive_runtime("dgen-python", tmp_path, None, width, None, fixtures.BOUNDARY_LENGTHS)


@pytest.mark.parametrize("width,extra", [(1, 0), (4, 0), (4, 1)])
def test_runtime_cancellation_inputs(tmp_path, monkeypatch, width, extra):
    from models.demos.nemochonk_flash_422b_a24b_preview.tests import producer_inputs as fixtures
    from models.demos.nemochonk_flash_422b_a24b_preview.tests.pipeline import test_handoff as worker

    monkeypatch.setenv("TT_D_GEN_HOME", str(tmp_path))
    monkeypatch.setenv("M5_RUNTIME_CANCEL", "1")
    monkeypatch.delenv("M5_RUNTIME_FULL_DEPTH", raising=False)

    def run(args, **kwargs):
        assert args[4:] == ["--cancel"]
        prompts = json.loads(Path(args[2]).read_text())
        assert list(map(len, prompts)) == [5121] * SLOTS + [65, 33]
        assert [s[0] for s in prompts] == [fixtures.slot_tokens(i, 0) for i in range(SLOTS + 2)]
        tokens = CHUNK + (SLOTS - 1) * 5121 + 65
        chunks = 1 + 3 * (SLOTS - 1) + 1
        forwards = ceil(chunks / width) + extra
        data = dict(
            live=True,
            slots=list(range(SLOTS)),
            tokens=tokens,
            chunks=chunks,
            forwards=forwards,
            padding=forwards * width * CHUNK - tokens,
            aborted=2,
            retired=SLOTS,
        )
        Path(args[3]).write_text(json.dumps(data))

    monkeypatch.setattr(worker, "subprocess", SimpleNamespace(run=run))
    monkeypatch.setattr(worker, "_shutdown_worker", lambda _: None)
    worker._drive_runtime("dgen-python", tmp_path, None, width, None, fixtures.BOUNDARY_LENGTHS)


def test_native_event_fences(expect_error):
    from models.demos.nemochonk_flash_422b_a24b_preview.tests.pipeline.dgen_boundary import check_retirements

    def event(request, slot, kind="ADMITTED", position=0):
        return SimpleNamespace(request_id=request, slot_id=slot, position_id=position, kind=SimpleNamespace(name=kind))

    requests = {9: 5121, 11: 5121, 13: 65, 15: 33}
    busy = [event(9, 0), event(11, 1)]
    abort = event(9, 0, "ABORTED")
    queued = event(15, 0xFFFFFFFF, "ABORTED")
    claim = event(13, 0)
    done = [event(11, 1, "PREFILL_DONE", 5121), event(13, 0, "PREFILL_DONE", 65)]
    good = busy + [queued, abort, claim] + done
    assert check_retirements(requests, good, 2, cancel=True) == [0, 1]
    for records, message in (
        (busy + [claim, abort, queued] + done, "Overlapping ownership"),
        (busy + [event(13, 2)], "Overlapping ownership"),
        (good + [abort], "duplicate event"),
        (good[:-1], "Missing terminal"),
        (good[:-1] + [event(13, 0, "PREFILL_DONE", 64)], "Incorrect final cut"),
        (good[:-1] + [event(13, 1, "PREFILL_DONE", 65)], "different owner"),
        (busy + [event(9, 0, "PREFILL_DONE", 5121)], "cancelled request completed"),
        (busy + [abort, event(15, 0)], "Unexpected slot"),
        (busy + [done[0], event(13, 1)], "Early admission"),
    ):
        with expect_error(AssertionError, message):
            check_retirements(requests, records, 2, cancel=True)
