# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The native handoff fixture must cross the deployed Flash record readers."""

import io
import json
import os
from math import ceil
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from models.demos.nemochonk_flash_422b_a24b_preview.reference.config import load_config
from models.demos.nemochonk_flash_422b_a24b_preview.reference.golden import fingerprint
from models.demos.nemochonk_flash_422b_a24b_preview.reference.model import fp8_roundtrip
from models.demos.nemochonk_flash_422b_a24b_preview.scripts import check_handoff as handoff
from models.demos.nemochonk_flash_422b_a24b_preview.tt.kv_layout import KvLayout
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
        dense_layer_acks=True,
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
        ("prefill", "dense_layer_acks", "true"),
        ("prefill", "dense_layer_acks", False),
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
    from models.demos.nemochonk_flash_422b_a24b_preview.tests.pipeline.test_handoff import _configure_producer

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
        assert _configure_producer(env) == width
        assert producer.prefill_chunk_tokens() == CHUNK
        assert os.environ["PREFILL_SP"] == os.environ["PREFILL_TP"] == "4"
        assert os.environ["PREFILL_MAX_SEQ_LEN"] == "1064960"
        assert os.environ["PREFILL_LAYER_ACK_D2H"] == "1"
        with monkeypatch.context() as stale:
            stale.setenv("PREFILL_H2D_SERVICE_ID", "replacement")
            with expect_error(ValueError, "io.service_id"):
                _configure_producer(stale)
        doc["capacity"]["max_slots"] = LAST
        path.write_text(json.dumps(doc))
        with expect_error(ValueError, "capacity.max_slots"):
            _configure_producer(env)
        doc["capacity"]["max_slots"] = SLOTS
        doc["prefill"]["max_chunks_per_batch"] = 5 - width
        path.write_text(json.dumps(doc))
        with expect_error(ValueError, "live worker descriptor"):
            _configure_producer(env)
        env.setenv("PREFILL_CHUNK_SIZE", "5120")
        with expect_error(ValueError, "PREFILL_CHUNK_SIZE"):
            _configure_producer(env)
        env.setenv("PREFILL_FORWARD_TOKENS_BUDGET", str(CHUNK * 2))
        with expect_error(ValueError, "forward token budget"):
            _configure_producer(env)


@pytest.mark.parametrize("outcome", ["completed", "skipped", "failed", "no_match", "wrong_case", "missing"])
def test_native_submit_before_worker_read(tmp_path, monkeypatch, expect_error, outcome):
    tokens = list(range(CHUNK))
    report = tmp_path / "pipeline.xml"
    binary = tmp_path / "engine"

    def run(args, *, env, check, timeout):
        assert args == [
            str(binary),
            "--gtest_filter=FlashPrefillWorker.SubmitsPrefixAndRetiresLayers",
            f"--gtest_output=xml:{report}",
        ]
        assert check and timeout > 0
        assert Path(env["TT_DGEN_FLASH_PREFIX"]).read_bytes() == b"".join(t.to_bytes(4, "little") for t in tokens)
        if outcome == "missing":
            return
        name = "SubmitsPrefixAndRetiresLayers" if outcome != "wrong_case" else "Other"
        state = "skipped" if outcome == "skipped" else "completed"
        failure = "<failure/>" if outcome == "failed" else ""
        case = f'<testcase name="{name}" classname="FlashPrefillWorker" result="{state}">{failure}</testcase>'
        report.write_text("<testsuites>" + ("" if outcome == "no_match" else case) + "</testsuites>")

    monkeypatch.setattr(handoff.subprocess, "run", run)
    if outcome == "completed":
        handoff.submit_prefix(binary, tmp_path, tokens)
        with expect_error(FileExistsError, "fresh directory"):
            handoff.submit_prefix(binary, tmp_path, tokens)
    else:
        with expect_error(RuntimeError, "did not complete"):
            handoff.submit_prefix(binary, tmp_path, tokens)


@pytest.mark.parametrize("actual", [None, 0, LAST - 1, LAST])
def test_native_prefix_checks_last_slot(tmp_path, monkeypatch, expect_error, actual):
    def run(args, *, env, check, timeout):
        assert env["TT_DGEN_FLASH_PREFIX_SLOT"] == str(LAST)
        prop = "" if actual is None else f'<properties><property name="prefix_slot" value="{actual}"/></properties>'
        (tmp_path / "pipeline.xml").write_text(
            '<testsuites><testcase classname="FlashPrefillWorker" name="SubmitsPrefixAndRetiresLayers" '
            f'result="completed">{prop}</testcase></testsuites>'
        )

    monkeypatch.setattr(handoff.subprocess, "run", run)
    if actual != LAST:
        with expect_error(RuntimeError, f"slot {LAST}"):
            handoff.submit_prefix(tmp_path / "engine", tmp_path, range(CHUNK), slot=LAST)
    else:
        handoff.submit_prefix(tmp_path / "engine", tmp_path, range(CHUNK), slot=LAST)


@pytest.mark.parametrize("width", [1, 4])
@pytest.mark.parametrize("expected_slot", [0, LAST])
@pytest.mark.parametrize("outcome", ["pass", "accuracy", "submit"])
def test_engine_owns_payload_and_acks_but_producer_closes_worker(
    tmp_path, monkeypatch, expect_error, width, expected_slot, outcome, example
):
    from types import SimpleNamespace

    import ttnn
    from models.demos.common.prefill.runners import prefill_producer as producer
    from models.demos.nemochonk_flash_422b_a24b_preview.tests.pipeline import test_handoff as worker
    from models.demos.nemochonk_flash_422b_a24b_preview.tests.producer_inputs import flash_wire

    events = []
    tokens = list(range(CHUNK))

    monkeypatch.setattr(example[0], "slots", SLOTS)

    def submit(binary, directory, prompt, *, slot):
        assert slot == expected_slot
        assert binary == tmp_path / "engine" and directory == tmp_path and list(prompt) == tokens
        events.append("submit")
        if outcome == "submit":
            raise RuntimeError("no acknowledgments")

    def verify(table, stats, threshold, traces):
        assert table == "table" and stats.resident == {expected_slot: producer._SlotFill(real_len=CHUNK)}
        assert traces == {expected_slot: tmp_path}
        events.append("verify")
        if outcome == "accuracy":
            raise ValueError("checkpoint mismatch")
        return True

    def connect(service_id, timeout_ms):
        assert service_id == "dedicated" and timeout_ms > 0
        events.append("connect")
        return SimpleNamespace(
            payload_size_bytes=lambda: width * CHUNK * 4,
            forward_to_tensor_bytes=send,
            barrier=lambda: events.append("barrier"),
        )

    def send(payload, metadata):
        assert payload.nbytes == width * CHUNK * 4
        assert metadata == bytes([255]) * producer.H2D_METADATA_SIZE_BYTES
        events.append("sentinel")

    (tmp_path / "metadata.json").write_text(json.dumps({"token_ids": tokens}))
    with flash_wire(width), monkeypatch.context() as env:
        env.setenv("PREFILL_H2D_SERVICE_ID", "dedicated")
        env.setenv("M5_PREFILL_PIPELINE_BINARY", str(tmp_path / "engine"))
        env.setattr(worker, "submit_prefix", submit)
        env.setattr(ttnn, "H2DStreamService", SimpleNamespace(connect=connect))
        env.setattr(producer, "_read_kv_chunk_table", lambda timeout: "table")
        env.setattr(producer, "_verify_resident_slots", verify)
        if outcome == "submit":
            with expect_error(RuntimeError, "no acknowledgments"):
                worker._produce(env, example[0], tmp_path, slot=expected_slot)
        else:
            assert worker._produce(env, example[0], tmp_path, slot=expected_slot) == (outcome == "pass")
    assert events == ["submit", *([] if outcome == "submit" else ["verify"]), "connect", "sentinel", "barrier"]


@pytest.mark.parametrize("width", [1, 4])
@pytest.mark.parametrize("mode", ["shutdown", "reconnect", "stale", "wrong_forwards", "mock"])
def test_native_runtime_fences_reconnect(tmp_path, monkeypatch, expect_error, width, mode):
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
    if mode in ("shutdown", "reconnect"):
        worker._drive_runtime(*args, reconnect=mode == "reconnect")
    else:
        with expect_error(AssertionError, "Unexpected native runtime retirement"):
            worker._drive_runtime(*args, reconnect=True)
    assert events == (["runtime"] if mode == "reconnect" else ["runtime", "shutdown"])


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
    monkeypatch.setattr(worker, "_shutdown_worker", lambda _: pytest.fail("Unexpected shutdown"))
    worker._drive_runtime("dgen-python", tmp_path, None, width, None, fixtures.BOUNDARY_LENGTHS, reconnect=True)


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
    monkeypatch.setattr(worker, "_shutdown_worker", lambda _: pytest.fail("Unexpected shutdown"))
    worker._drive_runtime("dgen-python", tmp_path, None, width, None, fixtures.BOUNDARY_LENGTHS, reconnect=True)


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


def test_invalid_native_prefix_never_connects(tmp_path, expect_error):
    for tokens in ([], [0] * (CHUNK - 1), [-1] * CHUNK, [262144] * CHUNK):
        with expect_error(ValueError, "in-vocabulary"):
            handoff.submit_prefix(tmp_path / "missing", tmp_path, tokens)
    assert not list(tmp_path.iterdir())


def test_capture_attributes_storage_drift_without_waiving_worker_errors(tmp_path, expect_error):
    from models.demos.nemochonk_flash_422b_a24b_preview.scripts.stored_replay import (
        ORIGINAL_PROFILE,
        RECIPE,
        STORED_PROFILE,
        _recipe_sources,
    )

    checkpoint = Path(__file__).resolve().parents[1] / "fixtures"
    base, stored = tmp_path / "raw", tmp_path / "stored"
    sample = torch.tensor([0.0, 1.0, 2.0])
    local = [{"value": sample * (2 if layer == 23 else 1)} for layer in range(52)]
    for folder, profile in ((base, ORIGINAL_PROFILE), (stored, STORED_PROFILE)):
        folder.mkdir()
        records = {}
        for name in [*(f"L{i}" for i in range(52)), "embed", "final_norm", "logits"]:
            path = folder / f"0-{name}.safetensors"
            value = sample * (2 if name == "L23" and folder == stored else 1)
            save_file({"post.value": value}, path, metadata={"routed_sha256": "b" * 64})
            records[path.stem] = fingerprint(path)
        doc = dict(chunk_size=CHUNK, tokens=list(range(CHUNK)), records=records, inputs={}, profile=profile)
        if folder == stored:
            doc.update(parent=fingerprint(base / "manifest.json"), routed_conversion=RECIPE, sources=_recipe_sources())
        (folder / "manifest.json").write_text(json.dumps(doc))

    results = handoff.compare_worker_state(local, base, stored, checkpoint)
    assert len(results) == 52
    assert results[23]["original"]["nrmse"] == results[23]["storage_only"]["nrmse"] == 1
    assert all(row["stored"]["nrmse"] == 0 for row in results)
    with expect_error(ValueError, "complete Flash worker prefix"):
        handoff.compare_worker_state(local[:-1], base, stored, checkpoint)
    local[10] = {"key": sample}
    with expect_error(ValueError, "fields differ at layer 10"):
        handoff.compare_worker_state(local, base, stored, checkpoint)
    (stored / "0-L10.safetensors").write_bytes(b"damaged")
    with expect_error(ValueError, "Record hash mismatch"):
        handoff.compare_worker_state(local, base, stored, checkpoint)


@pytest.fixture(scope="module")
def example(tmp_path_factory):
    work = tmp_path_factory.mktemp("handoff")
    cfg = load_config(Path(__file__).resolve().parents[1] / "fixtures")
    layout = KvLayout(cfg, (4, 4), [0, 3], CHUNK, DEPTH, 16)
    g = torch.Generator().manual_seed(731)
    gdp = dict(gdp_state=torch.randn(40, 64, 128, generator=g), conv_state=torch.randn(28160, 3, generator=g))
    dsa = dict(
        key=torch.randn(CHUNK, 256, generator=g),
        value=torch.randn(CHUNK, 256, generator=g),
        index_key=torch.randn(CHUNK, 128, generator=g),
    )
    # Verify zero rows and the scale floor independently of the encoded bytes.
    dsa["key"][0] = 0
    dsa["value"][1] *= 1e-6
    records = {}
    for name, fields in (("0-L0", gdp), ("0-L3", dsa)):
        path = work / f"{name}.safetensors"
        save_file({f"post.{k}": v for k, v in fields.items()}, path)
        records[name] = fingerprint(path)
    output = io.BytesIO()
    local = handoff.write_prompt(work, {"records": records}, layout, output)
    return layout, output.getvalue(), local, gdp, dsa, work


def test_record_order_and_serving_types(example):
    layout, raw, local, gdp, dsa, _ = example
    assert len(raw) == 80 * 16384 + 440 * 384 + (CHUNK // 32) * (22528 + 4352)
    recurrent, sparse = handoff.read_prompt(io.BytesIO(raw), local, layout)
    assert torch.equal(recurrent["gdp_state"], gdp["gdp_state"])
    assert torch.equal(recurrent["conv_state"], gdp["conv_state"].bfloat16())
    for name in ("key", "value"):
        expected = fp8_roundtrip(dsa[name].bfloat16(), amax_floor=1e-4)
        torch.testing.assert_close(sparse[name], expected.float(), atol=0, rtol=0)
    # BFP8_B index pages are tiled, with one block exponent per face row.
    expected = dsa["index_key"]
    assert (sparse["index_key"] - expected).norm() / expected.norm() < 0.02


def test_handoff_rejects_changed_prefix(example, expect_error):
    layout, raw, local, _, _, work = example
    with expect_error(ValueError, "CPU record mismatch"):
        handoff.write_prompt(work, {"records": {}}, layout, io.BytesIO())
    with expect_error(ValueError, "missing or malformed page"):
        handoff.read_prompt(io.BytesIO(raw[:-1]), local, layout)
    with expect_error(ValueError, "Unexpected bytes"):
        handoff.read_prompt(io.BytesIO(raw + b"\0"), local, layout)
    with expect_error(ValueError, "State fields changed"):
        handoff.read_prompt(io.BytesIO(raw), [{}, local[1]], layout)
    damaged = bytearray(raw)
    damaged[0] ^= 1
    with expect_error(AssertionError, "before continuation L0 gdp_state"):
        handoff.read_prompt(io.BytesIO(damaged), local, layout)


def test_invalid_prefix_fields(example, expect_error):
    layout, _, _, gdp, dsa, _ = example
    with expect_error(ValueError, "Unexpected prefix state fields"):
        handoff._gdp({"gdp_state": gdp["gdp_state"]}, layout.geo)
    with expect_error(ValueError, "Invalid CPU prefix state in conv_state"):
        handoff._gdp(dict(gdp, conv_state=gdp["conv_state"].T), layout.geo)
    with expect_error(ValueError, "Invalid CPU prefix state in key"):
        handoff._dsa(dict(dsa, key=dsa["key"][:-1]))
    with expect_error(ValueError, "Invalid CPU prefix state in value"):
        handoff._dsa(dict(dsa, value=torch.full_like(dsa["value"], float("nan"))))


def test_native_replay_uses_verified_tokens(tmp_path, expect_error):
    manifest = dict(
        tokens=[7] * (CHUNK + 1), profile=handoff.ORIGINAL_PROFILE, chunk_size=CHUNK, inputs={"params.json": "missing"}
    )
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    (tmp_path / "metadata.json").write_text(json.dumps({"token_ids": [4] * (CHUNK + 1)}))
    for tokens in (0, 2, True, CHUNK + 1):
        with expect_error(ValueError, "Expected a complete FP32 chunk"):
            handoff.check_handoff(tmp_path, tmp_path, tmp_path, tmp_path, tokens)
    with expect_error(ValueError, "Producer tokens differ"):
        handoff.check_handoff(tmp_path, tmp_path, tmp_path, tmp_path, 1)
    with expect_error(ValueError, "Continuation requires all layers"):
        handoff.continue_prompt(tmp_path, [7], [{}], [{}])


def test_record_worker_pages_at_original_addresses(example, expect_error):
    layout, raw, local, *_ = example
    source, output = io.BytesIO(raw), io.BytesIO()

    def read(table, mapping, cid, layer, slot, positions):
        return [memoryview(source.read(layout.record_bytes(cid))) for _ in positions]

    capture = handoff.recording_reader(layout, read, output)
    for i, fields in zip(layout.layers, local, strict=True):
        state = handoff.decode_layer(
            i, CHUNK, layout.geo, lambda cid, positions: capture(None, {}, cid, i, 0, positions)
        )
        handoff._same(state, fields, f"captured L{i}")
    assert output.getvalue() == raw
    with expect_error(ValueError, "Expected one first-chunk"):
        capture(None, {}, 0, 3, 0, [0])

    def try_read(cid=2, slot=0, stride=352):
        first = handoff.recording_reader(layout, read, io.BytesIO())
        return first(None, {}, cid, 0, slot, range(0, 80 * stride, stride))

    with expect_error(ValueError, "Expected one first-chunk"):
        try_read(slot=1)
    with expect_error(ValueError, "Expected one first-chunk"):
        try_read(cid=3)
    with expect_error(ValueError, "Incorrect positions"):
        try_read(stride=32)
    with expect_error(ValueError, "Missing live bytes"):
        try_read()


def test_verified_producer_prefix_only(tmp_path, expect_error):
    root = tmp_path / "first"
    root.mkdir()
    records = {}
    for i in range(52):
        path = tmp_path / f"0-L{i}.safetensors"
        path.write_bytes(bytes([i]))
        records[f"0-L{i}"] = fingerprint(path)
    manifest = dict(tokens=list(range(CHUNK + 1)), records=dict(records, **{"2560-L0": "outside"}))
    handoff.write_first_chunk(tmp_path, manifest, root)
    short = json.loads((root / "manifest.json").read_text())
    assert short["records"] == records and len(manifest["records"]) == 53
    assert short["tokens"] == list(range(CHUNK))
    assert json.loads((root / "metadata.json").read_text())["token_ids"] == short["tokens"]
    assert not (root / "2560-L0.safetensors").exists()
    (tmp_path / "0-L0.safetensors").write_bytes(b"bad")
    with expect_error(ValueError, "Changed reference 0-L0"):
        handoff.write_first_chunk(tmp_path, manifest, root)
    with expect_error(ValueError, "Expected all 52"):
        handoff.write_first_chunk(tmp_path, {"records": {}}, root)


@pytest.mark.parametrize("live", [False, True])
def test_native_transfer_requires_fresh_peer_bytes(tmp_path, monkeypatch, expect_error, live):
    calls = []

    def run(args, *, env, check, timeout):
        calls.append(args)
        assert env["KV_FLASH_LIVE_WORKER"] == str(int(live))
        assert env["KV_FLASH_EXPORT_SLOTS"] == str(SLOTS)
        assert env["KV_FLASH_STATE_DIR"] == env["KV_FLASH_EXPORT_DIR"] == str(tmp_path)
        assert check and timeout > 0
        if len(calls) > 1:
            (tmp_path / "received.bin").write_bytes(b"peer")

    monkeypatch.setattr(handoff.subprocess, "run", run)
    with expect_error(RuntimeError, "produced no records"):
        handoff.native_transfer(tmp_path, tmp_path / "native", tmp_path, live_worker=live)
    handoff.native_transfer(tmp_path, tmp_path / "native", tmp_path, live_worker=live)
    with expect_error(FileExistsError, "fresh handoff"):
        handoff.native_transfer(tmp_path, tmp_path / "native", tmp_path, live_worker=live)
    name = "ReadsLiveWorkerPrefix" if live else "MovesOnlySelectedKVAndEverySnapshot"
    assert calls == [[str(tmp_path / "native"), f"--gtest_filter=FlashPrefillExport.{name}"]] * 2


@pytest.mark.parametrize("result", ["pass", "checkpoint", "raised", "transfer", "missing", "partial"])
def test_live_read_precedes_shutdown_and_keeps_both_verdicts(tmp_path, monkeypatch, expect_error, example, result):
    from models.demos.common.prefill.runners import prefill_producer as producer
    from models.demos.nemochonk_flash_422b_a24b_preview.tests.pipeline.test_handoff import _produce

    monkeypatch.delenv("M5_PREFILL_PIPELINE_BINARY", raising=False)
    events = []
    layout, data = example[:2]
    source = io.BytesIO(data)

    def read_pages(table, device_map, cid, layer, slot, positions):
        return [source.read(layout.record_bytes(cid)) for _ in positions]

    def verify():
        events.append("verify")
        for layer in layout.layers:
            for cid in (0, 1) if layer in layout.dsa else (2, 3):
                stride = layout.tokens(cid)
                end = CHUNK if cid < 2 else layout.segments(cid) * stride
                producer._read_chunks(None, None, cid, layer, 0, range(0, end, stride))
                if result == "partial":
                    raise ValueError("UMD read failed")
        if result == "raised":
            raise ValueError("original checkpoint failed")
        return result != "checkpoint"

    def read():
        events.append("read")
        assert (tmp_path / "source.bin").read_bytes() == data
        if result == "transfer":
            raise RuntimeError("read failed")

    def main():
        try:
            ok = result == "missing" or producer._verify_resident_slots()
        except (RuntimeError, ValueError):
            ok = False
        events.append("shutdown")
        if not ok:
            raise SystemExit(1)

    monkeypatch.setattr(producer, "_read_chunks", read_pages)
    monkeypatch.setattr(producer, "_verify_resident_slots", verify)
    monkeypatch.setattr(producer, "main", main)
    if result in ("missing", "partial", "transfer"):
        with expect_error(RuntimeError, "did not complete"):
            _produce(monkeypatch, example[0], tmp_path, read)
    else:
        assert _produce(monkeypatch, example[0], tmp_path, read) == (result == "pass")
    expected = [] if result == "missing" else ["verify"]
    if result not in ("missing", "partial"):
        expected.append("read")
    assert events == [*expected, "shutdown"]
