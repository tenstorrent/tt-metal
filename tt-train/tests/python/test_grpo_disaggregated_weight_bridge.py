# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Device tests for disaggregated GRPO weight bridge (`disaggregated_weight_bridge.py`)."""

from __future__ import annotations

import gc
import http.client
import json
import socket
import threading
import weakref
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Tuple

import pytest
import torch
import ttnn
from grpo_weight_table_helpers import reassemble_slot_tensors_from_table

import ttml
from ttml.trainers.grpo_trainer.remote_rollout import disaggregated_weight_bridge as bridge
from ttml.trainers.grpo_trainer.remote_rollout import weight_table

pytestmark = pytest.mark.requires_device


def _device() -> ttnn.MeshDevice:
    return ttml.autograd.AutoContext.get_instance().get_device()


def _make_bf16_tensor(
    device: ttnn.MeshDevice, shape: Tuple[int, ...], *, seed: int
) -> Tuple[ttnn.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    host = torch.randn(shape, generator=g, dtype=torch.float32).to(torch.bfloat16)
    dev_tensor = ttnn.from_torch(
        host,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    return dev_tensor, host


def _serve_http(handler_cls: type[BaseHTTPRequestHandler]):
    srv = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    return srv, thread, f"http://127.0.0.1:{srv.server_port}"


def _make_recording_sampler(monkeypatch):
    events: List[str] = []
    committed: List[Tuple[int, torch.Tensor]] = []
    orig_sync = ttnn.synchronize_device

    def _recording_sync(dev, *args, **kwargs):
        events.append("sync")
        return orig_sync(dev, *args, **kwargs)

    monkeypatch.setattr(ttnn, "synchronize_device", _recording_sync)

    class _RecordingSampler:
        def update_weights(self, per_submesh_dicts, version):
            events.append(f"update:{version}")
            assert len(per_submesh_dicts) == 1
            committed.append((version, ttnn.to_torch(per_submesh_dicts[0]["w"]).clone()))

    return _RecordingSampler(), events, committed


def test_wait_for_transfer_service_retries_parses_and_validates(expect_error):
    with expect_error(ValueError, "timeout_s"):
        bridge.wait_for_transfer_service("http://127.0.0.1:1", timeout_s=-1.0)
    with expect_error(ValueError, "poll_interval_s"):
        bridge.wait_for_transfer_service("http://127.0.0.1:1", poll_interval_s=-0.1)
    # Malformed URL must fail immediately rather than spinning for timeout_s.
    with expect_error((ValueError, http.client.InvalidURL), "port"):
        bridge.wait_for_transfer_service("http://127.0.0.1:badport", timeout_s=30.0)

    calls = {"n": 0}
    mode = {"val": "retry_json"}

    class _HealthHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            calls["n"] += 1
            if mode["val"] == "retry_json":
                if calls["n"] < 3:
                    self.send_response(503)
                    self.end_headers()
                    self.wfile.write(b"not ready")
                    return
                body = json.dumps({"status": "healthy", "peers": 1}).encode("utf-8")
            elif mode["val"] == "empty":
                body = b""
            elif mode["val"] == "plain":
                body = b"ok-plain"
            elif mode["val"] == "non_dict_json":
                body = b'["ok"]'
            else:
                self.send_response(503)
                self.end_headers()
                self.wfile.write(b"still down")
                return
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):
            pass

    srv, thread, base_url = _serve_http(_HealthHandler)
    try:
        health = bridge.wait_for_transfer_service(base_url, timeout_s=5.0, poll_interval_s=0.01)
        assert health == {"status": "healthy", "peers": 1}
        assert calls["n"] == 3

        # timeout_s=0 still makes a single probe.
        mode["val"] = "empty"
        assert bridge.wait_for_transfer_service(base_url, timeout_s=0.0) == {"status": "ok"}

        mode["val"] = "plain"
        assert bridge.wait_for_transfer_service(base_url, timeout_s=2.0) == {"status": "ok-plain"}

        mode["val"] = "non_dict_json"
        assert bridge.wait_for_transfer_service(base_url, timeout_s=2.0) == {"status": ["ok"]}

        mode["val"] = "always_503"
        with expect_error(TimeoutError, "did not become healthy"):
            bridge.wait_for_transfer_service(base_url, timeout_s=0.05, poll_interval_s=0.01)
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=5.0)


def test_http_transfer_service_client_wait_settled_errors(expect_error):
    # Malformed URL must fail immediately instead of spinning for timeout_s=30s.
    bad_client = bridge.HttpTransferServiceClient("http://127.0.0.1:badport")
    with expect_error((ValueError, http.client.InvalidURL), "port"):
        bad_client.wait_settled(1, timeout_s=30.0, poll_interval_s=0.01)

    mode = {"val": "404"}

    class _StatusHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            if mode["val"] == "404":
                self.send_response(404)
                self.end_headers()
                return
            if mode["val"] == "405":
                self.send_response(405)
                self.end_headers()
                return
            body = json.dumps({"status": "SUCCESSFUL", "settled": True, "migrationId": 999}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):
            pass

    srv, thread, base_url = _serve_http(_StatusHandler)
    try:
        client = bridge.HttpTransferServiceClient(base_url)
        with expect_error(RuntimeError, "HTTP 404"):
            client.wait_settled(42, timeout_s=5.0, poll_interval_s=0.01)

        mode["val"] = "405"
        with expect_error(RuntimeError, "HTTP 405"):
            client.wait_settled(42, timeout_s=5.0, poll_interval_s=0.01)

        # Mismatched migrationId in 200 payload must not falsely report settled.
        mode["val"] = "wrong_id"
        assert client.wait_settled(42, timeout_s=0.05, poll_interval_s=0.01) is False
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=5.0)


def test_disaggregated_weight_sender_copies_into_device_pads_and_migrates(monkeypatch, tmp_path, expect_error):
    device = _device()
    template = {
        "layer0.w": _make_bf16_tensor(device, (1, 1, 64, 128), seed=101)[0],
        "layer1.w": _make_bf16_tensor(device, (1, 1, 32, 64), seed=102)[0],
    }
    step1_w0, step1_exp0 = _make_bf16_tensor(device, (1, 1, 64, 128), seed=201)
    step1_w1, step1_exp1 = _make_bf16_tensor(device, (1, 1, 32, 64), seed=202)
    step2_w0, step2_exp0 = _make_bf16_tensor(device, (1, 1, 64, 128), seed=301)
    step2_w1, step2_exp1 = _make_bf16_tensor(device, (1, 1, 32, 64), seed=302)

    events: List[str] = []
    orig_copy = ttnn.copy
    orig_sync = ttnn.synchronize_device

    def _recording_copy(src, dst, *args, **kwargs):
        events.append("copy")
        return orig_copy(src, dst, *args, **kwargs)

    def _recording_sync(dev, *args, **kwargs):
        events.append("sync")
        return orig_sync(dev, *args, **kwargs)

    monkeypatch.setattr(ttnn, "copy", _recording_copy)
    monkeypatch.setattr(ttnn, "synchronize_device", _recording_sync)

    captured_paths: List[str] = []
    captured_payloads: List[Dict[str, Any]] = []

    class _TransferHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            captured_paths.append(f"GET {self.path}")
            body = json.dumps({"status": "healthy"}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            events.append("migrate")
            captured_paths.append(f"POST {self.path}")
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            captured_payloads.append(payload)
            body = json.dumps(
                {
                    "status": "SUCCESSFUL",
                    "settled": True,
                    "migrationId": payload["migration_id"],
                    "duration_ms": 1.25,
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):
            pass

    srv, thread, base_url = _serve_http(_TransferHandler)
    sender = None
    sender_no_recv = None
    try:
        pb_path = str(tmp_path / "train.pb")
        sender = bridge.DisaggregatedWeightSender(
            mesh_device=device,
            template_weights=template,
            transfer_url=base_url,
            receiver_id="rollout-0",
            pb_path=pb_path,
        )
        assert sender.host_name == "trainer-0"
        assert sender.transfer_url == base_url
        assert sender.http_timeout_s == 120.0
        assert sender.wait_ready(timeout_s=5.0) == {"status": "healthy"}
        events.clear()

        stats = sender.send_weights({"layer0.w": step1_w0, "layer1.w": step1_w1}, dst_slot=1)
        assert events == ["copy", "copy", "sync", "migrate"]
        assert captured_paths == ["GET /health", "POST /migrate"]
        assert stats.dst_slot == 1
        assert stats.total_bytes == sender.summary.total_bytes
        assert stats.num_chunks == sender.summary.num_chunks
        assert stats.rpc_gbps == pytest.approx((stats.total_bytes / 1e9) / stats.migrate_rpc_s)
        assert stats.effective_gbps == pytest.approx((stats.total_bytes / 1e9) / stats.total_s)
        assert stats.response["status"] == "SUCCESSFUL"

        payload = captured_payloads[0]
        assert payload["v"] == 1
        assert payload["src_slot"] == 0
        assert payload["dst_slot"] == 1
        assert payload["layer_begin"] == 0 and payload["layer_end"] == 1
        assert payload["src_position_begin"] == 0 and payload["src_position_end"] == 1
        assert payload["dst_position_begin"] == 0 and payload["dst_position_end"] == 1
        assert payload["report_timings"] is True
        assert payload["receiver"] == "rollout-0"
        assert payload["migration_id"] == stats.migration_id

        restored = ttnn.experimental.disaggregation.import_from_protobuf_file(pb_path)
        readback1 = reassemble_slot_tensors_from_table(
            restored,
            sender.send_pads,
            slot=0,
            num_banks=weight_table._num_dram_banks(device),
        )
        assert torch.equal(readback1["layer0.w"], step1_exp0)
        assert torch.equal(readback1["layer1.w"], step1_exp1)

        stats2 = sender.send_weights({"layer0.w": step2_w0, "layer1.w": step2_w1}, dst_slot=0)
        assert stats2.migration_id > stats.migration_id
        assert captured_payloads[1]["dst_slot"] == 0
        readback2 = reassemble_slot_tensors_from_table(
            restored,
            sender.send_pads,
            slot=0,
            num_banks=weight_table._num_dram_banks(device),
        )
        assert torch.equal(readback2["layer0.w"], step2_exp0)
        assert torch.equal(readback2["layer1.w"], step2_exp1)

        # receiver_id=None omits "receiver" from payload.
        sender_no_recv = bridge.DisaggregatedWeightSender(
            mesh_device=device,
            template_weights={"layer1.w": template["layer1.w"]},
            transfer_url=base_url,
            receiver_id=None,
            pb_path=str(tmp_path / "train_no_recv.pb"),
        )
        sender_no_recv.send_weights({"layer1.w": step1_w1}, dst_slot=0, report_timings=False)
        assert "receiver" not in captured_payloads[-1]
        assert captured_payloads[-1]["report_timings"] is False

        sender.close()
        sender.close()
        assert sender.send_pads == {}
        with expect_error(RuntimeError, "closed"):
            sender.send_weights({"layer0.w": step1_w0, "layer1.w": step1_w1}, dst_slot=0)
    finally:
        if sender is not None:
            sender.close()
        if sender_no_recv is not None:
            sender_no_recv.close()
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=5.0)


def test_disaggregated_weight_sender_validation_cleanup_and_errors(monkeypatch, tmp_path, expect_error):
    device = _device()
    w, _ = _make_bf16_tensor(device, (1, 1, 32, 32), seed=401)
    w_b, _ = _make_bf16_tensor(device, (1, 1, 32, 32), seed=403)
    bad_shape, _ = _make_bf16_tensor(device, (1, 1, 32, 64), seed=402)
    fp32 = ttnn.from_torch(
        torch.zeros((1, 1, 32, 32), dtype=torch.float32),
        dtype=ttnn.float32,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )

    # Reject passing both transfer_client and transfer_url / http_timeout_s.
    explicit_client = bridge.HttpTransferServiceClient("http://127.0.0.1:1/", http_timeout_s=45.0)
    with expect_error(ValueError, "not both"):
        bridge.DisaggregatedWeightSender(
            mesh_device=device,
            template_weights={"w": w},
            transfer_url="http://127.0.0.1:2",
            transfer_client=explicit_client,
            pb_path=str(tmp_path / "both.pb"),
        )
    with expect_error(ValueError, "http_timeout_s"):
        bridge.DisaggregatedWeightSender(
            mesh_device=device,
            template_weights={"w": w},
            transfer_client=explicit_client,
            http_timeout_s=10.0,
            pb_path=str(tmp_path / "both_timeout.pb"),
        )
    sender_from_client = bridge.DisaggregatedWeightSender(
        mesh_device=device,
        template_weights={"w": w},
        transfer_client=explicit_client,
        pb_path=str(tmp_path / "from_client.pb"),
    )
    try:
        assert sender_from_client.transfer_url == "http://127.0.0.1:1"
        assert sender_from_client.http_timeout_s == 45.0
    finally:
        sender_from_client.close()

    # Bad max_chunk_bytes fails during build_weight_chunk_table and deallocates allocated pads.
    deallocated: List[Any] = []
    orig_deallocate = ttnn.deallocate

    def _recording_deallocate(t, *args, **kwargs):
        deallocated.append(t)
        return orig_deallocate(t, *args, **kwargs)

    monkeypatch.setattr(ttnn, "deallocate", _recording_deallocate)
    with expect_error(ValueError, "positive multiple of 2048"):
        bridge.DisaggregatedWeightSender(
            mesh_device=device,
            template_weights={"w": w},
            transfer_url="http://127.0.0.1:1",
            max_chunk_bytes=1024,
            pb_path=str(tmp_path / "never.pb"),
        )
    assert len(deallocated) == 1
    monkeypatch.setattr(ttnn, "deallocate", orig_deallocate)

    mode = {"val": "failed_json"}

    class _ErrHandler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            mid = payload["migration_id"]
            if mode["val"] == "failed_json":
                body = json.dumps({"status": "FAILED", "reason": "peer down"}).encode("utf-8")
                code = 200
            elif mode["val"] == "cancelled_json":
                body = json.dumps({"status": "CANCELLED", "migrationId": mid}).encode("utf-8")
                code = 200
            elif mode["val"] == "http_500_failed":
                body = json.dumps({"status": "FAILED", "reason": "bad slot"}).encode("utf-8")
                code = 500
            elif mode["val"] == "http_400_plain":
                body = b"bad request"
                code = 400
            elif mode["val"] == "http_422_json":
                body = json.dumps({"error": "invalid payload"}).encode("utf-8")
                code = 422
            elif mode["val"] == "http_400_unsettled":
                body = json.dumps({"settled": False, "error": "still running"}).encode("utf-8")
                code = 400
            elif mode["val"] == "http_500_unsettled":
                body = json.dumps({"status": "FAILED", "settled": False}).encode("utf-8")
                code = 500
            elif mode["val"] == "http_503_empty_json":
                body = b"{}"
                code = 503
            elif mode["val"] == "invalid_json":
                body = b"not-json{"
                code = 200
            elif mode["val"] == "non_dict":
                body = b'["ok"]'
                code = 200
            elif mode["val"] == "in_progress":
                body = json.dumps({"status": "IN_PROGRESS", "migrationId": mid}).encode("utf-8")
                code = 200
            elif mode["val"] == "http_202":
                body = json.dumps({"status": "ACCEPTED", "migrationId": mid}).encode("utf-8")
                code = 202
            elif mode["val"] == "unsettled":
                body = json.dumps({"status": "SUCCESSFUL", "settled": False}).encode("utf-8")
                code = 200
            elif mode["val"] == "bad_migration_id":
                body = json.dumps({"status": "SUCCESSFUL", "settled": True, "migrationId": mid + 99}).encode("utf-8")
                code = 200
            else:
                body = b"boom"
                code = 500
            self.send_response(code)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):
            pass

    srv, thread, base_url = _serve_http(_ErrHandler)
    sender = None
    sender_two_keys = None
    try:
        sender = bridge.DisaggregatedWeightSender(
            mesh_device=device,
            template_weights={"w": w},
            transfer_url=base_url,
            pb_path=str(tmp_path / "train.pb"),
        )
        # Input validation fails fast before pad copy / seq increment.
        with expect_error(ValueError, "non-negative int"):
            sender.send_weights({"w": w}, dst_slot=-1)
        with expect_error(ValueError, "non-negative int"):
            sender.send_weights({"w": w}, dst_slot=True)
        with expect_error(ValueError, "keys mismatch"):
            sender.send_weights({"w": w, "extra": w}, dst_slot=0)
        with expect_error(ValueError, "bfloat16"):
            sender.send_weights({"w": fp32}, dst_slot=0)
        with expect_error(ValueError, "shape/padded_shape"):
            sender.send_weights({"w": bad_shape}, dst_slot=0)
        assert sender._seq == 0

        # Device ownership check in _copy_to_pads rejects wrong-device key #2 before any ttnn.copy runs.
        sender_two_keys = bridge.DisaggregatedWeightSender(
            mesh_device=device,
            template_weights={"a": w, "b": w_b},
            transfer_url=base_url,
            pb_path=str(tmp_path / "train_two.pb"),
        )

        class _WrongDev:
            def id(self):
                return device.id() + 999

        class _WrongDevTensorProxy:
            def __init__(self, inner):
                self._inner = inner

            def device(self):
                return _WrongDev()

            def __getattr__(self, name):
                return getattr(self._inner, name)

        copies: List[str] = []
        orig_copy = ttnn.copy
        monkeypatch.setattr(ttnn, "copy", lambda *a, **kw: (copies.append("copy"), orig_copy(*a, **kw))[1])
        with expect_error(ValueError, "resides on device"):
            sender_two_keys.send_weights({"a": w, "b": _WrongDevTensorProxy(w_b)}, dst_slot=0)
        assert copies == []
        monkeypatch.setattr(ttnn, "copy", orig_copy)

        # Responses that prove the migration settled clear the fence automatically.
        for settled_mode, expected_msg in (
            ("failed_json", "peer down"),
            ("cancelled_json", "CANCELLED"),
            ("http_500_failed", "HTTP 500"),
            ("http_400_plain", "HTTP 400"),
            ("http_422_json", "HTTP 422"),
        ):
            mode["val"] = settled_mode
            with expect_error(bridge.TransferMigrationError, expected_msg):
                sender.send_weights({"w": w}, dst_slot=0)
            assert sender.unsettled_migration_id is None, settled_mode
            assert bridge.retained_unsettled_migration_ids() == (), settled_mode

        # Ambiguous / unsettled responses fail closed and engage the fence + pad retention registry.
        for fenced_mode, expected_msg in (
            ("invalid_json", "invalid JSON"),
            ("non_dict", "non-object JSON"),
            ("bad_migration_id", "migrationId"),
            ("http_500", "HTTP 500"),
            ("http_500_unsettled", "HTTP 500"),
            ("http_400_unsettled", "HTTP 400"),
            ("http_503_empty_json", "HTTP 503"),
            ("in_progress", "IN_PROGRESS"),
            ("http_202", "HTTP 202"),
        ):
            mode["val"] = fenced_mode
            with expect_error(bridge.TransferMigrationError, expected_msg):
                sender.send_weights({"w": w}, dst_slot=0)
            assert sender.unsettled_migration_id is not None, fenced_mode
            assert sender.unsettled_migration_id in bridge.retained_unsettled_migration_ids(), fenced_mode
            sender.abandon_unsettled_migration(confirmed_stopped=True)
            assert sender.unsettled_migration_id is None
            assert bridge.retained_unsettled_migration_ids() == ()

        mode["val"] = "unsettled"
        with expect_error(bridge.TransferMigrationError, "settled=False"):
            sender.send_weights({"w": w}, dst_slot=0)

        # Unsettled migration fences the publish pad against overwrite and premature close().
        assert sender.unsettled_migration_id is not None
        assert sender.unsettled_migration_id in bridge.retained_unsettled_migration_ids()
        with expect_error(RuntimeError, "unsettled"):
            sender.send_weights({"w": w}, dst_slot=0)
        sender.close()
        assert sender.send_pads
        with expect_error(ValueError, "confirmed_stopped=True"):
            sender.abandon_unsettled_migration()
        sender.abandon_unsettled_migration(confirmed_stopped=True)
        assert sender.unsettled_migration_id is None
        assert bridge.retained_unsettled_migration_ids() == ()
        sender.close()
        assert sender.send_pads == {}
    finally:
        if sender is not None:
            if sender.unsettled_migration_id is not None:
                sender.abandon_unsettled_migration(confirmed_stopped=True)
            sender.close()
        if sender_two_keys is not None:
            sender_two_keys.close()
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=5.0)


def test_disaggregated_weight_sender_close_retains_pads_after_gc_until_released(monkeypatch, tmp_path, expect_error):
    """Unwinding out of try/finally: sender.close() with an unsettled migration keeps pad DRAM pinned."""
    device = _device()
    w1, exp1 = _make_bf16_tensor(device, (1, 1, 64, 64), seed=447)

    class _UnsettledClient:
        def wait_ready(self, timeout_s: float = 120.0) -> dict:
            return {"status": "ok"}

        def migrate(self, **kwargs) -> dict:
            raise bridge.TransferMigrationError("still reading pads", settled=False)

        def wait_settled(self, migration_id: int, *, timeout_s: float = 30.0, poll_interval_s: float = 0.25) -> bool:
            return False

    deallocated: List[Any] = []
    orig_deallocate = ttnn.deallocate

    def _recording_deallocate(t, *args, **kwargs):
        deallocated.append(t)
        return orig_deallocate(t, *args, **kwargs)

    monkeypatch.setattr(ttnn, "deallocate", _recording_deallocate)

    captured: Dict[str, Any] = {}

    def _run_in_inner_scope() -> None:
        sender = bridge.DisaggregatedWeightSender(
            mesh_device=device,
            template_weights={"w": w1},
            transfer_client=_UnsettledClient(),
            pb_path=str(tmp_path / "gc_retain.pb"),
        )
        captured["sender_ref"] = weakref.ref(sender)
        captured["pad_addr"] = int(ttnn.get_device_tensors(sender.send_pads["w"])[0].buffer_address())
        try:
            with expect_error(bridge.TransferMigrationError, "still reading pads"):
                sender.send_weights({"w": w1}, dst_slot=0)
            captured["migration_id"] = sender.unsettled_migration_id
        finally:
            sender.close()

    try:
        _run_in_inner_scope()
        gc.collect()

        mid = captured["migration_id"]
        assert mid is not None
        assert captured["sender_ref"]() is None
        assert deallocated == []
        assert mid in bridge.retained_unsettled_migration_ids()

        retained_entries = [pads for (_, m), (_, pads) in bridge._RETAINED_UNSETTLED_PADS.items() if m == mid]
        assert len(retained_entries) == 1
        retained_pad = retained_entries[0]["w"]
        assert int(ttnn.get_device_tensors(retained_pad)[0].buffer_address()) == captured["pad_addr"]
        assert torch.equal(ttnn.to_torch(retained_pad), exp1)
        del retained_entries, retained_pad

        with expect_error(ValueError, "confirmed_stopped=True"):
            bridge.release_retained_unsettled_pads(mid)

        released = bridge.release_retained_unsettled_pads(mid, confirmed_stopped=True)
        assert released == 1
        assert len(deallocated) == 1
        assert mid not in bridge.retained_unsettled_migration_ids()
    finally:
        if bridge.retained_unsettled_migration_ids():
            bridge.release_retained_unsettled_pads(confirmed_stopped=True)


def test_disaggregated_weight_sender_connection_refused_does_not_fence(tmp_path, expect_error):
    device = _device()
    w, _ = _make_bf16_tensor(device, (1, 1, 32, 32), seed=431)
    # Grab an unused loopback port and close it immediately so TCP connect fails with ECONNREFUSED.
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        unused_port = sock.getsockname()[1]

    sender = bridge.DisaggregatedWeightSender(
        mesh_device=device,
        template_weights={"w": w},
        transfer_url=f"http://127.0.0.1:{unused_port}",
        pb_path=str(tmp_path / "conn_refused.pb"),
        http_timeout_s=2.0,
    )
    try:
        with expect_error(RuntimeError, "transport error"):
            sender.send_weights({"w": w}, dst_slot=0)
        assert sender.unsettled_migration_id is None
        sender.close()
        assert sender.send_pads == {}
    finally:
        sender.close()


def test_disaggregated_weight_sender_timeout_fences_pads_until_settled(tmp_path, expect_error):
    device = _device()
    w1, exp1 = _make_bf16_tensor(device, (1, 1, 64, 64), seed=441)
    w2, exp2 = _make_bf16_tensor(device, (1, 1, 64, 64), seed=442)
    release_first = threading.Event()
    first_entered = threading.Event()
    settled_ids: set[int] = set()
    post_count = {"n": 0}

    class _SlowMigrateHandler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            mid = payload["migration_id"]
            post_count["n"] += 1
            if post_count["n"] == 1:
                first_entered.set()
                release_first.wait(timeout=10.0)
            settled_ids.add(mid)
            body = json.dumps({"status": "SUCCESSFUL", "settled": True, "migrationId": mid}).encode("utf-8")
            try:
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def do_GET(self):
            if self.path.startswith("/migrations/"):
                mid = int(self.path.rsplit("/", 1)[-1])
                is_settled = mid in settled_ids
                body = json.dumps(
                    {
                        "migrationId": mid,
                        "settled": is_settled,
                        "status": "SUCCESSFUL" if is_settled else "IN_PROGRESS",
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def log_message(self, format, *args):
            pass

    srv, thread, base_url = _serve_http(_SlowMigrateHandler)
    sender = None
    try:
        sender = bridge.DisaggregatedWeightSender(
            mesh_device=device,
            template_weights={"w": w1},
            transfer_url=base_url,
            pb_path=str(tmp_path / "timeout_fence.pb"),
            http_timeout_s=0.15,
        )
        with expect_error(RuntimeError, "transport error"):
            sender.send_weights({"w": w1}, dst_slot=0)
        assert first_entered.is_set()
        assert sender.unsettled_migration_id is not None

        # Retry with different weights is refused and leaves the pad contents bit-exact unchanged.
        with expect_error(RuntimeError, "unsettled"):
            sender.send_weights({"w": w2}, dst_slot=0)
        assert torch.equal(ttnn.to_torch(sender.send_pads["w"]), exp1)

        # close() also refuses to deallocate pads while the transfer is still unsettled.
        sender.close()
        assert sender.send_pads
        assert torch.equal(ttnn.to_torch(sender.send_pads["w"]), exp1)
        assert sender.wait_settled(timeout_s=0.05, poll_interval_s=0.01) is False

        # Once the server finishes the first migration, wait_settled() clears the fence.
        release_first.set()
        assert sender.wait_settled(timeout_s=2.0, poll_interval_s=0.01) is True
        assert sender.unsettled_migration_id is None

        # Subsequent send and close now succeed cleanly.
        stats2 = sender.send_weights({"w": w2}, dst_slot=0)
        assert stats2.response["status"] == "SUCCESSFUL"
        assert torch.equal(ttnn.to_torch(sender.send_pads["w"]), exp2)
        sender.close()
        assert sender.send_pads == {}
    finally:
        release_first.set()
        if sender is not None:
            if sender.unsettled_migration_id is not None:
                sender.abandon_unsettled_migration(confirmed_stopped=True)
            sender.close()
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=5.0)


def test_disaggregated_weight_bridge_layout_digest_handshake(tmp_path, expect_error):
    device = _device()
    w, _ = _make_bf16_tensor(device, (1, 1, 64, 64), seed=451)
    w_other, _ = _make_bf16_tensor(device, (1, 1, 32, 128), seed=452)
    sender = bridge.DisaggregatedWeightSender(
        mesh_device=device,
        template_weights={"w": w},
        transfer_url="http://127.0.0.1:1",
        pb_path=str(tmp_path / "s.pb"),
    )
    receiver_ok = bridge.DisaggregatedWeightReceiver(
        submeshes=[device],
        manifest=weight_table.extract_weight_manifest({"w": w}),
        pb_path=str(tmp_path / "r_ok.pb"),
    )
    receiver_bad = bridge.DisaggregatedWeightReceiver(
        submeshes=[device],
        manifest=weight_table.extract_weight_manifest({"w": w_other}),
        pb_path=str(tmp_path / "r_bad.pb"),
    )
    try:
        assert sender.layout_digest == receiver_ok.layout_digest
        sender.verify_receiver_layout(receiver_ok.layout_digest)
        with expect_error(RuntimeError, "layout digest mismatch"):
            sender.verify_receiver_layout(receiver_bad.layout_digest)
    finally:
        sender.close()
        receiver_ok.close()
        receiver_bad.close()


def test_disaggregated_weight_receiver_single_slot_default_validation_and_close(monkeypatch, tmp_path, expect_error):
    device = _device()
    src_s0, exp_s0 = _make_bf16_tensor(device, (1, 1, 64, 64), seed=501)
    manifest = weight_table.extract_weight_manifest({"w": src_s0})

    with expect_error(ValueError, "num_slots >= 1"):
        bridge.DisaggregatedWeightReceiver(
            submeshes=[device],
            manifest=manifest,
            pb_path=str(tmp_path / "bad.pb"),
            num_slots=0,
        )
    with expect_error(ValueError, "at least one submesh"):
        bridge.DisaggregatedWeightReceiver(
            submeshes=[],
            manifest=manifest,
            pb_path=str(tmp_path / "empty.pb"),
        )
    with expect_error(NotImplementedError, "#70992"):
        bridge.DisaggregatedWeightReceiver(
            submeshes=[device, device],
            manifest=manifest,
            pb_path=str(tmp_path / "multi_submesh.pb"),
        )

    # Bad max_chunk_bytes during build_weight_chunk_table deallocates every allocated receiver slot pad.
    deallocated: List[Any] = []
    orig_deallocate = ttnn.deallocate

    def _recording_deallocate(t, *args, **kwargs):
        deallocated.append(t)
        return orig_deallocate(t, *args, **kwargs)

    monkeypatch.setattr(ttnn, "deallocate", _recording_deallocate)
    with expect_error(ValueError, "positive multiple of 2048"):
        bridge.DisaggregatedWeightReceiver(
            submeshes=[device],
            manifest=manifest,
            max_chunk_bytes=1024,
            num_slots=2,
            pb_path=str(tmp_path / "bad_chunk.pb"),
        )
    assert len(deallocated) == 2
    monkeypatch.setattr(ttnn, "deallocate", orig_deallocate)

    pb_path = str(tmp_path / "rollout_1slot.pb")
    receiver = bridge.DisaggregatedWeightReceiver(
        submeshes=[device],
        manifest=manifest,
        mesh_id_override=None,
        pb_path=pb_path,
    )
    try:
        assert receiver.host_name == "rollout-0"
        assert receiver.num_slots == 1
        assert receiver.active_slot == 0
        assert receiver.next_landing_slot() == 0

        with expect_error(ValueError, "slot must be"):
            receiver.slot_weight_dicts(-1)
        with expect_error(ValueError, "slot must be"):
            receiver.slot_weight_dicts(1)
        with expect_error(ValueError, "slot must be"):
            receiver.slot_weight_dicts(False)

        ttnn.copy(src_s0, receiver.slot_pads[0]["w"][0])
        ttnn.synchronize_device(device)

        reconstructed = reassemble_slot_tensors_from_table(
            receiver.table,
            {"w": receiver.slot_pads[0]["w"][0]},
            slot=0,
            num_banks=weight_table._num_dram_banks(device),
        )
        assert torch.equal(reconstructed["w"], exp_s0)

        sampler, events, committed = _make_recording_sampler(monkeypatch)
        receiver.commit_slot(0, sampler=sampler, version=1)
        assert events == ["update:1", "sync"]
        assert receiver.active_slot == 0
        assert receiver.next_landing_slot() == 0
        assert torch.equal(committed[0][1], exp_s0)

        receiver.close()
        receiver.close()
        assert receiver.slot_pads == []
        with expect_error(RuntimeError, "closed"):
            receiver.commit_slot(0, sampler=sampler, version=2)
    finally:
        receiver.close()


def test_disaggregated_weight_receiver_ping_pong_slots_and_commit(monkeypatch, tmp_path):
    device = _device()
    src_s0, exp_s0 = _make_bf16_tensor(device, (1, 1, 64, 64), seed=511)
    src_s1, exp_s1 = _make_bf16_tensor(device, (1, 1, 64, 64), seed=512)
    manifest = weight_table.extract_weight_manifest({"w": src_s0})

    pb_path = str(tmp_path / "rollout.pb")
    receiver = bridge.DisaggregatedWeightReceiver(
        submeshes=[device],
        manifest=manifest,
        pb_path=pb_path,
        num_slots=2,
    )
    try:
        assert receiver.active_slot == 0
        assert receiver.next_landing_slot() == 1

        ttnn.copy(src_s0, receiver.slot_pads[0]["w"][0])
        ttnn.copy(src_s1, receiver.slot_pads[1]["w"][0])
        ttnn.synchronize_device(device)

        sampler, events, committed = _make_recording_sampler(monkeypatch)
        receiver.commit_slot(1, sampler=sampler, version=1)
        assert events == ["update:1", "sync"]
        assert receiver.active_slot == 1
        assert receiver.next_landing_slot() == 0
        assert torch.equal(committed[0][1], exp_s1)

        events.clear()
        receiver.commit_slot(0, sampler=sampler, version=2)
        assert events == ["update:2", "sync"]
        assert receiver.active_slot == 0
        assert receiver.next_landing_slot() == 1
        assert torch.equal(committed[1][1], exp_s0)
    finally:
        receiver.close()


def test_disaggregated_weight_bridge_rejects_multi_device_meshes(fresh_device_mesh, tmp_path, expect_error):
    with fresh_device_mesh((1, 2), ("dp", "tp"), what="disaggregated_bridge 1x2"):
        mesh_1x2 = _device()
        src, _ = _make_bf16_tensor(mesh_1x2, (1, 1, 64, 128), seed=601)
        manifest = weight_table.extract_weight_manifest({"w": src})
        with expect_error(NotImplementedError, "#70992"):
            bridge.DisaggregatedWeightSender(
                mesh_device=mesh_1x2,
                template_weights={"w": src},
                transfer_url="http://127.0.0.1:1",
                pb_path=str(tmp_path / "train_1x2.pb"),
            )
        with expect_error(NotImplementedError, "#70992"):
            bridge.DisaggregatedWeightReceiver(
                submeshes=[mesh_1x2],
                manifest=manifest,
                pb_path=str(tmp_path / "rollout_1x2.pb"),
            )


def test_disaggregated_weight_sender_custom_transfer_client_and_default_mesh_id(tmp_path, expect_error):
    """Non-HTTP TransferServiceClient injection works and mesh_id_override defaults to None (real FabricNodeId)."""
    import inspect

    assert inspect.signature(bridge.DisaggregatedWeightSender.__init__).parameters["mesh_id_override"].default is None
    assert inspect.signature(bridge.DisaggregatedWeightReceiver.__init__).parameters["mesh_id_override"].default is None

    class _FakeTransferClient:
        def __init__(self) -> None:
            self.calls: list[dict] = []
            self.fail_mode: str = ""
            self.settled_now = False

        def wait_ready(self, timeout_s: float = 120.0) -> dict:
            return {"status": "ok"}

        def migrate(self, **kwargs) -> dict:
            self.calls.append(kwargs)
            if self.fail_mode == "unsettled":
                raise bridge.TransferMigrationError("in-flight error", settled=False)
            if self.fail_mode == "unexpected":
                raise RuntimeError("unexpected non-TransferMigrationError crash")
            return {"status": "SUCCESSFUL", "migrationId": kwargs["migration_id"]}

        def wait_settled(self, migration_id: int, *, timeout_s: float = 30.0, poll_interval_s: float = 0.25) -> bool:
            return self.settled_now

    device = _device()
    src, _ = _make_bf16_tensor(device, (1, 1, 32, 64), seed=701)
    manifest = weight_table.extract_weight_manifest({"w": src})
    client = _FakeTransferClient()
    sender = bridge.DisaggregatedWeightSender(
        mesh_device=device,
        template_weights={"w": src},
        transfer_client=client,
        pb_path=str(tmp_path / "custom_client.pb"),
    )
    receiver = bridge.DisaggregatedWeightReceiver(
        submeshes=[device],
        manifest=manifest,
        pb_path=str(tmp_path / "default_mesh_id_recv.pb"),
    )
    try:
        assert sender.transfer_url is None
        assert sender.http_timeout_s is None

        # Default mesh_id_override=None preserves the device's real FabricNodeId on both tables.
        expected_node = device.get_fabric_node_id(ttnn.MeshCoordinate(0, 0))
        assert sender.table.get_host(expected_node) == "trainer-0"
        sender_loc = sender.table.lookup(layer=0, position=0, slot=0, config_id=0)
        assert list(sender.table.get_device_group(sender_loc.device_group_index).fabric_node_ids) == [expected_node]

        assert receiver.table.get_host(expected_node) == "rollout-0"
        recv_loc = receiver.table.lookup(layer=0, position=0, slot=0, config_id=0)
        assert list(receiver.table.get_device_group(recv_loc.device_group_index).fabric_node_ids) == [expected_node]

        assert sender.wait_ready() == {"status": "ok"}
        stats = sender.send_weights({"w": src}, dst_slot=0)
        assert len(client.calls) == 1
        assert stats.response["status"] == "SUCCESSFUL"

        client.fail_mode = "unsettled"
        with expect_error(bridge.TransferMigrationError, "in-flight error"):
            sender.send_weights({"w": src}, dst_slot=0)
        assert sender.unsettled_migration_id is not None
        assert sender.unsettled_migration_id in bridge.retained_unsettled_migration_ids()
        assert sender.wait_settled(timeout_s=0.0, poll_interval_s=0.0) is False
        client.settled_now = True
        assert sender.wait_settled(timeout_s=0.0, poll_interval_s=0.0) is True
        assert sender.unsettled_migration_id is None
        assert bridge.retained_unsettled_migration_ids() == ()

        # Non-TransferMigrationError exceptions hit the conservative BaseException fence.
        client.fail_mode = "unexpected"
        client.settled_now = False
        with expect_error(RuntimeError, "unexpected non-TransferMigrationError crash"):
            sender.send_weights({"w": src}, dst_slot=0)
        assert sender.unsettled_migration_id is not None
        assert sender.unsettled_migration_id in bridge.retained_unsettled_migration_ids()
        with expect_error(RuntimeError, "unsettled"):
            sender.send_weights({"w": src}, dst_slot=0)
        client.settled_now = True
        assert sender.wait_settled(timeout_s=0.0, poll_interval_s=0.0) is True
        assert sender.unsettled_migration_id is None
        assert bridge.retained_unsettled_migration_ids() == ()
    finally:
        if sender.unsettled_migration_id is not None:
            sender.abandon_unsettled_migration(confirmed_stopped=True)
        sender.close()
        receiver.close()
