# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Device tests for disaggregated GRPO weight bridge (`disaggregated_weight_bridge.py`)."""

from __future__ import annotations

import http.client
import json
import math
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Tuple

import pytest
import torch
import ttnn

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


def _reassemble_slot_tensors_from_table(
    table: Any,
    slot_pad: Dict[str, ttnn.Tensor],
    *,
    slot: int,
    num_banks: int,
) -> Dict[str, torch.Tensor]:
    tile_bytes = weight_table.BF16_TILE_BYTES

    tensor_info: Dict[str, Tuple[int, Tuple[int, ...], Tuple[int, ...], int, bytearray, list[bool]]] = {}
    ranges: list[Tuple[int, int, int, str]] = []
    for key in sorted(slot_pad.keys()):
        chip0 = ttnn.get_device_tensors(slot_pad[key])[0]
        base = int(chip0.buffer_address())
        logical = tuple(int(d) for d in chip0.shape)
        padded = tuple(int(d) for d in chip0.padded_shape)
        num_tiles = math.prod(padded) // (weight_table.TILE_HEIGHT * weight_table.TILE_WIDTH)
        buf = bytearray(num_tiles * tile_bytes)
        seen = [False] * num_tiles
        tensor_info[key] = (base, logical, padded, num_tiles, buf, seen)
        for bank in range(min(num_banks, num_tiles)):
            tiles_on_bank = (num_tiles - bank + num_banks - 1) // num_banks
            ranges.append((bank, base, base + tiles_on_bank * tile_bytes, key))

    for cfg_id in range(table.num_configs()):
        cfg = table.config(cfg_id)
        for pos in range(cfg.max_sequence_length):
            loc = table.lookup(layer=0, position=pos, slot=slot, config_id=cfg_id)
            raw = table.read_device_chunk(layer=0, position=pos, slot=slot, config_id=cfg_id)
            assert len(raw) == cfg.chunk_size_bytes == loc.size_bytes
            bank = int(loc.noc_addr) >> 32
            offset = int(loc.noc_addr) & 0xFFFFFFFF

            matched_key = None
            for r_bank, r_start, r_end, r_key in ranges:
                if r_bank == bank and r_start <= offset and offset + len(raw) <= r_end:
                    matched_key = r_key
                    break
            assert matched_key is not None, f"chunk (bank={bank}, offset=0x{offset:x}, len={len(raw)}) outside all pads"

            base, _, _, _, buf, seen = tensor_info[matched_key]
            assert (offset - base) % tile_bytes == 0
            k0 = (offset - base) // tile_bytes
            n_chunk_tiles = len(raw) // tile_bytes
            for i in range(n_chunk_tiles):
                tile_idx = bank + (k0 + i) * num_banks
                assert not seen[tile_idx], f"{matched_key}: tile {tile_idx} visited twice"
                seen[tile_idx] = True
                buf[tile_idx * tile_bytes : (tile_idx + 1) * tile_bytes] = raw[i * tile_bytes : (i + 1) * tile_bytes]

    out: Dict[str, torch.Tensor] = {}
    for key, (_, logical, padded, _, buf, seen) in tensor_info.items():
        assert all(seen), f"{key}: missing {seen.count(False)} tiles from readback"
        raw_bf16 = torch.frombuffer(buf, dtype=torch.uint16).view(torch.bfloat16)
        lead = padded[:-2]
        ht, wt = padded[-2] // weight_table.TILE_HEIGHT, padded[-1] // weight_table.TILE_WIDTH
        tiles = raw_bf16.reshape(*lead, ht, wt, 2, 2, 16, 16)
        perm = (*range(len(lead)), len(lead), len(lead) + 2, len(lead) + 4, len(lead) + 1, len(lead) + 3, len(lead) + 5)
        full = tiles.permute(*perm).reshape(padded)
        slices = tuple(slice(0, d) for d in logical)
        out[key] = full[slices].clone()
    return out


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
        readback1 = _reassemble_slot_tensors_from_table(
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
        readback2 = _reassemble_slot_tensors_from_table(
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


def test_disaggregated_weight_sender_validation_cleanup_and_errors(tmp_path, expect_error):
    device = _device()
    w, _ = _make_bf16_tensor(device, (1, 1, 32, 32), seed=401)
    bad_shape, _ = _make_bf16_tensor(device, (1, 1, 32, 64), seed=402)
    fp32 = ttnn.from_torch(
        torch.zeros((1, 1, 32, 32), dtype=torch.float32),
        dtype=ttnn.float32,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )

    # Bad max_chunk_bytes fails during build_weight_chunk_table and cleans up allocated pads.
    with expect_error(ValueError, "positive multiple of 2048"):
        bridge.DisaggregatedWeightSender(
            mesh_device=device,
            template_weights={"w": w},
            transfer_url="http://127.0.0.1:1",
            max_chunk_bytes=1024,
            pb_path=str(tmp_path / "never.pb"),
        )

    mode = {"val": "failed_json"}

    class _ErrHandler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            if mode["val"] == "failed_json":
                body = json.dumps({"status": "FAILED", "reason": "peer down"}).encode("utf-8")
                code = 200
            elif mode["val"] == "invalid_json":
                body = b"not-json{"
                code = 200
            elif mode["val"] == "non_dict":
                body = b'["ok"]'
                code = 200
            elif mode["val"] == "unsettled":
                body = json.dumps({"status": "SUCCESSFUL", "settled": False}).encode("utf-8")
                code = 200
            elif mode["val"] == "bad_migration_id":
                body = json.dumps(
                    {"status": "SUCCESSFUL", "settled": True, "migrationId": payload["migration_id"] + 99}
                ).encode("utf-8")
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

        with expect_error(RuntimeError, "peer down"):
            sender.send_weights({"w": w}, dst_slot=0)

        mode["val"] = "invalid_json"
        with expect_error(RuntimeError, "invalid JSON"):
            sender.send_weights({"w": w}, dst_slot=0)

        mode["val"] = "non_dict"
        with expect_error(RuntimeError, "non-object JSON"):
            sender.send_weights({"w": w}, dst_slot=0)

        mode["val"] = "bad_migration_id"
        with expect_error(RuntimeError, "migrationId"):
            sender.send_weights({"w": w}, dst_slot=0)

        mode["val"] = "http_500"
        with expect_error(RuntimeError, "HTTP 500"):
            sender.send_weights({"w": w}, dst_slot=0)

        mode["val"] = "unsettled"
        with expect_error(RuntimeError, "settled=False"):
            sender.send_weights({"w": w}, dst_slot=0)

        # Unsettled migration fences the publish pad against overwrite and premature close().
        assert sender.unsettled_migration_id is not None
        with expect_error(RuntimeError, "unsettled"):
            sender.send_weights({"w": w}, dst_slot=0)
        sender.close()
        assert sender.send_pads
        with expect_error(ValueError, "confirmed_stopped=True"):
            sender.abandon_unsettled_migration()
        sender.abandon_unsettled_migration(confirmed_stopped=True)
        assert sender.unsettled_migration_id is None
        sender.close()
        assert sender.send_pads == {}
    finally:
        if sender is not None:
            if sender.unsettled_migration_id is not None:
                sender.abandon_unsettled_migration(confirmed_stopped=True)
            sender.close()
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=5.0)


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
    with expect_error(ValueError, "duplicate FabricNodeId"):
        bridge.DisaggregatedWeightReceiver(
            submeshes=[device, device],
            manifest=manifest,
            pb_path=str(tmp_path / "multi_submesh.pb"),
        )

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

        reconstructed = _reassemble_slot_tensors_from_table(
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


def test_disaggregated_weight_bridge_multi_device_sharded_live_weights_and_host_tensors(
    fresh_device_mesh, tmp_path, expect_error
):
    with fresh_device_mesh((1, 2), ("dp", "tp"), what="disaggregated_bridge 1x2"):
        mesh_1x2 = _device()
        torch.manual_seed(601)
        full_w1 = torch.randn((1, 1, 64, 128), dtype=torch.bfloat16)
        full_w2 = torch.randn((1, 1, 64, 128), dtype=torch.bfloat16)
        t_sharded = ttnn.from_torch(
            full_w1,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=mesh_1x2,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensorToMesh(mesh_1x2, dim=3),
        )
        t_rm = ttnn.from_torch(
            torch.randn((1, 1, 16, 64), dtype=torch.bfloat16),
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh_1x2,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

        sender = bridge.DisaggregatedWeightSender(
            mesh_device=mesh_1x2,
            template_weights={"w_sharded": t_sharded, "w_rm": t_rm},
            transfer_url="http://127.0.0.1:1",
            pb_path=str(tmp_path / "train_1x2.pb"),
            allow_sharded=True,
            allow_row_major=True,
        )
        receiver = bridge.DisaggregatedWeightReceiver(
            submeshes=[mesh_1x2],
            live_weights=[{"w_sharded": t_sharded, "w_rm": t_rm}],
            pb_path=str(tmp_path / "rollout_1x2.pb"),
            allow_sharded=True,
            allow_row_major=True,
        )
        try:
            assert receiver.direct_dram is True
            sender.verify_receiver_layout(receiver.layout_digest)

            # Pack host torch.Tensor into sharded pad and verify both chips get their exact half.
            rm_host = torch.randn((1, 1, 16, 64), dtype=torch.bfloat16)
            sender.pack_weights({"w_sharded": full_w2, "w_rm": rm_host})
            c0, c1 = ttnn.get_device_tensors(sender.send_pads["w_sharded"])
            assert torch.equal(ttnn.to_torch(c0), full_w2[:, :, :, :64])
            assert torch.equal(ttnn.to_torch(c1), full_w2[:, :, :, 64:])

            # Pre-validation rejects bad host tensor BEFORE modifying any pad.
            bad_rm = torch.randn((1, 1, 16, 32), dtype=torch.bfloat16)
            with expect_error(ValueError, "host shape"):
                sender.pack_weights({"w_sharded": full_w1, "w_rm": bad_rm})
            c0_after, c1_after = ttnn.get_device_tensors(sender.send_pads["w_sharded"])
            assert torch.equal(ttnn.to_torch(c0_after), full_w2[:, :, :, :64])
            assert torch.equal(ttnn.to_torch(c1_after), full_w2[:, :, :, 64:])

            # Pre-validation rejects shard-topology mismatch (replicated tensor with same local shape)
            # and layout mismatch (TILE vs ROW_MAJOR with same shape) BEFORE modifying any pad.
            t_rep_same_local = ttnn.from_torch(
                full_w1[:, :, :, :64],
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=mesh_1x2,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_1x2),
            )
            with expect_error(ValueError, "shard_dims"):
                sender.pack_weights({"w_sharded": t_rep_same_local, "w_rm": t_rm})

            t_tile_for_rm = ttnn.from_torch(
                torch.randn((1, 1, 16, 64), dtype=torch.bfloat16),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=mesh_1x2,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_1x2),
            )
            with expect_error(ValueError, "layout"):
                sender.pack_weights({"w_sharded": t_sharded, "w_rm": t_tile_for_rm})
            c0_still, c1_still = ttnn.get_device_tensors(sender.send_pads["w_sharded"])
            assert torch.equal(ttnn.to_torch(c0_still), full_w2[:, :, :, :64])
            assert torch.equal(ttnn.to_torch(c1_still), full_w2[:, :, :, 64:])

            # Closing a live_weights receiver must NOT deallocate the caller's live tensors.
            receiver.close()
            live_c0, live_c1 = ttnn.get_device_tensors(t_sharded)
            assert torch.equal(ttnn.to_torch(live_c0), full_w1[:, :, :, :64])
            assert torch.equal(ttnn.to_torch(live_c1), full_w1[:, :, :, 64:])
        finally:
            receiver.close()
            sender.close()


def test_disaggregated_weight_receiver_replicated_live_weights_matches_default_sender_digest(tmp_path):
    """Replicated TILE live_weights with default flags produces the same v1 layout digest as default sender."""
    device = _device()
    w, _ = _make_bf16_tensor(device, (1, 1, 64, 64), seed=711)
    sender = bridge.DisaggregatedWeightSender(
        mesh_device=device,
        template_weights={"w": w},
        transfer_url="http://127.0.0.1:1",
        pb_path=str(tmp_path / "s_live.pb"),
    )
    receiver = bridge.DisaggregatedWeightReceiver(
        submeshes=[device],
        live_weights=[{"w": w}],
        pb_path=str(tmp_path / "r_live.pb"),
    )
    try:
        assert receiver.direct_dram is True
        assert sender.layout_digest == receiver.layout_digest
        sender.verify_receiver_layout(receiver.layout_digest)
    finally:
        receiver.close()
        sender.close()


def test_disaggregated_weight_sender_custom_transfer_client_and_default_mesh_id(tmp_path, expect_error):
    """Non-HTTP TransferServiceClient injection works and mesh_id_override defaults to None."""
    import inspect

    assert inspect.signature(bridge.DisaggregatedWeightSender.__init__).parameters["mesh_id_override"].default is None
    assert inspect.signature(bridge.DisaggregatedWeightReceiver.__init__).parameters["mesh_id_override"].default is None

    class _FakeTransferClient:
        def __init__(self) -> None:
            self.calls: list[dict] = []
            self.fail_unsettled = False
            self.settled_now = False

        def wait_ready(self, timeout_s: float = 120.0) -> dict:
            return {"status": "ok"}

        def migrate(self, **kwargs) -> dict:
            self.calls.append(kwargs)
            if self.fail_unsettled:
                raise bridge.TransferMigrationError("in-flight error", settled=False)
            return {"status": "SUCCESSFUL", "migrationId": kwargs["migration_id"]}

        def wait_settled(self, migration_id: int, *, timeout_s: float = 30.0, poll_interval_s: float = 0.25) -> bool:
            return self.settled_now

    device = _device()
    src, _ = _make_bf16_tensor(device, (1, 1, 32, 64), seed=701)
    client = _FakeTransferClient()
    sender = bridge.DisaggregatedWeightSender(
        mesh_device=device,
        template_weights={"w": src},
        transfer_client=client,
        pb_path=str(tmp_path / "custom_client.pb"),
    )
    try:
        assert sender.wait_ready() == {"status": "ok"}
        stats = sender.send_weights({"w": src}, dst_slot=0)
        assert len(client.calls) == 1
        assert stats.response["status"] == "SUCCESSFUL"

        client.fail_unsettled = True
        with expect_error(bridge.TransferMigrationError, "in-flight error"):
            sender.send_weights({"w": src}, dst_slot=0)
        assert sender.unsettled_migration_id is not None
        assert sender.wait_settled(timeout_s=0.0, poll_interval_s=0.0) is False
        client.settled_now = True
        assert sender.wait_settled(timeout_s=0.0, poll_interval_s=0.0) is True
        assert sender.unsettled_migration_id is None
    finally:
        sender.close()
