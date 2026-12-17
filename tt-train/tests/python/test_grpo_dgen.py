# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Device tests for disaggregated GRPO weight staging and ``KvChunkAddressTable`` export."""

from __future__ import annotations

import json
import math
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Sequence, Tuple

import pytest
import torch
import ttml
import ttnn

from ttml.trainers.grpo_trainer.dgen import kvm_weight_bridge, weight_table

pytestmark = pytest.mark.requires_device


def _device() -> ttnn.MeshDevice:
    return ttml.autograd.AutoContext.get_instance().get_device()


def _make_bf16_tensor(
    device: ttnn.MeshDevice,
    shape: Sequence[int],
    *,
    seed: int = 0,
    dtype: ttnn.DataType = ttnn.bfloat16,
    layout: ttnn.Layout = ttnn.TILE_LAYOUT,
    memory_config: ttnn.MemoryConfig = ttnn.DRAM_MEMORY_CONFIG,
) -> Tuple[ttnn.Tensor, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    torch_dtype = torch.float32 if dtype == ttnn.float32 else torch.bfloat16
    host = torch.randn(tuple(shape), generator=gen, dtype=torch_dtype)
    dev_t = ttnn.from_torch(
        host,
        dtype=dtype,
        layout=layout,
        device=device,
        memory_config=memory_config,
        mesh_mapper=ttnn.replicate_tensor_to_mesh_mapper(device),
    )
    return dev_t, host


def _reassemble_slot_tensors_from_table(
    table: ttnn.experimental.disaggregation.KvChunkAddressTable,
    slot_pad: Dict[str, ttnn.Tensor],
    *,
    slot: int,
    num_banks: int,
) -> Dict[str, torch.Tensor]:
    tile_bytes = weight_table.BF16_TILE_BYTES

    # Map each tensor's per-bank DRAM address range -> (key, base_addr, num_tiles, tile_buf).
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
        out[key] = full[slices].contiguous()
    return out


def test_validate_weight_tensor_checks_contract():
    device = _device()

    good, _ = _make_bf16_tensor(device, (1, 1, 64, 64), seed=1)
    weight_table.validate_weight_tensor("w.good", good)

    bad_dtype, _ = _make_bf16_tensor(device, (1, 1, 64, 64), seed=2, dtype=ttnn.float32)
    with pytest.raises(ValueError, match="bfloat16"):
        weight_table.validate_weight_tensor("w.dtype", bad_dtype)

    bad_layout, _ = _make_bf16_tensor(device, (1, 1, 64, 64), seed=3, layout=ttnn.ROW_MAJOR_LAYOUT)
    with pytest.raises(ValueError, match="TILE_LAYOUT"):
        weight_table.validate_weight_tensor("w.layout", bad_layout)

    bad_mem, _ = _make_bf16_tensor(device, (1, 1, 64, 64), seed=4, memory_config=ttnn.L1_MEMORY_CONFIG)
    with pytest.raises(ValueError, match="DRAM_MEMORY_CONFIG"):
        weight_table.validate_weight_tensor("w.mem", bad_mem)


def test_extract_weight_manifest_is_sorted_and_serializable():
    device = _device()
    w1, _ = _make_bf16_tensor(device, (1, 1, 64, 128), seed=10)
    w2, _ = _make_bf16_tensor(device, (1, 1, 256, 64), seed=11)

    manifest = weight_table.extract_weight_manifest(
        {
            "model.layers.1.mlp.down_proj.weight": w1,
            "model.embed_tokens.weight": w2,
        }
    )
    assert manifest == [
        {"key": "model.embed_tokens.weight", "shape": [1, 1, 256, 64], "dtype": "BFLOAT16", "layout": "TILE"},
        {
            "key": "model.layers.1.mlp.down_proj.weight",
            "shape": [1, 1, 64, 128],
            "dtype": "BFLOAT16",
            "layout": "TILE",
        },
    ]
    assert json.loads(json.dumps(manifest)) == manifest


def test_tensor_bank_chunks_coalescing_and_256kib_cap():
    device = _device()
    num_banks = weight_table._num_dram_banks(device)
    t, _ = _make_bf16_tensor(device, (1, 1, 640, 1952), seed=20)
    chip0 = ttnn.get_device_tensors(t)[0]
    base_addr = int(chip0.buffer_address())

    tiers = weight_table._resolve_chunk_tiers(weight_table.DEFAULT_MAX_CHUNK_BYTES)
    by_tier = weight_table._tensor_bank_chunks(chip0, num_banks=num_banks, tier_sizes=tiers)

    assert all(tb <= 256 * 1024 for tb in by_tier)
    num_tiles = (640 // 32) * (1952 // 32)
    total_bytes = sum(tb * len(chunks) for tb, chunks in by_tier.items())
    assert total_bytes == num_tiles * weight_table.BF16_TILE_BYTES

    if num_banks == 8:
        assert len(by_tier[256 * 1024]) == 8
        assert len(by_tier[32 * 1024]) == 8
        assert len(by_tier[4 * 1024]) == 32
        assert len(by_tier[2 * 1024]) == 4

    tiles_on_bank0 = (num_tiles + num_banks - 1) // num_banks
    bank0_runs = sorted((off, tb) for tb, chunks in by_tier.items() for b, off in chunks if b == 0)
    cursor = base_addr
    for off, tb in bank0_runs:
        assert off == cursor
        cursor += tb
    assert cursor == base_addr + tiles_on_bank0 * weight_table.BF16_TILE_BYTES


def test_build_weight_kv_chunk_table_readback_and_protobuf_roundtrip(tmp_path):
    device = _device()
    disagg = ttnn.experimental.disaggregation
    num_banks = weight_table._num_dram_banks(device)

    specs = {
        "a.weight": (1, 1, 640, 1952),
        "b.weight": (1, 1, 32, 96),
        "c.weight": (1, 1, 17, 50),
    }
    expected_by_slot: list[Dict[str, torch.Tensor]] = []
    source_by_slot: list[Dict[str, ttnn.Tensor]] = []
    for slot_idx in range(2):
        src_dict: Dict[str, ttnn.Tensor] = {}
        exp_dict: Dict[str, torch.Tensor] = {}
        for key_idx, (key, shape) in enumerate(sorted(specs.items())):
            dev_t, host_t = _make_bf16_tensor(device, shape, seed=100 * slot_idx + key_idx + 1)
            src_dict[key] = dev_t
            exp_dict[key] = host_t
        source_by_slot.append(src_dict)
        expected_by_slot.append(exp_dict)

    manifest = weight_table.extract_weight_manifest(source_by_slot[0])
    slots = weight_table.allocate_weight_pads(manifest, device, num_slots=2)
    assert len(slots) == 2

    for slot_idx in range(2):
        for key in specs:
            ttnn.copy(source_by_slot[slot_idx][key], slots[slot_idx][key])
    ttnn.synchronize_device(device)

    pb_path = str(tmp_path / "weights.pb")
    table, summary = weight_table.build_weight_kv_chunk_table(
        slots,
        devices=device,
        host_name="worker-0",
        max_chunk_bytes=256 * 1024,
        pb_path=pb_path,
    )

    assert summary.num_tensors == 3
    assert summary.num_slots == 2
    assert summary.num_dram_banks == num_banks
    assert summary.keys == ("a.weight", "b.weight", "c.weight")
    assert summary.pb_path == pb_path
    assert table.num_configs() == len(summary.tier_chunk_counts)

    for cfg_id in range(table.num_configs()):
        cfg = table.config(cfg_id)
        assert cfg.tensor_type == disagg.KvChunkTensorType.Snapshot
        assert cfg.num_layers == 1
        assert cfg.num_slots == 2
        assert cfg.chunk_size_bytes <= 256 * 1024

    if num_banks == 8:
        tier_sizes_present = {tb for tb, _ in summary.tier_chunk_counts}
        assert tier_sizes_present == {256 * 1024, 32 * 1024, 4 * 1024, 2 * 1024}

    node = device.get_fabric_node_id(ttnn.MeshCoordinate(0, 0))
    assert table.get_host(node) == "worker-0"

    restored = disagg.import_from_protobuf_file(pb_path)
    assert restored.num_configs() == table.num_configs()
    assert restored.total_entries() == table.total_entries()

    for slot_idx in range(2):
        reconstructed = _reassemble_slot_tensors_from_table(
            restored,
            slots[slot_idx],
            slot=slot_idx,
            num_banks=num_banks,
        )
        for key in specs:
            assert torch.equal(reconstructed[key], expected_by_slot[slot_idx][key]), (slot_idx, key)
        assert not torch.equal(expected_by_slot[0]["b.weight"], expected_by_slot[1]["b.weight"])


def test_build_weight_kv_chunk_table_submeshes_and_mesh_id_override():
    device = _device()
    manifest = [{"key": "w.weight", "shape": [1, 1, 64, 64]}]
    slots = weight_table.allocate_weight_pads(manifest, [device], num_slots=2)
    assert isinstance(slots[0]["w.weight"], list)
    assert len(slots[0]["w.weight"]) == 1

    table, summary = weight_table.build_weight_kv_chunk_table(
        slots,
        devices=[device],
        host_name="decode-0",
        mesh_id_override=7,
    )
    assert summary.num_slots == 2
    orig = device.get_fabric_node_id(ttnn.MeshCoordinate(0, 0))
    overridden = ttnn.FabricNodeId(ttnn.MeshId(7), int(orig.chip_id))
    assert table.get_host(overridden) == "decode-0"


def test_build_weight_kv_chunk_table_rejects_bad_inputs():
    device = _device()
    t_32x32, _ = _make_bf16_tensor(device, (1, 1, 32, 32), seed=30)
    t_32x32_b, _ = _make_bf16_tensor(device, (1, 1, 32, 32), seed=31)
    t_32x96, _ = _make_bf16_tensor(device, (1, 1, 32, 96), seed=32)
    t_16x32, _ = _make_bf16_tensor(device, (1, 1, 16, 32), seed=33)

    with pytest.raises(ValueError, match="positive multiple of 2048"):
        weight_table.build_weight_kv_chunk_table(
            [{"w": t_32x32}], devices=device, host_name="worker-0", max_chunk_bytes=1000
        )

    with pytest.raises(ValueError, match="slot 1 keys differ"):
        weight_table.build_weight_kv_chunk_table(
            [{"w0": t_32x32}, {"w1": t_32x32_b}], devices=device, host_name="worker-0"
        )

    # Swapping shapes between keys across slots preserves aggregate tier counts but must fail.
    with pytest.raises(ValueError, match="shape/padded_shape"):
        weight_table.build_weight_kv_chunk_table(
            [{"a": t_32x32, "b": t_32x96}, {"a": t_32x96, "b": t_32x32_b}],
            devices=device,
            host_name="worker-0",
        )

    # Same padded_shape (1, 1, 32, 32) but different logical shape across slots must fail.
    with pytest.raises(ValueError, match="shape/padded_shape"):
        weight_table.build_weight_kv_chunk_table(
            [{"a": t_16x32}, {"a": t_32x32}],
            devices=device,
            host_name="worker-0",
        )

    # Mismatched shape across replicas in the same slot must fail.
    with pytest.raises(ValueError, match="shape/padded_shape"):
        weight_table.build_weight_kv_chunk_table(
            [{"w": [t_32x32, t_32x96]}],
            devices=[device, device],
            host_name="worker-0",
        )

    # Misaligned buffer addresses across chips in the same replicated group must fail.
    assert int(t_32x32.buffer_address()) != int(t_32x32_b.buffer_address())
    with pytest.raises(RuntimeError, match="replicated DRAM pads must align"):
        weight_table.build_weight_kv_chunk_table(
            [{"w": [t_32x32, t_32x32_b]}],
            devices=[device, device],
            host_name="worker-0",
        )


def test_replicated_multi_chip_mesh_and_sharded_rejection(fresh_device_mesh):
    with fresh_device_mesh((1, 2), ("dp", "tp"), what="weight_table 1x2"):
        device = _device()

        sharded = ttnn.from_torch(
            torch.randn((1, 1, 32, 64), dtype=torch.bfloat16),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.shard_tensor_to_mesh_mapper(device, dim=3),
        )
        with pytest.raises(ValueError, match="not fully replicated"):
            weight_table.validate_weight_tensor("w.sharded", sharded)

        src, expected = _make_bf16_tensor(device, (1, 1, 64, 128), seed=40)
        manifest = weight_table.extract_weight_manifest({"w": src})
        slots = weight_table.allocate_weight_pads(manifest, device, num_slots=1)
        ttnn.copy(src, slots[0]["w"])
        ttnn.synchronize_device(device)

        table, summary = weight_table.build_weight_kv_chunk_table(slots, devices=device, host_name="mesh-0")
        assert summary.num_tensors == 1
        reconstructed = _reassemble_slot_tensors_from_table(
            table,
            slots[0],
            slot=0,
            num_banks=weight_table._num_dram_banks(device),
        )
        assert torch.equal(reconstructed["w"], expected)


def _serve_http(handler_cls: type[BaseHTTPRequestHandler]):
    srv = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    return srv, thread, f"http://127.0.0.1:{srv.server_port}"


def test_wait_for_kvm_ready_retries_on_503_and_parses_health():
    calls = {"n": 0}

    class _HealthHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            calls["n"] += 1
            if calls["n"] < 3:
                self.send_response(503)
                self.end_headers()
                self.wfile.write(b"not ready")
                return
            body = json.dumps({"status": "healthy", "peers": 1}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):
            pass

    srv, thread, base_url = _serve_http(_HealthHandler)
    try:
        health = kvm_weight_bridge.wait_for_kvm_ready(base_url, timeout_s=5.0, poll_interval_s=0.01)
        assert health == {"status": "healthy", "peers": 1}
        assert calls["n"] == 3
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=5.0)

    class _Always503Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(503)
            self.end_headers()
            self.wfile.write(b"still down")

        def log_message(self, format, *args):
            pass

    srv2, thread2, base_url2 = _serve_http(_Always503Handler)
    try:
        with pytest.raises(TimeoutError, match="did not become healthy"):
            kvm_weight_bridge.wait_for_kvm_ready(base_url2, timeout_s=0.05, poll_interval_s=0.01)
    finally:
        srv2.shutdown()
        srv2.server_close()
        thread2.join(timeout=5.0)


def test_kvm_weight_sender_copies_into_device_pads_and_migrates(monkeypatch, tmp_path):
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

    captured_payloads: List[Dict[str, Any]] = []

    class _MigrateHandler(BaseHTTPRequestHandler):
        def do_POST(self):
            events.append("migrate")
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            captured_payloads.append(payload)
            assert self.path == "/migrate"
            body = json.dumps({"status": "SUCCESSFUL", "duration_ms": 1.25}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):
            pass

    srv, thread, base_url = _serve_http(_MigrateHandler)
    try:
        pb_path = str(tmp_path / "train.pb")
        sender = kvm_weight_bridge.KvmWeightSender(
            mesh_device=device,
            template_weights=template,
            kvm_url=base_url,
            host_name="prefill-0",
            receiver_kvm_id="decode-0",
            pb_path=pb_path,
        )
        events.clear()

        stats = sender.send_weights({"layer0.w": step1_w0, "layer1.w": step1_w1}, dst_slot=1)
        assert events == ["copy", "copy", "sync", "migrate"]
        assert stats.dst_slot == 1
        assert stats.total_bytes == sender.summary.total_bytes
        assert stats.num_chunks == sender.summary.num_chunks
        assert stats.rpc_gbps == pytest.approx((stats.total_bytes / 1e9) / stats.migrate_rpc_s)
        assert stats.effective_gbps == pytest.approx((stats.total_bytes / 1e9) / stats.total_s)
        assert stats.kvm_response == {"status": "SUCCESSFUL", "duration_ms": 1.25}

        payload = captured_payloads[0]
        assert payload["v"] == 1
        assert payload["src_slot"] == 0
        assert payload["dst_slot"] == 1
        assert payload["layer_begin"] == 0 and payload["layer_end"] == 1
        assert payload["src_position_begin"] == 0 and payload["src_position_end"] == 1
        assert payload["dst_position_begin"] == 0 and payload["dst_position_end"] == 1
        assert payload["receiver"] == "decode-0"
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

        sender.close()
        sender.close()
        assert sender.send_pads == {}
        with pytest.raises(RuntimeError, match="closed"):
            sender.send_weights({"layer0.w": step1_w0, "layer1.w": step1_w1}, dst_slot=0)
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=5.0)


def test_kvm_weight_sender_raises_on_migration_error(tmp_path):
    device = _device()
    w, _ = _make_bf16_tensor(device, (1, 1, 32, 32), seed=401)
    mode = {"val": "failed_json"}

    class _ErrHandler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            if mode["val"] == "failed_json":
                body = json.dumps({"status": "FAILED", "reason": "peer down"}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                body = b"boom"
                self.send_response(500)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        def log_message(self, format, *args):
            pass

    srv, thread, base_url = _serve_http(_ErrHandler)
    sender = None
    try:
        sender = kvm_weight_bridge.KvmWeightSender(
            mesh_device=device,
            template_weights={"w": w},
            kvm_url=base_url,
            pb_path=str(tmp_path / "train.pb"),
        )
        with pytest.raises(RuntimeError, match="peer down"):
            sender.send_weights({"w": w}, dst_slot=0)

        mode["val"] = "http_500"
        with pytest.raises(RuntimeError, match="HTTP 500"):
            sender.send_weights({"w": w}, dst_slot=0)
    finally:
        if sender is not None:
            sender.close()
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=5.0)


def test_kvm_weight_receiver_single_slot_default_and_close(monkeypatch, tmp_path):
    device = _device()
    src_s0, exp_s0 = _make_bf16_tensor(device, (1, 1, 64, 64), seed=501)
    manifest = weight_table.extract_weight_manifest({"w": src_s0})

    with pytest.raises(ValueError, match="num_slots >= 1"):
        kvm_weight_bridge.KvmWeightReceiver(
            submeshes=[device],
            manifest=manifest,
            pb_path=str(tmp_path / "bad.pb"),
            num_slots=0,
        )

    pb_path = str(tmp_path / "rollout_1slot.pb")
    receiver = kvm_weight_bridge.KvmWeightReceiver(
        submeshes=[device],
        manifest=manifest,
        host_name="decode-0",
        mesh_id_override=None,
        pb_path=pb_path,
    )
    assert receiver.num_slots == 1
    assert receiver.active_slot == 0
    assert receiver.next_landing_slot() == 0

    ttnn.copy(src_s0, receiver.slot_pads[0]["w"][0])
    ttnn.synchronize_device(device)

    reconstructed = _reassemble_slot_tensors_from_table(
        receiver.table,
        {"w": receiver.slot_pads[0]["w"][0]},
        slot=0,
        num_banks=weight_table._num_dram_banks(device),
    )
    assert torch.equal(reconstructed["w"], exp_s0)

    events: List[str] = []
    orig_sync = ttnn.synchronize_device

    def _recording_sync(dev, *args, **kwargs):
        events.append("sync")
        return orig_sync(dev, *args, **kwargs)

    monkeypatch.setattr(ttnn, "synchronize_device", _recording_sync)

    committed: List[Tuple[int, torch.Tensor]] = []

    class _RecordingSampler:
        def update_weights(self, per_submesh_dicts, version):
            events.append(f"update:{version}")
            assert len(per_submesh_dicts) == 1
            committed.append((version, ttnn.to_torch(per_submesh_dicts[0]["w"]).clone()))

    sampler = _RecordingSampler()
    receiver.commit_slot(0, sampler=sampler, version=1)
    assert events == ["update:1", "sync"]
    assert receiver.active_slot == 0
    assert receiver.next_landing_slot() == 0
    assert torch.equal(committed[0][1], exp_s0)

    receiver.close()
    receiver.close()
    assert receiver.slot_pads == []
    with pytest.raises(RuntimeError, match="closed"):
        receiver.commit_slot(0, sampler=sampler, version=2)


def test_kvm_weight_receiver_ping_pong_slots_and_commit(monkeypatch, tmp_path):
    device = _device()
    src_s0, exp_s0 = _make_bf16_tensor(device, (1, 1, 64, 64), seed=511)
    src_s1, exp_s1 = _make_bf16_tensor(device, (1, 1, 64, 64), seed=512)
    manifest = weight_table.extract_weight_manifest({"w": src_s0})

    pb_path = str(tmp_path / "rollout.pb")
    receiver = kvm_weight_bridge.KvmWeightReceiver(
        submeshes=[device],
        manifest=manifest,
        host_name="decode-0",
        pb_path=pb_path,
        num_slots=2,
    )
    try:
        assert receiver.active_slot == 0
        assert receiver.next_landing_slot() == 1

        ttnn.copy(src_s0, receiver.slot_pads[0]["w"][0])
        ttnn.copy(src_s1, receiver.slot_pads[1]["w"][0])
        ttnn.synchronize_device(device)

        events: List[str] = []
        orig_sync = ttnn.synchronize_device

        def _recording_sync(dev, *args, **kwargs):
            events.append("sync")
            return orig_sync(dev, *args, **kwargs)

        monkeypatch.setattr(ttnn, "synchronize_device", _recording_sync)

        committed: List[Tuple[int, torch.Tensor]] = []

        class _RecordingSampler:
            def update_weights(self, per_submesh_dicts, version):
                events.append(f"update:{version}")
                assert len(per_submesh_dicts) == 1
                committed.append((version, ttnn.to_torch(per_submesh_dicts[0]["w"]).clone()))

        sampler = _RecordingSampler()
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


def test_kvm_weight_bridge_rejects_multi_device_meshes(fresh_device_mesh, tmp_path):
    device = _device()
    src_1x1, _ = _make_bf16_tensor(device, (1, 1, 32, 32), seed=600)
    manifest_1x1 = weight_table.extract_weight_manifest({"w": src_1x1})
    with pytest.raises(NotImplementedError, match="#70992"):
        kvm_weight_bridge.KvmWeightReceiver(
            submeshes=[device, device],
            manifest=manifest_1x1,
            pb_path=str(tmp_path / "multi_submesh.pb"),
        )

    with fresh_device_mesh((1, 2), ("dp", "tp"), what="kvm_bridge 1x2"):
        mesh_1x2 = _device()
        src, _ = _make_bf16_tensor(mesh_1x2, (1, 1, 64, 128), seed=601)
        manifest = weight_table.extract_weight_manifest({"w": src})
        with pytest.raises(NotImplementedError, match="#70992"):
            kvm_weight_bridge.KvmWeightSender(
                mesh_device=mesh_1x2,
                template_weights={"w": src},
                kvm_url="http://127.0.0.1:1",
                pb_path=str(tmp_path / "train_1x2.pb"),
            )
        with pytest.raises(NotImplementedError, match="#70992"):
            kvm_weight_bridge.KvmWeightReceiver(
                submeshes=[mesh_1x2],
                manifest=manifest,
                pb_path=str(tmp_path / "rollout_1x2.pb"),
            )
