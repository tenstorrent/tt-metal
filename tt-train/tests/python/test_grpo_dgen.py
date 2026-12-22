# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Device tests for disaggregated GRPO weight staging and ``KvChunkAddressTable`` export."""

from __future__ import annotations

import json
import math
import threading
import time as _time
import types
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pytest
import torch
import ttml
import ttnn
from ttml.models import WeightTyingType
from ttml.models.llama import Llama, LlamaConfig

from ttml.trainers.grpo_trainer import distributed, grpo_trainer, rollout_batch_source
from ttml.trainers.grpo_trainer.dgen import (
    agent_harness,
    agent_orchestrator,
    dgen_async_rollout_batch_source,
    dgen_rollout_batch_source,
    frontend_client,
    http_client,
    kvm_weight_bridge,
    llama_pd_disagg,
    pd_weight_coordinator,
    weight_table,
)
from ttml.trainers.grpo_trainer.grpo_trainer import (
    ROLLOUT_BACKENDS,
    DGenRolloutConfig,
    GRPOConfig,
    RolloutBackend,
    get_grpo_config,
)
from ttml.trainers.grpo_trainer.grpo_ttml_model import weights_ref_hf_dict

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


def test_kvm_weight_bridge_supports_multi_device_and_sharded_meshes(fresh_device_mesh, tmp_path):
    with fresh_device_mesh((1, 2), ("dp", "tp"), what="kvm_bridge 1x2"):
        mesh_1x2 = _device()
        rep_t, _ = _make_bf16_tensor(mesh_1x2, (1, 1, 64, 128), seed=601)
        sharded_host = torch.randn((1, 1, 64, 128), dtype=torch.bfloat16)
        sharded_t = ttnn.from_torch(
            sharded_host,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=mesh_1x2,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensor2dMesh(mesh_1x2, mesh_shape=(1, 2), dims=(None, -1)),
        )
        manifest = weight_table.extract_weight_manifest({"rep": rep_t, "tp": sharded_t}, allow_sharded=True)
        assert manifest[1]["shard_dims"] == [None, 3]
        assert manifest[1]["global_shape"] == [1, 1, 64, 128]
        sender = kvm_weight_bridge.KvmWeightSender(
            mesh_device=mesh_1x2,
            manifest=manifest,
            kvm_url="http://127.0.0.1:1",
            pb_path=str(tmp_path / "train_1x2.pb"),
            allow_sharded=True,
        )
        receiver = kvm_weight_bridge.KvmWeightReceiver(
            submeshes=[mesh_1x2],
            manifest=manifest,
            pb_path=str(tmp_path / "rollout_1x2.pb"),
            allow_sharded=True,
        )
        try:
            assert sender.summary.num_chunks == receiver.summary.num_chunks
            assert sender.summary.total_bytes == receiver.summary.total_bytes
        finally:
            sender.close()
            receiver.close()
            ttnn.deallocate(rep_t)
            ttnn.deallocate(sharded_t)


def _make_tiny_llama() -> Llama:
    return Llama(
        LlamaConfig(
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            vocab_size=64,
            max_position_embeddings=64,
            weight_tying=WeightTyingType.Enabled,
        )
    )


def test_http_client_json_and_error_handling():
    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return None

        def do_POST(self) -> None:  # noqa: N802
            n = int(self.headers.get("Content-Length", "0") or "0")
            body = json.loads(self.rfile.read(n).decode("utf-8")) if n else {}
            if self.path == "/ok":
                raw = json.dumps({"echo": body}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
            else:
                raw = b"bad request"
                self.send_response(400)
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

    srv, thread, base = _serve_http(_Handler)
    try:
        assert http_client.http_json(f"{base}/ok", {"x": 1}) == {"echo": {"x": 1}}
        with pytest.raises(RuntimeError, match="HTTP 400"):
            http_client.http_json(f"{base}/bad", {})
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=5.0)


def test_dgen_rollout_batch_source_generate_and_score():
    health_calls = {"n": 0}
    seen_requests: List[Dict[str, Any]] = []
    lock = threading.Lock()
    version_by_first_token = {1: 3, 3: 2}

    class _RolloutHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return None

        def do_GET(self) -> None:  # noqa: N802
            assert self.path == "/health"
            health_calls["n"] += 1
            if health_calls["n"] == 1:
                self.send_response(503)
                self.end_headers()
                self.wfile.write(b"starting")
                return
            raw = json.dumps({"status": "ok"}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_POST(self) -> None:  # noqa: N802
            assert self.path == "/generate"
            n = int(self.headers.get("Content-Length", "0") or "0")
            body = json.loads(self.rfile.read(n).decode("utf-8"))
            with lock:
                seen_requests.append(body)
            p0 = int(body["input_ids"][0])
            out_ids = [p0 + 10 + i for i in range(4)]
            wver = version_by_first_token[p0]
            lps = [[-0.25 * (i + 1), tok] for i, tok in enumerate(out_ids)]
            resp = {
                "output_ids": out_ids,
                "meta_info": {
                    "prompt_tokens": len(body["input_ids"]),
                    "completion_tokens": len(out_ids),
                    "output_token_logprobs": lps,
                    "weight_version": wver,
                },
            }
            raw = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    class _SimpleTokenizer:
        def decode(self, ids: List[int], skip_special_tokens: bool = False) -> str:
            return ",".join(str(i) for i in ids)

    srv, thread, base = _serve_http(_RolloutHandler)
    try:
        dgen_rollout_batch_source.wait_for_worker_ready(base, timeout_s=5.0, poll_interval_s=0.01)
        assert health_calls["n"] == 2

        src = dgen_rollout_batch_source.DGenRolloutBatchSource(
            worker_url=base,
            weight_sender=None,
            prompts=[[1, 2], [3, 4]],
            extra_columns={"target": ["a", "b"]},
            batch_prompts=2,
            tokenizer=_SimpleTokenizer(),
            reward_funcs=[lambda completions, target: [float(len(c)) for c in completions]],
            num_generations=2,
            max_completion_length=6,
            temperature=0.8,
            top_k=16,
            top_p=0.95,
        )
        batches = list(src)
        assert len(batches) == 1
        assert len(seen_requests) == 4
        for req in seen_requests:
            assert req["return_logprob"] is True
            assert req["stream"] is False
            assert req["sampling_params"] == {
                "max_new_tokens": 6,
                "temperature": 0.8,
                "top_k": 16,
                "top_p": 0.95,
                "n": 1,
            }

        scored = batches[0]
        # Must use minimum worker-reported meta_info.weight_version (min(3, 2) == 2), not local 0.
        assert scored.rollout.weight_version == 2
        assert len(scored.rollout.completions) == 4
        assert scored.rollout.completions[0] == [11, 12, 13, 14]
        assert scored.rollout.completions[2] == [13, 14, 15, 16]
        assert scored.rollout.logprobs.shape == (4, 6)
        assert scored.rollout.logprobs.dtype == np.float32
        assert np.allclose(scored.rollout.logprobs[0, :4], [-0.25, -0.5, -0.75, -1.0])
        assert np.all(scored.rollout.logprobs[:, 4:] == 0.0)
        assert scored.rewards.shape == (4,)
        assert np.all(scored.rewards > 0.0)
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=5.0)


def test_dgen_rollout_batch_source_five_step_weight_sync_order(tmp_path):
    device = _device()
    model = _make_tiny_llama()
    events: List[Tuple[str, Any]] = []
    active_slot = {"val": 0}

    def _make_recording_server(tag: str):
        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: Any) -> None:
                return None

            def do_POST(self) -> None:  # noqa: N802
                n = int(self.headers.get("Content-Length", "0") or "0")
                body = json.loads(self.rfile.read(n).decode("utf-8")) if n else {}
                events.append((f"{tag}:{self.path}", body))
                if self.path == "/pause_generation":
                    resp = {"status": "ok", "landing_slot": 1 - active_slot["val"]}
                elif self.path == "/commit_weights":
                    active_slot["val"] = int(body["slot"])
                    resp = {"status": "ok", "weight_version": int(body["weight_version"])}
                elif self.path == "/migrate":
                    resp = {"status": "SUCCESSFUL"}
                else:
                    resp = {"status": "ok"}
                raw = json.dumps(resp).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        return _serve_http(_Handler)

    worker_srv, worker_thread, worker_url = _make_recording_server("worker")
    control_srv, control_thread, control_url = _make_recording_server("control")
    kvm_srv, kvm_thread, kvm_url = _make_recording_server("kvm")
    src = None
    try:
        sender = kvm_weight_bridge.KvmWeightSender(
            mesh_device=device,
            template_weights=weights_ref_hf_dict(model),
            kvm_url=kvm_url,
            pb_path=str(tmp_path / "sync_train.pb"),
        )
        src = dgen_rollout_batch_source.DGenRolloutBatchSource(
            worker_url=worker_url,
            control_url=control_url,
            weight_sender=sender,
            prompts=[[1]],
            extra_columns={},
            batch_prompts=1,
            tokenizer=None,
            reward_funcs=[],
            num_generations=1,
            max_completion_length=4,
            weight_sync_every=2,
        )

        dt0 = src.update_weights(model=model, step=0)
        assert dt0 > 0.0
        assert [e[0] for e in events] == [
            "control:/pause_generation",
            "kvm:/migrate",
            "control:/commit_weights",
            "worker:/flush_cache",
            "control:/resume_generation",
        ]
        assert events[1][1]["dst_slot"] == 1
        assert events[2][1] == {"slot": 1, "weight_version": 0}

        events.clear()
        assert src.update_weights(model=model, step=1) == 0.0
        assert events == []

        dt2 = src.update_weights(model=model, step=2)
        assert dt2 > 0.0
        assert [e[0] for e in events] == [
            "control:/pause_generation",
            "kvm:/migrate",
            "control:/commit_weights",
            "worker:/flush_cache",
            "control:/resume_generation",
        ]
        assert events[1][1]["dst_slot"] == 0
        assert events[2][1] == {"slot": 0, "weight_version": 1}
        assert [(s.version, s.dst_slot) for s in src.sync_history] == [(0, 1), (1, 0)]
        assert src.sync_history[0].transfer.rpc_gbps > 0.0

        src.close()
        assert sender.send_pads == {}
    finally:
        if src is not None:
            src.close()
        for srv, th in ((worker_srv, worker_thread), (control_srv, control_thread), (kvm_srv, kvm_thread)):
            srv.shutdown()
            srv.server_close()
            th.join(timeout=5.0)


def test_dgen_rollout_batch_source_resumes_on_mid_sync_failure_and_advances_version(tmp_path):
    device = _device()
    model = _make_tiny_llama()
    events: List[Tuple[str, Any]] = []
    fail_on = {"path": "/commit_weights"}
    paused = {"val": False}

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return None

        def do_POST(self) -> None:  # noqa: N802
            n = int(self.headers.get("Content-Length", "0") or "0")
            body = json.loads(self.rfile.read(n).decode("utf-8")) if n else {}
            events.append((self.path, body))
            if self.path == fail_on["path"]:
                raw = b"injected failure"
                self.send_response(500)
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            if self.path == "/pause_generation":
                paused["val"] = True
                resp = {"status": "ok", "landing_slot": 0, "weight_version": 4}
            elif self.path == "/resume_generation":
                paused["val"] = False
                resp = {"status": "ok"}
            elif self.path == "/migrate":
                resp = {"status": "SUCCESSFUL"}
            else:
                resp = {"status": "ok"}
            raw = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    srv, thread, base = _serve_http(_Handler)
    src = None
    try:
        sender = kvm_weight_bridge.KvmWeightSender(
            mesh_device=device,
            template_weights=weights_ref_hf_dict(model),
            kvm_url=base,
            pb_path=str(tmp_path / "fail_train.pb"),
        )
        src = dgen_rollout_batch_source.DGenRolloutBatchSource(
            worker_url=base,
            weight_sender=sender,
            prompts=[[1]],
            extra_columns={},
            batch_prompts=1,
            tokenizer=None,
            reward_funcs=[],
            num_generations=1,
            max_completion_length=4,
        )

        # Failure at /commit_weights must automatically call /resume_generation.
        with pytest.raises(RuntimeError, match="HTTP 500"):
            src.update_weights(model=model, step=0)
        assert [e[0] for e in events] == [
            "/pause_generation",
            "/migrate",
            "/commit_weights",
            "/resume_generation",
        ]
        assert paused["val"] is False
        assert src.sync_history == []

        # Failure at /migrate must also automatically call /resume_generation.
        events.clear()
        fail_on["path"] = "/migrate"
        with pytest.raises(RuntimeError, match="HTTP 500"):
            src.update_weights(model=model, step=0)
        assert [e[0] for e in events] == [
            "/pause_generation",
            "/migrate",
            "/resume_generation",
        ]
        assert paused["val"] is False
        assert src.sync_history == []

        # Next attempt succeeds and advances past the worker's existing version (4 -> 5).
        events.clear()
        fail_on["path"] = None
        src.update_weights(model=model, step=0)
        assert [e[0] for e in events] == [
            "/pause_generation",
            "/migrate",
            "/commit_weights",
            "/flush_cache",
            "/resume_generation",
        ]
        assert events[2][1] == {"slot": 0, "weight_version": 5}
        assert paused["val"] is False
        assert len(src.sync_history) == 1
        assert src.sync_history[0].version == 5
    finally:
        if src is not None:
            src.close()
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=5.0)


_BASE_GRPO_YAML_FIELDS = {
    "epsilon": 0.2,
    "per_device_train_batch_size": 4,
    "num_iterations": 1,
    "gradient_accumulation_steps": 1,
    "logging_steps": 1,
    "checkpointing": False,
    "checkpoint_interval": 100,
    "prompts_to_train": 4,
    "temperature": 1.0,
    "max_completion_length": 64,
    "num_generations": 4,
    "warmup_steps": 1,
    "rollout_backend": "dgen_sync",
    "weight_sync_every": 1,
}


def test_rollout_backends_registry_transport_contract():
    assert "dgen_sync" in ROLLOUT_BACKENDS
    backend = ROLLOUT_BACKENDS["dgen_sync"]
    assert backend.sampler == "dgen"
    assert backend.in_process is False
    assert backend.weight_push_before_training is True
    assert backend.transport == "http"

    assert ROLLOUT_BACKENDS["ttml_in_process_sync"].transport == "in_process"
    assert ROLLOUT_BACKENDS["ttt_remote_sync"].transport == "mpi"
    assert ROLLOUT_BACKENDS["ttt_remote_async"].transport == "mpi"

    with pytest.raises(TypeError):
        RolloutBackend(sampler="x", in_process=False, weight_push_before_training=True)  # type: ignore[call-arg]


def test_get_grpo_config_parses_dgen_rollout_config_and_general_sampling():
    yaml_cfg = {
        "training_config": {"grpo_config": {**_BASE_GRPO_YAML_FIELDS, "top_k": 16, "top_p": 0.95}},
        "dgen_rollout_config": {
            "worker_url": "http://127.0.0.1:30000",
            "control_url": "http://127.0.0.1:30001",
            "sender_kvm_url": "http://127.0.0.1:8080",
            "train_pb_path": "/tmp/train_weights.pb",
            "manifest_path": "/tmp/manifest.json",
            "receiver_kvm_id": "decode-0",
        },
    }
    cfg = get_grpo_config(yaml_cfg, output_dir="/tmp/grpo_out")
    assert isinstance(cfg, GRPOConfig)
    assert cfg.rollout_backend == "dgen_sync"
    assert cfg.backend.transport == "http"
    assert cfg.top_k == 16
    assert cfg.top_p == 0.95
    assert cfg.remote_rollout is None
    assert isinstance(cfg.dgen_rollout, DGenRolloutConfig)
    assert cfg.dgen_rollout.worker_url == "http://127.0.0.1:30000"
    assert cfg.dgen_rollout.control_url == "http://127.0.0.1:30001"
    assert cfg.dgen_rollout.sender_kvm_url == "http://127.0.0.1:8080"
    assert cfg.dgen_rollout.train_pb_path == "/tmp/train_weights.pb"
    assert cfg.dgen_rollout.manifest_path == "/tmp/manifest.json"
    assert cfg.dgen_rollout.kvm_host_name == "prefill-0"
    assert cfg.dgen_rollout.receiver_kvm_id == "decode-0"
    assert cfg.dgen_rollout.mesh_id == 0
    assert cfg.dgen_rollout.max_chunk_bytes == 256 * 1024

    with pytest.raises(ValueError, match="needs a top-level 'dgen_rollout_config' section"):
        get_grpo_config({"training_config": {"grpo_config": dict(_BASE_GRPO_YAML_FIELDS)}})


def test_distributed_dgen_sync_skips_mpi_and_is_not_rollout_rank(monkeypatch):
    cfg = get_grpo_config(
        {
            "training_config": {"grpo_config": dict(_BASE_GRPO_YAML_FIELDS)},
            "dgen_rollout_config": {
                "worker_url": "http://127.0.0.1:30000",
                "sender_kvm_url": "http://127.0.0.1:8080",
                "train_pb_path": "/tmp/train.pb",
            },
        }
    )

    distributed.init_distributed_training(cfg, types.SimpleNamespace(total_devices=lambda: 1))
    assert distributed.is_rollout_rank(cfg) is False

    monkeypatch.setattr(distributed.ttnn, "distributed_context_is_initialized", lambda: True)
    monkeypatch.setattr(distributed.ttnn, "distributed_context_get_size", lambda: 2)
    monkeypatch.setattr(distributed.ttnn, "distributed_context_get_rank", lambda: 1)
    assert distributed.is_rollout_rank(cfg) is False
    with pytest.raises(ValueError, match="runs in a single process, got world size 2"):
        distributed.init_distributed_training(cfg, types.SimpleNamespace(total_devices=lambda: 1))


def test_validate_remote_inputs_for_dgen_sync(tmp_path):
    cfg = get_grpo_config(
        {
            "training_config": {"grpo_config": dict(_BASE_GRPO_YAML_FIELDS)},
            "dgen_rollout_config": {
                "worker_url": "http://127.0.0.1:30000",
                "sender_kvm_url": "http://127.0.0.1:8080",
                "train_pb_path": "/tmp/train.pb",
            },
        }
    )
    grpo_trainer._validate_remote_inputs(
        cfg,
        types.SimpleNamespace(model_type="llama"),
        types.SimpleNamespace(enable_fsdp=False, total_devices=lambda: 1),
        str(tmp_path),
    )
    # HTTP dgen backends support both FSDP and multi-device trainer meshes.
    grpo_trainer._validate_remote_inputs(
        cfg,
        types.SimpleNamespace(model_type="llama"),
        types.SimpleNamespace(enable_fsdp=True, total_devices=lambda: 1),
        str(tmp_path),
    )
    grpo_trainer._validate_remote_inputs(
        cfg,
        types.SimpleNamespace(model_type="llama"),
        types.SimpleNamespace(enable_fsdp=True, total_devices=lambda: 32),
        str(tmp_path),
    )


def test_validate_dgen_worker_info_checks_table_and_model(tmp_path):
    device = _device()
    model = _make_tiny_llama()
    mode: Dict[str, Any] = {"status": 200, "body": {}}

    class _InfoHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return None

        def do_GET(self) -> None:  # noqa: N802
            assert self.path == "/get_server_info"
            raw = json.dumps(mode["body"]).encode("utf-8")
            self.send_response(mode["status"])
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    srv, thread, base = _serve_http(_InfoHandler)
    sender = None
    try:
        sender = kvm_weight_bridge.KvmWeightSender(
            mesh_device=device,
            template_weights=weights_ref_hf_dict(model),
            kvm_url=base,
            pb_path=str(tmp_path / "info_train.pb"),
        )
        mode["body"] = {
            "num_chunks": sender.summary.num_chunks,
            "total_bytes": sender.summary.total_bytes,
            "model_path": "meta-llama/Llama-3.2-1B-Instruct",
        }
        grpo_trainer._validate_dgen_worker_info(
            base, sender=sender, model_source="meta-llama/Llama-3.2-1B-Instruct", timeout_s=5.0
        )

        mode["body"] = {"num_chunks": sender.summary.num_chunks + 1}
        with pytest.raises(ValueError, match="num_chunks"):
            grpo_trainer._validate_dgen_worker_info(
                base, sender=sender, model_source="meta-llama/Llama-3.2-1B-Instruct", timeout_s=5.0
            )

        mode["body"] = {"total_bytes": sender.summary.total_bytes + 4096}
        with pytest.raises(ValueError, match="total_bytes"):
            grpo_trainer._validate_dgen_worker_info(
                base, sender=sender, model_source="meta-llama/Llama-3.2-1B-Instruct", timeout_s=5.0
            )

        mode["body"] = {"model_path": "other/model"}
        with pytest.raises(ValueError, match="model mismatch"):
            grpo_trainer._validate_dgen_worker_info(
                base, sender=sender, model_source="meta-llama/Llama-3.2-1B-Instruct", timeout_s=5.0
            )

        mode["status"] = 404
        mode["body"] = {"error": "not found"}
        grpo_trainer._validate_dgen_worker_info(
            base, sender=sender, model_source="meta-llama/Llama-3.2-1B-Instruct", timeout_s=5.0
        )
    finally:
        if sender is not None:
            sender.close()
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=5.0)


def test_build_rollout_batch_source_wires_dgen_sync_on_device(tmp_path):
    device = _device()
    model = _make_tiny_llama()
    migrated: List[Dict[str, Any]] = []

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return None

        def do_POST(self) -> None:  # noqa: N802
            n = int(self.headers.get("Content-Length", "0") or "0")
            body = json.loads(self.rfile.read(n).decode("utf-8")) if n else {}
            if self.path == "/migrate":
                migrated.append(body)
                resp = {"status": "SUCCESSFUL"}
            elif self.path == "/pause_generation":
                resp = {"status": "ok", "landing_slot": 0}
            elif self.path == "/commit_weights":
                resp = {"status": "ok", "weight_version": int(body["weight_version"])}
            else:
                resp = {"status": "ok"}
            raw = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    srv, thread, base = _serve_http(_Handler)
    src = None
    try:
        pb_path = str(tmp_path / "train.pb")
        sender = kvm_weight_bridge.KvmWeightSender(
            mesh_device=device,
            template_weights=weights_ref_hf_dict(model),
            kvm_url=base,
            pb_path=pb_path,
        )
        cfg = get_grpo_config(
            {
                "training_config": {
                    "grpo_config": {**_BASE_GRPO_YAML_FIELDS, "weight_sync_every": 3, "top_k": 24, "top_p": 0.9}
                },
                "dgen_rollout_config": {
                    "worker_url": f"{base}/",
                    "control_url": f"{base}/",
                    "sender_kvm_url": base,
                    "train_pb_path": pb_path,
                },
            }
        )
        src = rollout_batch_source.build_rollout_batch_source(
            cfg,
            sampler=None,
            client=sender,
            prompts=[[1, 2]],
            extra_columns={},
            batch_prompts=1,
            tokenizer=None,
            reward_funcs=[],
        )
        assert isinstance(src, dgen_rollout_batch_source.DGenRolloutBatchSource)
        assert src.worker_url == base
        assert src.control_url == base
        assert src.weight_sender is sender
        assert src._top_k == 24
        assert src._top_p == 0.9
        assert src._weight_sync_every == 3

        assert src.update_weights(model=model, step=0) > 0.0
        assert len(migrated) == 1
        assert migrated[0]["dst_slot"] == 0
    finally:
        if src is not None:
            src.close()
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=5.0)


def test_dgen_async_config_and_rollout_batch_source_wiring():
    assert "dgen_async" in ROLLOUT_BACKENDS
    backend = ROLLOUT_BACKENDS["dgen_async"]
    assert backend.sampler == "dgen"
    assert backend.in_process is False
    assert backend.weight_push_before_training is True
    assert backend.transport == "http"
    assert backend.async_rollout is True
    assert ROLLOUT_BACKENDS["dgen_sync"].async_rollout is False
    assert ROLLOUT_BACKENDS["ttt_remote_async"].async_rollout is True

    cfg = get_grpo_config(
        {
            "training_config": {
                "grpo_config": {
                    **_BASE_GRPO_YAML_FIELDS,
                    "rollout_backend": "dgen_async",
                    "weight_sync_every": 2,
                    "max_staleness": 5,
                    "rollout_queue_capacity": 4,
                    "top_k": 16,
                    "top_p": 0.9,
                }
            },
            "dgen_rollout_config": {
                "worker_url": "http://127.0.0.1:30000/",
                "control_url": "http://127.0.0.1:30001/",
                "sender_kvm_url": "http://127.0.0.1:8080",
                "train_pb_path": "/tmp/train.pb",
            },
        }
    )
    assert cfg.rollout_queue_capacity == 4
    assert cfg.max_staleness == 5
    src = rollout_batch_source.build_rollout_batch_source(
        cfg,
        sampler=None,
        client=None,
        prompts=[[1, 2], [3, 4]],
        extra_columns={},
        batch_prompts=1,
        tokenizer=None,
        reward_funcs=[],
    )
    assert isinstance(src, dgen_async_rollout_batch_source.DGenAsyncRolloutBatchSource)
    assert src._max_staleness == 5
    assert src._queue.maxsize == 4
    assert src._top_k == 16
    assert src._top_p == 0.9

    with pytest.raises(TypeError):
        dgen_async_rollout_batch_source.DGenAsyncRolloutBatchSource(  # type: ignore[call-arg]
            worker_url="http://127.0.0.1:30000",
            weight_sender=None,  # type: ignore[arg-type]
            prompts=[[1, 2]],
            extra_columns={},
            batch_prompts=1,
            tokenizer=None,
            reward_funcs=[],
            num_generations=1,
            max_completion_length=4,
        )

    with pytest.raises(ValueError, match="needs a top-level 'dgen_rollout_config' section"):
        get_grpo_config(
            {"training_config": {"grpo_config": {**_BASE_GRPO_YAML_FIELDS, "rollout_backend": "dgen_async"}}}
        )

    with pytest.raises(ValueError, match="locks rollout_backend='dgen_async'"):
        get_grpo_config(
            {
                "training_config": {
                    "grpo_config": {
                        **_BASE_GRPO_YAML_FIELDS,
                        "rollout_backend": "dgen_async",
                        "weight_sync_every": 3,
                        "max_staleness": 1,
                    }
                },
                "dgen_rollout_config": {
                    "worker_url": "http://127.0.0.1:30000",
                    "sender_kvm_url": "http://127.0.0.1:8080",
                    "train_pb_path": "/tmp/train.pb",
                },
            }
        )


def test_kvm_sender_pack_and_migrate_packed_split_on_device(monkeypatch, tmp_path):
    device = _device()
    template_w, _ = _make_bf16_tensor(device, (1, 1, 64, 64), seed=701)
    updated_w, expected_w = _make_bf16_tensor(device, (1, 1, 64, 64), seed=702)

    received: List[Dict[str, Any]] = []
    copy_calls = {"n": 0}
    orig_copy = ttnn.copy

    def _counting_copy(src, dst, *args, **kwargs):
        copy_calls["n"] += 1
        return orig_copy(src, dst, *args, **kwargs)

    monkeypatch.setattr(ttnn, "copy", _counting_copy)

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            received.append(json.loads(self.rfile.read(length).decode("utf-8")))
            raw = json.dumps({"status": "SUCCESSFUL"}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    srv, thread, base_url = _serve_http(_Handler)
    sender = None
    try:
        sender = kvm_weight_bridge.KvmWeightSender(
            mesh_device=device,
            template_weights={"layer0.weight": template_w},
            kvm_url=base_url,
            receiver_kvm_id="decode-0",
            pb_path=str(tmp_path / "split.pb"),
        )
        copy_calls["n"] = 0

        pad_s = sender.pack_weights({"layer0.weight": updated_w})
        assert pad_s > 0.0
        assert copy_calls["n"] == 1
        assert received == []

        readback = _reassemble_slot_tensors_from_table(
            sender.table,
            sender.send_pads,
            slot=0,
            num_banks=weight_table._num_dram_banks(device),
        )
        assert torch.equal(readback["layer0.weight"], expected_w)

        stats = sender.migrate_packed(dst_slot=0, pad_copy_s=pad_s)
        assert copy_calls["n"] == 1
        assert stats.dst_slot == 0
        assert stats.pad_copy_s == pad_s
        assert stats.rpc_gbps >= 0.0
        assert len(received) == 1
        assert received[0]["dst_slot"] == 0
        assert received[0]["receiver"] == "decode-0"
    finally:
        if sender is not None:
            sender.close()
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=5.0)


def test_dgen_async_overlaps_kvm_migration_with_live_rollouts_on_device(monkeypatch, tmp_path):
    device = _device()
    model = _make_tiny_llama()
    state: Dict[str, Any] = {
        "weight_version": 0,
        "paused": False,
        "generate_during_migrate": 0,
        "migrate_started": threading.Event(),
        "allow_migrate_finish": threading.Event(),
        "block_next_migrate": False,
        "fail_commit_version": None,
        "events": [],
    }
    lock = threading.Lock()

    class _WorkerAndKvmHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _reply(self, code, obj):
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0") or "0")
            body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
            if self.path == "/migrate":
                dst_slot = int(body["dst_slot"])
                with lock:
                    should_block = state["block_next_migrate"]
                    state["block_next_migrate"] = False
                    state["events"].append(f"migrate_start:s{dst_slot}")
                if should_block:
                    state["migrate_started"].set()
                    state["allow_migrate_finish"].wait(timeout=5.0)
                with lock:
                    state["events"].append(f"migrate_done:s{dst_slot}")
                self._reply(200, {"status": "SUCCESSFUL"})
            elif self.path == "/generate":
                with lock:
                    if state["migrate_started"].is_set() and not state["allow_migrate_finish"].is_set():
                        state["generate_during_migrate"] += 1
                    wver = state["weight_version"]
                _time.sleep(0.01)
                self._reply(
                    200,
                    {
                        "output_ids": [10, 11],
                        "meta_info": {
                            "output_token_logprobs": [[-0.2, 10], [-0.3, 11]],
                            "weight_version": wver,
                        },
                    },
                )
            elif self.path == "/pause_generation":
                with lock:
                    state["paused"] = True
                    state["events"].append("pause")
                self._reply(200, {"status": "ok"})
            elif self.path == "/commit_weights":
                with lock:
                    if not state["paused"]:
                        self._reply(409, {"error": "worker is not paused"})
                        return
                    ver = int(body["weight_version"])
                    if state["fail_commit_version"] == ver:
                        state["events"].append(f"commit_fail:v{ver}")
                        self._reply(500, {"error": f"injected commit failure v={ver}"})
                        return
                    state["weight_version"] = ver
                    state["events"].append(f"commit:v{ver}:s{body['slot']}")
                self._reply(200, {"status": "ok", "weight_version": ver})
            elif self.path == "/flush_cache":
                with lock:
                    if not state["paused"]:
                        self._reply(409, {"error": "worker is not paused"})
                        return
                    state["events"].append("flush")
                self._reply(200, {"status": "ok"})
            elif self.path == "/resume_generation":
                with lock:
                    state["paused"] = False
                    state["events"].append("resume")
                self._reply(200, {"status": "ok"})
            else:
                self._reply(404, {})

    srv, thread, url = _serve_http(_WorkerAndKvmHandler)
    sender = kvm_weight_bridge.KvmWeightSender(
        mesh_device=device,
        template_weights=weights_ref_hf_dict(model),
        kvm_url=url,
        pb_path=str(tmp_path / "async_train.pb"),
    )
    orig_pack = sender.pack_weights

    def _recording_pack(weights):
        with lock:
            state["events"].append("pack")
        return orig_pack(weights)

    monkeypatch.setattr(sender, "pack_weights", _recording_pack)
    tok = types.SimpleNamespace(decode=lambda ids, **kw: " ".join(str(x) for x in ids))
    src = dgen_async_rollout_batch_source.DGenAsyncRolloutBatchSource(
        worker_url=url,
        weight_sender=sender,
        prompts=[[1, 2], [3, 4], [5, 6]],
        extra_columns={},
        batch_prompts=1,
        tokenizer=tok,
        reward_funcs=[lambda completions, **kw: [1.0] * len(completions)],
        num_generations=2,
        max_completion_length=4,
        weight_sync_every=1,
        max_staleness=2,
        rollout_queue_capacity=2,
    )
    try:
        # Step 0: synchronous initial push.
        src.update_weights(model, step=0)
        assert state["weight_version"] == 0
        assert state["paused"] is False

        it = iter(src)
        b0 = next(it)
        assert b0.rollout.weight_version == 0

        # Step 1: overlapped background push while live /generate runs concurrently.
        with lock:
            state["block_next_migrate"] = True
        block_s = src.update_weights(model, step=1)
        assert block_s < 1.0
        assert state["migrate_started"].wait(timeout=2.0)

        b1 = next(it)
        assert b1.rollout.weight_version == 0
        deadline = _time.monotonic() + 2.0
        while state["generate_during_migrate"] == 0 and _time.monotonic() < deadline:
            _time.sleep(0.01)
        assert state["generate_during_migrate"] > 0

        # Step 2: must join v=1 background thread (including commit+resume) before repacking slot 0.
        def _release_soon():
            _time.sleep(0.15)
            state["allow_migrate_finish"].set()

        releaser = threading.Thread(target=_release_soon, daemon=True)
        releaser.start()
        src.update_weights(model, step=2)
        releaser.join(timeout=2.0)

        # Step 3: inject commit failure; verify /resume_generation still runs in finally and error surfaces.
        with lock:
            state["fail_commit_version"] = 3
        src.update_weights(model, step=3)
        src.close()

        assert state["paused"] is False
        assert state["weight_version"] == 2
        with pytest.raises(RuntimeError, match="background weight sync failed"):
            src._raise_if_background_error()

        ev = state["events"]
        pack_indices = [i for i, e in enumerate(ev) if e == "pack"]
        assert len(pack_indices) == 4
        # Verify v1 pause -> commit -> flush -> resume ordering and join-before-repack for v2.
        v1_commit = ev.index("commit:v1:s0")
        v1_pause = ev.index("pause", pack_indices[1])
        v1_flush = ev.index("flush", v1_commit)
        v1_resume = ev.index("resume", v1_flush)
        assert pack_indices[1] < v1_pause < v1_commit < v1_flush < v1_resume < pack_indices[2]
        # Verify v3 failed commit still ran resume afterwards.
        v3_fail = ev.index("commit_fail:v3")
        assert "resume" in ev[v3_fail + 1 :]
    finally:
        src.close()
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=5.0)


def test_dgen_async_staleness_filter_drops_stale_batches(monkeypatch):
    versions = iter([0, 1, 2, 3])
    tok = types.SimpleNamespace(decode=lambda ids, **kw: "ok")

    src = dgen_async_rollout_batch_source.DGenAsyncRolloutBatchSource(
        worker_url="http://127.0.0.1:1",
        weight_sender=None,  # type: ignore[arg-type]
        prompts=[[1, 2], [3, 4]],
        extra_columns={},
        batch_prompts=1,
        tokenizer=tok,
        reward_funcs=[lambda completions, **kw: [1.0] * len(completions)],
        num_generations=2,
        max_completion_length=4,
        weight_sync_every=1,
        max_staleness=1,
        rollout_queue_capacity=4,
    )

    def _fake_generate_batch(prompts, extra):
        v = next(versions, 3)
        repeated = [list(p) for p in prompts for _ in range(2)]
        return grpo_trainer.RolloutBatch(
            weight_version=v,
            prompts=repeated,
            completions=[[7, 8] for _ in repeated],
            logprobs=np.full((len(repeated), 4), -0.5, dtype=np.float32),
        )

    monkeypatch.setattr(src, "_generate_batch", _fake_generate_batch)
    try:
        # At step=3 and max_staleness=1:
        #   v=0 (age 3) -> dropped
        #   v=1 (age 2 == max_staleness + 1) -> dropped
        #   v=2 (age 1 == max_staleness) -> kept with rollouts_dropped == 2
        #   v=3 (age 0) -> kept with rollouts_dropped == 0
        src._step = 3
        src._pushed_version = 3
        batches = list(src)
        assert len(batches) == 2
        assert batches[0].rollout.weight_version == 2
        assert batches[0].rollouts_dropped == 2
        assert batches[1].rollout.weight_version == 3
        assert batches[1].rollouts_dropped == 0
    finally:
        src.close()


def test_dgen_async_producer_respects_queue_capacity_without_overgenerating(monkeypatch):
    generated = {"count": 0}
    lock = threading.Lock()
    tok = types.SimpleNamespace(decode=lambda ids, **kw: "ok")

    src = dgen_async_rollout_batch_source.DGenAsyncRolloutBatchSource(
        worker_url="http://127.0.0.1:1",
        weight_sender=None,  # type: ignore[arg-type]
        prompts=[[1, 2], [3, 4], [5, 6]],
        extra_columns={},
        batch_prompts=1,
        tokenizer=tok,
        reward_funcs=[lambda completions, **kw: [1.0] * len(completions)],
        num_generations=1,
        max_completion_length=4,
        weight_sync_every=1,
        max_staleness=2,
        rollout_queue_capacity=2,
    )

    def _counting_generate(prompts, extra):
        with lock:
            generated["count"] += 1
        repeated = [list(p) for p in prompts]
        return grpo_trainer.RolloutBatch(
            weight_version=0,
            prompts=repeated,
            completions=[[7, 8] for _ in repeated],
            logprobs=np.full((len(repeated), 4), -0.5, dtype=np.float32),
        )

    monkeypatch.setattr(src, "_generate_batch", _counting_generate)
    try:
        src._start_producer_if_needed()
        _time.sleep(0.35)
        with lock:
            assert generated["count"] == 2
    finally:
        src.close()


def test_dgen_async_missing_weight_version_raises():
    class _MissingVersionHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def do_POST(self):
            raw = json.dumps(
                {
                    "output_ids": [10, 11],
                    "meta_info": {"output_token_logprobs": [[-0.2, 10], [-0.3, 11]]},
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    srv, thread, url = _serve_http(_MissingVersionHandler)
    tok = types.SimpleNamespace(decode=lambda ids, **kw: "ok")
    src = dgen_async_rollout_batch_source.DGenAsyncRolloutBatchSource(
        worker_url=url,
        weight_sender=None,  # type: ignore[arg-type]
        prompts=[[1, 2]],
        extra_columns={},
        batch_prompts=1,
        tokenizer=tok,
        reward_funcs=[lambda completions, **kw: [1.0] * len(completions)],
        num_generations=1,
        max_completion_length=4,
        weight_sync_every=1,
        max_staleness=1,
        rollout_queue_capacity=1,
    )
    try:
        with pytest.raises(RuntimeError, match="missing meta_info.weight_version"):
            next(iter(src))
    finally:
        src.close()
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=5.0)


def test_rollout_batch_loss_mask_layout_validation_and_device_gradients():
    prompts = [[10, 11, 12], [20, 21]]
    completions = [[101, 102, 900, 901, 103], [201, 202, 203]]
    token_lps = [[-0.2, -0.3, 0.0, 0.0, -0.4], [-0.1, -0.2, -0.3]]
    token_masks = [[1.0, 1.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0]]

    padded_lps = rollout_batch_source.pad_logprobs(completions, token_lps, width=6)
    padded_mask = rollout_batch_source.pad_loss_mask(completions, token_masks, width=6)
    rb = grpo_trainer.RolloutBatch(
        weight_version=1,
        prompts=prompts,
        completions=completions,
        logprobs=padded_lps,
        loss_mask=padded_mask,
    )
    rollout_batch_source.validate_rollout_batch(rb, num_prompts=2, num_generations=1, max_completion_length=6)

    inputs, targets, mask_np, Tp = grpo_trainer.layout_microbatch(
        prompts, completions, pad_token=0, loss_mask_rows=rb.loss_mask
    )
    assert mask_np[0, :8].tolist() == [0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0]
    assert targets[0, 2:7].tolist() == [101, 102, 900, 901, 103]
    assert inputs[0, 4:7].tolist() == [102, 900, 901]
    assert mask_np[1, :5].tolist() == [0.0, 1.0, 1.0, 1.0, 0.0]

    old_np = grpo_trainer.place_old_nlog_probs(prompts, completions, rb.logprobs, Tp)
    new_np = old_np.copy()
    new_np[0, 4] = 99.0
    new_np[0, 5] = 99.0
    adv_np = np.array([1.0, -1.0], dtype=np.float32)
    mismatch, clipped = grpo_trainer.clipping_stats(old_np, new_np, mask_np, adv_np, eps=0.2)
    assert mismatch.size == 6
    assert float(mismatch.max()) == pytest.approx(0.0)
    assert float(clipped.mean()) == pytest.approx(0.0)

    # Real Blackhole autograd check: masked-out observation tokens (cols 4, 5 on row 0) must get
    # exact 0.0 gradient even with large log-prob perturbation, while assistant tokens get non-zero grad.
    _device()
    nlog_old = ttml.autograd.Tensor.from_numpy(old_np, ttnn.Layout.TILE, ttnn.DataType.BFLOAT16)
    nlog_old.set_requires_grad(False)
    nlog_new = ttml.autograd.Tensor.from_numpy(new_np, ttnn.Layout.TILE, ttnn.DataType.BFLOAT16)
    nlog_new.set_requires_grad(True)
    mask_t = ttml.autograd.Tensor.from_numpy(mask_np, ttnn.Layout.ROW_MAJOR, ttnn.DataType.BFLOAT16)
    mask_t.set_requires_grad(False)
    adv_val = grpo_trainer.upload_micro_advantages(adv_np, None, 1)
    adv_t = ttml.autograd.create_tensor(adv_val, requires_grad=False)

    loss = grpo_trainer.GRPOTrainer._compute_grpo_loss(
        None, nlog_old, nlog_new, mask_t, adv_t, 2, 0.2, ddp_world_size=1
    )
    loss.backward(retain_graph=False)
    grad = ttnn.to_torch(nlog_new.get_grad()).float().numpy()
    ttml.autograd.AutoContext.get_instance().reset_graph()

    assert float(grad[0, 4]) == 0.0
    assert float(grad[0, 5]) == 0.0
    assert float(grad[0, 0]) == 0.0
    assert float(grad[0, 1]) == 0.0
    assert np.all(np.abs(grad[0, [2, 3, 6]]) > 0.0)
    assert np.all(np.abs(grad[1, [1, 2, 3]]) > 0.0)

    bad_mask = padded_mask.copy()
    bad_mask[0, 0] = 0.5
    bad_rb = grpo_trainer.RolloutBatch(
        weight_version=1, prompts=prompts, completions=completions, logprobs=padded_lps, loss_mask=bad_mask
    )
    with pytest.raises(RuntimeError, match="loss_mask values must be binary"):
        rollout_batch_source.validate_rollout_batch(bad_rb, num_prompts=2, num_generations=1, max_completion_length=6)


# ---------------------------------------------------------------------------
# Phase B2: Container-shaped Agent Harness + Multi-Turn Agent Orchestrator
# ---------------------------------------------------------------------------


def test_agent_harness_calculator_http_lifecycle(expect_error):
    assert agent_harness.safe_eval_calc("15 * 27 + 4") == "409"
    assert agent_harness.safe_eval_calc("(10 - 3) * 6 / 2") == "21"
    with expect_error(ValueError, "unsupported expression element"):
        agent_harness.safe_eval_calc("__import__('os').system('id')")
    with expect_error(ValueError, "exceeds limit"):
        agent_harness.safe_eval_calc("2 ** 1000")

    srv, rt = agent_harness.start_harness_server("127.0.0.1", 0)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        client = agent_harness.AgentHarnessClient(f"http://127.0.0.1:{srv.server_address[1]}")
        assert client.health()["envs"] == ["calc"]

        sess = client.create_session(env_id="calc", metadata={"task": "gsm8k"})
        sid = sess["session_id"]
        assert rt.active_sessions == 1
        assert sess["tools"][0]["name"] == "calculator"

        step1 = client.step(sid, tool_name="calculator", arguments={"expression": "18 * 12"})
        assert step1["observation"] == "216"
        assert step1["error"] is None
        assert step1["step_index"] == 1

        step_bad = client.step(sid, tool_name="shell", arguments={"cmd": "ls"})
        assert "unknown tool" in step_bad["error"]

        closed = client.close_session(sid)
        assert closed["status"] == "closed"
        assert rt.active_sessions == 0
    finally:
        srv.shutdown()
        srv.server_close()


def test_agent_orchestrator_multiturn_token_prefix_and_loss_mask():
    # Character-level deterministic tokenizer for exact token-ID prefix testing
    encode_fn = lambda s: [ord(ch) for ch in s]
    decode_fn = lambda ids: "".join(chr(i) for i in ids)

    harness_srv, harness_rt = agent_harness.start_harness_server("127.0.0.1", 0)
    threading.Thread(target=harness_srv.serve_forever, daemon=True).start()
    harness_url = f"http://127.0.0.1:{harness_srv.server_address[1]}"

    seen_requests: List[List[int]] = []

    class _FakeDGenHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0") or "0")
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            inp = body["input_ids"]
            seen_requests.append(list(inp))
            if len(seen_requests) == 1:
                text = 'Let us compute: <tool_call>{"name":"calculator","arguments":{"expression":"15 * 27"}}</tool_call> IGNORED'
            else:
                text = " Answer is 405."
            out_ids = encode_fn(text)
            resp = {
                "output_ids": out_ids,
                "meta_info": {
                    "output_token_logprobs": [[-0.25, tid] for tid in out_ids],
                    "weight_version": 2,
                },
            }
            raw = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    dgen_srv = ThreadingHTTPServer(("127.0.0.1", 0), _FakeDGenHandler)
    threading.Thread(target=dgen_srv.serve_forever, daemon=True).start()
    dgen_url = f"http://127.0.0.1:{dgen_srv.server_address[1]}"

    orch_srv, orch_rt = agent_orchestrator.start_orchestrator_server(
        inference_url=dgen_url,
        harness_url=harness_url,
        encode_fn=encode_fn,
        decode_fn=decode_fn,
        host="127.0.0.1",
        port=0,
    )
    threading.Thread(target=orch_srv.serve_forever, daemon=True).start()
    orch_url = f"http://127.0.0.1:{orch_srv.server_address[1]}"

    try:
        prompt_ids = encode_fn("What is 15 * 27?")
        res = http_client.http_json(
            f"{orch_url}/v1/rollout/episode",
            {
                "input_ids": prompt_ids,
                "sampling_params": {"temperature": 1.0, "top_k": 32, "top_p": 1.0},
                "env_id": "calc",
                "max_turns": 4,
                "max_completion_length": 256,
            },
            method="POST",
        )
        assert res["turns"] == 2
        assert res["weight_version"] == 2
        assert len(res["tool_calls"]) == 1
        assert res["tool_calls"][0]["observation"] == "405"
        assert harness_rt.active_sessions == 0
        assert orch_rt.active_episodes == 0

        full_text = decode_fn(res["output_ids"])
        assert "IGNORED" not in full_text
        assert "<tool_response>405</tool_response>" in full_text
        assert full_text.endswith(" Answer is 405.")

        # Verify strict token-ID prefix invariance on turn 2 (zero retokenization drift!)
        assert len(seen_requests) == 2
        assert seen_requests[0] == prompt_ids
        env_text = "\n<tool_response>405</tool_response>\n"
        turn1_kept_text = (
            'Let us compute: <tool_call>{"name":"calculator","arguments":{"expression":"15 * 27"}}</tool_call>'
        )
        assert seen_requests[1] == prompt_ids + encode_fn(turn1_kept_text) + encode_fn(env_text)

        # Verify exact loss_mask: 1.0 for assistant tokens, 0.0 for tool_response tokens
        n_t1 = len(encode_fn(turn1_kept_text))
        n_env = len(encode_fn(env_text))
        n_t2 = len(encode_fn(" Answer is 405."))
        assert res["loss_mask"][:n_t1] == [1.0] * n_t1
        assert res["loss_mask"][n_t1 : n_t1 + n_env] == [0.0] * n_env
        assert res["loss_mask"][n_t1 + n_env : n_t1 + n_env + n_t2] == [1.0] * n_t2
        assert res["logprobs"][n_t1 : n_t1 + n_env] == [0.0] * n_env
    finally:
        orch_srv.shutdown()
        orch_srv.server_close()
        dgen_srv.shutdown()
        dgen_srv.server_close()
        harness_srv.shutdown()
        harness_srv.server_close()


def test_dgen_rollout_batch_source_with_agent_orchestrator_and_episode_pause(monkeypatch):
    events: List[str] = []

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _reply(self, obj):
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0") or "0")
            if length:
                self.rfile.read(length)
            events.append(self.path)
            if self.path == "/v1/rollout/episode":
                self._reply(
                    {
                        "output_ids": [10, 11, 90, 91, 12],
                        "logprobs": [-0.2, -0.3, 0.0, 0.0, -0.1],
                        "loss_mask": [1.0, 1.0, 0.0, 0.0, 1.0],
                        "weight_version": 0,
                        "turns": 2,
                    }
                )
            elif self.path == "/pause_generation":
                self._reply({"status": "ok", "landing_slot": 1})
            else:
                self._reply({"status": "ok"})

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"

    class _FakeSender:
        def send_weights(self, weights, *, dst_slot, report_timings=True):
            events.append(f"migrate:{dst_slot}")
            return kvm_weight_bridge.WeightTransferStats(
                migration_id=1,
                dst_slot=dst_slot,
                total_bytes=1024,
                num_chunks=1,
                pad_copy_s=0.01,
                migrate_rpc_s=0.02,
                total_s=0.03,
                rpc_gbps=1.0,
                effective_gbps=1.0,
                kvm_response={"status": "SUCCESSFUL"},
            )

    monkeypatch.setattr(dgen_rollout_batch_source, "weights_ref_hf_dict", lambda m: {"w": m})
    fake_tok = types.SimpleNamespace(decode=lambda ids, **kw: "ok")
    src = dgen_rollout_batch_source.DGenRolloutBatchSource(
        worker_url=base,
        control_url=base,
        agent_orchestrator_url=base,
        env_id="calc",
        max_turns=3,
        weight_sender=_FakeSender(),
        prompts=[[1, 2]],
        extra_columns={},
        batch_prompts=1,
        tokenizer=fake_tok,
        reward_funcs=[lambda completions, **kw: [1.0] * len(completions)],
        num_generations=2,
        max_completion_length=8,
    )
    try:
        src.update_weights(object(), step=0)
        assert events == [
            "/pause_episodes",
            "/pause_generation",
            "migrate:1",
            "/commit_weights",
            "/flush_cache",
            "/resume_generation",
            "/resume_episodes",
        ]
        batches = list(src)
        assert len(batches) == 1
        rb = batches[0].rollout
        assert rb.loss_mask is not None
        assert rb.loss_mask.shape == (2, 8)
        assert rb.loss_mask[0, :5].tolist() == [1.0, 1.0, 0.0, 0.0, 1.0]
        assert rb.loss_mask[0, 5:].tolist() == [0.0, 0.0, 0.0]
    finally:
        srv.shutdown()
        srv.server_close()


def test_frontend_client_sglang_and_dynamo_parity():
    assert frontend_client.resolve_frontend_kind("http://127.0.0.1:30000", "auto") == "sglang"
    assert frontend_client.resolve_frontend_kind("http://127.0.0.1:8000/v1/completions", "auto") == "dynamo"
    with pytest.raises(ValueError, match="Unsupported frontend_kind"):
        frontend_client.resolve_frontend_kind("http://127.0.0.1:8000", "triton")

    sampling = {"max_new_tokens": 16, "temperature": 0.9, "top_k": 32, "top_p": 0.95, "n": 1}
    url_sg, pay_sg, kind_sg = frontend_client.build_generate_endpoint_and_payload(
        "http://127.0.0.1:30000",
        [10, 20],
        sampling,
        frontend_kind="sglang",
    )
    assert kind_sg == "sglang"
    assert url_sg == "http://127.0.0.1:30000/generate"
    assert pay_sg == {
        "input_ids": [10, 20],
        "sampling_params": {
            "max_new_tokens": 16,
            "temperature": 0.9,
            "top_k": 32,
            "top_p": 0.95,
            "n": 1,
        },
        "return_logprob": True,
        "stream": False,
    }

    url_dy, pay_dy, kind_dy = frontend_client.build_generate_endpoint_and_payload(
        "http://127.0.0.1:8000",
        [10, 20],
        sampling,
        frontend_kind="dynamo",
        frontend_model="meta-llama/Llama-3.1-8B-Instruct",
    )
    assert kind_dy == "dynamo"
    assert url_dy == "http://127.0.0.1:8000/v1/completions"
    assert pay_dy == {
        "model": "meta-llama/Llama-3.1-8B-Instruct",
        "prompt": [10, 20],
        "max_tokens": 16,
        "temperature": 0.9,
        "top_p": 0.95,
        "top_k": 32,
        "n": 1,
        "logprobs": 1,
        "stream": False,
        "nvext": {
            "return_tokens_as_token_ids": True,
            "return_weight_version": True,
        },
    }

    ids_sg, lps_sg, ver_sg = frontend_client.parse_generate_response(
        {
            "output_ids": [101, 102],
            "meta_info": {"output_token_logprobs": [[-0.2, 101], [-0.4, 102]], "weight_version": 5},
        },
        frontend_kind="sglang",
    )
    assert (ids_sg, lps_sg, ver_sg) == ([101, 102], [-0.2, -0.4], 5)

    ids_dy, lps_dy, ver_dy = frontend_client.parse_generate_response(
        {
            "choices": [
                {
                    "text": "",
                    "logprobs": {
                        "tokens": ["token_id:101", "token_id:102"],
                        "token_logprobs": [-0.2, -0.4],
                    },
                    "nvext": {"weight_version": 5},
                }
            ]
        },
        frontend_kind="dynamo",
    )
    assert (ids_dy, lps_dy, ver_dy) == ([101, 102], [-0.2, -0.4], 5)

    with pytest.raises(RuntimeError, match="missing meta_info.weight_version"):
        frontend_client.parse_generate_response(
            {"output_ids": [101], "meta_info": {"output_token_logprobs": [[-0.2, 101]]}},
            frontend_kind="sglang",
        )
    with pytest.raises(RuntimeError, match="missing weight_version"):
        frontend_client.parse_generate_response(
            {"choices": [{"token_ids": [101], "logprobs": {"token_logprobs": [-0.2]}}]},
            frontend_kind="dynamo",
        )


def test_frontend_client_surfaces_http_503_body():
    class _ErrHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def do_POST(self):
            raw = b'{"error":"worker paused for weight sync"}'
            self.send_response(503)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    srv, th, url = _serve_http(_ErrHandler)
    try:
        with pytest.raises(RuntimeError, match="HTTP 503.*worker paused for weight sync"):
            frontend_client.generate_tokens(url, [1, 2], {"max_new_tokens": 4, "n": 1}, frontend_kind="sglang")
    finally:
        srv.shutdown()
        srv.server_close()
        th.join(timeout=5.0)


def test_pd_weight_coordinator_atomic_version_barrier_and_dual_table_env():
    env = pd_weight_coordinator.build_dual_table_kvm_env(
        kvm_id="prefill-0",
        kv_table_path="/tmp/prefill_kv.pb",
        weight_table_path="/tmp/prefill_weights.pb",
        peers=["trainer-0", "decode-0"],
        etcd_endpoint="http://127.0.0.1:2379",
        device_map_path="/tmp/prefill_devmap.txt",
        health_port=8081,
        control_port=9081,
    )
    assert env["KV_MANAGER_KV_CHUNK_TABLE_PATHS"] == "/tmp/prefill_kv.pb,/tmp/prefill_weights.pb"
    assert env["PEERS"] == "trainer-0,decode-0"

    timeline: List[str] = []
    timeline_lock = threading.Lock()

    def _make_worker_srv(name: str):
        state = {"active_slot": 0, "weight_version": -1}

        class _H(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                pass

            def _reply(self, obj):
                raw = json.dumps(obj).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self):
                if self.path == "/health":
                    self._reply({"status": "ok", "active_slot": state["active_slot"]})
                elif self.path == "/landing_slot":
                    self._reply(
                        {
                            "landing_slot": 1 - state["active_slot"],
                            "active_slot": state["active_slot"],
                            "active_version": state["weight_version"],
                        }
                    )

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0") or "0")
                body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
                with timeline_lock:
                    timeline.append(f"{name}:{self.path}")
                if self.path == "/pause_generation":
                    self._reply({"status": "ok", "landing_slot": 1 - state["active_slot"]})
                elif self.path == "/commit_weights":
                    state["active_slot"] = int(body["slot"])
                    state["weight_version"] = int(body["weight_version"])
                    self._reply({"status": "ok", "weight_version": state["weight_version"]})
                else:
                    self._reply({"status": "ok"})

        return _serve_http(_H)

    p_srv, p_th, p_url = _make_worker_srv("prefill-0")
    d_srv, d_th, d_url = _make_worker_srv("decode-0")
    coord_srv, coord = pd_weight_coordinator.start_pd_coordinator_server(
        [
            pd_weight_coordinator.PDPoolMember("p0", "prefill", p_url, "prefill-0"),
            pd_weight_coordinator.PDPoolMember("d0", "decode", d_url, "decode-0"),
        ],
        host="127.0.0.1",
        port=0,
    )
    coord_th = threading.Thread(target=coord_srv.serve_forever, daemon=True)
    coord_th.start()
    c_url = f"http://127.0.0.1:{coord_srv.server_address[1]}"
    try:
        ls = http_client.http_json(f"{c_url}/landing_slot", None, method="GET")
        assert ls["landing_slot"] == 1
        assert [t["kvm_id"] for t in ls["targets"]] == ["prefill-0", "decode-0"]

        pr = http_client.http_json(f"{c_url}/pause_generation", {}, method="POST")
        assert pr["landing_slot"] == 1
        assert timeline == ["prefill-0:/pause_generation", "decode-0:/pause_generation"]

        cr = http_client.http_json(f"{c_url}/commit_weights", {"slot": 1, "weight_version": 7}, method="POST")
        assert cr["weight_version"] == 7

        http_client.http_json(f"{c_url}/flush_cache", {}, method="POST")
        timeline.clear()
        http_client.http_json(f"{c_url}/resume_generation", {}, method="POST")
        assert timeline == ["decode-0:/resume_generation", "prefill-0:/resume_generation"]
    finally:
        coord.close()
        for srv, th in ((coord_srv, coord_th), (p_srv, p_th), (d_srv, d_th)):
            srv.shutdown()
            srv.server_close()
            th.join(timeout=5.0)


def test_pd_weight_coordinator_rejects_missing_version_and_refuses_resume_after_partial_commit():
    decode_mode = {"mode": "missing_version"}

    def _make_worker(is_decode: bool):
        class _H(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                pass

            def _reply(self, code, obj):
                raw = json.dumps(obj).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0") or "0")
                body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
                if self.path == "/pause_generation":
                    self._reply(200, {"status": "ok", "landing_slot": 1})
                elif self.path == "/commit_weights":
                    if is_decode and decode_mode["mode"] == "missing_version":
                        self._reply(200, {"status": "ok"})
                    elif is_decode and decode_mode["mode"] == "fail":
                        self._reply(500, {"error": "decode commit error"})
                    else:
                        self._reply(200, {"status": "ok", "weight_version": int(body["weight_version"])})
                else:
                    self._reply(200, {"status": "ok"})

        return _serve_http(_H)

    p_srv, p_th, p_url = _make_worker(is_decode=False)
    d_srv, d_th, d_url = _make_worker(is_decode=True)
    coord = pd_weight_coordinator.PDWeightCoordinator(
        [
            pd_weight_coordinator.PDPoolMember("p0", "prefill", p_url, "prefill-0"),
            pd_weight_coordinator.PDPoolMember("d0", "decode", d_url, "decode-0"),
        ]
    )
    try:
        coord.pause_generation()
        with pytest.raises(RuntimeError, match="d0=<missing>"):
            coord.commit_weights(1)
        with pytest.raises(RuntimeError, match="refusing resume_generation"):
            coord.resume_generation()

        decode_mode["mode"] = "fail"
        with pytest.raises(RuntimeError, match="commit_weights failed"):
            coord.commit_weights(2)
        with pytest.raises(RuntimeError, match="refusing resume_generation"):
            coord.resume_generation()
    finally:
        coord.close()
        for srv, th in ((p_srv, p_th), (d_srv, d_th)):
            srv.shutdown()
            srv.server_close()
            th.join(timeout=5.0)


def test_dgen_async_pd_mode_fails_fast_when_landing_slot_errors(tmp_path):
    device = _device()
    model = _make_tiny_llama()
    fail_landing = {"on": False}

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _reply(self, code, obj):
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            if self.path == "/landing_slot" and fail_landing["on"]:
                self._reply(500, {"error": "decode-0 unreachable"})
                return
            self._reply(200, {"status": "ok", "active_slot": 0})

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0") or "0")
            if length:
                self.rfile.read(length)
            if self.path == "/migrate":
                self._reply(200, {"status": "SUCCESSFUL"})
            elif self.path == "/pause_generation":
                self._reply(
                    200,
                    {
                        "status": "ok",
                        "landing_slot": 1,
                        "targets": [
                            {"worker_id": "p0", "role": "prefill", "kvm_id": "prefill-0", "landing_slot": 1},
                            {"worker_id": "d0", "role": "decode", "kvm_id": "decode-0", "landing_slot": 1},
                        ],
                    },
                )
            elif self.path == "/generate":
                self._reply(
                    200,
                    {
                        "output_ids": [10],
                        "meta_info": {"output_token_logprobs": [[-0.2, 10]], "weight_version": 0},
                    },
                )
            else:
                self._reply(200, {"status": "ok", "weight_version": 0})

    srv, th, url = _serve_http(_Handler)
    sender = kvm_weight_bridge.KvmWeightSender(
        mesh_device=device,
        template_weights=weights_ref_hf_dict(model),
        kvm_url=url,
        pb_path=str(tmp_path / "pd_fail.pb"),
    )
    tok = types.SimpleNamespace(decode=lambda ids, **kw: "ok")
    src = dgen_async_rollout_batch_source.DGenAsyncRolloutBatchSource(
        worker_url=url,
        control_url=url,
        weight_sender=sender,
        prompts=[[1, 2]],
        extra_columns={},
        batch_prompts=1,
        tokenizer=tok,
        reward_funcs=[lambda completions, **kw: [1.0] * len(completions)],
        num_generations=1,
        max_completion_length=4,
        weight_sync_every=1,
        max_staleness=1,
    )
    try:
        src.update_weights(model, step=0)
        assert src._pd_mode is True
        fail_landing["on"] = True
        src.update_weights(model, step=1)
        src.close()
        with pytest.raises(RuntimeError, match="HTTP 500.*decode-0 unreachable"):
            src._raise_if_background_error()
    finally:
        src.close()
        srv.shutdown()
        srv.server_close()
        th.join(timeout=5.0)


def test_dgen_async_with_disaggregated_pd_coordinator_and_dynamo_frontend_on_device(tmp_path):
    device = _device()
    model = _make_tiny_llama()
    migrated_targets: List[Tuple[str, int]] = []
    mig_lock = threading.Lock()

    class _KvmHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0") or "0")
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            with mig_lock:
                migrated_targets.append((str(body.get("receiver")), int(body["dst_slot"])))
            raw = json.dumps({"status": "SUCCESSFUL", "duration_ms": 1.0}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    kvm_srv, kvm_th, kvm_url = _serve_http(_KvmHandler)
    pd_version = {"v": 0}

    def _make_pd_worker():
        st = {"active_slot": 0, "weight_version": 0}

        class _H(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                pass

            def _reply(self, obj):
                raw = json.dumps(obj).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self):
                if self.path == "/landing_slot":
                    self._reply({"landing_slot": 1 - st["active_slot"], "active_version": st["weight_version"]})
                else:
                    self._reply({"status": "ok", "active_slot": st["active_slot"]})

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0") or "0")
                body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
                if self.path == "/pause_generation":
                    self._reply({"status": "ok", "landing_slot": 1 - st["active_slot"]})
                elif self.path == "/commit_weights":
                    st["active_slot"] = int(body["slot"])
                    st["weight_version"] = int(body["weight_version"])
                    pd_version["v"] = st["weight_version"]
                    self._reply({"status": "ok", "weight_version": st["weight_version"]})
                else:
                    self._reply({"status": "ok"})

        return _serve_http(_H)

    p_srv, p_th, p_url = _make_pd_worker()
    d_srv, d_th, d_url = _make_pd_worker()
    coord_srv, coord = pd_weight_coordinator.start_pd_coordinator_server(
        [
            pd_weight_coordinator.PDPoolMember("p0", "prefill", p_url, "prefill-0", backend="tt_metal_prefill"),
            pd_weight_coordinator.PDPoolMember("d0", "decode", d_url, "decode-0", backend="tt_blaze_decode"),
        ],
        prefill_kv_contract=llama_pd_disagg.llama31_prefill_kv_contract(),
        decode_kv_contract=llama_pd_disagg.llama31_decode_kv_contract(),
        host="127.0.0.1",
        port=0,
    )
    coord_th = threading.Thread(target=coord_srv.serve_forever, daemon=True)
    coord_th.start()
    coord_url = f"http://127.0.0.1:{coord_srv.server_address[1]}"

    class _DynamoFrontend(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def do_POST(self):
            assert self.path == "/v1/completions"
            length = int(self.headers.get("Content-Length", "0") or "0")
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            assert isinstance(body["prompt"], list)
            resp = {
                "choices": [
                    {
                        "text": "",
                        "token_ids": [42, 43, 44],
                        "logprobs": {"token_logprobs": [-0.1, -0.2, -0.3]},
                        "nvext": {"weight_version": pd_version["v"]},
                    }
                ]
            }
            raw = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    dyn_srv, dyn_th, dyn_url = _serve_http(_DynamoFrontend)
    sender = kvm_weight_bridge.KvmWeightSender(
        mesh_device=device,
        template_weights=weights_ref_hf_dict(model),
        kvm_url=kvm_url,
        pb_path=str(tmp_path / "pd_train.pb"),
    )
    tok = types.SimpleNamespace(decode=lambda ids, **kw: "42")
    src = dgen_async_rollout_batch_source.DGenAsyncRolloutBatchSource(
        worker_url=dyn_url,
        control_url=coord_url,
        frontend_kind="dynamo",
        frontend_model="meta-llama/Llama-3.1-8B-Instruct",
        weight_sender=sender,
        prompts=[[1, 2], [3, 4]],
        extra_columns={},
        batch_prompts=1,
        tokenizer=tok,
        reward_funcs=[lambda completions, **kw: [1.0] * len(completions)],
        num_generations=2,
        max_completion_length=6,
        weight_sync_every=1,
        max_staleness=2,
    )
    try:
        src.update_weights(model, step=0)
        assert sorted(migrated_targets) == [("decode-0", 1), ("prefill-0", 1)]

        it = iter(src)
        b0 = next(it)
        assert b0.rollout.completions == [[42, 43, 44], [42, 43, 44]]

        migrated_targets.clear()
        src.update_weights(model, step=1)
        src.close()
        assert sorted(migrated_targets) == [("decode-0", 0), ("prefill-0", 0)]
        assert pd_version["v"] == 1
        assert len(src.sync_history) == 2
        assert src.sync_history[1].overlapped is True
    finally:
        src.close()
        coord.close()
        for srv, th in (
            (dyn_srv, dyn_th),
            (coord_srv, coord_th),
            (p_srv, p_th),
            (d_srv, d_th),
            (kvm_srv, kvm_th),
        ):
            srv.shutdown()
            srv.server_close()
            th.join(timeout=5.0)


def test_pd_weight_coordinator_handles_plaintext_ok_health():
    class _PlainHealthHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/health":
                raw = b"OK"
                self.send_response(200)
                self.send_header("Content-Type", "text/plain")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            self.send_response(404)
            self.end_headers()

    p_srv, p_th, p_url = _serve_http(_PlainHealthHandler)
    d_srv, d_th, d_url = _serve_http(_PlainHealthHandler)
    coord = pd_weight_coordinator.PDWeightCoordinator(
        [
            pd_weight_coordinator.PDPoolMember("p0", "prefill", p_url, "prefill-0"),
            pd_weight_coordinator.PDPoolMember("d0", "decode", d_url, "decode-0"),
        ]
    )
    try:
        health = coord.health()
        assert health["status"] == "ok"
        assert health["prefill_backends"] == ["tt_metal_prefill"]
        assert health["decode_backends"] == ["tt_blaze_decode"]
        assert health["members"]["p0"]["raw"] == "OK"
        assert health["members"]["p0"]["backend"] == "tt_metal_prefill"
        assert health["members"]["d0"]["raw"] == "OK"
        assert health["members"]["d0"]["backend"] == "tt_blaze_decode"
    finally:
        coord.close()
        for srv, th in ((p_srv, p_th), (d_srv, d_th)):
            srv.shutdown()
            srv.server_close()
            th.join(timeout=5.0)


def test_llama31_pd_cluster_spec_matches_tt_metal_prefill_kv_contract():
    from models.demos.llama_3p1_8b_d_p.reference.llama_3p1_8b_config import Llama31_8BConfig
    from models.demos.llama_3p1_8b_d_p.tt.runners.kv_layout import CONFIG_NAMES, PrefillKVLayout

    spec = llama_pd_disagg.Llama31PDClusterSpec()
    assert spec.num_layers == Llama31_8BConfig.NUM_LAYERS
    assert spec.hidden_size == Llama31_8BConfig.EMB_SIZE
    assert spec.num_attention_heads == Llama31_8BConfig.NUM_ATTENTION_HEADS
    assert spec.num_kv_heads == Llama31_8BConfig.NUM_KEY_VALUE_HEADS
    assert spec.head_dim == Llama31_8BConfig.HEAD_DIM
    assert spec.vocab_size == Llama31_8BConfig.VOCAB_SIZE
    assert spec.kv_config_names == CONFIG_NAMES
    assert spec.kv_chunk_size_bytes == PrefillKVLayout(num_banks=12).chunk_size_bytes == 4352

    prefill_contract = llama_pd_disagg.llama31_prefill_kv_contract(spec)
    decode_contract = llama_pd_disagg.llama31_decode_kv_contract(spec)
    pd_weight_coordinator.validate_kv_migration_contract(prefill_contract, decode_contract)

    # Mismatched config ordering (swapping K and V) must fail fast.
    bad_order = pd_weight_coordinator.KVMigrationContract(
        config_names=tuple(reversed(spec.kv_config_names)),
        num_layers=spec.num_layers,
        kv_block_size=spec.kv_block_size,
        chunk_size_bytes=spec.kv_chunk_size_bytes,
    )
    with pytest.raises(ValueError, match="config_names mismatch"):
        pd_weight_coordinator.validate_kv_migration_contract(prefill_contract, bad_order)

    # Decode max_seq_len smaller than prefill must fail fast.
    short_decode = pd_weight_coordinator.KVMigrationContract(
        config_names=spec.kv_config_names,
        num_layers=spec.num_layers,
        kv_block_size=spec.kv_block_size,
        chunk_size_bytes=spec.kv_chunk_size_bytes,
        max_seq_len=spec.max_seq_len // 2,
    )
    with pytest.raises(ValueError, match="max_seq_len"):
        pd_weight_coordinator.validate_kv_migration_contract(prefill_contract, short_decode)

    # Verify real tt-metal prefill env, tt-blaze decode command, and tt-d-gen Dynamo worker configs.
    prefill_env = llama_pd_disagg.build_llama31_prefill_runner_env(
        spec,
        checkpoint_path="/mnt/models/Llama-3.1-8B-Instruct",
        kv_table_path="/tmp/prefill_kv.pb",
        device_map_path="/tmp/prefill_devmap.txt",
        model_descriptor_path="/tmp/prefill_desc.json",
    )
    assert prefill_env["PREFILL_MODEL"] == "llama_3p1_8b"
    assert prefill_env["PREFILL_H2D_SERVICE_ID"] == "llama31_prefill"
    assert prefill_env["PREFILL_LAYER_ACK_D2H"] == "0"
    assert prefill_env["TT_MIGRATION_EXPORT_TO_FILE"] == "1"

    decode_cmd = llama_pd_disagg.build_llama31_blaze_decode_cmd(
        spec,
        ttrun_path="tt-metal/ttnn/ttnn/distributed/ttrun.py",
        mesh_graph_descriptor_path="tests/testfiles/mesh_graph_descriptors/" + spec.decode_mesh_graph_descriptor,
        hosts="galaxy-0",
        model_path="/mnt/models/Llama-3.1-8B-Instruct",
        kv_table_path="/tmp/decode_kv.pb",
        device_map_path="/tmp/decode_devmap.txt",
    )
    assert "blaze_models.llama.llama_3p1_8b.serve" in decode_cmd
    assert "--io-socket-descriptor-prefix" in decode_cmd
    assert spec.decode_socket_prefix in decode_cmd
    assert "--migration-table-path" in decode_cmd

    p_cfg = llama_pd_disagg.build_llama31_dynamo_prefill_config(
        spec,
        model_path="/mnt/models/Llama-3.1-8B-Instruct",
        kv_table_path="/tmp/prefill_kv.pb",
        weight_table_path="/tmp/prefill_weights.pb",
        kvm_control_url="http://127.0.0.1:9081",
        control_url="http://127.0.0.1:30011",
    )
    d_cfg = llama_pd_disagg.build_llama31_dynamo_decode_config(
        spec,
        model_path="/mnt/models/Llama-3.1-8B-Instruct",
        kv_table_path="/tmp/decode_kv.pb",
        weight_table_path="/tmp/decode_weights.pb",
        kvm_control_url="http://127.0.0.1:9082",
        control_url="http://127.0.0.1:30021",
    )
    assert p_cfg["backend"] == "tt_metal_prefill"
    assert p_cfg["service_id"] == "llama31_prefill"
    assert d_cfg["backend"] == "tt_blaze_decode"
    assert d_cfg["h2d_socket_id"] == "llama31_8b"
    assert d_cfg["d2h_socket_id"] == "llama31_8b"
    assert p_cfg["kv_config_names"] == d_cfg["kv_config_names"] == list(CONFIG_NAMES)

    # 5-part CLI member spec with explicit backend.
    m5 = pd_weight_coordinator._parse_member_spec("decode:tt_blaze_decode:d0:decode-0:http://127.0.0.1:30021")
    assert (m5.role, m5.backend, m5.worker_id, m5.kvm_id, m5.control_url) == (
        "decode",
        "tt_blaze_decode",
        "d0",
        "decode-0",
        "http://127.0.0.1:30021",
    )


def test_pack_hf_weights_for_llama_prefill_matches_tt_metal_qkv_packer():
    from models.demos.llama_3p1_8b_d_p.reference.llama_3p1_8b_config import Llama31_8BConfig
    from models.demos.llama_3p1_8b_d_p.tt.qkv import QKVProjection

    gen = torch.Generator().manual_seed(42)
    h = Llama31_8BConfig.EMB_SIZE  # 4096
    inter = 14336
    q_w = torch.randn((h, h), generator=gen, dtype=torch.bfloat16)
    k_w = torch.randn(
        (Llama31_8BConfig.NUM_KEY_VALUE_HEADS * Llama31_8BConfig.HEAD_DIM, h), generator=gen, dtype=torch.bfloat16
    )
    v_w = torch.randn(
        (Llama31_8BConfig.NUM_KEY_VALUE_HEADS * Llama31_8BConfig.HEAD_DIM, h), generator=gen, dtype=torch.bfloat16
    )
    o_w = torch.randn((h, h), generator=gen, dtype=torch.bfloat16)
    gate_w = torch.randn((inter, h), generator=gen, dtype=torch.bfloat16)
    up_w = torch.randn((inter, h), generator=gen, dtype=torch.bfloat16)
    down_w = torch.randn((h, inter), generator=gen, dtype=torch.bfloat16)
    in_norm = torch.randn((h,), generator=gen, dtype=torch.bfloat16)
    post_norm = torch.randn((h,), generator=gen, dtype=torch.bfloat16)

    hf_sd = {
        "model.layers.0.input_layernorm.weight": in_norm,
        "model.layers.0.post_attention_layernorm.weight": post_norm,
        "model.layers.0.self_attn.q_proj.weight": q_w,
        "model.layers.0.self_attn.k_proj.weight": k_w,
        "model.layers.0.self_attn.v_proj.weight": v_w,
        "model.layers.0.self_attn.o_proj.weight": o_w,
        "model.layers.0.mlp.gate_proj.weight": gate_w,
        "model.layers.0.mlp.up_proj.weight": up_w,
        "model.layers.0.mlp.down_proj.weight": down_w,
    }
    packed = llama_pd_disagg.pack_hf_weights_for_llama_prefill(hf_sd, num_layers=1, tp=8)

    expected_qkv = QKVProjection._pack_raw_hf_weights(
        {"q_proj.weight": q_w, "k_proj.weight": k_w, "v_proj.weight": v_w}
    ).to(torch.bfloat16)
    assert torch.equal(packed["layers.0.qkv.qkv_weight"], expected_qkv)
    assert tuple(packed["layers.0.input_norm.weight"].shape) == (1, 1, h // 32, 32)
    assert tuple(packed["layers.0.post_attention_norm.weight"].shape) == (1, 1, h // 32, 32)
    assert torch.equal(packed["layers.0.output_projection.o_weight"], o_w.transpose(-2, -1))
    assert torch.equal(packed["layers.0.mlp.gate_weight"], gate_w.transpose(-2, -1))
    assert torch.equal(packed["layers.0.mlp.up_weight"], up_w.transpose(-2, -1))
    assert torch.equal(packed["layers.0.mlp.down_weight"], down_w.transpose(-2, -1))


def test_llama_prefill_weight_control_runtime_and_pd_coordinator_on_device(tmp_path):
    device = _device()

    # Build a PrefillModel-shaped set of live DRAM weight tensors on Blackhole.
    live_emb, _ = _make_bf16_tensor(device, (1, 1, 64, 64), seed=1, layout=ttnn.ROW_MAJOR_LAYOUT)
    live_in_norm, _ = _make_bf16_tensor(device, (1, 1, 2, 32), seed=2, layout=ttnn.ROW_MAJOR_LAYOUT)
    live_post_norm, _ = _make_bf16_tensor(device, (1, 1, 2, 32), seed=3, layout=ttnn.ROW_MAJOR_LAYOUT)
    live_qkv, _ = _make_bf16_tensor(device, (1, 1, 64, 96), seed=4, layout=ttnn.TILE_LAYOUT)
    live_o, _ = _make_bf16_tensor(device, (64, 64), seed=5, layout=ttnn.TILE_LAYOUT)
    live_gate, _ = _make_bf16_tensor(device, (64, 128), seed=6, layout=ttnn.TILE_LAYOUT)
    live_up, _ = _make_bf16_tensor(device, (64, 128), seed=7, layout=ttnn.TILE_LAYOUT)
    live_down, _ = _make_bf16_tensor(device, (128, 64), seed=8, layout=ttnn.TILE_LAYOUT)

    prefill_model_stub = types.SimpleNamespace(
        embedding=types.SimpleNamespace(weight=live_emb),
        layers=[
            types.SimpleNamespace(
                input_norm=types.SimpleNamespace(weight=live_in_norm),
                post_attention_norm=types.SimpleNamespace(weight=live_post_norm),
                qkv=types.SimpleNamespace(qkv_weight=live_qkv),
                output_projection=types.SimpleNamespace(o_weight=live_o),
                mlp=types.SimpleNamespace(gate_weight=live_gate, up_weight=live_up, down_weight=live_down),
            )
        ],
        head=None,
    )
    live_weights = llama_pd_disagg.extract_llama_prefill_weight_dict(prefill_model_stub)
    initial_addrs = {k: int(t.buffer_address()) for k, t in live_weights.items()}

    # Build updated trainer weights (TILE_LAYOUT for KVM transport) matching live prefill shapes.
    new_weights = {}
    new_hosts = {}
    for idx, (k, live_t) in enumerate(live_weights.items()):
        t_new, h_new = _make_bf16_tensor(device, tuple(live_t.shape), seed=100 + idx, layout=ttnn.TILE_LAYOUT)
        new_weights[k] = t_new
        new_hosts[k] = h_new

    manifest = llama_pd_disagg.build_llama_prefill_staging_manifest(live_weights)
    prefill_receiver = kvm_weight_bridge.KvmWeightReceiver(
        submeshes=[device],
        manifest=manifest,
        host_name="prefill-0",
        mesh_id_override=1,
        pb_path=str(tmp_path / "prefill_weights.pb"),
        num_slots=1,
    )
    decode_receiver = kvm_weight_bridge.KvmWeightReceiver(
        submeshes=[device],
        manifest=manifest,
        host_name="decode-0",
        mesh_id_override=2,
        pb_path=str(tmp_path / "decode_weights.pb"),
        num_slots=1,
    )

    truncated_calls: List[Tuple[int, int]] = []

    class _FakeLlamaKVCache:
        num_users = 2

        def truncate_prefix(self, slot_idx: int, prefix_len: int) -> None:
            truncated_calls.append((int(slot_idx), int(prefix_len)))

    prefill_rt = llama_pd_disagg.LlamaPrefillWeightControlRuntime(
        receiver=prefill_receiver,
        live_weights=live_weights,
        kv_caches=[_FakeLlamaKVCache()],
        kv_contract=llama_pd_disagg.llama31_prefill_kv_contract(),
        initial_version=0,
    )
    prefill_srv = llama_pd_disagg.start_prefill_weight_control_server(prefill_rt, host="127.0.0.1", port=0)
    prefill_th = threading.Thread(target=prefill_srv.serve_forever, daemon=True)
    prefill_th.start()
    prefill_url = f"http://127.0.0.1:{prefill_srv.server_address[1]}"

    # Decode worker (tt_blaze_decode role) tracking version & flush calls.
    decode_state = {"version": 0, "flushes": 0}

    class _BlazeDecodeHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _reply(self, obj):
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            if self.path == "/landing_slot":
                self._reply({"landing_slot": 0, "active_version": decode_state["version"]})
            else:
                self._reply({"status": "ok", "backend": "tt_blaze_decode", "active_version": decode_state["version"]})

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0") or "0")
            body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
            if self.path == "/pause_generation":
                self._reply({"status": "ok", "landing_slot": 0, "weight_version": decode_state["version"]})
            elif self.path == "/commit_weights":
                decode_state["version"] = int(body["weight_version"])
                self._reply({"status": "ok", "weight_version": decode_state["version"]})
            elif self.path == "/flush_cache":
                decode_state["flushes"] += 1
                self._reply({"status": "ok"})
            else:
                self._reply({"status": "ok"})

    decode_srv, decode_th, decode_url = _serve_http(_BlazeDecodeHandler)

    # Loopback KVM server that actually copies trainer send_pads -> receiver slot_pads on Blackhole!
    receivers_by_id = {"prefill-0": prefill_receiver, "decode-0": decode_receiver}
    sender_box: Dict[str, Any] = {}

    class _LocalKvmServer(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0") or "0")
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            dst_id = str(body["receiver"])
            dst_slot = int(body["dst_slot"])
            rcv = receivers_by_id[dst_id]
            snd = sender_box["sender"]
            dst_pads = rcv.slot_weight_dicts(dst_slot)[0]
            for key in snd.summary.keys:
                ttnn.copy(snd.send_pads[key], dst_pads[key])
            ttnn.synchronize_device(device)
            raw = json.dumps({"status": "SUCCESSFUL", "duration_ms": 0.5}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    kvm_srv, kvm_th, kvm_url = _serve_http(_LocalKvmServer)
    sender = kvm_weight_bridge.KvmWeightSender(
        mesh_device=device,
        template_weights=new_weights,
        kvm_url=kvm_url,
        pb_path=str(tmp_path / "trainer_weights.pb"),
    )
    sender_box["sender"] = sender

    coord = pd_weight_coordinator.PDWeightCoordinator(
        [
            pd_weight_coordinator.PDPoolMember("p0", "prefill", prefill_url, "prefill-0", backend="tt_metal_prefill"),
            pd_weight_coordinator.PDPoolMember("d0", "decode", decode_url, "decode-0", backend="tt_blaze_decode"),
        ],
        prefill_kv_contract=llama_pd_disagg.llama31_prefill_kv_contract(),
        decode_kv_contract=llama_pd_disagg.llama31_decode_kv_contract(),
    )

    try:
        health = coord.health()
        assert health["prefill_backends"] == ["tt_metal_prefill"]
        assert health["decode_backends"] == ["tt_blaze_decode"]
        assert health["prefill_kv_contract"]["chunk_size_bytes"] == 4352

        # Verify pause_generation waits for an active prefill_chunk() to drain.
        in_chunk = threading.Event()
        release_chunk = threading.Event()

        def _active_chunk() -> None:
            with prefill_rt.chunk_execution_guard():
                in_chunk.set()
                release_chunk.wait(timeout=5.0)

        chunk_th = threading.Thread(target=_active_chunk, daemon=True)
        chunk_th.start()
        assert in_chunk.wait(timeout=5.0)

        pause_done = threading.Event()
        pause_result: Dict[str, Any] = {}

        def _do_pause() -> None:
            pause_result["res"] = coord.pause_generation()
            pause_done.set()

        pause_th = threading.Thread(target=_do_pause, daemon=True)
        pause_th.start()
        _time.sleep(0.05)
        assert not pause_done.is_set()
        release_chunk.set()
        chunk_th.join(timeout=5.0)
        pause_th.join(timeout=5.0)
        assert pause_done.is_set()

        # Stream updated weights from trainer DRAM -> prefill + decode staging DRAM via KVM.
        targets = [(t["kvm_id"], int(t["landing_slot"])) for t in pause_result["res"]["targets"]]
        sender.send_weights_multi(new_weights, targets)

        # Commit v1 atomically, flush KV caches on both pools, and resume.
        commit_res = coord.commit_weights(1)
        assert commit_res["weight_version"] == 1
        coord.flush_cache()
        coord.resume_generation()

        # Live prefill device buffers must match the new weights AND keep the exact same DRAM addresses.
        for key, live_t in live_weights.items():
            assert int(live_t.buffer_address()) == initial_addrs[key]
            got = ttnn.to_torch(live_t)
            assert torch.equal(got, new_hosts[key]), f"mismatch on live prefill weight {key}"
        assert truncated_calls == [(0, 0), (1, 0)]
        assert decode_state == {"version": 1, "flushes": 1}
        assert prefill_rt.active_version == 1
    finally:
        coord.close()
        sender.close()
        prefill_receiver.close()
        decode_receiver.close()
        for t in list(live_weights.values()) + list(new_weights.values()):
            ttnn.deallocate(t)
        for srv, th in ((prefill_srv, prefill_th), (decode_srv, decode_th), (kvm_srv, kvm_th)):
            srv.shutdown()
            srv.server_close()
            th.join(timeout=5.0)
