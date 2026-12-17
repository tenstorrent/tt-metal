# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Host-only unit tests for the TT-D-Gen GRPO integration (zero hardware required).

Runs both inside a full ``tt-metal`` environment (with real ``ttnn``/``ttml`` installed,
monkeypatching device/disaggregation entry points) and on a pure host Python environment
without compiled C++ extensions.
"""

from __future__ import annotations

import contextlib
import io
import json
import math
import re
import sys
import types
import urllib.error
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pytest

_TTML_SRC = Path(__file__).resolve().parents[2] / "sources" / "ttml"
if str(_TTML_SRC) not in sys.path:
    sys.path.insert(0, str(_TTML_SRC))


def _ensure_host_stubs() -> None:
    """Install minimal ``ttnn`` / ``ttml`` package stubs only when C++ extensions are absent."""
    try:
        import ttnn  # noqa: F401
        import ttml  # noqa: F401

        return
    except ImportError:
        pass

    if "ttnn" not in sys.modules:
        ttnn_mod = types.ModuleType("ttnn")
        ttnn_mod.bfloat16 = "BFLOAT16"
        ttnn_mod.float32 = "FLOAT32"
        ttnn_mod.TILE_LAYOUT = "TILE"
        ttnn_mod.ROW_MAJOR_LAYOUT = "ROW_MAJOR"
        ttnn_mod.DRAM_MEMORY_CONFIG = "DRAM"
        ttnn_mod.L1_MEMORY_CONFIG = "L1"
        ttnn_mod.Tensor = object

        class _DataType:
            BFLOAT16 = "BFLOAT16"
            FLOAT32 = "FLOAT32"

        class _Layout:
            TILE = "TILE"

        class _FabricConfig:
            FABRIC_2D = "FABRIC_2D"

        ttnn_mod.DataType = _DataType
        ttnn_mod.Layout = _Layout
        ttnn_mod.FabricConfig = _FabricConfig
        ttnn_mod.experimental = types.SimpleNamespace(disaggregation=types.SimpleNamespace())
        sys.modules["ttnn"] = ttnn_mod

    if "ttml" not in sys.modules:
        ttml_pkg = types.ModuleType("ttml")
        ttml_pkg.__path__ = [str(_TTML_SRC / "ttml")]
        sys.modules["ttml"] = ttml_pkg

        trainers_pkg = types.ModuleType("ttml.trainers")
        trainers_pkg.__path__ = [str(_TTML_SRC / "ttml" / "trainers")]
        sys.modules["ttml.trainers"] = trainers_pkg

        grpo_pkg = types.ModuleType("ttml.trainers.grpo_trainer")
        grpo_pkg.__path__ = [str(_TTML_SRC / "ttml" / "trainers" / "grpo_trainer")]
        sys.modules["ttml.trainers.grpo_trainer"] = grpo_pkg


_ensure_host_stubs()

import ttml.trainers.grpo_trainer.dgen as dgen_pkg  # noqa: E402
from ttml.trainers.grpo_trainer.dgen import kvm_weight_bridge, weight_table  # noqa: E402


# ---------------------------------------------------------------------------
# Fake ttnn + disaggregation test harness (no hardware required)
# ---------------------------------------------------------------------------


@dataclass
class _FakeGrid:
    x: int
    y: int


@dataclass(frozen=True)
class _FakeMeshCoord:
    r: int
    c: int


@dataclass(frozen=True)
class _FakeMeshId:
    value: int

    def __int__(self) -> int:
        return self.value


@dataclass(frozen=True)
class _FakeFabricNodeId:
    mesh_id: Any
    chip_id: int


class _FakeTensor:
    def __init__(
        self,
        shape: Sequence[int],
        *,
        dtype: Any,
        layout: Any,
        memory_config: Any,
        buffer_address: int = 0x10000,
        padded_shape: Optional[Sequence[int]] = None,
        per_chip_tensors: Optional[List["_FakeTensor"]] = None,
    ) -> None:
        self.shape = tuple(int(d) for d in shape)
        self.dtype = dtype
        self.layout = layout
        self._mem_cfg = memory_config
        self._buffer_address = int(buffer_address)
        if padded_shape is not None:
            self.padded_shape = tuple(int(d) for d in padded_shape)
        else:
            p = list(self.shape)
            p[-2] = ((p[-2] + 31) // 32) * 32
            p[-1] = ((p[-1] + 31) // 32) * 32
            self.padded_shape = tuple(p)
        self._per_chip = per_chip_tensors

    def memory_config(self) -> Any:
        return self._mem_cfg

    def buffer_address(self) -> int:
        return self._buffer_address


class _FakeMeshDevice:
    def __init__(self, shape: Tuple[int, int] = (1, 1), num_banks: int = 8, chip_ids: Optional[List[int]] = None):
        self.shape = shape
        self._num_banks = num_banks
        n_chips = shape[0] * shape[1]
        self._chip_ids = chip_ids if chip_ids is not None else list(range(n_chips))

    def dram_grid_size(self) -> _FakeGrid:
        return _FakeGrid(x=self._num_banks, y=1)

    def get_fabric_node_id(self, coord: _FakeMeshCoord) -> _FakeFabricNodeId:
        idx = coord.r * self.shape[1] + coord.c
        return _FakeFabricNodeId(mesh_id=_FakeMeshId(99), chip_id=self._chip_ids[idx])


class _FakeKvChunkAddressTableConfig:
    num_layers: int = 0
    max_sequence_length: int = 0
    num_slots: int = 0
    chunk_n_tokens: int = 0
    chunk_size_bytes: int = 0
    tensor_type: Any = None


class _FakeKvCacheLocation:
    noc_addr: int = 0
    size_bytes: int = 0
    device_group_index: int = 0


class _FakeKvChunkAddressTable:
    def __init__(self, configs: List[_FakeKvChunkAddressTableConfig]) -> None:
        self.configs = list(configs)
        self.node_hosts: Dict[Any, str] = {}
        self.device_groups: List[List[Any]] = []
        self.entries: Dict[Tuple[int, int, int, int], _FakeKvCacheLocation] = {}

    def set_fabric_node_host(self, node: Any, host_name: str) -> None:
        self.node_hosts[node] = host_name

    def add_device_group(self, nodes: List[Any]) -> int:
        idx = len(self.device_groups)
        self.device_groups.append(list(nodes))
        return idx

    def set(
        self,
        *,
        layer: int,
        position: int,
        slot: int,
        location: _FakeKvCacheLocation,
        config_id: int,
    ) -> None:
        self.entries[(config_id, slot, layer, position)] = location


def _make_fake_ttnn(next_addr_start: int = 0x100000, addr_stride: int = 0x40000):
    state = {
        "next_addr_by_dev": {},
        "synced_devices": [],
        "exported_pb": [],
        "copies": [],
    }

    fake = types.SimpleNamespace()
    fake.bfloat16 = "BFLOAT16"
    fake.float32 = "FLOAT32"
    fake.TILE_LAYOUT = "TILE"
    fake.ROW_MAJOR_LAYOUT = "ROW_MAJOR"
    fake.DRAM_MEMORY_CONFIG = "DRAM"
    fake.L1_MEMORY_CONFIG = "L1"
    fake.MeshCoordinate = _FakeMeshCoord
    fake.MeshId = _FakeMeshId
    fake.FabricNodeId = _FakeFabricNodeId

    def _zeros(shape, *, dtype, layout, device, memory_config):
        dev_key = id(device)
        addr = state["next_addr_by_dev"].get(dev_key, next_addr_start)
        state["next_addr_by_dev"][dev_key] = addr + addr_stride
        n_chips = device.shape[0] * device.shape[1]
        per_chip = [
            _FakeTensor(shape, dtype=dtype, layout=layout, memory_config=memory_config, buffer_address=addr)
            for _ in range(n_chips)
        ]
        return _FakeTensor(
            shape,
            dtype=dtype,
            layout=layout,
            memory_config=memory_config,
            buffer_address=addr,
            per_chip_tensors=per_chip,
        )

    def _get_device_tensors(t: _FakeTensor) -> List[_FakeTensor]:
        return list(t._per_chip) if t._per_chip is not None else [t]

    def _synchronize_device(dev: Any) -> None:
        state["synced_devices"].append(dev)

    def _copy(src: Any, dst: Any) -> None:
        state["copies"].append((src, dst))

    disagg = types.SimpleNamespace(
        KvChunkAddressTableConfig=_FakeKvChunkAddressTableConfig,
        KvCacheLocation=_FakeKvCacheLocation,
        KvChunkAddressTable=_FakeKvChunkAddressTable,
        KvChunkTensorType=types.SimpleNamespace(Snapshot="SNAPSHOT"),
        export_to_protobuf_file=lambda table, pb_path: state["exported_pb"].append((table, pb_path)),
    )
    fake.zeros = _zeros
    fake.get_device_tensors = _get_device_tensors
    fake.synchronize_device = _synchronize_device
    fake.copy = _copy
    fake.experimental = types.SimpleNamespace(disaggregation=disagg)
    fake._state = state
    return fake


@pytest.fixture
def expect_error():
    @contextlib.contextmanager
    def _expect(error, message):
        try:
            yield
        except error as exc:
            assert re.search(message, str(exc)), f"expected {message!r} in {str(exc)!r}"
        else:
            pytest.fail(f"expected {error} matching {message!r}, but no exception was raised")

    return _expect


# ---------------------------------------------------------------------------
# Commit 1 tests: weight_table.py
# ---------------------------------------------------------------------------


def test_dgen_exports_weight_table_symbols():
    for sym in (
        "DEFAULT_MAX_CHUNK_BYTES",
        "WeightTableSummary",
        "allocate_weight_pads",
        "build_weight_kv_chunk_table",
        "extract_weight_manifest",
        "validate_weight_tensor",
    ):
        assert hasattr(dgen_pkg, sym)


def test_validate_weight_tensor_checks_contract(monkeypatch, expect_error):
    fake_ttnn = _make_fake_ttnn()
    monkeypatch.setattr(weight_table, "ttnn", fake_ttnn)

    good = _FakeTensor(
        (1, 1, 64, 64),
        dtype=fake_ttnn.bfloat16,
        layout=fake_ttnn.TILE_LAYOUT,
        memory_config=fake_ttnn.DRAM_MEMORY_CONFIG,
    )
    weight_table.validate_weight_tensor("w.good", good)

    bad_dtype = _FakeTensor(
        (1, 1, 64, 64),
        dtype=fake_ttnn.float32,
        layout=fake_ttnn.TILE_LAYOUT,
        memory_config=fake_ttnn.DRAM_MEMORY_CONFIG,
    )
    with expect_error(ValueError, "expected bfloat16"):
        weight_table.validate_weight_tensor("w.dtype", bad_dtype)

    bad_layout = _FakeTensor(
        (1, 1, 64, 64),
        dtype=fake_ttnn.bfloat16,
        layout=fake_ttnn.ROW_MAJOR_LAYOUT,
        memory_config=fake_ttnn.DRAM_MEMORY_CONFIG,
    )
    with expect_error(ValueError, "expected TILE_LAYOUT"):
        weight_table.validate_weight_tensor("w.layout", bad_layout)

    bad_mem = _FakeTensor(
        (1, 1, 64, 64),
        dtype=fake_ttnn.bfloat16,
        layout=fake_ttnn.TILE_LAYOUT,
        memory_config=fake_ttnn.L1_MEMORY_CONFIG,
    )
    with expect_error(ValueError, "expected DRAM_MEMORY_CONFIG"):
        weight_table.validate_weight_tensor("w.mem", bad_mem)


def test_extract_weight_manifest_is_sorted_and_serializable(monkeypatch):
    fake_ttnn = _make_fake_ttnn()
    monkeypatch.setattr(weight_table, "ttnn", fake_ttnn)

    weights = {
        "model.layers.1.mlp.down_proj.weight": _FakeTensor(
            (1, 1, 64, 128),
            dtype=fake_ttnn.bfloat16,
            layout=fake_ttnn.TILE_LAYOUT,
            memory_config=fake_ttnn.DRAM_MEMORY_CONFIG,
        ),
        "model.embed_tokens.weight": _FakeTensor(
            (1, 1, 256, 64),
            dtype=fake_ttnn.bfloat16,
            layout=fake_ttnn.TILE_LAYOUT,
            memory_config=fake_ttnn.DRAM_MEMORY_CONFIG,
        ),
    }
    manifest = weight_table.extract_weight_manifest(weights)
    assert manifest == [
        {"key": "model.embed_tokens.weight", "shape": [1, 1, 256, 64]},
        {"key": "model.layers.1.mlp.down_proj.weight", "shape": [1, 1, 64, 128]},
    ]


def test_tensor_bank_chunks_coalescing_and_256kib_cap():
    # 1220 tiles across 8 DRAM banks:
    #   banks 0..3 -> 153 tiles = 313,344 bytes = 256 KiB (1) + 32 KiB (1) + 4 KiB (4) + 2 KiB (1)
    #   banks 4..7 -> 152 tiles = 311,296 bytes = 256 KiB (1) + 32 KiB (1) + 4 KiB (4)
    # 1220 tiles = 20 * 61 tiles -> padded shape (1, 1, 640, 1952)
    base_addr = 0x200000
    t = _FakeTensor(
        (1, 1, 640, 1952),
        dtype="BFLOAT16",
        layout="TILE",
        memory_config="DRAM",
        buffer_address=base_addr,
    )
    tiers = weight_table._resolve_chunk_tiers(weight_table.DEFAULT_MAX_CHUNK_BYTES)
    by_tier = weight_table._tensor_bank_chunks(t, num_banks=8, tier_sizes=tiers)

    assert all(tb <= 256 * 1024 for tb in by_tier)
    assert len(by_tier[256 * 1024]) == 8
    assert len(by_tier[32 * 1024]) == 8
    assert len(by_tier[4 * 1024]) == 32
    assert len(by_tier[2 * 1024]) == 4

    total_bytes = sum(tb * len(chunks) for tb, chunks in by_tier.items())
    expected_bytes = (640 // 32) * (1952 // 32) * weight_table.BF16_TILE_BYTES
    assert total_bytes == expected_bytes

    # Verify bank 0 runs are strictly contiguous starting at base_addr.
    bank0_runs = sorted((off, tb) for tb, chunks in by_tier.items() for b, off in chunks if b == 0)
    cursor = base_addr
    for off, tb in bank0_runs:
        assert off == cursor
        cursor += tb
    assert cursor == base_addr + 153 * weight_table.BF16_TILE_BYTES


def test_build_weight_kv_chunk_table_noc_addr_encoding_and_slot_indexing(monkeypatch, tmp_path):
    fake_ttnn = _make_fake_ttnn(next_addr_start=0x100000, addr_stride=0x80000)
    monkeypatch.setattr(weight_table, "ttnn", fake_ttnn)

    manifest = [
        {"key": "a.weight", "shape": [1, 1, 512, 1024]},  # 512 tiles = 1 MiB across 8 banks (128 KiB/bank)
        {"key": "b.weight", "shape": [1, 1, 32, 96]},  # 3 tiles = 6 KiB on banks 0, 1, 2
    ]
    submeshes = [_FakeMeshDevice(shape=(1, 1), num_banks=8, chip_ids=[3])]
    slots = weight_table.allocate_weight_pads(manifest, submeshes, num_slots=2)
    assert len(slots) == 2
    assert len(fake_ttnn._state["synced_devices"]) == 1

    pb_path = str(tmp_path / "weights.pb")
    table, summary = weight_table.build_weight_kv_chunk_table(
        slots,
        devices=submeshes,
        host_name="decode-0",
        mesh_id_override=1,
        max_chunk_bytes=256 * 1024,
        pb_path=pb_path,
    )

    assert summary.num_tensors == 2
    assert summary.num_slots == 2
    assert summary.num_dram_banks == 8
    assert summary.keys == ("a.weight", "b.weight")
    assert summary.total_bytes == (512 + 3) * weight_table.BF16_TILE_BYTES
    assert fake_ttnn._state["exported_pb"] == [(table, pb_path)]

    # Verify mesh_id_override was applied to FabricNodeId and registered with host_name.
    assert len(table.device_groups) == 1
    node = table.device_groups[0][0]
    assert int(node.mesh_id) == 1
    assert node.chip_id == 3
    assert table.node_hosts[node] == "decode-0"

    # Every config uses Snapshot tensor type and uniform chunk_size_bytes <= 256 KiB.
    for cfg in table.configs:
        assert cfg.tensor_type == "SNAPSHOT"
        assert cfg.num_layers == 1
        assert cfg.num_slots == 2
        assert cfg.chunk_size_bytes <= 256 * 1024

    # Verify noc_addr = (bank << 32) | offset encoding and distinct slot 0 vs slot 1 addresses.
    slot0_a_addr = slots[0]["a.weight"][0].buffer_address()
    slot1_a_addr = slots[1]["a.weight"][0].buffer_address()
    assert slot0_a_addr != slot1_a_addr

    # For a.weight: 128 KiB per bank -> 4 * 32 KiB chunks per bank (32 chunks in the 32 KiB tier).
    cfg_32k_id = next(i for i, c in enumerate(table.configs) if c.chunk_size_bytes == 32 * 1024)
    for bank in range(8):
        for chunk_i in range(4):
            pos = bank * 4 + chunk_i
            loc0 = table.entries[(cfg_32k_id, 0, 0, pos)]
            loc1 = table.entries[(cfg_32k_id, 1, 0, pos)]
            assert loc0.noc_addr == (bank << 32) | ((slot0_a_addr + chunk_i * 32 * 1024) & 0xFFFFFFFF)
            assert loc1.noc_addr == (bank << 32) | ((slot1_a_addr + chunk_i * 32 * 1024) & 0xFFFFFFFF)
            assert loc0.size_bytes == 32 * 1024
            assert loc1.size_bytes == 32 * 1024
            assert loc0.device_group_index == 0

    # For b.weight: 3 tiles -> 3 chunks of 2 KiB on banks 0, 1, 2.
    cfg_2k_id = next(i for i, c in enumerate(table.configs) if c.chunk_size_bytes == 2 * 1024)
    slot0_b_addr = slots[0]["b.weight"][0].buffer_address()
    for bank in range(3):
        loc = table.entries[(cfg_2k_id, 0, 0, bank)]
        assert loc.noc_addr == (bank << 32) | (slot0_b_addr & 0xFFFFFFFF)
        assert loc.size_bytes == 2 * 1024


def test_build_weight_kv_chunk_table_rejects_bad_inputs(monkeypatch, expect_error):
    fake_ttnn = _make_fake_ttnn()
    monkeypatch.setattr(weight_table, "ttnn", fake_ttnn)
    dev = _FakeMeshDevice(shape=(1, 2), num_banks=8)

    # Misaligned buffer addresses across chips in the same replicated group must fail.
    bad_tensor = _FakeTensor(
        (1, 1, 32, 32),
        dtype=fake_ttnn.bfloat16,
        layout=fake_ttnn.TILE_LAYOUT,
        memory_config=fake_ttnn.DRAM_MEMORY_CONFIG,
        per_chip_tensors=[
            _FakeTensor((1, 1, 32, 32), dtype="BFLOAT16", layout="TILE", memory_config="DRAM", buffer_address=0x10000),
            _FakeTensor((1, 1, 32, 32), dtype="BFLOAT16", layout="TILE", memory_config="DRAM", buffer_address=0x20000),
        ],
    )
    with expect_error(RuntimeError, "replicated DRAM pads must align"):
        weight_table.build_weight_kv_chunk_table([{"w": bad_tensor}], devices=dev, host_name="prefill-0")

    # Non-tile-multiple max_chunk_bytes must fail.
    with expect_error(ValueError, "positive multiple of 2048"):
        weight_table.build_weight_kv_chunk_table(
            [{"w": bad_tensor}], devices=dev, host_name="prefill-0", max_chunk_bytes=1000
        )

    # Mismatched keys across slots must fail.
    t_ok = fake_ttnn.zeros(
        (1, 1, 32, 32),
        dtype=fake_ttnn.bfloat16,
        layout=fake_ttnn.TILE_LAYOUT,
        device=dev,
        memory_config=fake_ttnn.DRAM_MEMORY_CONFIG,
    )
    with expect_error(ValueError, "slot 1 keys differ"):
        weight_table.build_weight_kv_chunk_table([{"w0": t_ok}, {"w1": t_ok}], devices=dev, host_name="prefill-0")


# ---------------------------------------------------------------------------
# Commit 2 tests: kvm_weight_bridge.py
# ---------------------------------------------------------------------------


class _FakeHttpResponse:
    def __init__(self, status: int, body: str) -> None:
        self.status = status
        self._body = body.encode("utf-8")

    def read(self) -> bytes:
        return self._body

    def __enter__(self) -> "_FakeHttpResponse":
        return self

    def __exit__(self, *args: Any) -> None:
        return None


def test_dgen_exports_kvm_bridge_symbols():
    for sym in ("KvmWeightReceiver", "KvmWeightSender", "WeightTransferStats"):
        assert hasattr(dgen_pkg, sym)


def test_wait_for_kvm_ready_retries_and_parses_health(monkeypatch, expect_error):
    attempts = {"n": 0}

    def _fake_urlopen(url, timeout=None):
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise ConnectionRefusedError("starting")
        if attempts["n"] == 2:
            return _FakeHttpResponse(503, "not ready")
        return _FakeHttpResponse(200, json.dumps({"status": "healthy", "peers": 1}))

    monkeypatch.setattr(kvm_weight_bridge.urllib.request, "urlopen", _fake_urlopen)
    res = kvm_weight_bridge.wait_for_kvm_ready("http://127.0.0.1:8080/", timeout_s=5.0, poll_interval_s=0.001)
    assert res == {"status": "healthy", "peers": 1}
    assert attempts["n"] == 3

    monkeypatch.setattr(
        kvm_weight_bridge.urllib.request,
        "urlopen",
        lambda url, timeout=None: (_ for _ in ()).throw(ConnectionRefusedError("down")),
    )
    with expect_error(TimeoutError, "did not become healthy"):
        kvm_weight_bridge.wait_for_kvm_ready("http://127.0.0.1:8080", timeout_s=0.01, poll_interval_s=0.002)


def test_kvm_weight_sender_migrate_request_and_stats(monkeypatch, tmp_path):
    fake_ttnn = _make_fake_ttnn()
    monkeypatch.setattr(weight_table, "ttnn", fake_ttnn)
    monkeypatch.setattr(kvm_weight_bridge, "ttnn", fake_ttnn)

    mesh = _FakeMeshDevice(shape=(1, 1), num_banks=8, chip_ids=[0])
    template_weights = {
        "layer0.w": _FakeTensor(
            (1, 1, 64, 128),
            dtype=fake_ttnn.bfloat16,
            layout=fake_ttnn.TILE_LAYOUT,
            memory_config=fake_ttnn.DRAM_MEMORY_CONFIG,
        ),
        "layer1.w": _FakeTensor(
            (1, 1, 32, 64),
            dtype=fake_ttnn.bfloat16,
            layout=fake_ttnn.TILE_LAYOUT,
            memory_config=fake_ttnn.DRAM_MEMORY_CONFIG,
        ),
    }

    pb_path = str(tmp_path / "train_weights.pb")
    sender = kvm_weight_bridge.KvmWeightSender(
        mesh_device=mesh,
        template_weights=template_weights,
        kvm_url="http://127.0.0.1:8080/",
        host_name="prefill-0",
        receiver_kvm_id="decode-0",
        mesh_id_override=0,
        pb_path=pb_path,
    )
    assert sender.summary.num_tensors == 2
    assert sender.summary.total_bytes == (8 + 2) * weight_table.BF16_TILE_BYTES

    captured: List[Dict[str, Any]] = []

    def _fake_urlopen(req, timeout=None):
        captured.append(
            {
                "url": req.full_url,
                "method": req.get_method(),
                "timeout": timeout,
                "payload": json.loads(req.data.decode("utf-8")),
            }
        )
        return _FakeHttpResponse(200, json.dumps({"status": "SUCCESSFUL", "duration_ms": 1.25}))

    monkeypatch.setattr(kvm_weight_bridge.urllib.request, "urlopen", _fake_urlopen)

    stats = sender.send_weights(template_weights, dst_slot=1, report_timings=True)
    assert isinstance(stats, kvm_weight_bridge.WeightTransferStats)
    assert stats.dst_slot == 1
    assert stats.total_bytes == sender.summary.total_bytes
    assert stats.num_chunks == sender.summary.num_chunks
    assert stats.pad_copy_s >= 0.0
    assert stats.migrate_rpc_s >= 0.0
    assert stats.total_s >= 0.0
    assert stats.wire_gbps > 0.0
    assert stats.effective_gbps > 0.0
    assert stats.kvm_response == {"status": "SUCCESSFUL", "duration_ms": 1.25}

    # On-device pad copy happened for every sorted weight key followed by synchronize_device.
    assert len(fake_ttnn._state["copies"]) == 2
    assert fake_ttnn._state["copies"][0] == (template_weights["layer0.w"], sender.send_pads["layer0.w"])
    assert fake_ttnn._state["copies"][1] == (template_weights["layer1.w"], sender.send_pads["layer1.w"])
    assert fake_ttnn._state["synced_devices"][-1] is mesh

    # Exact POST /migrate request format for unmodified kv_manager Snapshot expansion.
    assert len(captured) == 1
    req_info = captured[0]
    assert req_info["url"] == "http://127.0.0.1:8080/migrate"
    assert req_info["method"] == "POST"
    payload = req_info["payload"]
    assert payload["v"] == 1
    assert payload["src_slot"] == 0
    assert payload["dst_slot"] == 1
    assert payload["layer_begin"] == 0 and payload["layer_end"] == 1
    assert payload["src_position_begin"] == 0 and payload["src_position_end"] == 1
    assert payload["dst_position_begin"] == 0 and payload["dst_position_end"] == 1
    assert payload["receiver"] == "decode-0"
    assert payload["report_timings"] is True
    assert payload["migration_id"] == stats.migration_id


def test_kvm_weight_sender_raises_on_migration_error(monkeypatch, tmp_path, expect_error):
    fake_ttnn = _make_fake_ttnn()
    monkeypatch.setattr(weight_table, "ttnn", fake_ttnn)
    monkeypatch.setattr(kvm_weight_bridge, "ttnn", fake_ttnn)

    mesh = _FakeMeshDevice()
    w = {
        "w": _FakeTensor(
            (1, 1, 32, 32),
            dtype=fake_ttnn.bfloat16,
            layout=fake_ttnn.TILE_LAYOUT,
            memory_config=fake_ttnn.DRAM_MEMORY_CONFIG,
        )
    }
    sender = kvm_weight_bridge.KvmWeightSender(
        mesh_device=mesh,
        template_weights=w,
        kvm_url="http://127.0.0.1:8080",
        pb_path=str(tmp_path / "train.pb"),
    )

    monkeypatch.setattr(
        kvm_weight_bridge.urllib.request,
        "urlopen",
        lambda req, timeout=None: _FakeHttpResponse(200, json.dumps({"status": "FAILED", "reason": "peer down"})),
    )
    with expect_error(RuntimeError, "kv_manager migration failed"):
        sender.send_weights(w, dst_slot=0)

    def _raise_http_err(req, timeout=None):
        raise urllib.error.HTTPError(req.full_url, 500, "Internal Server Error", hdrs=None, fp=io.BytesIO(b"boom"))

    monkeypatch.setattr(kvm_weight_bridge.urllib.request, "urlopen", _raise_http_err)
    with expect_error(RuntimeError, "HTTP 500: boom"):
        sender.send_weights(w, dst_slot=1)


def test_kvm_weight_receiver_ping_pong_slot_alternation(monkeypatch, tmp_path, expect_error):
    fake_ttnn = _make_fake_ttnn()
    monkeypatch.setattr(weight_table, "ttnn", fake_ttnn)
    monkeypatch.setattr(kvm_weight_bridge, "ttnn", fake_ttnn)

    submeshes = [_FakeMeshDevice(chip_ids=[1]), _FakeMeshDevice(chip_ids=[2])]
    manifest = [{"key": "model.w", "shape": [1, 1, 32, 64]}]

    with expect_error(ValueError, "requires num_slots >= 2"):
        kvm_weight_bridge.KvmWeightReceiver(
            submeshes=submeshes, manifest=manifest, pb_path=str(tmp_path / "bad.pb"), num_slots=1
        )

    receiver = kvm_weight_bridge.KvmWeightReceiver(
        submeshes=submeshes,
        manifest=manifest,
        host_name="decode-0",
        mesh_id_override=1,
        pb_path=str(tmp_path / "rollout.pb"),
        num_slots=2,
    )

    class _FakeSampler:
        def __init__(self) -> None:
            self.calls: List[Tuple[Any, int]] = []

        def update_weights(self, per_submesh: Any, version: int) -> None:
            self.calls.append((per_submesh, version))

    sampler = _FakeSampler()

    # Initial active_slot == 0 -> next_landing_slot() alternates 1 -> 0 -> 1 across commits.
    assert receiver.active_slot == 0
    assert receiver.next_landing_slot() == 1

    dt1 = receiver.commit_slot(1, sampler=sampler, version=0)
    assert dt1 >= 0.0
    assert receiver.active_slot == 1
    assert receiver.next_landing_slot() == 0

    dt2 = receiver.commit_slot(0, sampler=sampler, version=1)
    assert dt2 >= 0.0
    assert receiver.active_slot == 0
    assert receiver.next_landing_slot() == 1

    dt3 = receiver.commit_slot(1, sampler=sampler, version=2)
    assert dt3 >= 0.0
    assert receiver.active_slot == 1
    assert receiver.next_landing_slot() == 0

    assert [v for _, v in sampler.calls] == [0, 1, 2]
    assert sampler.calls[0][0] == [
        {"model.w": receiver.slot_pads[1]["model.w"][0]},
        {"model.w": receiver.slot_pads[1]["model.w"][1]},
    ]
    assert sampler.calls[1][0] == [
        {"model.w": receiver.slot_pads[0]["model.w"][0]},
        {"model.w": receiver.slot_pads[0]["model.w"][1]},
    ]
