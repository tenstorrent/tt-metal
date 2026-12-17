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
import socket
import struct
import sys
import tempfile
import threading
import types
import urllib.error
import urllib.request
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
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
        ttnn_mod.distributed_context_is_initialized = lambda: False
        ttnn_mod.distributed_context_get_size = lambda: 1
        ttnn_mod.distributed_context_get_rank = lambda: 0
        ttnn_mod.init_distributed_context = lambda: None
        ttnn_mod.set_fabric_config = lambda cfg: None
        sys.modules["ttnn"] = ttnn_mod

    if "torch" not in sys.modules:
        torch_mod = types.ModuleType("torch")
        torch_mod.Tensor = object
        sys.modules["torch"] = torch_mod

    if "ttml" not in sys.modules:
        ttml_pkg = types.ModuleType("ttml")
        ttml_pkg.__path__ = [str(_TTML_SRC / "ttml")]
        ttml_pkg.core = types.SimpleNamespace(
            validate_precision_config=lambda cfg: None,
            apply_precision_config=lambda cfg, params: None,
        )
        ttml_pkg.autograd = types.SimpleNamespace(Tensor=object)
        ttml_pkg.modules = types.SimpleNamespace(
            RunMode=types.SimpleNamespace(TRAIN="TRAIN", EVAL="EVAL"),
            AbstractModuleBase=object,
        )
        ttml_pkg.checkpointing = types.SimpleNamespace(load_checkpoint=lambda *a, **kw: None)
        ttml_pkg.fsdp = types.SimpleNamespace(_compile_replicate_patterns=lambda *a, **kw: ())
        sys.modules["ttml"] = ttml_pkg
        sys.modules["ttml.autograd"] = ttml_pkg.autograd
        sys.modules["ttml.modules"] = ttml_pkg.modules
        sys.modules["ttml.checkpointing"] = ttml_pkg.checkpointing
        sys.modules["ttml.fsdp"] = ttml_pkg.fsdp

        models_pkg = types.ModuleType("ttml.models")
        models_pkg.RunnerType = object
        models_pkg.WeightTyingType = object
        sys.modules["ttml.models"] = models_pkg

        llama_mod = types.ModuleType("ttml.models.llama")
        llama_mod.Llama = object
        llama_mod.LlamaConfig = object
        llama_mod.compute_swiglu_intermediate_size = lambda *a, **kw: 0
        llama_mod.load_from_safetensors = lambda *a, **kw: None
        sys.modules["ttml.models.llama"] = llama_mod

        qwen3_pkg = types.ModuleType("ttml.models.qwen3")
        qwen3_pkg.Qwen3 = object
        qwen3_pkg.create_qwen3_config_from_hf = lambda *a, **kw: None
        sys.modules["ttml.models.qwen3"] = qwen3_pkg

        qwen3_w = types.ModuleType("ttml.models.qwen3.weights")
        qwen3_w.load_weights_from_hf = lambda *a, **kw: None
        sys.modules["ttml.models.qwen3.weights"] = qwen3_w

        trainers_pkg = types.ModuleType("ttml.trainers")
        trainers_pkg.__path__ = [str(_TTML_SRC / "ttml" / "trainers")]
        sys.modules["ttml.trainers"] = trainers_pkg

        grpo_pkg = types.ModuleType("ttml.trainers.grpo_trainer")
        grpo_pkg.__path__ = [str(_TTML_SRC / "ttml" / "trainers" / "grpo_trainer")]
        sys.modules["ttml.trainers.grpo_trainer"] = grpo_pkg

        remote_pkg = types.ModuleType("ttml.trainers.grpo_trainer.remote_rollout")
        remote_pkg.__path__ = [str(_TTML_SRC / "ttml" / "trainers" / "grpo_trainer" / "remote_rollout")]
        sys.modules["ttml.trainers.grpo_trainer.remote_rollout"] = remote_pkg

        wb_mod = types.ModuleType("ttml.trainers.grpo_trainer.remote_rollout.weight_bridge")
        wb_mod.TTML_RANK = 0
        wb_mod.TTT_RANK = 1
        sys.modules["ttml.trainers.grpo_trainer.remote_rollout.weight_bridge"] = wb_mod

        presets_mod = types.ModuleType("ttml.trainers.grpo_trainer.remote_rollout.ttt_presets")
        presets_mod.bf16_attn_bfp8_mlp_optimizations = lambda *a, **kw: None
        presets_mod.stop_and_pad = lambda model_source: ([128001, 128009], 128001)
        sys.modules["ttml.trainers.grpo_trainer.remote_rollout.ttt_presets"] = presets_mod

        sampler_mod = types.ModuleType("ttml.trainers.grpo_trainer.remote_rollout.ttt_rollout_sampler")
        sampler_mod.TTTRolloutSampler = object
        sys.modules["ttml.trainers.grpo_trainer.remote_rollout.ttt_rollout_sampler"] = sampler_mod


_ensure_host_stubs()

import ttml.trainers.grpo_trainer.dgen as dgen_pkg  # noqa: E402
from ttml.trainers.grpo_trainer.dgen import (  # noqa: E402
    agent_harness,
    agent_orchestrator,
    dgen_async_rollout_batch_source,
    dgen_rollout_batch_source,
    frontend_client,
    kvm_weight_bridge,
    pd_weight_coordinator,
    ttt_dgen_worker,
    weight_table,
)
from ttml.trainers.grpo_trainer import distributed, grpo_trainer, rollout_batch_source  # noqa: E402
from ttml.trainers.grpo_trainer.grpo_trainer import (  # noqa: E402
    ROLLOUT_BACKENDS,
    DGenRolloutConfig,
    GRPOConfig,
    RolloutBatch,
    get_grpo_config,
)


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


# ---------------------------------------------------------------------------
# Commit 3 tests: dgen_rollout_batch_source.py + ttt_dgen_worker.py
# ---------------------------------------------------------------------------


def _make_mock_ttt_runtime(monkeypatch, tmp_path):
    """Build a real ``TTTDGenRuntime`` backed by fake in-memory sampler & receiver."""
    fake_ttnn = _make_fake_ttnn()
    monkeypatch.setattr(weight_table, "ttnn", fake_ttnn)
    monkeypatch.setattr(kvm_weight_bridge, "ttnn", fake_ttnn)
    monkeypatch.setattr(ttt_dgen_worker, "stop_and_pad", lambda _src: ([99], 0))

    batch_sizes: List[int] = []

    class _FakeTTTSampler:
        def __init__(self, **kwargs: Any) -> None:
            self.submeshes = [_FakeMeshDevice(chip_ids=[1])]
            self.weight_version = 0
            self.max_completion_length = int(kwargs["max_completion_length"])
            self.closed = False

        def generate(self, prompts: List[List[int]]) -> RolloutBatch:
            batch_sizes.append(len(prompts))
            comps = [[(p[0] + 10 + i) for i in range(4)] for p in prompts]
            lps = np.zeros((len(prompts), self.max_completion_length), dtype=np.float32)
            for r, c in enumerate(comps):
                for i in range(len(c)):
                    lps[r, i] = -0.25 * (i + 1) - 0.01 * self.weight_version
            return RolloutBatch(
                prompts=[list(p) for p in prompts],
                completions=comps,
                logprobs=lps,
                weight_version=self.weight_version,
            )

        def update_weights(self, per_submesh: Any, version: int) -> None:
            self.weight_version = int(version)

        def close(self) -> None:
            self.closed = True

    monkeypatch.setattr(ttt_dgen_worker, "TTTRolloutSampler", _FakeTTTSampler)

    runtime = ttt_dgen_worker.TTTDGenRuntime(
        mesh_device=_FakeMeshDevice(chip_ids=[1]),
        model_source="fake/model",
        manifest=[{"key": "model.w", "shape": [1, 1, 32, 32]}],
        max_batch_size=8,
        max_seq_len=64,
        max_completion_length=8,
        pb_path=str(tmp_path / "worker.pb"),
        coalesce_ms=20.0,
    )
    return runtime, batch_sizes


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        assert chunk, "unexpected EOF on IPC socket"
        buf.extend(chunk)
    return bytes(buf)


def test_ttt_dgen_worker_http_generate_and_control_endpoints(monkeypatch, tmp_path):
    runtime, _ = _make_mock_ttt_runtime(monkeypatch, tmp_path)
    server = ThreadingHTTPServer(("127.0.0.1", 0), ttt_dgen_worker._make_handler(runtime))
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"
    try:
        # GET /health
        dgen_rollout_batch_source.wait_for_worker_ready(base, timeout_s=5.0)
        with urllib.request.urlopen(f"{base}/health", timeout=5.0) as resp:
            health = json.loads(resp.read().decode("utf-8"))
        assert health == {"status": "ok", "weight_version": 0, "active_slot": 0}

        # POST /generate with return_logprob=True and max_new_tokens=3 truncation
        gen_resp = dgen_rollout_batch_source._http_json(
            f"{base}/generate",
            {
                "input_ids": [5, 6],
                "sampling_params": {"max_new_tokens": 3, "temperature": 1.0},
                "return_logprob": True,
                "stream": False,
            },
        )
        assert gen_resp["output_ids"] == [15, 16, 17]
        meta = gen_resp["meta_info"]
        assert meta["weight_version"] == 0
        assert meta["prompt_tokens"] == 2
        assert meta["completion_tokens"] == 3
        assert len(meta["output_token_logprobs"]) == 3
        assert [pair[1] for pair in meta["output_token_logprobs"]] == [15, 16, 17]
        assert np.allclose([pair[0] for pair in meta["output_token_logprobs"]], [-0.25, -0.5, -0.75])

        # Control endpoints: pause -> commit -> flush -> resume
        pause_resp = dgen_rollout_batch_source._http_json(f"{base}/pause_generation", {})
        assert pause_resp["landing_slot"] == 1
        commit_resp = dgen_rollout_batch_source._http_json(f"{base}/commit_weights", {"slot": 1, "weight_version": 7})
        assert commit_resp["weight_version"] == 7
        assert dgen_rollout_batch_source._http_json(f"{base}/flush_cache", {})["status"] == "ok"
        assert dgen_rollout_batch_source._http_json(f"{base}/resume_generation", {})["status"] == "ok"

        # Subsequent /generate carries updated weight_version=7
        gen_resp2 = dgen_rollout_batch_source._http_json(
            f"{base}/generate",
            {"input_ids": [2], "sampling_params": {"max_new_tokens": 4}, "return_logprob": True},
        )
        assert gen_resp2["meta_info"]["weight_version"] == 7
    finally:
        server.shutdown()
        server.server_close()
        runtime.close()


def test_ttt_dgen_worker_unix_ipc_roundtrip(monkeypatch, tmp_path):
    runtime, _ = _make_mock_ttt_runtime(monkeypatch, tmp_path)
    with tempfile.TemporaryDirectory(prefix="dgen_ipc_", dir="/tmp") as sock_dir:
        sock_path = str(Path(sock_dir) / "ipc.sock")
        ttt_dgen_worker._start_ipc_server(runtime, sock_path)
        try:
            client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            client.settimeout(5.0)
            client.connect(sock_path)
            try:
                reqs = [
                    {"request_id": 101, "input_ids": [1, 2], "max_new_tokens": 3},
                    {"request_id": 102, "input_ids": [4, 5], "max_new_tokens": 4},
                ]
                for r in reqs:
                    payload = json.dumps(r).encode("utf-8")
                    client.sendall(struct.pack("<I", len(payload)) + payload)

                responses: Dict[int, Dict[str, Any]] = {}
                for _ in reqs:
                    (resp_len,) = struct.unpack("<I", _recv_exact(client, 4))
                    msg = json.loads(_recv_exact(client, resp_len).decode("utf-8"))
                    responses[int(msg["request_id"])] = msg

                assert responses[101]["output_ids"] == [11, 12, 13]
                assert len(responses[101]["logprobs"]) == 3
                assert np.allclose(responses[101]["logprobs"], [-0.25, -0.5, -0.75])
                assert responses[101]["weight_version"] == 0

                assert responses[102]["output_ids"] == [14, 15, 16, 17]
                assert len(responses[102]["logprobs"]) == 4
                assert responses[102]["weight_version"] == 0
            finally:
                client.close()
        finally:
            runtime.close()


def test_dgen_rollout_batch_source_generate_and_score(monkeypatch, tmp_path):
    runtime, _ = _make_mock_ttt_runtime(monkeypatch, tmp_path)
    server = ThreadingHTTPServer(("127.0.0.1", 0), ttt_dgen_worker._make_handler(runtime))
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{port}"

    class _FakeTokenizer:
        def decode(self, ids: List[int], skip_special_tokens: bool = False) -> str:
            return ",".join(str(i) for i in ids)

    try:
        src = dgen_rollout_batch_source.DGenRolloutBatchSource(
            worker_url=base,
            weight_sender=types.SimpleNamespace(),
            prompts=[[1, 2], [3, 4]],
            extra_columns={"target": ["a", "b"]},
            batch_prompts=2,
            tokenizer=_FakeTokenizer(),
            reward_funcs=[lambda completions, target: [float(len(c)) for c in completions]],
            num_generations=2,
            max_completion_length=6,
            temperature=0.8,
        )
        batches = list(src)
        assert len(batches) == 1
        scored = batches[0]
        assert scored.rollout.weight_version == 0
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
        server.shutdown()
        server.server_close()
        runtime.close()


def test_dgen_rollout_batch_source_five_step_weight_sync_order(monkeypatch):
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
                else:
                    resp = {"status": "ok"}
                raw = json.dumps(resp).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        return srv, f"http://127.0.0.1:{srv.server_address[1]}"

    worker_srv, worker_url = _make_recording_server("worker")
    control_srv, control_url = _make_recording_server("control")

    class _RecordingSender:
        def send_weights(self, weights: Any, *, dst_slot: int) -> kvm_weight_bridge.WeightTransferStats:
            events.append(("kvm:/migrate", {"dst_slot": dst_slot, "keys": sorted(weights.keys())}))
            return kvm_weight_bridge.WeightTransferStats(
                migration_id=42,
                dst_slot=dst_slot,
                total_bytes=4096,
                num_chunks=2,
                pad_copy_s=0.001,
                migrate_rpc_s=0.002,
                total_s=0.003,
                wire_gbps=2.0,
                effective_gbps=1.3,
                kvm_response={"status": "SUCCESSFUL"},
            )

    monkeypatch.setattr(dgen_rollout_batch_source, "weights_ref_hf_dict", lambda _m: {"w0": "T0"})

    try:
        src = dgen_rollout_batch_source.DGenRolloutBatchSource(
            worker_url=worker_url,
            control_url=control_url,
            weight_sender=_RecordingSender(),
            prompts=[[1]],
            extra_columns={},
            batch_prompts=1,
            tokenizer=None,
            reward_funcs=[],
            num_generations=1,
            max_completion_length=4,
            weight_sync_every=2,
        )

        # Initial push (before training): weight_version=0, dst_slot=1
        dt0 = src.update_weights(model=object(), step=0)
        assert dt0 > 0.0
        assert [e[0] for e in events] == [
            "control:/pause_generation",
            "kvm:/migrate",
            "control:/commit_weights",
            "worker:/flush_cache",
            "control:/resume_generation",
        ]
        assert events[1][1] == {"dst_slot": 1, "keys": ["w0"]}
        assert events[2][1] == {"slot": 1, "weight_version": 0}

        # Step 1 skipped because weight_sync_every == 2
        events.clear()
        assert src.update_weights(model=object(), step=1) == 0.0
        assert events == []

        # Step 2 pushes weight_version=1 into ping-pong slot 0
        dt2 = src.update_weights(model=object(), step=2)
        assert dt2 > 0.0
        assert [e[0] for e in events] == [
            "control:/pause_generation",
            "kvm:/migrate",
            "control:/commit_weights",
            "worker:/flush_cache",
            "control:/resume_generation",
        ]
        assert events[1][1] == {"dst_slot": 0, "keys": ["w0"]}
        assert events[2][1] == {"slot": 0, "weight_version": 1}
        assert len(src.sync_history) == 2
        assert [(s.version, s.dst_slot) for s in src.sync_history] == [(0, 1), (1, 0)]
    finally:
        worker_srv.shutdown()
        worker_srv.server_close()
        control_srv.shutdown()
        control_srv.server_close()


# ---------------------------------------------------------------------------
# Commit 4 tests: grpo_trainer.py, distributed.py, rollout_batch_source.py
# ---------------------------------------------------------------------------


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


def test_rollout_backends_registry_dgen_sync_is_zero_mpi():
    assert "dgen_sync" in ROLLOUT_BACKENDS
    backend = ROLLOUT_BACKENDS["dgen_sync"]
    assert backend.sampler == "dgen"
    assert backend.in_process is False
    assert backend.weight_push_before_training is True
    assert backend.uses_mpi is False

    assert ROLLOUT_BACKENDS["ttml_in_process_sync"].uses_mpi is False
    assert ROLLOUT_BACKENDS["ttt_remote_sync"].uses_mpi is True
    assert ROLLOUT_BACKENDS["ttt_remote_async"].uses_mpi is True


def test_get_grpo_config_parses_dgen_rollout_config_and_validates(expect_error):
    yaml_cfg = {
        "training_config": {"grpo_config": dict(_BASE_GRPO_YAML_FIELDS)},
        "dgen_rollout_config": {
            "worker_url": "http://127.0.0.1:30000",
            "control_url": "http://127.0.0.1:30001",
            "sender_kvm_url": "http://127.0.0.1:8080",
            "train_pb_path": "/tmp/train_weights.pb",
            "manifest_path": "/tmp/manifest.json",
            "receiver_kvm_id": "decode-0",
            "top_k": 16,
            "top_p": 0.95,
        },
    }
    cfg = get_grpo_config(yaml_cfg, output_dir="/tmp/grpo_out")
    assert isinstance(cfg, GRPOConfig)
    assert cfg.rollout_backend == "dgen_sync"
    assert cfg.backend.uses_mpi is False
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
    assert cfg.dgen_rollout.top_k == 16
    assert cfg.dgen_rollout.top_p == 0.95

    with expect_error(ValueError, "needs a top-level 'dgen_rollout_config' section"):
        get_grpo_config({"training_config": {"grpo_config": dict(_BASE_GRPO_YAML_FIELDS)}})


def test_distributed_dgen_sync_skips_mpi_and_is_not_rollout_rank(monkeypatch, expect_error):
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

    init_called = []
    fabric_called = []
    monkeypatch.setattr(distributed.ttnn, "distributed_context_is_initialized", lambda: False)
    monkeypatch.setattr(distributed.ttnn, "init_distributed_context", lambda: init_called.append(True))
    monkeypatch.setattr(distributed.ttnn, "set_fabric_config", fabric_called.append)

    distributed.init_distributed_training(cfg, types.SimpleNamespace(total_devices=lambda: 1))
    assert init_called == []
    assert fabric_called == []
    assert distributed.is_rollout_rank(cfg) is False

    # Even if distributed context happens to report rank 1, non-MPI dgen_sync is never a rollout rank
    # and rejects world_size != 1.
    monkeypatch.setattr(distributed.ttnn, "distributed_context_is_initialized", lambda: True)
    monkeypatch.setattr(distributed.ttnn, "distributed_context_get_size", lambda: 2)
    monkeypatch.setattr(distributed.ttnn, "distributed_context_get_rank", lambda: 1)
    assert distributed.is_rollout_rank(cfg) is False
    with expect_error(ValueError, "runs in a single process, got world size 2"):
        distributed.init_distributed_training(cfg, types.SimpleNamespace(total_devices=lambda: 1))


def test_validate_remote_inputs_for_dgen_sync(tmp_path, expect_error):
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
    # Local checkpoint directory is allowed for dgen_sync (no MPI rollout rank), while FSDP is rejected.
    grpo_trainer._validate_remote_inputs(
        cfg,
        types.SimpleNamespace(model_type="llama"),
        types.SimpleNamespace(enable_fsdp=False),
        str(tmp_path),
    )
    with expect_error(ValueError, "does not support FSDP"):
        grpo_trainer._validate_remote_inputs(
            cfg,
            types.SimpleNamespace(model_type="llama"),
            types.SimpleNamespace(enable_fsdp=True),
            str(tmp_path),
        )


def test_build_rollout_batch_source_wires_dgen_sync():
    cfg = get_grpo_config(
        {
            "training_config": {"grpo_config": {**_BASE_GRPO_YAML_FIELDS, "weight_sync_every": 3}},
            "dgen_rollout_config": {
                "worker_url": "http://127.0.0.1:30000/",
                "control_url": "http://127.0.0.1:30001/",
                "sender_kvm_url": "http://127.0.0.1:8080",
                "train_pb_path": "/tmp/train.pb",
                "top_k": 24,
                "top_p": 0.9,
            },
        }
    )
    fake_sender = object()
    src = rollout_batch_source.build_rollout_batch_source(
        cfg,
        sampler=None,
        client=fake_sender,
        prompts=[[1, 2]],
        extra_columns={},
        batch_prompts=1,
        tokenizer=None,
        reward_funcs=[],
    )
    assert isinstance(src, dgen_rollout_batch_source.DGenRolloutBatchSource)
    assert src.worker_url == "http://127.0.0.1:30000"
    assert src.control_url == "http://127.0.0.1:30001"
    assert src.weight_sender is fake_sender
    assert src._top_k == 24
    assert src._top_p == 0.9
    assert src._weight_sync_every == 3


# ---------------------------------------------------------------------------
# Phase A: dgen_async overlapped weight streaming + async rollout queue tests
# ---------------------------------------------------------------------------


def test_dgen_async_config_and_rollout_batch_source_wiring(expect_error):
    assert "dgen_async" in ROLLOUT_BACKENDS
    backend = ROLLOUT_BACKENDS["dgen_async"]
    assert backend.sampler == "dgen"
    assert backend.in_process is False
    assert backend.weight_push_before_training is True
    assert backend.uses_mpi is False

    cfg = get_grpo_config(
        {
            "training_config": {
                "grpo_config": {
                    **_BASE_GRPO_YAML_FIELDS,
                    "rollout_backend": "dgen_async",
                    "weight_sync_every": 2,
                    "max_staleness": 2,
                }
            },
            "dgen_rollout_config": {
                "worker_url": "http://127.0.0.1:30000/",
                "control_url": "http://127.0.0.1:30001/",
                "sender_kvm_url": "http://127.0.0.1:8080",
                "train_pb_path": "/tmp/train.pb",
                "rollout_queue_capacity": 4,
            },
        }
    )
    assert cfg.dgen_rollout.rollout_queue_capacity == 4
    fake_sender = object()
    src = rollout_batch_source.build_rollout_batch_source(
        cfg,
        sampler=None,
        client=fake_sender,
        prompts=[[1, 2], [3, 4]],
        extra_columns={},
        batch_prompts=1,
        tokenizer=None,
        reward_funcs=[],
    )
    assert isinstance(src, dgen_async_rollout_batch_source.DGenAsyncRolloutBatchSource)
    assert src._max_staleness == 2
    assert src._queue.maxsize == 4

    with expect_error(ValueError, "needs a top-level 'dgen_rollout_config' section"):
        get_grpo_config(
            {"training_config": {"grpo_config": {**_BASE_GRPO_YAML_FIELDS, "rollout_backend": "dgen_async"}}}
        )

    with expect_error(ValueError, "locks rollout_backend='dgen_async'"):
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


def test_kvm_sender_pack_and_migrate_packed_split(monkeypatch, tmp_path):
    fake_ttnn = _make_fake_ttnn()
    monkeypatch.setattr(weight_table, "ttnn", fake_ttnn)
    monkeypatch.setattr(kvm_weight_bridge, "ttnn", fake_ttnn)

    mesh = _FakeMeshDevice(shape=(1, 1), num_banks=8, chip_ids=[0])
    template = {
        "layer0.weight": _FakeTensor(
            (1, 1, 64, 64),
            dtype=fake_ttnn.bfloat16,
            layout=fake_ttnn.TILE_LAYOUT,
            memory_config=fake_ttnn.DRAM_MEMORY_CONFIG,
        )
    }
    seen = []

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            seen.append(body)
            resp = json.dumps({"status": "SUCCESSFUL", "duration_ms": 12.3}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp)))
            self.end_headers()
            self.wfile.write(resp)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        sender = kvm_weight_bridge.KvmWeightSender(
            mesh_device=mesh,
            template_weights=template,
            kvm_url=f"http://127.0.0.1:{srv.server_address[1]}",
            receiver_kvm_id="decode-0",
            pb_path=str(tmp_path / "train.pb"),
        )
        pad_s = sender.pack_weights(template)
        assert pad_s >= 0.0
        assert fake_ttnn._state["synced_devices"][-1] is mesh

        stats = sender.migrate_packed(dst_slot=1, pad_copy_s=pad_s, receiver_kvm_id="prefill-1")
        assert stats.dst_slot == 1
        assert len(seen) == 1
        assert seen[0]["dst_slot"] == 1
        assert seen[0]["receiver"] == "prefill-1"
    finally:
        srv.shutdown()
        srv.server_close()


def test_dgen_async_overlaps_kvm_migration_with_live_rollouts(monkeypatch):
    import time as _time

    state = {
        "active_slot": 0,
        "weight_version": -1,
        "paused": False,
        "migrate_started": threading.Event(),
        "allow_migrate_finish": threading.Event(),
        "generate_during_migrate": 0,
        "events": [],
    }
    lock = threading.Lock()

    class _WorkerHandler(BaseHTTPRequestHandler):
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
            with lock:
                landing = (state["active_slot"] + 1) % 2
                wver = state["weight_version"]
                active = state["active_slot"]
            if self.path in ("/landing_slot", "/health"):
                self._reply(
                    200, {"status": "ok", "landing_slot": landing, "active_slot": active, "weight_version": wver}
                )
            else:
                self._reply(404, {})

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0") or "0")
            body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
            if self.path == "/generate":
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
                    landing = (state["active_slot"] + 1) % 2
                    state["events"].append("pause")
                self._reply(200, {"status": "ok", "landing_slot": landing})
            elif self.path == "/commit_weights":
                with lock:
                    state["active_slot"] = int(body["slot"])
                    state["weight_version"] = int(body["weight_version"])
                    state["events"].append(f"commit:v{body['weight_version']}:s{body['slot']}")
                self._reply(200, {"status": "ok", "weight_version": state["weight_version"]})
            elif self.path == "/flush_cache":
                with lock:
                    state["events"].append("flush")
                self._reply(200, {"status": "ok"})
            elif self.path == "/resume_generation":
                with lock:
                    state["paused"] = False
                    state["events"].append("resume")
                self._reply(200, {"status": "ok"})
            else:
                self._reply(404, {})

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _WorkerHandler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()

    class _FakeSender:
        def pack_weights(self, weights):
            return 0.002

        def migrate_packed(self, *, dst_slot, pad_copy_s=0.0, receiver_kvm_id=None, report_timings=True):
            with lock:
                state["events"].append(f"migrate_start:s{dst_slot}")
            state["migrate_started"].set()
            state["allow_migrate_finish"].wait(timeout=5.0)
            with lock:
                state["events"].append(f"migrate_done:s{dst_slot}")
            return kvm_weight_bridge.WeightTransferStats(
                migration_id=1,
                dst_slot=dst_slot,
                total_bytes=1024,
                num_chunks=1,
                pad_copy_s=pad_copy_s,
                migrate_rpc_s=0.05,
                total_s=pad_copy_s + 0.05,
                wire_gbps=1.0,
                effective_gbps=1.0,
                kvm_response={"status": "SUCCESSFUL"},
            )

        def send_weights(self, weights, *, dst_slot, report_timings=True):
            pad_s = self.pack_weights(weights)
            return kvm_weight_bridge.WeightTransferStats(
                migration_id=0,
                dst_slot=dst_slot,
                total_bytes=1024,
                num_chunks=1,
                pad_copy_s=pad_s,
                migrate_rpc_s=0.01,
                total_s=pad_s + 0.01,
                wire_gbps=1.0,
                effective_gbps=1.0,
                kvm_response={"status": "SUCCESSFUL"},
            )

    monkeypatch.setattr(dgen_async_rollout_batch_source, "weights_ref_hf_dict", lambda m: {"w": m})
    fake_tok = types.SimpleNamespace(decode=lambda ids, **kw: " ".join(str(x) for x in ids))
    url = f"http://127.0.0.1:{srv.server_address[1]}"
    src = dgen_async_rollout_batch_source.DGenAsyncRolloutBatchSource(
        worker_url=url,
        weight_sender=_FakeSender(),
        prompts=[[1, 2], [3, 4], [5, 6]],
        extra_columns={},
        batch_prompts=1,
        tokenizer=fake_tok,
        reward_funcs=[lambda completions, **kw: [1.0] * len(completions)],
        num_generations=2,
        max_completion_length=4,
        weight_sync_every=1,
        max_staleness=2,
        rollout_queue_capacity=2,
    )
    try:
        # Step 0 push runs synchronously before producer starts
        src.update_weights(object(), step=0)
        assert state["weight_version"] == 0
        assert state["active_slot"] == 1

        it = iter(src)
        b0 = next(it)
        assert b0.rollout.weight_version == 0

        # Step 1 push returns immediately without waiting for migrate_packed to finish!
        t0 = _time.perf_counter()
        block_s = src.update_weights(object(), step=1)
        assert block_s < 0.2
        assert state["migrate_started"].wait(timeout=2.0)

        # While migration is still blocked in-flight, live rollouts STILL run on active slot 1!
        b1 = next(it)
        assert b1.rollout.weight_version == 0
        deadline = _time.monotonic() + 2.0
        while state["generate_during_migrate"] == 0 and _time.monotonic() < deadline:
            _time.sleep(0.01)
        assert state["generate_during_migrate"] > 0

        # Release background migration and verify micro-pause commit flips slot 1 -> 0 and v0 -> v1
        state["allow_migrate_finish"].set()
        src.wait_for_sync_idle()
        assert state["weight_version"] == 1
        assert state["active_slot"] == 0
        assert len(src.sync_history) == 2
        assert src.sync_history[0].overlapped is False
        assert src.sync_history[1].overlapped is True
        # Verify migrate happened BEFORE pause for overlapped v=1
        ev = state["events"]
        assert ev.index("migrate_done:s0") < ev.index("commit:v1:s0")
    finally:
        src.close()
        srv.shutdown()
        srv.server_close()


def test_dgen_async_staleness_filter_drops_stale_batches():
    versions = iter([0, 0, 2])
    fake_tok = types.SimpleNamespace(decode=lambda ids, **kw: "ok")

    def _rollout_fn(prompts, extra):
        v = next(versions, 2)
        repeated = [list(p) for p in prompts for _ in range(2)]
        return RolloutBatch(
            weight_version=v,
            prompts=repeated,
            completions=[[7, 8] for _ in repeated],
            logprobs=np.full((len(repeated), 4), -0.5, dtype=np.float32),
        )

    src = dgen_async_rollout_batch_source.DGenAsyncRolloutBatchSource(
        worker_url="http://127.0.0.1:1",
        weight_sender=None,  # type: ignore[arg-type]
        prompts=[[1, 2]],
        extra_columns={},
        batch_prompts=1,
        tokenizer=fake_tok,
        reward_funcs=[lambda completions, **kw: [1.0] * len(completions)],
        num_generations=2,
        max_completion_length=4,
        weight_sync_every=1,
        max_staleness=1,
        rollout_queue_capacity=4,
        rollout_fn=_rollout_fn,
    )
    try:
        src._step = 3
        src._pushed_version = 3
        batches = list(src)
        assert len(batches) == 1
        assert batches[0].rollout.weight_version == 2
        assert batches[0].rollouts_dropped == 2
    finally:
        src.close()


def test_ttt_dgen_worker_landing_slot_endpoint():
    class _FakeReceiver:
        def __init__(self):
            self.active_slot = 0

        def next_landing_slot(self):
            return (self.active_slot + 1) % 2

    class _FakeRuntime:
        def __init__(self):
            self.receiver = _FakeReceiver()
            self.weight_version = 0

        def pause_generation(self):
            return self.receiver.next_landing_slot()

        def commit_weights(self, slot, version):
            self.receiver.active_slot = slot
            self.weight_version = version
            return 0.01

        def flush_cache(self):
            pass

        def resume_generation(self):
            pass

    rt = _FakeRuntime()
    srv = ThreadingHTTPServer(("127.0.0.1", 0), ttt_dgen_worker._make_handler(rt))
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        base = f"http://127.0.0.1:{srv.server_address[1]}"
        r0 = dgen_rollout_batch_source._http_json(f"{base}/landing_slot", None, method="GET")
        assert r0["landing_slot"] == 1
        assert r0["active_slot"] == 0
        dgen_rollout_batch_source._http_json(f"{base}/commit_weights", {"slot": 1, "weight_version": 1}, method="POST")
        r1 = dgen_rollout_batch_source._http_json(f"{base}/landing_slot", None, method="GET")
        assert r1["landing_slot"] == 0
        assert r1["active_slot"] == 1
        assert r1["weight_version"] == 1
    finally:
        srv.shutdown()
        srv.server_close()


# ---------------------------------------------------------------------------
# Phase B1: Multi-turn RolloutBatch.loss_mask tests
# ---------------------------------------------------------------------------


def test_rollout_batch_loss_mask_layout_and_validation(expect_error):
    prompts = [[10, 11, 12], [20, 21]]
    # Row 0: 2 assistant tokens + 2 tool-response tokens + 1 assistant token
    # Row 1: 3 assistant tokens
    completions = [[101, 102, 900, 901, 103], [201, 202, 203]]
    token_lps = [[-0.2, -0.3, 0.0, 0.0, -0.4], [-0.1, -0.2, -0.3]]
    token_masks = [[1.0, 1.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0]]

    padded_lps = rollout_batch_source.pad_logprobs(completions, token_lps, width=6)
    padded_mask = rollout_batch_source.pad_loss_mask(completions, token_masks, width=6)
    rb = RolloutBatch(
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
    # Row 0 prompt len=3 -> completion starts at col 2; cols 2,3=1.0, cols 4,5=0.0 (env), col 6=1.0
    assert mask_np[0, :8].tolist() == [0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0]
    # Env tokens MUST still be present in inputs/targets so subsequent assistant tokens attend to them!
    assert targets[0, 2:7].tolist() == [101, 102, 900, 901, 103]
    assert inputs[0, 4:7].tolist() == [102, 900, 901]
    # Row 1 prompt len=2 -> completion starts at col 1; cols 1,2,3=1.0
    assert mask_np[1, :5].tolist() == [0.0, 1.0, 1.0, 1.0, 0.0]

    # clipping_stats only counts masked-in assistant tokens (3 + 3 = 6 tokens, excluding the 2 env tokens)
    old_np = grpo_trainer.place_old_nlog_probs(prompts, completions, rb.logprobs, Tp)
    new_np = old_np.copy()
    # Put huge mismatch on masked-out env tokens to verify they are excluded from clipping_stats
    new_np[0, 4] = 99.0
    new_np[0, 5] = 99.0
    mismatch, clipped = grpo_trainer.clipping_stats(old_np, new_np, mask_np, np.array([1.0, -1.0]), eps=0.2)
    assert mismatch.size == 6
    assert float(mismatch.max()) == pytest.approx(0.0)
    assert float(clipped.mean()) == pytest.approx(0.0)

    # Non-binary loss_mask must fail validation
    bad_mask = padded_mask.copy()
    bad_mask[0, 0] = 0.5
    bad_rb = RolloutBatch(
        weight_version=1, prompts=prompts, completions=completions, logprobs=padded_lps, loss_mask=bad_mask
    )
    with expect_error(RuntimeError, "loss_mask values must be binary"):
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
        res = dgen_rollout_batch_source._http_json(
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
                wire_gbps=1.0,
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


# ---------------------------------------------------------------------------
# Phase C: Serving-stack-agnostic frontend (SGLang + Dynamo) & Disagg PD Pool
# ---------------------------------------------------------------------------


def test_frontend_client_sglang_and_dynamo_parity(expect_error):
    assert frontend_client.resolve_frontend_kind("http://127.0.0.1:30000", "auto") == "sglang"
    assert frontend_client.resolve_frontend_kind("http://127.0.0.1:8000/v1/completions", "auto") == "dynamo"
    with expect_error(ValueError, "Unsupported frontend_kind"):
        frontend_client.resolve_frontend_kind("http://127.0.0.1:8000", "triton")

    url_sg, pay_sg, kind_sg = frontend_client.build_generate_endpoint_and_payload(
        "http://127.0.0.1:30000",
        [10, 20],
        {"max_new_tokens": 16, "temperature": 0.9, "top_k": 32, "top_p": 0.95},
        frontend_kind="sglang",
    )
    assert kind_sg == "sglang"
    assert url_sg == "http://127.0.0.1:30000/generate"
    assert pay_sg["input_ids"] == [10, 20]
    assert pay_sg["return_logprob"] is True

    url_dy, pay_dy, kind_dy = frontend_client.build_generate_endpoint_and_payload(
        "http://127.0.0.1:8000",
        [10, 20],
        {"max_new_tokens": 16, "temperature": 0.9, "top_k": 32, "top_p": 0.95},
        frontend_kind="dynamo",
        frontend_model="meta-llama/Llama-3.2-1B-Instruct",
    )
    assert kind_dy == "dynamo"
    assert url_dy == "http://127.0.0.1:8000/v1/completions"
    assert pay_dy["prompt"] == [10, 20]
    assert pay_dy["max_tokens"] == 16
    assert pay_dy["logprobs"] == 1
    assert pay_dy["nvext"]["return_tokens_as_token_ids"] is True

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

        srv = ThreadingHTTPServer(("127.0.0.1", 0), _H)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        return srv, f"http://127.0.0.1:{srv.server_address[1]}"

    p_srv, p_url = _make_worker_srv("prefill-0")
    d_srv, d_url = _make_worker_srv("decode-0")
    coord_srv, coord = pd_weight_coordinator.start_pd_coordinator_server(
        [
            pd_weight_coordinator.PDPoolMember("p0", "prefill", p_url, "prefill-0"),
            pd_weight_coordinator.PDPoolMember("d0", "decode", d_url, "decode-0"),
        ],
        host="127.0.0.1",
        port=0,
    )
    threading.Thread(target=coord_srv.serve_forever, daemon=True).start()
    c_url = f"http://127.0.0.1:{coord_srv.server_address[1]}"
    try:
        ls = dgen_rollout_batch_source._http_json(f"{c_url}/landing_slot", None, method="GET")
        assert ls["landing_slot"] == 1
        assert [t["kvm_id"] for t in ls["targets"]] == ["prefill-0", "decode-0"]

        pr = dgen_rollout_batch_source._http_json(f"{c_url}/pause_generation", {}, method="POST")
        assert pr["landing_slot"] == 1
        assert timeline == ["prefill-0:/pause_generation", "decode-0:/pause_generation"]

        cr = dgen_rollout_batch_source._http_json(
            f"{c_url}/commit_weights", {"slot": 1, "weight_version": 7}, method="POST"
        )
        assert cr["weight_version"] == 7

        dgen_rollout_batch_source._http_json(f"{c_url}/flush_cache", {}, method="POST")
        timeline.clear()
        dgen_rollout_batch_source._http_json(f"{c_url}/resume_generation", {}, method="POST")
        # Decode MUST resume before Prefill so Decode is ready for P->D KV handoffs!
        assert timeline == ["decode-0:/resume_generation", "prefill-0:/resume_generation"]
    finally:
        coord.close()
        coord_srv.shutdown()
        coord_srv.server_close()
        p_srv.shutdown()
        p_srv.server_close()
        d_srv.shutdown()
        d_srv.server_close()


def test_dgen_async_with_disaggregated_pd_coordinator_and_dynamo_frontend(monkeypatch):
    migrated_targets: List[Tuple[str, int]] = []
    mig_lock = threading.Lock()

    class _FakeKvmHandler(BaseHTTPRequestHandler):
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

    kvm_srv = ThreadingHTTPServer(("127.0.0.1", 0), _FakeKvmHandler)
    threading.Thread(target=kvm_srv.serve_forever, daemon=True).start()
    kvm_url = f"http://127.0.0.1:{kvm_srv.server_address[1]}"

    # Shared version tracker updated by PD workers and reported by Dynamo frontend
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

        s = ThreadingHTTPServer(("127.0.0.1", 0), _H)
        threading.Thread(target=s.serve_forever, daemon=True).start()
        return s, f"http://127.0.0.1:{s.server_address[1]}"

    p_srv, p_url = _make_pd_worker()
    d_srv, d_url = _make_pd_worker()
    coord_srv, coord = pd_weight_coordinator.start_pd_coordinator_server(
        [
            pd_weight_coordinator.PDPoolMember("p0", "prefill", p_url, "prefill-0"),
            pd_weight_coordinator.PDPoolMember("d0", "decode", d_url, "decode-0"),
        ],
        host="127.0.0.1",
        port=0,
    )
    threading.Thread(target=coord_srv.serve_forever, daemon=True).start()
    coord_url = f"http://127.0.0.1:{coord_srv.server_address[1]}"

    class _FakeDynamoFrontend(BaseHTTPRequestHandler):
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

    dyn_srv = ThreadingHTTPServer(("127.0.0.1", 0), _FakeDynamoFrontend)
    threading.Thread(target=dyn_srv.serve_forever, daemon=True).start()
    dyn_url = f"http://127.0.0.1:{dyn_srv.server_address[1]}"

    sender = kvm_weight_bridge.KvmWeightSender.__new__(kvm_weight_bridge.KvmWeightSender)
    sender.kvm_url = kvm_url
    sender.receiver_kvm_id = None
    sender.http_timeout_s = 10.0
    sender._session_id = 100
    sender._seq = 0
    sender._seq_lock = threading.Lock()
    sender.summary = weight_table.WeightTableSummary(
        num_tensors=1,
        num_slots=1,
        num_chunks=2,
        total_bytes=512 * 1024,
        max_chunk_bytes=256 * 1024,
        num_dram_banks=12,
        keys=("w",),
        pb_path="/tmp/fake.pb",
    )
    sender.pack_weights = lambda w: 0.005

    monkeypatch.setattr(dgen_async_rollout_batch_source, "weights_ref_hf_dict", lambda m: {"w": m})
    fake_tok = types.SimpleNamespace(decode=lambda ids, **kw: "42")
    src = dgen_async_rollout_batch_source.DGenAsyncRolloutBatchSource(
        worker_url=dyn_url,
        control_url=coord_url,
        frontend_kind="dynamo",
        frontend_model="meta-llama/Llama-3.2-1B-Instruct",
        weight_sender=sender,
        prompts=[[1, 2], [3, 4]],
        extra_columns={},
        batch_prompts=1,
        tokenizer=fake_tok,
        reward_funcs=[lambda completions, **kw: [1.0] * len(completions)],
        num_generations=2,
        max_completion_length=6,
        weight_sync_every=1,
        max_staleness=2,
    )
    try:
        src.update_weights(object(), step=0)
        # Initial v=0 fanned out to BOTH prefill-0 and decode-0!
        assert sorted(migrated_targets) == [("decode-0", 1), ("prefill-0", 1)]

        it = iter(src)
        b0 = next(it)
        assert b0.rollout.completions == [[42, 43, 44], [42, 43, 44]]

        migrated_targets.clear()
        src.update_weights(object(), step=1)
        src._join_inflight_sync()
        # Async overlapped v=1 fanned out to BOTH prefill-0 and decode-0 on slot 0!
        assert sorted(migrated_targets) == [("decode-0", 0), ("prefill-0", 0)]
        assert pd_version["v"] == 1
        assert len(src.sync_history) == 2
        assert src.sync_history[1].overlapped is True
    finally:
        src.close()
        dyn_srv.shutdown()
        dyn_srv.server_close()
        coord.close()
        coord_srv.shutdown()
        coord_srv.server_close()
        p_srv.shutdown()
        p_srv.server_close()
        d_srv.shutdown()
        d_srv.server_close()
        kvm_srv.shutdown()
        kvm_srv.server_close()


def test_pd_weight_coordinator_handles_plaintext_ok_health():
    """Real ttt_dgen_worker / SGLang workers return plain-text 'OK' on GET /health."""
    from ttml.trainers.grpo_trainer.dgen import pd_weight_coordinator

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

    p_srv = ThreadingHTTPServer(("127.0.0.1", 0), _PlainHealthHandler)
    d_srv = ThreadingHTTPServer(("127.0.0.1", 0), _PlainHealthHandler)
    threading.Thread(target=p_srv.serve_forever, daemon=True).start()
    threading.Thread(target=d_srv.serve_forever, daemon=True).start()
    coord = pd_weight_coordinator.PDWeightCoordinator(
        [
            pd_weight_coordinator.PDPoolMember(
                "p0", "prefill", f"http://127.0.0.1:{p_srv.server_address[1]}", "prefill-0"
            ),
            pd_weight_coordinator.PDPoolMember(
                "d0", "decode", f"http://127.0.0.1:{d_srv.server_address[1]}", "decode-0"
            ),
        ]
    )
    try:
        health = coord.health()
        assert health["status"] == "ok"
        assert health["members"]["p0"]["raw"] == "OK"
        assert health["members"]["d0"]["raw"] == "OK"
    finally:
        coord.close()
        p_srv.shutdown()
        p_srv.server_close()
        d_srv.shutdown()
        d_srv.server_close()
