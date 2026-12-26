# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The expert-split routed placement without a device: the BF4 cache identity, the bank-blocked slot layout, the
kernels' run addressing against it, byte ranges, and the split arithmetic against the whole-expert reference."""

import hashlib
import json
import os
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

import models.demos.blackhole.qwen38_flash_next.ttnn.bf4 as bf4_module
import models.demos.blackhole.qwen38_flash_next.ttnn.moe as moe_module
from models.demos.blackhole.qwen38_flash_next.checkpoint import (
    CHECKPOINT_FILE_MANIFEST_SHA256,
    CHECKPOINT_TENSOR_MANIFEST_SHA256,
    PINNED_CHECKPOINT_REVISION,
)
from models.demos.blackhole.qwen38_flash_next.config import CONFIG_SHA256
from models.demos.blackhole.qwen38_flash_next.tp import TP_SIZE
from models.demos.blackhole.qwen38_flash_next.ttnn.bf4 import (
    PLACEMENT_EXPERT_PARALLEL,
    PLACEMENT_EXPERT_SPLIT,
    BF4Artifact,
    BF4CacheIdentity,
    BF4LayerRecord,
    Qwen38BF4Cache,
    packed_bf4_bytes_per_device,
    packed_bf4_model_bytes_per_device,
)
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import Qwen38MeshContract

pytestmark = pytest.mark.skipif(TP_SIZE != 4, reason="the split placement is the TP=4 layout")

CONVERTER_SOURCES = (("models/demos/blackhole/qwen38_flash_next/ttnn/bf4.py", "1" * 64),)
HEADER_BYTES = 64


def _fields() -> dict:
    return dict(
        checkpoint_revision=PINNED_CHECKPOINT_REVISION,
        checkpoint_config_sha256=CONFIG_SHA256,
        checkpoint_file_manifest_sha256=CHECKPOINT_FILE_MANIFEST_SHA256,
        checkpoint_hash_manifest_sha256=CHECKPOINT_TENSOR_MANIFEST_SHA256,
        converter_sources=CONVERTER_SOURCES,
        mesh_shape=(1, 4),
        physical_ids=(0, 1, 2, 3),
    )


def _parallel_identity() -> BF4CacheIdentity:
    return BF4CacheIdentity(**_fields(), ring_size=7, dram_bank_ring_order=(6, 5, 4, 3, 2, 1, 0))


def _sparse_digest(descriptor: int) -> str:
    size = os.fstat(descriptor).st_size
    window = min(4096, size)
    digest = hashlib.sha256(str(size).encode())
    digest.update(os.pread(descriptor, window, 0))
    digest.update(os.pread(descriptor, window, size - window))
    return digest.hexdigest()


@pytest.fixture(autouse=True)
def _fast_sparse_hashes():
    with mock.patch.object(bf4_module, "_sha256_fd", side_effect=_sparse_digest):
        yield


def _write_split_layer(cache: Qwen38BF4Cache, layer_index: int, *, expert_ranges=None) -> dict[str, Path]:
    paths, artifacts = {}, {}
    for name, shape in cache.slot_shapes().items():
        path = bf4_module._tensorbin_path(cache._base("backbone", layer_index, name))
        path.parent.mkdir(parents=True, exist_ok=True)
        size = bf4_module.TENSORBIN_HEADER_PREFIX_BYTES + HEADER_BYTES + bf4_module._packed_payload_bytes(shape)
        with path.open("wb") as stream:
            stream.write(HEADER_BYTES.to_bytes(8, byteorder="little", signed=False))
            stream.write(bytes(HEADER_BYTES))
            stream.seek(size - 1)
            stream.write(b"\0")
        descriptor = os.open(path, os.O_RDONLY)
        try:
            digest = _sparse_digest(descriptor)
        finally:
            os.close(descriptor)
        paths[name] = path
        artifacts[name] = BF4Artifact(
            name=name,
            relative_path=str(path.relative_to(cache.root)),
            sha256=digest,
            bytes=size,
            logical_shape=shape,
        )
    record = BF4LayerRecord(
        namespace="backbone",
        layer_index=layer_index,
        expert_ranges=cache.expected_expert_ranges if expert_ranges is None else expert_ranges,
        ring_size=8,
        **artifacts,
    )
    cache._record(record)
    return paths


def test_parallel_identity_key_and_manifest_document_are_unchanged_by_the_placement_field():
    identity = _parallel_identity()
    legacy = asdict(identity)
    del legacy["placement"]
    assert identity.document() == legacy
    assert (
        identity.key == hashlib.sha256(json.dumps(legacy, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    )
    assert not identity.split


def test_split_identity_carries_the_bank_count_and_its_own_key(expect_error):
    split = BF4CacheIdentity.expert_split(**_fields(), banks=8)
    assert split.split and split.placement == PLACEMENT_EXPERT_SPLIT
    assert (split.ring_size, split.dram_bank_ring_order, split.experts_per_device) == (8, (), 512)
    assert split.layout_version == bf4_module.SPLIT_LAYOUT_VERSION == 2
    assert split.document()["placement"] == PLACEMENT_EXPERT_SPLIT
    assert split.key != _parallel_identity().key
    assert split.key != BF4CacheIdentity.expert_split(**_fields(), banks=7).key
    with expect_error(ValueError, "DRAM bank count"):
        BF4CacheIdentity.expert_split(**_fields(), banks=6)
    with expect_error(ValueError, "placement must be one of"):
        BF4CacheIdentity(**_fields(), ring_size=7, dram_bank_ring_order=(6, 5, 4, 3, 2, 1, 0), placement="ep")
    with expect_error(ValueError, "routed shape"):
        BF4CacheIdentity(
            **_fields(),
            ring_size=8,
            dram_bank_ring_order=(),
            packer=bf4_module.SPLIT_PACKER,
            layout_version=bf4_module.SPLIT_LAYOUT_VERSION,
            placement=PLACEMENT_EXPERT_SPLIT,
        )


def test_split_converter_sources_leave_out_the_moe_compute_packer():
    parallel = {path for path, _ in bf4_module.bf4_converter_source_identity(PLACEMENT_EXPERT_PARALLEL)}
    split = {path for path, _ in bf4_module.bf4_converter_source_identity(PLACEMENT_EXPERT_SPLIT)}
    assert split < parallel
    assert [path for path in parallel - split if path.endswith("moe_compute_utils.py")] == list(parallel - split)


def test_split_slot_shapes_and_bytes():
    assert bf4_module.split_runs_per_bank(8) == {"w0_w1": 5, "w2": 10}
    assert bf4_module.split_runs_per_bank(7) == {"w0_w1": 6, "w2": 12}
    assert bf4_module.split_local_shape("w0_w1", 8) == (1, 1, 512 * 5 * 32, 8 * 20 * 32)
    assert bf4_module.split_local_shape("w2", 8) == (1, 1, 512 * 10 * 32, 8 * 5 * 32)
    assert bf4_module.split_slot_shape("w0_w1", 8) == (1, 1, 512 * 5 * 32, 4 * 8 * 20 * 32)
    split_bytes = packed_bf4_bytes_per_device(ring_size=8, placement=PLACEMENT_EXPERT_SPLIT)
    # eight banks: no padding, the same bytes as the 8-bank ring's packing
    assert split_bytes == (235_929_600, 117_964_800) == packed_bf4_bytes_per_device(ring_size=8)
    # seven banks: two empty gate/up pieces and four empty down columns per expert pad the bank rows
    assert packed_bf4_bytes_per_device(ring_size=7, placement=PLACEMENT_EXPERT_SPLIT) == (
        512 * 6 * 7 * 20 * 576,
        512 * 12 * 7 * 5 * 576,
    )
    assert packed_bf4_model_bytes_per_device(ring_size=8, placement=PLACEMENT_EXPERT_SPLIT) == 17_340_825_600


def test_split_expert_byte_ranges_are_one_run_per_device():
    for name, run in (("w0_w1", 5 * 8 * 20 * 576), ("w2", 10 * 8 * 5 * 576)):
        shard = 512 * run
        assert bf4_module._split_expert_byte_ranges(name, 0, 8) == tuple((device * shard, run) for device in range(4))
        last = bf4_module._split_expert_byte_ranges(name, 511, 8)
        assert last[-1][0] + run == 4 * shard
        assert bf4_module._split_expert_byte_ranges(name, 200, 8)[1] == (shard + 200 * run, run)


def _tile(block: torch.Tensor, row_tile: int, col_tile: int) -> torch.Tensor:
    return block[row_tile * 32 : (row_tile + 1) * 32, col_tile * 32 : (col_tile + 1) * 32]


@pytest.mark.parametrize("banks", [8, 7])
def test_bank_blocked_gate_up_matches_the_reader_addressing(banks):
    """The reader's run of (expert e, column c, K quarter p) - bank q % banks, bank row q // banks, tiles 0..19 - holds
    W[e, 20p + kk, c] (kernels/reader_split_routed.cpp)."""

    experts = 3
    gate_up = torch.randn(experts, 2560, 320).bfloat16()
    block = bf4_module.bank_block_gate_up(gate_up, banks)
    rows = bf4_module.split_runs_per_bank(banks)["w0_w1"]
    assert block.shape == (experts * rows * 32, banks * 20 * 32)
    for e in range(experts):
        for c in range(10):
            for p in range(4):
                q = 4 * c + p
                bank, row = q % banks, q // banks
                for kk in (0, 7, 19):
                    got = _tile(block, e * rows + row, bank * 20 + kk)
                    want = gate_up[e, (20 * p + kk) * 32 : (20 * p + kk + 1) * 32, c * 32 : (c + 1) * 32]
                    assert torch.equal(got, want), (e, c, p, kk)


@pytest.mark.parametrize("banks", [8, 7])
def test_bank_blocked_down_matches_the_writer_addressing(banks):
    """The writer's run of (expert e, output column m) - bank m % banks, bank row m // banks, 5 K tiles - holds
    W_down[e, k, m] (kernels/writer_split_routed.cpp)."""

    experts = 3
    down = torch.randn(experts, 160, 2560).bfloat16()
    block = bf4_module.bank_block_down(down, banks)
    rows = bf4_module.split_runs_per_bank(banks)["w2"]
    assert block.shape == (experts * rows * 32, banks * 5 * 32)
    for e in range(experts):
        for m in (0, 1, 41, 79):
            bank, row = m % banks, m // banks
            for k in range(5):
                got = _tile(block, e * rows + row, bank * 5 + k)
                assert torch.equal(got, down[e, k * 32 : (k + 1) * 32, m * 32 : (m + 1) * 32]), (e, m, k)


@pytest.mark.parametrize("banks", [8, 7])
def test_bank_blocked_shared_expert_matches_the_shared_cores_runs(banks):
    """Shared core x (row 8) reads gate column x and up column 5 + x, the scalar core column 10, as runs of piece
    q = 4c + p at bank q % banks, bank row q // banks of device d's [gate | up | scalar | 0] block; rows = ceil(44 /
    banks)."""

    from models.demos.blackhole.qwen38_flash_next.ttnn.fused.shared_expert import CAT_WIDTH, concat_shared_weights
    from models.demos.blackhole.qwen38_flash_next.ttnn.fused.split_routed import bank_block_columns

    gate, up, scalar = torch.randn(2560, 640), torch.randn(2560, 640), torch.randn(2560, 1)
    cat = concat_shared_weights(gate, up, scalar)
    rows = -(-44 // banks)
    for d in (0, 3):
        block = bank_block_columns(cat[:, d * CAT_WIDTH : (d + 1) * CAT_WIDTH], banks)
        assert block.shape == (rows * 32, banks * 20 * 32)
        for column, source, col in ((1, gate, 160 * d + 32), (6, up, 160 * d + 32), (10, scalar, 0)):
            for p in range(4):
                q = 4 * column + p
                tile = _tile(block, q // banks, (q % banks) * 20 + 19)
                k = (20 * p + 19) * 32
                width = 1 if source is scalar else 32
                assert torch.equal(tile[:, :width], source[k : k + 32, col : col + width]), (d, column, p)


@pytest.mark.parametrize("banks", [8, 7])
def test_bank_blocked_router_follows_the_plan(banks):
    """Router helper h (column h % 16, K quarter h // 16) reads run row plan[h][1] of bank plan[h][0]: 20 BF16 tiles
    W[20q + kk, c] (kernels/reader_split_routed.cpp)."""

    from models.demos.blackhole.qwen38_flash_next.ttnn.fused.split_routed import bank_block_router

    per_bank = -(-64 // banks)
    plan = tuple((h % banks, h // banks) for h in reversed(range(64)))  # any plan with at most per_bank per bank
    router_t = torch.randn(2560, 512)
    block = bank_block_router(router_t, plan, banks)
    assert block.shape == (per_bank * 32, banks * 20 * 32)
    for h in (0, 7, 17, 63):
        c, q = h % 16, h // 16
        bank, row = plan[h]
        for kk in (0, 19):
            got = _tile(block, row, bank * 20 + kk)
            k = (20 * q + kk) * 32
            assert torch.equal(got, router_t[k : k + 32, 32 * c : 32 * c + 32]), (h, kk)


def test_split_routed_hands_its_arguments_to_the_program(monkeypatch):
    """split_routed builds its program descriptor with every weight, the bank count and the router plan."""

    import models.demos.blackhole.qwen38_flash_next.ttnn.fused.split_routed as split_routed

    seen = {}
    hidden = SimpleNamespace(device=lambda: "mesh", shape=(1, 1, 3, 2560))
    monkeypatch.setattr(split_routed.fp, "allocate", lambda *args, **kwargs: "out")
    monkeypatch.setattr(split_routed.fp, "program_meta", lambda *args, **kwargs: "meta")
    monkeypatch.setattr(split_routed.fp, "run_program", lambda tensors, descriptor, meta: (tensors, descriptor))
    monkeypatch.setattr(
        split_routed, "split_routed_program", lambda *args, **kwargs: seen.update(args=args, kwargs=kwargs) or "desc"
    )
    plan = tuple((h % 8, h // 8) for h in range(64))
    tensors, descriptor = split_routed.split_routed(hidden, "wr", "wgu", "wd", "sgu", "sd", banks=8, router_plan=plan)
    assert descriptor == "desc" and tensors == [hidden, "wr", "wgu", "wd", "sgu", "sd", "out"]
    assert seen["args"] == (hidden, "wr", "wgu", "wd", "sgu", "sd", "out")
    assert seen["kwargs"] == {"banks": 8, "router_plan": plan, "rows": 3, "stamps": None, "packed": None}


def test_device_blocks_take_the_devices_gate_up_and_down_quarter():
    gate_up = torch.randn(2, 2560, 1280).bfloat16()
    down = torch.randn(2, 640, 2560).bfloat16()
    for device in range(4):
        w01, w2 = bf4_module.split_device_blocks(gate_up, down, device, 8)
        lo = 160 * device
        local = torch.cat((gate_up[..., lo : lo + 160], gate_up[..., 640 + lo : 640 + lo + 160]), dim=-1)
        assert torch.equal(w01, bf4_module.bank_block_gate_up(local, 8))
        assert torch.equal(w2, bf4_module.bank_block_down(down[:, lo : lo + 160, :], 8))


def test_gate_up_columns_hand_each_device_its_gate_and_up_quarter():
    gate = torch.arange(3 * 640, dtype=torch.float32).reshape(3, 640)
    up = -gate
    columns = bf4_module.split_gate_up_columns(gate, up)
    assert columns.shape == (3, 1280)
    for device in range(4):
        block = columns[:, device * 320 : (device + 1) * 320]
        assert torch.equal(block[:, :160], gate[:, device * 160 : (device + 1) * 160])
        assert torch.equal(block[:, 160:], up[:, device * 160 : (device + 1) * 160])


def test_split_cache_records_a_quarter_of_every_expert_per_device(expect_error, tmp_path):
    identity = BF4CacheIdentity.expert_split(**_fields(), banks=8)
    cache = Qwen38BF4Cache(tmp_path, identity, Qwen38MeshContract(identity.physical_ids))
    assert cache.expected_expert_ranges == ((0, 512),) * 4
    _write_split_layer(cache, 2)
    record = cache.verify_layer("backbone", 2)
    assert record.expert_ranges == ((0, 512),) * 4 and record.ring_size == 8
    assert record.w0_w1.logical_shape == bf4_module.split_slot_shape("w0_w1", 8)
    assert record.w2.logical_shape == bf4_module.split_slot_shape("w2", 8)
    manifest = json.loads(cache.manifest_path.read_text())
    assert manifest["identity"]["placement"] == PLACEMENT_EXPERT_SPLIT
    with expect_error(RuntimeError, "expert ownership"):
        _write_split_layer(cache, 3, expert_ranges=((0, 128), (128, 256), (256, 384), (384, 512)))


def test_split_admission_compares_each_devices_run(expect_error, tmp_path):
    identity = BF4CacheIdentity.expert_split(**_fields(), banks=8)
    cache = Qwen38BF4Cache(tmp_path, identity, Qwen38MeshContract(identity.physical_ids))
    paths = _write_split_layer(cache, 1)
    fresh = {}
    for name in ("w0_w1", "w2"):
        ranges = bf4_module._split_expert_byte_ranges(name, 300, 8)
        fresh[name] = (hashlib.sha256(name.encode()).digest() * (4 * ranges[0][1] // 32 + 1))[: 4 * ranges[0][1]]
        with paths[name].open("r+b") as stream:
            for device, (offset, size) in enumerate(ranges):
                stream.seek(bf4_module.TENSORBIN_HEADER_PREFIX_BYTES + HEADER_BYTES + offset)
                stream.write(fresh[name][device * size : (device + 1) * size])
    with mock.patch.object(bf4_module, "_fresh_expert_bf4_bytes", return_value=fresh) as packer:
        admitted = cache.admit_converted_bytes(object(), object(), layer_index=1, expert=300)
    assert packer.call_args.kwargs["split"] is True
    assert admitted["compared_bytes"] == sum(map(len, fresh.values()))
    corrupt = dict(fresh, w2=bytearray(fresh["w2"]))
    corrupt["w2"][2 * (len(fresh["w2"]) // 4) + 5] ^= 0x01
    corrupt["w2"] = bytes(corrupt["w2"])
    with mock.patch.object(bf4_module, "_fresh_expert_bf4_bytes", return_value=corrupt):
        with expect_error(RuntimeError, r"backbone layer 1 expert 300 \(w2, device 2\) differs .* at byte 5 of "):
            cache.admit_converted_bytes(object(), object(), layer_index=1, expert=300)


def test_placement_switch(expect_error, monkeypatch):
    monkeypatch.delenv(moe_module.MOE_PLACEMENT_ENV, raising=False)
    assert moe_module.resolve_moe_placement() == PLACEMENT_EXPERT_SPLIT
    monkeypatch.setenv(moe_module.MOE_PLACEMENT_ENV, " Expert-Parallel ")
    assert moe_module.resolve_moe_placement() == PLACEMENT_EXPERT_PARALLEL
    monkeypatch.setenv(moe_module.MOE_PLACEMENT_ENV, "split")
    with expect_error(ValueError, "QWEN38_MOE_PLACEMENT must be one of"):
        moe_module.resolve_moe_placement()


def _whole_experts(experts: int, generator):
    gate = torch.randn(experts, 2560, 640, generator=generator) * 0.02
    up = torch.randn(experts, 2560, 640, generator=generator) * 0.02
    down = torch.randn(experts, 640, 2560, generator=generator) * 0.02
    return gate, up, down


def _whole_reference(hidden, indices, scores, gate, up, down):
    out = torch.zeros(hidden.shape[0], 2560)
    for row in range(hidden.shape[0]):
        for slot in range(indices.shape[1]):
            expert = int(indices[row, slot])
            activated = torch.nn.functional.silu(hidden[row] @ gate[expert]) * (hidden[row] @ up[expert])
            out[row] += scores[row, slot] * (activated @ down[expert])
    return out


def _device_weights(device, gate, up, down):
    columns = bf4_module.split_gate_up_columns(gate, up)
    lo = device * bf4_module.SPLIT_LOCAL_INTERMEDIATE
    return columns[..., 2 * lo : 2 * lo + 320], down[:, lo : lo + 160, :]


def test_split_partials_sum_to_the_whole_experts():
    generator = torch.Generator().manual_seed(3)
    experts, rows = 12, 3
    gate, up, down = _whole_experts(experts, generator)
    hidden = torch.randn(rows, 2560, generator=generator)
    indices = torch.stack([torch.randperm(experts, generator=generator)[: moe_module.TOP_K] for _ in range(rows)])
    scores = torch.softmax(torch.randn(rows, moe_module.TOP_K, generator=generator), dim=-1)
    total = sum(
        moe_module.split_routed_reference(hidden, indices, scores, *_device_weights(device, gate, up, down))
        for device in range(4)
    )
    torch.testing.assert_close(total, _whole_reference(hidden, indices, scores, gate, up, down), rtol=1e-4, atol=1e-5)
