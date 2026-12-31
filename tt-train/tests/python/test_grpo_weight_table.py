# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Device tests for disaggregated GRPO weight staging and chunk address table export."""

from __future__ import annotations

import gc
import json
import math
from typing import Dict, Sequence, Tuple

import pytest
import torch
import ttml
import ttnn

from ttml.trainers.grpo_trainer.remote_rollout import weight_table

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
    tile: ttnn.Tile | None = None,
) -> Tuple[ttnn.Tensor, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    torch_dtype = torch.float32 if dtype == ttnn.float32 else torch.bfloat16
    host = torch.randn(tuple(shape), generator=gen, dtype=torch_dtype)
    kwargs = dict(
        dtype=dtype,
        layout=layout,
        device=device,
        memory_config=memory_config,
        mesh_mapper=ttnn.replicate_tensor_to_mesh_mapper(device),
    )
    if tile is not None:
        kwargs["tile"] = tile
    dev_t = ttnn.from_torch(host, **kwargs)
    return dev_t, host


def _slot_chunk_descriptors(
    table: ttnn.experimental.disaggregation.KvChunkAddressTable,
    slot_pad: Dict[str, ttnn.Tensor],
    *,
    slot: int,
    num_banks: int,
) -> list[Tuple[int, int, str, int, int, int]]:
    """Return ``[(cfg_id, pos, key, bank, rel_offset, size_bytes), ...]`` in table order."""
    tile_bytes = weight_table.BF16_TILE_BYTES
    ranges: list[Tuple[int, int, int, str]] = []
    for key in sorted(slot_pad.keys()):
        chip0 = ttnn.get_device_tensors(slot_pad[key])[0]
        base = int(chip0.buffer_address())
        padded = tuple(int(d) for d in chip0.padded_shape)
        num_tiles = math.prod(padded) // (weight_table.TILE_HEIGHT * weight_table.TILE_WIDTH)
        for bank in range(min(num_banks, num_tiles)):
            tiles_on_bank = (num_tiles - bank + num_banks - 1) // num_banks
            ranges.append((bank, base, base + tiles_on_bank * tile_bytes, key))

    out: list[Tuple[int, int, str, int, int, int]] = []
    for cfg_id in range(table.num_configs()):
        cfg = table.config(cfg_id)
        for pos in range(cfg.max_sequence_length):
            loc = table.lookup(layer=0, position=pos, slot=slot, config_id=cfg_id)
            bank = int(loc.noc_addr) >> 32
            offset = int(loc.noc_addr) & 0xFFFFFFFF
            matched = None
            for r_bank, r_start, r_end, r_key in ranges:
                if r_bank == bank and r_start <= offset and offset + int(loc.size_bytes) <= r_end:
                    matched = (r_key, offset - r_start)
                    break
            assert matched is not None, f"slot={slot} cfg={cfg_id} pos={pos}: outside all pads"
            out.append((cfg_id, pos, matched[0], bank, matched[1], int(loc.size_bytes)))
    return out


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


def test_validate_weight_tensor_checks_contract(expect_error):
    device = _device()

    good, _ = _make_bf16_tensor(device, (1, 1, 64, 64), seed=1)
    weight_table.validate_weight_tensor("w.good", good)

    bad_dtype, _ = _make_bf16_tensor(device, (1, 1, 64, 64), seed=2, dtype=ttnn.float32)
    with expect_error(ValueError, "bfloat16"):
        weight_table.validate_weight_tensor("w.dtype", bad_dtype)

    bad_layout, _ = _make_bf16_tensor(device, (1, 1, 64, 64), seed=3, layout=ttnn.ROW_MAJOR_LAYOUT)
    with expect_error(ValueError, "TILE_LAYOUT"):
        weight_table.validate_weight_tensor("w.layout", bad_layout)

    bad_mem, _ = _make_bf16_tensor(device, (1, 1, 64, 64), seed=4, memory_config=ttnn.L1_MEMORY_CONFIG)
    with expect_error(ValueError, "DRAM_MEMORY_CONFIG"):
        weight_table.validate_weight_tensor("w.mem", bad_mem)

    bad_tile, _ = _make_bf16_tensor(device, (1, 1, 32, 32), seed=5, tile=ttnn.Tile((16, 32)))
    with expect_error(ValueError, "32x32 tiles"):
        weight_table.validate_weight_tensor("w.tile", bad_tile)


def test_allocate_weight_pads_validates_inputs_before_allocation(expect_error):
    device = _device()

    with expect_error(ValueError, "num_slots"):
        weight_table.allocate_weight_pads([{"key": "w", "shape": [1, 1, 32, 32]}], device, num_slots=0)

    with expect_error(ValueError, "devices must be non-empty"):
        weight_table.allocate_weight_pads([{"key": "w", "shape": [1, 1, 32, 32]}], [], num_slots=1)

    with expect_error(ValueError, "manifest must be non-empty"):
        weight_table.allocate_weight_pads([], device, num_slots=1)

    with expect_error(ValueError, "duplicate key"):
        weight_table.allocate_weight_pads(
            [{"key": "w", "shape": [1, 1, 32, 32]}, {"key": "w", "shape": [1, 1, 32, 32]}],
            device,
        )

    with expect_error(ValueError, "unknown dtype"):
        weight_table.allocate_weight_pads([{"key": "w", "shape": [1, 1, 32, 32], "dtype": "NO_SUCH"}], device)

    with expect_error(ValueError, "bfloat16"):
        weight_table.allocate_weight_pads([{"key": "w", "shape": [1, 1, 32, 32], "dtype": "FLOAT32"}], device)

    with expect_error(ValueError, "TILE_LAYOUT"):
        weight_table.allocate_weight_pads([{"key": "w", "shape": [1, 1, 32, 32], "layout": "ROW_MAJOR"}], device)

    with expect_error(ValueError, "positive ints"):
        weight_table.allocate_weight_pads([{"key": "w", "shape": [1, 1, 0, 32]}], device)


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
    num_tiles = (640 // weight_table.TILE_HEIGHT) * (1952 // weight_table.TILE_WIDTH)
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


def test_build_weight_chunk_table_readback_and_protobuf_roundtrip(tmp_path):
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
    table, summary = weight_table.build_weight_chunk_table(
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
    # Atomic write must not leave stray temp files alongside the exported protobuf.
    assert [p.name for p in tmp_path.iterdir()] == ["weights.pb"]
    assert len(summary.layout_digest) == 64

    # Slot 0 and slot 1 must assign the exact same (key, bank, pad_relative_offset, size) to every (cfg_id, pos).
    slot0_desc = _slot_chunk_descriptors(restored, slots[0], slot=0, num_banks=num_banks)
    slot1_desc = _slot_chunk_descriptors(restored, slots[1], slot=1, num_banks=num_banks)
    assert slot0_desc == slot1_desc

    for key in specs:
        assert not torch.equal(expected_by_slot[0][key], expected_by_slot[1][key])

    for slot_idx in range(2):
        reconstructed = _reassemble_slot_tensors_from_table(
            restored,
            slots[slot_idx],
            slot=slot_idx,
            num_banks=num_banks,
        )
        for key in specs:
            assert torch.equal(reconstructed[key], expected_by_slot[slot_idx][key]), (slot_idx, key)


def test_build_weight_chunk_table_submeshes_override_and_custom_max_chunk():
    device = _device()
    manifest = [{"key": "w.weight", "shape": [1, 1, 128, 256]}]
    slots = weight_table.allocate_weight_pads(manifest, [device], num_slots=2)
    assert isinstance(slots[0]["w.weight"], list)
    assert len(slots[0]["w.weight"]) == 1

    table, summary = weight_table.build_weight_chunk_table(
        slots,
        devices=[device],
        host_name="worker-1",
        mesh_id_override=7,
        max_chunk_bytes=6 * 1024,
    )
    assert summary.num_slots == 2
    assert all(tb <= 6 * 1024 for tb, _ in summary.tier_chunk_counts)
    assert 6 * 1024 in {tb for tb, _ in summary.tier_chunk_counts}
    orig = device.get_fabric_node_id(ttnn.MeshCoordinate(0, 0))
    overridden = ttnn.FabricNodeId(ttnn.MeshId(7), int(orig.chip_id))
    assert table.get_host(overridden) == "worker-1"
    loc = table.lookup(layer=0, position=0, slot=0, config_id=0)
    assert list(table.get_device_group(loc.device_group_index).fabric_node_ids) == [overridden]

    # Single-tile tier (2048 B max) works too.
    _, summary_2k = weight_table.build_weight_chunk_table(
        slots,
        devices=[device],
        host_name="worker-1",
        max_chunk_bytes=weight_table.BF16_TILE_BYTES,
    )
    assert [tb for tb, _ in summary_2k.tier_chunk_counts] == [weight_table.BF16_TILE_BYTES]


def test_weight_table_layout_digest_detects_shape_swap_and_bank_mismatch(expect_error):
    device = _device()
    manifest_a = [
        {"key": "a.weight", "shape": [1, 1, 32, 32]},
        {"key": "b.weight", "shape": [1, 1, 32, 64]},
    ]
    manifest_b = [
        {"key": "a.weight", "shape": [1, 1, 32, 64]},
        {"key": "b.weight", "shape": [1, 1, 32, 32]},
    ]
    slots_a1 = weight_table.allocate_weight_pads(manifest_a, device, num_slots=1)
    slots_a2 = weight_table.allocate_weight_pads(manifest_a, device, num_slots=1)
    slots_b = weight_table.allocate_weight_pads(manifest_b, device, num_slots=1)

    _, sum_a1 = weight_table.build_weight_chunk_table(slots_a1, devices=device, host_name="trainer-0")
    _, sum_a2 = weight_table.build_weight_chunk_table(slots_a2, devices=device, host_name="rollout-0")
    _, sum_b = weight_table.build_weight_chunk_table(slots_b, devices=device, host_name="rollout-0")

    # Different DRAM allocations with identical logical/padded layout must produce identical digests.
    assert sum_a1.layout_digest == sum_a2.layout_digest
    weight_table.verify_matching_weight_table_layout(sum_a1.layout_digest, sum_a2.layout_digest)

    # Swapping 32x32 and 32x64 preserves aggregate chunk counts (3 x 2 KiB) but must change layout_digest.
    assert sum_a1.tier_chunk_counts == sum_b.tier_chunk_counts
    assert sum_a1.layout_digest != sum_b.layout_digest
    with expect_error(RuntimeError, "layout digest mismatch"):
        weight_table.verify_matching_weight_table_layout(sum_a1.layout_digest, sum_b.layout_digest)

    # 8 vs 12 DRAM banks on (1, 1, 32, 1536) both yield 24 x 4 KiB chunks, yet map different tiles per chunk.
    digest_8 = weight_table.compute_weight_table_layout_digest(
        [("w", (1, 1, 32, 1536), (1, 1, 32, 1536))],
        num_dram_banks=8,
    )
    digest_12 = weight_table.compute_weight_table_layout_digest(
        [("w", (1, 1, 32, 1536), (1, 1, 32, 1536))],
        num_dram_banks=12,
    )
    assert digest_8 != digest_12
    with expect_error(RuntimeError, "layout digest mismatch"):
        weight_table.verify_matching_weight_table_layout(digest_8, digest_12)

    with expect_error(RuntimeError, "missing canonical weight table layout digest"):
        weight_table.verify_matching_weight_table_layout(digest_8, "")


def test_build_weight_chunk_table_rejects_bad_inputs(expect_error):
    device = _device()
    t_32x32, _ = _make_bf16_tensor(device, (1, 1, 32, 32), seed=30)
    t_32x32_b, _ = _make_bf16_tensor(device, (1, 1, 32, 32), seed=31)
    t_32x96, _ = _make_bf16_tensor(device, (1, 1, 32, 96), seed=32)
    t_16x32, _ = _make_bf16_tensor(device, (1, 1, 16, 32), seed=33)

    with expect_error(ValueError, "positive multiple of 2048"):
        weight_table.build_weight_chunk_table(
            [{"w": t_32x32}], devices=device, host_name="worker-0", max_chunk_bytes=1000
        )

    with expect_error(ValueError, "slot_pads must be non-empty"):
        weight_table.build_weight_chunk_table([], devices=device, host_name="worker-0")

    with expect_error(ValueError, "devices must be non-empty"):
        weight_table.build_weight_chunk_table([{"w": t_32x32}], devices=[], host_name="worker-0")

    with expect_error(ValueError, "duplicate FabricNodeId"):
        weight_table.build_weight_chunk_table(
            [{"w": [t_32x32, t_32x32_b]}], devices=[device, device], host_name="worker-0"
        )

    with expect_error(RuntimeError, "mesh tensors for 1 devices"):
        weight_table.build_weight_chunk_table([{"w": [t_32x32, t_32x32_b]}], devices=[device], host_name="worker-0")

    with expect_error(ValueError, "slot 1 keys differ"):
        weight_table.build_weight_chunk_table(
            [{"w0": t_32x32}, {"w1": t_32x32_b}], devices=device, host_name="worker-0"
        )

    # Swapping shapes between keys across slots preserves aggregate tier counts but must fail.
    with expect_error(ValueError, "shape/padded_shape"):
        weight_table.build_weight_chunk_table(
            [{"a": t_32x32, "b": t_32x96}, {"a": t_32x96, "b": t_32x32_b}],
            devices=device,
            host_name="worker-0",
        )

    # Same padded_shape (1, 1, 32, 32) but different logical shape across slots must fail.
    with expect_error(ValueError, "shape/padded_shape"):
        weight_table.build_weight_chunk_table(
            [{"a": t_16x32}, {"a": t_32x32}],
            devices=device,
            host_name="worker-0",
        )


def test_submesh_validation_rejects_bad_replicas(fresh_device_mesh, expect_error):
    with fresh_device_mesh((1, 2), ("dp", "tp"), what="weight_table 1x2 submeshes"):
        parent = _device()
        submeshes = parent.create_submeshes(ttnn.MeshShape(1, 1))
        try:
            sm0, sm1 = submeshes[0], submeshes[1]
            sm0_32x32, _ = _make_bf16_tensor(sm0, (1, 1, 32, 32), seed=50)
            sm1_32x96, _ = _make_bf16_tensor(sm1, (1, 1, 32, 96), seed=51)
            sm1_32x32_a, _ = _make_bf16_tensor(sm1, (1, 1, 32, 32), seed=52)
            sm1_32x32_b, _ = _make_bf16_tensor(sm1, (1, 1, 32, 32), seed=53)

            # Passing a tensor from sm0 under sm1's slot must fail device ownership validation.
            with expect_error(ValueError, "tensor resides on device"):
                weight_table.build_weight_chunk_table(
                    [{"w": [sm0_32x32, sm0_32x32]}], devices=[sm0, sm1], host_name="mesh-0"
                )

            # Mismatched shape across replicas in the same slot must fail.
            with expect_error(ValueError, "shape/padded_shape"):
                weight_table.build_weight_chunk_table(
                    [{"w": [sm0_32x32, sm1_32x96]}], devices=[sm0, sm1], host_name="mesh-0"
                )

            # Misaligned buffer addresses across chips in the same replicated group must fail.
            misaligned_sm1 = (
                sm1_32x32_b if int(sm1_32x32_b.buffer_address()) != int(sm0_32x32.buffer_address()) else sm1_32x32_a
            )
            assert int(misaligned_sm1.buffer_address()) != int(sm0_32x32.buffer_address())
            with expect_error(RuntimeError, "replicated DRAM pads must align"):
                weight_table.build_weight_chunk_table(
                    [{"w": [sm0_32x32, misaligned_sm1]}], devices=[sm0, sm1], host_name="mesh-0"
                )
        finally:
            sm0_32x32 = sm1_32x96 = sm1_32x32_a = sm1_32x32_b = misaligned_sm1 = None
            sm0 = sm1 = None
            for sm in submeshes:
                ttnn.close_mesh_device(sm)
            submeshes = None
            gc.collect()


def test_replicated_multi_chip_mesh_and_sharded_rejection(fresh_device_mesh, expect_error):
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
        with expect_error(ValueError, "not fully replicated"):
            weight_table.validate_weight_tensor("w.sharded", sharded)

        src, expected = _make_bf16_tensor(device, (1, 1, 64, 128), seed=40)
        manifest = weight_table.extract_weight_manifest({"w": src})
        slots = weight_table.allocate_weight_pads(manifest, device, num_slots=1)
        ttnn.copy(src, slots[0]["w"])
        ttnn.synchronize_device(device)

        table, summary = weight_table.build_weight_chunk_table(slots, devices=device, host_name="mesh-0")
        assert summary.num_tensors == 1

        node0 = device.get_fabric_node_id(ttnn.MeshCoordinate(0, 0))
        node1 = device.get_fabric_node_id(ttnn.MeshCoordinate(0, 1))
        loc0 = table.lookup(layer=0, position=0, slot=0, config_id=0)
        group_nodes = list(table.get_device_group(loc0.device_group_index).fabric_node_ids)
        assert set((int(n.mesh_id), int(n.chip_id)) for n in group_nodes) == {
            (int(node0.mesh_id), int(node0.chip_id)),
            (int(node1.mesh_id), int(node1.chip_id)),
        }
        assert table.get_host(node0) == "mesh-0"
        assert table.get_host(node1) == "mesh-0"

        chip0, chip1 = ttnn.get_device_tensors(slots[0]["w"])
        assert int(chip0.buffer_address()) == int(chip1.buffer_address())
        assert torch.equal(ttnn.to_torch(chip1), expected)

        reconstructed = _reassemble_slot_tensors_from_table(
            table,
            slots[0],
            slot=0,
            num_banks=weight_table._num_dram_banks(device),
        )
        assert torch.equal(reconstructed["w"], expected)


def test_weight_table_sharded_1d_and_2d_placements_and_mesh_validation(fresh_device_mesh, expect_error):
    with fresh_device_mesh((1, 2), ("dp", "tp"), what="weight_table sharded 1x2"):
        device = _device()
        full = torch.randn((1, 1, 64, 128), dtype=torch.bfloat16)

        # 1-D ShardTensorToMesh on a 2-D (1, 2) mesh must uncollapse to [None, 3] and emit 2 distinct DeviceGroups.
        t_1d = ttnn.from_torch(
            full,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensorToMesh(device, dim=3),
        )
        manifest_1d = weight_table.extract_weight_manifest({"w": t_1d}, allow_sharded=True)
        assert manifest_1d[0]["shape"] == [1, 1, 64, 64]
        assert manifest_1d[0]["global_shape"] == [1, 1, 64, 128]
        assert manifest_1d[0]["shard_dims"] == [None, 3]

        pads_1d = weight_table.allocate_weight_pads(manifest_1d, device, num_slots=1)
        ttnn.copy(t_1d, pads_1d[0]["w"])
        ttnn.synchronize_device(device)
        table_1d, sum_1d = weight_table.build_weight_chunk_table(
            pads_1d, devices=device, host_name="mesh-0", allow_sharded=True
        )

        # Collect distinct device groups across all positions in tier 0: must be 2 single-chip groups, NOT 1 collapsed group.
        node0 = device.get_fabric_node_id(ttnn.MeshCoordinate(0, 0))
        node1 = device.get_fabric_node_id(ttnn.MeshCoordinate(0, 1))
        seen_groups = set()
        for pos in range(sum_1d.tier_chunk_counts[0][1]):
            loc = table_1d.lookup(layer=0, position=pos, slot=0, config_id=0)
            g_nodes = tuple(
                (int(n.mesh_id), int(n.chip_id))
                for n in table_1d.get_device_group(loc.device_group_index).fabric_node_ids
            )
            seen_groups.add(g_nodes)
        assert seen_groups == {
            ((int(node0.mesh_id), int(node0.chip_id)),),
            ((int(node1.mesh_id), int(node1.chip_id)),),
        }

        # 2-D ShardTensor2dMesh with identical layout must produce identical manifest & layout_digest.
        t_2d = ttnn.from_torch(
            full,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensor2dMesh(device, mesh_shape=(1, 2), dims=(None, 3)),
        )
        manifest_2d = weight_table.extract_weight_manifest({"w": t_2d}, allow_sharded=True)
        assert manifest_2d == manifest_1d
        pads_2d = weight_table.allocate_weight_pads(manifest_2d, device, num_slots=1)
        _, sum_2d = weight_table.build_weight_chunk_table(
            pads_2d, devices=device, host_name="mesh-0", allow_sharded=True
        )
        assert sum_2d.layout_digest == sum_1d.layout_digest

        # Mismatched global_shape vs mesh_shape must fail upfront in allocate_weight_pads.
        bad_manifest = [dict(manifest_1d[0], global_shape=[1, 1, 64, 512])]
        with expect_error(ValueError, "global_shape"):
            weight_table.allocate_weight_pads(bad_manifest, device, num_slots=1)

        # Wrong shard_dims length for mesh_shape or out-of-range shard_dim must fail upfront.
        with expect_error(ValueError, "does not match mesh_shape"):
            weight_table.allocate_weight_pads(
                [dict(manifest_1d[0], shard_dims=[None, 3, 2])], device, num_slots=1
            )
        with expect_error(ValueError, "out of range"):
            weight_table.allocate_weight_pads(
                [dict(manifest_1d[0], shard_dims=[None, 9])], device, num_slots=1
            )

        # Mismatched shard placement across slots (sharded slot 0 vs replicated slot 1) must fail.
        t_rep, _ = _make_bf16_tensor(device, (1, 1, 64, 64), seed=77)
        with expect_error(ValueError, "shard groups"):
            weight_table.build_weight_chunk_table(
                [{"w": t_1d}, {"w": t_rep}],
                devices=device,
                host_name="mesh-0",
                allow_sharded=True,
            )


def test_allocate_weight_pads_rejects_sharded_manifest_on_single_device_mesh(expect_error):
    device = _device()
    with expect_error(ValueError, "global_shape"):
        weight_table.allocate_weight_pads(
            [
                {"key": "a", "shape": [1, 1, 32, 32]},
                {
                    "key": "b",
                    "shape": [1, 1, 64, 64],
                    "shard_dims": [None, 3],
                    "global_shape": [1, 1, 64, 128],
                },
            ],
            device,
            num_slots=1,
        )
    with expect_error(ValueError, "does not match mesh_shape"):
        weight_table.allocate_weight_pads(
            [{"key": "b", "shape": [1, 1, 64, 64], "shard_dims": [None, 3, 2]}],
            device,
            num_slots=1,
        )
    with expect_error(ValueError, "non-sharded manifest global_shape"):
        weight_table.allocate_weight_pads(
            [{"key": "b", "shape": [1, 1, 64, 64], "global_shape": [1, 1, 64, 128]}],
            device,
            num_slots=1,
        )


def test_weight_table_allow_row_major(expect_error):
    device = _device()
    rm_ok = ttnn.from_torch(
        torch.randn((1, 1, 16, 64), dtype=torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    with expect_error(ValueError, "TILE_LAYOUT"):
        weight_table.validate_weight_tensor("rm", rm_ok, allow_row_major=False)

    manifest = weight_table.extract_weight_manifest({"rm": rm_ok}, allow_row_major=True)
    assert manifest[0]["layout"] == "ROW_MAJOR"
    pads = weight_table.allocate_weight_pads(manifest, device, num_slots=1, allow_row_major=True)
    _, summary = weight_table.build_weight_chunk_table(pads, devices=device, host_name="host-0", allow_row_major=True)
    assert summary.total_bytes == 16 * 64 * 2
    assert summary.layout_digest

    rm_unaligned = ttnn.from_torch(
        torch.randn((1, 1, 4, 16), dtype=torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    with expect_error(ValueError, "64B-aligned"):
        weight_table.validate_weight_tensor("rm_bad", rm_unaligned, allow_row_major=True)
