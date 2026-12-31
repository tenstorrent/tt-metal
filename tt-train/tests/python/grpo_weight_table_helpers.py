# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Shared helpers for disaggregated GRPO weight table and bridge device tests."""

from __future__ import annotations

import math
from typing import Any, Dict, Tuple

import torch
import ttnn

from ttml.trainers.grpo_trainer.remote_rollout import weight_table


def reassemble_slot_tensors_from_table(
    table: Any,
    slot_pad: Dict[str, ttnn.Tensor],
    *,
    slot: int,
    num_banks: int,
) -> Dict[str, torch.Tensor]:
    """Read back every chunk for ``slot`` from ``table`` and reconstruct each weight tensor."""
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
