# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""K-G (D-715): export the five Dflash2 target taps of the verify round into persistent device buffers.  Default OFF: nothing here runs unless ``install`` was called (``QWEN4_DFL_TAPS=1`` + ``install_from_env``).

What is a tap (iface I3, ``dfl/iface.py``): tap i (i = 0..4) of the draft's ``target_layer_ids = (19, 23, 27, 31, 35)`` is

  A (default, ``post_next_hc_mix``)  the ``block`` returned by ``hc_read("attn")`` of layer k + 1 (read layers 20, 24, 28, 32, 36): the tensor the layer-(k+1) attention norm / mixer is handed;
  B (``layer_output_mean``)          the mean over the 4 HC streams of the residual after layer k's last ``hc_write("mlp")`` = the residual the SAME read call returns (with the absorbed chain it is ``R'``,
                                     the write folded into the read; without it the ``R`` passed in).

Both are taken in ONE place, ``HcChain.read`` (``hc_chain.py``), which the plain decode body (``model.py``), the V2 round (``mtp_v2.py``) and the later wide round share; this file is the only place that knows which one.
The prefill hook ``prefill/g0_tap.py`` (``G0Tap.a``: tap k = layer li - 1 of the ``hc_read("attn")`` block of layer li; ``G0Tap.b``: tap k = the mean after ``hc_write("mlp")`` of layer k) is the cross-check:
``tap_slot(li, "attn") == i  <=>  TAP_TARGET_LAYERS[i] == li - 1``  (tests/test_dfl_taps_no_device.py).  There is no off-by-one: the plan's "20/24/28/32/36" are read layers, "19/23/27/31/35" the target ids.

Mechanism (the program-count / cost decision, DFLASH2_PLAN s3.8): one ``ttnn.copy(block, slot_i)`` per tap (5 programs per round, ~6-10 us each in a trace, ``[E]`` 0.03-0.05 ms) into 5 persistent ``[1, 1, 32, 2048]`` bf16 TILE DRAM
tensors (655,360 B in all = I3's byte count; ``ttnn.copy`` needs equal shapes, so I3's single ``[5, 32, 2048]`` is five slots: a consumer ``ttnn.concat``s them, or runs fc as 5 accumulating matmuls, or uses ``stacked_host``).
The copy runs right after the read and BEFORE the mixer is handed the block (in-order queue: the mixer may reuse / free the block afterwards; the block of a GDN layer is the in-projection's L1 width-shard, copy's TensorAccessor reader takes it).
Alternative kept in reserve: a second output of the 105-core ``gr_read`` (0 extra programs, ~2 us; each of the 64 workers writes its block tile c to the tap slot too, new ``HR_TAP`` define + runtime arg) if G-G1 measures the copies above 0.05 ms.
Row r of a slot = row r of the verify round (compact layout ``j B + u``); padded rows and rejected-draft rows are written too (never read as context).
"""
from __future__ import annotations

import os

import torch

import ttnn

from .dfl import iface

ENV = "QWEN4_DFL_TAPS"
SOURCE_ENV = "QWEN4_DFL_TAP_SOURCE"  # "A" (default) | "B": the hidden_source switch, read once at ``install``
ROWS = iface.TILE_ROWS
HIDDEN = iface.HIDDEN

_ACTIVE = None


def tap_slot(layer_index: int, which: str, source: str = "A") -> int | None:
    """The tap slot a ``HcChain.read(layer, which, R)`` of layer ``layer_index`` feeds, or None.  A and B are both taken at the read of layer k + 1 (B from the residual that read returns)."""
    if which != "attn":
        return None
    try:
        return iface.TAP_READ_LAYERS.index(int(layer_index))
    except ValueError:
        return None


class Taps:
    """The persistent TAPS buffer: ``slots[i]`` = tap i ``[1, 1, 32, 2048]`` bf16 TILE DRAM, replicated, allocated here (before any trace capture) and written by ``ttnn.copy`` in place (stable address)."""

    def __init__(self, mesh, source: str = "A", rows: int = ROWS):
        if source not in ("A", "B"):
            raise ValueError(f"{SOURCE_ENV} must be A or B, got {source!r}")
        if rows % ROWS:
            raise ValueError(f"taps rows {rows}: whole {ROWS}-row tiles")
        self.mesh, self.source, self.rows, self.tiles = mesh, source, rows, rows // ROWS
        rep = ttnn.ReplicateTensorToMesh(mesh)
        # K-V (D-796): a multi-tile round keeps ``slots[i]`` = [1, 1, rows, 2048] (what the drafter reads) and, per tap, the earlier tiles' blocks in ``stage`` until the last tile's block completes the slot
        self.stage = None
        if self.tiles > 1:
            self.stage = [
                [
                    ttnn.from_torch(
                        torch.zeros(1, 1, ROWS, HIDDEN),
                        dtype=ttnn.bfloat16,
                        layout=ttnn.TILE_LAYOUT,
                        device=mesh,
                        memory_config=ttnn.DRAM_MEMORY_CONFIG,
                        mesh_mapper=rep,
                    )  # fmt: skip
                    for _ in range(self.tiles - 1)
                ]
                for _ in range(iface.NUM_TAPS)
            ]
        self.slots = [
            ttnn.from_torch(
                torch.zeros(1, 1, rows, HIDDEN),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=mesh,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=rep,
            )
            for _ in range(iface.NUM_TAPS)
        ]
        self.written = 0  # programs this object enqueued (eager + capture), for the tests

    def record(self, layer, which: str, block, R, tile: int = 0) -> None:
        """Called by ``HcChain.read`` after the read: ``block`` = the read's block, ``R`` = the residual the read returned.  ``tile`` (K-V, multi-tile round): the 32-row tile the block is, in order 0 .. tiles - 1."""
        i = tap_slot(getattr(layer, "index", -1), which, self.source)
        if i is None:
            return
        src = block
        if (
            self.source == "B"
        ):  # ponytail: 2 programs per tap (stream mean + copy), unmeasured on chip; A is the default
            src = ttnn.mean(R, dim=1, keepdim=True)
        if self.tiles == 1:
            ttnn.copy(src, self.slots[i])
        elif tile < self.tiles - 1:
            ttnn.copy(src, self.stage[i][tile])
        else:  # the last tile completes the slot: [stage tiles | this tile] -> the persistent [1, 1, rows, 2048] slot (in place)
            full = ttnn.concat([*self.stage[i], src], dim=2)
            ttnn.copy(full, self.slots[i])
            ttnn.deallocate(full)
        self.written += 1
        if src is not block:
            ttnn.deallocate(src)

    def read_host(self, device: int = 0) -> torch.Tensor:
        """``[5, 32, 2048]`` bf16 of one chip's copy (replicated: every chip holds the same rows)."""
        return torch.stack(
            [ttnn.to_torch(ttnn.get_device_tensors(s)[device]).reshape(self.rows, HIDDEN) for s in self.slots]
        )

    stacked_host = read_host


def install(mesh, source: str | None = None, rows: int = ROWS) -> Taps:
    """Allocate the buffer and arm ``HcChain``.  Call BEFORE the first trace capture of the verify round (the chain reads ``active()`` when the stage body runs)."""
    global _ACTIVE
    _ACTIVE = Taps(mesh, source or os.environ.get(SOURCE_ENV, "A"), rows)
    return _ACTIVE


def install_from_env(mesh, rows: int = ROWS) -> Taps | None:
    """``QWEN4_DFL_TAPS=1`` -> ``install``; unset -> None (the default: no buffer, no program, byte-identical).  ``rows`` = the compact rows of the round (K-V: 64)."""
    return install(mesh, None, rows) if os.environ.get(ENV) == "1" else None


def active() -> Taps | None:
    return _ACTIVE


def uninstall() -> None:
    global _ACTIVE
    _ACTIVE = None
