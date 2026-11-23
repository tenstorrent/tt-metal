# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Which prefix slot holds each user's GDN recurrent state (QWEN38_SPEC_GDN_SCAN, tt/fused/gdn_verify.py).

A verify step with the scan writes the state after each input t of user b into slot t (slot 0: the live state the plain
decode uses, slots 1 .. k: the layer's ahead tensor). After the host accepts kept = a + 1 inputs, the state the next
pass starts from is in slot a: the host writes sel[b] = a into one small device tensor shared by every GDN layer (one
copy_host_to_device_tensor per step on the decode queue, as the commit masks), and the next pass's reader takes it from
there. Nothing is copied, so the recurrent state needs no snapshots and no commit.

Everything else reads the live state (slot 0) directly: plain decode (gdn_decode), prefill, the prefix cache. Before
any of it runs, Qwen38FlashNextModel.settle_gdn_slots moves each user's selected slot into slot 0 (gdn_verify with one
token of zeros, beta = g = 0: the step is the identity, h * exp(0) + k^T * 0) and writes sel = 0. The GDN asserts it is
settled where it reads the live state (pending).

A user that takes no input of a step (held) has beta = g = 0 on every input, so every slot gets its recurrent state
unchanged; its conv window stays only in the live slot (below), so its sel after the step is 0.

The conv window (K taps, the last K - 1 conv inputs and the current one) takes the same slot rule without copies of its
own: after a pass, the live window (Qwen38GatedDeltaNet._row_conv) holds the window after input 0 and the layer's conv
ahead rows (_conv_ahead) hold inputs 1 .. k. Stacked, [live taps 0 .. K - 1; inputs 1 .. k] is the pass's whole input
sequence E (E[t + j] = tap j of the window after input t), so the window after input t is rows t .. t + K - 1 of it.
The next pass (and settle) takes each user's start window from there with one exact one-hot matmul (conv_select: the
host builds it from sel, conv_selection_host), so the window shift for the accepted count costs no commit either. At
sel = 0 conv_select picks the live window itself: plain decode and prefill, which write only the live window, need
nothing more than sel = 0.
"""

import torch

import ttnn
from models.demos.qwen38_flash_next.tt.fused.gdn_verify import SEL_WIDTH
from models.demos.qwen38_flash_next.tt.slots import SlotDecodeInputs, chip_blocks


def selection_after_commit(kept, active):
    """kept int [rows, cols] (1 .. k + 1 inputs each user keeps), active bool [rows, cols] (the users that took the
    step) -> sel [rows, cols]: the slot of the state after the kept inputs; 0 for a held user (its conv window is only
    in the live slot, and every slot has its recurrent state)."""
    kept = torch.as_tensor(kept, dtype=torch.long)
    active = torch.as_tensor(active, dtype=torch.bool)
    assert bool((kept[active] >= 1).all()), f"kept {kept.tolist()}: every active user keeps at least its first input"
    return torch.where(active, kept - 1, torch.zeros_like(kept))


def selection_host_values(sel):
    """sel int [rows, cols] -> uint32 [rows, cols, 1, 1, 1, SEL_WIDTH]: chip (r, c) holds mesh row r's users' slots in
    elements 0 .. cols - 1 of its row (the GDN state is per mesh row: the row's users side by side), zeros after."""
    rows, cols = sel.shape
    assert cols <= SEL_WIDTH, f"{cols} users per mesh row, sel holds {SEL_WIDTH}"
    row = torch.zeros(rows, SEL_WIDTH, dtype=torch.int64)
    row[:, :cols] = sel
    return row[:, None, None, None, None, :].expand(rows, cols, 1, 1, 1, SEL_WIDTH).to(torch.int32).contiguous()


def conv_source_rows(taps, slots, cols):
    """Rows of a conv source [live taps 0 .. taps - 1; ahead inputs 1 .. slots - 1], cols users each (per chip)."""
    return (taps + slots - 1) * cols


def conv_selection_host(sel, taps, slots):
    """sel int [rows, cols] -> one-hot [rows, cols, 1, taps * cols, conv_source_rows] (chip (r, c): mesh row r's): row
    j * cols + b (tap j of user b's start window) picks source row (sel[b] + j) * cols + b, the tap j of the window
    after input sel[b] of the pass that wrote the source."""
    rows, cols = sel.shape
    select = torch.zeros(rows, taps * cols, conv_source_rows(taps, slots, cols))
    mesh_row, users = torch.arange(rows)[:, None], torch.arange(cols)[None, :]
    for j in range(taps):
        select[mesh_row, j * cols + users, (sel + j) * cols + users] = 1.0
    return select[:, None, None].expand(rows, cols, 1, *select.shape[1:]).contiguous()


def ple_selection_host(sel):
    """sel int [rows, cols] -> fp32 [rows, cols, cols, 1, 1, 1] (chip (r, c): mesh row r's users' sel in batch b, the
    PLE history's user dim; tt/ple_slots.py ple_start_history makes its 0 / 1 masks from it)."""
    rows, cols = sel.shape
    return sel.float()[:, None, :, None, None, None].expand(rows, cols, cols, 1, 1, 1).contiguous()


def own_selection_host(sel):
    """sel int [rows, cols] -> fp32 [rows, cols, 1, 1, 1, 1] (chip (r, c): its own user's sel, the QSA block sum's
    prefix slot: SlotQSAIndexer.verify_rows_projected)."""
    return sel.float()[:, :, None, None, None, None].contiguous()


class GdnSlotSelection:
    """The sel tensor of a model (uint32 ROW_MAJOR [1, 1, 1, SEL_WIDTH] per chip, DRAM), the conv window's one-hot
    select (bf16 TILE [1, taps * cols, conv_source_rows] per chip, conv_selection_host), the PLE history's per-user
    sel (fp32 TILE [cols, 1, 1, 1] per chip, ple_selection_host), the chip's own user's sel for the QSA block sum (fp32
    TILE [1, 1, 1, 1] per chip, own_selection_host) and their host copy. Shared by every GDN, PLE and attention layer:
    one sel per user for every per-user state."""

    def __init__(self, mesh, rows, cols, conv_taps):
        self.mesh, self.rows, self.cols, self.conv_taps = mesh, rows, cols, conv_taps
        self.slots = 1  # the slots every GDN layer has (1 + its ahead blocks); a write may not select beyond
        self.values = torch.zeros(rows, cols, dtype=torch.long)
        self._inputs = SlotDecodeInputs()  # one fixed tensor: traces read it where they were captured
        self.write(self.values)  # allocates it

    @property
    def tensor(self):
        return self._inputs.tensors["sel"]

    @property
    def conv_select(self):
        return self._inputs.tensors["conv_select"]

    @property
    def ple_sel(self):
        return self._inputs.tensors["ple_sel"]

    @property
    def own_sel(self):
        return self._inputs.tensors["own_sel"]

    @property
    def pending(self):
        """Whether a user's state is outside the live slot (settle before anything but a verify step reads it)."""
        return bool(self.values.any())

    def write(self, sel):
        """sel int [rows, cols], each in 0 .. slots - 1 (the kernels assert it; out of range would address outside the
        state tensors)."""
        sel = torch.as_tensor(sel, dtype=torch.long)
        assert tuple(sel.shape) == (self.rows, self.cols), f"sel {tuple(sel.shape)} for {self.rows}x{self.cols} users"
        assert bool(((sel >= 0) & (sel < self.slots)).all()), f"sel {sel.tolist()} outside 0..{self.slots - 1}"
        host = ttnn.from_torch(
            chip_blocks(selection_host_values(sel)),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=ttnn.ShardTensor2dMesh(self.mesh, mesh_shape=(self.rows, self.cols), dims=(0, 1)),
        )
        self._inputs.write(self.mesh, "sel", host)
        select = conv_selection_host(sel, self.conv_taps, self.slots)
        old = self._inputs.tensors.get("conv_select")
        if old is not None and tuple(old.shape)[-1] != select.shape[-1]:  # the slots grew (before any trace: prepare)
            ttnn.deallocate(self._inputs.tensors.pop("conv_select"))
        host_select = ttnn.from_torch(
            chip_blocks(select),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            mesh_mapper=ttnn.ShardTensor2dMesh(self.mesh, mesh_shape=(self.rows, self.cols), dims=(0, 1)),
        )
        self._inputs.write(self.mesh, "conv_select", host_select)
        host_ple = ttnn.from_torch(
            chip_blocks(ple_selection_host(sel)),
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            mesh_mapper=ttnn.ShardTensor2dMesh(self.mesh, mesh_shape=(self.rows, self.cols), dims=(0, 1)),
        )
        self._inputs.write(self.mesh, "ple_sel", host_ple)
        host_own = ttnn.from_torch(
            chip_blocks(own_selection_host(sel)),
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            mesh_mapper=ttnn.ShardTensor2dMesh(self.mesh, mesh_shape=(self.rows, self.cols), dims=(0, 1)),
        )
        self._inputs.write(self.mesh, "own_sel", host_own)
        self.values = sel.clone()

    def free(self):
        self._inputs.free()
