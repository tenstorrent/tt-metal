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

A user that takes no input of a step (held) has beta = g = 0 on every input, so every slot gets its state unchanged and
any sel is right for it.
"""

import torch

import ttnn
from models.demos.qwen38_flash_next.tt.fused.gdn_verify import SEL_WIDTH
from models.demos.qwen38_flash_next.tt.slots import SlotDecodeInputs, chip_blocks


def selection_after_commit(kept):
    """kept int [rows, cols] (1 .. k + 1 inputs each user keeps; a user without inputs: any) -> sel [rows, cols]: the
    slot of the state after the kept inputs."""
    kept = torch.as_tensor(kept, dtype=torch.long)
    assert bool((kept >= 1).all()), f"kept {kept.tolist()}: every user keeps at least its first input"
    return kept - 1


def selection_host_values(sel):
    """sel int [rows, cols] -> uint32 [rows, cols, 1, 1, 1, SEL_WIDTH]: chip (r, c) holds mesh row r's users' slots in
    elements 0 .. cols - 1 of its row (the GDN state is per mesh row: the row's users side by side), zeros after."""
    rows, cols = sel.shape
    assert cols <= SEL_WIDTH, f"{cols} users per mesh row, sel holds {SEL_WIDTH}"
    row = torch.zeros(rows, SEL_WIDTH, dtype=torch.int64)
    row[:, :cols] = sel
    return row[:, None, None, None, None, :].expand(rows, cols, 1, 1, 1, SEL_WIDTH).to(torch.int32).contiguous()


class GdnSlotSelection:
    """The sel tensor of a model (uint32 ROW_MAJOR [1, 1, 1, SEL_WIDTH] per chip, DRAM) and its host copy."""

    def __init__(self, mesh, rows, cols):
        self.mesh, self.rows, self.cols = mesh, rows, cols
        self.slots = 1  # the slots every GDN layer has (1 + its ahead blocks); a write may not select beyond
        self.values = torch.zeros(rows, cols, dtype=torch.long)
        self._inputs = SlotDecodeInputs()  # one fixed tensor: traces read it where they were captured
        self.write(self.values)  # allocates it

    @property
    def tensor(self):
        return self._inputs.tensors["sel"]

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
        self.values = sel.clone()

    def free(self):
        self._inputs.free()
