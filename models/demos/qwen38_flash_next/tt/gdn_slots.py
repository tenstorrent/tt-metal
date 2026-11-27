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
from models.demos.qwen38_flash_next.tt.slots import (
    DECODE_CQ,
    DecodePack,
    SlotDecodeInputs,
    chip_blocks,
    packed_host_tensor,
)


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


def selection_pack(cols, taps, slots):
    """The DecodePack of one selection write (GdnSlotSelection.write): sel (uint32, the GDN kernels' row), conv (the
    one-hot conv_selection_host of the chip, fp32 bits, row-major [taps * cols, conv_source_rows]), ple (the mesh row's
    users' sel, fp32 bits) and own (the chip's own user's sel, fp32 bits)."""
    return DecodePack(
        {"sel": SEL_WIDTH, "conv": taps * cols * conv_source_rows(taps, slots, cols), "ple": cols, "own": 1}
    )


def selection_pack_values(sel, taps, slots):
    """sel int [rows, cols] -> {field: [rows, cols, width]} of selection_pack: the same values the four tensors of
    GdnSlotSelection hold (selection_host_values, conv_selection_host, ple_selection_host, own_selection_host), each
    chip's flattened in row-major order."""
    rows, cols = sel.shape
    return {
        "sel": selection_host_values(sel).reshape(rows, cols, SEL_WIDTH),
        "conv": conv_selection_host(sel, taps, slots).reshape(rows, cols, -1),
        "ple": ple_selection_host(sel).reshape(rows, cols, cols),
        "own": own_selection_host(sel).reshape(rows, cols, 1),
    }


class GdnSlotSelection:
    """The sel tensor of a model (uint32 ROW_MAJOR [1, 1, 1, SEL_WIDTH] per chip, DRAM), the conv window's one-hot
    select (bf16 TILE [1, taps * cols, conv_source_rows] per chip, conv_selection_host), the PLE history's per-user
    sel (fp32 TILE [cols, 1, 1, 1] per chip, ple_selection_host), the chip's own user's sel for the QSA block sum (fp32
    TILE [1, 1, 1, 1] per chip, own_selection_host) and their host copy. Shared by every GDN, PLE and attention layer:
    one sel per user for every per-user state.

    A write is one host-to-device write of a packed row (selection_pack) that the device unpacks into the four tensors
    (_unpack_device: slices, layout changes, bitcasts, copies in place; exact). Once capture_trace has run, the unpack
    is a trace replay (not waited for); before, it runs eagerly. The first write at a slot count allocates the four
    tensors with one write each (the unpack copies into them)."""

    def __init__(self, mesh, rows, cols, conv_taps):
        self.mesh, self.rows, self.cols, self.conv_taps = mesh, rows, cols, conv_taps
        self.slots = 1  # the slots every GDN layer has (1 + its ahead blocks); a write may not select beyond
        self.values = torch.zeros(rows, cols, dtype=torch.long)
        self._inputs = SlotDecodeInputs()  # fixed tensors: traces read them where they were captured
        self._pack = None  # selection_pack of the allocated tensors' slot count
        self._trace = None  # the unpack trace (capture_trace)
        self._trace_temps = []  # the trace's intermediates, kept: no later allocation may take their addresses
        self.writes = 0  # host-to-device writes made
        self._unpacked = False  # the unpack has run eagerly at the allocated slot count (its programs compiled)
        self.write(self.values)  # allocates them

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

    def _host(self, values, dtype, layout):
        return ttnn.from_torch(
            chip_blocks(values),
            dtype=dtype,
            layout=layout,
            mesh_mapper=ttnn.ShardTensor2dMesh(self.mesh, mesh_shape=(self.rows, self.cols), dims=(0, 1)),
        )

    def _allocate(self, sel):
        """The four tensors at the current slot count, written one by one (allocates them), and the packed row."""
        assert self._trace is None, f"selection tensors for {self.slots} slots after the unpack trace was captured"
        for name in ("conv_select", "packed"):  # their widths follow the slot count
            if name in self._inputs.tensors:
                ttnn.deallocate(self._inputs.tensors.pop(name))
        self._pack = selection_pack(self.cols, self.conv_taps, self.slots)
        self._unpacked = False
        RM, TILE = ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT
        self._inputs.write(self.mesh, "sel", self._host(selection_host_values(sel), ttnn.uint32, RM))
        select = conv_selection_host(sel, self.conv_taps, self.slots)
        self._inputs.write(self.mesh, "conv_select", self._host(select, ttnn.bfloat16, TILE))
        self._inputs.write(self.mesh, "ple_sel", self._host(ple_selection_host(sel), ttnn.float32, TILE))
        self._inputs.write(self.mesh, "own_sel", self._host(own_selection_host(sel), ttnn.float32, TILE))
        self.writes += 4

    def write(self, sel):
        """sel int [rows, cols], each in 0 .. slots - 1 (the kernels assert it; out of range would address outside the
        state tensors). One packed write, then the unpack (replayed when captured), both on DECODE_CQ in order."""
        sel = torch.as_tensor(sel, dtype=torch.long)
        assert tuple(sel.shape) == (self.rows, self.cols), f"sel {tuple(sel.shape)} for {self.rows}x{self.cols} users"
        assert bool(((sel >= 0) & (sel < self.slots)).all()), f"sel {sel.tolist()} outside 0..{self.slots - 1}"
        fresh = self._pack is None or self._pack.width != selection_pack(self.cols, self.conv_taps, self.slots).width
        if fresh:
            self._allocate(sel)
        host = packed_host_tensor(self.mesh, self._pack.host(selection_pack_values(sel, self.conv_taps, self.slots)))
        self._inputs.write(self.mesh, "packed", host)
        self.writes += 1
        if self._trace is not None:
            ttnn.execute_trace(self.mesh, self._trace, cq_id=DECODE_CQ, blocking=False)
        elif not fresh:  # fresh: the four tensors were just written with these values
            for t in self._unpack_device():
                ttnn.deallocate(t)
            self._unpacked = True
        self.values = sel.clone()

    def _unpack_device(self):
        """Device: the packed row into the four tensors, in place (ttnn.copy into them) -> the intermediates (the
        caller frees them, or keeps them for a trace). Exact: slices, layout changes, bitcasts of the packed bits, a
        bf16 typecast of 0 / 1 values."""
        pack, packed, t = self._pack, self._inputs.tensors["packed"], self._inputs.tensors
        temps = []

        def own(x):
            temps.append(x)
            return x

        def reshape(x, shape):  # a view shares its source's buffer and is freed with it
            out = ttnn.reshape(x, shape)
            if out.buffer_address() != x.buffer_address():
                temps.append(out)
            return out

        F32 = ttnn.float32
        tiled = own(ttnn.to_layout(packed, ttnn.TILE_LAYOUT))  # field offsets are tile aligned (PACK_ALIGN)
        ttnn.copy(own(pack.field(packed, "sel")), t["sel"])
        ttnn.copy(own(ttnn.bitcast(own(pack.field(tiled, "own")), F32)), t["own_sel"])
        ple = own(ttnn.bitcast(own(pack.field(tiled, "ple")), F32))  # [1, 1, 1, cols]
        ttnn.copy(reshape(ple, tuple(t["ple_sel"].shape)), t["ple_sel"])
        rows_out = self.conv_taps * self.cols
        conv = reshape(own(pack.field(packed, "conv")), (1, 1, rows_out, -1))  # row-major bits [taps * cols, source]
        conv = own(ttnn.bitcast(own(ttnn.to_layout(conv, ttnn.TILE_LAYOUT)), F32))
        conv = own(ttnn.typecast(conv, ttnn.bfloat16))  # exact: 0 / 1
        ttnn.copy(reshape(conv, tuple(t["conv_select"].shape)), t["conv_select"])
        return temps

    def capture_trace(self):
        """Capture the unpack as a trace (once; before it, write runs it eagerly, which compiles its programs: the
        model's prepare_gdn_scan settles, so it has run before any capture). The slot count is fixed from here."""
        if self._trace is not None:
            return
        assert self._unpacked, "the unpack has not run eagerly yet (compile it before the capture)"
        self._trace = ttnn.begin_trace_capture(self.mesh, cq_id=DECODE_CQ)
        try:
            self._trace_temps = self._unpack_device()
        finally:
            ttnn.end_trace_capture(self.mesh, self._trace, cq_id=DECODE_CQ)

    def release_trace(self):
        if self._trace is not None:
            ttnn.release_trace(self.mesh, self._trace)
            self._trace = None
        for x in self._trace_temps:
            ttnn.deallocate(x)
        self._trace_temps = []

    def free(self):
        self.release_trace()
        self._inputs.free()
