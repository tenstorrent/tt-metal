# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``gdn_commit`` (b2-gdn, F-GDN / F-MTP): the per-round commit of the naive per-user-advance MTP round (V2) for EVERY GDN layer in ONE program.

Today (``GdnShard.commit``) every GDN layer runs four stock programs after the verify: three in-place ``ttnn.where`` over the conv ring (roles
``a, b, c <- b, c, w1`` for a lane that advanced 1, ``c, w1, w2`` for one that advanced 2) and one ``ttnn.where(m1s, snap, state)`` over the
recurrent state (a lane that advanced 1 goes back to the S1 snapshot): 31 us per layer, 1.4 / 1.77 / 2.58 ms per round at B = 4 / 8 / 16.
This program does all 30 layers at once:

* ring (BRISC): per (layer, tile page) read ``b, c, w1, w2``, take the 32 B face rows of the lanes that advanced 2 from the next role
  (``a' = b <- c``, ``b' = c <- w1``, ``c' = w1 <- w2``), write ``a', b', c'``; 30 x 64 pages over the cores, double buffered;
* state (NCRISC): per (layer, lane, head) of the lanes that advanced 1 only, copy the 64 KB ``snap`` item into ``state`` (DRAM to DRAM through L1,
  16 KB chunks, double buffered).  The cost is the rejected lanes: B = 4 at alpha 0.75 about 30 x 8 x 1 x 128 KB = 31 MB; a double-slot ``sel`` flip
  (``gdn_step2``) would make this free, see RESULT.md "F-GDN".

No compute kernel, no semaphores, no cross-core and no cross-RISC communication (every unit touches pages no other unit touches): the audit
questions are the addressing and the in-place order, both transcribed in ``tests/gdn_commit_model.py`` and checked against the ``where`` chain.

``table`` (uint32 row-major ``[1, 1, 1, 32 + 8 * layers]``, DRAM, replicated): word ``l`` < 32 = 1 if lane ``l`` advanced 2 (0 = advanced 1, also the
padding lanes), then per layer ``a, b, c, w1, w2, snap, state`` buffer addresses and one unused word.  The flags are rewritten every round
(``GdnCommit.set_accept``, host to device copy, outside any trace), the addresses once; the program bakes only the table's address.

UNRUN ON A DEVICE.  Off by default: ``QWEN4_GDN_COMMIT=1`` turns it on in the V2 round (``MtpV2Model``); ``tests/perf/gdn/commit_smoke.py`` is the
lone smoke (one chip, rows 4 / 16 / 32, bit-exact against the ``where`` chain, then a trace replay for the time).  Needs the p3 head-major sharded
state (``QWEN4_GDN_P3=1``, the default).  Static L1: 2 x 2 KB table scratch + 16 KB ring scratch + 2 chunks (32 KB at 16 KB) per core =
``l1_bytes()`` (52 KB), against the model's 770 KB CB budget.
"""

from __future__ import annotations

import os

import numpy as np
import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b import gdn_dims as D

from .. import program as fp

NAME = "gdn_commit"
KERNEL = "commit.cpp"
ENV = "QWEN4_GDN_COMMIT"
HEADS, HEAD_DIM, QKV_WIDTH = D.HEADS, D.HEAD_DIM, D.QKV_WIDTH
PAGES = QKV_WIDTH // 32  # tile pages (one tile row) of a ring tensor
LANE_WORDS, LAYER_WORDS = 32, 8  # table: flags, then (a, b, c, w1, w2, snap, state, unused) per layer
W_A, W_B, W_C, W_W1, W_W2, W_SNAP, W_STATE = range(7)
BF16_TILE, FP32_TILE, FACE_BYTES, HALF_ROW_BYTES = 2048, 4096, 512, 32
ITEM_TILES = 16  # fp32 tiles of one (head, lane) state item
ITEM_BYTES = ITEM_TILES * FP32_TILE
CHUNK = int(
    os.environ.get("QWEN4_GDN_COMMIT_CHUNK", "16384")
)  # state chunk (bytes): a whole number of tiles, divides the item
TABLE_SCRATCH = 2048  # bytes of the per-RISC table copy: LANE_WORDS + LAYER_WORDS * layers <= 512 words
CB_TABLE_RING, CB_TABLE_STATE, CB_RING, CB_STATE = 0, 1, 2, 3  # the kernel's cb ids (cb_table = COMMIT_ROLE)
RING_SETS, RING_PAGES_PER_SET = 2, 4
UINT32, BF16, FP32 = ttnn.uint32, ttnn.bfloat16, ttnn.float32
ADDRESS_LIMIT = (
    1 << 32
)  # the device reads the table words as uint32 (commit.cpp ``tw``); a BH DRAM bank is 4 GiB, so every real buffer address is below this


def enabled() -> bool:
    return os.environ.get(ENV, "0") == "1"


# ---- the kernel's arithmetic, transcribed (tests/gdn_commit_model.py runs these against the ``where`` chain) ------------------------------
def table_words(layers: int) -> int:
    return LANE_WORDS + LAYER_WORDS * layers


def address_words(addresses) -> np.ndarray:
    """The host table's int32 words of uint32 ``addresses``: the same 32 bits (two's-complement view), which the device reads back as uint32.
    An address of 2 GiB or more (a DRAM pool of tens of GB allocated before these buffers) is a negative word here; below 2 GiB the words are the addresses unchanged.
    """
    return np.asarray(addresses, dtype=np.uint32).view(np.int32)


def row_offset(lane: int, half: int) -> int:
    """Byte offset of the 32 B face row (left half 0 / right half 1) of ``lane`` in a bf16 32 x 32 tile page."""
    return ((lane >> 4) * 2 + half) * FACE_BYTES + (lane & 15) * HALF_ROW_BYTES


def item_page(head: int, lane: int, rows: int) -> int:
    """First fp32 tile page of the (head, lane) item of the head-major ``[HEADS, rows, 128, 128]`` state (16 tiles = 64 KB, contiguous in one bank)."""
    return (head * rows + lane) * ITEM_TILES


def ring_units(layers: int, cores: int, core: int) -> list[tuple[int, int]]:
    """(layer, page) units of ``core``: unit ``u = core, core + cores, ...`` of ``layers * PAGES``."""
    return [(u // PAGES, u % PAGES) for u in range(core, layers * PAGES, cores)]


def state_units(flags, rows: int, layers: int, cores: int, core: int) -> list[tuple[int, int, int]]:
    """(layer, lane, head) units of ``core``: the k-th (layer-major, then lane, then head) item of a lane with ``flags[lane] == 0`` goes to core ``k % cores``."""
    rejected = [lane for lane in range(rows) if int(flags[lane]) == 0]
    mine, k = [], 0
    for layer in range(layers):
        for lane in rejected:
            for head in range(HEADS):
                if k == core:
                    mine.append((layer, lane, head))
                k += 1
                if k == cores:
                    k = 0
    return mine


def max_state_units(layers: int, rows: int, cores: int) -> int:
    """Upper bound of ``len(state_units)`` over cores and flags (every lane rejected): the size of the kernel's per-core array."""
    return -(-layers * rows * HEADS // cores)


def l1_bytes() -> int:
    """Static CB bytes of one core: two table copies, the ring scratch (two sets of b, c, w1, w2) and two state chunks."""
    return 2 * TABLE_SCRATCH + RING_SETS * RING_PAGES_PER_SET * BF16_TILE + 2 * CHUNK


def _state_memory_config(rows, mesh):
    """The layout the kernel's page math assumes (one head per DRAM bank, shard ``[rows * 128, 128]``): ``gdn_step.state_memory_config``."""
    from .. import gdn_step as gs

    return gs.state_memory_config(rows, mesh)


def _check_chunk():
    if CHUNK % FP32_TILE or ITEM_BYTES % CHUNK:
        raise ValueError(f"QWEN4_GDN_COMMIT_CHUNK {CHUNK} must be a multiple of {FP32_TILE} and divide {ITEM_BYTES}")


def _is_dram(t) -> bool:
    return t.memory_config().buffer_type == ttnn.BufferType.DRAM


class GdnCommit:
    """The batched commit of the GDN layers ``shards`` (``GdnShard`` after ``enable_v2``: ``ring`` a, b, c, w1; ``w2``, ``snap``, ``state``).

    ``set_accept(acc)`` uploads the round's flags; ``run()`` launches the program (traceable: nothing but the table's address is baked).
    """

    def __init__(self, shards, mesh):
        _check_chunk()
        shards = list(shards)
        if not shards:
            raise ValueError("gdn_commit needs at least one GDN layer")
        self.shards, self.mesh, self.layers = shards, mesh, len(shards)
        self.rows = shards[0].rows
        if not 1 <= self.rows <= 32:
            raise ValueError(f"gdn_commit serves one tile of lanes, got {self.rows}")
        if table_words(self.layers) * 4 > TABLE_SCRATCH:
            raise ValueError(f"{self.layers} layers do not fit the {TABLE_SCRATCH} B table scratch")
        self._validate()
        words = table_words(self.layers)
        self._host = np.zeros(words, dtype=np.int32)
        self._addresses = [self._layer_addresses(s) for s in shards]
        self._check_unique_and_u32(self._addresses)
        for layer, a in enumerate(self._addresses):
            self._host[LANE_WORDS + LAYER_WORDS * layer : LANE_WORDS + LAYER_WORDS * layer + 7] = address_words(a)
        self.max_address = max(a for row in self._addresses for a in row)
        self.max_dram_address = max(
            (a for s, row in zip(shards, self._addresses) for t, a in zip(self._buffers(s), row) if _is_dram(t)),
            default=0,
        )
        self.table = ttnn.from_torch(
            torch.from_numpy(self._host).reshape(1, 1, 1, words),
            dtype=UINT32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )
        self.work = fp.split_work(self.layers * PAGES, mesh)
        self.cores = len(self.work)
        self._io = [self.table]
        for s in shards:
            self._io += [*s.ring, s.w2, s.snap, s.state]
        self._program = None
        self._checked = False

    # ---- validation -------------------------------------------------------------------------------------------------------------------
    def _validate(self):
        ref = self.shards[0]
        for i, s in enumerate(self.shards):
            if s.rows != self.rows:
                raise ValueError(f"layer {i}: rows {s.rows} != {self.rows}")
            if len(s.ring) != 4:
                raise ValueError(f"layer {i}: needs the four ring tensors a, b, c, w1")
            for name, t in (*(("ring", r) for r in s.ring), ("w2", s.w2)):
                if tuple(t.shape) != (1, 1, self.rows, QKV_WIDTH) or t.dtype != BF16 or t.layout != ttnn.TILE_LAYOUT:
                    raise ValueError(
                        f"layer {i}: {name} must be bf16 tile [1, 1, {self.rows}, {QKV_WIDTH}], got {t.shape} {t.dtype}"
                    )
            want = _state_memory_config(self.rows, self.mesh)
            for name, t in (("state", s.state), ("snap", s.snap)):
                if (
                    tuple(t.shape) != (HEADS, self.rows, HEAD_DIM, HEAD_DIM)
                    or t.dtype != FP32
                    or not t.memory_config().is_sharded()
                ):
                    raise ValueError(
                        f"layer {i}: {name} must be the head-major sharded [{HEADS}, {self.rows}, 128, 128] fp32 state "
                        f"(QWEN4_GDN_P3=1), got {t.shape} {t.dtype}"
                    )
                if (
                    t.memory_config() != want
                ):  # audit L2: the kernel's page_of() and the one-chunk-one-bank argument need exactly this layout
                    raise ValueError(
                        f"layer {i}: {name} layout {t.memory_config()} is not the head-major DRAM layout {want} "
                        f"(gdn_step.state_memory_config)"
                    )
            same = lambda a, b: fp.accessor_args(a) == fp.accessor_args(b)  # noqa: E731
            if not all(same(r, ref.ring[0]) for r in s.ring):
                raise ValueError(f"layer {i}: ring tensors a, b, c, w1 must share layer 0's layout (one accessor)")
            if not same(s.w2, ref.w2):
                raise ValueError(f"layer {i}: w2 layout differs from layer 0")
            if not same(s.state, ref.state) or not same(s.snap, ref.state):
                raise ValueError(f"layer {i}: state / snap must share layer 0's sharded layout")
            buffers = [*s.ring, s.w2, s.snap, s.state]
            keys = {(str(t.memory_config().buffer_type), t.buffer_address()) for t in buffers}
            if len(keys) != len(buffers):  # a written buffer aliasing a read one would be a race no semaphore guards
                raise ValueError(
                    f"layer {i}: two of the seven buffers (a, b, c, w1, w2, snap, state) are the same buffer"
                )

    @staticmethod
    def _layer_addresses(s) -> list[int]:
        a, b, c, w1 = (r.buffer_address() for r in s.ring)
        return [a, b, c, w1, s.w2.buffer_address(), s.snap.buffer_address(), s.state.buffer_address()]

    @staticmethod
    def _buffers(s):
        return (*s.ring, s.w2, s.snap, s.state)

    def _check_unique_and_u32(self, addresses):
        """Audit M2 / L1: the ``7 * layers`` buffers are distinct buffers (a layer-to-layer alias would be a silent race nothing guards) and every address fits the
        table's uint32 words (``0 <= a < 1 << 32``: the host words are the int32 view of the same bits, the device reads them as uint32; a wrapped address would be
        a silent wrong write).  Addresses of 2 GiB and more are legal: a paged KV pool of tens of GB allocated first puts the later buffers (``snap``, ``w2``) there.
        """
        keys = [
            (str(t.memory_config().buffer_type), a)
            for s, row in zip(self.shards, addresses)
            for t, a in zip(self._buffers(s), row)
        ]
        if len(set(keys)) != len(keys):
            raise ValueError(
                f"gdn_commit: {len(keys) - len(set(keys))} of the {len(keys)} layer buffers share an address"
            )
        lo, hi = min(a for row in addresses for a in row), max(a for row in addresses for a in row)
        if lo < 0 or hi >= ADDRESS_LIMIT:
            raise ValueError(
                f"gdn_commit: a buffer address does not fit the uint32 table words (min {lo:#x}, max {hi:#x}, bound {ADDRESS_LIMIT:#x})"
            )

    def address_report(self) -> dict:
        """INFO for the boot log (JSON-able): the table's highest address and, when the allocator view answers, the DRAM bytes per bank (``dram_hw_est`` = allocator base + allocated per bank: the
        top of a compact bottom-up heap, an estimate under fragmentation) and the free / largest free block per bank (the headroom for what is allocated later).
        """
        rep = dict(max_addr=f"{self.max_address:#x}", max_dram_addr=f"{self.max_dram_address:#x}")
        try:
            mv = ttnn.get_memory_view(self.mesh, ttnn.BufferType.DRAM)
            base = int(ttnn.get_allocator_base_address(self.mesh, ttnn.BufferType.DRAM))
            rep.update(
                dram_base=base,
                dram_alloc_per_bank=int(mv.total_bytes_allocated_per_bank),
                dram_hw_est=base + int(mv.total_bytes_allocated_per_bank),
                dram_free_per_bank=int(mv.total_bytes_free_per_bank),
                dram_largest_free_per_bank=int(mv.largest_contiguous_bytes_free_per_bank),
            )
        except Exception as e:  # diagnostics only: an allocator view that does not answer never fails the build
            rep["dram_view"] = f"unavailable ({type(e).__name__})"
        return rep

    def boot_check(self) -> dict:
        """``address_report`` plus a readback of the device table against the host words on every shard (``table_matches``): the first table with addresses of 2 GiB and more, and the verdict_advance path never
        re-uploads it (only ``set_accept`` does).  A mismatch raises; a readback that does not answer is reported (``table_ok``), not fatal.
        """
        rep = self.address_report()
        try:
            ok = self.table_matches()
        except Exception as e:  # diagnostics only
            rep["table_ok"] = f"unreadable ({type(e).__name__})"
            return rep
        rep["table_ok"] = all(ok)
        if not all(ok):
            raise RuntimeError(
                f"gdn_commit: the device table differs from the host words on shard(s) {[i for i, g in enumerate(ok) if not g]} (max address {self.max_address:#x})"
            )
        return rep

    def table_matches(self):
        """Read the device table back (every shard of the mesh) and compare with the host words: one bool per shard."""
        got = ttnn.to_torch(self.table, mesh_composer=ttnn.ConcatMeshToTensor(self.mesh, dim=0))
        got = got.reshape(-1, len(self._host)).to(torch.int64) & 0xFFFFFFFF
        want = torch.from_numpy(self._host.astype(np.int64) & 0xFFFFFFFF)
        return [bool(torch.equal(g, want)) for g in got]

    def check_addresses(self):
        """The table's addresses still name the layers' buffers (a deallocated and reallocated tensor would move them): raises otherwise."""
        for layer, s in enumerate(self.shards):
            now = self._layer_addresses(s)
            if now != self._addresses[layer]:
                raise RuntimeError(
                    f"gdn_commit: layer {layer} buffers moved since the table was built: {self._addresses[layer]} -> {now}"
                )
        self._checked = True

    # ---- per round --------------------------------------------------------------------------------------------------------------------
    def set_accept(self, acc, check=True):
        """Flags of the round: ``acc`` [rows] (nonzero / True = the lane advanced 2).  Host to device copy; not traced.  Re-verifies the buffer addresses (``check=False``: the caller already ran ``check_addresses`` this round)."""
        acc = np.asarray(acc)
        if acc.shape != (self.rows,):
            raise ValueError(f"accept flags must be [{self.rows}], got {acc.shape}")
        if check:
            self.check_addresses()  # audit M2: every round, not only the first launch (about 210 host calls)
        self._host[: self.rows] = (acc != 0).astype(np.int32)
        self._upload()

    def _upload(self):
        host = ttnn.from_torch(
            torch.from_numpy(self._host.copy()).reshape(1, 1, 1, -1), dtype=UINT32, layout=ttnn.ROW_MAJOR_LAYOUT
        )
        ttnn.copy_host_to_device_tensor(host, self.table)

    def run(self):
        """Launch the program (one per round, after the last layer's mixer).  The first call also verifies the buffer addresses."""
        if not self._checked:
            self.check_addresses()
        if self._program is None:
            self._program = self._build_program()
        return fp.run_program(self._io, self._program)

    # ---- the program ------------------------------------------------------------------------------------------------------------------
    def _build_program(self):
        ref = self.shards[0]
        cores = fp.core_set(self.work)
        cta = [
            self.rows,
            self.layers,
            self.cores,
            CHUNK,
            max_state_units(self.layers, self.rows, self.cores),
            HEADS,
            PAGES,
        ]
        for t in (ref.ring[0], ref.w2, ref.state, self.table):
            cta.extend(fp.accessor_args(t))
        rta = [(w.core, [i, self.table.buffer_address()]) for i, w in enumerate(self.work)]
        source = fp.kernel_source(NAME, KERNEL)
        reader = fp.reader_kernel(source, cores, cta, rta, defines=[("COMMIT_ROLE", "1")])  # NCRISC: state
        writer = fp.writer_kernel(source, cores, cta, rta, defines=[("COMMIT_ROLE", "0")])  # BRISC: ring
        cbs = [
            fp.cb_descriptor(CB_TABLE_RING, UINT32, TABLE_SCRATCH, 1, cores),
            fp.cb_descriptor(CB_TABLE_STATE, UINT32, TABLE_SCRATCH, 1, cores),
            fp.cb_descriptor(CB_RING, BF16, BF16_TILE, RING_SETS * RING_PAGES_PER_SET, cores),
            fp.cb_descriptor(CB_STATE, FP32, CHUNK, 2, cores),
        ]
        return fp.program_descriptor([reader, writer], cbs)


def reference_commit(layers, flags):
    """The ``where`` chain on host tensors: ``layers`` = list of dicts ``a b c w1 w2`` ([rows, 2048]) and ``snap state`` ([HEADS, rows, 128, 128]);
    returns the new ``a, b, c`` and ``state`` per layer.  ``flags`` [rows]: nonzero = the lane advanced 2."""
    adv = torch.as_tensor(np.asarray(flags) != 0)
    out = []
    for t in layers:
        m = adv.reshape(-1, 1)
        a = torch.where(m, t["c"], t["b"])
        b = torch.where(m, t["w1"], t["c"])
        c = torch.where(m, t["w2"], t["w1"])
        state = torch.where(adv.reshape(1, -1, 1, 1), t["state"], t["snap"])
        out.append(dict(a=a, b=b, c=c, state=state))
    return out
