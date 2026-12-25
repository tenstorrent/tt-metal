# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``gdn_commit`` PAGES (T-2026-12-24): the per-round commit of a W-row verify round (``adv`` = 1 .. W rows)
for EVERY GDN layer in ONE program, over the PER-PAGE tensors the serial / rows-scan round already owns.

The rows-scan round (``QWEN4_GDN_ROWS_SCAN=1``) writes the same per-page roles ``A B C W1 .. W_W`` and
snapshots ``S1 .. S(W-1)`` that ``GdnShard.enable_vk`` allocates (``mixer_rows_scan``), so it cannot use
K-B1's stacked ``GdnCommitWide`` (``ring_stack`` + a dense slab are K-A's chunk layout).  It therefore fell
back to ``GdnShard.commit_vk`` -- a ``where`` chain of ``3 + 3 (k - 1)`` ring ops + ``k`` fp32 state ops PER
LAYER: measured on one chip (``tests/perf/commit/rows_scan_commit_bench.py``) 3.9 ms at k = 3 and 9.1 ms at
k = 7 for 30 layers, against 0.46 ms for one program.  That regression (~+3.5 ms of a ~19 ms round) is why the
fused GDN's 1.42-1.53x isolated speedup did not show up in serving.

This program is the same arithmetic as the shipped ``commit.cpp`` generalised from "advanced 1 or 2" to
``adv`` 1 .. W, with one address word per role page (no stack, no stride): the scan keeps writing exactly what
it writes today, and no tensor is re-laid-out.  Kernels: ``kernels/commit_pages.cpp``.

Data movement only: no compute kernel, no semaphores, no mailboxes, no multicast, no CB credits (the CBs are
plain L1 scratch: reserve_back once, never pushed).  Every unit reads and writes pages no other unit touches.

``table`` (uint32 row-major ``[1, 1, 1, 32 + (2 W + 3) * layers]``, DRAM, replicated): word ``lane`` < 32 =
the lane's advance (``0`` = idle); then per layer the ``W + 3`` role addresses ``seq[0 .. W + 2]``, the
``W - 1`` snapshot addresses ``S1 .. S(W-1)`` and the state address.  The lane words are rewritten every round
(``set_adv``, host to device copy, outside any trace), the addresses once; the program bakes only the table's
address.

UNRUN ON A DEVICE at first commit.  Off by default: ``QWEN4_GDN_COMMIT_PAGES=1``; the rows-scan wiring in
``MtpWideModel._make_committer`` is the only caller.  Static L1: ``l1_bytes(W)`` (16 KB at W = 8 with 4 KB of
table scratch), against the model's 770 KB CB budget.
"""

from __future__ import annotations

import os

import numpy as np
import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b import gdn_dims as D

from .. import program as fp

NAME = "gdn_commit"
KERNEL = "commit_pages.cpp"
ENV = "QWEN4_GDN_COMMIT_PAGES"
HEADS, HEAD_DIM, QKV_WIDTH = D.HEADS, D.HEAD_DIM, D.QKV_WIDTH
PAGES = QKV_WIDTH // 32  # tile pages of one role page
LANE_WORDS = 32
BF16_TILE, FP32_TILE, FACE_BYTES, HALF_ROW_BYTES = 2048, 4096, 512, 32
ITEM_TILES = 16
ITEM_BYTES = ITEM_TILES * FP32_TILE
CHUNK = int(
    os.environ.get("QWEN4_GDN_COMMIT_CHUNK", "16384")
)  # state chunk (bytes): a whole number of tiles, divides the item
TABLE_SCRATCH = 4096  # bytes of the per-RISC table copy: 32 + 19 layers <= 1024 words at W = 8
MAX_W = 8
CB_TABLE_RING, CB_TABLE_STATE, CB_RING, CB_STATE = 0, 1, 2, 3
UINT32, BF16, FP32 = ttnn.uint32, ttnn.bfloat16, ttnn.float32
ADDRESS_LIMIT = 1 << 32  # the device reads the table words as uint32; a BH DRAM bank is 4 GiB


def enabled() -> bool:
    return os.environ.get(ENV, "0") == "1"


def disabled() -> bool:
    """The rows-scan round's own commit: pages is the DEFAULT inside ``QWEN4_GDN_ROWS_SCAN=1`` (the ``commit_vk``
    fallback it replaces is a 3.9x / 7.7x slower ``where`` chain on the served tile, measured), so only an explicit
    ``QWEN4_GDN_COMMIT_PAGES=0`` turns it off.  The stock round never reaches this module."""
    return os.environ.get(ENV, "1") == "0"


# ---- the kernel's arithmetic, transcribed (checked against the ``where`` chain by the bench) ---------------
def layer_words(W: int) -> int:
    return 2 * W + 3


def table_words(W: int, layers: int) -> int:
    return LANE_WORDS + layer_words(W) * layers


def w_seq(W: int) -> int:
    return 0


def w_snap(W: int) -> int:
    return W + 3


def w_state(W: int) -> int:
    return 2 * W + 2


def ring_set_pages(W: int) -> int:
    """L1 pages of one ring set: the roles seq[1 .. W + 2] = B, C, W1 .. W_W (A is a destination only)."""
    return W + 2


def l1_bytes(W: int) -> int:
    return 2 * TABLE_SCRATCH + 2 * ring_set_pages(W) * BF16_TILE + 2 * CHUNK


def row_offset(lane: int, half: int) -> int:
    """Byte offset of the 32 B face row (left half 0 / right half 1) of ``lane`` in a bf16 32 x 32 tile page."""
    return ((lane >> 4) * 2 + half) * FACE_BYTES + (lane & 15) * HALF_ROW_BYTES


def item_page(head: int, lane: int, rows: int) -> int:
    """First fp32 tile page of the (head, lane) item of the head-major ``[HEADS, rows, 128, 128]`` snapshot / state."""
    return (head * rows + lane) * ITEM_TILES


def max_state_units(layers: int, rows: int, cores: int) -> int:
    """Upper bound of the kernel's per-core state array over lanes and advances (every lane copies)."""
    return -(-layers * rows * HEADS // cores)


def lane_adv(word: int, W: int) -> int:
    """The kernel's view of a lane word: ``min(word, W)`` (0 = idle, garbage => the full accept)."""
    return word if word < W else W


def ring_units(layers: int, cores: int, core: int) -> list[tuple[int, int]]:
    """(layer, page) units of ``core``: unit ``u = core, core + cores, ...`` of ``layers * PAGES``."""
    return [(u // PAGES, u % PAGES) for u in range(core, layers * PAGES, cores)]


def state_units(words, rows: int, W: int, layers: int, cores: int, core: int) -> list[tuple[int, int, int]]:
    """(layer, lane, head) units of ``core``: layer-major, then copying lane, then head, item ``i % cores``."""
    copying = [lane for lane in range(rows) if 1 <= lane_adv(int(words[lane]), W) < W]
    mine, i = [], 0
    for layer in range(layers):
        for lane in copying:
            for head in range(HEADS):
                if i == core:
                    mine.append((layer, lane, head))
                i += 1
                if i == cores:
                    i = 0
    return mine


def _state_memory_config(rows, mesh):
    from .. import gdn_step as gs

    return gs.state_memory_config(rows, mesh)


def _check_chunk():
    if CHUNK % FP32_TILE or ITEM_BYTES % CHUNK:
        raise ValueError(f"QWEN4_GDN_COMMIT_CHUNK {CHUNK} must be a multiple of {FP32_TILE} and divide {ITEM_BYTES}")


def _is_dram(t) -> bool:
    return t.memory_config().buffer_type == ttnn.BufferType.DRAM


class GdnCommitPages:
    """The batched commit of the GDN layers ``shards`` (``GdnShard`` with ``enable_vk``: ``ring`` A B C W1, ``wk``
    W2 .. W_W, ``snaps`` S1 .. S(W-1), ``state``).

    ``set_adv(adv)`` uploads the round's per-lane advance (1 .. W, 0 = idle); ``run()`` launches the program
    (traceable: nothing but the table's address is baked).
    """

    def __init__(self, shards, mesh, W: int):
        _check_chunk()
        if not 2 <= W <= MAX_W:
            raise ValueError(f"gdn_commit pages: W must be 2 .. {MAX_W}, got {W}")
        shards = list(shards)
        if not shards:
            raise ValueError("gdn_commit pages needs at least one GDN layer")
        self.shards, self.mesh, self.layers, self.W = shards, mesh, len(shards), W
        self.rows = shards[0].rows
        if not 1 <= self.rows <= 32:
            raise ValueError(f"gdn_commit pages serves one tile of lanes, got {self.rows}")
        words = table_words(W, self.layers)
        if words * 4 > TABLE_SCRATCH:
            raise ValueError(f"{self.layers} layers at W = {W} need {words * 4} B of table, scratch is {TABLE_SCRATCH}")
        self._validate()
        padded = words + (-words % 8)  # 32 B multiple: the device page size is the exact word count
        self._host = np.zeros(padded, dtype=np.int32)
        self._addresses = [self._layer_addresses(s) for s in shards]
        self._check_unique_and_u32(self._addresses)
        for layer, a in enumerate(self._addresses):
            base = LANE_WORDS + layer_words(W) * layer
            self._host[base : base + len(a)] = np.asarray(a, dtype=np.uint32).view(np.int32)
        self.max_address = max(a for row in self._addresses for a in row)
        self.max_dram_address = max(
            (a for s, row in zip(shards, self._addresses) for t, a in zip(self._buffers(s), row) if _is_dram(t)),
            default=0,
        )
        self.table = ttnn.from_torch(
            torch.from_numpy(self._host).reshape(1, 1, 1, padded),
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
            self._io += [*self._roles(s), *s.snaps, s.state]
        self._program = None
        self._checked = False

    # ---- validation -----------------------------------------------------------------------------------------
    def _rings(self, s) -> list:
        """``A B C W1``: the four ``ring`` pages (``GdnShard.__init__``'s ``aux`` = L1)."""
        if len(s.ring) != 4:
            raise ValueError(f"layer needs the four per-page ring tensors a, b, c, w1, got {len(s.ring)}")
        return list(s.ring)

    def _wks(self, s) -> list:
        """``W2 .. W_W``: the ``W - 1`` ``wk`` pages (``enable_vk``: DRAM), a DIFFERENT layout from the ring."""
        wk = list(s.wk)[: self.W - 1]
        if len(wk) != self.W - 1:
            raise ValueError(f"layer needs {self.W - 1} write roles W2 .. W_{self.W}, got {len(wk)}")
        return wk

    def _roles(self, s) -> list:
        """``seq = [A, B, C, W1 .. W_W]``: the W + 3 per-page role tensors of the round."""
        return [*self._rings(s), *self._wks(s)]

    def _buffers(self, s) -> list:
        return [*self._roles(s), *s.snaps, s.state]

    def _validate(self):
        ref = self.shards[0]
        for i, s in enumerate(self.shards):
            if s.rows != self.rows:
                raise ValueError(f"layer {i}: rows {s.rows} != {self.rows}")
            if len(s.ring) != 4:
                raise ValueError(f"layer {i}: needs the four per-page ring tensors a, b, c, w1")
            if len(s.snaps) != self.W - 1:
                raise ValueError(f"layer {i}: needs {self.W - 1} snapshots S1 .. S{self.W - 1}, got {len(s.snaps)}")
            for name, t in zip(("A", "B", "C", "W1"), self._rings(s)):
                if tuple(t.shape) != (1, 1, self.rows, QKV_WIDTH) or t.dtype != BF16 or t.layout != ttnn.TILE_LAYOUT:
                    raise ValueError(
                        f"layer {i}: ring role {name} must be bf16 tile [1, 1, {self.rows}, {QKV_WIDTH}], got {t.shape} {t.dtype}"
                    )
            for name, t in zip((f"W{j}" for j in range(2, self.W + 1)), self._wks(s)):
                if tuple(t.shape) != (1, 1, self.rows, QKV_WIDTH) or t.dtype != BF16 or t.layout != ttnn.TILE_LAYOUT:
                    raise ValueError(
                        f"layer {i}: write role {name} must be bf16 tile [1, 1, {self.rows}, {QKV_WIDTH}], got {t.shape} {t.dtype}"
                    )
            want = _state_memory_config(self.rows, self.mesh)
            for name, t in (("state", s.state), *(("snap", n) for n in s.snaps)):
                if (
                    tuple(t.shape) != (HEADS, self.rows, HEAD_DIM, HEAD_DIM)
                    or t.dtype != FP32
                    or not t.memory_config().is_sharded()
                ):
                    raise ValueError(
                        f"layer {i}: {name} must be the head-major sharded [{HEADS}, {self.rows}, 128, 128] fp32 state "
                        f"(QWEN4_GDN_P3=1), got {t.shape} {t.dtype}"
                    )
                if t.memory_config() != want:
                    raise ValueError(
                        f"layer {i}: {name} layout {t.memory_config()} is not the head-major DRAM layout {want} "
                        f"(gdn_step.state_memory_config)"
                    )
            same = lambda a, b: fp.accessor_args(a) == fp.accessor_args(b)  # noqa: E731
            if not all(same(r, ref.ring[0]) for r in self._rings(s)):
                raise ValueError(f"layer {i}: the ring roles A B C W1 must share layer 0's ring layout (one accessor)")
            if not all(same(r, ref.wk[0]) for r in self._wks(s)):
                raise ValueError(
                    f"layer {i}: the write roles W2 .. W_{self.W} must share layer 0's wk layout (one accessor)"
                )
            if not same(s.state, ref.state) or not all(same(n, ref.state) for n in s.snaps):
                raise ValueError(f"layer {i}: state / snaps must share layer 0's sharded layout")
            buffers = self._buffers(s)
            keys = {(str(t.memory_config().buffer_type), t.buffer_address()) for t in buffers}
            if len(keys) != len(buffers):  # a written buffer aliasing a read one would be a race no semaphore guards
                raise ValueError(f"layer {i}: two of the role / snapshot / state buffers are the same buffer")

    def _layer_addresses(self, s) -> list[int]:
        # roles seq[0 .. W + 2], then snaps S1 .. S(W - 1), then the live state
        return [t.buffer_address() for t in (*self._roles(s), *s.snaps, s.state)]

    def _check_unique_and_u32(self, addresses):
        keys = [
            (str(t.memory_config().buffer_type), a)
            for s, row in zip(self.shards, addresses)
            for t, a in zip(self._buffers(s), row)
        ]
        if len(set(keys)) != len(keys):
            raise ValueError(
                f"gdn_commit pages: {len(keys) - len(set(keys))} of the {len(keys)} layer buffers share an address"
            )
        lo, hi = min(a for row in addresses for a in row), max(a for row in addresses for a in row)
        if lo < 0 or hi >= ADDRESS_LIMIT:
            raise ValueError(
                f"gdn_commit pages: a buffer address does not fit the uint32 table words (min {lo:#x}, max {hi:#x}, "
                f"bound {ADDRESS_LIMIT:#x})"
            )

    def address_report(self) -> dict:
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
        except Exception as e:  # diagnostics only
            rep["dram_view"] = f"unavailable ({type(e).__name__})"
        return rep

    def check_addresses(self):
        """The table's addresses still name the layers' buffers (a reallocated tensor would move them): raises otherwise."""
        for layer, s in enumerate(self.shards):
            now = self._layer_addresses(s)
            if now != self._addresses[layer]:
                raise RuntimeError(
                    f"gdn_commit pages: layer {layer} buffers moved since the table was built: "
                    f"{self._addresses[layer]} -> {now}"
                )
        self._checked = True

    # ---- per round ------------------------------------------------------------------------------------------
    def set_adv(self, adv, live=None, check=True):
        """Lane words of the round: ``adv`` [rows] in 1 .. W (0 = idle).  Host to device copy; not traced.

        The buffer addresses are validated ONCE (``check`` is honoured only until the first successful check): the
        per-round host cost of re-walking 30 layers' tensors (or re-allocating the host table) would otherwise sit in
        the ~20 ms round as pure host overhead.
        """
        adv = np.asarray(adv, dtype=np.int64).reshape(-1)
        if adv.shape != (self.rows,):
            raise ValueError(f"advance must be [{self.rows}], got {adv.shape}")
        if adv.min() < 0 or adv.max() > self.W:
            raise ValueError(f"advance must be 0 .. {self.W}, got {adv.tolist()}")
        if live is not None:
            adv = np.asarray(adv) * np.asarray(live, dtype=np.int64)
        if check and not self._checked:
            self.check_addresses()
        self._host[: self.rows] = adv.astype(np.int32)
        self._upload()

    def _upload(self):
        # ``_host_torch`` is a view of the numpy ``_host`` buffer: the host ttnn tensor is rebuilt from it each round
        # (54 words) instead of copying a fresh numpy buffer into a fresh torch tensor
        if getattr(self, "_host_torch", None) is None:
            self._host_torch = torch.from_numpy(self._host).reshape(1, 1, 1, -1)
        host = ttnn.from_torch(self._host_torch, dtype=UINT32, layout=ttnn.ROW_MAJOR_LAYOUT)
        ttnn.copy_host_to_device_tensor(host, self.table)

    def run(self):
        if not self._checked:
            self.check_addresses()
        if self._program is None:
            self._program = self._build_program()
        return fp.run_program(self._io, self._program)

    # ---- the program ----------------------------------------------------------------------------------------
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
            self.W,
        ]
        for t in (ref.ring[0], ref.wk[0], ref.state, self.table):
            cta.extend(fp.accessor_args(t))
        rta = [(w.core, [i, self.table.buffer_address()]) for i, w in enumerate(self.work)]
        source = fp.kernel_source(NAME, KERNEL)
        reader = fp.reader_kernel(source, cores, cta, rta, defines=[("COMMIT_ROLE", "1")])  # NCRISC: state
        writer = fp.writer_kernel(source, cores, cta, rta, defines=[("COMMIT_ROLE", "0")])  # BRISC: ring
        cbs = [
            fp.cb_descriptor(CB_TABLE_RING, UINT32, TABLE_SCRATCH, 1, cores),
            fp.cb_descriptor(CB_TABLE_STATE, UINT32, TABLE_SCRATCH, 1, cores),
            fp.cb_descriptor(CB_RING, BF16, BF16_TILE, 2 * ring_set_pages(self.W), cores),
            fp.cb_descriptor(CB_STATE, FP32, CHUNK, 2, cores),
        ]
        return fp.program_descriptor([reader, writer], cbs)


def reference_commit(layers, adv, W: int):
    """The ``where`` chain on host tensors for one W-row round: ``layers`` = list of dicts with ``seq``
    ([A, B, C, W1 .. W_W] as [rows, 2048] bf16) and ``snaps`` ([S1 .. S(W-1)] as [HEADS, rows, 128, 128] fp32),
    ``state``; ``adv`` [rows] in 1 .. W (0 = idle).  Returns the new ``a, b, c`` and ``state`` per layer."""
    adv = torch.as_tensor(np.asarray(adv, dtype=np.int64))
    out = []
    for t in layers:
        seq = t["seq"]
        new = [torch.zeros_like(seq[0]) for _ in range(3)]
        for lane in range(adv.numel()):
            n = int(adv[lane].item())
            n = 1 if n == 0 else min(n, W)
            for d in range(3):
                new[d][lane] = seq[d + n][lane]
        state = t["state"].clone()
        for lane in range(adv.numel()):
            n = int(adv[lane].item())
            if 1 <= n < W:
                state[:, lane] = t["snaps"][n - 1][:, lane]
        out.append(dict(a=new[0], b=new[1], c=new[2], state=state))
    return out
