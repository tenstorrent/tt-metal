# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``gdn_commit`` WIDE (K-B1, D-718): the per-round commit of a W-row verify round (``W`` = 2 .. 8 rows per user, ``adv`` = 1 .. W rows advanced per lane) for EVERY GDN layer in ONE program.

The shipped ``GdnCommit`` (``__init__.py``) serves advance 1 or 2 with one address word per ring role; this module is the same program shape generalised, in a new kernel (``commit_wide.cpp``) so the shipped
path stays byte-identical.  What changes:

* ADV 1 .. W per lane.  Ring roles ``seq = [A, B, C, W1 .. W_W]`` (W + 3 pages: 11 at W = 8), new history ``(seq[adv], seq[adv + 1], seq[adv + 2])``; state (mode SNAPSHOT) ``adv < W`` copies the snapshot ``S_adv``
  into the state, ``adv == W`` keeps the live ``S_W``; mode PENDING (V2: pending records ``(k_j, u_j, g_j)`` replayed by the next round's GDN prologue) moves no state.  Lane word 0 = IDLE lane (an absent /
  parked user that ran a dummy row): its state is not touched and its ring takes the plain shift of ``adv = 1`` (B, C, W1); the content of an idle lane is garbage nobody reads before it is re-admitted (the shipped commit
  treats idle as advanced-1 too; the page writes of the ring are whole pages, so skipping a lane would cost an extra read of A).
* base + stride table: 32 lane words (the ADV of each lane) + 4 words per layer (stacked-ring base, snapshot-slab base, state address, unused) = 152 words at 30 layers whatever W is.  The per-role address
  scheme of the shipped table would need 19 words per layer at W = 8 (602 > 512).

What the producers must provide per GDN layer (``GdnShard``-like ``shard``):

* ``shard.ring_stack``: ONE bf16 tile tensor ``[1, 1, 32 (W + 3), 2048]`` (DRAM or L1 interleaved, the same layout in every layer): role ``r`` of the round (``iface.roles``: A, B, C, W1 .. W_W) is tile row ``r``,
  i.e. the tile pages ``r * 64 + p`` (p = 0 .. 63); a lane is a row of the role's tile (32 B face rows, the shipped ring arithmetic).  K-A's row kernel writes ``W_j`` into role ``j + 2`` of this tensor.
* ``shard.snaps`` (mode SNAPSHOT): ONE fp32 tile tensor ``[rows (W - 1) 8 128, 128]``, DRAM INTERLEAVED, per layer: snapshot ``S_adv`` of (lane, head) = unit ``u = (lane (W - 1) + adv - 1) 8 + head`` of 64 KB =
  tile pages ``16 u .. 16 u + 15`` (the 4 x 4 tiles of the 128 x 128 item in row-major tile order, as in the head-major state): ``iface.snapshot_index`` is ``u``.  None in mode PENDING.
* ``shard.state``: the live head-major sharded ``[HEADS, rows, 128, 128]`` fp32 state (``gdn_step.state_memory_config``), holding ``S_W`` after the round's rows (SNAPSHOT) or ``S_0`` (PENDING).
* ``shard.rows`` = lanes = users (B <= 32).

UNRUN ON A DEVICE.  Off by default: ``QWEN4_GDN_COMMIT_WIDE=1`` is read by whoever wires it (K-H, ``mtp_v2.py``); nothing in the production path calls this module.  ``tests/gdn_commit_wide_model.py`` transcribes the
kernel arithmetic against ``reference_advance``; ``tests/perf/commit/wide_*.py`` are the mock-compile and the smoke (ttsim first, then one chip).  Static L1: 2 x 2 KB table + 2 (W + 2) ring pages + 2 chunks = ``l1_bytes(W)``
(76 KB at W = 8, 16 KB chunks) against the model's 770 KB CB budget.
"""

from __future__ import annotations

import os
from types import SimpleNamespace

import numpy as np
import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b import gdn_dims as D
from models.demos.blackhole.qwen4_35b_a3b.ttnn.dfl import commit as C
from models.demos.blackhole.qwen4_35b_a3b.ttnn.dfl import iface as I

from .. import program as fp
from . import ADDRESS_LIMIT, address_words

NAME = "gdn_commit"
KERNEL = "commit_wide.cpp"
ENV = "QWEN4_GDN_COMMIT_WIDE"
KERNEL_DIR_ENV = (
    "QWEN4_GDN_COMMIT_WIDE_KERNEL_DIR"  # the sim ladder's deliberately-broken kernel copies; never set in the model
)
HEADS, HEAD_DIM, QKV_WIDTH = D.HEADS, D.HEAD_DIM, D.QKV_WIDTH
PAGES = QKV_WIDTH // 32  # tile pages of one role (one tile row of 64 tiles)
LANE_WORDS, LAYER_WORDS = C.LANE_WORDS, C.LAYER_WORDS
BF16_TILE, FP32_TILE, FACE_BYTES, HALF_ROW_BYTES = 2048, 4096, 512, 32
ITEM_TILES = 16
ITEM_BYTES = ITEM_TILES * FP32_TILE
CHUNK = int(
    os.environ.get("QWEN4_GDN_COMMIT_CHUNK", "16384")
)  # state chunk (bytes): a whole number of tiles, divides the item
TABLE_SCRATCH = 2048  # bytes of the per-RISC table copy: 32 + 4 layers <= 512 words
CB_TABLE_RING, CB_TABLE_STATE, CB_RING, CB_STATE = 0, 1, 2, 3
UINT32, BF16, FP32 = ttnn.uint32, ttnn.bfloat16, ttnn.float32
assert PAGES == C.RING_ROLE_PAGES and HEADS == I.GDN_HEADS_PER_CHIP


def enabled() -> bool:
    return os.environ.get(ENV, "0") == "1"


# ---- the kernel's arithmetic, transcribed (tests/gdn_commit_wide_model.py runs these against ``reference_advance``) -------------------------
def ring_set_pages(W: int) -> int:
    """L1 pages of one ring set: the roles seq[1 .. W + 2] = B, C, W1 .. W_W (A is a destination only)."""
    return I.check_w(W) + 2


def l1_bytes(W: int) -> int:
    """Static CB bytes of one core: two table copies, two ring sets and two state chunks."""
    return 2 * TABLE_SCRATCH + 2 * ring_set_pages(W) * BF16_TILE + 2 * CHUNK


def row_offset(lane: int, half: int) -> int:
    """Byte offset of the 32 B face row (left half 0 / right half 1) of ``lane`` in a bf16 32 x 32 tile page."""
    return ((lane >> 4) * 2 + half) * FACE_BYTES + (lane & 15) * HALF_ROW_BYTES


def ring_page(role: int, page: int) -> int:
    """Page id of tile page ``page`` of role ``role`` (0 = A, 1 = B, 2 = C, 2 + j = W_j) in the stacked ring tensor."""
    return role * PAGES + page


def state_page(head: int, lane: int, rows: int) -> int:
    """First fp32 tile page of the (head, lane) item of the head-major ``[HEADS, rows, 128, 128]`` state."""
    return (head * rows + lane) * ITEM_TILES


def snap_page(W: int, lane: int, adv: int, head: int) -> int:
    """First fp32 tile page of snapshot S_adv (adv in 1 .. W - 1) of (lane, head) in the dense slab: unit ``iface.snapshot_index`` x 16 tiles."""
    return ((lane * (W - 1) + adv - 1) * HEADS + head) * ITEM_TILES


def ring_units(layers: int, cores: int, core: int) -> list[tuple[int, int]]:
    """(layer, page) units of ``core``: unit ``u = core, core + cores, ...`` of ``layers * PAGES``."""
    return [(u // PAGES, u % PAGES) for u in range(core, layers * PAGES, cores)]


def state_units(words, rows: int, W: int, layers: int, cores: int, core: int) -> list[tuple[int, int, int]]:
    """(layer, lane, head) units of ``core``: the i-th (layer-major, then copying lane, then head) item of a lane with ``1 <= min(word, W) < W`` goes to core ``i % cores``."""
    copying = [lane for lane in range(rows) if 1 <= C.kernel_adv(int(words[lane]), W) < W]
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


def max_state_units(layers: int, rows: int, cores: int) -> int:
    """Upper bound of ``len(state_units)`` over cores and words (every lane copies): the size of the kernel's per-core array."""
    return -(-layers * rows * HEADS // cores)


def ring_sources(W: int, n: int) -> tuple[int, int, int]:
    """Role indices (into ``seq``) the new (A, B, C) of a lane with ``adv == n`` are read from."""
    return n, n + 1, n + 2


def patch_order(n: int) -> list[tuple[int, int]]:
    """The kernel's in-place L1 patches for a lane with ``n >= 2``, as (dst, src) indices into ``P[1 ..]``: dst ascending, every src > dst and never an already patched page."""
    return [(1, n), (2, n + 1), (3, n + 2)]


def reference_advance(layers, adv, W, mode=C.SNAPSHOT):
    """The commit on host tensors (the generalised ``where`` chain).  ``layers``: dicts with ``seq`` = [A, B, C, W1 .. W_W] ([rows, 2048] bf16 each), ``snaps`` [rows, W - 1, HEADS, 128, 128] fp32 (lane, adv - 1, head)
    and ``state`` [HEADS, rows, 128, 128] fp32; ``adv`` [rows] ints 0 .. W (0 = idle).  Returns per layer the new ``a, b, c`` ([rows, 2048]) and ``state``: ``(a', b', c') = (seq[n], seq[n + 1], seq[n + 2])`` per
    lane with ``n = max(adv, 1)`` (idle: the plain shift), ``state <- S_adv`` for ``1 <= adv < W`` (idle and ``adv == W``: unchanged; mode PENDING: the commit moves no state, always unchanged).
    """
    adv = np.asarray(adv)
    if adv.min() < 0 or adv.max() > W:
        raise ValueError(f"adv must be in 0 .. {W}")
    out = []
    for t in layers:
        seq = t["seq"]
        rows = seq[0].shape[0]
        new = [torch.stack([seq[max(int(adv[ln]), 1) + i][ln] for ln in range(rows)]) for i in range(3)]
        state = t["state"].clone()
        for ln in range(rows):
            n = int(adv[ln])
            if mode == C.SNAPSHOT and 1 <= n < W:
                state[:, ln] = t["snaps"][ln, n - 1]
        out.append(dict(a=new[0], b=new[1], c=new[2], state=state))
    return out


def _state_memory_config(rows, mesh):
    from .. import gdn_step as gs

    return gs.state_memory_config(rows, mesh)


def _check_chunk():
    if CHUNK % FP32_TILE or ITEM_BYTES % CHUNK:
        raise ValueError(f"QWEN4_GDN_COMMIT_CHUNK {CHUNK} must be a multiple of {FP32_TILE} and divide {ITEM_BYTES}")


class GdnCommitWide:
    """The batched wide commit of the GDN layers ``shards`` (see the module docstring for the fields).  ``set_adv(adv)`` uploads the round's lane words; ``run()`` launches the program (traceable: nothing but the table's
    address is baked)."""

    def __init__(self, shards, mesh, W: int, mode: str = C.SNAPSHOT):
        _check_chunk()
        self.W = I.check_w(W)
        self.mode = C.check_mode(mode)
        shards = list(shards)
        if not shards:
            raise ValueError("gdn_commit wide needs at least one GDN layer")
        self.shards, self.mesh, self.layers = shards, mesh, len(shards)
        self.rows = shards[0].rows
        if not 1 <= self.rows <= LANE_WORDS:
            raise ValueError(f"gdn_commit wide serves one tile of lanes, got {self.rows}")
        if C.table_words(self.layers) * 4 > TABLE_SCRATCH:
            raise ValueError(f"{self.layers} layers do not fit the {TABLE_SCRATCH} B table scratch")
        self.geo = SimpleNamespace(
            B=self.rows, W=self.W
        )  # what ``commit.adv_words`` needs (it checks counts in 1 .. W)
        self._validate()
        words = C.table_words(self.layers)
        self._host = np.zeros(words, dtype=np.int32)
        self._addresses = [self._layer_addresses(s) for s in shards]
        self._check_unique_and_u32(self._addresses)
        for layer, a in enumerate(self._addresses):
            base = LANE_WORDS + LAYER_WORDS * layer
            self._host[base : base + len(a)] = address_words(a)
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
            self._io += [s.ring_stack, *([s.snaps] if self.mode == C.SNAPSHOT else []), s.state]
        self._program = None
        self._checked = False

    # ---- validation -------------------------------------------------------------------------------------------------------------------
    def _validate(self):
        ref = self.shards[0]
        W, rows = self.W, self.rows
        want_state = _state_memory_config(rows, self.mesh)
        same = lambda a, b: fp.accessor_args(a) == fp.accessor_args(b)  # noqa: E731
        for i, s in enumerate(self.shards):
            if s.rows != rows:
                raise ValueError(f"layer {i}: rows {s.rows} != {rows}")
            r = s.ring_stack
            if tuple(r.shape) != (1, 1, 32 * (W + 3), QKV_WIDTH) or r.dtype != BF16 or r.layout != ttnn.TILE_LAYOUT:
                raise ValueError(
                    f"layer {i}: ring_stack must be bf16 tile [1, 1, {32 * (W + 3)}, {QKV_WIDTH}], got {r.shape} {r.dtype}"
                )
            if not same(r, ref.ring_stack):
                raise ValueError(f"layer {i}: ring_stack layout differs from layer 0's (one accessor)")
            st = s.state
            if (
                tuple(st.shape) != (HEADS, rows, HEAD_DIM, HEAD_DIM)
                or st.dtype != FP32
                or not st.memory_config().is_sharded()
            ):
                raise ValueError(
                    f"layer {i}: state must be the head-major sharded [{HEADS}, {rows}, 128, 128] fp32 state, got {st.shape} {st.dtype}"
                )
            if st.memory_config() != want_state:
                raise ValueError(
                    f"layer {i}: state layout {st.memory_config()} is not the head-major DRAM layout {want_state}"
                )
            if not same(st, ref.state):
                raise ValueError(f"layer {i}: state layout differs from layer 0's")
            buffers = [r, st]
            if self.mode == C.SNAPSHOT:
                sn = s.snaps
                if (
                    sn is None
                    or tuple(sn.shape) != (rows * (W - 1) * HEADS * HEAD_DIM, HEAD_DIM)
                    or sn.dtype != FP32
                    or sn.layout != ttnn.TILE_LAYOUT
                ):
                    raise ValueError(
                        f"layer {i}: snaps must be the dense fp32 tile slab [{rows * (W - 1) * HEADS * HEAD_DIM}, {HEAD_DIM}]"
                    )
                mc = sn.memory_config()
                if mc.buffer_type != ttnn.BufferType.DRAM or mc.is_sharded():
                    raise ValueError(f"layer {i}: the snapshot slab must be DRAM INTERLEAVED (page id = tile index)")
                if not same(sn, ref.snaps):
                    raise ValueError(f"layer {i}: snaps layout differs from layer 0's")
                buffers.append(sn)
            keys = {(str(t.memory_config().buffer_type), t.buffer_address()) for t in buffers}
            if len(keys) != len(buffers):  # a written buffer aliasing a read one would be a race no semaphore guards
                raise ValueError(f"layer {i}: two of ring_stack / snaps / state are the same buffer")

    def _layer_addresses(self, s) -> list[int]:
        """The layer's table words in order ``C.W_RING, C.W_SNAP, C.W_STATE`` (the snapshot word is 0 in mode PENDING)."""
        return [
            s.ring_stack.buffer_address(),
            s.snaps.buffer_address() if self.mode == C.SNAPSHOT else 0,
            s.state.buffer_address(),
        ]

    def _check_unique_and_u32(self, addresses):
        """The ``(2 or 3) * layers`` buffers are distinct and every address fits the table's uint32 words (the host words are the int32 view of the same bits)."""
        keys = []
        for s, row in zip(self.shards, addresses):
            ts = [s.ring_stack, s.state] + ([s.snaps] if self.mode == C.SNAPSHOT else [])
            adr = [row[C.W_RING], row[C.W_STATE]] + ([row[C.W_SNAP]] if self.mode == C.SNAPSHOT else [])
            keys += [(str(t.memory_config().buffer_type), a) for t, a in zip(ts, adr)]
        if len(set(keys)) != len(keys):
            raise ValueError(
                f"gdn_commit wide: {len(keys) - len(set(keys))} of the {len(keys)} layer buffers share an address"
            )
        lo, hi = min(a for row in addresses for a in row), max(a for row in addresses for a in row)
        if lo < 0 or hi >= ADDRESS_LIMIT:
            raise ValueError(
                f"gdn_commit wide: a buffer address does not fit the uint32 table words (min {lo:#x}, max {hi:#x})"
            )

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
                    f"gdn_commit wide: layer {layer} buffers moved since the table was built: {self._addresses[layer]} -> {now}"
                )
        self._checked = True

    # ---- per round --------------------------------------------------------------------------------------------------------------------
    def set_adv(self, adv, live=None, dev_adv=None, check: bool = True):
        """Rows each lane advanced this round: ``adv`` [rows] ints in 1 .. W on live lanes (0 or any value on an idle lane, forced to 0), ``dev_adv`` = the device's own verdict when it has one (a mismatch raises
        ``iface.AdvMismatch``).  Host to device copy; not traced.  Re-verifies the buffer addresses unless ``check=False``.
        """
        words = C.adv_words(self.geo, adv, live, dev_adv)
        if check:
            self.check_addresses()
        self._host[:LANE_WORDS] = words.view(np.int32)
        self._upload()

    def clear_lane(self, lane: int) -> bool:
        """A lane was just handed a prefill (state + conv history written): its table word is 0, so the next round replays no pending record on it (K-A's real round replays by this word; the word of the lane's previous occupant
        would add a stale record to the fresh state).  PENDING mode only; idempotent (no upload when the word is already 0).  Returns True when the table changed.
        """
        if self.mode != C.PENDING:
            return False
        if not 0 <= int(lane) < self.rows:
            raise ValueError(f"gdn_commit wide: lane {lane} is not one of the {self.rows} lanes")
        if not self._host[lane]:
            return False
        self._host[lane] = 0
        self._upload()
        return True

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
        snapshot = self.mode == C.SNAPSHOT
        cta = [
            self.rows,
            self.layers,
            self.cores,
            CHUNK,
            max_state_units(self.layers, self.rows, self.cores),
            HEADS,
            PAGES,
            self.W,
            1 if snapshot else 0,
        ]
        for t in (
            ref.ring_stack,
            ref.snaps if snapshot else ref.state,
            ref.state,
            self.table,
        ):  # PENDING: the slab accessor slot is a placeholder the kernel never uses
            cta.extend(fp.accessor_args(t))
        rta = [(w.core, [i, self.table.buffer_address()]) for i, w in enumerate(self.work)]
        override = os.environ.get(KERNEL_DIR_ENV)
        source = os.path.join(override, KERNEL) if override else fp.kernel_source(NAME, KERNEL)
        reader = fp.reader_kernel(source, cores, cta, rta, defines=[("COMMIT_ROLE", "1")])  # NCRISC: state
        writer = fp.writer_kernel(source, cores, cta, rta, defines=[("COMMIT_ROLE", "0")])  # BRISC: ring
        cbs = [
            fp.cb_descriptor(CB_TABLE_RING, UINT32, TABLE_SCRATCH, 1, cores),
            fp.cb_descriptor(CB_TABLE_STATE, UINT32, TABLE_SCRATCH, 1, cores),
            fp.cb_descriptor(CB_RING, BF16, BF16_TILE, 2 * ring_set_pages(self.W), cores),
            fp.cb_descriptor(CB_STATE, FP32, CHUNK, 2, cores),
        ]
        return fp.program_descriptor([reader, writer], cbs)
