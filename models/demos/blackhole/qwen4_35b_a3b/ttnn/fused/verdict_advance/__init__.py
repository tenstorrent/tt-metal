# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``verdict_advance`` (b5-model, VERDICT_ADVANCE_DESIGN.md S1 / S2): the host's verdict glue of the V2 MTP round, moved into the commit trace.

Today, between the verdict read and the next round, the host builds and uploads: the next ids (``upload_ids``), the GDN commit flags (``GdnCommit.set_accept``), the PLE write mask 1
(``PleLaneRing.set_write1``), the PLE write mask 0 + the 6 tap masks (``set_taps`` / ``set_write0``) and the 8 QSA lane tables (``set_lane_pos``).  Everything is a pure integer function of
(verdict rows, draft rows, positions), so two programs in the commit trace reproduce the host's bytes exactly:

* P1 "advance" (S1; ``kernels/advance.cpp``): acc, next ids4, next positions (``pos_dev``), the commit flags (words 0..rows-1 of the GDN commit table), PLE write mask 1.
* P2 "tables" (S2; ``tables.py``): from ``pos_dev`` the 7 PLE masks and the 8 QSA step-input tables of the next round.

Commit trace with the flag: ``[P1] [GdnCommit.run] [PLE ring commit] [P2]`` (``MtpV2Model._commit_body_va``).  Env ``QWEN4_VERDICT_ADVANCE`` = 0 (default) | 1 (S1: P1) | 2 (S2: P1 + P2);
``QWEN4_VERDICT_ADVANCE_CHECK=1`` reads every device-written buffer back after each commit and compares it with the host build (slow; the silicon CHECK cell).

What stays on the host (unchanged): the verdict / draft D2H, the PLE rows (n-gram hash + gather from the 41 GB table + 2 uploads), ``host.contexts``, ``emitted``, the host mirror of ``pos``.
The device-fed path is entered only from a SEEDED state (``seed``): the host feed of a round (ids, lane tables, masks) is the seed, and ``pos_dev`` is written with the round's positions.
"""

from __future__ import annotations

import os

import numpy as np
import torch

import ttnn

from .. import program as fp

NAME = "verdict_advance"
ENV = "QWEN4_VERDICT_ADVANCE"
CHECK_ENV = "QWEN4_VERDICT_ADVANCE_CHECK"
SLOTS, DIL, LANES = 9, 3, 32  # PLE ring slots, tap dilation, lanes of a tile row
UINT32, BF16, FP32 = ttnn.uint32, ttnn.bfloat16, ttnn.float32
MASK_TILE_BYTES = 2048
SCRATCH_BYTES = 1024 + SLOTS * MASK_TILE_BYTES  # advance.cpp: o_mask + mask_bytes
P1_ALIGN_SLACK = 64
FLAG_WORDS = 16  # lanes 0..15: the first 64 B of the GDN commit table


def level() -> int:
    """``QWEN4_VERDICT_ADVANCE``: 0 (default, off) | 1 (S1) | 2 (S2); anything else is a ValueError (a typo must not silently run the host path)."""
    v = os.environ.get(ENV, "0")
    if v not in ("0", "1", "2"):
        raise ValueError(f"{ENV} must be 0, 1 or 2, got {v!r}")
    return int(v)


def check_enabled() -> bool:
    return os.environ.get(CHECK_ENV, "0") == "1"


STRICT_ENV = "QWEN4_VERDICT_ADVANCE_STRICT"


def strict() -> bool:
    """``QWEN4_VERDICT_ADVANCE_STRICT=1``: a refused flag (unsupported mode) raises instead of falling back to the host path (the gate cells: a silent fallback must not pass)."""
    return os.environ.get(STRICT_ENV, "0") == "1"


class VerdictAdvanceMismatch(RuntimeError):
    """A device-written feed differs from the bytes the host path would have uploaded (CHECK mode) or ``pos_dev`` differs from the host's positions (the identity check)."""


def l1_bytes() -> int:
    """Static CB bytes of the P1 core (one scratch CB)."""
    return SCRATCH_BYTES + P1_ALIGN_SLACK


# ---- the golden model of P1: integer arithmetic on the rows, written from the HOST path's formulas (``generate_mtp``: ``acc = y0 == d``, ``where(acc, y1, y0)``, ``pos + 1 + acc``) ------------------------------
def host_ids_row(x, d, B: int, users: int = LANES) -> np.ndarray:
    """The row ``MtpV2Model.round`` uploads as ``ids4`` (every stream row identical): lanes 0..B-1 = x, B..2B-1 = d, the rest 0 (uint32 [users])."""
    ids = np.zeros(users, dtype=np.int64)
    ids[:B], ids[B : 2 * B] = np.asarray(x, dtype=np.int64), np.asarray(d, dtype=np.int64)
    return ids.astype(np.uint32)


def p1_golden(tok, drf, ids_row, pos, B: int, rows: int, max_pos: int) -> dict:
    """What P1 must write, from the device's rows: ``tok`` / ``drf`` float32 [32] (row 0 of the fp32 verdict / draft tiles: y0 y1 / d0 d1), ``ids_row`` uint32 [32] (the ids4 row this round was
    fed), ``pos`` uint32 [32] (``pos_dev``: lanes 0..B-1).  Returns ``ids4`` uint32 [4, 32], ``pos`` uint32 [32] (lane 31 = overflow word), ``flags`` uint32 [16], ``acc`` bool [B],
    ``slot1`` int [B] (PLE write mask 1 slot of each accepting lane, -1 = none).  The host reads the fp32 rows as ``.long()`` (truncation toward zero): so does this.
    """
    tok = np.asarray(tok, dtype=np.float32).reshape(-1)
    drf = np.asarray(drf, dtype=np.float32).reshape(-1)
    y0, y1 = tok[:B].astype(np.int64), tok[B : 2 * B].astype(np.int64)
    d0, d1 = drf[:B].astype(np.int64), drf[B : 2 * B].astype(np.int64)
    d_in = np.asarray(ids_row, dtype=np.uint32)[B : 2 * B].astype(np.int64)
    p = np.asarray(pos, dtype=np.uint32)[:B].astype(np.int64)
    acc = y0 == d_in
    nx, nd = np.where(acc, y1, y0), np.where(acc, d1, d0)
    npos = p + 1 + acc.astype(np.int64)
    ids = np.zeros(LANES, dtype=np.int64)
    ids[:B], ids[B : 2 * B] = nx, nd
    pos_out = np.zeros(LANES, dtype=np.int64)
    pos_out[:B] = npos
    pos_out[31] = int((npos > max_pos).any())
    flags = np.zeros(FLAG_WORDS, dtype=np.int64)
    flags[:rows] = acc[:rows]
    slot1 = np.where(acc, (p + 1) % SLOTS, -1)
    return dict(
        ids4=np.tile(ids.astype(np.uint32), (4, 1)),
        pos=pos_out.astype(np.uint32),
        flags=flags.astype(np.uint32),
        acc=acc,
        slot1=slot1,
    )


def mask_tiles(slots) -> torch.Tensor:
    """bf16 [9, 32, 32] = the 9 tiles of a PLE one-hot mask ``[9, 1, 32, 1]`` with its zero padding columns: lane u of tile ``slots[u] % 9`` has 1.0 in column 0 (``slots[u] < 0`` or None: none).
    The logical ``[9, 1, 32, 1]`` tensor the host uploads (``PleLaneRing._onehot``) is ``[:, :, :1]`` of this."""
    m = torch.zeros(SLOTS, LANES, LANES, dtype=torch.bfloat16)
    for lane, s in enumerate(slots):
        if s is not None and int(s) >= 0:
            m[int(s) % SLOTS, lane, 0] = 1.0
    return m


# ---- P1 ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
def _check_tensor(name, t, dtype, layout, shapes):
    if t.dtype != dtype or t.layout != layout or tuple(t.shape) not in shapes:
        raise ValueError(
            f"verdict_advance: {name} must be {dtype} {layout} {sorted(shapes)}, got {t.dtype} {t.layout} {tuple(t.shape)}"
        )


class AdvanceP1:
    """The P1 program on persistent tensors: ``token_row`` / ``draft_row`` (fp32 TILE [1,1,1,32], read), ``ids4`` (uint32 RM [4,32], read lanes B..2B-1 of row 0, written), ``pos_dev`` (own, uint32 RM
    [1,1,1,32]), ``table`` (the GDN commit table, uint32 RM [1,1,1,>=16]: words 0..15 written) and ``mask1`` (bf16 TILE [9,1,32,1] or its padded twin [9,1,32,32]: written).  ``ple=False``: no mask.

    ``mutant`` (tests only): ``-DVA_MUTANT=n`` of the kernel (the audit mutants); 0 = the shipped kernel.
    """

    def __init__(
        self, mesh, B, rows, context, token_row, draft_row, ids4, table, mask1=None, *, mutant: int = 0, pos_dev=None
    ):
        if not 1 <= B <= 16:
            raise ValueError(f"verdict_advance P1 serves 1 <= B <= 16, got {B}")
        if rows != B:
            raise ValueError(
                f"verdict_advance: the GDN commit has {rows} lanes, the round {B} users (they must be equal)"
            )
        _check_tensor("token_row", token_row, FP32, ttnn.TILE_LAYOUT, {(1, 1, 1, LANES)})
        _check_tensor("draft_row", draft_row, FP32, ttnn.TILE_LAYOUT, {(1, 1, 1, LANES)})
        _check_tensor("ids4", ids4, UINT32, ttnn.ROW_MAJOR_LAYOUT, {(4, LANES)})
        if table.dtype != UINT32 or table.layout != ttnn.ROW_MAJOR_LAYOUT or int(table.shape[-1]) < LANES:
            raise ValueError(
                f"verdict_advance: the commit table must be uint32 row-major with >= {LANES} words, got {table.dtype} {table.layout} {tuple(table.shape)}"
            )
        if mask1 is not None:
            _check_tensor("mask1", mask1, BF16, ttnn.TILE_LAYOUT, {(SLOTS, 1, LANES, 1), (SLOTS, 1, LANES, LANES)})
        self.mesh, self.B, self.rows, self.context = mesh, B, rows, int(context)
        self.max_pos = self.context - 2  # the host's ``pos + 2 <= context`` check of ``round``
        self.token_row, self.draft_row, self.ids4, self.table, self.mask1 = token_row, draft_row, ids4, table, mask1
        self.mutant = int(mutant)
        self.pos_dev = pos_dev if pos_dev is not None else ttnn.from_torch(
            torch.zeros(1, 1, 1, LANES, dtype=torch.int32), dtype=UINT32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )  # fmt: skip
        self._tensors = [token_row, draft_row, ids4, self.pos_dev, table, mask1 if mask1 is not None else ids4]
        keys = [(str(t.memory_config().buffer_type), t.buffer_address()) for t in self._tensors[:5]]
        if mask1 is not None:
            keys.append((str(mask1.memory_config().buffer_type), mask1.buffer_address()))
        if len(set(keys)) != len(keys):
            raise ValueError("verdict_advance: two of the P1 tensors are the same buffer")
        self._program = None

    # ---- host side of the seed / readback -------------------------------------------------------------------------------------------------------------------------------------
    def seed(self, pos) -> None:
        """Write ``pos_dev`` (lanes 0..B-1 = pos, the rest 0): the positions of the round that is about to run (or whose commit is about to run)."""
        p = np.zeros(LANES, dtype=np.int64)
        p[: self.B] = np.asarray(pos, dtype=np.int64)
        if (p[: self.B] < 0).any() or int(p[: self.B].max()) > self.max_pos:
            raise ValueError(f"verdict_advance: seed positions outside 0..{self.max_pos}: {p[: self.B].tolist()}")
        host = ttnn.from_torch(
            torch.from_numpy(p.astype(np.int32)).reshape(1, 1, 1, LANES), dtype=UINT32, layout=ttnn.ROW_MAJOR_LAYOUT
        )
        ttnn.copy_host_to_device_tensor(host, self.pos_dev)

    def read_pos(self, devices: bool = True) -> torch.Tensor:
        """``pos_dev`` of every device ([devices, 32] int64) -- single-device meshes give [1, 32]."""
        t = (
            ttnn.to_torch(self.pos_dev, mesh_composer=ttnn.ConcatMeshToTensor(self.mesh, dim=0))
            if devices
            else ttnn.to_torch(self.pos_dev)
        )
        return t.reshape(-1, LANES).to(torch.int64) & 0xFFFFFFFF

    # ---- the program ----------------------------------------------------------------------------------------------------------------------------------------------------------------
    def _build_program(self):
        work = fp.split_work(1, self.mesh)
        cores = fp.core_set(work)
        cta = [self.B, self.rows, self.max_pos, int(self.mask1 is not None)]
        for t in self._tensors:
            cta.extend(fp.accessor_args(t))
        rta = [(work[0].core, [t.buffer_address() for t in self._tensors])]
        source = fp.kernel_source(NAME, "advance.cpp")
        kernel = fp.reader_kernel(source, cores, cta, rta, defines=[("VA_MUTANT", str(self.mutant))])
        cbs = [fp.cb_descriptor(0, UINT32, l1_bytes(), 1, cores)]
        return fp.program_descriptor([kernel], cbs)

    def run(self):
        """Launch P1 (traceable: only buffer addresses are baked, all persistent)."""
        if self._program is None:
            self._program = self._build_program()
        return fp.run_program(self._tensors, self._program)


# ---- P2 (S2) ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
P2_NAMES = (
    "cos",
    "sin",
    "cosb32",
    "sinb32",
    "it_pos",
    "keep_bits",
    "fill",
    "mt_row",
)  # the 8 step-input tables the V2 round's chain reads every round (``host_feed.used_inputs``)
P2_MASKS = 7  # PLE write mask 0 + the 6 tap masks (c, j): mask 1 + 3 c + j, offset c + 3 j
P2_CFG_WORDS = LANES
P2_WORK_BYTES = SLOTS * MASK_TILE_BYTES
P2_SCRATCH_BYTES = 512 + P2_WORK_BYTES  # tables.cpp: o_work + work_bytes
P2_MAX_CORES = 16
P2_JOBS_FIXED = 10  # 7 masks, cos / sin, cosb32 / sinb32, it_pos + mt_row; then 2 jobs (keep, fill) per selection row


def p2_l1_bytes() -> int:
    """Static CB bytes of a P2 core (one scratch CB)."""
    return P2_SCRATCH_BYTES + P1_ALIGN_SLACK


def mask_offsets() -> list[int]:
    """Slot offset of the 7 P2 masks: mask 0 (write0) = 0, mask 1 + 3 c + j (tap (c, j)) = c + DIL j."""
    return [0] + [c + DIL * j for c in range(2) for j in range(3)]


def p2_job_count(sel_rows: int) -> int:
    return P2_JOBS_FIXED + 2 * sel_rows


def upload_rope(mesh, table: torch.Tensor):
    """A rope table [rows, 64] bf16 as a persistent replicated DRAM row-major tensor (one 128 B page per position)."""
    t = torch.as_tensor(table).to(torch.bfloat16).reshape(-1, 64).contiguous()
    return ttnn.from_torch(
        t,
        dtype=BF16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )


def upload_cfg(mesh, pairs, pd=None):
    """The per-device P2 config row (uint32 RM [1,1,1,32]; word 0 = the QSA pair of the device): ``pd`` (``mesh_slices.PerDevice``) uploads different bytes per device, None = one device / the same row."""
    rows = []
    for p in pairs:
        r = torch.zeros(1, 1, 1, P2_CFG_WORDS, dtype=torch.int32)
        r[..., 0] = int(p)
        rows.append(r)
    if pd is not None:
        return pd.upload(rows, UINT32, ttnn.ROW_MAJOR_LAYOUT, ttnn.DRAM_MEMORY_CONFIG)
    if len({int(p) for p in pairs}) != 1:
        raise ValueError("verdict_advance: different pairs per device need a PerDevice uploader")
    return ttnn.from_torch(
        rows[0],
        dtype=UINT32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )


class TablesP2:
    """The P2 program: from ``pos_dev`` the 7 PLE masks (``masks`` = [write0, tap(0,0), tap(0,1), tap(0,2), tap(1,0), tap(1,1), tap(1,2)]) and the 8 QSA step-input tables ``inp`` (name -> persistent mesh tensor) of the NEXT
    round, in place, on every device of the mesh (the pair of a device is word 0 of ``cfg``).  ``rope`` = (cos, sin) device tables [rows, 64] bf16 RM (``upload_rope``).  ``ks`` = the chain's ``KSplit`` (K-split tables) or None (K = 1).

    Geometry (``geometry``): B users, ``h`` users per pair, ``rpu`` rows per user, ``pool_lanes`` lanes of the chain's pool, ``ratio`` / ``topk`` / ``ctx`` of the selection chain (``qsa_stock.QsaShape``).
    ``mutant`` (tests only): ``-DVA_MUTANT=n`` of ``kernels/tables.cpp``; 0 = the shipped kernel.
    """

    def __init__(
        self,
        mesh,
        *,
        B,
        h,
        rpu,
        pool_lanes,
        ratio,
        topk,
        ctx,
        pos_dev,
        cfg,
        masks,
        inp,
        rope,
        ks=None,
        cores=None,
        mutant: int = 0,
    ):
        if not 2 <= B <= 16 or B != 2 * h:
            raise ValueError(
                f"verdict_advance P2 serves an even B in 2..16 with h = B / 2 users per pair, got B = {B}, h = {h}"
            )
        if rpu not in (1, 2):
            raise ValueError(f"verdict_advance P2: rows per user 1 | 2, got {rpu}")
        if set(inp) < set(P2_NAMES):
            raise ValueError(f"verdict_advance P2 needs the step inputs {P2_NAMES}, the chain has {sorted(inp)}")
        if len(masks) != P2_MASKS:
            raise ValueError(f"verdict_advance P2 needs {P2_MASKS} PLE masks, got {len(masks)}")
        self.mesh, self.B, self.h, self.rpu, self.mutant = mesh, B, h, rpu, int(mutant)
        self.nlive, self.pool_lanes, self.ratio, self.topk, self.ctx = (
            h * rpu,
            int(pool_lanes),
            int(ratio),
            int(topk),
            int(ctx),
        )
        self.max_pos = self.ctx - 2  # the host's lane-position bound (``LaneTables``)
        self.ks = ks
        kb = inp["keep_bits"]
        self.sel_cols = int(kb.shape[-1])
        body = self.ratio * self.topk
        if ks is None:
            self.sel_rows, self.k, self.bc = self.nlive, 1, body
            want = (1, 1, 32, body + 64)
        else:
            if ks.lanes != self.nlive:
                raise ValueError(f"verdict_advance P2: the K-split chain has {ks.lanes} lanes, the pair {self.nlive}")
            self.sel_rows, self.k, self.bc = ks.rows, ks.k, ks.body_cols
            want = (1, 1, ks.rows, ks.cols)
        if tuple(kb.shape) != want or tuple(inp["fill"].shape) != want:
            raise ValueError(
                f"verdict_advance P2: keep_bits / fill must be {want}, got {tuple(kb.shape)} / {tuple(inp['fill'].shape)}"
            )
        self.pos_dev, self.cfg, self.masks, self.inp, self.rope = pos_dev, cfg, list(masks), inp, rope
        self.n_jobs = p2_job_count(self.sel_rows)
        self.cores = min(self.n_jobs, P2_MAX_CORES if cores is None else cores)
        # the layout groups the kernel addresses with one accessor each (page size and bank layout are compile-time args)
        row_t = [pos_dev, cfg, inp["it_pos"], inp["mt_row"]]
        rope_t = [rope[0], rope[1]]
        tile2_t = [inp["cos"], inp["sin"], inp["cosb32"], inp["sinb32"]]
        sel_t = [inp["keep_bits"], inp["fill"]]
        for name, group, dtype, layout, shape in (
            ("row", row_t, UINT32, ttnn.ROW_MAJOR_LAYOUT, (1, 1, 1, LANES)),
            ("rope", rope_t, BF16, ttnn.ROW_MAJOR_LAYOUT, None),
            ("tile2", tile2_t, BF16, ttnn.TILE_LAYOUT, (1, 1, LANES, 64)),
            ("mask", self.masks, BF16, ttnn.TILE_LAYOUT, None),
            ("sel", sel_t, UINT32, ttnn.ROW_MAJOR_LAYOUT, want),
        ):
            for t in group:
                if t.dtype != dtype or t.layout != layout or (shape is not None and tuple(t.shape) != shape):
                    raise ValueError(
                        f"verdict_advance P2: a {name} tensor must be {dtype} {layout} {shape}, got {t.dtype} {t.layout} {tuple(t.shape)}"
                    )
            if name == "mask" and any(
                tuple(t.shape) not in {(SLOTS, 1, LANES, 1), (SLOTS, 1, LANES, LANES)} for t in group
            ):
                raise ValueError(
                    f"verdict_advance P2: the masks must be [{SLOTS},1,{LANES},1] (or the padded twin [{SLOTS},1,{LANES},{LANES}]), got {[tuple(t.shape) for t in group]}"
                )
            if len({tuple(fp.accessor_args(t)) for t in group}) != 1:
                raise ValueError(f"verdict_advance P2: the {name} tensors do not share one accessor layout")
        if int(rope[0].shape[-1]) != 64 or tuple(rope[0].shape) != tuple(rope[1].shape):
            raise ValueError("verdict_advance P2: rope tables must be [rows, 64] bf16, both alike")
        self._tensors = [
            pos_dev,
            cfg,
            rope[0],
            rope[1],
            *self.masks,
            inp["cos"],
            inp["sin"],
            inp["cosb32"],
            inp["sinb32"],
            inp["it_pos"],
            inp["mt_row"],
            inp["keep_bits"],
            inp["fill"],
        ]
        keys = [(str(t.memory_config().buffer_type), t.buffer_address()) for t in self._tensors]
        if len(set(keys)) != len(keys):
            raise ValueError("verdict_advance P2: two of the P2 tensors are the same buffer")
        self._program = None

    def _build_program(self):
        work = fp.split_work(self.n_jobs, self.mesh, cores=self.cores)
        cores = fp.core_set(work)
        cta = [
            self.B,
            self.h,
            self.rpu,
            self.nlive,
            self.pool_lanes,
            self.ratio,
            self.topk,
            self.ctx,
            self.max_pos,
            int(self.ks is not None),
            self.sel_rows,
            self.sel_cols,
            self.k,
            self.bc,
            len(work),
            self.n_jobs,
        ]
        for t in (self.pos_dev, self.rope[0], self.inp["cos"], self.masks[0], self.inp["keep_bits"]):
            cta.extend(fp.accessor_args(t))
        addrs = [t.buffer_address() for t in self._tensors]
        rta = [(w.core, [i, *addrs]) for i, w in enumerate(work)]
        source = fp.kernel_source(NAME, "tables.cpp")
        kernel = fp.reader_kernel(source, cores, cta, rta, defines=[("VA_MUTANT", str(self.mutant))])
        cbs = [fp.cb_descriptor(0, UINT32, p2_l1_bytes(), 1, cores)]
        return fp.program_descriptor([kernel], cbs)

    def run(self):
        """Launch P2 (traceable: only buffer addresses are baked, all persistent)."""
        if self._program is None:
            self._program = self._build_program()
        return fp.run_program(self._tensors, self._program)

    def check(self, model, npos) -> list:
        """CHECK mode (``QWEN4_VERDICT_ADVANCE_CHECK=1``): every device's copy of the 7 masks and the 8 tables == the bytes the HOST path would feed for the positions ``npos`` of the next round (the very builders of
        ``MtpV2Model._feed_positions`` / ``PleLaneRing.set_taps`` / ``set_write0``).  Returns the list of mismatches ("name dev d").  Slow: readbacks of every tensor of every device.
        """
        bad = []
        npos = np.asarray(npos, dtype=np.int64)
        ring = model.ple_lane
        for m, off in enumerate(mask_offsets()):
            want = ring._onehot([int(p) + off for p in npos]).bfloat16()
            for dev, a in enumerate(model.parts.read_all(self.masks[m])):
                if not torch.equal(
                    a.reshape(want.shape).contiguous().view(torch.int16), want.contiguous().view(torch.int16)
                ):
                    bad.append(f"PLE mask {m} dev {dev}")
        owner = model._va_owner
        hosts = owner.lane_pos_hosts(model._lane_pos_list(npos), model.v2.pd, model.pairs)
        if hosts is None:
            return bad + ["no host tables to compare (the first feed has not run)"]
        for name in P2_NAMES:
            for dev, (h, a) in enumerate(zip(hosts, model.parts.read_all(self.inp[name]))):
                t, dt, lay = owner.mix.chain.ksplit_host(h)[name]
                want = ttnn.to_torch(ttnn.from_torch(t, dtype=dt, layout=lay))
                a = a.reshape(want.shape)
                ok = (
                    torch.equal(a.contiguous().view(torch.int16), want.contiguous().view(torch.int16))
                    if want.dtype == torch.bfloat16
                    else torch.equal(a.to(torch.int64) & 0xFFFFFFFF, want.to(torch.int64) & 0xFFFFFFFF)
                )
                if not ok:
                    bad.append(f"QSA table {name} dev {dev}")
        return bad
