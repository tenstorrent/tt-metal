# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The DFly2 drafter's state between passes on the device (tenstorrent/tt-metal#68939; specification
hy4_specs/dfly2_device_spec.md sections 3.3, 3.4 R1 to R3, WP3).

What a conversation drafts from (spec 1.11) is, per token row of the preceding decode pass: the final normed hidden
h of the row (scaled by its own scalar and projected, as the fusion takes it: the KEPT ROW) and the selection each
of the five paired backbone layers made for the row (the SNAPSHOTS). Both are written by every decode pass for all
8 rows and read by the next pass's draft section through the source page (fused/model walk.py, the DFly2 form).

    Snapshots   five DRAM tensors, one per paired layer L[i] = 61, 65, 69, 73, 77, each the shape of the cut's
                selection table (fused/indexer_scan Cut: uint32 [1 + 8, 2048] ROW_MAJOR a chip: the counts row, then
                each row's stripe rows on this chip, best first), written by a copy program behind the cut of L[i]
                (kernels/snap_copy.cpp; fused/model program.py Stack.layer_programs runs LayerState.snap there). The
                entries are stripe rows by POSITION, so a snapshot stays valid through the frame tables (R2).
    Kept rows   one DRAM tensor of rows pages in the root site's layout (fused/ihc_site layout.rows_to_pages, BF16:
                the F format of the site) holding r(h) (h H''^T) for the 8 rows: the keep (K) behind the HEAD.
    Keep (K)    behind the verify pass's HEAD (EndsHead.rs_stat: the root's site derives r(h) = rsqrt(mean(h^2) +
                eps) of the h it hands over, RS-stat): the fusion's hidden half H'' on every chip (fused/projections
                units on the chip's 192 input columns of the hub's x, the parameter page's scalar 1), the gather of the
                32 partials to the root's F (the MLP half's transport), RS-scale (fused/ihc_site rs_scale_program:
                F * r(h) of each row) into the kept rows. Programs 3 and 4 of fused/mtp/block_input.py
                DeviceBlockInput with the drafter's stream and the row's own scalar instead of a constant.
    Validity    (host) R3: a block drafts only if its conversation ran in the immediately preceding decode pass; its
                source row there is (its first row in that pass) + (drafts accepted in that pass). Prefill passes
                and KV copies leave the state (R1: DRAM); a decode pass rewrites all of it; a pass whose results the
                host dropped invalidates all of it.

DRAM (one chip): 5 x 9 x 8 KB snapshots + 96 KB kept rows = 456 KB on the root (the snapshots on every chip);
spec 3.3's estimate 0.5 MB. L1: RS-stat and RS-scale none (the scalars are face 1 of the root site's statistic
page); the keep's hidden half KEEP_L1 = 1,600 B a core (its parameter page, 1,536 B on the hub, and its units' go
words, 64 B: fused/projections ProjProgram), which the L1 allocator takes on every core. On the mock, 6 layers, the
decode model leaves MODEL_L1_LEFT = 1,536 B for that on the RING_EXTRA ring (L1 tensors 582,848 B a core; with the
keep 584,448 B, the MTP draft form's figure): its first layer program's buffers then clash with the go words by
64 B. So a mesh for a model with the keep is opened as the draft form's is, with worker_l1() (decode_model
ring_worker_l1(draft=True): the ring DRAFT_RING_EXTRA = 16,256 B longer than the default, 128 B shorter than
RING_EXTRA; fused/mtp/tests/test_draft_ring.py found no added stalled launch for 16,192 .. 16,576 B). The serving
form's default ring leaves 16 KB either way.

Board proofs (tests/test_state_board.py, not run without HY4_DFLY2_BOARD=1): snapshots equal read_selection at those
layers; the 8 scalars equal rsqrt(mean(h^2) + 1e-5) of read_hidden; kept rows against the host control's
r (h H''^T) in the stored format; logits bit-equal with and without the capture; the state intact across a prefill
pass and a KV copy between two decode passes.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

import ttnn
from models.experimental.hy4_preview.fused.kv_store import frames as kv_frames
from models.experimental.hy4_preview.fused.projections import layout as _PL
from models.experimental.hy4_preview.reference import dfly2 as D

ROWS = 8
TOPK = 2048  # a selection row (fused/indexer_scan TOPK, the sparse row reader's COUNT_CAP)
PAIRED = D.Dfly2Config().target_layers  # (61, 65, 69, 73, 77)
NONE = -1  # Block.src / a source of no valid state
KERNEL_DIR = __import__("pathlib").Path(__file__).resolve().parent / "kernels"
SNAP_CORE = (0, 0)  # the copy's one core a chip (the program runs alone between the cut and P2)
# the keep's L1 a core: its parameter page (Keep.meta: META_IN_WORDS uint16) and its units' go words (ProjProgram:
# 16 uint32 a core)
KEEP_L1 = 2 * _PL.META_IN_WORDS + 4 * 16
MODEL_L1_LEFT = 1536  # what the decode model leaves a core on the RING_EXTRA ring (mock, 6 layers, test_state)
_ITEM = {ttnn.uint32: 4, ttnn.int32: 4, ttnn.float32: 4, ttnn.bfloat16: 2, ttnn.uint16: 2}


def worker_l1() -> int:
    """ttnn.open_mesh_device(worker_l1_size=) for a decode model with the keep: the draft form's ring (module
    docstring: the keep's KEEP_L1 does not fit the RING_EXTRA ring)."""
    from models.experimental.hy4_preview.fused.model.decode_model import ring_worker_l1

    return ring_worker_l1(draft=True)


def dram_bytes(tensor) -> int:
    """A chip's bytes of a replicated DRAM tensor (its shape is a chip's)."""
    n = 1
    for d in tuple(tensor.shape):
        n *= int(d)
    return n * _ITEM[tensor.dtype]


def _is_mock() -> bool:
    from models.experimental.hy4_preview.fused.layer_common import transport as tp

    return tp.is_mock()


def _run(io, desc) -> None:
    (ttnn.experimental.prepare_generic_op if _is_mock() else ttnn.generic_op)(io, desc)


def stripe_positions(rows: torch.Tensor, chip: int) -> torch.Tensor:
    """A chip's stripe rows -> the positions they hold (fused/kv_store frames: 128 positions a chip and turn;
    fused/model DecodeModel.read_selection's arithmetic)."""
    rows = rows.to(torch.int64)
    return (
        rows // kv_frames.STRIPE_BLOCK * kv_frames.CHIPS + chip
    ) * kv_frames.STRIPE_BLOCK + rows % kv_frames.STRIPE_BLOCK


# ---------------------------------------------------------------------------------------------------------------
class Snapshots:
    """The five selection snapshots (R2) on every chip of ``mesh_device``, and their copy programs."""

    def __init__(self, mesh_device, layers=PAIRED, users=ROWS, core=SNAP_CORE):
        self.mesh, self.layers, self.users, self.core = mesh_device, tuple(layers), int(users), tuple(core)
        self.tables = [
            ttnn.from_torch(
                torch.zeros(1, 1, 1 + self.users, TOPK, dtype=torch.int32),
                dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=mesh_device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            for _ in self.layers
        ]
        self._programs = {}

    def nbytes(self) -> int:
        """DRAM bytes a chip (of the tables as allocated)."""
        return sum(dram_bytes(t) for t in self.tables)

    def copy_program(self, i: int, table):
        """(io, MeshProgramDescriptor): every chip copies ``table`` (the cut's selection table) into snapshot i."""
        key = (i, int(table.buffer_address()))
        if key in self._programs:
            return self._programs[key]
        dst = self.tables[i]
        assert tuple(table.shape) == tuple(dst.shape), (tuple(table.shape), tuple(dst.shape))
        page = TOPK * 4
        cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(*self.core), ttnn.CoreCoord(*self.core))])
        cb = ttnn.CBDescriptor(
            total_size=2 * page,
            core_ranges=cores,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.uint32, page_size=page)],
        )
        ct = [1 + self.users, page, 0]
        ct += list(ttnn.TensorAccessorArgs(table).get_compile_time_args())
        ct += list(ttnn.TensorAccessorArgs(dst).get_compile_time_args())
        rt = ttnn.RuntimeArgs()
        rt[self.core[0]][self.core[1]] = [int(table.buffer_address()), int(dst.buffer_address())]
        kernel = ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "snap_copy.cpp"),
            core_ranges=cores,
            compile_time_args=ct,
            runtime_args=rt,
            defines=[],
            config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0),
        )
        desc = ttnn.ProgramDescriptor(kernels=[kernel], semaphores=[], cbs=[cb])
        rows, cols = tuple(self.mesh.shape)
        mesh_desc = ttnn.MeshProgramDescriptor()
        for r in range(rows):
            for c in range(cols):
                coord = ttnn.MeshCoordinate(r, c)
                mesh_desc[ttnn.MeshCoordinateRange(coord, coord)] = desc
        self._programs[key] = ([table, dst], mesh_desc)
        return self._programs[key]

    def copy(self, i: int, table) -> None:
        """Run snapshot i's copy alone (tests)."""
        _run(*self.copy_program(i, table))

    def attach(self, stack) -> list:
        """Give the paired layers of ``stack`` (fused/model program.py Stack, after set_indexer: the cut exists)
        their copy program as LayerState.snap: Stack.layer_programs runs it right behind the layer's cut. Returns
        the keys of the layers it was given to. A paired layer must be a full-indexer layer (its own cut)."""
        assert getattr(stack, "cut", None) is not None, "the snapshots copy the cut's table: Stack.set_indexer first"
        by_key = {state.key: state for state in stack.layers}
        done = []
        for i, layer in enumerate(self.layers):
            state = by_key.get(layer)
            if state is None:
                continue
            assert state.full, f"layer {layer}: a paired layer runs its own indexer (spec 1.4)"
            state.snap = self.copy_program(i, stack.cut.table)
            done.append(layer)
        return done

    @staticmethod
    def detach(stack) -> None:
        for state in stack.layers:
            if getattr(state, "snap", None) is not None:
                state.snap = None

    # ---- host side
    def read(self, i: int, device: int = 0):
        """(counts int64 [users], stripe rows int64 [users, 2048]) of snapshot i on chip ``device``."""
        t = ttnn.to_torch(ttnn.get_device_tensors(self.tables[i])[device]).to(torch.int64) & 0xFFFFFFFF
        t = t.reshape(1 + self.users, TOPK)
        return t[0, : self.users], t[1:]

    def selection(self, i: int, row: int | None = None) -> list:
        """Per token row the sorted positions snapshot i holds over all chips (DecodeModel.read_selection's form);
        ``row``: that row's only."""
        ttnn.synchronize_device(self.mesh)
        picked = [[] for _ in range(self.users)]
        for d in range(self.mesh.get_num_devices()):
            counts, rows = self.read(i, d)
            for u in range(self.users):
                picked[u].append(stripe_positions(rows[u, : int(counts[u])], d))
        out = [torch.cat(p).sort().values for p in picked]
        return out if row is None else out[row]


# ---------------------------------------------------------------------------------------------------------------
class Keep:
    """K (spec 3.4): behind the verify pass's HEAD, the rows' kept hidden half r(h) (h H''^T) in a DRAM tensor of the
    root. ``model``: a DecodeModel (its Stack's MLP-half transport, hub and site; its HEAD's rs_stat is switched on
    here); ``stream``: the fusion's hidden half as a mesh stream (fused/dfly2 weights.load_halves()["fusion_hidden"],
    no scalar folded in). ``launch()`` queues the three programs:

      hidden   on every chip a fused/projections program of 48 units whose input buffer is the chip's 6 tiles of the
               hub's x range, where the HEAD's broadcast left h; they write the chip's partial [8, 6144] into the
               hub's output range (the parameter page's scalar: 1)
      gather   the MLP half's transport alone (layer_common xfer_hub.cpp): every chip's partial summed into the root
               site cores' F (BF16)
      scale    fused/ihc_site rs_scale_program on the root: F * r(h) of each row (the HEAD's RS-stat left r(h) in
               face 1 of the site's statistic page) -> the kept rows (``kept``)
    """

    def __init__(self, model, stream, fmt="bfp8", fidelity="recommended", kept=None):
        from models.experimental.hy4_preview.fused.layer_common import transport as tp
        from models.experimental.hy4_preview.fused.model.program import HUB_OUT, HUB_X, PAYLOAD
        from models.experimental.hy4_preview.fused.projections import layout as L
        from models.experimental.hy4_preview.fused.projections import program as P
        from models.experimental.hy4_preview.fused.dfly2 import weights as W

        st, mesh = model.st, model.mesh
        self.model, self.st, self.mesh = model, st, mesh
        assert st.alias_hub and st.mt is not None
        chips = mesh.get_num_devices()
        assert chips == W.CHIPS, chips
        model.head.rs_stat = True
        hub = tuple(st.hub)
        columns = L.TILE * 6
        tiles, tile_bytes = columns // L.TILE, 2 * L.TILE * ROWS
        # the parameter page (the rows' scalar 1: the scalar is RS-scale's, behind the gather) and the status words
        # in the hub core's arena behind the HEAD's ranges (as DeviceBlockInput's)
        self.meta = tp.core_buffer(mesh, [hub], 2 * L.META_IN_WORDS, ttnn.uint16, width=L.META_IN_WORDS)
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(
                L.meta_words(scale=torch.ones(ROWS)).reshape(1, -1),
                dtype=ttnn.uint16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
            ),
            self.meta,
        )
        self.status_offset = -(-max(model.head.a_end, HUB_OUT + PAYLOAD) // 4096) * 4096
        self.status_bytes = 4 * P.STATUS_WORDS
        assert self.status_offset + self.status_bytes <= st.arena_bytes
        status_address = st.a.at(self.status_offset)
        units = W.half_units(torch.zeros(columns, D.Dfly2Config().hidden_size))
        grid = mesh.compute_with_storage_grid_size()
        order = sorted(
            ((x, y) for x in range(grid.x) for y in range(grid.y) if (x, y) != hub),
            key=lambda c: (-abs(c[0] - hub[0]), c[0], c[1]),
        )
        x_base = st.a.at(HUB_X)
        self.stream = stream
        # (what every hidden half of the drafter is built with: the keep's, Z's G_h' and U_h', the steps' D; spec 3.4
        # R6 decision 2: they share this parameter page and the go words of the first: ``half``)
        self._half_kw = dict(
            units=units,
            x_tiles=tiles,
            out_tiles=len(units) * W.UNIT_CT,
            fmt=fmt,
            cores=order[: len(units)],
            hub=hub,
            hub_buffers={
                "x": x_base,
                "out": st.a.at(HUB_OUT),
                "stat": status_address,  # (never written: no unit has FIN_STAT)
                "meta": tp.address(self.meta),
                "status": status_address,
            },
            fidelity=fidelity,
            tile_bytes=tiles * tile_bytes,
        )
        self.op = self._proj(stream)
        self.hidden = self._half_program(self.op, stream)
        # the gather: the transport alone, the root's source its own hub x range (DeviceBlockInput's program 4)
        t = st.mt
        out_address = st.a.at(HUB_OUT)
        sites = [(c.x, c.y) for c in st.site.cores]
        per = len(sites) // t.parts
        targets = [sites[k * per : (k + 1) * per] for k in range(t.parts)]
        gather = ttnn.MeshProgramDescriptor()
        hx, hy = t.hub_core
        for coord in t.topo.chips:
            desc = ttnn.ProgramDescriptor(kernels=[], semaphores=[], cbs=[])
            rt = ttnn.RuntimeArgs()
            rt[hx][hy] = (
                [int(coord == t.topo.root), t.x_address, t.payload_bytes]
                + t.x_source_args()
                + [out_address]
                + t.feed_args(coord)
            )
            desc.kernels = [
                ttnn.KernelDescriptor(
                    kernel_source=str(tp.KERNEL_DIR / "xfer_hub.cpp"),
                    core_ranges=tp.core_set([t.hub_core]),
                    compile_time_args=[],
                    runtime_args=rt,
                    defines=t.defines,
                    config=ttnn.DataMovementConfigDescriptor(
                        processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1
                    ),
                    compiler_include_paths=t.include_paths,
                )
            ]
            if t.topo.is_head(coord):
                t.add_reduce(desc, coord, targets, st.a.f.buffer_address())
            t.add_sender(desc, coord)
            gather[ttnn.MeshCoordinateRange(ttnn.MeshCoordinate(*coord), ttnn.MeshCoordinate(*coord))] = desc
        self.gather = ([x for x in t.io() if x is not None] + [st.a.arena, st.a.f], gather)
        # RS-scale on the root's site cores: F * r(h) -> the kept rows
        self.kept = kept if kept is not None else st.site.rows_dram(ttnn.bfloat16, device=mesh)
        s_io, s_desc = st.site.rs_scale_program(st.a.f, self.kept)
        scale = ttnn.MeshProgramDescriptor()
        root = ttnn.MeshCoordinate(*st.topo.root)
        scale[ttnn.MeshCoordinateRange(root, root)] = s_desc
        self.scale = (s_io, scale)
        ttnn.synchronize_device(mesh)

    def _proj(self, stream):
        from models.experimental.hy4_preview.fused.projections import program as P

        kw = {k: v for k, v in self._half_kw.items() if k not in ("units", "tile_bytes")}
        kw["hub_buffers"] = dict(kw["hub_buffers"])
        return P.ProjProgram(self.mesh, self._half_kw["units"], weights=stream, **kw)

    def _half_program(self, op, stream):
        """(io, MeshProgramDescriptor) of a hidden half on every chip: the chip's 6 tiles of the hub's x range (where
        a broadcast left the rows) through ``op``'s units into the hub's output range."""
        rows, cols = tuple(self.mesh.shape)
        x_base, step = self._half_kw["hub_buffers"]["x"], self._half_kw["tile_bytes"]
        proj = ttnn.MeshProgramDescriptor()
        io = None
        for c in range(self.mesh.get_num_devices()):  # the chip's columns: tiles 6 c .. 6 c + 5 of the hub's x range
            op.hub_addr["x"] = x_base + c * step
            desc, io = op.descriptor()
            coord = ttnn.MeshCoordinate(c // cols, c % cols)
            proj[ttnn.MeshCoordinateRange(coord, coord)] = desc
        io = [t for t in io if t is not stream] + [stream, self.st.a.arena, self.meta]
        return io, proj

    def half(self, stream):
        """Another hidden half of the drafter (Z's G_h' / U_h' on z, the steps' D: spec 3.4, WP7) on the keep's
        placement, parameter page and GO WORDS (spec 3.4 R6 decision 2: the four halves never run at the same time
        and their pages hold the same scalar 1): its own go tensor is freed and the keep's taken, as Stack.add_layer
        shares a program set's go words. No L1 beyond the keep's. Returns (io, MeshProgramDescriptor) for the x the
        hub's x range holds when it runs."""
        op = self._proj(stream)
        ttnn.deallocate(op.go)
        op.go = self.op.go
        return self._half_program(op, stream)

    def programs(self) -> list:
        """[(name, io, MeshProgramDescriptor)] in launch order (behind the HEAD, in the same trace)."""
        return [("keep_hidden", *self.hidden), ("keep_gather", *self.gather), ("keep_scale", *self.scale)]

    def launch(self) -> None:
        from models.experimental.hy4_preview.fused.model.program import Stack

        Stack.launch(self.programs())

    # ---- host side
    def read_kept(self, T: int = ROWS) -> torch.Tensor:
        """[T, 6144] fp32 of the kept rows on the root."""
        from models.experimental.hy4_preview.fused.ihc_site import layout

        ttnn.synchronize_device(self.mesh)
        root = self.st.topo.chip(self.st.topo.root)
        return layout.pages_to_rows(ttnn.to_torch(ttnn.get_device_tensors(self.kept)[root]).float()[0, 0], T)

    def read_scalars(self, T: int = ROWS) -> torch.Tensor:
        """[T]: r(h) the HEAD's RS-stat left on the root's site (core 0)."""
        ttnn.synchronize_device(self.mesh)
        site = self.st.site
        root = self.st.topo.chip(self.st.topo.root)
        page = ttnn.to_torch(ttnn.get_device_tensors(site.stat)[root]).float()[0, 0][:, :32]
        return page[:ROWS, site.RS_COLUMN][:T].contiguous()

    def read_status(self) -> dict:
        """The hidden half's units' status words of every chip that are not at rest (DeviceBlockInput's form)."""
        import numpy as np

        a, out = self.st.a, {}
        for coord in self.st.topo.chips:
            raw = a.arena_bytes(a.read_arena(coord), tuple(self.st.hub), self.status_offset, self.status_bytes)
            try:
                self.op.check_status([int(v) for v in np.frombuffer(raw, dtype=np.uint32)])
            except AssertionError as e:
                out[coord] = str(e)[:200]
        return out


def host_kept(hidden: torch.Tensor, stored_halves, eps: float = 1e-5) -> torch.Tensor:
    """The host control of the kept rows: r(h) (h H''^T) with H'' as the device stores it (``stored_halves``:
    per chip its [192, 6144] right operand in the stored values, fused/projections layout.stored_stream or
    weights.half_from_stream of the loaded stream), the 32 partials summed, h as the HEAD handed it over (BF16)."""
    h = hidden.float()
    cols = h.shape[1] // len(stored_halves)
    partial = sum(h[:, c * cols : (c + 1) * cols] @ w.float() for c, w in enumerate(stored_halves))
    return D.row_scale(h, eps)[:, None] * partial


# ---------------------------------------------------------------------------------------------------------------
@dataclass
class Entry:
    first: int  # the conversation's first row in the pass
    accepted: int  # drafts accepted there (a prompt-forced block: its rows - 1, every token was the host's)


class Validity:
    """R3 on the host: which conversation may draft in the next decode pass, and from which source row.

    The device's draft state is ONE set of 8 rows (the kept rows and the snapshot rows of the last decode pass):
    every decode pass rewrites all of it, a prefill pass and a KV copy leave it (R1). So a conversation's state is
    valid only if it ran in the immediately preceding decode pass, and then its source row is (its block's first row
    there) + (drafts accepted there) (spec 3.4 R3, 3.7 Block.src)."""

    def __init__(self):
        self.last = {}  # conversation -> Entry of the last decode pass whose results the host used

    def decode_pass(self, blocks) -> None:
        """The results of a decode pass the host used: blocks = [(conversation, first row, rows, accepted)], every
        block of the pass (a block one row wide has accepted 0)."""
        last, taken = {}, set()
        for conv, first, rows, accepted in blocks:
            assert conv not in last, f"conversation {conv!r} twice in one pass"
            assert 0 <= first and first + rows <= ROWS and 0 <= accepted < rows, (conv, first, rows, accepted)
            span = set(range(first, first + rows))
            assert not span & taken, f"conversation {conv!r}: rows {sorted(span & taken)} taken twice"
            taken |= span
            last[conv] = Entry(int(first), int(accepted))
        self.last = last

    def dropped_pass(self) -> None:
        """A decode pass ran whose results the host did not use (a walk mismatch's fallback): it rewrote the state of
        every row, so no conversation has a valid one."""
        self.last = {}

    def other_pass(self) -> None:
        """A prefill pass, a KV copy, a park or a pull: the draft state is DRAM and stays (R1)."""

    def src(self, conversation) -> int:
        """The conversation's source row for the next decode pass, or NONE (-1)."""
        e = self.last.get(conversation)
        return NONE if e is None else e.first + e.accepted

    def width(self, conversation, want: int) -> int:
        """The rows the conversation's block may take: ``want`` with a valid state, else 1 (R3)."""
        return int(want) if self.src(conversation) != NONE else 1

    def check(self, blocks) -> None:
        """A layout's blocks [(conversation, src, rows)] against the rule: a block wider than one row has a source
        equal to the one this object gives; a block with NONE is one row wide."""
        for conv, src, rows in blocks:
            src = NONE if src is None else int(src)
            if rows > 1:
                assert src != NONE, f"conversation {conv!r}: {rows} rows without a valid draft state"
                assert src == self.src(
                    conv
                ), f"conversation {conv!r}: source {src}, the last pass gives {self.src(conv)}"


# ---------------------------------------------------------------------------------------------------------------
class DraftState:
    """The device state of the drafter on a DecodeModel's mesh: the snapshots, the keep, the validity rule."""

    def __init__(self, model, fusion_stream=None, layers=None, fmt="bfp8"):
        """layers: the paired backbone layers (None: the model's draft section's, else spec 1.4's PAIRED)."""
        self.model = model
        drafter = getattr(model, "drafter", None)
        if layers is None:
            layers = PAIRED if drafter is None else drafter.paired
        self.snapshots = Snapshots(model.mesh, layers)
        self.keep = None if fusion_stream is None else Keep(model, fusion_stream, fmt=fmt)
        self.validity = Validity()

    def attach(self) -> list:
        """The snapshot copies into the model's layer programs (before its first step: a trace keeps what it
        captured), and the snapshots as the selection tables of the model's draft layers (fused/dfly2 section.py,
        when it has a draft section). Returns the paired layers the model has."""
        done = self.snapshots.attach(self.model.st)
        drafter = getattr(self.model, "drafter", None)
        if drafter is not None and drafter.states is not None:
            drafter.set_snapshots(self.snapshots)
        return done

    def programs(self) -> list:
        """The keep's programs, to queue behind the HEAD."""
        return [] if self.keep is None else self.keep.programs()

    def nbytes(self) -> dict:
        kept = 0 if self.keep is None else dram_bytes(self.keep.kept)
        return {"snapshots": self.snapshots.nbytes(), "kept": kept}
