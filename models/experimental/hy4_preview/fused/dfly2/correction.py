# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The DFly2 drafter's correction on the device: A, B and the S serial steps that make the drafts
(tenstorrent/tt-metal#68939; specification hy4_specs/dfly2_device_spec.md 1.6, 3.4 rows "Z" and "step", WP7).

    pass :  D-in | 5 x (P1 | P2 | MLP) | Z | A | B | S x step | IN (feed) | 78 layers | HEAD | K
                                         ^ RS-stat of z (EndsZ.rs_stat)   ^ the steps write the DRAFT page that the
                                                                            verify's IN (form 4) reads for DRAFT rows

The device's algebraic form of the reference's hidden correction (reference/dfly2.py Folded):

    once a pass   A = r(z) (z G_h'^T),  B = r(z) (z U_h'^T)           r(z) = rsqrt(mean(z^2) + eps): Z's RS-stat
    each step     g = TG[prev] + A,  u = TU[prev] + B,  m = silu(g) * u,  c = z + D m,  id = argmax lm_head(c)

Programs (every one an existing program with other tensors, except corr and z_load):

    A, B      the keep's hidden-half placement on the hub's x (z, where Z's broadcast left it): Keep.half(G_h' / U_h')
              (the keep's parameter page and go words: spec 3.4 R6 decision 2), the keep's gather into the root's F,
              RS-scale (fused/ihc_site rs_scale_program: F * r(z), Z's RS-stat in face 1 of the statistic page) into a
              DRAM tensor of rows pages (``a`` / ``b``, BF16)
    a step    tg_gather / tg_spread  IN's gather on the table TG in FORM 5 (kernels/embed_hub.cpp HY4_IN_WALK == 5:
                                     the root broadcasts the PREV ids, walk.py dfly_prev: row r takes the token row
                                     r - 1 runs, from FED as D-in left it and the DRAFT page as the step before left
                                     it) and the root's spread of the rows into a range of the site's y (BF16, the
                                     site's rows layout; nothing reads y between this and the step's head)
              tu_gather / tu_spread  the same on TU, the spread into F (and the streams zero, the coefficient page
                                     "post = 1 on stream 0": the constants of D-in's form)
              corr                   the root site cores (fused/ihc_site corr_program, HY4_IHC_CORR): m = silu(TG + A)
                                     * (TU + B) fp32 in the SFPU, handed as BF16 to the sender core as the norm's
                                     output is; the MLP transport's broadcast of m to every chip's hub x
                                     (kernels/z_hub.cpp takes the count; with ``record`` the root's copies m to DRAM)
              z_load / z_post        kernels/z_load.cpp: F = z (the DRAM copy of Z, kernels/z_hub.cpp), then the
                                     root site's post-mix (MlpLayer.post_program): stream 0 = z
              d_half / d_gather      Keep.half(D) on the hub's x (m), the keep's gather: F = D m
              head                   an EndsHead on the site entry "step" (the head site of Z's form with the norm's
                                     weight ONES; fused/dfly2 section.py Drafter.sites): its post-mix makes stream 0 =
                                     z + D m = c, its pre-mix and norm hand bf16(c * rsqrt(mean(c^2) + eps)) to the
                                     units: the LM head of the step (BF16: the HEAD's stream; BFP8: a copy of it as
                                     the draft head's, moe stream_reader HY4_STREAM_RT), greedy; the root writes the 8
                                     ids to the DRAFT page (the write pack's slot 1). It shares the HEAD's sync words
                                     (EndsHead(share=)): no L1 tensor.

Deviation from the specification (stated): "LM head on c WITHOUT a norm" is built as the head site with its norm's
weight ones. The norm multiplies each row by one positive scalar, which an argmax does not see: in exact arithmetic
the ids are the head's on c; the device's logits are those of bf16(c r(c)) in place of bf16(c), a rounding
difference of the order of c's own BF16 rounding, which can move an id only at a near tie (spec 3.0: acceptance,
never a committed token). The host control (fused/dfly2 control.py device_step) computes the device's form. No site
kernel text was needed for it.

The prev wiring (spec 3.4 "Steps over all rows at once"): every step runs all 8 rows; row first + j of a block takes
t_a (j = 1) or draft j - 1 of the step before (j >= 2), so it holds its final draft from step j on; S = (the widest
block) - 1 steps make every row final. Rows that are final are recomputed to the same value (their inputs no longer
change). A TOKEN row's own output is never fed (form 4 feeds its token).

L1 (spec 3.4 R6): none. A, B, z, m and the logits are DRAM; the tables are DRAM, sharded by token id; the head's
sync words are the HEAD's; the halves' parameter page and go words are the keep's; scratch is program buffers.

Lines start with HY4_DF7.
"""

from __future__ import annotations

import torch
from loguru import logger

import ttnn
from models.experimental.hy4_preview.fused.dfly2 import weights as WT
from models.experimental.hy4_preview.fused.dfly2.state import ROWS

KERNEL_DIR = __import__("pathlib").Path(__file__).resolve().parent / "kernels"
HEADS = ("bf16", "bfp8")  # the step head's stream: the HEAD's BF16 stream, or a BFP8 copy of it (drafts only)
STEP_PROGRAMS = (
    "tg_gather",
    "tg_spread",
    "tu_gather",
    "tu_spread",
    "corr",
    "z_load",
    "z_post",
    "d_half",
    "d_gather",
    "head",
)


def _root_only(stack, desc):
    mesh_desc = ttnn.MeshProgramDescriptor()
    root = ttnn.MeshCoordinate(*stack.topo.root)
    mesh_desc[ttnn.MeshCoordinateRange(root, root)] = desc
    return mesh_desc


def _post_stream0(stack):
    """The constants of an IN spread whose coefficient page is "post = 1 on stream 0" (D-in's: fused/dfly2 d_in.py)."""
    from models.experimental.hy4_preview.fused.ihc_site import layout as ihc_layout

    site = stack.site
    post = torch.zeros(ROWS, 4)
    post[:, 0] = 1.0
    coef = ihc_layout.coef_to_page(torch.zeros(ROWS, 4), post, site.lanes)
    consts = torch.cat([torch.zeros(32, 32 * site.px), coef], dim=1)
    return ttnn.from_torch(
        consts.reshape(1, 1, 32, -1),
        dtype=ttnn.float32,
        layout=ttnn.TILE_LAYOUT,
        device=stack.mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def y_view(stack):
    """The range of the root site's y that the TG rows go to: the first py BF16 rows pages of each site core's y shard
    (fused/ihc_site View). y is the pre-mix's output; nothing reads it between a step's spread of TG and its corr."""
    from models.experimental.hy4_preview.fused.ihc_site.op import View

    site, y = stack.site, stack.a.y
    root = stack.topo.chip(stack.topo.root)
    if hasattr(y, "offset"):
        assert y.nbytes >= site.py * 2048, (y.nbytes, site.py)
        return View(y.tensor, y.offset, site.py * 2048, ttnn.bfloat16, y.io)
    assert y.dtype == ttnn.float32, y.dtype
    return View(ttnn.get_device_tensors(y)[root], 0, site.py * 2048, ttnn.bfloat16, y)


def _table_in_class():
    from models.experimental.hy4_preview.fused.model import ends_fused as EF

    class TableIn(EF.EndsIn):
        """A correction token table (TG or TU) through IN's gather in form 5 (EndsIn(sharded=True): held once on the
        mesh, sharded by token id), its spread with D-in's constants (post = 1 on stream 0) into ``f`` (None: the
        site's F)."""

        def __init__(self, stack, table, f=None):
            super().__init__(stack, table, sharded=True)
            self.f_target = f
            ttnn.deallocate(self.consts)
            self.consts = _post_stream0(stack)

        def sites(self):
            out = super().sites()
            if self.f_target is None:
                return out
            ((site, streams, coef, _, row0),) = out
            return [(site, streams, coef, self.f_target, row0)]

    return TableIn


class Correction:
    """A and B and the correction steps of a DecodeModel(dfly=True, walk=True) with its draft section, the drafter's
    state and D-in attached (fused/dfly2 section.py Drafter.attach_in). Built once; ``Drafter.attach_correction``
    puts its programs into every pass.

    out / want: the converted drafter (default: the drafter's: Drafter.out and its run stamp) for the tables TG, TU
        (weights.load_tables) and the halves G_h', U_h', D (weights.load_halves); ``tables`` / ``halves``: those in
        place of the files ({"gate", "up"}: torch [vocab, 6144]; {"gate_hidden", "up_hidden", "down"}: mesh streams)
    head: the step head's stream, "bf16" (the HEAD's) or "bfp8" (a BFP8 copy, 25 MB a chip more DRAM); use_head()
        builds the other one later (before the programs that use it are captured)
    record: the root's hub also copies m of every step to a DRAM tensor (``read_m``; tests)
    keep_logits: the step head's units also write their logits to a DRAM tensor (``read_logits``; tests)
    """

    def __init__(
        self, model, out=None, want=None, head="bf16", record=False, keep_logits=False, tables=None, halves=None
    ):
        from models.experimental.hy4_preview.fused.model import ends_fused as EF

        dr = model.drafter
        assert (
            model.dfly and model.walk and model.wpack is not None
        ), "the correction: DecodeModel(dfly=True, walk=True)"
        assert (
            dr is not None and dr.d_in is not None and dr.state is not None and dr.state.keep is not None
        ), "the correction behind D-in and the keep: Drafter.attach_in first"
        assert dr.z is not None and dr.z._program is None, "Z's RS-stat is switched on before Z's program is built"
        st, mesh = model.st, model.mesh
        self.model, self.dr, self.st, self.mesh = model, dr, st, mesh
        self.keep = dr.state.keep
        self.site_index = dr.site_indices(model.layers)["step"]
        dr.z.rs_stat = True  # (Z's RS-stat: r(z) in face 1 of the root site's statistic page for A's and B's RS-scale)
        out = dr.out if out is None else out
        want = dr._want() if want is None and (tables is None or halves is None) else want
        if tables is None:
            tables = WT.load_tables(out, want, names=("gate", "up"))
        if halves is None:
            halves = WT.load_halves(mesh, out, want)
            ttnn.deallocate(halves.pop("fusion_hidden"))  # (the keep holds its own)
        self.halves = {k: halves[k] for k in ("gate_hidden", "up_hidden", "down")}
        TableIn = _table_in_class()
        self.y = y_view(st)
        self.tg = TableIn(st, tables["gate"], f=self.y)
        self.tu = TableIn(st, tables["up"])
        assert self.tg.vocab == self.tu.vocab == model.vocab, (self.tg.vocab, self.tu.vocab, model.vocab)
        self.a = st.site.rows_dram(ttnn.bfloat16, device=mesh)
        self.b = st.site.rows_dram(ttnn.bfloat16, device=mesh)
        self.record = bool(record)
        self.m = None
        if self.record:
            self.m = ttnn.from_torch(
                torch.zeros(1, 1, EF.K_TILES, EF.ROW_TILE // 2),
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=mesh,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
        self.logits = EF.logits_tensor(mesh) if keep_logits else None
        self.heads = {}
        self.head = None
        self.use_head(head)
        self._programs = {}
        ttnn.synchronize_device(mesh)
        logger.info(
            f"HY4_DF7 correction: tables TG / TU sharded by token id ({self.tg.vocab} rows), halves G_h' U_h' D on the "
            f"keep's placement, step head on site {self.site_index} ({head}, the HEAD's sync words); L1 tensors a core "
            f"{st.l1_bytes()} B"
        )

    # ---- the step head
    def use_head(self, fmt: str) -> None:
        """The step head's stream from here on: "bf16" (the HEAD's stream) or "bfp8" (built at the first call).
        Before the programs that use it are built into a trace (a trace keeps what it captured)."""
        from models.experimental.hy4_preview.fused.model import ends_fused as EF

        assert fmt in HEADS, fmt
        if fmt not in self.heads:
            stream = self.model.head.stream
            if fmt == "bfp8":
                from models.experimental.hy4_preview.fused.projections import prepare as PP

                (head_w,) = PP.checkpoint_tensors(["lm_head.weight"])
                stream = EF.head_stream(
                    self.mesh,
                    lambda c: head_w[c * EF.VOCAB_PER_CHIP : (c + 1) * EF.VOCAB_PER_CHIP],
                    dtype=ttnn.bfloat8_b,
                )
            self.heads[fmt] = EF.EndsHead(self.st, self.site_index, stream, K=1, share=self.model.head)
        self.head = fmt

    # ---- the programs
    def _corr_program(self):
        """corr on the root's site cores, the sender's broadcast of m, every chip's hub (kernels/z_hub.cpp)."""
        from models.experimental.hy4_preview.fused.dfly2.section import KERNEL_DIR as SE_KERNELS
        from models.experimental.hy4_preview.fused.layer_common import transport as tp
        from models.experimental.hy4_preview.fused.layer_common.sender import Sender
        from models.experimental.hy4_preview.fused.layer_mlp import program as M
        from models.experimental.hy4_preview.fused.model import ends_fused as EF
        from models.experimental.hy4_preview.fused.moe import program as MP

        st, mt, topo = self.st, self.st.mt, self.st.topo
        sink = self.m if self.m is not None else self.dr.z.z  # (accessor arguments only, when nothing is copied)
        hx, hy = st.hub
        mesh_desc = ttnn.MeshProgramDescriptor()
        io = list(mt.io())
        for coord in topo.chips:
            coord = tuple(coord)
            root = coord == topo.root
            rt = ttnn.RuntimeArgs()
            rt[hx][hy] = [mt.x_address, int(root and self.m is not None), sink.buffer_address()]
            hub = ttnn.KernelDescriptor(
                kernel_source=str(SE_KERNELS / "z_hub.cpp"),
                core_ranges=tp.core_set([tuple(st.hub)]),
                compile_time_args=[EF.K_TILES, EF.ROW_TILE]
                + list(ttnn.TensorAccessorArgs(sink).get_compile_time_args()),
                runtime_args=rt,
                defines=list(mt.defines),
                config=ttnn.DataMovementConfigDescriptor(
                    processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1
                ),
                compiler_include_paths=[str(MP.KERNEL_DIR), str(tp.KERNEL_DIR)],
            )
            desc = ttnn.ProgramDescriptor(kernels=[hub], semaphores=[], cbs=[])
            io.append(sink)
            if root:
                sender_noc, staging, ready, bit = mt.x_source_args()
                c_io, c_desc = st.site.corr_program(
                    self.y,
                    st.a.f,
                    self.a,
                    self.b,
                    dict(
                        sender=sender_noc,
                        staging=staging,
                        ready=ready,
                        ready_bit=bit,
                        gather=mt.word_address(tp.W_GATHER),
                        status=mt.word_address(tp.W_STATUS),
                        wait_limit=mt.wait_limit,
                    ),
                )
                desc.kernels = list(desc.kernels) + list(c_desc.kernels)
                desc.cbs = list(desc.cbs) + list(c_desc.cbs)
                desc.semaphores = list(desc.semaphores) + list(c_desc.semaphores)
                io += c_io
                sender = Sender(self.mesh, coord, M.SENDER, mt.word_address(tp.W_READY), st.wait_limit)
                mt.broadcast_op(sender)
                sender.finish(desc)
            mesh_desc[ttnn.MeshCoordinateRange(ttnn.MeshCoordinate(*coord), ttnn.MeshCoordinate(*coord))] = desc
        unique = []
        for t in io:
            if isinstance(t, ttnn.Tensor) and not any(t is u for u in unique):
                unique.append(t)
        return unique, mesh_desc

    def _z_load_program(self):
        """kernels/z_load.cpp on the root's site cores: F = z (the DRAM copy Z's root hub wrote)."""
        from models.experimental.hy4_preview.fused.model.ends_fused import ROW_TILE, _address

        st, site, z = self.st, self.st.site, self.dr.z.z
        tiles = site.C // 32 // site.K
        assert tiles * ROW_TILE == site.py * 2048 and getattr(st.a.f, "dtype", ttnn.bfloat16) == ttnn.bfloat16
        f = _address(st.a.f)
        rt = ttnn.RuntimeArgs()
        for k, core in enumerate(site.cores):
            rt[core.x][core.y] = [int(z.buffer_address()), k * tiles, f]
        kernel = ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "z_load.cpp"),
            core_ranges=site.grid,
            compile_time_args=list(ttnn.TensorAccessorArgs(z).get_compile_time_args()) + [tiles, ROW_TILE],
            runtime_args=rt,
            defines=[],
            config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0),
        )
        desc = ttnn.ProgramDescriptor(kernels=[kernel], semaphores=[], cbs=[])
        return [z, st.a.f.io if hasattr(st.a.f, "offset") else st.a.f], _root_only(st, desc)

    def _scale_program(self, out):
        s_io, s_desc = self.st.site.rs_scale_program(self.st.a.f, out)
        return s_io, _root_only(self.st, s_desc)

    def _walk5(self):
        m = self.model
        return {
            "page": m.wpack.view(5),
            "steps": [],
            "drafts": m.wpack.view(1),
            "source": m.wpack.view(2),
            "form": 5,
        }

    def _build(self, key):
        if key in self._programs:
            return self._programs[key]
        m, keep = self.model, self.keep
        if key == "ab":
            progs = [
                ("a_half", *keep.half(self.halves["gate_hidden"])),
                ("a_gather", *keep.gather),
                ("a_scale", *self._scale_program(self.a)),
                ("b_half", *keep.half(self.halves["up_hidden"])),
                ("b_gather", *keep.gather),
                ("b_scale", *self._scale_program(self.b)),
            ]
        elif key == "step":
            tg_gather, tg_spread = self.tg.programs(m.ids_out, m.feed.force, step=None, walk=self._walk5())
            tu_gather, tu_spread = self.tu.programs(m.ids_out, m.feed.force, step=None, walk=self._walk5())
            progs = [
                ("tg_gather", *tg_gather),
                ("tg_spread", *tg_spread),
                ("tu_gather", *tu_gather),
                ("tu_spread", *tu_spread),
                ("corr", *self._corr_program()),
                ("z_load", *self._z_load_program()),
                ("z_post", *self.dr.states[0].mlp.post_program()),
                ("d_half", *keep.half(self.halves["down"])),
                ("d_gather", *keep.gather),
            ]
            assert tuple(n for n, _, _ in progs) == STEP_PROGRAMS[:-1]
        else:  # ("head", fmt)
            head = self.heads[key[1]]
            progs = [("head", *head.program(m.wpack.view(1), self.logits))]
        self._programs[key] = progs
        return progs

    def ab_programs(self) -> list:
        """[(name, io, MeshProgramDescriptor)] of A and B (behind Z)."""
        return list(self._build("ab"))

    def step_programs(self, s: int = 0) -> list:
        """The programs of step ``s`` (names with the suffix [s{s}]); every step is the same programs."""
        progs = self._build("step") + self._build(("head", self.head))
        return [(f"{name}[s{s}]", io, desc) for name, io, desc in progs]

    def programs(self, steps: int) -> list:
        """A, B and ``steps`` steps, in launch order (behind Z, in front of the verify's IN)."""
        out = self.ab_programs()
        for s in range(int(steps)):
            out += self.step_programs(s)
        return out

    # ---- host side (reads of DRAM tensors and of the pack; the device at rest)
    def _rows(self, tensor) -> torch.Tensor:
        from models.experimental.hy4_preview.fused.ihc_site import layout

        ttnn.synchronize_device(self.mesh)
        root = self.st.topo.chip(self.st.topo.root)
        return layout.pages_to_rows(ttnn.to_torch(ttnn.get_device_tensors(tensor)[root]).float()[0, 0], ROWS)

    def read_ab(self):
        """(A, B) [8, 6144] fp32 (BF16 values) as RS-scale wrote them."""
        return self._rows(self.a), self._rows(self.b)

    def read_m(self) -> torch.Tensor:
        """[8, 6144] m of the last step as the root's hub took it (``record``)."""
        from models.experimental.hy4_preview.fused.moe import layout as ML

        assert self.m is not None, "Correction(record=True)"
        ttnn.synchronize_device(self.mesh)
        root = self.st.topo.chip(self.st.topo.root)
        t = ttnn.to_torch(ttnn.get_device_tensors(self.m)[root]).float().reshape(self.m.shape[-2], -1)
        return ML.from_row_tiles(t)

    def read_x(self) -> torch.Tensor:
        """[8, 6144]: what the last step head's units read (bf16(c r(c))), from the root hub's x range."""
        ttnn.synchronize_device(self.mesh)
        return self.heads[self.head].read_hub(self.st.topo.root)["x"]

    def read_logits(self) -> torch.Tensor:
        """[8, vocab] fp32: the last step head's logits (``keep_logits``)."""
        from models.experimental.hy4_preview.fused.model import ends_fused as EF

        assert self.logits is not None, "Correction(keep_logits=True)"
        ttnn.synchronize_device(self.mesh)
        return EF.read_logits(self.logits).permute(1, 0, 2).reshape(ROWS, -1)

    def read_drafts(self) -> list:
        """The DRAFT page's 8 words (the write pack's slot 1 on the root) as the last step left them."""
        m = self.model
        ttnn.synchronize_device(self.mesh)
        return m.wpack.read_slot(1, chip=self.st.topo.chip(self.st.topo.root), n=ROWS)
