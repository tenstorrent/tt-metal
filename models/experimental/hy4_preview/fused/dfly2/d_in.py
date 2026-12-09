# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""D-in: the input of the DFly2 draft section on the device, with the walk inside it (tenstorrent/tt-metal#68939;
specification hy4_specs/dfly2_device_spec.md 3.4 row D-in, 3.6 "Kinds on the root, between the two IN programs",
section 9 ruling (a), WP6).

    pass :  D-in (walk) | 5 x (P1 | P2 | dense MLP) | Z | IN (feed) | 78 layers | HEAD | K
            ^ this module                               ^ the verify's IN in form 4 (DecodeModel._launch_in)

D-in is four programs, every one an existing program with other tensors except the restore:

    gather    the model's IN gather (fused/model ends_fused.py EndsIn._gather_program, kernels/embed_hub.cpp) in FORM 3
              on the drafter's fusion table T' (fused/dfly2 weights.py TABLES["fusion"], held once on the mesh, sharded by
              token id as the embedding table is): the ROOT does the walk of the pass before (walk.py dfly_in_walk:
              dfly_walk, start = position - index), and broadcasts 128 B: the table ids (a first row's token, the mask
              id 120009 on a DRAFT row: T'[120009] = E[120009]) | positions | src | start. EVERY chip's hub writes its
              step page's positions (its step kernel then makes the pass's positions page, RoPE tiles and contexts:
              the draft layers' AND the verify's) and its BLOCK page (src | start: the draft layers' source and
              starts page, sparse_mla SM_SOURCE; fused/dfly2 section.py Drafter.block). The root writes the FED page
              with the DRAFT marker on DRAFT rows (the verify's IN completes it), SOURCES, the walk page's words
              0 .. 15, and clears the forced page as form 2 does.
    spread    the root's spread of the gathered rows (kernels/ends_in.cpp HY4_IN_LOCAL): F = T'[id], the streams zero,
              the coefficient page "post = 1 on stream 0" (the constants of this module's EndsIn, as fused/mtp
              block_input.py DeviceBlockInput's token table has them: a draft layer's sites are plain residuals)
    post      the site's post-mix alone on the root (MlpLayer.post_program): stream 0 = T'[id]
    restore   kernels/restore_kept.cpp on the root's site cores: F = the KEPT ROW of src[r] (fused/dfly2 state.py Keep:
              r(h) (h H''^T) of the source pass's row, BF16 in the site's rows-page layout) on each row that is the
              first row of a block with a source (start == position, src < 8, live), zeros on every other row

Draft layer 0's P1 then runs with post = True (fused/dfly2 section.py Drafter.programs): its leading post-mix adds F
to stream 0, so x = T'[t_a] + r(h)(h H''^T) on a first row with a source (spec 1.2 in the form of 3.4), T'[t_a] on a
first row without one, E[mask] on a DRAFT row. Data movement and the existing post-mix only: x's bits are T''s row
plus the kept row's (each BF16, added in fp32).

L1 (spec 3.4 R6): none. The table, its constants, the no-force page and the restore's inputs are DRAM; the restore's
scratch is a program buffer (128 B + its rows pages).

Lines start with HY4_DF6.
"""

from __future__ import annotations

import torch

import ttnn
from models.experimental.hy4_preview.fused.dfly2.state import ROWS
from models.experimental.hy4_preview.fused.model import walk as WK

KERNEL_DIR = __import__("pathlib").Path(__file__).resolve().parent / "kernels"
MASK = WK.MASK_ID
CB_SCRATCH = 0
PAGE_BYTES = 2048  # a BF16 rows page (a 32 x 32 tile)


def fusion_table(out=None, want=None):
    """T' [120832, 6144] BF16 (weights.load_tables' "fusion"; out: $HY4_DFLY2_WEIGHTS, want: its stamp as the
    conversion wrote it: the mechanical configuration's for the preview backbone)."""
    import json
    import os
    from pathlib import Path

    from models.experimental.hy4_preview.fused.dfly2 import weights as WT

    out = out or os.environ["HY4_DFLY2_WEIGHTS"]
    if want is None:
        want = json.loads((Path(out) / WT.STAMP_FILE).read_text())["stamp"]
    return WT.load_tables(out, want, names=("fusion",))["fusion"]


# ---------------------------------------------------------------------------------------------------------------
# host models
# ---------------------------------------------------------------------------------------------------------------
def takes(block, positions) -> list:
    """Per token row the kept row it gets (the restore's rule), or None: a live first row of a block with a source."""
    out = []
    for r in range(ROWS):
        src, start, p = int(block[r]), int(block[ROWS + r]), int(positions[r])
        out.append(src if src < ROWS and p < WK.IDLE_FROM and start == p else None)
    return out


def host_restore(kept: torch.Tensor, block, positions) -> torch.Tensor:
    """F [8, C] as the restore leaves it: kept [8, C] (the kept rows' values), the BLOCK page and the positions page."""
    f = torch.zeros_like(kept)
    for r, s in enumerate(takes(block, positions)):
        if s is not None:
            f[r] = kept[s]
    return f


def host_x(table: torch.Tensor, kept: torch.Tensor, broadcast) -> torch.Tensor:
    """x [8, C] the draft section's layer 0 adds up (fp32 of BF16 values): T'[table id] + the restored F, from form 3's
    broadcast (table ids | positions | src | start; walk.py dfly_in_walk)."""
    ids = torch.tensor([int(v) for v in broadcast[:ROWS]], dtype=torch.long)
    rows = table[ids].float()
    return rows + host_restore(kept.float(), WK.block_page(broadcast), broadcast[ROWS : 2 * ROWS])


def restore_bytes(kept_pages: bytes, block, positions, py: int, cores: int) -> bytes:
    """The restore kernel's byte moves, transcribed (the test's check of its offsets): the kept tensor's rows pages
    (``cores`` x ``py`` pages of PAGE_BYTES, in page order) -> every core's F shard, concatenated in core order."""
    face, piece = 512, 32
    take = takes(block, positions)
    out = bytearray(len(kept_pages))
    for k in range(cores):
        base = k * py * PAGE_BYTES
        for t in range(4 * py):
            for h in range(2):
                for r in range(ROWS):
                    dst = base + t * face + (8 * h + r) * piece
                    if take[r] is not None:
                        src = base + t * face + (8 * h + take[r]) * piece
                        out[dst : dst + piece] = kept_pages[src : src + piece]
    return bytes(out)


# ---------------------------------------------------------------------------------------------------------------
def restore_program(stack, kept, block, positions):
    """(io, MeshProgramDescriptor) of the restore on the root's site cores (kernels/restore_kept.cpp). kept: the kept
    rows (IhcSite.rows_dram, BF16); block: the BLOCK page (16 uint32 a chip); positions: the appends' positions page
    (AttnLayer.positions)."""
    from models.experimental.hy4_preview.fused.model.ends_fused import _address

    site, a = stack.site, stack.a
    assert kept.dtype == ttnn.bfloat16, kept.dtype
    assert getattr(a.f, "dtype", ttnn.bfloat16) == ttnn.bfloat16, "the root site's F is BF16 (the IN writes it so)"
    assert site.py * site.K * PAGE_BYTES == 2 * 32 * site.C // 4, (site.py, site.K, site.C)
    root = stack.topo.chip(stack.topo.root)
    dev = lambda t: ttnn.get_device_tensors(t)[root].buffer_address()
    assert dev(block) % 64 == 0 and dev(positions) % 64 == 0
    f = _address(a.f)
    rt = ttnn.RuntimeArgs()
    for k, core in enumerate(site.cores):
        rt[core.x][core.y] = [int(kept.buffer_address()), k * site.py, dev(block), dev(positions), f]
    ct = list(ttnn.TensorAccessorArgs(kept).get_compile_time_args()) + [CB_SCRATCH, site.py, PAGE_BYTES]
    size = 64 + 2 * 64 + site.py * PAGE_BYTES  # (64 B of alignment, the two pages, the rows pages)
    kernel = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "restore_kept.cpp"),
        core_ranges=site.grid,
        compile_time_args=ct,
        runtime_args=rt,
        defines=[],
        config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0),
    )
    cb = ttnn.CBDescriptor(
        total_size=size,
        core_ranges=site.grid,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=CB_SCRATCH, data_format=ttnn.uint32, page_size=size)],
    )
    desc = ttnn.ProgramDescriptor(kernels=[kernel], semaphores=[], cbs=[cb])
    mesh_desc = ttnn.MeshProgramDescriptor()
    coord = ttnn.MeshCoordinate(*stack.topo.root)
    mesh_desc[ttnn.MeshCoordinateRange(coord, coord)] = desc
    io = [kept, block, positions, a.f.io if hasattr(a.f, "offset") else a.f]
    return io, mesh_desc


class DraftIn:
    """D-in on a DecodeModel(dfly=True, walk=True, drafter=Drafter(..)) with its drafter's state (the module
    docstring). ``table``: T' (a torch [vocab, 6144] table; fusion_table()); ``kept``: the kept rows (DraftState's
    Keep.kept); ``mask``: the table id of a DRAFT row. Built once; ``programs()`` in launch order."""

    def __init__(self, model, table, kept, mask=MASK):
        from models.experimental.hy4_preview.fused.ihc_site import layout as ihc_layout
        from models.experimental.hy4_preview.fused.model import ends_fused as EF

        st, mesh = model.st, model.mesh
        assert model.dfly and model.walk and model.shard_tables, "D-in: DecodeModel(dfly=True, walk=True) (the packs)"
        dr = model.drafter
        assert dr is not None and dr.states and dr.block is not None, "the draft section first (Drafter.build)"
        self.model, self.st, self.mesh = model, st, mesh
        self.mask = int(mask)
        self.tin = EF.EndsIn(st, table, sharded=True)
        assert self.tin.vocab == model.vocab and 0 <= self.mask < self.tin.vocab, (self.tin.vocab, model.vocab)
        # (the constants: zero pages, then the coefficient page "post = 1 on stream 0": the residual sites' stream)
        site = st.site
        post = torch.zeros(ROWS, 4)
        post[:, 0] = 1.0
        coef = ihc_layout.coef_to_page(torch.zeros(ROWS, 4), post, site.lanes)
        consts = torch.cat([torch.zeros(32, 32 * site.px), coef], dim=1)
        ttnn.deallocate(self.tin.consts)
        self.tin.consts = ttnn.from_torch(
            consts.reshape(1, 1, 32, -1),
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        self.kept, self.block = kept, dr.block
        self.post = dr.states[0].mlp.post_program()  # (the dense MlpLayer's: the root site's post-mix alone)
        self.restore = restore_program(st, kept, dr.block, st.a.positions)
        self._programs = None
        ttnn.synchronize_device(mesh)

    def pages(self) -> dict:
        """The walk's pages of form 3 (EndsIn._gather_program walk=)."""
        m = self.model
        return {
            "page": m.wpack.view(5),
            "steps": [],
            "drafts": m.wpack.view(1),
            "source": m.wpack.view(2),
            "form": 3,
            "block": self.block,
            "mask": self.mask,
        }

    def programs(self) -> list:
        """[(name, io, MeshProgramDescriptor)]: gather (with the walk and every chip's step kernel), spread, post,
        restore."""
        if self._programs is None:
            m = self.model
            gather, spread = self.tin.programs(m.ids_out, m.feed.force, step=m.sin, walk=self.pages())
            self._programs = [
                ("d_in_gather", *gather),
                ("d_in_spread", *spread),
                ("d_in_post", *self.post),
                ("d_in_restore", *self.restore),
            ]
        return self._programs

    def read_block(self, chip: int = 0) -> list:
        ttnn.synchronize_device(self.mesh)
        t = ttnn.to_torch(ttnn.get_device_tensors(self.block)[chip]).to(torch.int64) & 0xFFFFFFFF
        return [int(v) for v in t.flatten()[:16]]
