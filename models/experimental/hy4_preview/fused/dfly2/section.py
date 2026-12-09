# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The DFly2 drafter's draft section on the device, its five layers and Z (tenstorrent/tt-metal#68939; specification
hy4_specs/dfly2_device_spec.md sections 3.1, 3.3, 3.4 (rows "5 x P1", "5 x P2", "5 x MLP", "Z"; R5, R6), 3.5, WP5).

    pass :  [ x (host-fed, WP5) | D-in (WP6) ] | 5 x (P1 | P2 | dense MLP) | Z | IN | 78 layers | HEAD | ..
            ^------------------------ the draft section ---------------------^ the verify pass as it is

The five draft layers are LayerStates of the decode model's Stack, behind its 78 (``Drafter.build``):

    attention   the backbone's shared-indexer program set with the draft layer's own streams (fused/dfly2 weights
                layer_weights: made from shard 245 at the build, no file), its sink as the merge cores' runtime
                arguments; cache_layer = L[i] (KV Share, spec 1.5): its P1 appends the block's own latent rows (the
                SCRATCH rows) at the pass's positions into the paired backbone layer's slot, which that layer's P1 in
                the verify pass behind rewrites (spec 3.6.1); its P2 in the SOURCE form (spec 3.5, sparse_mla SM_SOURCE)
                on ``sel`` = snapshot i (fused/dfly2 state.py Snapshots: the paired layer's selection of the pass
                before) through the per-layer hook (spec 3.4 R5: LayerState.source = (the BLOCK page, the BLOCK page),
                LayerState.latent_eps = the draft group's eps, applied by Stack._use)
    sites       two residual sites a layer (weights.residual_site: no iHC, spec 1.3) with the layer's input /
                post-attention norms' weights in the Stack's site table
    MLP         the dense FFN program of layer 0 (one MlpLayer for every dense layer) on the draft layer's streams:
                fused/moe containers DRAFT_SLOTS = 78 .. 82 (weights.load_dense)
    Z           ``EndsZ``: the HEAD's root site (the unsplit 8-row norm_out form: post-mix of the last draft MLP's F,
                the pre-mix of stream 0, ``final_norm``) and the broadcast of z to every chip's hub, where the hub
                takes the count and stops: no LM head (spec 3.4 row Z). The root's hub copies z, as it arrived, to a
                DRAM tensor (``z``: [8, 32] BF16 row tiles, 98,304 B on the root): kernels/z_hub.cpp.

Site table (behind the head's 2 N, as the MTP form's mtp_sites): 2 N + 1 a copy of the head's entry that nothing
runs, so that a draft layer's attention site is EVEN and its MLP site ODD (the site chain's parity: an MLP site's
program brings the next entry); draft layer i: 2 N + 2 + 2 i and 2 N + 3 + 2 i; Z: 2 N + 2 + 2 n; the correction
steps' head (WP7, fused/dfly2 correction.py): 2 N + 3 + 2 n, Z's head site with the norm's weight ONES (the step's
LM head on c: a positive scalar a row, which the argmax does not see; no entry fetches it as the chain's next: the
chain's rule names the entry behind an ODD one, and this one is the table's last). Draft layer 0's
P1 has no MLP program before it and fetches its entry (built with the chain off, as the MTP layer's P1 was); layers
1 .. 4 read theirs from the chain's range the MLP program before left.

The BLOCK page (spec 3.6; one DRAM page of 16 uint32 a chip, words 0 .. 7 src[r], 8 .. 15 start[r]): the draft P2's
source page AND starts page. The positions the draft rows run at are the pass's own positions page (the appends'
page, the one the verify reads). Two forms of the section's input:
    WP5 (``arm``): the pass's inputs are the HOST's (DecodeModel(feed=False)): the host writes positions, RoPE tiles
        and contexts before the pass, x as the root's streams and the BLOCK page (``set_block``); the section runs
        first and the verify behind it on the same rows; layer 0's P1 takes the streams as written (post = False).
    WP6 (``attach_in``: fused/dfly2 d_in.py DraftIn; DecodeModel(dfly=True, walk=True)): D-in makes all of it on the
        device in the pass's FIRST IN program with the walk inside it (kernels/embed_hub.cpp HY4_IN_WALK == 3): every
        chip's IN hub writes its step page and its BLOCK page from the 128-B broadcast; the root's spread, post-mix
        and restore leave stream 0 = T'[id] and F = the kept row of the source row on first rows; layer 0's P1 runs
        with post = True; the verify's IN behind the section is the feed form (HY4_IN_WALK == 4). The section runs in
        every pass while ``on`` (the switch of a pass whose blocks are all one row wide is WP8's: R4), and the
        drafter's state (the keep, K) runs behind every HEAD (R3: every decode pass rewrites the state).
    WP7 (``attach_correction``: fused/dfly2 correction.py Correction): behind Z, A and B and ``steps`` correction steps
        that write the DRAFT page the verify's IN (form 4) reads for DRAFT rows; without it the DRAFT page is the
        host's (WP1's test state).
    WP8 (``per_pass``; ``attach_serving`` attaches the state, D-in and the correction in the serving form): the host
        sets the steps of every pass by its layout (``set_steps``: S = the widest block - 1, the walk's driver through
        DecodeModel.walk_steps); a pass of one-row blocks (S = 0) runs no section, its verify's IN walks in form 2
        (spec 3.4 R4). A traced model queues the section, the step (S times) and the verify as traces of their own
        with no host write between them (DecodeModel "the pass as traces": section_programs, step_programs).

L1 (spec 3.4 R6): nothing here allocates a persistent L1 tensor. The draft layers' projection groups share the set's
go words (Stack._go), their norms' weights are in the site table, their sinks runtime arguments, their streams DRAM;
the dense FFN's meta page is the one MlpLayer's; EndsZ has no units (no sync words) and its z tensor, the BLOCK page
and the drop counter (sparse_mla op.py source_drops) are DRAM. ``Drafter.l1_added`` is what the build measured.

Lines start with HY4_DF5.
"""

from __future__ import annotations

import time

import torch
from loguru import logger

import ttnn
from models.experimental.hy4_preview.fused.dfly2 import weights as WT
from models.experimental.hy4_preview.fused.dfly2.state import NONE, PAIRED, ROWS

KERNEL_DIR = __import__("pathlib").Path(__file__).resolve().parent / "kernels"
WORD_NONE = 0xFFFFFFFF  # a BLOCK page's src of no source row (sparse_mla sm_common.hpp SOURCE_NONE)


def _is_mock() -> bool:
    from models.experimental.hy4_preview.fused.layer_common import transport as tp

    return tp.is_mock()


def _run(programs) -> None:
    from models.experimental.hy4_preview.fused.model.program import Stack

    Stack.launch(programs)


def block_words(src, start) -> list:
    """The BLOCK page of 8 token rows: 16 uint32, words 0 .. 7 src[r] (None / NONE: 0xFFFFFFFF), 8 .. 15 start[r]."""
    assert len(src) == len(start) == ROWS
    srcs = [WORD_NONE if s is None or int(s) == NONE else int(s) for s in src]
    assert all(s == WORD_NONE or 0 <= s < ROWS for s in srcs), srcs
    return srcs + [int(v) & 0xFFFFFFFF for v in start]


# ---------------------------------------------------------------------------------------------------------------
class EndsZ:
    """Z (spec 3.4): the HEAD program up to its broadcast. On the root: the site program on the Stack's site entry
    ``site_index`` (the unsplit 8-row norm_out form of EndsHead's root: post-mix of F, pre-mix, the norm with the
    entry's gamma = ``final_norm``; ``rs_stat``: RS-stat of z, spec 3.4, WP7) and the MLP transport's broadcast of z
    from the sender core to every chip's hub x range. On every chip the hub (kernels/z_hub.cpp) takes the broadcast's
    count off W_X; the root's also writes z to ``z``. No LM head, no units: no L1 tensor of its own.

    ``z``: a DRAM tensor of the root (default: [1, 1, 192, 256] BF16 ROW_MAJOR, one 512-byte page an [8, 32] row tile,
    the hub's x layout); ``read_z`` gives [8, 6144]."""

    def __init__(self, stack, site_index: int, z=None, wait_limit=None):
        from models.experimental.hy4_preview.fused.layer_mlp import program as M
        from models.experimental.hy4_preview.fused.model import ends_fused as EF

        st = stack
        assert (
            st.mt is not None and st.hub is not None and st.alias_hub
        ), "Z uses the MLP half's transport: a layer first"
        self.st, self.mesh = st, st.mesh
        self.site_index = int(site_index)
        self.mt, self.a, self.topo, self.hub = st.mt, st.a, st.topo, tuple(st.hub)
        self.wait_limit = int(wait_limit or st.wait_limit)
        self.sender_core = M.SENDER
        self.page_bytes = EF.ROW_TILE  # an [8, 32] BF16 row tile
        self.pages = EF.K_TILES
        assert self.pages * self.page_bytes == self.mt.payload_bytes, (self.pages, self.mt.payload_bytes)
        # rs_stat (WP7: Z's RS-stat, spec 3.4): the root site also derives the rows' scalar of z (IhcSite.program(
        # rs_stat=True)). Off in WP5. Set before the first program is built.
        self.rs_stat = False
        self.z = (
            z
            if z is not None
            else ttnn.from_torch(
                torch.zeros(1, 1, self.pages, self.page_bytes // 2),
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=self.mesh,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
        )
        self._program = None
        ttnn.synchronize_device(self.mesh)

    def _chip_program(self, coord):
        from models.experimental.hy4_preview.fused.ihc_site.op import NormOut, SiteRef
        from models.experimental.hy4_preview.fused.layer_common import transport as tp
        from models.experimental.hy4_preview.fused.layer_common.sender import Sender
        from models.experimental.hy4_preview.fused.moe import program as MP

        st, mt, a, topo = self.st, self.mt, self.a, self.topo
        coord = tuple(coord)
        root = coord == topo.root
        hx, hy = self.hub
        rt = ttnn.RuntimeArgs()
        rt[hx][hy] = [mt.x_address, int(root), self.z.buffer_address()]
        hub = ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "z_hub.cpp"),
            core_ranges=tp.core_set([self.hub]),
            compile_time_args=[self.pages, self.page_bytes]
            + list(ttnn.TensorAccessorArgs(self.z).get_compile_time_args()),
            runtime_args=rt,
            defines=list(mt.defines),
            config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_1),
            compiler_include_paths=[str(MP.KERNEL_DIR), str(tp.KERNEL_DIR)],
        )
        desc = ttnn.ProgramDescriptor(kernels=[hub], semaphores=[], cbs=[])
        io = [self.z]
        if not root:
            return desc, io
        sender_noc, staging, ready, bit = mt.x_source_args()
        norm_out = NormOut(
            gamma=None,
            xn=a.xn,
            sender=sender_noc,
            staging=staging,
            ready=ready,
            ready_bit=bit,
            gather=mt.word_address(tp.W_GATHER),
            status=mt.word_address(tp.W_STATUS),
            wait_limit=mt.wait_limit,
        )
        res = {"rs_stat": True} if self.rs_stat else {}
        s_io, s_desc = st.site.program(
            a.streams, f=a.f, params=SiteRef(st.table, self.site_index), y=a.y, norm_out=norm_out, **res
        )
        desc.kernels = list(desc.kernels) + list(s_desc.kernels)
        desc.cbs = list(desc.cbs) + list(s_desc.cbs)
        desc.semaphores = list(desc.semaphores) + list(s_desc.semaphores)
        io = io + s_io
        sender = Sender(self.mesh, coord, self.sender_core, mt.word_address(tp.W_READY), self.wait_limit)
        mt.broadcast_op(sender)
        sender.finish(desc)
        return desc, io

    def program(self):
        """(io tensors, MeshProgramDescriptor), built once."""
        if self._program is None:
            mesh_desc = ttnn.MeshProgramDescriptor()
            io = list(self.mt.io())
            for coord in self.topo.chips:
                desc, chip_io = self._chip_program(coord)
                io += chip_io
                mesh_desc[ttnn.MeshCoordinateRange(ttnn.MeshCoordinate(*coord), ttnn.MeshCoordinate(*coord))] = desc
            unique = []
            for t in io:
                if isinstance(t, ttnn.Tensor) and not any(t is u for u in unique):
                    unique.append(t)
            self._program = (unique, mesh_desc)
        return self._program

    def read_z(self) -> torch.Tensor:
        """[8, 6144] fp32 of z (BF16 values) as the root's hub took it."""
        from models.experimental.hy4_preview.fused.moe import layout as ML

        ttnn.synchronize_device(self.mesh)
        root = self.topo.chip(self.topo.root)
        t = ttnn.to_torch(ttnn.get_device_tensors(self.z)[root]).float().reshape(self.pages, self.page_bytes // 2)
        return ML.from_row_tiles(t)


# ---------------------------------------------------------------------------------------------------------------
class Drafter:
    """The draft section of a DecodeModel(dfly=True, drafter=Drafter(...)) (the module docstring).

    source: the drafter's tensors (weights.Source; default Source.from_shard(): $HY4_DFLY_SHARD / $HY4_HF_MODEL).
    out: the converted files (default $HY4_DFLY2_WEIGHTS), read with ``want`` (default weights.run_stamp(source,
        mechanical=True): the configuration the files were made in; serving refuses "mechanical", WP8).
    paired: the backbone layers the draft layers read (L; None: spec 1.4's 61, 65, 69, 73, 77 when the model has
        them, else its first full-indexer layers stand in, as fused/dfly2 tests' state does).
    count: draft layers built (None: one per paired layer, at most 5): draft layer i is the drafter's layer i on
        paired[i]; Z normalises behind the last.
    latent_eps: the draft layers' latent norms' eps (None: the drafter's, Dfly2Config: 1e-5; spec 3.4 R5's table).
    dense: None, or a function (mesh, i) -> [gate | up, down] streams of draft layer i in place of load_dense (tests).
    """

    def __init__(self, source=None, out=None, want=None, paired=None, count=None, latent_eps=None, dense=None):
        import os

        self.source = source if source is not None else WT.Source.from_shard()
        self.cfg = self.source.cfg
        self.out = out if out is not None else os.environ.get("HY4_DFLY2_WEIGHTS")
        self.want = want
        self.paired, self.count = None if paired is None else tuple(int(v) for v in paired), count
        self.latent_eps = float(self.cfg.attention.norm_eps if latent_eps is None else latent_eps)
        self.dense = dense
        self.model = self.states = self.z = self.block = self.drops_page = None
        self.l1_added = self.dram_added = None
        self._programs = None
        self.armed = None
        self.launches = 0
        # WP6: D-in (attach_in) and the drafter's state whose keep runs behind every HEAD; ``on``: the section runs in
        # every pass of the model (DecodeModel._launch)
        self.d_in = self.state = None
        self.on = False
        # WP7: the correction (A, B and the steps; attach_correction) and the steps a pass runs (S: the widest block
        # of the pass's layout - 1; the host sets it before it queues the pass)
        self.correction = None
        self.steps = 0
        # WP8 (spec 3.4 R4): ``per_pass`` True: the host sets ``steps`` before every pass (set_steps: S = the widest
        # block of the pass - 1) and a pass whose blocks are all one row wide (S = 0) runs no section: only the
        # verify, whose IN then walks in the built form 2. A traced model queues the section, the steps and the
        # verify as traces of their own (DecodeModel, "the pass as traces"). False (WP6 / WP7's form): the section
        # and ``steps`` steps in every pass.
        self.per_pass = False

    # ---- the build (DecodeModel._load calls bind, sites, build in this order)
    def bind(self, model) -> None:
        """The model's backbone decides the paired layers. First the drafter is checked against that backbone
        (check_backbone)."""
        self.check_backbone(model)
        self.model = model
        if self.paired is None:
            self.paired = (
                tuple(PAIRED) if model.layers > max(PAIRED) else tuple(model.full[: len(PAIRED)])
            )  # (the 6-layer model: its first full-indexer layers stand in, fused/dfly2 tests' state)
        n = len(self.paired) if self.count is None else int(self.count)
        assert 1 <= n <= min(len(self.paired), self.cfg.num_layers), (n, self.paired)
        self.paired = self.paired[:n]
        for layer in self.paired:
            assert layer in model.full, f"paired layer {layer}: a full-indexer layer of the model (spec 1.4)"

    def check_backbone(self, model) -> None:
        """The drafter was made for ONE backbone (its stamp names the checkpoint, Hub revision and latent eps,
        weights.py drafter_stamp) and its draft rows carry ONE mask token: both are compared with the model it is
        bound to (hy4_backbone_decode_spec.md 3.3), before anything of the model is taken. Refused:
          * a mask token of the drafter's config that is not the one the walk writes into DRAFT rows
            (fused/model/walk.py MASK_ID);
          * a backbone record ``{name, revision, latent_eps}`` that is not the model's (``model.stamp["model"]`` name
            and revision, ``model.latent_eps``), for two records: the stamp this run READS the files with
            (``want``: run_stamp of $HY4_HF_MODEL, or one handed in), and the stamp ON DISK (<out>/stamp.json, when
            ``out`` holds one; a missing file is the loaders' to refuse, as before).
        What this can catch: a model built at another latent eps than the drafter's backbone (a foreign eps); a
        ``want`` handed in for another backbone; a drafter directory ($HY4_DFLY2_WEIGHTS) converted for another
        backbone, refused here rather than at the first load. In a default run ``want``'s name and revision come
        from the same $HY4_HF_MODEL as the model's, so they agree by construction there. Revisions are compared
        only when both sides name one (as the expert containers' records, spec 3.4 item 4); name and eps always."""
        import json
        from pathlib import Path

        from models.experimental.hy4_preview.fused.model import walk as W

        assert W.MASK_ID == self.cfg.mask_token_id, (
            f"the drafter's mask token is {self.cfg.mask_token_id}; the walk writes {W.MASK_ID} into DRAFT rows "
            f"(fused/model/walk.py MASK_ID)"
        )
        model_id = model.stamp.get("model") or {}
        have = {"name": model_id.get("name"), "revision": model_id.get("revision"), "latent_eps": model.latent_eps}
        records = {"the stamp this run reads with": dict(self._want().get("backbone") or {})}
        on_disk = Path(self.out) / WT.STAMP_FILE if self.out else None
        if on_disk is not None and on_disk.is_file():
            with open(on_disk) as f:
                records[f"the stamp on disk ({on_disk})"] = dict(
                    (json.load(f).get("stamp") or {}).get("backbone") or {}
                )
        for what, want in records.items():
            differ = {
                k: (want.get(k), have[k])
                for k in have
                if want.get(k) != have[k] and not (k == "revision" and (want.get(k) is None or have[k] is None))
            }
            assert not differ, (
                f"the drafter's files are for another backbone than this model's: {what}, (the drafter's, the "
                f"model's) {differ}"
            )

    @property
    def n(self) -> int:
        return len(self.paired)

    def site_indices(self, n_layers: int) -> dict:
        """{"attn": [..], "mlp": [..], "z": .., "step": ..} behind the head's entry 2 N (the module docstring)."""
        base = 2 * n_layers + 2
        return {
            "attn": [base + 2 * i for i in range(self.n)],
            "mlp": [base + 2 * i + 1 for i in range(self.n)],
            "z": base + 2 * self.n,
            "step": base + 2 * self.n + 1,
        }

    def sites(self, head, head_norm) -> tuple:
        """(the site-table entries behind the head's, their norms' weights): the head's copy, two residual sites a
        draft layer, Z's head site, the correction steps' head site (Z's with the norm's weight ones: WP7)."""
        sites, norms = [head], [head_norm]
        for i in range(self.n):
            w = WT.norms(self.source, i)
            sites += [WT.residual_site(self.cfg.hidden_size), WT.residual_site(self.cfg.hidden_size)]
            norms += [w["input_layernorm"], w["post_attention_layernorm"]]
        from models.experimental.hy4_preview.fused.model import ends_fused as EF

        sites.append(EF.head_site(*WT.head_site(self.cfg.hidden_size)))
        norms.append(WT.final_norm(self.source))
        sites.append(EF.head_site(*WT.head_site(self.cfg.hidden_size)))
        norms.append(torch.ones(self.cfg.hidden_size))
        return sites, norms

    def _want(self) -> dict:
        if self.want is None:
            self.want = WT.run_stamp(self.source, mechanical=True)
        return self.want

    def fusion_table(self):
        """T' of THIS drafter (D-in's table): the conversion in ``out`` checked against the stamp this run reads
        (``_want()``: the drafter's identity and configuration, the run's embedding), as load_dense checks the dense
        streams; not $HY4_DFLY2_WEIGHTS under that directory's own stamp."""
        from models.experimental.hy4_preview.fused.dfly2 import d_in as DI

        assert self.out, "the drafter's fusion table T': HY4_DFLY2_WEIGHTS (fused/dfly2 weights.py convert)"
        return DI.fusion_table(self.out, self._want())

    def _dense(self, i: int):
        if self.dense is not None:
            return self.dense(self.model.mesh, i)
        assert self.out, "the draft layers' dense streams: HY4_DFLY2_WEIGHTS (fused/dfly2 weights.py convert)"
        return WT.load_dense(self.model.mesh, self.out, i, self._want())

    def build(self, model) -> None:
        """The draft layers as LayerStates behind the backbone's, the BLOCK page, Z."""
        from models.experimental.hy4_preview.fused.model import reserve as RS

        st = model.st
        t0 = time.perf_counter()
        l1 = st.l1_bytes()
        dram = sum(RS.buffers(model.mesh, "DRAM").values())
        idx = self.site_indices(model.layers)
        a = st.a
        self.block = a.page16(block_words([None] * ROWS, [0] * ROWS))
        # the source form's drop counter (a DRAM page) made here, not by the first draft P2's descriptor: in the
        # serving form that is inside the decode side's DRAM range and before its captures (PrefillDecodeModel). The
        # sparse attention (made by Stack.set_cache, after the layers) takes it: attach_cache
        from models.experimental.hy4_preview.fused.sparse_mla.op import source_drops_tensor

        self.drops_page = source_drops_tensor(model.mesh)
        self.states = []
        for i, layer in enumerate(self.paired):
            _, sink = WT.attention_weights(self.source, i)
            state = st.add_layer(
                WT.DRAFT_SLOTS[i],
                WT.layer_weights(self.source, i),
                sink,
                idx["attn"][i],
                idx["mlp"][i],
                cache_layer=layer,
                dense=True,
                streams=self._dense(i),
                source=(self.block, self.block),
                latent_eps=self.latent_eps,
            )
            self.states.append(state)
        self.z = EndsZ(st, idx["z"])
        self.l1_added = st.l1_bytes() - l1
        # (DRAM a chip the section's tensors take: bytes a bank times the banks; the serving form's decode range has
        # a term for it, prefill_decode_model.py DRAFTER_MB)
        self.dram_added = (sum(RS.buffers(model.mesh, "DRAM").values()) - dram) * RS.dram_view(model.mesh)["banks"]
        logger.info(
            f"HY4_DF5 draft section: {self.n} draft layers (containers {list(WT.DRAFT_SLOTS[: self.n])}) on the paired "
            f"layers {list(self.paired)}, sites {idx}, latent eps {self.latent_eps} (the backbone's "
            f"{model.latent_eps}), Z on site {idx['z']}; built in {time.perf_counter() - t0:.0f} s; L1 tensors a core "
            f"+{self.l1_added} B ({st.l1_bytes()} B); DRAM a chip +{self.dram_added >> 20} MiB"
        )

    def attach_cache(self, stack) -> None:
        """The drop counter's page (made in build) to the stack's sparse attention, before any program in the source
        form is built (DecodeModel calls it right behind Stack.set_cache)."""
        sm = stack.a.sm
        assert sm is not None and self.drops_page is not None, "Stack.set_cache and Drafter.build first"
        assert sm.source_drops is None or sm.source_drops is self.drops_page, "a drop counter made before the page"
        sm.source_drops = self.drops_page

    def set_snapshots(self, snapshots) -> None:
        """Every draft layer's own selection table: snapshot i (state.py Snapshots, the paired layer's copy behind
        its cut). Before the section's first build (a descriptor holds the table's address)."""
        assert self._programs is None, "the snapshots before the section's programs are built"
        for i, layer in enumerate(self.paired):
            j = list(snapshots.layers).index(layer)
            self.states[i].sel = snapshots.tables[j]

    def attach_in(self, ds, table=None, mask=None) -> None:
        """WP6: D-in (fused/dfly2 d_in.py DraftIn) on the model's walk, with the drafter's state ``ds`` (DraftState with
        its keep: the restore reads the kept rows; the keep runs behind every HEAD from here on). table: T' (None:
        Drafter.fusion_table(), this drafter's: from ``out`` under the stamp this run reads, as its dense streams).
        Before the section's programs are built (layer 0's P1 then adds the F D-in left: post = True). Switches the
        section on."""
        from models.experimental.hy4_preview.fused.dfly2 import d_in as DI

        assert self._programs is None, "D-in before the section's programs are built"
        assert ds.keep is not None, "D-in restores the kept rows: a DraftState with the keep"
        self.state = ds
        table = self.fusion_table() if table is None else table
        self.d_in = DI.DraftIn(self.model, table, ds.keep.kept, **({} if mask is None else {"mask": mask}))
        self.on = True

    def attach_correction(self, correction, steps=None) -> None:
        """WP7: the correction (fused/dfly2 correction.py Correction, built on this drafter's model behind D-in) in
        every pass from here on: A and B behind Z, then ``steps`` correction steps (None: the block size's N,
        Dfly2Config.num_speculative_tokens; the host may set ``steps`` before any pass: S = the widest block - 1)."""
        assert self.d_in is not None and correction.dr is self, "the correction behind D-in: attach_in first"
        self.correction = correction
        self.steps = int(self.cfg.num_speculative_tokens if steps is None else steps)
        assert 0 <= self.steps <= ROWS - 1, self.steps

    def set_steps(self, steps: int) -> None:
        """WP8 (``per_pass``): the correction steps of the next pass, S = (the widest block of its layout) - 1; 0: the
        pass runs no section (R4)."""
        steps = int(steps)
        assert 0 <= steps <= ROWS - 1, steps
        assert self.per_pass, "set_steps: Drafter.per_pass (the steps of a pass by its layout, WP8)"
        self.steps = steps

    def attach_serving(self, head="bf16", tables=None):
        """WP8: the whole drafter on the device in the serving form, on the model this drafter was built in (bind /
        build first; DecodeModel(dfly=True, walk=True) with the packs): the drafter's state with the keep on the
        converted H'' (DraftState.attach: the snapshots' copies into the layers' programs), D-in on T', the
        correction (A, B, the steps; the step head "bf16" or "bfp8"; G_h', U_h', D from the same load of the halves
        as H''), and the pass in the form of spec 3.4 R4 (``per_pass``: the steps a pass by its layout, no section
        in a pass of one-row blocks). Before the model's first pass (the warm-up compiles and captures its traces).
        tables: {"gate", "up"} in place of the files' (tests). Returns (DraftState, Correction)."""
        from models.experimental.hy4_preview.fused.dfly2 import correction as CO
        from models.experimental.hy4_preview.fused.dfly2 import state as ST

        model = self.model
        assert model is not None and self.states is not None, "attach_serving: the drafter is built into its model"
        assert (
            model.walk and model.wpack is not None
        ), "the drafter on the device: DecodeModel(walk=True) with the packs"
        assert self.out, "the drafter's halves and tables: HY4_DFLY2_WEIGHTS (fused/dfly2 weights.py convert)"
        halves = WT.load_halves(model.mesh, self.out, self._want())
        ds = ST.DraftState(model, halves.pop("fusion_hidden"))
        assert ds.attach() == list(self.paired), (self.paired, model.full)
        self.attach_in(ds)
        corr = CO.Correction(model, head=head, tables=tables, halves=halves)
        self.attach_correction(corr, steps=0)
        self.per_pass = True
        logger.info(
            f"HY4_DF8 the drafter on the device, serving form: state (snapshots of {list(self.paired)}, the keep), D-in, "
            f"the correction (step head {head}); the pass as traces (spec 3.4 R4); L1 tensors a core "
            f"{model.st.l1_bytes()} B"
        )
        return ds, corr

    @property
    def runs(self) -> bool:
        """The next pass runs the section: armed by the host (WP5) or D-in on (WP6); with ``per_pass`` only when the
        pass has a block wider than one row (steps > 0, R4)."""
        if self.armed is not None:
            return True
        return self.d_in is not None and self.on and (not self.per_pass or self.steps > 0)

    def section_programs(self) -> list:
        """WP8: the section's programs in front of the steps, in launch order: D-in, the draft layers, Z, A and B (the
        trace "section" of a traced model; ``launch`` runs the same programs and the steps behind them)."""
        assert self.d_in is not None, "the section as a trace of its own: D-in (attach_in)"
        progs = self.d_in.programs() + self.programs()
        if self.correction is not None:
            progs = progs + self.correction.ab_programs()
        return progs

    def step_programs(self) -> list:
        """WP8: ONE correction step's programs (the trace "step", replayed S times; every step is the same
        programs)."""
        assert self.correction is not None, "the steps: the correction (attach_correction)"
        return self.correction.step_programs(0)

    def keep_programs(self) -> list:
        """WP6: the drafter's state behind the HEAD of EVERY decode pass (the keep's three programs; the snapshots are
        inside the layers' programs already)."""
        return [] if self.state is None else self.state.programs()

    # ---- the programs
    def programs(self) -> list:
        """[(name, io, MeshProgramDescriptor)] of the section in launch order: per draft layer P1 (layer 0: no
        post-mix in the WP5 form, the streams as the host wrote them; with D-in its post-mix adds the F D-in left;
        its site's entry fetched), P2, MLP; then Z. D-in's own programs are not in the list (``launch``)."""
        if self._programs is not None:
            return self._programs
        st = self.model.st
        assert all(s.sel is not None for s in self.states), "the draft layers' snapshots: DraftState.attach() first"
        out = []
        for i, state in enumerate(self.states):
            a = st._set_of(state)
            chain = a.site_chain
            if i == 0:  # (no MLP program before this P1: it fetches its site's entry, DecodeModel._draft_programs')
                a.site_chain = False
            try:
                progs = st.layer_programs(state, post=i > 0 or self.d_in is not None)
            finally:
                a.site_chain = chain
            out += [(f"{name}[d{i}]", io, desc) for name, io, desc in progs]
        out.append(("z", *self.z.program()))
        self._programs = out
        return out

    # ---- the host's side
    def set_x(self, x: torch.Tensor) -> None:
        """x [8, 6144]: the rows' input of draft layer 0 (BF16 values; a row of no use: zeros), written as the root's
        streams (x, 0, 0, 0) (host-fed: WP5; D-in makes it from WP6 on)."""
        streams = torch.zeros(ROWS, 4, self.cfg.hidden_size)
        streams[:, 0] = x.float().to(torch.bfloat16).float()
        self.model.st.set_streams(streams)

    def set_block(self, src, start) -> None:
        """The BLOCK page on every chip: src[r] (a row of the selection snapshot, or None) and start[r] (the first
        position of row r's block) for the 8 token rows. Host-written: WP5 (WP6: the IN hubs)."""
        words = block_words(src, start)
        chips = self.model.mesh.get_num_devices()
        page = torch.tensor([w - (1 << 32) if w >= 1 << 31 else w for w in words], dtype=torch.int32)
        host = ttnn.from_host_shards(
            [
                ttnn.from_torch(page.reshape(1, 1, 1, 16), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT)
                for _ in range(chips)
            ],
            self.model.mesh.shape,
        )
        ttnn.copy_host_to_device_tensor(host, self.block)

    def read_block(self, chip: int = 0) -> list:
        ttnn.synchronize_device(self.model.mesh)
        t = ttnn.to_torch(ttnn.get_device_tensors(self.block)[chip]).to(torch.int64) & 0xFFFFFFFF
        return [int(v) for v in t.flatten()[:16]]

    def arm(self, x, src, start) -> None:
        """The next pass runs the section in front of its verify (DecodeModel._launch): x, the BLOCK page."""
        self.armed = (x, list(src), list(start))

    def launch(self, after=None) -> None:
        """The section's inputs (if armed; WP6: D-in's programs) and its programs, in the order of the pass.
        after(name): called behind each program with the device at rest (a pass launched program by program)."""
        if self.armed is not None:
            assert self.d_in is None, "the host-fed x of WP5 or D-in, not both"
            x, src, start = self.armed
            self.set_x(x)
            self.set_block(src, start)
            self.armed = None
        progs = self.programs()
        if self.d_in is not None:
            progs = self.d_in.programs() + progs
        if self.correction is not None:
            progs = progs + self.correction.programs(self.steps)
        if after is None:
            _run(progs)
        else:
            for one in progs:
                _run([one])
                ttnn.synchronize_device(self.model.mesh)
                after(one[0])
        self.launches += 1

    def read_z(self) -> torch.Tensor:
        return self.z.read_z()

    def drops(self) -> list:
        """The source form's drop counter (sparse_mla source_drops, a DRAM word a chip) of every chip."""
        sm = self.model.st.a.sm
        return [sm.read_source_drops(c) for c in range(self.model.mesh.get_num_devices())]

    def time(self, replays: int = 20, which: str = "section", programs=None) -> float:
        """ms of the section ("section") or of Z alone ("z") on the device: a trace of its programs replayed
        ``replays`` times behind one synchronize. The inputs are what the device holds (the host writes nothing).
        ``programs``: [(name, io, desc)] timed instead, their trace kept under the name ``which`` (programs that
        can run alone: nothing of them waits for a program outside the list)."""
        mesh = self.model.mesh
        if programs is not None:
            progs = list(programs)
        else:
            progs = self.programs() if which == "section" else [p for p in self.programs() if p[0] == "z"]
        traces = getattr(self, "_traces", {})
        if which not in traces:
            _run(progs)  # (compiled before the capture)
            ttnn.synchronize_device(mesh)
            traces[which] = ttnn.begin_trace_capture(mesh, cq_id=0)
            try:
                _run(progs)
            finally:
                ttnn.end_trace_capture(mesh, traces[which], cq_id=0)
            self._traces = traces
        ttnn.synchronize_device(mesh)
        t0 = time.perf_counter()
        for _ in range(replays):
            ttnn.execute_trace(mesh, traces[which], cq_id=0, blocking=False)
        ttnn.synchronize_device(mesh)
        return 1e3 * (time.perf_counter() - t0) / replays

    def release(self) -> None:
        for tid in getattr(self, "_traces", {}).values():
            ttnn.release_trace(self.model.mesh, tid)
        self._traces = {}


# ---------------------------------------------------------------------------------------------------------------
# Host helpers of the proofs (the board tests'): the store as the draft layers read it
# ---------------------------------------------------------------------------------------------------------------
ROW_BYTES = 656  # a packed latent row: 512 e4m3 codes | 4 fp32 scales | 64 BF16 RoPE values


def store_image(model) -> torch.Tensor:
    """uint8 [chips, slots, R, 656]: the bytes of the model's latent store (``model.kv``, fp8_e4m3 ROW_MAJOR, per chip
    [slots, 1, R, 656]) on every chip, chips in linear order (get_device_tensors' order). ONE host read of the whole
    mesh tensor through a mesh composer: the only host read ttnn has for an fp8_e4m3 tensor (ttnn.to_torch of ONE
    chip's fp8 tensor throws "FP8_E4M3 single-device to_torch is not supported"; the board-proven reads of the same
    store: serve/tests/test_board_engine.py pool_content, kv_store/tests/test_frames_device.py, model/tests/
    test_real.py all_rows). The whole store: 16 MiB a chip at 6 layers and 16,384 positions, 210 MiB at 78, so a
    caller reads it once and takes every row it needs from the image (``store_rows(.., image=)``)."""
    ttnn.synchronize_device(model.mesh)
    chips = model.mesh.get_num_devices()
    raw = ttnn.to_torch(model.kv, mesh_composer=ttnn.ConcatMeshToTensor(model.mesh, dim=0))
    raw = raw.contiguous().view(torch.uint8)  # (the fp8 tensor's bytes; the scales and RoPE are not fp8 values)
    assert raw.shape[-1] == ROW_BYTES and raw.shape[0] % chips == 0, tuple(raw.shape)
    return raw.reshape(chips, raw.shape[0] // chips, raw.shape[-2], ROW_BYTES)


def image_rows(image: torch.Tensor, slot: int, positions, latent_scale=None) -> torch.Tensor:
    """[len(positions), 576] fp32 of ``store_image``'s bytes: the rows of ``positions`` in store slot ``slot`` of a
    slot-major store under its identity table (position p: chip (p // 128) % 32, stripe row (p // 4096) * 128 +
    p % 128; kv_store frames.py chip_of / stripe_row), as the device's row reader takes them: the e4m3 codes, FP8
    subnormals (|code| < 2^-6) flushed to zero as the reader's unpacker does (sparse_mla tests/test_read_rows.py),
    times the 4 power-of-two scales of the row (one a 128 values), ``latent_scale`` (AttnLayer(latent_scale=), folded
    into w_k and w_v: on the 512 latent values, not on the RoPE part; None: 1); the RoPE part BF16. The host model of
    this read is control.latent_pack (tests/test_section_host.py holds the two equal)."""
    from models.experimental.hy4_preview.fused.kv_store import frames as fr

    positions = [int(p) for p in positions]
    if not positions:
        return torch.zeros(0, 576)
    chips = torch.tensor([fr.chip_of(p) for p in positions], dtype=torch.long)
    rows = torch.tensor([fr.stripe_row(p) for p in positions], dtype=torch.long)
    assert int(chips.max()) < image.shape[0] and int(rows.max()) < image.shape[2], (tuple(image.shape), max(positions))
    raw = image[chips, int(slot), rows].contiguous()  # [n, 656] uint8
    n = raw.shape[0]
    code = raw[:, :512].contiguous().view(torch.float8_e4m3fn).float()
    code = torch.where(code.abs() < 2.0**-6, torch.zeros_like(code), code)  # (the reader flushes subnormals)
    scale = raw[:, 512:528].contiguous().view(torch.float32).reshape(n, 4)
    value = code * scale.repeat_interleave(128, dim=1)
    if latent_scale is not None:
        value = value * float(latent_scale)
    rope = raw[:, 528:].contiguous().view(torch.bfloat16).float().reshape(n, 64)
    return torch.cat([value, rope], dim=1)


def store_rows(model, row: int, layer: int, positions, image=None) -> torch.Tensor:
    """[len(positions), 576] fp32: the latent rows of ``positions`` of token row ``row``'s conversation in layer slot
    ``layer``, as the device's row reader takes them (image_rows: FP8 codes, subnormals flushed, times their scales
    and the model's latent_scale; RoPE BF16). Through the row's identity table of a slot-major store
    (DecodeModel(tables=True) with its own stores and identity_frames bound). ``image``: store_image(model) read
    once by the caller (None: read here, the whole store)."""
    # (Store.geometry is slot-major for a frame-major pool too: what the image's slot / stripe row arithmetic needs
    # is the model's own store of 8 slots with ``row`` bound to the frames of its own slot)
    bound = getattr(model, "_bound", None)
    assert (
        model.own_stores
        and bound is not None
        and bound[row] is not None
        and [int(f) for f in bound[row]] == [int(f) for f in model.identity_frames(row)]
    ), "store_rows: the model's own slot-major store with row bound to its identity frames"
    assert model.lat_store.kind.layers == model.cache_layers, (model.lat_store.kind.layers, model.cache_layers)
    image = store_image(model) if image is None else image
    assert (row + 1) * model.cache_layers <= image.shape[1], (tuple(image.shape), row, model.cache_layers)
    return image_rows(image, row * model.cache_layers + layer, positions, model.st.a.latent_scale)
