# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The decode model with the MTP layer beside its backbone, for the first chain that commits more than one token a
pass: ``SpecDecodeModel`` is fused/model DecodeModel(tables=True) with ONE more layer in the same Stack, "LayerState
N" (N = the backbone's layers, 78), holding the MTP layer's data. No kernel and no file of the model is changed; the
HOST is the relay between the two passes (spec_loop.py).

    verify pass   DecodeModel.step as it is: IN | layers 0 .. N - 1 | HEAD. Rows of a group run consecutive positions
                  of one conversation (blocks.py).
    draft pass    ``draft_pass(x, visible)``: P1(post=False) | P2 | MLP of LayerState N | a second HEAD, on the rows
                  and positions of the verify pass (its positions tensor and RoPE tiles are left as they are): the
                  host gives the rows' block inputs x (layer_model.BlockInput on the verify's final normed hidden,
                  ``read_hidden``) as the root's streams (x, 0, 0, 0), and each row's selection. Returns the rows'
                  greedy ids: the drafts.

How the layer sits in the Stack (all through the model's and the Stack's existing arguments):
    its cache     layer slot N of the model's own latent store (the model is built with N + 1 layers, so the store has
                  the slot; N is not a full-indexer layer number, so the key store keeps the backbone's ranks). Its
                  append is P1's as for every layer. With the prefill stack's stores (78 slots) there is no such
                  slot: a store of the layer's own needs a kv tensor per LayerState (goal50/draft/CHANGES.md).
    its selection its own table, LayerState.sel (a DRAM tensor the host writes before a draft pass): the layer runs
                  in the SHARED-indexer form (its indexer's weights are not used) on the positions the host names:
                  every position its passes wrote, the newest 2,048 of them.
    its sites     table entries 2 N and 2 N + 1: constants that make the two sites plain residuals
                  (weights.residual_site); the backbone's head site moves to 2 N + 2 (where the model's HEAD looks:
                  2 x its layer count) and the draft head's site is 2 N + 3 (weights.head_site: stream 0, the
                  layer's final norm).
    P1 without the post-mix   the layer's P1 is built with post=False: it takes the streams as the host wrote them
                  and fetches its site's parameters itself. (With post=True it would read them from the arena range
                  the site chain fills in the MLP program BEFORE a P1; here a HEAD and the host lie between.)
"""

from __future__ import annotations

import os
import time

import torch

import ttnn
from models.experimental.hy4_preview.fused.kv_store import frames as kv_frames
from models.experimental.hy4_preview.fused.model import ends_fused as EF
from models.experimental.hy4_preview.fused.model.decode_model import DecodeModel
from models.experimental.hy4_preview.fused.model.program import ROWS, Stack, is_mock
from models.experimental.hy4_preview.fused.mtp import weights as W
from models.experimental.hy4_preview.fused.projections import layout as L
from models.experimental.hy4_preview.fused.projections import prepare as PP
from models.experimental.hy4_preview.fused.sparse_mla import layout as SL

HIDDEN = 6144
TOPK = 2048


class SpecDecodeModel(DecodeModel):
    def __init__(self, mesh_device, layers=78, streams_root=None, **kwargs):
        """layers: the backbone's. kwargs: DecodeModel's (the model has its own stores and frame tables)."""
        assert "stores" not in kwargs, "the MTP layer's cache is a layer slot of the model's own store"
        assert not PP.is_full(int(layers)), "layer slot N must not be a full-indexer layer number"
        self.backbone = int(layers)
        self.streams_root = streams_root or os.environ.get(W.STREAMS_ENV, W.DEFAULT_STREAMS)
        super().__init__(mesh_device, layers=self.backbone + 1, tables=True, **kwargs)
        st = self.st
        self.mtp = st.layers[self.backbone]
        assert len(st.layers) == self.backbone + 1 and not self.mtp.full
        # the layer's own selection table (indexer_scan Cut.table's form: row 0 the counts, row 1 + u row u's ids)
        self.draft_sel = ttnn.from_torch(
            torch.zeros(1, 1, 1 + ROWS, TOPK, dtype=torch.int32),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh_device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        self.mtp.sel = self.draft_sel
        self.draft_head = EF.EndsHead(st, 2 * self.backbone + 3, self.head.stream, K=1)
        self.draft_ids = EF.id_tensor(mesh_device)
        self.draft_programs = None
        self.draft_trace = None
        self.draft_passes = 0
        # seconds the host spent in each part of the relay (a measurement: what has to move to the device first)
        self.host_s = {"hidden read": 0.0, "streams": 0.0, "selection": 0.0, "draft pass and its ids": 0.0}
        ttnn.synchronize_device(mesh_device)

    # ------------------------------------------------------------------------------------------ weights
    def _load(self):
        st, n = self.st, self.backbone
        norms = W.norms()
        plain = st.set_sites

        def set_sites(sites, gammas):
            """The backbone's 2 N sites and its head's, as DecodeModel._load gives them, with the MTP layer's in
            between: 2 N, 2 N + 1 its two residual sites, 2 N + 2 the backbone's head, 2 N + 3 the draft head."""
            assert len(sites) == 2 * n + 1 and len(gammas) == 2 * n + 1
            head = EF.head_site(*W.head_site())
            sites = list(sites[:-1]) + [W.residual_site(), W.residual_site(), sites[-1], head]
            gammas = list(gammas[:-1]) + [
                norms["input_layernorm"],
                norms["post_attention_layernorm"],
                gammas[-1],
                norms["final_layernorm"],
            ]
            return plain(sites, gammas)

        st.set_sites, self.layers = set_sites, n
        try:
            super()._load()  # (the backbone's layers 0 .. N - 1)
        finally:
            self.layers = n + 1
            del st.set_sites
        attention, _, sink = W.attention_weights()
        weight, bias = W.router()
        st.add_layer(
            n,
            L.layer_weights(attention, None, None),  # (no indexer: the layer runs on the selection the host names)
            sink,
            2 * n,
            2 * n + 1,
            cache_layer=n,
            dense=False,
            router_weight=weight,
            router_bias=bias,
            streams=W.load_experts(self.mesh, self.mlp_split, self.streams_root),
        )

    # ------------------------------------------------------------------------------------------ the verify pass
    def _launch(self, after=None):
        if self.programs is None:  # (the backbone's layers only; DecodeModel._launch puts IN before and HEAD behind)
            st, out = self.st, []
            for state in st.layers[: self.backbone]:
                for name, io, desc in st.layer_programs(state, post=True):
                    out.append((f"{name}[{state.key}]", io, desc))
            self.programs = out
        super()._launch(after)

    def read_hidden(self) -> torch.Tensor:
        """[8, 6144]: the rows' final normed hidden of the last verify pass, as the HEAD's hub on the root took it
        (BF16 values). A host read of the root's arena."""
        t0 = time.perf_counter()
        ttnn.synchronize_device(self.mesh)
        x = self.head.read_hub(self.st.topo.root)["x"]
        self.host_s["hidden read"] += time.perf_counter() - t0
        return x

    # ------------------------------------------------------------------------------------------ the draft pass
    def selection_shards(self, visible):
        """visible[r]: None, or (lo, hi): row r sees the layer's entries of positions lo .. hi of its conversation.
        -> 32 host tensors, one a chip: the selection table of that chip (ids = stripe rows of the conversation)."""
        chips = self.mesh.get_num_devices()
        tables = torch.zeros(chips, 1 + ROWS, TOPK, dtype=torch.int32)
        for r, span in enumerate(visible):
            if span is None:
                continue
            lo, hi = int(span[0]), int(span[1])
            assert 0 <= lo <= hi < self.max_positions and hi - lo < TOPK, (r, span)
            p = torch.arange(lo, hi + 1)
            chip = (p // kv_frames.STRIPE_BLOCK) % kv_frames.CHIPS
            row = (p // kv_frames.PERIOD) * kv_frames.STRIPE_BLOCK + p % kv_frames.STRIPE_BLOCK
            for c in chip.unique().tolist():
                ids = row[chip == c]
                tables[c, 0, r] = ids.numel()
                tables[c, 1 + r, : ids.numel()] = ids.to(torch.int32)
        return [
            ttnn.from_torch(tables[c][None, None], dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT) for c in range(chips)
        ]

    def _draft_launch(self):
        if self.draft_programs is None:
            self.draft_programs = [
                (f"{name}[mtp]", io, desc) for name, io, desc in self.st.layer_programs(self.mtp, post=False)
            ]
        Stack.launch(self.draft_programs)
        self.draft_head.launch(self.draft_ids, None)

    def draft_pass(self, x, visible):
        """The MTP layer over the rows of the last verify pass (same rows, same positions). x [8, 6144]: the rows'
        block inputs (a row of no interest: zeros). visible: per row None (an idle row of the verify pass) or (lo,
        hi) with hi the row's own position. Returns the rows' greedy ids (the drafts), 8 ints.
        The first call launches program by program (it compiles), the second is captured as a trace of its own and
        is that trace's first replay, later ones are replays (a model built with trace=True)."""
        st, mesh = self.st, self.mesh
        t0 = time.perf_counter()
        streams = torch.zeros(ROWS, 4, HIDDEN)
        streams[:, 0] = x.float()
        st.set_streams(streams)
        t1 = time.perf_counter()
        host = ttnn.from_host_shards(self.selection_shards(visible), mesh.shape)
        ttnn.copy_host_to_device_tensor(host, self.draft_sel)
        t2 = time.perf_counter()
        self.host_s["streams"] += t1 - t0
        self.host_s["selection"] += t2 - t1
        if not self.traced or self.draft_passes == 0 or is_mock():
            self._draft_launch()
        elif self.draft_trace is None:
            self.draft_trace = ttnn.begin_trace_capture(mesh, cq_id=0)
            try:
                self._draft_launch()
            finally:
                ttnn.end_trace_capture(mesh, self.draft_trace, cq_id=0)
            ttnn.execute_trace(mesh, self.draft_trace, cq_id=0, blocking=False)
        else:
            ttnn.execute_trace(mesh, self.draft_trace, cq_id=0, blocking=False)
        self.draft_passes += 1
        if is_mock():
            return [0] * ROWS
        ttnn.synchronize_device(mesh)
        ids = EF.read_ids(self.draft_ids, chip=self.root)
        self.host_s["draft pass and its ids"] += time.perf_counter() - t2
        return ids

    def time_draft(self, replays=20) -> float:
        """ms of one draft pass on the device: the draft trace ``replays`` times back to back, one synchronize."""
        assert self.draft_trace is not None
        t0 = time.perf_counter()
        for _ in range(replays):
            ttnn.execute_trace(self.mesh, self.draft_trace, cq_id=0, blocking=False)
        ttnn.synchronize_device(self.mesh)
        return 1e3 * (time.perf_counter() - t0) / replays

    def release_trace(self):
        if self.draft_trace is not None:
            ttnn.release_trace(self.mesh, self.draft_trace)
            self.draft_trace = None
        super().release_trace()
