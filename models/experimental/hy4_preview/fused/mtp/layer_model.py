# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The MTP layer as a layer of the fused decode's own programs (MTP.md 4e step 3). No kernel and no file of the model
is changed: ``MtpLayerModel`` is fused/model DecodeModel with ONE layer whose data are the MTP layer's.

    block input   NOT on the device: the host computes x = eh_proj(cat(enorm(emb(next token)), hnorm(hidden)))
                  (``BlockInput``, reference/mtp.py project) and gives the rows' x to a pass. They reach the root's
                  site through the model's own IN program (fused/model ends_fused.py EndsIn): its "embedding table"
                  is a tensor of 8 rows, the pass's x, and the ids are 0 .. 7. Its coefficient page is "post = 1 on
                  stream 0": the first P1 leaves the streams (x, 0, 0, 0).
    the layer     P1 | scan | merge | cut | P2 | MLP of a full-indexer layer (the MTP layer has its own indexer) with
                  the MTP layer's projections, sink, indexer, router and routed experts (weights.py: the experts as
                  layer 78 of fused/moe's container). Its two iHC sites are CONSTANTS that make them plain residuals
                  (weights.residual_site): the block is a = x + attn(norm(x)), stream 0 = a + mlp(norm(a)).
    its cache     the model's own stores with one layer slot: every row's P1 appends the layer's latent row and index
                  key at the row's position, the scan / merge / cut select (everything up to 2048 positions, the
                  layer's own top-k above), exactly as a backbone layer's.
    the output    the model's HEAD program: a site that takes stream 0 (weights.head_site), the MTP layer's
                  final_layernorm as the norm behind it, the backbone's LM head, greedy ids: a row's id is its draft.

``step(x, positions)``: x[r] a tensor [6144] (None: the row idles); returns the 8 drafts (ids).
"""

from __future__ import annotations

import os

import torch

import ttnn
from models.experimental.hy4_preview.fused.ihc_site import layout as ihc_layout
from models.experimental.hy4_preview.fused.model import ends_fused as EF
from models.experimental.hy4_preview.fused.model.decode_model import IDLE, DecodeModel
from models.experimental.hy4_preview.fused.model.program import ROWS
from models.experimental.hy4_preview.fused.mtp import weights as W
from models.experimental.hy4_preview.fused.projections import layout as L
from models.experimental.hy4_preview.reference.attention import rms_norm, rope_cos_sin
from models.experimental.hy4_preview.tt import frames

HIDDEN = 6144


class BlockInput:
    """The MTP layer's input on the host (fp32): reference/mtp.py Hy4MTP.project with the checkpoint's enorm, hnorm
    and eh_proj. ``embedding``: the backbone's table [vocab, 6144]."""

    def __init__(self, embedding=None, eps: float = 1e-5):
        from models.experimental.hy4_preview.fused.projections import prepare as PP

        norms = W.norms()
        self.enorm, self.hnorm = norms["enorm"], norms["hnorm"]
        (self.eh_proj,) = W.tensors(["eh_proj.weight"])
        self.embedding = PP.checkpoint_tensors(["model.embed_tokens.weight"])[0] if embedding is None else embedding
        self.eps = eps

    def __call__(self, hidden: torch.Tensor, tokens, positions) -> torch.Tensor:
        """hidden [R, 6144] (the backbone's final normed hidden of a row, or the layer's own previous output),
        tokens [R] (the token one position on), positions [R] -> x [R, 6144]."""
        positions = torch.as_tensor(positions)
        e = self.embedding[torch.as_tensor(tokens, dtype=torch.long)].float()
        e = torch.where((positions == 0)[:, None], torch.zeros_like(e), e)  # (vLLM zeroes it at position 0)
        cat = torch.cat([rms_norm(e, self.enorm, self.eps), rms_norm(hidden.float(), self.hnorm, self.eps)], dim=-1)
        return torch.nn.functional.linear(cat, self.eh_proj)


class MtpLayerModel(DecodeModel):
    def __init__(self, mesh_device, streams_root=None, **kwargs):
        """kwargs: DecodeModel's (max_positions, trace, keep_logits, mlp_split, ..). streams_root: where the layer's
        expert streams are (weights.prepare_experts; default $HY4_MTP_STREAMS)."""
        assert "layers" not in kwargs and "stores" not in kwargs
        kwargs.setdefault("feed", False)  # (this model's rows are x rows the host writes per pass: _inputs below)
        self.streams_root = streams_root or os.environ.get(W.STREAMS_ENV, W.DEFAULT_STREAMS)
        super().__init__(mesh_device, layers=1, **kwargs)
        st = self.st
        # the IN program on the pass's x rows instead of the embedding table
        ttnn.deallocate(self.ein.table)
        self.ein = EF.EndsIn(st, torch.zeros(ROWS, HIDDEN))
        site = st.site
        post = torch.zeros(ROWS, 4)
        post[:, 0] = 1.0
        coef = ihc_layout.coef_to_page(torch.zeros(ROWS, 4), post, site.lanes)
        consts = torch.cat([torch.zeros(32, 32 * site.px), coef], dim=1)
        ttnn.deallocate(self.ein.consts)
        self.ein.consts = ttnn.from_torch(
            consts.reshape(1, 1, 32, -1),
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            device=mesh_device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        EF.write_ids(self.ids_in, list(range(ROWS)))
        ttnn.synchronize_device(mesh_device)

    # ------------------------------------------------------------------------------------------ weights
    def _load(self):
        st = self.st
        assert self.full == [0] and self.layers == 1 and self.expert_order == "present"
        attention, indexer, sink = W.attention_weights()
        norms = W.norms()
        st.set_sites(
            [W.residual_site(), W.residual_site(), EF.head_site(*W.head_site())],
            [norms["input_layernorm"], norms["post_attention_layernorm"], norms["final_layernorm"]],
        )
        weight, bias = W.router()
        st.add_layer(
            0,
            L.layer_weights(attention, None, indexer),
            sink,
            0,
            1,
            cache_layer=0,
            dense=False,
            router_weight=weight,
            router_bias=bias,
            streams=W.load_experts(self.mesh, self.mlp_split, self.streams_root),
        )

    # ------------------------------------------------------------------------------------------ the pass
    def _inputs(self, x, positions):
        assert len(x) == len(positions) == ROWS
        active = [v is not None for v in x]
        rows = torch.zeros(ROWS, HIDDEN)
        for r in range(ROWS):
            if active[r]:
                p = int(positions[r])
                assert p == self._next[r], f"row {r}: position {p}, its next one is {self._next[r]}"
                assert p < self.max_positions
                rows[r] = x[r].float()
        pos = [int(positions[r]) if active[r] else None for r in range(ROWS)]
        st = self.st
        host = ttnn.from_torch(
            rows, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh)
        )
        ttnn.copy_host_to_device_tensor(host, self.ein.table)
        st.set_positions([IDLE if p is None else p for p in pos])
        cos, sin = rope_cos_sin(torch.tensor([0 if p is None else p for p in pos]), self.acfg)
        st.set_rope(*frames.rope_tables(cos, sin))
        st.set_contexts([0 if p is None else p + 1 for p in pos])
        return active

    def read_output(self) -> torch.Tensor:
        """[8, 6144]: the rows' final normed hidden as the HEAD's hub on the root took it (BF16 values): the
        layer's output, what a draft row is fed. A host read of the root's arena: not for a serving loop."""
        ttnn.synchronize_device(self.mesh)
        return self.head.read_hub(self.st.topo.root)["x"]
