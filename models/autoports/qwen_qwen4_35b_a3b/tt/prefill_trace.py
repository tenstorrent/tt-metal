# SPDX-License-Identifier: Apache-2.0
"""Traced prefill for short fresh prompts (p0 = 0, padded length in a few small Tp buckets).

One trace per Tp bucket covers the embedding and all 40 layers; the head (last-row tile copy, final HC, LM head,
readback) runs untraced after the replay. Every request-dependent value the layers read is a persistent device
input (Qwen4Prefill._tin), so the trace is independent of the token count, the slot and the page table:
  emb [1,1,Tp,2048] bf16, rowmask [1,1,Tp,1] fp32, pe<li> (PLE rows), tail<n> / tr0_<n> (state_tail row index and
  tile-row offset), slot / slot_f (GDN state page offset, state-row mask), pt_fill / pt_attn / cs (QSA pages).
The first request of a bucket (or capture_all at warm-up, the serving order) compiles and runs untraced on the input
buffers, then captures (capture does not execute); later requests copy their inputs into the buffers and replay. Results are bit-identical to the untraced
prefill (tests/test_prefill_trace.py)."""

from __future__ import annotations

import numpy as np
import torch

import ttnn

BLOCK = 64


class PrefillTrace:
    def __init__(self, P, buckets=(128, 256, 512)):
        self.P = P
        self.buckets = tuple(buckets)
        self.tr = {}  # Tp -> (trace id, input buffers, output h)
        self.stats = {"replays": 0, "captures": 0}

    def eligible(self, T, p0):
        P = self.P
        return p0 == 0 and P.hcp is None and P.bucketing() and P.padded_len(T) in self.buckets

    # -- host inputs ---------------------------------------------------------------------------------------------
    def host_inputs(self, tokens, slot):
        """name -> (torch tensor, dtype, layout) for a fresh prompt; advances the slot's PLE n-gram context as the
        untraced prefill does."""
        P = self.P
        c, S = P.cfg, P.S
        T = len(tokens)
        Tp = P.padded_len(T)
        tok_t = torch.tensor([int(t) for t in tokens], dtype=torch.long)
        pad_tok = torch.cat([tok_t, tok_t[-1:].repeat(Tp - T)])
        out = {}
        emb = P.ref.embed(pad_tok)
        out["emb"] = (emb.reshape(1, 1, Tp, c.hidden), ttnn.bfloat16, ttnn.TILE_LAYOUT)
        out["rowmask"] = ((torch.arange(Tp) < T).float().reshape(1, 1, Tp, 1), ttnn.float32, ttnn.TILE_LAYOUT)
        from prefill import ngram_ids  # noqa: PLC0415

        pctx = torch.full((c.ngram_size - 1,), c.eos, dtype=torch.long)
        nst = set()
        for li, lw in P.W.layers.items():
            if lw.ple is not None:
                mult, sizes, offs, _, _ = P.ref._ple_meta(li)
                ids = ngram_ids(pad_tok, pctx, mult, sizes, offs, c.eos, c.ngram_size, c.heads_per_ngram)
                pe = P.ref.ple_lookup(li, ids).reshape(Tp, -1)
                out[f"pe{li}"] = (pe.reshape(1, 1, Tp, -1), ttnn.bfloat16, ttnn.TILE_LAYOUT)
                nst.add(S.ple_conv[li].shape[0])
            if lw.kind == "gdn":
                nst.add(S.gdn_conv[li].shape[0])
        if any(lw.ple is not None for lw in P.W.layers.values()):
            S.ple_ctx[slot] = torch.cat([pctx, tok_t])[-(c.ngram_size - 1) :].clone()
        for n in sorted(nst):
            tr0, idx = P.tail_index(T, Tp, n)
            out[f"tail{n}"] = (idx, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
            out[f"tr0_{n}"] = (torch.full((1, 16), tr0, dtype=torch.int32), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
        out["slot"] = (torch.full((1, 16), int(slot), dtype=torch.int32), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
        out["slot_f"] = (torch.full((1, 1, 1, 1), float(slot)), ttnn.bfloat16, ttnn.TILE_LAYOUT)
        pt_row = S.page_table[slot]
        nb = Tp // BLOCK
        nvalid = -(-T // BLOCK)
        pg = P._pages(pt_row, 0, nb, nvalid)
        out["pt_fill"] = (torch.as_tensor(pg).reshape(1, nb), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)
        npages = P.ctx_len(Tp) // BLOCK
        pt = np.full(npages, pt_row[nvalid - 1], dtype=np.int32)
        pt[:nvalid] = pt_row[:nvalid]
        out["pt_attn"] = (torch.as_tensor(pt).reshape(1, npages), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)
        out["pt_gather"] = (torch.as_tensor(pt).reshape(1, npages), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
        out["cs"] = (torch.tensor([0], dtype=torch.int32), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)
        return out

    # -- run -----------------------------------------------------------------------------------------------------
    def _layers(self, tokens, slot, ctx):
        P = self.P
        h = P.prepare(tokens, slot, 0, ctx)
        for li in range(P.cfg.n_layers):
            h = P.layer(li, h, ctx)
        return h

    def prefill(self, tokens, slot):
        """Fresh prompt (p0 = 0) -> last-row logits [1, V] (host), like Qwen4Prefill.prefill(tokens, slot, 0)."""
        P = self.P
        T = len(tokens)
        Tp = P.padded_len(T)
        hi = self.host_inputs(tokens, slot)
        if Tp not in self.tr:
            return self._capture(Tp, hi, tokens, slot)
        tid, bufs, h = self.tr[Tp]
        assert set(hi) == set(bufs), f"trace inputs changed: {sorted(set(hi) ^ set(bufs))}"
        for name, (t, dt, lay) in hi.items():
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(t.contiguous(), dtype=dt, layout=lay, mesh_mapper=P.rep), bufs[name]
            )
        ttnn.execute_trace(P.mesh, tid, cq_id=0, blocking=False)
        self.stats["replays"] += 1
        return P.head(h, {"T": T})[-1]

    def _capture(self, Tp, hi, tokens, slot):
        P = self.P
        bufs = {name: P.up(t, dt, lay) for name, (t, dt, lay) in hi.items()}
        try:
            P._tin = dict(bufs)
            h = self._layers(tokens, slot, {})  # compiles every program; this request's result
            lg = P.head(h, {"T": len(tokens)})[-1]
            ttnn.synchronize_device(P.mesh)
            P._tin = dict(bufs)  # derived inputs (slot masks) are recomputed inside the trace
            tid = ttnn.begin_trace_capture(P.mesh, cq_id=0)
            try:
                h_t = self._layers(tokens, slot, {})
            finally:
                ttnn.end_trace_capture(P.mesh, tid, cq_id=0)
        finally:
            P._tin = None
        self.tr[Tp] = (tid, bufs, h_t)
        self.stats["captures"] += 1
        return lg

    def capture_all(self, slot, token=0):
        """Capture every bucket now (after Qwen4Prefill.warmup_shapes, before serving): no trace is captured while
        serving, so no buffer that outlives a request is allocated after a capture by the traced path itself.
        Writes slot `slot`'s state and the blocks of its page-table row (use an idle slot)."""
        for Tp in self.buckets:
            if Tp not in self.tr:
                self.prefill([token] * Tp, slot)

    def release(self):
        for tid, _, _ in self.tr.values():
            ttnn.release_trace(self.P.mesh, tid)
        self.tr.clear()
