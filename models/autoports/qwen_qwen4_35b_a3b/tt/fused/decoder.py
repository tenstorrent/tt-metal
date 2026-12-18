# SPDX-License-Identifier: Apache-2.0
"""Decode step of Qwen4-35B-A3B on a 1x2 mesh, built from the fused layer programs.

One step for the 32 state slots (rows); B = users the per-user loops cover (1 or 32 bucket):
  A: layer 0 attention (GDN; the hyper state is built in L1 from the token ids the sampler left in `tokens`) + MoE 0
  host, while A runs: PLE n-gram ids of the previous token per slot, row gather from the host tables, upload `ple_emb`
  B: PLE (layer 1) -> layers 1..39 (attention half: GDN or QSA, then MoE half) -> final mixer + LM head + sampler,
     which writes the next token ids into `tokens` (read back by the host) and advances the sampler counter.
Each program is one fused program per chip; attention halves use all-reduce parity 0, MoE halves parity 1 (the two
alternate, so a receive slot is never reused before it was consumed).

State lives in tt.prefill.Qwen4State (same formats as prefill): gdn_rec, gdn_conv, ple_conv, QSA caches.
"""
import inspect

import torch
from tt.fused.common import active_tensor, write_active
from tt.fused.gdn_layer import GdnAttnLayer, GdnShared, dev, link_decoder
from tt.fused.lmhead import LmHead, params_tensor, tokens_tensor
from tt.fused.moe_layer import MoeLayer
from tt.fused.ple import PleLayer, emb_tensor
from tt.weights import load_embed

import ttnn


class Qwen4Decoder:
    def __init__(
        self, md, L, state, B=32, qsa_factory=None, n_layers=None, lm_head=True, forced=False, logits_variant=False
    ):
        """qsa_factory(shared, L, li, B, hin, hout, state) -> program with .run(par) for QSA layers.
        n_layers: build only the first n layers (bring-up checks); lm_head=False skips the tail.
        forced: MoE layers use host-given expert ids (set_forced; debug: teacher-forced routing).
        logits_variant: also build an LM head that writes the full logits (read_logits) and a second B trace using it,
        for steps sampled on the host (exec_b(logits=True))."""
        cfg = L.cfg
        self.md, self.L, self.cfg, self.state, self.B = md, L, cfg, state, B
        n_layers = cfg.n_layers if n_layers is None else n_layers
        self.n_layers = n_layers
        sh = GdnShared(md)
        self.sh = sh
        self.hx = [dev(torch.zeros(64, 8192), md, ttnn.float32, shard=True) for _ in range(2)]  # fp32 hyper state
        self.tokens = tokens_tensor(md)
        self.params = params_tensor(md)
        self.emb_table = load_embed(L)
        self.ple_emb = emb_tensor(md)
        self.prog_a, self.prog_b = [], []  # (name, callable)
        self.moe = {}
        self.active = active_tensor(md)  # slot mask: 0 = empty / mid-prefill, its decode-side state is left untouched
        self.mask_layers = []  # programs that honour `active` (the others update all 32 rows)

        def with_active(cls, kw):
            if "active" in inspect.signature(cls.__init__).parameters:
                kw["active"] = self.active
                self.mask_layers.append(cls.__name__)
            return kw

        cur = 0
        for li in range(n_layers):
            seq = self.prog_a if li == 0 else self.prog_b
            if li in cfg.ple_layers:
                p = PleLayer(
                    sh,
                    L,
                    B,
                    self.hx[cur],
                    self.hx[1 - cur],
                    self.ple_emb,
                    state.ple_conv[li],
                    li=li,
                    **with_active(PleLayer, {}),
                )
                seq.append((f"L{li}.ple", p.run))
                cur ^= 1
            if cfg.layer_types[li] == "linear_attention":
                kw = dict(tokens=self.tokens, emb_table=self.emb_table) if li == 0 else {}
                kw = with_active(GdnAttnLayer, kw)
                p = GdnAttnLayer(
                    sh, L, li, B, state.gdn_rec[li], state.gdn_conv[li], self.hx[cur], self.hx[1 - cur], **kw
                )
            else:
                if qsa_factory is not None:
                    p = qsa_factory(sh, L, li, B, self.hx[cur], self.hx[1 - cur], state)
                else:
                    from tt.fused.qsa_layer import QsaAttnLayer

                    # the last QSA layer of the step advances the device positions (no host write per step)
                    last_qsa = max(i for i in range(n_layers) if cfg.layer_types[i] != "linear_attention")
                    p = QsaAttnLayer(
                        sh,
                        L,
                        li,
                        B,
                        self.hx[cur],
                        self.hx[1 - cur],
                        state,
                        advance=li == last_qsa,
                        **with_active(QsaAttnLayer, {}),
                    )
            seq.append((f"L{li}.attn", lambda p=p: p.run(0)))
            cur ^= 1
            p = MoeLayer(
                sh,
                L,
                li,
                B,
                self.hx[cur],
                self.hx[1 - cur],
                forced_ids=torch.zeros(B, 8) if forced else None,
                **with_active(MoeLayer, {}),
            )
            self.moe[li] = p
            seq.append((f"L{li}.moe", lambda p=p: p.run(1)))
            cur ^= 1
        self.h_final = self.hx[cur]
        self.lm = None
        if lm_head:
            self.lm = LmHead(sh, L, B, self.h_final, self.params, self.tokens)
            self.prog_b.append(("lmhead", lambda: self.lm.run(0)))
        self.lm_l, self.prog_bl = None, None
        if lm_head and logits_variant:
            self.lm_l = LmHead(sh, L, B, self.h_final, self.params, self.tokens, dbg_logits=True)
            self.prog_bl = self.prog_b[:-1] + [("lmhead_logits", lambda: self.lm_l.run(0))]
        # resident HC blob: each linked program prefetches its successor's HC-mix weights (bit-identical; docs/HC_MIX.md)
        self.res_links = link_decoder(self)
        self.traces = None

    # -- untraced ------------------------------------------------------------------------------------------------
    def run_a(self):
        for _, f in self.prog_a:
            f()

    def run_b(self):
        for _, f in self.prog_b:
            f()

    # -- traced: two traces per step (the PLE upload sits between them) ----------------------------------------------
    def run_b_logits(self):
        for _, f in self.prog_bl:
            f()

    def capture(self):
        """Warm-up + capture. Runs the programs (2-3 steps' worth): callers reset positions/tokens afterwards."""
        self.run_a()
        self.run_b()
        if self.prog_bl:
            self.run_b_logits()
        ttnn.synchronize_device(self.md)
        ta = ttnn.begin_trace_capture(self.md, cq_id=0)
        self.run_a()
        ttnn.end_trace_capture(self.md, ta, cq_id=0)
        tb = ttnn.begin_trace_capture(self.md, cq_id=0)
        self.run_b()
        ttnn.end_trace_capture(self.md, tb, cq_id=0)
        tbl = None
        if self.prog_bl:
            tbl = ttnn.begin_trace_capture(self.md, cq_id=0)
            self.run_b_logits()
            ttnn.end_trace_capture(self.md, tbl, cq_id=0)
        ttnn.synchronize_device(self.md)
        self.traces = (ta, tb, tbl)

    def exec_a(self):
        ttnn.execute_trace(self.md, self.traces[0], cq_id=0, blocking=False)

    def exec_b(self, logits=False):
        """logits=True: the variant whose LM head also writes the full logits (decoder built with logits_variant)."""
        ttnn.execute_trace(self.md, self.traces[2] if logits else self.traces[1], cq_id=0, blocking=False)

    def release(self):
        if self.traces:
            for t in self.traces:
                if t is not None:
                    ttnn.release_trace(self.md, t)
            self.traces = None

    # -- host io ---------------------------------------------------------------------------------------------------
    def write_tokens(self, toks):
        """toks: [32] int (slots); host -> device token ids (first step after prefill, or teacher forcing)."""
        host = ttnn.from_torch(
            torch.as_tensor(toks, dtype=torch.int32).reshape(1, 32),
            dtype=ttnn.int32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=ttnn.ReplicateTensorToMesh(self.md),
        )
        ttnn.copy_host_to_device_tensor(host, self.tokens)

    def set_forced(self, li, ids):
        """ids [B, 8] expert ids for layer li's MoE (decoder built with forced=True)."""

        fid = torch.zeros(256, dtype=torch.int32)
        fid[: ids.numel()] = ids.flatten().to(torch.int32)
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(
                fid.reshape(1, 256),
                dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                mesh_mapper=ttnn.ReplicateTensorToMesh(self.md),
            ),
            self.moe[li].t["fid"],
        )

    def read_tokens(self):
        t = ttnn.to_torch(ttnn.get_device_tensors(self.tokens)[0]).reshape(-1)
        return t.to(torch.int64)

    def hyper(self):
        """Final hyper state of chip 0 [32, 8192] fp32 (debug)."""
        return ttnn.to_torch(self.h_final, mesh_composer=ttnn.ConcatMeshToTensor(self.md, dim=0))[:32].float()

    # -- serving interface (tt/generator_vllm.py) -------------------------------------------------------------------
    def _rm_i32(self, x):
        return ttnn.from_torch(
            x.to(torch.int32).contiguous(),
            dtype=ttnn.int32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=ttnn.ReplicateTensorToMesh(self.md),
        )

    def write_positions(self, pos):
        """pos: 32 ints, the position of the token each slot decodes next; pos < 0 = slot not in this step (empty or
        mid-prefill): its mask bit is cleared so mask-aware programs leave its state alone (see self.mask_layers;
        the other programs still update all 32 rows). Outside the trace, when batch membership changes."""
        p = torch.as_tensor(list(pos), dtype=torch.int64)[:32]
        act = p >= 0
        write_active(self.active, act.tolist(), self.md)
        if getattr(self.state, "qsa_pos", None) is not None:
            v = torch.zeros(1, 32, dtype=torch.int32)
            v[0, : p.numel()] = torch.where(act, p, torch.zeros_like(p)).to(torch.int32)
            ttnn.copy_host_to_device_tensor(self._rm_i32(v), self.state.qsa_pos)

    def write_page_table(self, pt):
        """pt: [32, W] block ids (host); copied into Qwen4State.page_table and the device copy QSA reads."""
        import numpy as np

        pt = np.asarray(pt, dtype=np.int32)
        st = self.state
        st.page_table[:, :] = 0
        w = min(pt.shape[1], st.page_table.shape[1])
        st.page_table[: pt.shape[0], :w] = pt[:, :w]
        if getattr(st, "qsa_pt", None) is not None:
            x = torch.zeros(32, st.qsa_MB, dtype=torch.int32)
            x[:, : st.page_table.shape[1]] = torch.from_numpy(st.page_table)
            ttnn.copy_host_to_device_tensor(self._rm_i32(x), st.qsa_pt)

    def remap_slots(self, perm):
        """perm[new_slot] = old_slot for the decoder-only per-slot tensors (QSA idx_rawbuf). Qwen4State's own tensors
        and the PLE n-gram context are remapped by the caller."""
        idx = torch.as_tensor(list(perm), dtype=torch.long)
        for li, t in getattr(self.state, "idx_rawbuf", {}).items():
            x = ttnn.to_torch(ttnn.get_device_tensors(t)[0]).reshape(32, -1)
            y = x[idx]
            host = ttnn.from_torch(
                y.contiguous(),
                dtype=t.dtype,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                mesh_mapper=ttnn.ReplicateTensorToMesh(self.md),
            )
            ttnn.copy_host_to_device_tensor(host, t)

    def load_prefill_slot(self, slot, pos, pagecopy=None):
        """After a prefill of slot up to position pos (exclusive): copy the raw indexer keys of the incomplete 4-token
        group (positions 4*(pos//4) .. pos-1) from the paged idx_raw cache into idx_rawbuf[li][slot] (slot p % 4).
        pagecopy: the prefill's page-copy program (Qwen4Prefill.pc; runtime page offset, one compiled program). Without
        it ttnn.slice is used, which compiles one program per block id (not allowed after a decode trace capture)."""
        st = self.state
        g0 = (pos // 4) * 4
        from tt.prefill import BLOCK

        for li, t in getattr(st, "idx_rawbuf", {}).items():
            x = ttnn.to_torch(ttnn.get_device_tensors(t)[0]).reshape(32, 4, -1)
            x[slot] = 0
            D = x.shape[-1]
            for p in range(g0, pos):
                blk = int(st.page_table[slot, p // BLOCK])
                if pagecopy is not None:
                    page = pagecopy.copy(st.idx_raw[li], blk * (BLOCK * D // 1024), [1, 1, BLOCK, D])
                else:
                    page = ttnn.slice(st.idx_raw[li], [blk, 0, 0, 0], [blk + 1, 1, BLOCK, D])
                row = ttnn.to_torch(ttnn.get_device_tensors(page)[0]).reshape(BLOCK, -1)[p % BLOCK]
                del page
                x[slot, p % 4] = row.to(x.dtype)
            host = ttnn.from_torch(
                x.reshape(32, -1).contiguous(),
                dtype=t.dtype,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                mesh_mapper=ttnn.ReplicateTensorToMesh(self.md),
            )
            ttnn.copy_host_to_device_tensor(host, t)

    def read_logits(self):
        """Full logits [32, 248320] fp32 of the last exec_b(logits=True) step (chip c holds vocab half c)."""
        assert self.lm_l is not None, "build with logits_variant=True"
        halves = [ttnn.to_torch(t).float() for t in ttnn.get_device_tensors(self.lm_l.lg)]
        return torch.cat([h.reshape(32, -1) for h in halves], dim=1)
