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
import torch
from tt.fused.gdn_layer import GdnAttnLayer, GdnShared, dev
from tt.fused.lmhead import LmHead, params_tensor, tokens_tensor
from tt.fused.moe_layer import MoeLayer
from tt.fused.ple import PleLayer, emb_tensor
from tt.weights import load_embed

import ttnn


class Qwen4Decoder:
    def __init__(self, md, L, state, B=32, qsa_factory=None, n_layers=None, lm_head=True, forced=False):
        """qsa_factory(shared, L, li, B, hin, hout, state) -> program with .run(par) for QSA layers.
        n_layers: build only the first n layers (bring-up checks); lm_head=False skips the tail.
        forced: MoE layers use host-given expert ids (set_forced; debug: teacher-forced routing)."""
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
        cur = 0
        for li in range(n_layers):
            seq = self.prog_a if li == 0 else self.prog_b
            if li in cfg.ple_layers:
                p = PleLayer(sh, L, B, self.hx[cur], self.hx[1 - cur], self.ple_emb, state.ple_conv[li], li=li)
                seq.append((f"L{li}.ple", p.run))
                cur ^= 1
            if cfg.layer_types[li] == "linear_attention":
                kw = dict(tokens=self.tokens, emb_table=self.emb_table) if li == 0 else {}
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
                    p = QsaAttnLayer(sh, L, li, B, self.hx[cur], self.hx[1 - cur], state, advance=li == last_qsa)
            seq.append((f"L{li}.attn", lambda p=p: p.run(0)))
            cur ^= 1
            p = MoeLayer(sh, L, li, B, self.hx[cur], self.hx[1 - cur], forced_ids=torch.zeros(B, 8) if forced else None)
            self.moe[li] = p
            seq.append((f"L{li}.moe", lambda p=p: p.run(1)))
            cur ^= 1
        self.h_final = self.hx[cur]
        self.lm = None
        if lm_head:
            self.lm = LmHead(sh, L, B, self.h_final, self.params, self.tokens)
            self.prog_b.append(("lmhead", lambda: self.lm.run(0)))
        self.traces = None

    # -- untraced ------------------------------------------------------------------------------------------------
    def run_a(self):
        for _, f in self.prog_a:
            f()

    def run_b(self):
        for _, f in self.prog_b:
            f()

    # -- traced: two traces per step (the PLE upload sits between them) ----------------------------------------------
    def capture(self):
        self.run_a()
        self.run_b()
        ttnn.synchronize_device(self.md)
        ta = ttnn.begin_trace_capture(self.md, cq_id=0)
        self.run_a()
        ttnn.end_trace_capture(self.md, ta, cq_id=0)
        tb = ttnn.begin_trace_capture(self.md, cq_id=0)
        self.run_b()
        ttnn.end_trace_capture(self.md, tb, cq_id=0)
        ttnn.synchronize_device(self.md)
        self.traces = (ta, tb)

    def exec_a(self):
        ttnn.execute_trace(self.md, self.traces[0], cq_id=0, blocking=False)

    def exec_b(self):
        ttnn.execute_trace(self.md, self.traces[1], cq_id=0, blocking=False)

    def release(self):
        if self.traces:
            for t in self.traces:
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
