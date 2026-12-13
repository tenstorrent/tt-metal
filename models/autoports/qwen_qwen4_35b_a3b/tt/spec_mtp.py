# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""MTP (multi-token prediction) drafter for speculative decoding (workstream S; design: doc/SPEC_DESIGN.md in the S
folder). Off unless QWEN4_SPEC=mtp; nothing here is imported by the release path.

The checkpoint's MTP head (31 `mtp.*` tensors, vLLM 0.33 vllm/models/qwen4_exp/nvidia/mtp.py):
  row t (position t): e = fc_embedding(rms1p(embed(x[t+1]), pre_fc_norm_embedding))                 [H]
                      s = fc_hidden(rms1p(h[t], pre_fc_norm_hidden) per HC branch) + e (every branch)  [hc*H]
  s -> decoder layer "40" (QSA + indexer with its own KV, MoE 256x8 + shared, gated residuals)
  logits = lm_head(mtp mixer(s));  chained rows: (s, argmax) at position t+1.
h[t] is the target's multi-stream output of layer 39 before the final mixer. pre_fc_norm_hidden is ONE RMSNorm over
the whole hc*H vector (GemmaRMSNorm(hc*H)), not per branch; fc_hidden is shared by the branches. lm_head is the
target's (no mtp.shared_head in the checkpoint).

MtpCheckpoint maps decoder layer MTP_LAYER (40) onto `mtp.layers.0.*`, so the target's loaders (QsaLayerWeights.load,
MoeWeights.from_checkpoint, GrWeights.from_checkpoint) and the weight-cache capture build the MTP layer unchanged.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass

import torch

MTP_LAYER = 40
_TEXT = "model.language_model."


def spec_mode() -> str:
    """QWEN4_SPEC: '' (default, off) or 'mtp'"""
    v = os.environ.get("QWEN4_SPEC", "").strip().lower()
    if v not in ("", "0", "off", "mtp"):
        raise ValueError(f"QWEN4_SPEC={v!r}: '' / off or 'mtp'")
    return "mtp" if v == "mtp" else ""


def ensure_caches(mesh, cache_dir: str, log=print) -> list:
    """Builds the MTP drafter's three weight caches that are missing, on the open mesh (seconds each). Without them
    a spec ON start fails (DeviceState KeyError 40). The caches are: the decode weight cache's layer_40
    (cache_dir), the MTP head's own cache (head_dir()) and the prefill v0 layer_40 (prefill_weights.ROOT).
    QWEN4_CACHE_NO_BUILD=1 raises instead of building. Returns the names built."""
    from models.autoports.qwen_qwen4_35b_a3b.reference.weights import Checkpoint
    from models.autoports.qwen_qwen4_35b_a3b.tt import prefill_weights as PW
    from models.autoports.qwen_qwen4_35b_a3b.tt import weight_cache as WC

    def missing(d, sub):
        return not all(os.path.exists(os.path.join(d, sub, f)) for f in ("manifest.json", "small.pt"))

    todo = [n for n, d, sub in (("decode layer_40", cache_dir, f"layer_{MTP_LAYER:02d}"),
                                ("mtp head", head_dir(), "head")) if missing(d, sub)]  # fmt: skip
    if not os.path.exists(os.path.join(PW.ROOT, f"layer_{MTP_LAYER:02d}", "manifest.json")):
        todo.append("prefill layer_40")
    if not todo:
        return []
    if os.environ.get("QWEN4_CACHE_NO_BUILD", "0") == "1":
        raise RuntimeError(f"QWEN4_SPEC=mtp: MTP weight caches missing ({', '.join(todo)}) and QWEN4_CACHE_NO_BUILD=1")
    ck = Checkpoint()
    for name in todo:
        t0 = time.time()
        log(f"QWEN4_SPEC=mtp: building the MTP {name} weight cache")
        if name == "decode layer_40":
            WC.build_cache(cache_dir, [MTP_LAYER], "v1", head=False, mesh=mesh, ck=MtpCheckpoint(ck), log=log)
        elif name == "mtp head":
            WC.build_cache(head_dir(), [], "v1", head=True, mesh=mesh, ck=MtpHeadCheckpoint(ck), log=log)
        else:
            PW.build([MTP_LAYER], head=False, ck=MtpCheckpoint(ck))
        log(f"QWEN4_SPEC=mtp: MTP {name} weight cache built in {time.time() - t0:.0f}s")
    WC._FRESH.clear()
    return todo


class MtpCheckpoint:
    """Checkpoint proxy: `layers.40.*` (text names) and `model.language_model.layers.40.*` (full names) read
    `mtp.layers.0.*`; everything else passes through to the wrapped reference Checkpoint."""

    def __init__(self, ck):
        self.ck = ck
        self.path = ck.path
        self.weight_map = ck.weight_map

    @staticmethod
    def _map(name: str) -> str:
        for pre in (f"{_TEXT}layers.{MTP_LAYER}.", f"layers.{MTP_LAYER}."):
            if name.startswith(pre):
                return "mtp.layers.0." + name[len(pre) :]
        return name

    def get(self, name, dtype=torch.float32):
        m = self._map(name)
        return self.ck.get(m, dtype) if m != name else self.ck.get(name, dtype)

    def text(self, name, dtype=torch.float32):
        m = self._map(name)
        return self.ck.get(m, dtype) if m != name else self.ck.text(name, dtype)

    def layer(self, idx, dtype=torch.float32):
        if idx != MTP_LAYER:
            return self.ck.layer(idx, dtype)
        pre = "mtp.layers.0."
        return {k[len(pre) :]: self.ck.get(k, dtype) for k in self.weight_map if k.startswith(pre)}

    def ngram_table(self):
        return self.ck.ngram_table()


class MtpHeadCheckpoint(MtpCheckpoint):
    """Checkpoint proxy for capturing the MTP drafter's head (weight_cache.build_cache(head=True) into its own
    directory): the final mixer `hyper_connection_mixer.*` reads `mtp.hyper_connection_mixer.*`; lm_head and the
    embedding are the target's (the checkpoint has no mtp.shared_head)."""

    @staticmethod
    def _map(name: str) -> str:
        for pre in (f"{_TEXT}hyper_connection_mixer.", "hyper_connection_mixer."):
            if name.startswith(pre):
                return "mtp.hyper_connection_mixer." + name[len(pre) :]
        return MtpCheckpoint._map(name)


def head_dir() -> str:
    """weight cache of the MTP head (QWEN4_MTP_HEAD_CACHE, default <weight cache root>/qwen4_weights_v1_mtphead)"""
    from models.autoports.qwen_qwen4_35b_a3b.tt.weight_cache import default_dir

    return os.environ.get("QWEN4_MTP_HEAD_CACHE") or default_dir("v1") + "_mtphead"


@dataclass
class MtpHeadWeights:
    """the MTP head's own small weights (fp32 host): input fusion + final mixer (GrWeights, inject=False)."""

    fc_embedding: torch.Tensor  # [H, H] (out, in)
    fc_hidden: torch.Tensor  # [H, H], shared by the hc branches
    norm_embedding: torch.Tensor  # [H]      (1 + w) RMSNorm
    norm_hidden: torch.Tensor  # [hc*H]   (1 + w) RMSNorm over the whole multi stream
    mixer: object  # mk.gr_stage.GrWeights of mtp.hyper_connection_mixer (no inject)

    @staticmethod
    def load(ck) -> "MtpHeadWeights":
        from models.autoports.qwen_qwen4_35b_a3b.tt.mk.gr_stage import GrWeights

        g = lambda n: ck.get("mtp." + n)  # noqa: E731

        class _Mix:  # GrWeights.from_checkpoint reads ck.text(prefix + name)
            def text(self, name, dtype=torch.float32):
                return ck.get("mtp." + name, dtype)

        return MtpHeadWeights(g("fc_embedding.weight"), g("fc_hidden.weight"), g("pre_fc_norm_embedding.weight"),
                              g("pre_fc_norm_hidden.weight"),
                              GrWeights.from_checkpoint(_Mix(), "hyper_connection_mixer.", inject=False))  # fmt: skip


def rms1p(x, w, eps):
    x = x.float()
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * (1.0 + w.float())


def mtp_stream_in(hw: MtpHeadWeights, embed_rows: torch.Tensor, h_multi: torch.Tensor, hc: int, eps: float):
    """host reference of the MTP input fusion: embed_rows [n, H] (embedding of x[t+1]), h_multi [n, hc*H] -> [n, hc*H]"""
    H = embed_rows.shape[-1]
    e = torch.nn.functional.linear(rms1p(embed_rows, hw.norm_embedding, eps), hw.fc_embedding)
    hn = rms1p(h_multi, hw.norm_hidden, eps).unflatten(-1, (hc, H))
    return (torch.nn.functional.linear(hn, hw.fc_hidden) + e.unsqueeze(-2)).flatten(-2)


class MtpPrefill:
    """M2: the MTP drafter's KV (layer 40) filled during prefill, as vLLM's MTP does (positions = target positions).

    Installed as the target Prefill's after_layers hook (tt/prefill.py run): per chunk, with the final multi-stream r
    (4 branch tensors [1, 1, Sl, 2048] fp32, rows token-split over the chips) and x[t + 1] of every row:
        s_b = inv_rms(h) * (h_b @ W_b^T) + E,   W_b = fc_hidden diag(1 + n_h[2048 b : 2048 (b + 1)])
        E   = (e * rsqrt(mean(e^2) + eps)) @ W_e^T,  e = embed(x[t + 1]),  W_e = fc_embedding diag(1 + n_e)
    (pre_fc_norm_hidden is one RMSNorm over the whole 8192 vector: its scale is a per-row scalar outside the matmul),
    then layer 40's prefill (its own Prefill(layers=[40]): QSA prefill into DeviceState.qsa[40], the MTP decode
    stack's expert bank). Only the KV writes are kept. The last prompt row has no x[t + 1] yet: it is fused with
    token 0 and its KV is rewritten by the first MTP decode row at that position (D6)."""

    def __init__(self, mesh, state, mtp_ds, opts, *, emb=None, eps: float = 1e-6, root: str | None = None):
        import ttnn
        from models.autoports.qwen_qwen4_35b_a3b.reference.weights import Checkpoint
        from models.autoports.qwen_qwen4_35b_a3b.tt import prefill as PF
        from models.autoports.qwen_qwen4_35b_a3b.tt import prefill_weights as PW
        from models.autoports.qwen_qwen4_35b_a3b.tt import qsa_prefill_weights as QW
        from models.autoports.qwen_qwen4_35b_a3b.tt.qsa_prefill import QsaPrefill

        self.mesh, self.eps, self.ttnn = mesh, eps, ttnn
        root = root or PW.ROOT
        ck = MtpCheckpoint(Checkpoint())
        hw = {MTP_LAYER: QW.host_weights(MTP_LAYER, ckpt=ck)}
        xp = {MTP_LAYER: mtp_ds.handles[MTP_LAYER].weights["moe_xp"]}
        self.pf = PF.Prefill(mesh, layers=[MTP_LAYER], root=root, head=False, xp_banks=xp, opts=opts,
                             qsa=QsaPrefill(mesh, state, layers=(MTP_LAYER,), host_w=hw))  # fmt: skip
        H = PF.H
        g = lambda n: ck.get("mtp." + n)  # noqa: E731
        fch, fce = g("fc_hidden.weight"), g("fc_embedding.weight")  # [out, in]
        nh1, ne1 = 1.0 + g("pre_fc_norm_hidden.weight"), 1.0 + g("pre_fc_norm_embedding.weight")
        bf = ttnn.bfloat16
        self.wb = [PF.up_rep(mesh, (fch * nh1[H * b : H * (b + 1)][None, :]).t().contiguous(), bf) for b in range(4)]
        self.we = PF.up_rep(mesh, (fce * ne1[None, :]).t().contiguous(), bf)
        if emb is None:
            emb = PF.up_rep(mesh, torch.load(f"{root}/head/embed.pt"), bf, ttnn.ROW_MAJOR_LAYOUT)
        self.emb = emb
        self.timing = dict(chunks=0, s=0.0, skipped=0)
        self.skip = False  # set per prefill by the generator (_mtp_fill_plan): no MTP KV fill for this prefill
        # slot -> (position P - 1, layer-39 row h [8192] fp32): the prompt's last row, whose x[t + 1] (token 0) the
        # prefill does not have; the first propose after the prefill rewrites its MTP KV (spec_gen._propose)
        self.tail = {}

    def keep_tail(self, r, S, pos0, slot):
        """the last valid row (S - 1) of the final chunk's stream r (4 branch tensors, rows token-split over chips)"""
        from models.autoports.qwen_qwen4_35b_a3b.tt import prefill as PF

        ttnn = self.ttnn
        Sl = r[0].shape[-2]
        chip, l = (S - 1) // Sl, (S - 1) % Sl
        parts = []
        for t in r:  # a host read of the chip's shard (a device slice would compile a program after the warm-up)
            parts.append(ttnn.to_torch(ttnn.get_device_tensors(t)[chip]).float().reshape(-1, PF.H)[l].clone())
        self.tail[slot] = (pos0 + S - 1, torch.cat(parts))

    def fuse(self, r, nxt, S):
        """-> the MTP input rows (4 branch tensors, the layout of r). Every intermediate is freed here (the generator
        checks that a prefill leaves device memory as it found it)"""
        ttnn = self.ttnn
        from models.autoports.qwen_qwen4_35b_a3b.tt import prefill as PF

        tmp = []

        def k(t):  # a temporary: freed at the end
            tmp.append(t)
            return t

        Sl = r[0].shape[-2]
        Sp = Sl * PF.NCHIP
        idp = torch.zeros(Sp, dtype=torch.int32)
        idp[: nxt.numel()] = nxt.to(torch.int32)
        it = k(PF.up_shard(self.mesh, idp.reshape(PF.NCHIP, 1, Sl), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT))
        e0 = k(ttnn.embedding(it, self.emb, layout=ttnn.TILE_LAYOUT, memory_config=PF.DRAM))
        e = k(ttnn.typecast(ttnn.reshape(e0, (1, 1, Sl, PF.H)), ttnn.float32))
        inv_e = k(ttnn.rsqrt(k(ttnn.add(k(ttnn.mean(k(ttnn.multiply(e, e)), dim=-1, keepdim=True)), self.eps))))
        en = k(ttnn.typecast(k(ttnn.multiply(e, inv_e)), ttnn.bfloat16))
        E = k(ttnn.linear(en, self.we, dtype=ttnn.float32))
        ms = None
        for t in r:
            q = k(ttnn.mean(k(ttnn.multiply(t, t)), dim=-1, keepdim=True))
            ms = q if ms is None else k(ttnn.add(ms, q))
        inv = k(ttnn.rsqrt(k(ttnn.add(k(ttnn.multiply(ms, 0.25)), self.eps))))
        m = None
        if S < Sp:  # zero the padded rows (as Prefill.embed does)
            mk = torch.zeros(Sp, 1)
            mk[:S] = 1
            m = k(PF.up_shard(self.mesh, mk.reshape(PF.NCHIP, 1, Sl, 1), ttnn.float32))
        out = []
        for b, t in enumerate(r):
            y = k(ttnn.linear(k(ttnn.typecast(t, ttnn.bfloat16)), self.wb[b], dtype=ttnn.float32))
            o = ttnn.add(k(ttnn.multiply(y, inv)), E)
            if m is not None:
                o2 = ttnn.multiply(o, m)
                ttnn.deallocate(o)
                o = o2
            out.append(o)
        for t in tmp:
            ttnn.deallocate(t)
        return out

    def __call__(self, pf, r, nxt, S, pos0, carry, slot):
        """the target Prefill's after_layers hook"""
        if self.skip:  # another request is live: no fill (the generator marks the blocks / slot, never drafted for)
            self.tail.pop(slot, None)
            self.timing["skipped"] += 1
            return
        t0 = time.time()
        if nxt.numel() < S:  # the final chunk: its last row has no next token yet
            self.keep_tail(r, S, pos0, slot)
        s = self.fuse(r, nxt, S)
        p = self.pf
        p._pend = None
        y = p.layer(MTP_LAYER, s, nxt, S, pos0, carry, slot=slot)
        y = p.flush_inject(y)
        for t in list(s) + list(y):
            try:
                self.ttnn.deallocate(t)
            except Exception:  # noqa: S110  (a tensor the layer already freed)
                pass
        if hasattr(p.qsa_ext, "release"):
            p.qsa_ext.release()  # the QSA chunk plan is per chunk (as Prefill.run)
        self.timing["chunks"] += 1
        self.timing["s"] += time.time() - t0


class MtpFuseDev:
    """M4a: the MTP input fusion on device, between the chain stack's programs (plain ttnn ops, traceable).

    The GR stream r (GrStream: L1 height-sharded fp32 tiles of a permuted [B, 8192] image) read as a row-major table
    of 16-element runs: every run of the tile image is 16 consecutive columns of one batch row, so one ttnn.embedding
    with a fixed index gathers r into [B, 8192] rows and another scatters rows back (a zero run for the padding).
        save(name):      buf[name] = rows(r)                         (after seg 0: h = the layer-39 stream; after
                                                                       layer 40: s1 = the MTP stream, for chaining)
        fuse(name):      r = image(inv_rms(h) * (h_b @ W_b^T) + rms(e) @ W_e^T),  h = buf[name], e = rows(r)[:, :2048]
                         (after a head: r holds embed[tok] in every branch, tok = the row's draw = x[t + 1])
    Drafts are not part of the lossless contract (the verify is): the gathers are bf16 (ttnn.embedding tables are
    bf16 only), the matmuls bf16, the rest fp32."""

    def __init__(self, mesh, stream, hw: MtpHeadWeights, eps: float = 1e-6, wts=None):
        import ttnn

        self.ttnn, self.mesh, self.stream, self.eps = ttnn, mesh, stream, eps
        B, lay = stream.B, stream.lay
        self.B = B
        H = 2048
        ids = (torch.arange(B * 4 * H, dtype=torch.float64) + 1).float().reshape(B, 4 * H)  # exact below 2^24
        mat = lay.host(ids)  # [R, 32]: the row-major image of r
        self.R = mat.shape[0]
        tab = mat.reshape(-1, 16)
        first = tab[:, 0].to(torch.int64)
        real = first > 0
        assert torch.equal(tab[real], first[real, None].float() + torch.arange(16).float()[None, :]), "GR runs"
        assert bool((tab[~real] == 0).all())
        n16 = tab.shape[0]
        chunk = (first - 1) // 16  # the [B * 512] run index of a real table row
        g = torch.full((B * 4 * H // 16,), -1, dtype=torch.int64)
        g[chunk[real]] = torch.nonzero(real).reshape(-1)
        assert bool((g >= 0).all())
        sc = torch.where(real, chunk, torch.full_like(chunk, B * 4 * H // 16))  # padding -> the appended zero run
        self.n16 = n16

        def up_idx(v):
            return ttnn.from_torch(v.to(torch.int32).reshape(1, -1), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
                                   device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                                   mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))  # fmt: skip

        self.ig, self.isc = up_idx(g), up_idx(sc)
        # the chained pass's scatter (fuse(chain=True)): row perm[r] of the fused rows lands in row r (the QSA chain
        # needs a chain's active rows from its row 0: the drafting row a - 1 moves to row 0); host-written per call
        self.sc_host = sc.clone()
        self.isc_chain = up_idx(sc)
        self.chain_perm = list(range(B))
        self.zero = ttnn.from_torch(torch.zeros(1, 16), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh,
                                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                                    mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))  # fmt: skip
        bf = ttnn.bfloat16

        def up_w(w):
            return ttnn.from_torch(w.contiguous(), dtype=bf, layout=ttnn.TILE_LAYOUT, device=mesh,
                                   memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))  # fmt: skip

        if wts is None:  # (W_b^T x 4, W_e^T) bf16, shareable between the stacks' instances
            nh1, ne1 = 1.0 + hw.norm_hidden.float(), 1.0 + hw.norm_embedding.float()
            wts = ([up_w((hw.fc_hidden.float() * nh1[H * b : H * (b + 1)][None, :]).t()) for b in range(4)],
                   up_w((hw.fc_embedding.float() * ne1[None, :]).t()))  # fmt: skip
        self.wts = wts
        self.wb, self.we = wts
        self.buf = {}
        self.tids = {}
        self.capturing = False
        self.hold = []  # intermediates of the captured traces (never freed: replays write them)

    def _free(self, t):
        if self.capturing:
            self.hold.append(t)
        else:
            self.ttnn.deallocate(t)

    # ---- the ops
    def rows(self):
        """r -> [1, 1, B, 8192] fp32 tile (DRAM)"""
        ttnn = self.ttnn
        x0 = ttnn.sharded_to_interleaved(self.stream.r, ttnn.DRAM_MEMORY_CONFIG)
        x = ttnn.typecast(x0, ttnn.bfloat16)  # ttnn.embedding gathers bf16 tables only
        self._free(x0)
        xr = ttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT)
        self._free(x)
        t = ttnn.reshape(xr, (self.n16, 16))
        y = ttnn.embedding(self.ig, t, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        self._free(xr)
        y2 = ttnn.reshape(y, (1, 1, self.B, 4 * 2048))
        o16 = ttnn.to_layout(y2, ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        self._free(y)
        out = ttnn.typecast(o16, ttnn.float32)
        self._free(o16)
        return out

    def set_chain(self, perm):
        """the chained pass's row map: r row i <- fused row perm[i] (an 8 KB upload when it changes)"""
        perm = [int(v) for v in perm]
        if perm == self.chain_perm:
            return
        ttnn = self.ttnn
        sc = self.sc_host
        pad = self.B * 512
        real = sc < pad
        row, j = sc // 512, sc % 512
        pm = torch.as_tensor(perm, dtype=torch.int64)
        new = torch.where(real, pm[row.clamp(max=self.B - 1)] * 512 + j, sc)
        h = ttnn.from_torch(new.to(torch.int32).reshape(1, -1), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
                            mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh))  # fmt: skip
        ttnn.copy_host_to_device_tensor(h, self.isc_chain)
        self.chain_perm = perm

    def write(self, rows, idx=None):
        """[1, 1, B, 8192] fp32 tile -> r (in place); idx: the scatter index (default: identity rows)"""
        ttnn = self.ttnn
        r16 = ttnn.typecast(rows, ttnn.bfloat16)
        xr = ttnn.to_layout(r16, ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        self._free(r16)
        t = ttnn.concat([ttnn.reshape(xr, (self.B * 512, 16)), self.zero], dim=0)
        self._free(xr)
        y = ttnn.embedding(self.isc if idx is None else idx, t, layout=ttnn.ROW_MAJOR_LAYOUT,
                           memory_config=ttnn.DRAM_MEMORY_CONFIG)  # fmt: skip
        self._free(t)
        i16 = ttnn.to_layout(ttnn.reshape(y, (self.R, 32)), ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        self._free(y)
        img = ttnn.typecast(i16, ttnn.float32)
        self._free(i16)
        ttnn.copy(img, self.stream.r)
        self._free(img)

    def save(self, name):
        old = self.buf.get(name)
        if old is not None:
            self._free(old)
        self.buf[name] = self.rows()

    def fuse(self, name, chain=False):
        ttnn = self.ttnn
        tmp = []

        def k(t):
            tmp.append(t)
            return t

        h = self.buf[name]
        er = k(self.rows())
        e = k(ttnn.slice(er, [0, 0, 0, 0], [1, 1, self.B, 2048]))
        inv_e = k(ttnn.rsqrt(k(ttnn.add(k(ttnn.mean(k(ttnn.multiply(e, e)), dim=-1, keepdim=True)), self.eps))))
        E = k(ttnn.linear(k(ttnn.typecast(k(ttnn.multiply(e, inv_e)), ttnn.bfloat16)), self.we, dtype=ttnn.float32))
        inv = k(ttnn.rsqrt(k(ttnn.add(k(ttnn.mean(k(ttnn.multiply(h, h)), dim=-1, keepdim=True)), self.eps))))
        outs = []
        for b in range(4):
            hb = k(ttnn.slice(h, [0, 0, 0, 2048 * b], [1, 1, self.B, 2048 * (b + 1)]))
            y = k(ttnn.linear(k(ttnn.typecast(hb, ttnn.bfloat16)), self.wb[b], dtype=ttnn.float32))
            outs.append(k(ttnn.add(k(ttnn.multiply(y, inv)), E)))
        s = k(ttnn.concat(outs, dim=-1))
        self.write(s, self.isc_chain if chain else None)
        for t in tmp:
            self._free(t)

    # ---- traces (the ops must have run once: compiled)
    def capture(self, key, fn):
        ttnn = self.ttnn
        t = ttnn.begin_trace_capture(self.mesh, cq_id=0)
        self.capturing = True
        try:
            fn()
        finally:
            self.capturing = False
            ttnn.end_trace_capture(self.mesh, t, cq_id=0)
        self.tids[key] = t

    def replay(self, key):
        self.ttnn.execute_trace(self.mesh, self.tids[key], cq_id=0, blocking=False)

    def release(self):
        for t in self.tids.values():
            self.ttnn.release_trace(self.mesh, t)
        self.tids = {}
