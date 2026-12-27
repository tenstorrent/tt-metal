# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Layer-streamed fp32 CPU reference of tencent/Hy4.1-flash (text only). Plain torch, never imports ttnn.

Same computation as HF's modeling_hy_v4_flash.py (PR 50903) with every weight upcast to fp32. Weights are read from
the safetensors by mmap: a layer's dense weights when the layer runs, experts one at a time and only when a token uses
them, engram rows by random access. Several token sequences go through the layers together, so the checkpoint is read
once per layer for all of them. See README.md for proof against HF, names and timings.
"""
import json
import math
import mmap
import os
import struct
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn.functional as F

SNAP = os.environ.get(
    "HY_SNAPSHOT",
    "/home/ttuser/bringup-hy41-opus56/hf/hub/models--tencent--Hy4.1-flash/snapshots/"
    "e08355106a4203e212bc512c809912a28d2509ff",
)
_DT = {"BF16": (np.int16, torch.bfloat16), "F32": (np.float32, torch.float32), "I32": (np.int32, torch.int32)}


class Checkpoint:
    """Zero-copy (mmap) tensors of the safetensors snapshot, by checkpoint name."""

    def __init__(self, snap=SNAP):
        self.snap = snap
        self.where = json.load(open(f"{snap}/model.safetensors.index.json"))["weight_map"]
        self.files = {}
        self.lock = threading.Lock()

    def _file(self, f):
        with self.lock:
            if f not in self.files:
                fd = os.open(f"{self.snap}/{f}", os.O_RDONLY)
                n = struct.unpack("<Q", os.pread(fd, 8, 0))[0]
                header = json.loads(os.pread(fd, n, 8))
                mm = mmap.mmap(fd, 0, access=mmap.ACCESS_COPY)
                self.files[f] = (fd, 8 + n, header, mm)
            return self.files[f]

    def has(self, name):
        return name in self.where

    def raw(self, name):
        fd, base, header, mm = self._file(self.where[name])
        h = header[name]
        npdt, tdt = _DT[h["dtype"]]
        a = np.frombuffer(mm, dtype=npdt, count=math.prod(h["shape"]), offset=base + h["data_offsets"][0])
        t = torch.from_numpy(a)
        return (t.view(tdt) if t.dtype != tdt else t).view(h["shape"])

    def rows(self, name, idx, threads=32):
        """Random rows of a 2-D bf16 tensor with pread (no readahead over the 32 GB engram tables)."""
        fd, base, header, _ = self._file(self.where[name])
        h = header[name]
        width = h["shape"][1] * 2
        start = base + h["data_offsets"][0]
        uniq, inv = np.unique(idx.reshape(-1).numpy(), return_inverse=True)
        assert uniq[0] >= 0 and uniq[-1] < h["shape"][0]
        out = bytearray(len(uniq) * width)
        view = memoryview(out)
        os.posix_fadvise(fd, start, h["data_offsets"][1] - h["data_offsets"][0], os.POSIX_FADV_RANDOM)

        def part(r):
            for i in r:
                os.preadv(fd, [view[i * width : (i + 1) * width]], start + int(uniq[i]) * width)

        n = len(uniq)
        with ThreadPoolExecutor(threads) as ex:
            list(ex.map(part, [range(s, min(n, s + 256)) for s in range(0, n, 256)]))
        t = torch.frombuffer(out, dtype=torch.bfloat16).view(n, h["shape"][1])
        return t[torch.from_numpy(inv)].view(*idx.shape, h["shape"][1])

    def unmap(self):
        """Drop the mapped pages from this process (they stay in the page cache). Tensors stay valid."""
        with self.lock:
            for _, _, _, mm in self.files.values():
                mm.madvise(mmap.MADV_DONTNEED)

    def prefetch(self, names, threads=4):
        """Pull tensors into the page cache in the background."""
        jobs = []
        for n in names:
            fd, base, header, _ = self._file(self.where[n])
            a, b = header[n]["data_offsets"]
            jobs += [(fd, base + o, min(1 << 24, b - o)) for o in range(a, b, 1 << 24)]

        def run():
            def rd(j):
                os.preadv(j[0], [bytearray(j[2])], j[1])

            with ThreadPoolExecutor(threads) as ex:
                list(ex.map(rd, jobs))

        t = threading.Thread(target=run, daemon=True)
        t.start()
        return t


class DictCheckpoint:
    """Same interface over a dict of tensors (tiny test models)."""

    def __init__(self, tensors):
        self.t = tensors

    def has(self, name):
        return name in self.t

    def raw(self, name):
        return self.t[name]

    def rows(self, name, idx):
        return self.t[name][idx]

    def unmap(self):
        pass

    def prefetch(self, names):
        return None


class Cfg:
    """The fields of the checkpoint's text_config that the text forward reads."""

    def __init__(self, tc):
        g = tc.get
        self.D = tc["hidden_size"]
        self.L = tc["num_hidden_layers"]
        self.vocab = tc["vocab_size"]
        self.eps = tc["rms_norm_eps"]
        self.S = tc["hc_mult"]
        self.hc_eps, self.hc_mag = tc["hc_eps"], tc["hc_magnitude"]
        self.dsa = [t in ("deepseek_sparse_attention", "indexed_attention") for t in tc["layer_types"]]
        self.dense = [t == "dense" for t in tc["mlp_layer_types"]]
        self.nope, self.rope, self.vdim = tc["qk_nope_head_dim"], tc["qk_rope_head_dim"], tc["v_head_dim"]
        self.kv_rank = tc["kv_lora_rank"]
        self.window = tc["sliding_window"]
        rp = tc["rope_parameters"]
        self.theta_dsa = float((rp.get("deepseek_sparse_attention") or rp.get("indexed_attention"))["rope_theta"])
        self.theta_swa = float(rp["sliding_attention"]["rope_theta"])
        self.i_heads, self.i_dim, self.i_topk = tc["index_n_heads"], tc["index_head_dim"], tc["index_topk"]
        self.kpool = g("compressed_indexer_compress_ratio", g("index_kpool", 4))
        self.E, self.k = tc["n_routed_experts"], tc["num_experts_per_tok"]
        self.route_scale, self.clamp = tc["routed_scaling_factor"], tc["swiglu_limit"]
        self.lat = g("routed_expert_hidden_size", g("moe_hidden_size"))
        assert tc["norm_topk_prob"] and tc.get("n_group", 1) == 1
        self.eng_layers = [i - 1 for i in (g("engram_layer_ids", g("ple_layer_ids")) or [])]
        self.eng_vocab = g("engram_layer_head_vocab_sizes", g("ple_layer_head_vocab_sizes"))
        self.eng_pad = g("engram_pad_id", g("ple_pad_id"))
        self.eng_seed = g("engram_seed", g("seed", 0))
        self.ngram = g("engram_max_ngram_size", g("ngram_size", 3))


def load_cfg(snap=SNAP):
    return Cfg(json.load(open(f"{snap}/config.json"))["text_config"])


def rms(x, w=None, eps=1e-5):
    y = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    return y if w is None else y * w


def rope_tables(pos, dim, theta):
    inv = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float) / dim))
    a = (pos[:, None].float() * inv).repeat_interleave(2, dim=-1)
    return a.cos(), a.sin()


def apply_rope(x, cos, sin):
    """Interleaved pairs (x0, x1) -> (x0 c - x1 s, x1 c + x0 s) over the last dim."""
    r = torch.stack((-x[..., 1::2], x[..., 0::2]), dim=-1).flatten(-2)
    return x * cos + r * sin


def fp8_round_trip(x):
    """Per-vector dynamic e4m3 round trip as HF does it: scale = max|x| / 448, nearest e4m3 value, scale back."""
    m = torch.finfo(torch.float8_e4m3fn).max
    scale = x.abs().amax(-1, keepdim=True).clamp(min=1e-12) / m
    q = (x / scale).clamp(-m, m).to(torch.float8_e4m3fn).to(x.dtype) * scale
    return x + (q - x)


def hash_multipliers(cfg, layer, vocab):
    """vocab = size of the *normalised* vocabulary, max(lookup_table) + 1 (92620 here), as HF's loading path does."""
    half = max(1, np.iinfo(np.int64).max // vocab // 2)
    gen = np.random.default_rng(cfg.eng_seed + 10007 * (layer + 1))
    d = gen.integers(0, half, size=cfg.ngram, dtype=np.int64)
    return torch.tensor((d * 2 + 1).tolist(), dtype=torch.int64)


def engram_rows(cfg, ids, layer, lookup, vocab=None):
    """[T] token ids -> [T, 16] row numbers in the layer's flat table (head offsets included)."""
    n = lookup.shape[0]
    grams = torch.stack(
        [ids] + [F.pad(ids, (o, 0), value=cfg.eng_pad)[: len(ids)] for o in range(1, cfg.ngram)], dim=-1
    )
    comp = torch.where(grams < n, lookup[grams.clamp_max(n - 1)], lookup[cfg.eng_pad]).long()
    mixed = comp * hash_multipliers(cfg, layer, vocab or int(lookup.max()) + 1)
    sizes = cfg.eng_vocab[str(layer + 1)]
    out, off = [], 0
    for order in range(2, cfg.ngram + 1):
        mix = mixed[:, 0]
        for o in range(1, order):
            mix = mix ^ mixed[:, o]
        for v in sizes[order - 2]:
            out.append(mix % v + off)
            off += v
    return torch.stack(out, -1)


class Seq:
    """One token sequence on its way through the layers. `cap(layer, name, tensor)` receives stage values."""

    def __init__(self, ids, cap=None, stages=()):
        self.ids = torch.as_tensor(np.asarray(ids)).long()
        self.T = len(self.ids)
        self.pos = torch.arange(self.T)
        self.cap, self.stages = cap, set(stages)
        self.x = None
        self.engram = {}
        self.sel_last = 0  # keep selected groups of the last n positions of every DSA layer
        self.selected = {}
        self.first, self.parent, self.att = 0, None, None  # share(): rows before `first` are those of `parent`


def share(seqs):
    """Sequences that begin with the same tokens: attention and experts of the common rows are computed once, in the first sequence that has
    them (a row depends only on the tokens up to it). Sets `first` and `parent` of each; returns (rows to compute, where each row finds its own)."""
    where, take, n = [], [], 0
    for i, sq in enumerate(seqs):
        for j in range(i):
            m = min(sq.T, seqs[j].T)
            d = (sq.ids[:m] != seqs[j].ids[:m]).nonzero()
            k = int(d[0]) if len(d) else m
            if k > sq.first:
                sq.first, sq.parent, up = k, seqs[j], j
        own = torch.arange(sum(x.T for x in seqs[:i]) + sq.first, sum(x.T for x in seqs[: i + 1]))
        where.append(torch.cat((where[up][: sq.first] if sq.first else own[:0], torch.arange(n, n + len(own)))))
        take.append(own)
        n += len(own)
    return torch.cat(take), torch.cat(where)


class HyRef:
    """`tf(checkpoint_name, tensor) -> tensor`: weight transform applied before use (quantisation studies).
    `experts(layer, "gate_up_proj" | "down_proj", e) -> [out, in]`: routed experts from elsewhere."""

    def __init__(self, ckpt=None, cfg=None, tf=None, fp8=True, eng_vocab=None, log=None, experts=None):
        self.ck = ckpt or Checkpoint()
        self.c = cfg or load_cfg()
        self.tf, self.fp8, self.eng_vocab, self.experts = tf, fp8, eng_vocab, experts
        self.log = log or (lambda *_: None)
        self.times = {}
        self.shared = None  # share(seqs), for passes without stage values

    def w(self, name):
        t = self.ck.raw(name)
        if self.tf is not None:
            t = self.tf(name, t)
        return t.float()

    def _tick(self, key, t0):
        self.times[key] = self.times.get(key, 0.0) + time.time() - t0

    # ---- parts -------------------------------------------------------------------------------------------------
    def hc(self, x, p, tag, cap):
        """x [T, S, D] -> post weights [T, S], collapsed [T, D]."""
        c = self.c
        flat = x.flatten(1)
        mix = F.linear(flat, self.w(p + "hc_fn")) * torch.rsqrt(flat.pow(2).mean(-1, keepdim=True) + c.eps)
        b, s = self.w(p + "hc_base"), self.w(p + "hc_scale")
        pre = torch.sigmoid(mix[:, : c.S] * s[0] + b[: c.S]) + c.hc_eps
        post = c.hc_mag * torch.sigmoid(mix[:, c.S :] * s[1] + b[c.S :]) + c.hc_eps
        out = torch.einsum("ts,tsd->td", pre, x)
        cap(tag + "_pre_w", pre), cap(tag + "_post_w", post), cap(tag + "_out", out)
        return post, out

    def engram(self, l, sq, cap):
        c, p = self.c, f"model.layers.{l}.engram_layer."
        t0 = time.time()
        rows = engram_rows(c, sq.ids, l, self.ck.raw(p + "lookup_table"), self.eng_vocab)
        e = self.ck.rows(p + "multi_head_embedding.embedding.weight", rows).float()
        self._tick("engram_io", t0)
        cap("engram_row_ids", rows), cap("engram_rows_raw", e)
        if self.fp8:
            e = fp8_round_trip(e)
        cap("engram_rows", e)
        # nn.RMSNorm without eps: finfo(fp32).eps
        eps = torch.finfo(torch.float32).eps
        nw = torch.stack([self.w(p + f"lookup_per_head_norms.{h}.weight") for h in range(rows.shape[1])])
        v = rms(e, nw, eps).flatten(1)
        cap("engram_vec", v)
        gates = []
        for i in range(c.S):
            key = F.linear(v, self.w(p + f"key_projs.{i}.weight"), self.w(p + f"key_projs.{i}.bias"))
            key = rms(key, self.w(p + f"norm_key.{i}.weight"), eps)
            query = rms(sq.x[:, i], self.w(p + f"norm_query.{i}.weight"), eps)
            g = (key * query).sum(-1) * c.D**-0.5
            gates.append(torch.sigmoid(g.abs().clamp_min(1e-6).sqrt() * g.sign()))
        gates = torch.stack(gates, 1)
        main = F.linear(v, self.w(p + "value_proj.weight"), self.w(p + "value_proj.bias"))
        main = self.w(p + "unified_pre_gamma") * rms(main, None, eps)
        scales = torch.stack([self.w(p + f"unified_per_hc_scales.{i}") for i in range(c.S)])
        add = (gates[..., None] + scales) * main[:, None]
        add = add.masked_fill((sq.ids == c.eng_pad)[:, None, None], 0.0)
        cap("engram_gates", gates), cap("engram_main", main), cap("engram_add", add)
        return add

    def index_groups(self, l, sq, h, q_resid, cos, sin, cap):
        """Index queries [T, 16, 128] (roped), pooled group keys [G, 128] (roped at the group's first token), and
        per-head score weights [T, 16]."""
        c, p = self.c, f"model.layers.{l}.self_attn.compressed_indexer."
        nope = c.i_dim - c.rope
        q = F.linear(q_resid, self.w(p + "query_projection.weight")).view(sq.T, c.i_heads, c.i_dim)
        q = torch.cat((q[..., :nope], apply_rope(q[..., nope:], cos[:, None], sin[:, None])), -1)
        tk = rms(F.linear(h, self.w(p + "token_key_projection.weight")), self.w(p + "token_key_norm.weight"), c.eps)
        G = -(-sq.T // c.kpool)  # an incomplete last group is pooled over zeros like HF; it is never a candidate
        g = F.pad(tk, (0, 0, 0, G * c.kpool - sq.T)).view(G, c.kpool, c.i_dim)
        gate = F.linear(g, self.w(p + "key_gate_projection.weight")) + self.w(p + "intra_group_ape")
        pooled = (F.linear(g, self.w(p + "key_value_projection.weight")) * gate.softmax(1)).sum(1)
        k = rms(pooled, self.w(p + "key_norm.weight"), c.eps)
        k = torch.cat((k[:, :nope], apply_rope(k[:, nope:], cos[:: c.kpool], sin[:: c.kpool])), -1)
        w = F.linear(h, self.w(p + "head_weight_projection.weight")) * (c.i_heads**-0.5) * (c.i_dim**-0.5)
        cap("index_q", q), cap("index_token_keys", tk), cap("index_group_keys", k), cap("index_head_w", w)
        return q, k, w

    @staticmethod
    def attend(q, k, v, sink, mask, scale):
        """q [H, B, d], k [H, K, d], v [H, K, dv], mask [B, K] True = attend. Sink: one extra logit with value 0."""
        s = torch.matmul(q, k.transpose(1, 2)).mul_(scale)
        s.masked_fill_(~mask, float("-inf"))
        m = torch.maximum(s.amax(-1, keepdim=True), sink[:, None, None])
        s = s.sub_(m).exp_()
        d = s.sum(-1, keepdim=True) + (sink[:, None, None] - m).exp()
        return torch.matmul(s.div_(d), v)

    def attention(self, l, sq, h, cap):
        c, p = self.c, f"model.layers.{l}.self_attn."
        T, dq = sq.T, c.nope + c.rope
        dsa = c.dsa[l]
        t0 = time.time()
        cos, sin = rope_tables(sq.pos, c.rope, c.theta_dsa if dsa else c.theta_swa)
        qa = F.linear(h, self.w(p + "q_a_proj.weight"))
        qr = rms(qa, self.w(p + "q_a_layernorm.weight"), c.eps)
        kva = F.linear(h, self.w(p + "kv_a_proj_with_mqa.weight"))
        lat = rms(kva[:, : c.kv_rank], self.w(p + "kv_a_layernorm.weight"), c.eps)
        krot = apply_rope(kva[:, c.kv_rank :], cos, sin)
        cap("q_a", qa), cap("q_a_norm", qr), cap("latent", lat), cap("k_rot_pre", kva[:, c.kv_rank :].clone())
        cap("k_rot", krot)
        wqb, wkvb = self.w(p + "q_b_proj.weight"), self.w(p + "kv_b_proj.weight")
        sink = self.w(p + "learnable_sink_param")
        H = sink.shape[0]

        def make_q(s, e):
            q = F.linear(qr[s:e], wqb).view(e - s, H, dq)
            q = torch.cat((q[..., : c.nope], apply_rope(q[..., c.nope :], cos[s:e, None], sin[s:e, None])), -1)
            return q.transpose(0, 1).contiguous()

        def make_kv(s, e):
            kv = F.linear(lat[s:e], wkvb).view(e - s, H, c.nope + c.vdim).transpose(0, 1)
            k = torch.empty(H, e - s, dq)
            k[..., : c.nope] = kv[..., : c.nope]
            k[..., c.nope :] = krot[s:e]
            return k, kv[..., c.nope :].contiguous()

        if sq.cap is not None and l in sq.stages:
            cap("q", make_q(0, T).transpose(0, 1))
        out = torch.empty(T, H, c.vdim)
        self._tick("attn_proj", t0)
        t0 = time.time()
        if dsa:
            self._dsa(l, sq, h, qr, cos, sin, make_q, make_kv, sink, dq, out, cap)
        else:
            W, B, C = c.window, 512, 16384
            for cs in range(0, T, C):
                ce, ks = min(T, cs + C), max(0, cs - W + 1)
                k, v = make_kv(ks, ce)
                for s in range(max(cs, sq.first), ce, B):
                    e, a = min(ce, s + B), max(0, s - W + 1)
                    d = torch.arange(s, e)[:, None] - torch.arange(a, e)[None]
                    m = (d >= 0) & (d < W)
                    r = self.attend(make_q(s, e), k[:, a - ks : e - ks], v[:, a - ks : e - ks], sink, m, dq**-0.5)
                    out[s:e] = r.transpose(0, 1)
        self._tick("attn_dsa" if dsa else "attn_swa", t0)
        t0 = time.time()
        cap("attn_heads", out)
        gate = torch.empty(T, H * c.vdim) if sq.cap is not None and l in sq.stages else None
        wg, wo = self.w(p + "linear_gate.weight"), self.w(p + "o_proj.weight")
        res = torch.empty(T, c.D)
        for s in range(sq.first, T, 4096):
            g = torch.sigmoid(F.linear(h[s : s + 4096], wg))
            if gate is not None:
                gate[s : s + 4096] = g
            res[s : s + 4096] = F.linear(out[s : s + 4096].flatten(1) * g, wo)
        if gate is not None:
            cap("attn_gate", gate.view(T, H, c.vdim))
        if sq.first:
            res[: sq.first] = sq.parent.att[: sq.first]
        sq.att = res if self.shared else None
        cap("o_proj", res)
        self._tick("attn_proj", t0)
        return res

    def _dsa(self, l, sq, h, qr, cos, sin, make_q, make_kv, sink, dq, out, cap):
        c, T, kp = self.c, sq.T, self.c.kpool
        iq, ik, iw = self.index_groups(l, sq, h, qr, cos, sin, cap)
        n_prior = c.i_topk // kp - 1
        k, v = make_kv(0, T)
        G = ik.shape[0]
        stage = sq.cap is not None and l in sq.stages
        all_scores = torch.empty(T, G) if stage else None
        all_sel = torch.full((T, n_prior), -1, dtype=torch.int32) if stage else None
        B = 512 if T <= c.i_topk else 128
        used = 0
        for s in range(sq.first, T, B):
            e = min(T, s + B)
            pos = torch.arange(s, e)
            own = pos // kp
            # Exactly tied scores (0 after the ReLU) are cut in topk's order, which depends on the row length: keep HF's
            # full row where that is cheap, only the block's prefix for very long texts.
            Gm = G if stage or T <= 40000 else int(own[-1]) + 1
            sc = F.relu(torch.matmul(iq[s:e].reshape(-1, c.i_dim), ik[:Gm].T).view(e - s, c.i_heads, Gm))
            sc = torch.matmul(iw[s:e, None], sc)[:, 0]
            if stage:
                all_scores[s:e] = sc
            sc = sc.masked_fill(torch.arange(Gm)[None] >= own[:, None], float("-inf"))
            top, idx = sc.topk(min(n_prior, Gm), -1)
            ok = top != float("-inf")
            sel = torch.zeros(e - s, Gm + 1, dtype=torch.bool)
            sel.scatter_(1, torch.where(ok, idx, Gm), True)
            sel = sel[:, :Gm]
            rec = torch.where(ok, idx, -1).int()
            if Gm > n_prior:
                cut = top[:, -1:]
                tied = ok[:, -1] & ((sc == cut).sum(-1) > (top == cut).sum(-1))
                self.times["dsa_tied_cuts"] = self.times.get("dsa_tied_cuts", 0) + int(tied.sum())
            if stage:
                all_sel[s:e, : idx.shape[1]] = rec
            if sq.sel_last and e > T - sq.sel_last:
                first = max(s, T - sq.sel_last)
                sq.selected.setdefault(l, []).append(rec[first - s :].clone())
            sel[torch.arange(e - s), own] = True
            q = make_q(s, e)
            groups = sel.any(0).nonzero()[:, 0]
            if len(groups) < 0.6 * (int(own[-1]) + 1):
                tok = (groups[:, None] * kp + torch.arange(kp)).flatten()
                m = sel[:, groups].repeat_interleave(kp, 1)
                keep = tok < e
                tok, m = tok[keep], m[:, keep]
                m &= tok[None] <= pos[:, None]
                r = self.attend(q, k[:, tok], v[:, tok], sink, m, dq**-0.5)
                used += (e - s) * len(tok)
            else:
                m = sel.repeat_interleave(kp, 1)[:, :e]
                m = m & (torch.arange(e)[None] <= pos[:, None])
                r = self.attend(q, k[:, :e], v[:, :e], sink, m, dq**-0.5)
                used += (e - s) * e
            out[s:e] = r.transpose(0, 1)
        self.times["dsa_qk_pairs"] = self.times.get("dsa_qk_pairs", 0) + used
        if stage:
            cap("index_scores", all_scores), cap("index_selected", all_sel)

    def mlp(self, h, p, limit=None):
        return F.linear(
            F.silu(F.linear(h, self.w(p + "gate_proj.weight"))) * F.linear(h, self.w(p + "up_proj.weight")),
            self.w(p + "down_proj.weight"),
        )

    def moe(self, l, h, cap):
        """h: tokens of all sequences concatenated [N, D]."""
        c, p = self.c, f"model.layers.{l}.mlp."
        t0 = time.time()
        logits = F.linear(h, self.w(p + "gate.weight"))
        score = logits.sigmoid()
        ids = torch.topk(score + self.w(p + "gate.e_score_correction_bias"), c.k, dim=-1)[1]
        wt = score.gather(1, ids)
        wt = wt / (wt.sum(-1, keepdim=True) + 1e-20) * c.route_scale
        cap("router_logits", logits), cap("top_ids", ids), cap("top_w", wt)
        x = F.linear(h, self.w(p + "routed_expert_down_proj.weight"))
        cap("moe_in", x)
        self._tick("moe_dense", t0)
        t0 = time.time()
        acc = torch.zeros_like(x)
        flat, order = ids.flatten().sort(stable=True)
        cnt = torch.bincount(flat, minlength=c.E).tolist()
        gu_name, dn_name = p + "experts.gate_up_proj", p + "experts.down_proj"
        gu, dn = self.ck.raw(gu_name), self.ck.raw(dn_name)
        o = 0
        for e, n in enumerate(cnt):
            if n == 0:
                continue
            slot = order[o : o + n]
            o += n
            tok = slot // c.k
            a, b = gu[e], dn[e]
            if self.experts is not None:
                a, b = self.experts(l, "gate_up_proj", e), self.experts(l, "down_proj", e)
            elif self.tf is not None:
                a, b = self.tf(gu_name, a), self.tf(dn_name, b)
            g, u = F.linear(x[tok], a.float()).chunk(2, -1)
            y = F.silu(g.clamp(max=c.clamp)) * u.clamp(-c.clamp, c.clamp)
            y = F.linear(y, b.float()) * wt.flatten()[slot][:, None]
            acc.index_add_(0, tok, y)
        self._tick("moe_experts", t0)
        t0 = time.time()
        cap("moe_sum", acc)
        r = F.linear(acc, self.w(p + "routed_expert_up_proj.weight"))
        sh = self.mlp(h, p + "shared_experts.")
        cap("moe_up", r), cap("shared_out", sh)
        out = rms(r + sh, self.w(p + "combine_output_norm.weight"), c.eps)
        self._tick("moe_dense", t0)
        return out

    # ---- layers ------------------------------------------------------------------------------------------------
    def _cap(self, sq, l):
        if sq.cap is None or l not in sq.stages:
            return lambda n, t: None
        return lambda n, t: sq.cap(l, n, t)

    def layer(self, l, seqs):
        c, p = self.c, f"model.layers.{l}."
        hs = []
        for sq in seqs:
            cap = self._cap(sq, l)
            if l in c.eng_layers:
                t0 = time.time()
                sq.x = sq.x + self.engram(l, sq, cap)
                self._tick("engram", t0)
            t0 = time.time()
            post, h = self.hc(sq.x, p + "hc_attn_layer.hc_pre.", "attn_hc", cap)
            h = rms(h, self.w(p + "input_layernorm.weight"), c.eps)
            cap("attn_in", h)
            self._tick("hc_norm", t0)
            o = self.attention(l, sq, h, cap)
            t0 = time.time()
            o = rms(o, self.w(p + "self_attn.post_proj_norm.weight"), c.eps)
            cap("attn_out", o)
            sq.x = sq.x + post[..., None] * o[:, None]
            cap("resid_mid", sq.x)
            post, h = self.hc(sq.x, p + "hc_mlp_layer.hc_pre.", "ffn_hc", cap)
            h = rms(h, self.w(p + "post_attention_layernorm.weight"), c.eps)
            cap("ffn_in", h)
            hs.append((post, h))
            self._tick("hc_norm", t0)
        lens = [sq.T for sq in seqs]

        def cap_all(n, t):
            for sq, part in zip(seqs, t.split(lens)):
                self._cap(sq, l)(n, part)

        hcat = torch.cat([h for _, h in hs]) if len(hs) > 1 else hs[0][1]
        if c.dense[l]:
            step = len(hcat) if len(hcat) <= 1 << 17 else 1 << 15  # 27648 hidden values a token: 29 GB at 266K tokens
            o = torch.cat([self.mlp(h, p + "mlp.") for h in hcat.split(step)])
            cap_all("mlp_out", o)
            o = rms(o, self.w(p + "mlp.post_fc2_norm.weight"), c.eps)
        else:
            o = self.moe(l, hcat[self.shared[0]], lambda *_: None)[self.shared[1]] if self.shared else self.moe(l, hcat, cap_all)
        cap_all("ffn_out", o)
        for sq, (post, _), part in zip(seqs, hs, o.split(lens)):
            sq.x = sq.x + post[..., None] * part[:, None]

    def embed(self, seqs):
        emb = self.ck.raw("model.embed_tokens.weight")
        for sq in seqs:
            sq.x = emb[sq.ids].float()[:, None].expand(-1, self.c.S, -1).contiguous()

    def final(self, sq):
        """Collapsed, normed hidden state [T, D] that lm_head reads."""
        c, p = self.c, "model.hc_head.hc_head_"
        flat = sq.x.flatten(1)
        mix = F.linear(flat, self.w(p + "fn")) * torch.rsqrt(flat.pow(2).mean(-1, keepdim=True) + c.eps)
        pre = torch.sigmoid(mix * self.w(p + "scale") + self.w(p + "base")) + c.hc_eps
        return rms(torch.einsum("ts,tsd->td", pre, sq.x), self.w("model.norm.weight"), c.eps)

    def logits(self, h):
        return F.linear(h, self.w("lm_head.weight"))

    def layer_names(self, l):
        if not isinstance(self.ck, Checkpoint):
            return []
        return [n for n in self.ck.where if n.startswith(f"model.layers.{l}.") and "multi_head_embedding" not in n]

    def run(self, seqs, layers=None, on_layer_in=None, on_layer_done=None, start=0):
        """Embed (unless start > 0) and run the layers. Returns final hidden states."""
        with torch.no_grad():
            if start == 0:
                self.embed(seqs)
            n = self.c.L if layers is None else layers
            ahead = self.ck.prefetch(self.layer_names(start))
            for l in range(start, n):
                if on_layer_in:
                    for sq in seqs:
                        on_layer_in(l, sq)
                t0 = time.time()
                if ahead is not None:
                    ahead.join()
                wait = time.time() - t0
                ahead = self.ck.prefetch(self.layer_names(l + 1)) if l + 1 < n else None
                self.layer(l, seqs)
                self.ck.unmap()
                self.log(f"layer {l:2d} {time.time() - t0:7.1f}s (io wait {wait:.1f}s)")
                if on_layer_done:
                    on_layer_done(l, seqs)
            return [self.final(sq) for sq in seqs]
