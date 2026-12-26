# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""fp32 CPU reference of the checkpoint's drafter (DFly2.1), on top of hy_ref. How it works: ../SPECULATIVE.md.

  python dfly.py [--texts reason,code,agentic] [--variants]    proof on the goldens: agreement of each draft slot with the
                                                      target's argmax, for the documented wiring and for wrong ones

Anchor = the newest token of the text, position p; the target has not processed it yet. Rows 0..6 of the block sit at
positions p..p+6, row i proposes the token of position p+i+1.
"""
import argparse
import time

import numpy as np
import torch
import torch.nn.functional as F

import hy_ref
from hy_ref import apply_rope, rms, rope_tables

TARGET, MASK, N = (25, 29, 33, 37, 41), 120009, 7


class Hist:
    """What the drafter reads of the target: per draft layer the latents [T, 512] (normed), rotated keys [T, 64], and
    optionally the groups every position selected [T, 511] (-1 = none; own group implied). hidden: lm_head's input."""

    def __init__(self, lat, krot, hidden, sel=None):
        self.lat, self.krot, self.hidden, self.sel = lat, krot, hidden, sel


def hist_from_resid(ref, resid_in, hidden, T, sel=False):
    """Recompute the five sparse layers' latents (and selections) from the residuals at the layers' inputs."""
    c, lat, krot, sels = ref.c, [], [], []
    for l in TARGET:
        p = f"model.layers.{l}."
        _, h = ref.hc(resid_in(l), p + "hc_attn_layer.hc_pre.", "", lambda *_: None)
        h = rms(h, ref.w(p + "input_layernorm.weight"), c.eps)
        cos, sin = rope_tables(torch.arange(T), c.rope, c.theta_dsa)
        kva = F.linear(h, ref.w(p + "self_attn.kv_a_proj_with_mqa.weight"))
        lat.append(rms(kva[:, : c.kv_rank], ref.w(p + "self_attn.kv_a_layernorm.weight"), c.eps))
        krot.append(apply_rope(kva[:, c.kv_rank :], cos, sin))
        if sel:
            sq = hy_ref.Seq(np.zeros(T, np.int64))
            qr = rms(F.linear(h, ref.w(p + "self_attn.q_a_proj.weight")), ref.w(p + "self_attn.q_a_layernorm.weight"), c.eps)
            q, k, w = ref.index_groups(l, sq, h, qr, cos, sin, lambda *_: None)
            sc = torch.einsum("th,thg->tg", w, F.relu(torch.einsum("thd,gd->thg", q, k)))
            sc = sc.masked_fill(torch.arange(k.shape[0])[None] >= (torch.arange(T) // c.kpool)[:, None], float("-inf"))
            top, idx = sc.topk(min(c.i_topk // c.kpool - 1, k.shape[0]), -1)
            sels.append(torch.where(top != float("-inf"), idx, -1))
    return Hist(lat, krot, hidden, sels if sel else None)


class DFly:
    def __init__(self, ref):
        self.c, ck = ref.c, ref.ck
        self.p = {n[len("model.dfly_layers.") :]: ck.raw(n).float() for n in ck.where if ".dfly_layers." in n}
        self.emb, self.head = ck.raw("model.embed_tokens.weight"), ck.raw("lm_head.weight").float()

    def hidden(self, hist, toks, anchors, fuse=(0, 1, 2), causal=True, shift=0, idx=TARGET, start=None):
        """[A, 7, 3072] normed output rows. start [A]: where each anchor's text starts in toks and hist, if they hold several."""
        c, p, A = self.c, self.p, len(anchors)
        x = self.emb[MASK].float().expand(A, N, -1).clone()
        x[:, 0] = self.emb[toks[anchors]].float()
        f = torch.cat((rms(x[:, 0], p["mtp_fusion.enorm.weight"], c.eps),
                       rms(hist.hidden[anchors - 1], p["mtp_fusion.hnorm.weight"], c.eps)), -1)  # fmt: skip
        f = F.linear(f, p["mtp_fusion.eh_proj.weight"])
        for i in fuse:
            x[:, i] += p["mtp_fusion.gate" + ("", "1", "2")[i]] * f
        x = x.flatten(0, 1)
        start = torch.zeros_like(anchors) if start is None else start
        pos = (anchors[:, None] - start[:, None] + torch.arange(N) + shift).flatten()
        cos, sin = rope_tables(pos, c.rope, c.theta_dsa)
        Tm, dq, H = int(anchors.max()), c.nope + c.rope, 32
        past = (torch.arange(Tm)[None] < anchors[:, None]) & (torch.arange(Tm)[None] >= start[:, None])
        blk = torch.ones(N, N, dtype=torch.bool)
        blk = blk.tril() if causal else blk
        for j in range(5):
            q_ = f"{j}.self_attn."
            t = TARGET.index(idx[j])
            h = rms(x, p[f"{j}.input_layernorm.weight"], c.eps)
            q = F.linear(rms(F.linear(h, p[q_ + "q_a_proj.weight"]), p[q_ + "q_a_layernorm.weight"], c.eps), p[q_ + "q_b_proj.weight"])
            q = q.view(-1, H, dq)
            q = torch.cat((q[..., : c.nope], apply_rope(q[..., c.nope :], cos[:, None], sin[:, None])), -1).transpose(0, 1)
            kva = F.linear(h, p[q_ + "kv_a_proj_with_mqa.weight"])
            lat = rms(kva[:, : c.kv_rank], p[q_ + "kv_a_layernorm.weight"], c.eps)

            # the draft layer's own kv_b on the target's latents and on the block's; both are linear, so q goes to the latents
            w = p[q_ + "kv_b_proj.weight"].view(H, c.nope + c.vdim, -1)
            ql, wv = torch.bmm(q[..., : c.nope], w[:, : c.nope]), w[:, c.nope :].transpose(1, 2)
            score = lambda lat, krot: (ql @ lat.T + q[..., c.nope :] @ krot.T) * dq**-0.5
            lt = hist.lat[t][:Tm]
            m = past
            if hist.sel is not None:  # the target layer's selection at the last processed position, p - 1
                g = torch.zeros(A, Tm // c.kpool + 2, dtype=torch.bool)
                s = hist.sel[t][anchors - 1]
                g.scatter_(1, torch.where(s < 0, g.shape[1] - 1, s), True)
                g[:, -1] = False
                g[torch.arange(A), (anchors - 1) // c.kpool] = True
                m = past & g[:, torch.arange(Tm) // c.kpool]
            st = score(lt, hist.krot[t][:Tm]).view(H, A, N, Tm).masked_fill_(~m[None, :, None], float("-inf"))
            sb = score(lat, apply_rope(kva[:, c.kv_rank :], cos, sin)).view(H, A, N, A, N)
            sb = sb.diagonal(dim1=1, dim2=3).permute(0, 3, 1, 2).clone()  # rows of the same block only
            sb.masked_fill_(~blk, float("-inf"))
            sink = p[q_ + "learnable_sink_param"][:, None, None, None].expand(H, A, N, 1)
            a = torch.cat((st, sb, sink), -1).softmax(-1)
            o = (a[..., :Tm].flatten(1, 2) @ lt).view(H, A, N, -1) + a[..., Tm : Tm + N] @ lat.view(A, N, -1)
            o = torch.bmm(o.flatten(1, 2), wv).transpose(0, 1).reshape(A * N, -1) * torch.sigmoid(F.linear(h, p[q_ + "linear_gate.weight"]))
            x = x + rms(F.linear(o, p[q_ + "o_proj.weight"]), p[q_ + "post_proj_norm.weight"], c.eps)
            h = rms(x, p[f"{j}.post_attention_layernorm.weight"], c.eps)
            x = x + F.linear(F.silu(F.linear(h, p[f"{j}.mlp.gate_proj.weight"])) * F.linear(h, p[f"{j}.mlp.up_proj.weight"]), p[f"{j}.mlp.down_proj.weight"])
        return rms(x, p["final_norm.weight"], c.eps).view(A, N, -1)

    def draft(self, hist, toks, anchors, pick=None, correct=True, forced=None, **kw):
        """Proposals [A, 7] and the confidence head's probabilities [A, 7]. pick(logits [A, V], positions [A]) chooses the
        tokens of the given positions (default argmax). forced [A, 7]: previous tokens of slots 1.. given instead of drafted."""
        return self.chain(self.hidden(hist, toks, anchors, **kw), toks, anchors, pick, correct, forced)

    def chain(self, h, toks, anchors, pick=None, correct=True, forced=None, base=None):
        c, p = self.c, self.p
        base = F.linear(h, self.head) if base is None else base
        prev, out, conf = toks[anchors], [], []
        for i in range(N):
            lg = base[:, i].clone()
            z = torch.cat((rms(h[:, i], p["logit_correction.hidden_norm.weight"], c.eps),
                           rms(self.emb[prev].float(), p["logit_correction.embed_norm.weight"], c.eps)), -1)  # fmt: skip
            z = F.silu(F.linear(z, p["logit_correction.gate_proj.weight"])) * F.linear(z, p["logit_correction.up_proj.weight"])
            low = F.linear(z, p["logit_correction.down_proj.weight"]) * p["logit_correction.slot_scale"][i]
            if correct:
                lg += F.linear(low, p["logit_correction.out_proj.weight"])
            conf.append(torch.sigmoid(F.linear(torch.cat((h[:, i], low), -1), p["confidence_head.proj.weight"], p["confidence_head.proj.bias"]))[:, 0])
            prev = lg.argmax(-1) if pick is None else pick(lg, anchors + i + 1)
            out.append(prev)
            if forced is not None:
                prev = forced[:, i]
        return torch.stack(out, 1), torch.stack(conf, 1)


def proof(texts, variants, step):
    """Per slot: P(draft = target's argmax | the text followed the target's argmax and the draft up to there)."""
    from goldens import Golden

    ref = hy_ref.HyRef()
    d = DFly(ref)
    for t in texts:
        g = Golden(t)
        toks, T = torch.from_numpy(g.tokens), len(g.tokens)
        t0 = time.time()
        choice = torch.from_numpy(np.concatenate([g.logits()[i : i + 256].argmax(-1) for i in range(0, T, 256)]))  # [i] -> token i + 1
        hist = hist_from_resid(ref, g.resid_in, g.final_hidden(), T, sel=T > 2048)
        mm = torch.from_numpy(g.model_mask) if T <= 2048 else torch.ones(T, dtype=torch.bool)
        anchors = torch.arange(1, T - N - 1)
        anchors = anchors[mm[anchors + 1] & (anchors > (2100 if T > 2048 else 0))][::step]
        print(f"{t}: T {T}, {len(anchors)} anchors, text = argmax at {(toks[1:] == choice[:-1])[mm[1:]].float().mean():.3f} of the model's tokens", flush=True)
        tgt = choice[anchors[:, None] + torch.arange(N)]
        follow = tgt == toks[anchors[:, None] + torch.arange(1, N + 1)]
        cases = {"as documented": {}}
        if variants:
            cases |= {"no logit correction": dict(correct=False), "fusion on row 0 only": dict(fuse=(0,)),
                      "block not causal": dict(causal=False), "positions + 1": dict(shift=1),
                      "latents of layers reversed": dict(idx=TARGET[::-1])}  # fmt: skip
        if hist.sel is not None:
            cases = {"as documented": {}, "every position, no selection": "nosel"}
        for name, kw in cases.items():
            hh = hist
            if kw == "nosel":
                hh, kw = Hist(hist.lat, hist.krot, hist.hidden), {}
            dr, cf = [], []
            for a in anchors.split(64):
                x, y = d.draft(hh, toks, a, **kw)
                dr.append(x), cf.append(y)
            ok = torch.cat(dr) == tgt
            alive, line = torch.ones(len(anchors), dtype=torch.bool), []
            for i in range(N):
                line.append(f"{ok[alive, i].float().mean():.3f}/{int(alive.sum())}")
                alive = alive & ok[:, i] & follow[:, i]
            print(f"  {name:40s}", " ".join(line), f"confidence slot 0 {torch.cat(cf)[:, 0].mean():.3f}  {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--texts", default="reason,code,agentic")
    ap.add_argument("--variants", action="store_true")
    ap.add_argument("--step", type=int, default=3)
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.set_grad_enabled(False)
    proof(a.texts.split(","), a.variants, a.step)
