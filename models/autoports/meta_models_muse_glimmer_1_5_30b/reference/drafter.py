# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""CPU fp32 reference of the DFlash-2 drafter Muse-Glimmer-1.5-30B-assistant (torch only). Semantics and sources: DRAFTER.md.

The anchor is the last token the target emitted, at position s; the target has not run it yet.

    context(feats)          feats [T, 5*6656]: outputs of target layers 1, 13, 25, 37, 49 at positions 0..T-1
                            -> per drafter layer k [8, T, 128] (normed, rotated), v [8, T, 128]
    block(anchors, starts, n, ctx)   n = 1 + K tokens: the anchor and K masks at positions s..s+K -> hidden [B, K, 6656]
    select(hidden, anchors) -> top-16 ids, unary logits, pair scores [B, K, 16 (predecessor), 16 (candidate)]
    walk(ids, scores)       -> the greedy draft [B, K]

``python drafter.py --text NAME --starts 700,1500`` writes the goldens of those blocks.
"""

import argparse
import glob
import json
from pathlib import Path

import model as ref
import torch
from safetensors import safe_open
from safetensors.torch import save_file

WORK = Path("/home/ttuser/bringup-muse-opus56/work/ref/draft")
MATMULS = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj")
MATMULS += (
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
    "attention_conv.kernel_projection",
    "mlp_conv.kernel_projection",
)
LAYERS, HEADS, KV, HD, WINDOW, GROUP, TOPK, MASK = 5, 32, 8, 128, 2048, 16, 16, 201818
TARGET_LAYERS = (1, 13, 25, 37, 49)
EPS = 1e-5


def path():
    return sorted(glob.glob(f"{ref.HF_HOME}/hub/models--meta-models--Muse-Glimmer-1.5-30B-assistant/snapshots/*"))[0]


def rmsn(x, w):
    return ref.rms(x, EPS) * w


def conv(x, delta, base):
    """x [B, n, 6656], delta [B, n, 2, 416], base [2, 6656]. out[t] = c0[t]*x[t] + c1[t]*x[t-1]; no x[-1] at t = 0."""
    c = base + delta.repeat_interleave(GROUP, -1)
    out = c[:, :, 0] * x
    out[:, 1:] += c[:, 1:, 1] * x[:, :-1]
    return out


class Drafter:
    def __init__(self, target, transform=None):
        """target: model.Weights. transform(name, W [out, in]) -> W for the matmul weights (quantization studies)."""
        f = safe_open(f"{path()}/model.safetensors", "pt")
        cfg = json.load(open(f"{path()}/config.json"))["dflash_config"]
        assert tuple(cfg["target_layer_ids"]) == TARGET_LAYERS and cfg["mask_token_id"] == MASK
        self.w = {n.removesuffix(".weight"): f.get_tensor(n).float() for n in f.keys()}
        self.head = target.lm_head()
        if transform is not None:
            names = [f"layers.{i}.{m}" for i in range(LAYERS) for m in MATMULS]
            for n in names + ["fc", "candidate_selector.hidden_projection"]:
                self.w[n] = transform(n, self.w[n])
            self.head = transform("lm_head", self.head)
        # raw table rows: the target's embedding WITHOUT its rms norm
        self.emb = target.get("model.language_model.embed_tokens.weight", torch.bfloat16)

    def context(self, feats, tap=None):
        c = rmsn(ref.matmul_t(feats, self.w["fc"]), self.w["hidden_norm"])
        cos, sin = ref.rope_tables(torch.arange(len(c)))
        out = []
        for i in range(LAYERS):
            a = f"layers.{i}.self_attn."
            k = ref.matmul_t(c, self.w[a + "k_proj"]).view(-1, KV, HD).transpose(0, 1)
            v = ref.matmul_t(c, self.w[a + "v_proj"]).view(-1, KV, HD).transpose(0, 1).contiguous()
            out.append((ref.apply_rope(rmsn(k, self.w[a + "k_norm"]), cos, sin).contiguous(), v))
        if tap is not None:
            tap["ctx"] = c
        return out

    def attend(self, q, k, v, ctx, starts):
        """q [B, n, 32, 128], k/v [B, n, 8, 128] of the block, rotated. Every query sees the context positions
        >= its own - 2047 and < s, and the whole block (both directions)."""
        B, n = q.shape[:2]
        r = HEADS // KV
        out = torch.empty(B, n, HEADS, HD)
        for b in range(B):
            s = int(starts[b])
            lo = max(0, s - WINDOW + 1)
            K = torch.cat((ctx[0][:, lo:s], k[b].transpose(0, 1)), 1)
            V = torch.cat((ctx[1][:, lo:s], v[b].transpose(0, 1)), 1)
            Q = q[b].transpose(0, 1).reshape(KV, r * n, HD)
            w = Q @ K.transpose(1, 2) * HD**-0.5
            qp = torch.arange(s, s + n).repeat(r)[:, None]
            w = w.masked_fill(torch.arange(lo, s + n)[None] <= qp - WINDOW, float("-inf"))
            out[b] = (w.softmax(-1) @ V).view(HEADS, n, HD).transpose(0, 1)
        return out

    def block(self, anchors, starts, n, ctx, tap=None):
        B = len(anchors)
        ids = torch.full((B, n), MASK)
        ids[:, 0] = anchors
        pos = (starts[:, None] + torch.arange(n)[None]).flatten()
        cos, sin = ref.rope_tables(pos)
        cos, sin = cos.view(B, n, 1, -1), sin.view(B, n, 1, -1)
        x = self.emb[ids].float()
        w = self.w

        def lin(h, name):
            return ref.matmul_t(h.reshape(B * n, -1), w[name]).view(B, n, -1)

        if tap is not None:
            tap.update(ids=ids.int(), embed=x)
        for i in range(LAYERS):
            L = f"layers.{i}."
            t = {} if tap is None else {"input": x}
            h = rmsn(x, w[L + "input_layernorm"])
            d = lin(h, L + "attention_conv.kernel_projection").view(B, n, 2, 2, -1)
            base = w[L + "attention_conv.base_kernel"]
            hc = conv(h, d[:, :, 0], base[0])
            q = rmsn(lin(hc, L + "self_attn.q_proj").view(B, n, HEADS, HD), w[L + "self_attn.q_norm"])
            k = rmsn(lin(hc, L + "self_attn.k_proj").view(B, n, KV, HD), w[L + "self_attn.k_norm"])
            v = lin(hc, L + "self_attn.v_proj").view(B, n, KV, HD)
            q, k = ref.apply_rope(q, cos, sin), ref.apply_rope(k, cos, sin)
            a = self.attend(q, k, v, ctx[i], starts).flatten(2)
            o = lin(a, L + "self_attn.o_proj")
            y = x + conv(o, d[:, :, 1], base[1])
            g = rmsn(y, w[L + "post_attention_layernorm"])
            e = lin(g, L + "mlp_conv.kernel_projection").view(B, n, 2, 2, -1)
            base = w[L + "mlp_conv.base_kernel"]
            gc = conv(g, e[:, :, 0], base[0])
            m = lin(
                torch.nn.functional.silu(lin(gc, L + "mlp.gate_proj")) * lin(gc, L + "mlp.up_proj"), L + "mlp.down_proj"
            )
            x = y + conv(m, e[:, :, 1], base[1])
            if tap is not None:
                t.update(attn_norm=h, attn_delta=d, attn_conv_in=hc, q=q, k=k, v=v, attn_out=a, attn_o=o, resid_mid=y)
                t.update(ffn_norm=g, ffn_delta=e, ffn_conv_in=gc, ffn_down=m, output=x)
                tap.update({f"layer{i}.{s}": z for s, z in t.items()})
        out = rmsn(x, w["norm"])[:, 1:]
        if tap is not None:
            tap["hidden"] = out
        return out

    def select(self, hidden, anchors, scaled=False, tap=None):
        """scaled: the target's logit transform 20*tanh(raw*0.196/20) on the unary logits; the drafter was not made for it
        (DRAFTER.md). None: both."""
        B, K, _ = hidden.shape
        raw, ids = ref.matmul_t(hidden.reshape(B * K, -1), self.head).topk(TOPK, -1)
        raw, ids = raw.view(B, K, TOPK), ids.view(B, K, TOPK)
        scores = {s: self.scores(hidden, anchors, ids, ref.softcap(raw) if s else raw) for s in (True, False)}
        if tap is not None:
            tap.update(cand_ids=ids.int(), cand_logits=raw, scores=scores[False])
        return ids, raw, scores[scaled] if scaled is not None else scores

    def scores(self, hidden, anchors, ids, unary):
        S = "candidate_selector."
        g = ref.matmul_t(hidden.flatten(0, 1), self.w[S + "hidden_projection"]).view(*hidden.shape[:2], -1)
        pred = torch.cat((anchors[:, None, None].expand(-1, 1, TOPK), ids[:, :-1]), 1)
        p = self.w[S + "predecessor_codebook"][pred] * g[:, :, None]
        return unary[:, :, None] + torch.einsum("blpr,blcr->blpc", p, self.w[S + "successor_codebook"][ids])


def walk(ids, scores):
    B, K, _ = ids.shape
    prev, out = torch.zeros(B, dtype=torch.long), torch.empty(B, K, dtype=torch.long)
    for i in range(K):
        prev = scores[torch.arange(B), i, prev].argmax(-1)
        out[:, i] = ids[torch.arange(B), i, prev]
    return out


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--text", default="agent_requests")
    p.add_argument("--starts", default="1370,2060")
    p.add_argument("--feats", default=str(WORK / "fp32"))
    a = p.parse_args()
    torch.set_num_threads(ref.THREADS)
    f = safe_open(f"{a.feats}/{a.text}.safetensors", "pt")
    feats, ids = f.get_tensor("feats").float(), f.get_tensor("ids").long()
    starts = torch.tensor([int(s) for s in a.starts.split(",")])
    tap = {"starts": starts.int(), "text_ids": ids.int(), "feats": feats}
    D = Drafter(ref.Weights())
    ctx = D.context(feats, tap)
    for i, (k, v) in enumerate(ctx):
        tap[f"layer{i}.ctx_k"], tap[f"layer{i}.ctx_v"] = k, v
    h = D.block(ids[starts], starts, 16, ctx, tap)
    c, _, s = D.select(h, ids[starts], tap=tap)
    tap["draft"] = walk(c, s).int()
    tap["actual"] = torch.stack([ids[x + 1 : x + 16] for x in starts]).int()
    out = WORK / "goldens"
    out.mkdir(parents=True, exist_ok=True)
    save_file({k: v.contiguous().clone() for k, v in tap.items()}, str(out / f"{a.text}.safetensors"))
    print(tap["draft"], tap["actual"], sep="\n")


if __name__ == "__main__":
    main()
