# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""reference/mtp.py on recorded sequences, fp32, host only: what the MTP layer on the device (layer_model.py) is fed
and compared with (MTP.md 4e step 3).

A recording (goal50/mtp/gen_rec.py) holds ``input_ids`` [S + 1], ``prompt_len`` and ``hidden`` [S, 6144], the
backbone's final normed hidden of every position. Per recording this writes <out>/<name>.pt:

    x        [S, 6144] BF16   the block's input of every position: eh_proj(cat(enorm(emb(x_{q+1})), hnorm(h_q)))
    out      [S, 6144] BF16   the layer's output of every position (the first pass over the whole sequence)
    d1       [S]              greedy(lm_head(out)): draft 1 after every position; margin1 [S]: its top-1 margin
    anchors  [A]              the positions N - 1 .. S - depth - 1
    drafts   [A, depth]       vLLM's proposal after each anchor (reference/mtp.py draft)
    step_out [depth, A, 6144] BF16   the outputs behind them (step_out[0] = out[anchors])
    accepted [A]              leading drafts equal to the recorded tokens

Above ``index_topk`` (2048) positions the layer's own DSA indexer selects each row's keys (``SelMTP``, as the
acceptance study replayed its long recording: reference/indexer.py's keys, queries and scores with the layer's
indexer weights, a draft row's entries competing with the cached ones).

    python -m models.experimental.hy4_preview.fused.mtp.host_reference --out <dir> C=<seq.pt> E=<seq.pt> ...
"""

from __future__ import annotations

import argparse
import os
import time

import torch
import torch.nn.functional as F

from models.experimental.hy4_preview.reference import hf_harness
from models.experimental.hy4_preview.reference import mtp as M
from models.experimental.hy4_preview.reference.attention import rope_pairing


class SelMTP(M.Hy4MTP):
    """reference/mtp.py's layer with its own indexer run where a row sees more than index_topk entries. The index key
    rides behind the latent in the cache row, so fill / step / draft are the base class's."""

    rows_per_chunk = 192

    def _check_length(self, length: int) -> None:
        return  # the selection is made here

    def latent(self, x, positions):
        a, q_resid, latent, cos, sin = super().latent(x, positions)
        return a, q_resid, torch.cat([latent, self.indexer.keys(a, cos, sin)], dim=-1), cos, sin

    def attend(self, a, q_resid, cos, sin, cache_latent, visible, extra=()):
        out = []
        for lo in range(0, a.shape[0], self.rows_per_chunk):
            s = slice(lo, lo + self.rows_per_chunk)
            out.append(self._attend(a[s], q_resid[s], cos[s], sin[s], cache_latent, visible[s], [e[s] for e in extra]))
        return torch.cat(out, dim=0)

    def _attend(self, a, q_resid, cos, sin, cache_latent, visible, extra):
        attn, c = self.self_attn, self.self_attn.cfg
        W = c.kv_lora_rank + c.qk_rope_head_dim
        R, P, E = a.shape[0], cache_latent.shape[0], len(extra)
        allowed = torch.arange(P)[None, :] < visible[:, None]
        extra_allowed = torch.ones(R, E, dtype=torch.bool)
        topk = self.cfg.decoder.index_topk
        if int(allowed.sum(1).max()) + E > topk:
            iq = self.indexer.queries(q_resid, cos, sin)  # [R, heads, 128]
            w = self.indexer.head_weights(a)  # [R, heads]
            scores = self.indexer.scores(iq, w, cache_latent[:, W:]).masked_fill(~allowed, float("-inf"))
            if E:
                ek = torch.stack([e[:, W:] for e in extra], dim=1).float()
                per_head = F.relu(torch.einsum("rhd,red->rhe", iq.float(), ek))
                scores = torch.cat([scores, torch.einsum("rh,rhe->re", w, per_head)], dim=-1)
            picks = scores.topk(min(topk, scores.shape[-1]), dim=-1).indices
            selected = torch.zeros_like(scores, dtype=torch.bool).scatter_(1, picks, True)
            allowed, extra_allowed = selected[:, :P] & allowed, selected[:, P:]
        q = attn.queries(q_resid, cos, sin)
        keys, values = attn.keys_values(*cache_latent[:, :W].split([c.kv_lora_rank, c.qk_rope_head_dim], dim=-1))
        logits = torch.matmul(q, keys.transpose(-1, -2)) * c.scaling
        low = torch.finfo(logits.dtype).min
        parts, extra_values = [logits.masked_fill(~allowed[None], low)], []
        for i, latent in enumerate(extra):
            k, v = attn.keys_values(*latent[:, :W].split([c.kv_lora_rank, c.qk_rope_head_dim], dim=-1))
            e = (q * k).sum(-1, keepdim=True) * c.scaling
            parts.append(e.masked_fill(~extra_allowed[None, :, i : i + 1], low))
            extra_values.append(v)
        parts.append(attn.learnable_sink_param.to(logits.dtype).reshape(-1, 1, 1).expand(-1, R, -1))
        combined = torch.cat(parts, dim=-1)
        probs = F.softmax(combined - combined.max(dim=-1, keepdim=True).values, dim=-1)
        out = torch.matmul(probs[..., :P], values)
        for i, v in enumerate(extra_values):
            out = out + probs[..., P + i : P + i + 1] * v
        out = out.transpose(0, 1).reshape(R, -1)
        return F.linear(out * attn.gate(a), attn.o_proj)


def top_margin(out, head, chunk=256):
    """(greedy ids [R], top-1 margin [R]) of lm_head(out)."""
    ids, margins = [], []
    for lo in range(0, out.shape[0], chunk):
        top = F.linear(out[lo : lo + chunk].float(), head).topk(2, dim=-1)
        ids.append(top.indices[:, 0])
        margins.append(top.values[:, 0] - top.values[:, 1])
    return torch.cat(ids), torch.cat(margins)


def run(layer, emb, head, path, depth=3):
    seq = torch.load(path, weights_only=False)
    assert seq.get("rope_pairing") == rope_pairing() == "interleaved", (seq.get("rope_pairing"), rope_pairing())
    ids, N = seq["input_ids"], seq["prompt_len"]
    hidden = seq["hidden"].float()
    S = hidden.shape[0]
    assert ids.numel() == S + 1
    nxt = ids[1 : S + 1]
    with torch.no_grad():
        x = layer.project(hidden, emb[nxt].float(), torch.arange(S))
        anchors = torch.arange(N - 1, S - depth)
        rec = []
        drafts, step_out = M.draft(layer, emb, head, hidden, nxt, depth, anchors, rec)
        out = layer.fill(hidden, emb[nxt].float())[0]
        assert torch.equal(out[anchors], step_out[0])
        d1, margin1 = top_margin(out, head)
    assert torch.equal(d1[anchors], drafts[:, 0])
    return {
        "input_ids": ids,
        "prompt_len": N,
        "x": x.bfloat16(),
        "out": out.bfloat16(),
        "d1": d1,
        "margin1": margin1,
        "anchors": anchors,
        "drafts": drafts,
        "step_out": step_out.bfloat16(),
        "accepted": M.accepted_lengths(drafts, ids, anchors),
        "router": rec[0]["router_indices"],  # [S, 8]: the layer's own router on the first pass
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("recordings", nargs="+", help="<name>=<seq.pt>")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    os.makedirs(args.out, exist_ok=True)
    t0 = time.perf_counter()
    layer = SelMTP.from_checkpoint()
    emb, head = hf_harness.checkpoint_tensors(["model.embed_tokens.weight", "lm_head.weight"], None, None)
    head = head.float()
    print(f"HY4_G50D reference: the layer, the embedding and the head loaded in {time.perf_counter() - t0:.0f} s", flush=True)
    for item in args.recordings:
        name, path = item.split("=", 1)
        t1 = time.perf_counter()
        res = run(layer, emb, head, path, args.depth)
        torch.save(res, os.path.join(args.out, f"{name}.pt"))
        a = res["accepted"]
        print(
            f"HY4_G50D reference {name}: {res['x'].shape[0]} positions, {a.numel()} anchors, accepted >= 1, 2, 3 on "
            f"{[round(float((a >= j).float().mean()), 3) for j in (1, 2, 3)]} ({time.perf_counter() - t1:.0f} s)",
            flush=True,
        )


if __name__ == "__main__":
    main()
