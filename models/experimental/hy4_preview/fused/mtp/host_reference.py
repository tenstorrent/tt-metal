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

``--formats device``: the HOST CONTROL of the device run: the same computation with the values the fused layer
computes with where a host model of the format exists (fused/model tests/test_control_rows.py): the block input,
the two norms' outputs, the attention's output and the layer's output rounded to BF16, the cache rows through the
pack that rounds to nearest (4 power-of-two scales a row, e4m3; BF16 RoPE part), the routed experts as ONE BFP4
term, the shared expert as two. Not modelled: the projections' BFP8 streams and fidelity, the index keys' BFP8,
the BF16 scores of the selection, the merge chain's rounding. With ``--compare <dir>`` it prints, per recording,
its drafts against the fp32 files of that directory: what the formats alone cost.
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
    # select: where a row may see more than index_topk entries: "indexer": the layer's own DSA indexer picks (the
    # reference); "newest": the newest index_topk entries (the device's range form: fused/layer_attn set_ranges)
    select = "indexer"
    # age_bins: None, or bin edges of an entry's age (positions behind the row): ``age_mass`` then collects, per row
    # that attends, the attention mass (mean over heads) on the entries of each bin, with its indexer's picks ("all"
    # allowed entries when it has none to make)
    age_bins = None
    # step_select: "own": a draft step's row selects with its own query (the reference); "fill": it reads the picks
    # the first pass's row at its anchor made (the device's chain "rows": a step's P2 is the fill's). Only where the
    # layer selects, and only in a subclass that knows its depth (DeviceFormats.depth_now).
    step_select = "own"
    _fill_picks = None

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
        in_step = getattr(self, "depth_now", 0) > 0
        kept = self._fill_picks if in_step and self.step_select == "fill" else None
        if kept is not None and all(int(v) in kept for v in visible):
            allowed = torch.stack([kept[int(v)] for v in visible])
        elif int(allowed.sum(1).max()) + E > topk and self.select == "newest":
            first = (visible - (topk - E)).clamp(min=0)  # (the row's own entry and its draft rows' are the newest)
            allowed = allowed & (torch.arange(P)[None, :] >= first[:, None])
        elif int(allowed.sum(1).max()) + E > topk:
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
            if not in_step and not E and self.step_select == "fill":
                if self._fill_picks is None:
                    self._fill_picks = {}
                for r, v in enumerate(visible):
                    self._fill_picks[int(v)] = allowed[r].clone()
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
        if self.age_bins is not None and not E:
            mass = probs[..., :P].mean(0)  # [R, P]
            age = (visible[:, None] - 1 - torch.arange(P)[None, :]).clamp(min=0)
            edges = list(self.age_bins) + [1 << 40]
            row = [
                ((mass * ((age >= lo) & (age < hi) & allowed)).sum(1), ((age >= lo) & (age < hi) & allowed).sum(1))
                for lo, hi in zip(edges[:-1], edges[1:])
            ]
            self.age_mass.append(
                (visible.clone(), torch.stack([m for m, _ in row], 1), torch.stack([n for _, n in row], 1))
            )
        out = torch.matmul(probs[..., :P], values)
        for i, v in enumerate(extra_values):
            out = out + probs[..., P + i : P + i + 1] * v
        out = out.transpose(0, 1).reshape(R, -1)
        return F.linear(out * attn.gate(a), attn.o_proj)


class DeviceFormats(SelMTP):
    """SelMTP with the device's value formats (the module's text)."""

    @staticmethod
    def bf16(v):
        return v.to(torch.bfloat16).float()

    def convert_experts(self, threads=16):
        from concurrent.futures import ThreadPoolExecutor

        from models.experimental.hy4_preview.fused.model.tests.test_control_rows import expert_value

        mlp = self.mlp
        I = mlp.cfg.intermediate_size

        def one(e):
            gu, dn = expert_value(mlp.gate_up_proj.data[e].float(), mlp.down_proj.data[e].float(), "b4")
            mlp.gate_up_proj.data[e], mlp.down_proj.data[e] = gu, dn

        with ThreadPoolExecutor(threads) as pool:
            list(pool.map(one, range(mlp.cfg.num_experts)))
        sh = mlp.shared
        gu, dn = expert_value(
            torch.cat((sh.gate_proj.data, sh.up_proj.data), dim=0).float(), sh.down_proj.data.float(), "b4+b4"
        )
        sh.gate_proj.data, sh.up_proj.data, sh.down_proj.data = gu[: gu.shape[0] // 2], gu[gu.shape[0] // 2 :], dn
        assert I * mlp.cfg.n_shared_experts == gu.shape[0] // 2

    # "table": the block input in the form proposed for the device (goal50/draft/CHANGES.md section 3): the embedding
    # half a BF16 table row T[t] = E enorm(emb[t]), the hidden half H' h (hnorm's weight folded into H, the sum BF16)
    # times the row's scalar r = rsqrt(mean(h^2) + eps), added in fp32 on the root
    input_form = "x"
    r_const = None
    r_steps = None
    depth_now = 0  # 0: the first pass; j: draft step j

    def fill(self, *args, **kw):
        self.depth_now = 0
        return super().fill(*args, **kw)

    # appendless: a draft step attends the cache's entries up to its ANCHOR only: not its own entry, not the entries
    # of the draft steps before it (the device form in which every row of a block runs the steps at once and no step
    # writes the cache: goal50/draft/CHANGES.md section 13)
    appendless = False

    def step(self, hidden, embeds, positions, cache, visible, extra=(), record=None):
        self.depth_now += 1
        if not self.appendless:
            return super().step(hidden, embeds, positions, cache, visible, extra, record)
        x = self.project(hidden, embeds, positions)
        a, q_resid, latent, cos, sin = self.latent(x, positions)
        return self.finish(x, self.attend(a, q_resid, cos, sin, cache.latent, visible, ()), record), latent

    def project(self, hidden, embeds, positions):
        if self.input_form == "x":
            return self.bf16(super().project(hidden, embeds, positions))
        from models.experimental.hy4_preview.reference.attention import rms_norm

        C, eps = hidden.shape[-1], self.cfg.norm_eps
        embeds = torch.where((positions == 0)[:, None], torch.zeros_like(embeds), embeds)
        table = self.bf16(F.linear(rms_norm(embeds.float(), self.enorm, eps), self.eh_proj[:, :C]))
        h = hidden.float()
        r = torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + eps)
        if self.input_form == "table-const":
            # ONE scalar for every row in place of the row's 1 / RMS (r_const: the mean over the recordings' rows):
            # the device then needs no per-row statistic, the scalar is folded into H'. r_steps: the scalars of the
            # draft steps (their hidden is the layer's own output, whose RMS is another), by step
            c = self.r_const if not self.depth_now or self.r_steps is None else self.r_steps[self.depth_now - 1]
            r = torch.full_like(r, c)
        return table + r * self.bf16(F.linear(h, self.eh_proj[:, C:] * self.hnorm))

    def latent(self, x, positions):
        from models.experimental.hy4_preview.fused.model.tests.test_control_rows import store
        from models.experimental.hy4_preview.reference.attention import rms_norm, rope_cos_sin

        a = self.bf16(rms_norm(x, self.input_layernorm, self.cfg.decoder.norm_eps))
        cos, sin = rope_cos_sin(positions, self.self_attn.cfg)
        q_resid, k_pass, k_rope = self.self_attn.latent(a, cos, sin)
        row = store(torch.cat([k_pass, k_rope], dim=-1).float(), "near")
        return a, q_resid, torch.cat([row, self.indexer.keys(a, cos, sin)], dim=-1), cos, sin

    def finish(self, x, attn_out, record=None):
        from models.experimental.hy4_preview.reference.attention import rms_norm

        a = x + self.bf16(attn_out)
        m_in = self.bf16(rms_norm(a, self.post_attention_layernorm, self.cfg.decoder.norm_eps))
        weights, indices = self.mlp.route(m_in)
        m = self.mlp.routed(m_in, self.mlp.dense_weights(weights, indices).to(m_in.dtype)) + self.mlp.shared(m_in)
        if record is not None:
            record.update(mlp_in=m_in, router_weights=weights, router_indices=indices)
        return self.bf16(rms_norm(a + self.bf16(m), self.final_layernorm, self.cfg.norm_eps))


def top_margin(out, head, chunk=256):
    """(greedy ids [R], top-1 margin [R]) of lm_head(out)."""
    ids, margins = [], []
    for lo in range(0, out.shape[0], chunk):
        top = F.linear(out[lo : lo + chunk].float(), head).topk(2, dim=-1)
        ids.append(top.indices[:, 0])
        margins.append(top.values[:, 0] - top.values[:, 1])
    return torch.cat(ids), torch.cat(margins)


def draft_from(mtp, embedding, lm_head, hidden, next_tokens, depth, anchors, start):
    """reference/mtp.py ``draft`` with the layer's cache starting at position ``start`` (the positions before it
    have no entry: a prompt that came from the prefill stack; start = the first position a decode pass ran)."""
    S = hidden.shape[0]
    out, cache = mtp.fill(hidden[start:], embedding[next_tokens[start:]].float(), positions=torch.arange(start, S))
    out = out[anchors - start]
    drafts, outputs, extra = [M.greedy(out, lm_head)], [out], []
    for j in range(1, depth):
        out, latent = mtp.step(out, embedding[drafts[-1]].float(), anchors + j, cache, anchors - start + 1, extra)
        extra.append(latent)
        drafts.append(M.greedy(out, lm_head))
        outputs.append(out)
    return torch.stack(drafts, dim=1), torch.stack(outputs)


def run(layer, emb, head, seq, depth=3, dtype=torch.bfloat16, cache_start=False, window=0):
    """seq: a recording (its file's path, or the dict). dtype: what the row tensors are kept as. cache_start: the
    layer's cache starts at the first decode position (prompt_len - 1) instead of 0."""
    if not isinstance(seq, dict):
        seq = torch.load(seq, weights_only=False)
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
        if cache_start:
            first = max(0, N - 1 - int(window))  # (``window`` prompt positions before it have entries too)
            drafts, step_out = draft_from(layer, emb, head, hidden, nxt, depth, anchors, first)
            out = torch.zeros_like(hidden)
            out[first:] = layer.fill(hidden[first:], emb[nxt[first:]].float(), positions=torch.arange(first, S))[0]
            rec = [{"router_indices": None}]
        else:
            drafts, step_out = M.draft(layer, emb, head, hidden, nxt, depth, anchors, rec)
            out = layer.fill(hidden, emb[nxt].float())[0]
        assert torch.equal(out[anchors], step_out[0])
        d1, margin1 = top_margin(out, head)
    assert torch.equal(d1[anchors], drafts[:, 0])
    return {
        "input_ids": ids,
        "prompt_len": N,
        "x": x.to(dtype),
        "out": out.to(dtype),
        "d1": d1,
        "margin1": margin1,
        "anchors": anchors,
        "drafts": drafts,
        "step_out": step_out.to(dtype),
        "accepted": M.accepted_lengths(drafts, ids, anchors),
        "router": rec[0]["router_indices"],  # [S, 8]: the layer's own router on the first pass
    }


def prompt_rows(layer, emb, seq, layers, count=0):
    """What the prefill stack's MTP level (tt/prefill_bridge.py PrefillBridge(mtp_levels=1)) writes for a prompt, on
    the host: ``seq``'s first ``count`` positions (0: all the recording has) through HF's model truncated to
    ``layers`` layers (BF16, the goldens' form; its final norm behind its last layer, as the stack's tail has it),
    then, per position q: the block's input from h_q and the embedding of the token at q + 1 (reference/mtp.py
    project), the layer's cache entry [576] (k_pass | k_rope) and its index key [128] (HF frame). The recording's
    own ``hidden`` is the 78-layer model's: used as it is when ``layers`` is 78."""
    if not isinstance(seq, dict):
        seq = torch.load(seq, weights_only=False)
    assert seq.get("rope_pairing") == rope_pairing() == "interleaved", (seq.get("rope_pairing"), rope_pairing())
    ids = seq["input_ids"]
    S = min(int(count) or ids.numel() - 1, ids.numel() - 1)
    if int(layers) == 78:
        hidden = seq["hidden"][:S].float()
    else:
        model = hf_harness.load_truncated_model(None, int(layers), torch.bfloat16)
        kept = []
        hook = model.norm.register_forward_hook(lambda m, a, o: kept.append(o[0].detach().clone()))
        with torch.no_grad():
            model(input_ids=ids[None, :S], use_cache=False)
        hook.remove()
        hidden = torch.cat(kept).float()
        assert hidden.shape[0] == S, (tuple(hidden.shape), S)
        del model
    with torch.no_grad():
        positions = torch.arange(S)
        x = layer.project(hidden, emb[ids[1 : S + 1]].float(), positions)
        a, _, latent, cos, sin = M.Hy4MTP.latent(layer, x, positions)
        keys = layer.indexer.keys(a, cos, sin)
    return {
        "input_ids": ids[: S + 1].clone(),
        "prompt_len": int(seq["prompt_len"]),
        "layers": int(layers),
        "hidden": hidden.to(torch.bfloat16),
        "x": x.to(torch.bfloat16),
        "rows": latent.float(),
        "index_keys": keys.float(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--prompt-rows",
        type=int,
        default=0,
        help="only the level's rows of a prompt: the trunk's depth (6 | 78); <out>/<name>_rows_L<depth>.pt",
    )
    ap.add_argument("--count", type=int, default=0, help="--prompt-rows: positions (0: all the recording has)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--formats", default="fp32", choices=("fp32", "device", "device-table", "device-table-const"))
    ap.add_argument("--compare", default=None, help="a directory of fp32 files: the drafts of this run against them")
    ap.add_argument(
        "--step-scalars",
        default=None,
        help="device-table-const: the constant scalars of draft steps 1, 2 (a,b), or 'auto': the mean 1 / RMS of the "
        "fp32 files' step outputs (--compare); default: the first pass's constant at every step",
    )
    ap.add_argument("--cache-start", action="store_true", help="the layer's cache starts at the first decode position")
    ap.add_argument(
        "--window", type=int, default=0, help="--cache-start: that many prompt positions before it have entries"
    )
    ap.add_argument("--appendless", action="store_true", help="draft steps attend the entries up to their anchor only")
    ap.add_argument(
        "--select",
        default="indexer",
        choices=("indexer", "newest"),
        help="above 2,048 entries: the layer's own indexer, or the newest 2,048 (the device's range form)",
    )
    ap.add_argument("--ages", action="store_true", help="the first pass's attention mass by the entries' age")
    ap.add_argument(
        "--step-select",
        default="own",
        choices=("own", "fill"),
        help="a draft step selects with its own query, or reads the first pass's picks at its anchor",
    )
    ap.add_argument(
        "--r-const",
        type=float,
        default=None,
        help="device-table-const: the first form's scalar (default: the mean over the recordings given)",
    )
    ap.add_argument("recordings", nargs="+", help="<name>=<seq.pt>")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    os.makedirs(args.out, exist_ok=True)
    t0 = time.perf_counter()
    layer = (SelMTP if args.formats == "fp32" else DeviceFormats).from_checkpoint()
    layer.select = args.select
    layer.step_select = args.step_select
    if args.formats != "fp32":
        layer.input_form = {"device": "x", "device-table": "table", "device-table-const": "table-const"}[args.formats]
        if layer.input_form == "table-const":
            rs = []
            for item in args.recordings:
                h = torch.load(item.split("=", 1)[1], weights_only=False)["hidden"].float()
                rs.append(torch.rsqrt(h.pow(2).mean(-1) + layer.cfg.norm_eps))
            rs = torch.cat(rs)
            layer.r_const = float(rs.mean()) if args.r_const is None else float(args.r_const)
            print(
                f"HY4_G50D control: 1 / RMS of the final normed hidden over {rs.numel()} rows: mean {float(rs.mean()):.5f}, "
                f"std {float(rs.std()):.5f}, min {float(rs.min()):.5f}, max {float(rs.max()):.5f}; the mean is used for every row",
                flush=True,
            )
            if args.step_scalars == "auto":
                outs = [
                    torch.load(os.path.join(args.compare, f"{item.split('=', 1)[0]}.pt"), weights_only=False)[
                        "step_out"
                    ]
                    for item in args.recordings
                ]
                rs = torch.cat([torch.rsqrt(o.float().pow(2).mean(-1) + layer.cfg.norm_eps) for o in outs], dim=1)
                layer.r_steps = [float(v) for v in rs.mean(1)[: args.depth - 1]]
            elif args.step_scalars:
                layer.r_steps = [float(v) for v in args.step_scalars.split(",")]
            if layer.r_steps is not None:
                print(f"HY4_G50D control: the draft steps' scalars {[round(v, 4) for v in layer.r_steps]}", flush=True)
        layer.appendless = bool(args.appendless)
        t1 = time.perf_counter()
        layer.convert_experts(args.threads)
        print(f"HY4_G50D control: the experts as BFP4 terms in {time.perf_counter() - t1:.0f} s", flush=True)
    emb, head = hf_harness.checkpoint_tensors(["model.embed_tokens.weight", "lm_head.weight"], None, None)
    if args.prompt_rows:
        for item in args.recordings:
            name, path = item.split("=", 1)
            t1 = time.perf_counter()
            res = prompt_rows(layer, emb, path, args.prompt_rows, args.count)
            torch.save(res, os.path.join(args.out, f"{name}_rows_L{args.prompt_rows}.pt"))
            r = res["rows"]
            print(
                f"HY4_G50D reference {name}: the MTP level's rows of {r.shape[0]} positions behind a {args.prompt_rows}-layer trunk "
                f"({time.perf_counter() - t1:.0f} s): 1 / RMS of the trunk's final normed hidden mean "
                f"{float(torch.rsqrt(res['hidden'].float().pow(2).mean(-1) + layer.cfg.norm_eps).mean()):.4f}; rows' RMS latent "
                f"{float(r[:, :512].pow(2).mean().sqrt()):.4f}, RoPE part {float(r[:, 512:].pow(2).mean().sqrt()):.4f}",
                flush=True,
            )
        return
    head = head.float()
    print(
        f"HY4_G50D reference: the layer, the embedding and the head loaded in {time.perf_counter() - t0:.0f} s",
        flush=True,
    )
    for item in args.recordings:
        name, path = item.split("=", 1)
        t1 = time.perf_counter()
        if args.ages:
            layer.age_bins, layer.age_mass = [0, 1, 16, 64, 256, 1024, 2048, 4096], []
        layer._fill_picks = None
        res = run(layer, emb, head, path, args.depth, cache_start=args.cache_start, window=args.window)
        if args.ages:
            N = int(res["prompt_len"])
            vis = torch.cat([v for v, _, _ in layer.age_mass])
            mass = torch.cat([m for _, m, _ in layer.age_mass])
            count = torch.cat([c for _, _, c in layer.age_mass])
            rows = vis >= N  # (rows at decode positions; the first pass and the fill both pass here)
            edges = layer.age_bins
            print(
                f"HY4_G50D control {name} [{args.formats}, select {args.select}] ATTENTION MASS BY AGE over {int(rows.sum())} row "
                f"passes at decode positions (mean over heads and rows; the sink takes the rest): "
                + ", ".join(
                    f"age {edges[i]}..{(edges[i + 1] - 1) if i + 1 < len(edges) else 'more'}: mass {float(mass[rows, i].mean()):.4f} "
                    f"on {float(count[rows, i].float().mean()):.0f} entries"
                    for i in range(len(edges))
                ),
                flush=True,
            )
            layer.age_bins = None
        torch.save(res, os.path.join(args.out, f"{name}.pt"))
        a = res["accepted"]
        print(
            f"HY4_G50D reference {name}: {res['x'].shape[0]} positions, {a.numel()} anchors, accepted >= 1, 2, 3 on "
            f"{[round(float((a >= j).float().mean()), 3) for j in (1, 2, 3)]} ({time.perf_counter() - t1:.0f} s)",
            flush=True,
        )
        if args.compare:
            ref = torch.load(os.path.join(args.compare, f"{name}.pt"), weights_only=False)
            N, S = ref["prompt_len"], ref["d1"].numel()
            same = res["d1"] == ref["d1"]
            wrong = (~same).nonzero().flatten()
            margin = ref["margin1"]
            bins = [(0, 0.5), (0.5, 2), (2, 5), (5, 1e9)]
            by = [
                (int(((margin >= lo) & (margin < hi) & same).sum()), int(((margin >= lo) & (margin < hi)).sum()))
                for lo, hi in bins
            ]
            eq = [
                int((res["drafts"][:, : j + 1] == ref["drafts"][:, : j + 1]).all(dim=1).sum())
                for j in range(args.depth)
            ]
            pccs = torch.nn.functional.cosine_similarity(
                res["out"].float() - res["out"].float().mean(-1, keepdim=True),
                ref["out"].float() - ref["out"].float().mean(-1, keepdim=True),
                dim=-1,
            )
            A = lambda acc: [round(float(acc.clamp(max=j).float().mean()), 3) for j in range(1, args.depth + 1)]
            # by the anchor's distance from the first decode position (the cache's age when it starts there)
            dist = res["anchors"] - (N - 1)
            bins = [(0, 16), (16, 64), (64, 1 << 30)]
            by_age = [
                (
                    f"{lo}..{min(hi, int(dist.max()) + 1) - 1}",
                    A(res["accepted"][(dist >= lo) & (dist < hi)]),
                    A(ref["accepted"][(dist >= lo) & (dist < hi)]),
                )
                for lo, hi in bins
                if bool(((dist >= lo) & (dist < hi)).any())
            ]
            print(
                f"HY4_G50D control {name} [{args.formats}{f', cache from the first decode position - {args.window}' if args.cache_start else ''}"
                f"{', steps attend up to their anchor only' if args.appendless else ''}]: A_1 / A_2 / A_3 by the anchor's distance "
                f"from the first decode position (this run, fp32 with the whole cache): {by_age}",
                flush=True,
            )
            print(
                f"HY4_G50D control {name} [{args.formats}] against fp32: draft 1 equal on {int(same.sum())} of {S} positions "
                f"({int(same[N - 1 :].sum())} of {S - N + 1} decode rows); by the fp32 top-1 margin (below 0.5, 0.5 to 2, 2 to 5, above 5) "
                f"{by}; the largest fp32 margin where they differ {float(margin[wrong].max()) if wrong.numel() else 0.0:.3f}; drafts "
                f"1 / 1-2 / 1-3 equal at {eq} of {ref['anchors'].numel()} anchors; A_1 / A_2 / A_3 {A(res['accepted'])} against fp32 "
                f"{A(ref['accepted'])}; the layer's output pcc min {float(pccs.min()):.5f} mean {float(pccs.mean()):.5f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
