# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""MTP-SP4 ablation (CPU only, b6-prefill-plan): first-draft acceptance a1 when the draft layer's PROMPT-slot KV is empty (what an SP4 prefill leaves without WP1-3).

Same CPU model, weights, dumps and head as ``mtp_acceptance.py`` (loop-faithful GSM8K dumps ``b6/gsm8k/dev/gsm_loop<i>_28_40.pt``: the model's own greedy answers, S = 345,
prompts 34-90 tokens).  Per batch two draft passes over ALL slots:
  ctrl : the normal causal mask (must reproduce the saved ``b6/acc/acc_dev_gsm_loop<i>.pt`` draft ids and a1 = 0.902 in the answer region)
  hid  : the SAME mask with the prompt KEYS hidden for every query at or after the first slot a decode round computes after SP4:
             mask[u, 0, i, j] = False  for  i >= plen[u]  and  j < plen[u]        (slot plen-1 is never computed: the first round has no draft, a forced reject)
         The selection of the QSA indexer sees the same mask, so the hidden slots are neither selected nor attended: exactly 'empty and masked'.
  z<P>  : DILUTION variants (what the device does with an SP4 hand-off: its decode QSA path attends every block < the lane length, empty ones included, ``qsa_stock.host_lanes``): the
          prompt slots j < plen[u] keep VISIBLE (plain causal mask) but their K, V and raw index keys are ZERO; P > plen[u] adds P - plen[u] more zero rows in front (a longer prompt: the
          draft sees min(P, ~2048) null rows).  ``z<P>r`` = the same with the REAL index keys of the prompt slots (zero K / V only).
The main-model ids come from the saved baseline file of the SAME dump.  Statistics (``stats``): a1 over the answer region of ``mtp_gsm8k_stats.py loop`` (``a_loop``, ``a_tf``), the
slots >= plen of it, and a1 by generated-token index g = i - plen.

    nice -n 19 taskset -c 8-15 python mtp_hide_prompt.py run --batches loop0,loop1,loop2 --threads 8 [--users 32]
    nice -n 19 taskset -c 8-15 python mtp_hide_prompt.py run --batches loop0,loop1,loop2 --variants z0,z704 --tag _z
    python mtp_hide_prompt.py stats --batches loop0,loop1,loop2 [--extra _z:z0,_z:z704]
"""

import argparse
import time
import types
from pathlib import Path

import mtp_acceptance as ma
import mtp_deep_stats as ds_
import torch

REPO = ma.REPO
PROG = ds_.OUT
DEV = PROG / "gsm8k" / "dev"
OUT = PROG / "acc"
FIRST, D = ds_.FIRST, ds_.D


def hide_mask(mask: torch.Tensor, plen: torch.Tensor) -> torch.Tensor:
    """bool [U,1,S,S] causal visibility -> the same with the prompt keys j < plen[u] hidden from every query i >= plen[u]."""
    S = mask.shape[-1]
    q, k, p = torch.arange(S).view(1, 1, -1, 1), torch.arange(S).view(1, 1, 1, -1), plen.view(-1, 1, 1, 1)
    return mask & ~((q >= p) & (k < p))


def null_forward(plen: torch.Tensor, total: int, zero_idx: bool = True):
    """A copy of ``tt.qsa.Qsa.forward`` (state = None) whose prompt slots j < plen[u] are ZERO rows (key, value, and with ``zero_idx`` the raw index key) that stay visible, plus
    ``total - plen[u]`` more zero rows in front (``total`` = 0: none).  Queries i < plen[u] see garbage and are never scored (a one-layer draft: a slot's K / V depend on its own input only).
    """
    import torch.nn.functional as F

    from models.demos.blackhole.qwen4_35b_a3b.reference import (
        apply_partial_rope,
        qsa_selected_token_mask,
        zero_centered_rms_norm,
    )
    from models.demos.blackhole.qwen4_35b_a3b.tt.qsa import QsaState

    def forward(self, hidden_states, position_embeddings, attention_mask, state=None):
        assert state is None
        w, d = self.weights, self.weights.dims
        B, S, _ = hidden_states.shape
        cos, sin = position_embeddings
        cur_cos, cur_sin = cos[:, -S:].unsqueeze(1), sin[:, -S:].unsqueeze(1)
        iq, raw = torch.split(
            F.linear(hidden_states, w.index_qk),
            (d.index_query_heads * d.index_head_dim, d.index_kv_heads * d.index_head_dim),
            dim=-1,
        )
        iq = iq.reshape(B, S, d.index_query_heads, d.index_head_dim)
        qg = F.linear(hidden_states, w.qg).view(B, S, d.query_heads, 2 * d.head_dim)
        query, gate = torch.chunk(qg, 2, dim=-1)
        gate = gate.reshape(B, S, d.query_width)
        query = zero_centered_rms_norm(query, w.q_norm, w.eps).transpose(1, 2)
        key = zero_centered_rms_norm(F.linear(hidden_states, w.k).view(B, S, d.kv_heads, d.head_dim), w.k_norm, w.eps)
        value = F.linear(hidden_states, w.v).view(B, S, d.kv_heads, d.head_dim).transpose(1, 2)
        query = apply_partial_rope(query, cur_cos, cur_sin)
        key = apply_partial_rope(key.transpose(1, 2), cur_cos, cur_sin)
        empty = torch.arange(S).view(1, S) < plen.view(-1, 1)  # [B,S] the prompt slots
        key, value = key.masked_fill(empty.view(B, 1, S, 1), 0), value.masked_fill(empty.view(B, 1, S, 1), 0)
        if zero_idx:
            raw = raw.masked_fill(empty.unsqueeze(-1), 0)
        extra = (total - plen).clamp(min=0)  # more zero rows per user
        N = int(extra.max())
        if N:  # zero columns in FRONT (the prompt comes first); user u sees the last extra[u] of them
            z = lambda t, dim: torch.cat([t.new_zeros(*t.shape[:dim], N, *t.shape[dim + 1 :]), t], dim)  # noqa: E731
            key, value, raw = z(key, 2), z(value, 2), z(raw, 1)
            cos = torch.cat([cos.new_ones(B, N, cos.shape[-1]), cos], 1)
            sin = torch.cat([sin.new_zeros(B, N, sin.shape[-1]), sin], 1)
            vis = (torch.arange(N).view(1, N) >= (N - extra).view(-1, 1)).view(B, 1, 1, N).expand(-1, 1, S, -1)
            attention_mask = torch.cat([vis, attention_mask], -1)
        selected = qsa_selected_token_mask(
            iq, raw, cos, sin, attention_mask, q_norm_weight=w.index_q_norm, k_norm_weight=w.index_k_norm,
            token_budget=d.token_budget, compress_ratio=d.compress_ratio, eps=w.eps,
        )  # fmt: skip
        combined = attention_mask & selected
        scores = torch.matmul(query, key.repeat_interleave(d.gqa, dim=1).transpose(2, 3)) * (d.head_dim**-0.5)
        scores = scores.masked_fill(~combined, torch.finfo(scores.dtype).min)
        prob = torch.softmax(scores, dim=-1, dtype=torch.float32).to(query.dtype)
        out = torch.matmul(prob, value.repeat_interleave(d.gqa, dim=1))
        out = out.transpose(1, 2).contiguous().reshape(B, S, d.query_width) * torch.sigmoid(gate)
        return F.linear(out, w.out), QsaState(raw, key, value), selected

    return forward


def variant_spec(name: str):
    """'z704' -> (704, True); 'z0r' -> (0, False)  (total null rows, zero index keys)."""
    return int(name[1:].rstrip("r")), not name.endswith("r")


def run(a):
    torch.set_num_threads(min(a.threads, 8))
    t0 = time.time()
    base = ma.Qwen4Checkpoint(ma.SNAPSHOT)
    src = ma.DeviceSource(base, dict(ma.DEVICE_DTYPES, mtp_fc="bfp8"))
    head = ma.QuantSource(base, {"lm_head": "bfp8"}).tensor(ma.LM_HEAD_NAME)
    mtp = ma.Mtp.load(src, ma.CFG, layers=(ma.DecoderLayer.load(src, ma.CFG, mtp=0),))
    print(f"loaded {time.time() - t0:.0f}s", flush=True)
    for batch in a.batches.split(","):
        d = torch.load(DEV / f"gsm_{batch}_28_40.pt")
        saved = torch.load(OUT / f"acc_dev_gsm_{batch}.pt")
        tokens = d["tokens"][: a.users]
        U, S = tokens.shape
        assert torch.equal(tokens, saved["tokens"][:U]), "the saved baseline is not of this dump"
        plen = torch.load(PROG / "gsm8k" / f"meta_{batch}.pt")[:U]
        R = d["R"].permute(2, 0, 1, 3).reshape(32, S, -1)[:U].contiguous()
        emb = base.tensor_rows(ma.EMBEDDING_NAME, tokens[:, 1:])
        pos = ma.text_rope(ma.CFG, batch=U, length=S - 1, dtype=emb.dtype)
        mask = ma.causal_mask(U, S - 1, 0)
        res = dict(tokens=tokens, plen=plen, main_ids=saved["main_ids"][:U])
        attn = mtp.layers[0].attention
        for name in a.variants.split(","):
            t1 = time.time()
            m = hide_mask(mask, plen) if name == "hid" else mask
            if name.startswith("z"):
                attn.forward = types.MethodType(null_forward(plen, *variant_spec(name)), attn)
            with torch.no_grad():
                _, mixed, _ = mtp.forward(
                    emb, R[:, : S - 1], hidden_norm="stream", position_embeddings=pos, attention_mask=m
                )
                ids, _, _ = ma.topk_chunks(mixed.reshape(-1, mixed.shape[-1]), head)
            attn.__dict__.pop("forward", None)
            res[f"{name}_ids"] = ids.view(U, S - 1, 5)
            print(f"[{batch}] {name} pass {time.time() - t1:.0f}s", flush=True)
        if "ctrl_ids" in res:
            same = (res["ctrl_ids"][..., 0] == saved["mtp_ids_stream"][:U, :, 0]).float().mean().item()
            print(f"[{batch}] ctrl top-1 equals the saved baseline draft in {same:.5f} of the slots", flush=True)
        torch.save(res, OUT / f"hide_prompt_{batch}{a.tag}.pt")
    print(f"done {time.time() - t0:.0f}s", flush=True)


def regions(tokens, plen, tk, S):
    """origin masks [U,P] over i = FIRST .. S - D - 1: ans = the answer region of ``mtp_gsm8k_stats.py loop``, post = its slots >= plen (computed after SP4), g = i - plen."""
    import mtp_gsm8k_stats as gs

    i = (FIRST + torch.arange(S - D - FIRST)).view(1, -1)
    stop = torch.tensor([gs.stop_index(tokens[u], int(plen[u]), tk, False) for u in range(tokens.shape[0])])
    ans = ((i >= plen.view(-1, 1) - 1) & (i + 1 < stop.view(-1, 1))).float()
    return i, ans, ans * (i >= plen.view(-1, 1)).float()


def hits(ids, main, tokens, S):
    i = torch.arange(FIRST, S - D)
    hit = (ids[:, i, 0] == main[:, i + 1, 0]).float()
    fed = (tokens[:, i + 1] == main[:, i, 0]).float()
    return hit, fed


def a_loop(hit, fed, m):
    return ds_.ratio_ci((fed * hit * m).sum(1), (fed * m).sum(1))


def stats(a):
    import mtp_gsm8k_stats as gs
    from tokenizers import Tokenizer

    tk = Tokenizer.from_file(str(next(Path.home().glob(gs.TOKENIZER_GLOB))))
    extras = [x.split(":") for x in a.extra.split(",") if x]  # [(tag, variant)]
    names = ("saved", "ctrl", "hid") + tuple(v for _, v in extras)
    rows = {nm: [] for nm in names}
    tok_all, plen_all, main_all = [], [], []
    for b in a.batches.split(","):
        r = torch.load(OUT / f"hide_prompt_{b}{a.tag}.pt")
        saved = torch.load(OUT / f"acc_dev_gsm_{b}.pt")
        S = r["tokens"].shape[1]
        i, ans, post = regions(r["tokens"], r["plen"], tk, S)
        U = r["tokens"].shape[0]
        ids_of = {"saved": saved["mtp_ids_stream"][:U], "ctrl": r["ctrl_ids"], "hid": r["hid_ids"]}
        for tag, v in extras:
            re_ = torch.load(OUT / f"hide_prompt_{b}{tag}.pt")
            assert torch.equal(re_["tokens"], r["tokens"]), "an extra run file is not of this dump"
            ids_of[v] = re_[f"{v}_ids"]
        for nm in names:
            rows[nm].append(hits(ids_of[nm], r["main_ids"], r["tokens"], S))
        tok_all.append((ans, post, i, r["plen"]))
        print(f"[{b}] a_loop answer region: saved {a_loop(*rows['saved'][-1], ans)['v']:.4f}  ctrl {a_loop(*rows['ctrl'][-1], ans)['v']:.4f}   "
              f"| slots >= plen: ctrl {a_loop(*rows['ctrl'][-1], post)['v']:.4f}  hid {a_loop(*rows['hid'][-1], post)['v']:.4f}  (n={int((rows['hid'][-1][1] * post).sum())})", flush=True)  # fmt: skip
    cat = lambda xs, k: torch.cat([x[k] for x in xs])  # noqa: E731
    ans, post = torch.cat([t[0] for t in tok_all]), torch.cat([t[1] for t in tok_all])
    g = torch.cat([t[2] - t[3].view(-1, 1) for t in tok_all])
    H = {nm: (cat(v, 0), cat(v, 1)) for nm, v in rows.items()}
    fmt = lambda c: f"{c['v']:.4f} [{c['ci'][0]:.4f}, {c['ci'][1]:.4f}] n={c['n']}"  # noqa: E731
    print("== pooled, a_loop (a_tf in the second line)")
    for lbl, m in (("answer region (baseline definition)", ans), ("slots >= plen of the answer region", post)):
        for nm in names:
            if nm not in ("saved", "ctrl") and m is ans:
                continue
            print(f"  {lbl:40s} {nm:5s} a_loop {fmt(a_loop(*H[nm], m))}")
            hit, fed = H[nm]
            print(f"  {'':40s} {'':5s} a_tf   {fmt(ds_.ratio_ci((hit * m).sum(1), m.sum(1)))}")
    print("== by generated-token index g = i - plen (slots >= plen, answer region), a_loop: ctrl / hid / loss")
    for lo, hi in ((0, 8), (8, 16), (16, 32), (32, 64), (64, 128), (128, 400)):
        m = post * ((g >= lo) & (g < hi)).float()
        c = a_loop(*H["ctrl"], m)
        cols = "  ".join(f"{nm} {a_loop(*H[nm], m)['v']:.4f}" for nm in names[2:])
        print(f"  g {lo:3d}-{hi:3d}: ctrl {c['v']:.4f}  {cols}  n={c['n']}")
    c, h = a_loop(*H["ctrl"], post), a_loop(*H["hid"], post)
    nu = ans.shape[0]
    for nm in names[3:]:
        z = a_loop(*H[nm], post)
        print(f"== {nm}: a1 {fmt(z)}  E loss {100 * (c['v'] - z['v']) / (1 + c['v']):.2f} %  -> {'>= 0.85: no device mask needed' if z['ci'][0] >= 0.85 else ('point >= 0.85, CI low < 0.85' if z['v'] >= 0.85 else '< 0.85: scope the device mask')}")  # fmt: skip
    print(f"== E(k=1) = 1 + a1: ctrl {1 + c['v']:.3f} hid {1 + h['v']:.3f} -> E loss {100 * (c['v'] - h['v']) / (1 + c['v']):.2f} %"
          f"; the forced-reject first round costs a1 = {c['v']:.2f} token per user of ~{float(post.sum()) / nu:.0f} origins = {100 * c['v'] / (float(post.sum()) / nu):.2f} % of the tokens")  # fmt: skip


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "stats"))
    ap.add_argument("--batches", default="loop0,loop1,loop2")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--users", type=int, default=32)
    ap.add_argument("--tag", default="")
    ap.add_argument(
        "--variants", default="ctrl,hid", help="run: ctrl, hid, z<P> / z<P>r (null-row dilution, see the header)"
    )
    ap.add_argument(
        "--extra", default="", help="stats: <tag>:<variant>,.. e.g. _z:z0,_z:z704 (variants of other run files)"
    )
    a = ap.parse_args()
    (run if a.cmd == "run" else stats)(a)
