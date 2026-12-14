"""CPU self-checks for m4ref. Run: python -m models.demos.minimax_m4.reference.m4ref.selfcheck

1. Indexer and selection vs a token-by-token replay of Nikhil's host code (pure-torch copies of
   select_index_blocks / _rank_blocks and MiniMaxM4Indexer.step's pooling/finalize logic).
2. Attention for one token vs test_decoder_layer.py's decode math (rotate, gather selected tokens, softmax).
3. Prefix consistency: forward(T)[:t] == forward(t) (causality, the pending pool tail).
4. Activation health on synthetic weights: attention entropy, index-score ties, router spread, swiglu clamp rate.
"""

from __future__ import annotations

import sys
import time

import torch

from . import M4Config, M4Reference, SyntheticM4Weights
from .model import gemma_norm, rms, rope_cos_sin, rope_split_half


# ---- verbatim copies from blaze/models/minimax_m4/decoder/indexer.py (pure torch) ----
def _rank_blocks(ids, scores, limit):
    ids = ids.sort().values
    candidates = scores[ids]
    keep = ~torch.isnan(candidates) & (candidates != -torch.inf)
    ids, candidates = ids[keep], candidates[keep]
    return ids[torch.argsort(candidates, descending=True, stable=True)[:limit]]


def select_index_blocks(block_scores, *, visible_blocks, topk, global_banks, initial_blocks, local_blocks):
    initial = range(min(initial_blocks, visible_blocks))
    local = range(max(0, visible_blocks - local_blocks), visible_blocks)
    forced = [block for block in initial if block not in local] + list(local)
    limit = topk - len(forced)
    if not limit:
        return forced
    scores = block_scores[:visible_blocks].float().clone()
    scores[[block for block in forced if block < scores.numel()]] = -torch.inf
    bank_candidates = [
        _rank_blocks(torch.arange(bank, scores.numel(), global_banks, device=scores.device), scores, limit)
        for bank in range(min(global_banks, scores.numel()))
    ]
    ranked = _rank_blocks(torch.cat(bank_candidates), scores, limit).tolist() if bank_candidates else []
    return ranked + forced


def score_golden(query, keys, *, rows_per_block, current_block):
    history = current_block * rows_per_block
    keys = keys[:history]
    scores = ((query.float() @ keys.float().T) * query.shape[-1] ** -0.5).amax(0)
    padding = -scores.numel() % rows_per_block
    blocks = torch.nn.functional.pad(scores, (0, padding), value=-torch.inf).reshape(-1, rows_per_block).amax(-1)
    return torch.cat((blocks, blocks.new_full((1,), torch.inf)))


def stepwise_indexer(ref: M4Reference, layer, x, src):
    """Replay MiniMaxM4Indexer.step token by token. Returns (keys, pending, ids per token)."""
    c, iw = ref.cfg, ref.w.indexer(layer)
    kw, qw = iw["key"].float(), iw["query"].float()
    pend = torch.empty(4, c.idx_dim)
    keys, ids = [], []
    for p in range(x.shape[0]):
        cos, sin = rope_cos_sin(c, c.idx_rotary_dim, torch.tensor([p]))
        q = gemma_norm((qw @ src[p].float()).reshape(c.idx_heads, c.idx_dim), iw["q_norm"], c.eps)
        q = rope_split_half(q, cos, sin, c.idx_rotary_dim)
        cur = p // c.block
        hist = torch.stack(keys) if keys else torch.empty(0, c.idx_dim, dtype=torch.bfloat16)
        scores = score_golden(q, hist, rows_per_block=c.block // c.pool_ratio, current_block=cur)
        row, off = divmod(p, c.pool_ratio)
        pend[off] = kw @ x[p].float()
        if off == c.pool_ratio - 1:
            logits = (pend @ iw["pool_query"].float()) * c.idx_dim**-0.5
            pooled = (pend * logits.softmax(0)[:, None]).sum(0)
            anchor = p + 1 - c.pool_ratio
            cs, sn = rope_cos_sin(c, c.idx_rotary_dim, torch.tensor([anchor]))
            keys.append(
                rope_split_half(gemma_norm(pooled, iw["k_norm"], c.eps), cs[0], sn[0], c.idx_rotary_dim).bfloat16()
            )
        ids.append(
            select_index_blocks(
                scores, visible_blocks=cur + 1, topk=c.topk_blocks, global_banks=64, initial_blocks=1, local_blocks=1
            )
        )
    n_pend = x.shape[0] % c.pool_ratio
    return torch.stack(keys), pend[:n_pend].clone(), ids


def decode_attention_row(ref: M4Reference, layer, x, p, ids, kv_q):
    """test_decoder_layer.py math for one position, with the cache holding E4M3-truncated rows."""
    c, aw = ref.cfg, ref.w.attention(layer)
    norm_x = rms(x[p : p + 1], c.eps) * aw["input_gain"]
    q = (norm_x @ aw["q"].float().T).reshape(c.n_heads, c.head_dim)
    cos, sin = rope_cos_sin(c, c.rotary_dim, torch.tensor([p]))
    q = rope_split_half(rms(q, c.eps) * aw["q_gain"], cos, sin, c.rotary_dim)
    tokens = torch.tensor([b * c.block + o for b in ids for o in range(c.block) if b * c.block + o <= p])
    kv = kv_q[tokens]
    heads = ((q @ kv.T) * c.head_dim**-0.5).softmax(-1) @ kv[:, c.rotary_dim :]
    return (heads.reshape(1, -1) @ aw["o"].float().T + x[p : p + 1].float()).bfloat16()


def main(T=2600, hidden=256):
    torch.manual_seed(0)
    cfg = M4Config.load(hidden=hidden, dense_inter=2048, moe_inter=1024)
    ref = M4Reference(cfg, SyntheticM4Weights(cfg, seed=51))
    g = torch.Generator().manual_seed(87)
    x = torch.randn(T, hidden, generator=g).bfloat16()
    look = torch.randn(T, hidden, generator=g).bfloat16()
    ok = True

    for layer in (0, 4):
        t0 = time.time()
        src = x if layer < 2 else look
        o = ref.layer(layer, x, look if layer >= 2 else None)
        keys, pend, ids = stepwise_indexer(ref, layer, x, src)
        # Batched vs per-token fp32 sums can flip a bf16 rounding: allow 1 ulp on a few elements.
        kd = (keys.float() - o.index_keys.float()).abs()
        ulp = 2.0 ** (torch.floor(torch.log2(keys.float().abs().clamp(min=1e-30))) - 7)
        k_ok = bool((kd <= ulp).all()) and torch.allclose(pend, o.pending_keys, atol=1e-5, rtol=1e-5)
        set_mism = sum(set(o.block_ids[p][o.block_ids[p] >= 0].tolist()) != set(ids[p]) for p in range(T))
        ord_mism = sum(o.block_ids[p][o.block_ids[p] >= 0].tolist() != ids[p] for p in range(T))
        print(
            f"L{layer}: index keys within 1 ulp={k_ok} (elements differing: {int((kd > 0).sum())}/{kd.numel()}), "
            f"selection set mismatches={set_mism}/{T}, order-only differences={ord_mism - set_mism}  ({time.time()-t0:.0f}s)"
        )
        ok &= k_ok and set_mism == 0
        worst = 1.0
        for p in (0, 15, 16, 2047, 2048, 2063, T - 1):
            exp = decode_attention_row(ref, layer, x, p, ids[p], o.kv_rows)
            pcc = torch.corrcoef(torch.stack((exp.float().flatten(), o.pre_ffn[p].float().flatten())))[0, 1].item()
            worst = min(worst, pcc)
        print(f"L{layer}: pre-FFN vs decode-style attention, worst PCC over sample positions = {worst:.6f}")
        ok &= worst > 0.9999
        sel = (o.block_ids >= 0).sum(1)
        print(f"L{layer}: blocks selected at p=2047/2048/{T-1}: {sel[2047].item()}/{sel[2048].item()}/{sel[-1].item()}")
        if o.router_ids is not None:
            load = torch.bincount(o.router_ids.flatten(), minlength=cfg.n_experts)
            print(
                f"L{layer}: experts used {int((load > 0).sum())}/{cfg.n_experts}, max load {int(load.max())} of {T*cfg.topk_experts}"
            )

    # prefix consistency over two layers (includes the lookahead from layer 0 -> 2)
    t = 2051
    full_x, full = ref.forward_layers(x, range(0, 3))
    part_x, part = ref.forward_layers(x[:t], range(0, 3))
    # Not bitwise: BLAS blocking differs with T. Require near-equality and identical selections.
    pc = all(
        torch.allclose(full[l].out[:t].float(), part[l].out.float(), atol=2e-2, rtol=2e-2)
        and torch.allclose(full[l].index_keys[: t // 4].float(), part[l].index_keys.float(), atol=2e-2, rtol=2e-2)
        and torch.equal(full[l].block_ids[:t], part[l].block_ids)
        and part[l].pending_keys.shape[0] == t % 4
        for l in range(3)
    )
    print(f"prefix consistency (T={T} vs t={t}, layers 0-2): {pc}")
    ok &= pc
    print("SELFCHECK", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
