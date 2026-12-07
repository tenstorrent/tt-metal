"""Layer-streamed fp32 functional re-implementation of transformers 5.26.0 `qwen4_moe` (text model).

Every op mirrors modeling_qwen4_moe.py (same op order, fp32 everywhere); the gated-delta-rule kernels are HF's own
torch fallbacks imported from transformers (fla / causal_conv1d are not installed, so HF itself runs them too).
Validated against the unmodified HF Qwen4MoeForCausalLM by validate_hf.py.

Processing is layer-major: `run_layer` pushes a block of new tokens (a prefill chunk, or one decode token) through
one layer, reading and updating that layer's state (the HF cache content), so a whole text goes through layer L
before layer L+1 is loaded. Attention is chunked over queries.
"""

import json
import math

import torch
import torch.nn.functional as F

# HF's own torch implementations of the gated delta rule (pure functions).
from transformers.models.qwen4_moe import modeling_qwen4_moe as hfm  # noqa: E402

from .common import CKPT

torch_chunk_gated_delta_rule = hfm.torch_chunk_gated_delta_rule
torch_recurrent_gated_delta_rule = hfm.torch_recurrent_gated_delta_rule


class Cfg:
    def __init__(self, path=CKPT, num_layers=None):
        c = json.load(open(f"{path}/config.json"))["text_config"]
        self.raw = c
        self.H = c["hidden_size"]
        self.hc = c["hc_count"]
        self.eps = c["rms_norm_eps"]
        self.vocab = c["vocab_size"]
        self.num_layers = num_layers or c["num_hidden_layers"]
        self.layer_types = c["layer_types"][: self.num_layers]
        self.ple_layers = [i - 1 for i in c.get("ple_layer_ids", [])]  # config ids are one-indexed
        self.eos = c["eos_token_id"][0] if isinstance(c["eos_token_id"], list) else c["eos_token_id"]
        self.n_heads, self.n_kv, self.head_dim = c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
        rp = c["rope_parameters"]
        self.rope_theta = rp["rope_theta"]
        self.rot_dim = int(self.head_dim * rp.get("partial_rotary_factor", 1.0))
        self.idx_heads, self.idx_dim = c["indexer_n_heads"], c["indexer_head_dim"]
        self.idx_budget, self.idx_group = c["indexer_budget"], c["indexer_compress_ratio"]
        self.lk_heads, self.lv_heads = c["linear_num_key_heads"], c["linear_num_value_heads"]
        self.lk_dim, self.lv_dim = c["linear_key_head_dim"], c["linear_value_head_dim"]
        self.conv_k = c["linear_conv_kernel_dim"]
        self.top_k, self.n_experts = c["num_experts_per_tok"], c["num_experts"]
        self.norm_topk = c.get("norm_topk_prob", True)
        self.ngram_size, self.heads_per_ngram = c["ngram_size"], c["heads_per_ngram"]
        self.ple_conv_k = c["ple_conv_kernel_size"]
        self.ple_dilation = c["ngram_size"]
        self.output_gate = c.get("output_gate_type") or c["hidden_act"]
        assert self.output_gate == "sigmoid" and c["hidden_act"] == "silu"


# ----------------------------------------------------------------------------------------------------------------
# basic ops (each mirrors the HF module named in the comment)


def rms1p(x, w, eps, group=None):
    """Qwen4MoeTextRMSNorm: x * rsqrt(mean(x^2)+eps) * (1 + w), optionally per group of `group` channels."""
    x = x.float()
    if group is not None:
        x = x.reshape(*x.shape[:-1], -1, group)
    out = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    if group is not None:
        out = out.flatten(-2)
    return out * (1.0 + w.float())


def gated_residual(cfg, r, W, pre, rec=None, inject=True):
    """Qwen4MoeTextGatedResidual. r: [S, hc*H] -> x [S, H], c [S, hc]."""
    n = rms1p(r, W[pre + "hc_norm.weight"], cfg.eps, group=cfg.H)
    m = F.silu(F.linear(n, W[pre + "input_mix_weight_down.weight"]) / cfg.hc)
    m = torch.sigmoid(F.linear(m, W[pre + "input_mix_weight_up.weight"]))
    m4 = m.unflatten(-1, (cfg.hc, cfg.H))
    x = (m4 * n.unflatten(-1, (cfg.hc, cfg.H))).mean(dim=-2)
    c = 2 * torch.sigmoid(F.linear(n, W[pre + "block_inject_weight.weight"]) / cfg.hc) if inject else None
    if rec is not None:
        rec["n"], rec["mix"], rec["x"] = n, m, x
        if inject:
            rec["c"] = c
    return x, c


def inject(cfg, r, y, c):
    return r + (y.unsqueeze(-2) * c.unsqueeze(-1)).flatten(-2)


def rope_cos_sin(cfg, positions):
    inv_freq = 1.0 / (cfg.rope_theta ** (torch.arange(0, cfg.rot_dim, 2, dtype=torch.float) / cfg.rot_dim))
    freqs = positions[:, None].float() * inv_freq
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos(), emb.sin()


def rotate_half(x):
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(x, cos, sin):
    """x [S, heads, d] with cos/sin [S, rot]: rotates the first `rot` dims (partial RoPE)."""
    cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
    rd = cos.shape[-1]
    xr, xp = x[..., :rd], x[..., rd:]
    return torch.cat([xr * cos + rotate_half(xr) * sin, xp], dim=-1)


# ----------------------------------------------------------------------------------------------------------------
# Gated DeltaNet (Qwen4MoeTextGatedDeltaNet)


def gdn(cfg, x, W, st, rec=None):
    """x [S, H]; st: {'conv': [C, 4] last conv inputs (HF keeps kernel_size=4), 'rec': [Hv, dk, dv]} (updated)."""
    S = x.shape[0]
    p = "linear_attn."
    qkv = F.linear(x, W[p + "in_proj_qkv.weight"])  # [S, C]
    z = F.linear(x, W[p + "in_proj_z.weight"]).reshape(S, -1, cfg.lv_dim)
    b = F.linear(x, W[p + "in_proj_b.weight"])
    a = F.linear(x, W[p + "in_proj_a.weight"])
    C = qkv.shape[1]
    w = W[p + "conv1d.weight"]  # [C, 1, k]
    k = w.shape[-1]
    hist = st.get("conv")
    if hist is None:
        hist = qkv.new_zeros(C, k)
    if rec is not None:
        rec["conv_state_before"] = hist.clone()
    full = torch.cat([hist, qkv.t()], dim=1)  # [C, k + S]
    conv = F.conv1d(full.unsqueeze(0), w, padding=0, groups=C)[0, :, -S:]  # out[t] uses inputs t-3..t
    conv = F.silu(conv).t()  # [S, C]
    st["conv"] = full[:, -k:].clone()
    kd, vd = cfg.lk_heads * cfg.lk_dim, cfg.lv_heads * cfg.lv_dim
    q, kk, v = torch.split(conv, [kd, kd, vd], dim=-1)
    q = q.reshape(1, S, -1, cfg.lk_dim)
    kk = kk.reshape(1, S, -1, cfg.lk_dim)
    v = v.reshape(1, S, -1, cfg.lv_dim)
    beta = b.sigmoid().unsqueeze(0)
    g = (-W[p + "A_log"].float().exp() * F.softplus(a.float() + W[p + "dt_bias"])).unsqueeze(0)
    r0 = st.get("rec")
    if rec is not None:
        rec["rec_before"] = r0.clone() if r0 is not None else torch.zeros(cfg.lv_heads, cfg.lk_dim, cfg.lv_dim)
        rec["qkv_conv"], rec["z"], rec["g"], rec["beta"] = conv, z.reshape(S, -1), g[0], beta[0]
    if r0 is not None and S == 1:  # HF decode path
        core, r1 = torch_recurrent_gated_delta_rule(
            q, kk, v, g=g, beta=beta, initial_state=r0[None], output_final_state=True, use_qk_l2norm_in_kernel=True
        )
    else:  # HF prefill / chunked-prefill path
        core, r1 = torch_chunk_gated_delta_rule(
            q,
            kk,
            v,
            g=g,
            beta=beta,
            initial_state=None if r0 is None else r0[None],
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
        )
    st["rec"] = r1[0]
    core = core.reshape(-1, cfg.lv_dim)
    zz = z.reshape(-1, cfg.lv_dim)
    # Qwen4MoeTextRMSNormGated: weight (not 1+w) * normalized * sigmoid(z)
    hs = core.float()
    hs = hs * torch.rsqrt(hs.pow(2).mean(-1, keepdim=True) + cfg.eps)
    hs = W[p + "norm.weight"] * hs
    hs = hs * torch.sigmoid(zz.float())
    out = F.linear(hs.reshape(S, -1), W[p + "out_proj.weight"])
    if rec is not None:
        rec["rec_after"] = st["rec"].clone()
        rec["conv_state_after"] = st["conv"].clone()
        rec["core_out"] = core.reshape(S, -1)
        rec["y"] = out
    return out


# ----------------------------------------------------------------------------------------------------------------
# QSA attention with indexer (Qwen4MoeTextAttention + Qwen4MoeTextQSAIndexer)


def qsa(cfg, x, W, st, pos0, rec=None, q_chunk=256, score_rows=None):
    """x [S, H] at positions pos0..pos0+S-1. st: {'k','v': [kvh, T, d] (post norm+rope), 'ckeys': [G, di]
    (compressed indexer keys of complete groups, normed + roped at group start), 'tail': [r, di] raw indexer keys of
    the incomplete group}. score_rows: query rows (local) whose indexer scores are recorded."""
    S = x.shape[0]
    p = "self_attn."
    hd, nh, nkv = cfg.head_dim, cfg.n_heads, cfg.n_kv
    positions = torch.arange(pos0, pos0 + S)
    cos, sin = rope_cos_sin(cfg, positions)

    qg = F.linear(x, W[p + "q_proj.weight"]).view(S, nh, 2 * hd)
    q, gate = qg[..., :hd], qg[..., hd:]
    gate = gate.reshape(S, -1)
    q = rms1p(q, W[p + "q_norm.weight"], cfg.eps)
    k = rms1p(F.linear(x, W[p + "k_proj.weight"]).view(S, nkv, hd), W[p + "k_norm.weight"], cfg.eps)
    v = F.linear(x, W[p + "v_proj.weight"]).view(S, nkv, hd)
    q = apply_rope(q, cos, sin)
    k = apply_rope(k, cos, sin)
    K = k.transpose(0, 1) if st.get("k") is None else torch.cat([st["k"], k.transpose(0, 1)], dim=1)
    V = v.transpose(0, 1) if st.get("v") is None else torch.cat([st["v"], v.transpose(0, 1)], dim=1)
    st["k"], st["v"] = K, V
    T = K.shape[1]
    assert T == pos0 + S

    # ---- indexer
    di, gs = cfg.idx_dim, cfg.idx_group
    pi = p + "indexer."
    iqk = F.linear(x, W[pi + "index_qk_proj.weight"])
    iq = rms1p(iqk[:, : cfg.idx_heads * di].reshape(S, cfg.idx_heads, di), W[pi + "q_layernorm.weight"], cfg.eps)
    iq = apply_rope(iq, cos, sin)
    ik = iqk[:, cfg.idx_heads * di :]  # raw key [S, di]
    tail = st.get("tail")
    raw = ik if tail is None else torch.cat([tail, ik], dim=0)
    start = pos0 - (0 if tail is None else tail.shape[0])
    assert start % gs == 0
    ncomplete = raw.shape[0] // gs
    new_ck = raw.new_zeros(0, di)
    if ncomplete:
        grp = raw[: ncomplete * gs].reshape(ncomplete, gs, di)
        mean = grp.float().mean(dim=1)
        kc = rms1p(mean, W[pi + "k_layernorm.weight"], cfg.eps)
        gpos = torch.arange(ncomplete) * gs + start
        gcos, gsin = rope_cos_sin(cfg, gpos)
        new_ck = apply_rope(kc.unsqueeze(1), gcos, gsin).squeeze(1)
    st["tail"] = raw[ncomplete * gs :].clone()
    ck = new_ck if st.get("ckeys") is None else torch.cat([st["ckeys"], new_ck], dim=0)
    st["ckeys"] = ck
    G = ck.shape[0]
    group_budget = cfg.idx_budget // gs

    # ---- attention, chunked over queries
    Kr = K.repeat_interleave(nh // nkv, dim=0)  # repeat_kv: head h uses kv head h // (nh/nkv)
    Vr = V.repeat_interleave(nh // nkv, dim=0)
    scale = hd**-0.5
    min_val = torch.finfo(torch.float32).min
    out = torch.empty(S, nh, hd)
    sel_rec = [] if rec is not None else None
    score_rec = {}
    ntok = cfg.idx_budget + gs - 1
    for qs in range(0, S, q_chunk):
        qe = min(S, qs + q_chunk)
        cnt = torch.arange(pos0 + qs, pos0 + qe) + 1  # tokens visible to each query (incl. itself)
        tmax = pos0 + qe
        cg = cnt // gs  # complete groups visible
        allowed = torch.zeros(qe - qs, tmax, dtype=torch.bool)
        if int(cg.max()) > group_budget:
            sc = torch.relu(torch.einsum("qhd,gd->qhg", iq[qs:qe].float(), ck.float())).sum(1) / math.sqrt(di)
            gidx = torch.arange(G)
            sc = sc.masked_fill(gidx[None, :] >= cg[:, None], float("-inf"))
            for r in score_rows or []:
                if qs <= r < qe:
                    score_rec[r] = sc[r - qs].clone()
            kk_ = min(group_budget, G)
            top_v, top_i = sc.topk(kk_, dim=-1)
            top_i = top_i.masked_fill(top_v == float("-inf"), -1)
            gsel = torch.zeros(qe - qs, G + 1, dtype=torch.bool)
            gsel.scatter_(1, torch.where(top_i < 0, G, top_i), True)
            gsel = gsel[:, :G]
            tok_sel = gsel.repeat_interleave(gs, dim=1)  # [q, G*gs]
            allowed[:, : G * gs] = tok_sel[:, :tmax]
        else:  # every complete group is selected
            ar = torch.arange(tmax)
            allowed = ar[None, :] < (cg * gs)[:, None]
            for r in score_rows or []:
                if qs <= r < qe:
                    sc = torch.relu(torch.einsum("hd,gd->hg", iq[r].float(), ck.float())).sum(0) / math.sqrt(di)
                    score_rec[r] = sc.masked_fill(torch.arange(G) >= cg[r - qs], float("-inf"))
        # tail: tokens of the incomplete group up to and including the query
        ar = torch.arange(tmax)
        tail_m = (ar[None, :] >= (cg * gs)[:, None]) & (ar[None, :] < cnt[:, None])
        allowed = allowed | tail_m
        if sel_rec is not None:
            for i in range(qe - qs):
                ids = torch.nonzero(allowed[i]).flatten().to(torch.int32)
                pad = torch.full((ntok - ids.numel(),), -1, dtype=torch.int32)
                sel_rec.append(torch.cat([ids, pad]))
        maskadd = torch.where(allowed, 0.0, min_val)
        qh = q[qs:qe].transpose(0, 1)  # [nh, q, hd]
        att = torch.matmul(qh, Kr[:, :tmax].transpose(1, 2)) * scale + maskadd
        att = F.softmax(att, dim=-1, dtype=torch.float32)
        out[qs:qe] = torch.matmul(att, Vr[:, :tmax]).transpose(0, 1)
    attn = out.reshape(S, -1)
    o = F.linear(attn * torch.sigmoid(gate), W[p + "o_proj.weight"])
    if rec is not None:
        rec.update(
            q=q.reshape(S, -1),
            gate=gate,
            k_new=k,
            v_new=v,
            idx_q=iq,
            idx_k_raw=ik,
            attn_out=attn,
            selected=torch.stack(sel_rec),
            n_selected=(torch.stack(sel_rec) >= 0).sum(-1),
            idx_ckeys_new=new_ck,
            y=o,
        )
        if score_rows:
            rec["idx_scores_rows"] = torch.tensor(sorted(score_rec), dtype=torch.int64)
            rec["idx_scores"] = torch.stack([score_rec[r] for r in sorted(score_rec)]) if score_rec else None
    return o


# ----------------------------------------------------------------------------------------------------------------
# MoE (Qwen4MoeTextSparseMoeBlock)


def moe(cfg, x, W, rec=None):
    p = "mlp."
    S = x.shape[0]
    se = p + "shared_expert."
    shared = F.linear(
        F.silu(F.linear(x, W[se + "gate_proj.weight"])) * F.linear(x, W[se + "up_proj.weight"]),
        W[se + "down_proj.weight"],
    )
    logits = F.linear(x, W[p + "gate.weight"])
    probs = F.softmax(logits, dtype=torch.float, dim=-1)
    top_v, top_i = torch.topk(probs, cfg.top_k, dim=-1)
    if cfg.norm_topk:
        top_v = top_v / top_v.sum(dim=-1, keepdim=True)
    routed = torch.zeros_like(x)
    gu, dn = W[p + "experts.gate_up_proj"], W[p + "experts.down_proj"]
    for e in torch.unique(top_i).tolist():
        pos, tok = torch.where((top_i == e).t())  # (k slot, token) like HF's expert_mask[e]
        h = F.linear(x[tok], gu[e])
        g_, u_ = h.chunk(2, dim=-1)
        h = F.linear(F.silu(g_) * u_, dn[e]) * top_v[tok, pos, None]
        routed.index_add_(0, tok, h)
    sg = torch.sigmoid(F.linear(x, W[p + "shared_expert_gate.weight"]))
    out = routed + sg * shared
    if rec is not None:
        rec.update(
            router_logits=logits, topk_ids=top_i, topk_w=top_v, routed=routed, shared=sg * shared, shared_gate=sg, y=out
        )
    return out


# ----------------------------------------------------------------------------------------------------------------
# PLE (Qwen4MoeTextNGramEmbedding + Qwen4MoeTextPLELayer)


_MASK64 = (1 << 64) - 1


def ple_hash_params(cfg, ple_layer_index=0, seed=1234):
    """Recompute HF's multipliers / per-head prime vocab sizes (checked against the checkpoint buffers)."""
    mul = hfm._build_layer_multipliers(cfg.vocab, cfg.ngram_size, ple_layer_index, seed)
    heads = (cfg.ngram_size - 1) * cfg.heads_per_ngram
    sizes, offs, tot = [], [], 0
    for h in range(heads):
        s = hfm._find_nth_prime_after(cfg.raw["ngram_vocab_size_base"] - 1, ple_layer_index * heads + h + 1)
        sizes.append(s)
        offs.append(tot)
        tot += s
    return mul, torch.tensor(sizes), torch.tensor(offs)


def shift_right_ignore_eos(tok, shift, eos):
    """HF _shift_right_ignore_eos for a 1-D history (no packed sequences)."""
    if shift == 0:
        return tok
    L = tok.shape[0]
    positions = torch.arange(L)
    eos_pos = torch.where(tok == eos, positions, -1)
    prev_incl = torch.cummax(eos_pos, dim=0).values
    prev = torch.cat([eos_pos.new_full((1,), -1), prev_incl[:-1]])
    pos_in_seg = positions - (prev + 1)
    src = positions - shift
    shifted = tok[src.clamp_min(0)]
    valid = (pos_in_seg >= shift) & (src >= 0)
    return torch.where(valid, shifted, torch.full_like(tok, eos))


def ngram_ids(cfg, ids, ctx, W):
    """ids [S] new tokens, ctx [ngram_size-1] previous ids (eos-initialized) -> [S, heads] table rows."""
    mul = W["ple.ple_embedding.layer_multipliers"]
    sizes = W["ple.ple_embedding.ngram_heads_vocab_sizes"]
    offs = W["ple.ple_embedding.ngram_heads_offsets"]
    hist = torch.cat([ctx, ids]).long()
    sh = [shift_right_ignore_eos(hist, s, cfg.eos) for s in range(cfg.ngram_size)]
    blocks = []
    for n in range(2, cfg.ngram_size + 1):
        a, b = (n - 2) * cfg.heads_per_ngram, (n - 1) * cfg.heads_per_ngram
        mixed = sh[0] * mul[0]
        for j in range(1, n):
            mixed = torch.bitwise_xor(mixed, sh[j] * mul[j])
        blocks.append(torch.remainder(mixed.unsqueeze(-1), sizes[a:b].view(1, -1)) + offs[a:b].view(1, -1))
    return torch.cat(blocks, dim=-1)[-ids.shape[0] :]


def ple(cfg, stream, ids, W, table, st, rec=None):
    """Returns the PLE output [S, hc*H] that is added to the stream entering the layer."""
    p = "ple."
    S = stream.shape[0]
    ctx = st.get("ctx")
    if ctx is None:
        ctx = torch.full((cfg.ngram_size - 1,), cfg.eos, dtype=torch.long)
    rows = ngram_ids(cfg, ids, ctx, W)
    st["ctx"] = torch.cat([ctx, ids.long()])[-(cfg.ngram_size - 1) :].clone()
    emb = table.lookup(rows).flatten(-2)  # [S, heads*dim]
    key = rms1p(F.linear(emb, W[p + "key_proj.weight"]), W[p + "norm_key.weight"], cfg.eps, group=cfg.H)
    key = key.unflatten(-1, (cfg.hc, cfg.H))
    val = F.linear(emb, W[p + "value_proj.weight"])
    qn = rms1p(stream, W[p + "norm_query.weight"], cfg.eps, group=cfg.H).unflatten(-1, (cfg.hc, cfg.H))
    gate = (key * qn).sum(dim=-1, keepdim=True) / math.sqrt(cfg.H)
    gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
    gv = torch.sigmoid(gate) * val.unsqueeze(-2)
    gvn = rms1p(gv.flatten(-2), W[p + "norm_conv.weight"], cfg.eps, group=cfg.H)
    gv = gv.flatten(-2)
    w = W[p + "conv1d.weight"]  # [C, 1, k]
    C = w.shape[0]
    L = (cfg.ple_conv_k - 1) * cfg.ple_dilation
    hist = st.get("conv")
    if hist is None:
        hist = gvn.new_zeros(C, L)
    full = torch.cat([hist, gvn.t()], dim=1)
    conv = F.conv1d(full.unsqueeze(0), w, padding=0, groups=C, dilation=cfg.ple_dilation)[0, :, -S:]
    st["conv"] = full[:, -L:].clone()
    out = gv + F.silu(conv).t()
    if rec is not None:
        rec.update(ngram_rows=rows, emb=emb, gate=gate.squeeze(-1), value=val, gated_value=gv, out=out)
    return out


# ----------------------------------------------------------------------------------------------------------------
# one decoder layer (Qwen4MoeTextDecoderLayer)


def run_layer(cfg, L, W, stream, ids, pos0, st, table=None, rec=None, q_chunk=256, score_rows=None):
    """stream [S, hc*H] (tokens pos0..pos0+S-1) -> new stream. st: this layer's state dict (updated in place)."""
    if rec is not None:
        rec["stream_in"] = stream
    if L in cfg.ple_layers:
        r = {} if rec is not None else None
        stream = stream + ple(cfg, stream, ids, W, table, st.setdefault("ple", {}), r)
        if rec is not None:
            rec["ple"] = r
            rec["stream_after_ple"] = stream
    r = {} if rec is not None else None
    x, c = gated_residual(cfg, stream, W, "attn_hyper_connection.", r)
    if rec is not None:
        rec["attn_gr"] = r
    r = {} if rec is not None else None
    if cfg.layer_types[L] == "linear_attention":
        y = gdn(cfg, x, W, st.setdefault("gdn", {}), r)
        if rec is not None:
            rec["gdn"] = r
    else:
        y = qsa(cfg, x, W, st.setdefault("qsa", {}), pos0, r, q_chunk=q_chunk, score_rows=score_rows)
        if rec is not None:
            rec["qsa"] = r
    stream = inject(cfg, stream, y, c)
    if rec is not None:
        rec["stream_mid"] = stream
    r = {} if rec is not None else None
    x, c = gated_residual(cfg, stream, W, "mlp_hyper_connection.", r)
    y = moe(cfg, x, W, r if rec is None else (rec.setdefault("moe", {})))
    if rec is not None:
        rec["mlp_gr"] = r
    stream = inject(cfg, stream, y, c)
    if rec is not None:
        rec["stream_out"] = stream
    return stream


class Head:
    """Embedding, final hyper-connection mixer and lm_head (fp32)."""

    def __init__(self, cfg, ckpt):
        self.cfg = cfg
        self.embed = ckpt.text("embed_tokens.weight")
        self.W = {
            k: ckpt.text("hyper_connection_mixer." + k)
            for k in ("hc_norm.weight", "input_mix_weight_down.weight", "input_mix_weight_up.weight")
        }
        self.lm_head = ckpt.get("lm_head.weight")

    def embed_stream(self, ids):
        return self.embed[ids].repeat(1, self.cfg.hc)

    def logits(self, stream, rec=None):
        x, _ = gated_residual(self.cfg, stream, self.W, "", rec, inject=False)
        return F.linear(x, self.lm_head)
