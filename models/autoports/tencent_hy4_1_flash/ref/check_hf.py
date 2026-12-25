# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Proof that hy_ref.py equals HF's modeling code (fp32, eager attention). Runs in ref/venv with the PR tree:

  PYTHONPATH=<transformers-pr>/src:<this folder> <ref>/venv/bin/python check_hf.py tiny
  ... check_hf.py loadpath                      # which hash multipliers HF's from_pretrained ends up with
  ... check_hf.py real --layers 3 --tokens ids.npy [--n 2300]
"""
import argparse
import re
import tempfile

import numpy as np
import torch
from transformers.conversion_mapping import get_checkpoint_conversion_mapping
from transformers.models.hy_v4_flash import modeling_hy_v4_flash as M
from transformers.models.hy_v4_flash.configuration_hy_v4_flash import HYV4FlashTextConfig

import hy_ref

torch.set_grad_enabled(False)

INV = [
    (".self_attn.sinks", ".self_attn.learnable_sink_param"),
    (".self_attn.gate_proj.weight", ".self_attn.linear_gate.weight"),
    (".post_self_attn_layernorm.weight", ".self_attn.post_proj_norm.weight"),
    (".post_mlp_layernorm.weight", ".mlp.post_fc2_norm.weight"),
    (".mlp.pre_expert_proj.weight", ".mlp.routed_expert_down_proj.weight"),
    (".mlp.post_expert_proj.weight", ".mlp.routed_expert_up_proj.weight"),
    (".mlp.post_experts_norm.weight", ".mlp.combine_output_norm.weight"),
    (".self_attn.indexer.wq_b.weight", ".self_attn.compressed_indexer.query_projection.weight"),
    (".self_attn.indexer.selector.weights_proj.weight", ".self_attn.compressed_indexer.head_weight_projection.weight"),
    (".self_attn.indexer.wk.weight", ".self_attn.compressed_indexer.token_key_projection.weight"),
    (".self_attn.indexer.k_norm.weight", ".self_attn.compressed_indexer.token_key_norm.weight"),
    (".self_attn.indexer.key_compressor.position_bias", ".self_attn.compressed_indexer.intra_group_ape"),
    (".self_attn.indexer.key_compressor.gate_proj.weight", ".self_attn.compressed_indexer.key_gate_projection.weight"),
    (".self_attn.indexer.key_compressor.value_proj.weight", ".self_attn.compressed_indexer.key_value_projection.weight"),
    (".self_attn.indexer.key_compressor.norm.weight", ".self_attn.compressed_indexer.key_norm.weight"),
    (".attn_hc.", ".hc_attn_layer.hc_pre.hc_"),
    (".ffn_hc.", ".hc_mlp_layer.hc_pre.hc_"),
    (".hc_head.hc_", ".hc_head.hc_head_"),
]


def hf_name(ck):
    """The PR's own renames, checkpoint name -> module name."""
    for r in get_checkpoint_conversion_mapping("hy_v4_flash"):
        for s, t in zip(r.source_patterns, r.target_patterns):
            if s.startswith((r"\.self_attn", r"\.mlp", r"\.hc_")):
                ck = re.sub(s, t, ck)
    return ck


def ck_name(hf):
    n = "model." + hf
    for a, b in INV:
        n = n.replace(a, b)
    assert hf_name(n) == "model." + hf, (hf, n, hf_name(n))
    return n


def diff(a, b):
    a, b = a.float(), b.float()
    return f"max abs {(a - b).abs().max():.3e}  max|ref| {b.abs().max():.3e}  rel L2 {(a - b).norm() / b.norm():.3e}"


def tiny_config(topk):
    return HYV4FlashTextConfig(
        vocab_size=512, num_hidden_layers=6, hidden_size=96, intermediate_size=192, moe_intermediate_size=32,
        moe_hidden_size=48, num_attention_heads=4, num_key_value_heads=4, qk_nope_head_dim=24, qk_rope_head_dim=8,
        v_head_dim=32, q_lora_rank=32, kv_lora_rank=16, n_routed_experts=16, num_experts_per_tok=4, hc_mult=4,
        swa_num_attention_heads=8, sliding_window=512, index_head_dim=16, index_n_heads=4, index_topk=topk,
        index_kpool=4, ple_layer_ids=[2, 3], ngram_size=3, heads_per_ngram=2, ple_embed_dim_per_ngram=16,
        ple_layer_head_vocab_sizes={"2": [[101, 103], [107, 109]], "3": [[211, 223], [227, 229]]},
        ple_pad_id=500, pad_token_id=500, ple_lookup_table_size=505, bos_token_id=1, eos_token_id=2,
        rope_parameters={
            "indexed_attention": {"rope_type": "default", "rope_theta": 1e7, "mrope_section": [2, 1, 1]},
            "sliding_attention": {"rope_type": "default", "rope_theta": 1e4, "mrope_section": [2, 1, 1]},
        },
        attn_implementation="eager",
    )  # fmt: skip


def as_dict(cfg):
    d = cfg.to_dict()
    d["rope_parameters"] = cfg.rope_parameters
    return d


def tiny(topk, T, seed):
    torch.manual_seed(seed)
    cfg = tiny_config(topk)
    m = M.HYV4FlashTextModel(cfg).float().eval()
    for n, p in m.named_parameters():  # larger than the init's 0.006, so that every nonlinearity is exercised
        if p.ndim >= 2:
            p.copy_(torch.randn_like(p) * (1.0 if "embed" in n else 3.0 * p.shape[-1] ** -0.5))
        elif "norm" in n or "gamma" in n:
            p.copy_(1 + 0.3 * torch.randn_like(p))
        else:
            p.copy_(0.7 * torch.randn_like(p))
    for n, b in m.named_buffers():
        if n.endswith("e_score_correction_bias"):
            b.copy_(0.1 * torch.randn_like(b))
        if n.endswith("lookup_table"):  # a normalised vocabulary that is smaller than the token range
            b.copy_(torch.randint(0, 400, b.shape, dtype=b.dtype))
    for l in (1, 2):
        e = m.layers[l].engram_layer
        e.hash_multipliers.copy_(e.draw_hash_multipliers(int(e.lookup_table.max()) + 1))
    ids = torch.randint(0, 512, (1, T))
    ids[0, 700] = 500  # a pad token inside the text: its engram residual is zero
    outs = []
    hooks = [y.register_forward_hook(lambda _m, _i, o: outs.append(o[0])) for y in m.layers]
    hf = m(input_ids=ids, use_cache=False).last_hidden_state[0]
    [h.remove() for h in hooks]
    ck = {ck_name(k): v for k, v in m.state_dict().items()}
    ref = hy_ref.HyRef(hy_ref.DictCheckpoint(ck), hy_ref.Cfg(as_dict(cfg)))
    sq = hy_ref.Seq(ids[0].numpy())
    xs = []
    fin = ref.run([sq], on_layer_done=lambda l, s: xs.append(s[0].x))[0]
    print(f"tiny index_topk={topk} T={T} seed={seed} types={['dsa' if d else 'swa' for d in ref.c.dsa]}")
    for l, (a, b) in enumerate(zip(xs, outs)):
        print(f"  layer {l} out: {diff(a, b)}")
    print(f"  final norm out: {diff(fin, hf)}")


def loadpath():
    """from_pretrained with a non-identity lookup_table: are the multipliers drawn from its range or its length?"""
    cfg = tiny_config(64)
    m = M.HYV4FlashTextModel(cfg).float()
    for l in (1, 2):
        m.layers[l].engram_layer.lookup_table.copy_(torch.randint(0, 400, (505,), dtype=torch.int32))
        m.layers[l].engram_layer.lookup_table[3] = 399
    with tempfile.TemporaryDirectory() as d:
        m.save_pretrained(d)
        r = M.HYV4FlashTextModel.from_pretrained(d, dtype=torch.float32, use_kernels=False)
    e = r.layers[1].engram_layer
    print("lookup max+1", int(e.lookup_table.max()) + 1, "table length", len(e.lookup_table))
    print("loaded      ", e.hash_multipliers.tolist())
    print("from max+1  ", e.draw_hash_multipliers(int(e.lookup_table.max()) + 1).tolist())
    print("from length ", e.draw_hash_multipliers(len(e.lookup_table)).tolist())


def real(layers, ids):
    import json

    ck = hy_ref.Checkpoint()
    tc = json.load(open(f"{ck.snap}/config.json"))["text_config"]
    cfg = HYV4FlashTextConfig(**{k: v for k, v in tc.items() if k not in ("architectures", "model_type")})
    cfg._attn_implementation = "eager"
    with torch.device("meta"):
        mods = [M.HYV4FlashDecoderLayer(cfg, l) for l in range(layers)]
    rot = M.HYV4FlashRotaryEmbedding(cfg)
    ids = torch.as_tensor(ids).long()[None]
    T = ids.shape[1]
    pos = torch.arange(T).view(1, 1, -1).expand(3, 1, -1)
    emb = ck.raw("model.embed_tokens.weight")[ids].float()
    kw = dict(config=cfg, inputs_embeds=emb, attention_mask=None, cache=None, position_ids=None)
    masks = {
        "indexed_attention": M.create_compression_mask(**kw),
        "sliding_attention": M.create_sliding_window_causal_mask(**kw),
    }
    shim = type("S", (), {"config": cfg})()
    ngrams = M.HYV4FlashTextModel.build_ngram_tokens(shim, ids, pos)
    x = emb.unsqueeze(2).expand(-1, -1, cfg.hc_mult, -1).contiguous()

    ref = hy_ref.HyRef(ck, log=print)
    stage = {}
    sq = hy_ref.Seq(ids[0].numpy(), cap=lambda l, n, t: stage.__setitem__(n, t.clone()), stages=range(layers))
    ref.embed([sq])
    for l, m in enumerate(mods):
        # HF module names <- the PR's renames of the checkpoint names
        sd = {}
        for n in ck.where:
            if n.startswith(f"model.layers.{l}."):
                t = ck.raw(n)
                keep = "multi_head_embedding" in n or t.dtype == torch.int32
                sd[hf_name(n)[len(f"model.layers.{l}.") :]] = t if keep else t.float()  # table stays bf16 (32 GB mmap)
        missing, unexpected = m.load_state_dict(sd, strict=False, assign=True)
        print(f"layer {l}: missing {missing} unexpected {unexpected}")
        if m.engram_layer is not None:
            e = m.engram_layer
            # non-persistent buffers, as HF's _init_weights fills them after loading
            e.head_vocab_sizes = torch.tensor(e.config_head_vocab_sizes)
            e.multi_head_embedding.offsets = e.multi_head_embedding.head_offsets()
            e.hash_multipliers = e.draw_hash_multipliers(int(e.lookup_table.max()) + 1)
        m.eval()
        got = {}

        def keep_out(name):
            def f(_m, _i, o):
                got[name] = o[0] if isinstance(o, tuple) else o

            return f

        hs = [m.self_attn.register_forward_hook(keep_out("o_proj"))]
        if m.self_attn.indexer is not None:
            hs.append(m.self_attn.indexer.register_forward_hook(keep_out("tokens")))
        if m.engram_layer is not None:
            hs.append(m.engram_layer.register_forward_hook(keep_out("engram_add")))
        if hasattr(m.mlp, "gate") and not cfg.mlp_layer_types[l] == "dense":
            hs.append(m.mlp.experts.register_forward_hook(keep_out("moe_sum")))
            hs.append(m.mlp.gate.register_forward_hook(lambda _m, _i, o: got.__setitem__("gate", o)))
        t = cfg.layer_types[l]
        x = m(x, attention_mask=masks[t], position_embeddings=rot(emb, position_ids=pos.clone(), layer_type=t),
              position_ids=pos, use_cache=False, ple_input_ids=ngrams, ple_mask=ids != cfg.ple_pad_id)  # fmt: skip
        [h.remove() for h in hs]
        m.to("meta")
        del sd
        stage.clear()
        ref.layer(l, [sq])
        for n in ("engram_add", "o_proj", "moe_sum"):
            if n in got:
                print(f"  {n}: {diff(stage[n], got[n].view(stage[n].shape))}")
        if "gate" in got:
            _, w, i = got["gate"]
            a, b = i.sort(-1)[0], stage["top_ids"].sort(-1)[0]
            print(f"  experts: differing top-16 sets {(a != b).any(-1).sum()} / {T}")
        if "tokens" in got:
            tk, sel = got["tokens"][0], stage["index_selected"]  # [T, budget] physical tokens, -1 padded
            mine = torch.zeros(T, T + 1, dtype=torch.bool)
            pr = torch.where(sel[..., None] >= 0, sel[..., None] * 4 + torch.arange(4), T).flatten(1).long()
            mine.scatter_(1, pr, True)
            own = torch.arange(T)[:, None]
            mine |= (torch.arange(T + 1)[None] // 4 == own // 4) & (torch.arange(T + 1)[None] <= own)
            theirs = torch.zeros(T, T + 1, dtype=torch.bool)
            theirs.scatter_(1, torch.where(tk >= 0, tk, T).long(), True)
            d = (mine[:, :T] != theirs[:, :T]).any(-1).sum()
            most = theirs[:, :T].sum(-1)
            print(f"  selected tokens: {d} / {T} queries differ; queries whose prefix is cut: {(most < own[:, 0] + 1).sum()}")
        print(f"  layer {l} out: {diff(sq.x, x[0])}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["tiny", "loadpath", "real"])
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--tokens")
    ap.add_argument("--n", type=int, default=2300)
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    if a.what == "tiny":
        for topk, T, seed in ((64, 2400, 0), (2048, 2400, 1), (128, 1027, 2)):
            tiny(topk, T, seed)
    elif a.what == "loadpath":
        loadpath()
    else:
        real(a.layers, np.load(a.tokens)[: a.n])
