# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Checkpoint loading for cohere_asr_v2: the NeMo-named model.safetensors -> canonical (transformers) names.

The rename table is the one transformers applies when it loads the checkpoint (conversion_mapping.py,
"cohere_asr_v2", at transformers revision 581cb55). `load_weights` checks that every tensor the transcription path
needs is present with the shape the config implies, and that every other tensor of the file is one of the
known unused groups (listed with the reason); anything else is an error. Weights are returned as float32
torch tensors (the file stores bfloat16, so the conversion is exact).
"""
import json
import os
import re
import struct

import torch

# (pattern, replacement), applied in order, as transformers does
RENAMES = [
    (r"encoder\.pre_encode\.conv\.", r"encoder.subsampler.layers."),
    (r"encoder\.pre_encode\.out\.", r"encoder.subsampler.linear."),
    (r"encoder\.final_norm\.", r"encoder.out_norm."),
    (r"encoder\.(.+)\.self_attn\.linear_q", r"encoder.\1.self_attn.q_proj"),
    (r"encoder\.(.+)\.self_attn\.linear_k", r"encoder.\1.self_attn.k_proj"),
    (r"encoder\.(.+)\.self_attn\.linear_v", r"encoder.\1.self_attn.v_proj"),
    (r"encoder\.(.+)\.self_attn\.linear_out", r"encoder.\1.self_attn.o_proj"),
    (r"\.conv\.batch_norm", r".conv.norm"),
    (r"transf_decoder\._decoder\.embedding\.token_embedding", r"decoder.embed_tokens"),
    (r"transf_decoder\._decoder\.encoder_bridge", r"multi_modal_projector.linear"),
    (r"transf_decoder\._decoder\.final_norm", r"decoder.norm"),
    (r"transf_decoder\._decoder\.layers", r"decoder.layers"),
    (r"decoder\.layers\.(\d+)\.self_norm", r"decoder.layers.\1.input_layernorm"),
    (r"decoder\.layers\.(\d+)\.self_attention", r"decoder.layers.\1.self_attn"),
    (r"decoder\.layers\.(\d+)\.cross_norm", r"decoder.layers.\1.post_attention_layernorm"),
    (r"decoder\.layers\.(\d+)\.cross_attention", r"decoder.layers.\1.encoder_attn"),
    (r"decoder\.layers\.(\d+)\.ffn_norm", r"decoder.layers.\1.final_layernorm"),
    (r"decoder\.layers\.(\d+)\.ffn\.", r"decoder.layers.\1.mlp."),
]

# tensors in the file that the transcription path does not use, by group, with the reason
UNUSED = [
    (r"^aux_ctc\.", "word-timestamp CTC head and word-boundary head (timestamps only, not transcripts)"),
    (r"^preprocessor\.featurizer\.(fb|window)$", "NeMo front-end buffers; the host log-mel computes its own (same as the reference)"),
    (r"^encoder\.layers\.\d+\.conv\.norm\.num_batches_tracked$", "BatchNorm counter (no effect in eval)"),
]


def rename(key):
    for pat, rep in RENAMES:
        key = re.sub(pat, rep, key)
    return key


def sub_conv_indices(cfg):
    """Indices of the subsampler's conv layers in its ModuleList: conv0, then (depthwise, pointwise) pairs."""
    idx = [0]
    for s in range(cfg.enc.n_sub_convs - 1):
        idx += [2 + 3 * s, 3 + 3 * s]
    return idx


def expected_shapes(cfg):
    """Every tensor the transcription path reads, with its shape, from the config alone."""
    e, d = cfg.enc, cfg.dec
    out = {}
    C, K = e.sub_channels, e.sub_kernel
    idx = sub_conv_indices(cfg)
    out[f"encoder.subsampler.layers.{idx[0]}.weight"] = (C, 1, K, K)
    out[f"encoder.subsampler.layers.{idx[0]}.bias"] = (C,)
    for dw, pw in zip(idx[1::2], idx[2::2]):
        out[f"encoder.subsampler.layers.{dw}.weight"] = (C, 1, K, K)
        out[f"encoder.subsampler.layers.{dw}.bias"] = (C,)
        out[f"encoder.subsampler.layers.{pw}.weight"] = (C, C, 1, 1)
        out[f"encoder.subsampler.layers.{pw}.bias"] = (C,)
    f_out = e.mel_bins // (e.sub_stride ** e.n_sub_convs)
    out["encoder.subsampler.linear.weight"] = (e.d, C * f_out)
    out["encoder.subsampler.linear.bias"] = (e.d,)
    for i in range(e.layers):
        p = f"encoder.layers.{i}."
        for n in ["norm_feed_forward1", "norm_self_att", "norm_conv", "norm_feed_forward2"]:
            out[p + n + ".weight"] = (e.d,)
        for ff in ["feed_forward1", "feed_forward2"]:
            out[p + ff + ".gate_proj.weight"] = (e.ff, e.d)
            out[p + ff + ".up_proj.weight"] = (e.ff, e.d)
            out[p + ff + ".down_proj.weight"] = (e.d, e.ff)
            if e.mlp_bias:
                out[p + ff + ".gate_proj.bias"] = (e.ff,)
                out[p + ff + ".up_proj.bias"] = (e.ff,)
                out[p + ff + ".down_proj.bias"] = (e.d,)
        hd = e.heads * e.head_dim
        for n in ["q_proj", "k_proj", "v_proj"]:
            out[p + "self_attn." + n + ".weight"] = (hd, e.d)
            if e.attn_bias:
                out[p + "self_attn." + n + ".bias"] = (hd,)
        out[p + "self_attn.o_proj.weight"] = (e.d, hd)
        if e.attn_out_bias:
            out[p + "self_attn.o_proj.bias"] = (e.d,)
        out[p + "self_attn.q_norm.weight"] = (e.head_dim,)
        out[p + "self_attn.k_norm.weight"] = (e.head_dim,)
        out[p + "conv.pointwise_conv1.weight"] = (2 * e.d, e.d, 1)
        out[p + "conv.depthwise_conv.weight"] = (e.d, 1, e.conv_kernel)
        out[p + "conv.pointwise_conv2.weight"] = (e.d, e.d, 1)
        if e.conv_bias:
            out[p + "conv.pointwise_conv1.bias"] = (2 * e.d,)
            out[p + "conv.depthwise_conv.bias"] = (e.d,)
            out[p + "conv.pointwise_conv2.bias"] = (e.d,)
        for n in ["weight", "bias", "running_mean", "running_var"]:
            out[p + "conv.norm." + n] = (e.d,)
    out["encoder.out_norm.weight"] = (e.d,)
    out["multi_modal_projector.linear.weight"] = (d.d, e.d)
    out["decoder.embed_tokens.weight"] = (d.vocab, d.d)
    for j in range(d.layers):
        p = f"decoder.layers.{j}."
        for n in ["input_layernorm", "post_attention_layernorm", "final_layernorm"]:
            out[p + n + ".weight"] = (d.d,)
        out[p + "self_attn.q_proj.weight"] = (d.heads * d.head_dim, d.d)
        out[p + "self_attn.k_proj.weight"] = (d.kv_heads * d.head_dim, d.d)
        out[p + "self_attn.v_proj.weight"] = (d.kv_heads * d.head_dim, d.d)
        out[p + "self_attn.o_proj.weight"] = (d.d, d.heads * d.head_dim)
        for n in ["q_proj", "k_proj", "v_proj"]:
            out[p + "encoder_attn." + n + ".weight"] = (d.heads * d.head_dim, d.d)
        out[p + "encoder_attn.o_proj.weight"] = (d.d, d.heads * d.head_dim)
        for a in ["self_attn", "encoder_attn"]:
            out[p + a + ".q_norm.weight"] = (d.head_dim,)
            out[p + a + ".k_norm.weight"] = (d.head_dim,)
        out[p + "mlp.gate_proj.weight"] = (d.ff, d.d)
        out[p + "mlp.up_proj.weight"] = (d.ff, d.d)
        out[p + "mlp.down_proj.weight"] = (d.d, d.ff)
    out["decoder.norm.weight"] = (d.d,)
    return out


def read_header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        h = json.loads(f.read(n))
    meta = h.pop("__metadata__", {}) or {}
    return h, meta


def load_weights(model_dir, cfg, verbose=True):
    """-> (dict canonical name -> float32 tensor, report dict). Raises on any missing/unexpected/misshaped tensor."""
    from safetensors.torch import load_file

    path = os.path.join(model_dir, "model.safetensors")
    header, meta = read_header(path)
    raw = load_file(path)
    exp = expected_shapes(cfg)
    sd, unused, unknown, bad_shape = {}, {}, [], []
    for k, t in raw.items():
        n = rename(k)
        if n in exp:
            if tuple(t.shape) != tuple(exp[n]):
                bad_shape.append((k, n, tuple(t.shape), exp[n]))
            sd[n] = t.float() if t.is_floating_point() else t
            continue
        for pat, why in UNUSED:
            if re.search(pat, n):
                unused.setdefault(why, 0)
                unused[why] += 1
                break
        else:
            unknown.append((k, n))
    missing = sorted(set(exp) - set(sd))
    if missing or unknown or bad_shape:
        raise ValueError(f"checkpoint mismatch: missing {missing[:10]} ({len(missing)}), unknown {unknown[:10]} "
                         f"({len(unknown)}), bad shapes {bad_shape[:10]} ({len(bad_shape)})")
    for n, t in sd.items():
        assert t.dtype == torch.float32, (n, t.dtype)
    dtypes = sorted({header[k]["dtype"] for k in header})
    report = {"file": path, "tensors_in_file": len(raw), "used": len(sd), "expected": len(exp),
              "unused_groups": unused, "unused_total": sum(unused.values()), "file_dtypes": dtypes,
              "metadata": meta, "used_params": int(sum(t.numel() for t in sd.values()))}
    assert report["used"] + report["unused_total"] == report["tensors_in_file"]
    if verbose:
        print("weights:", json.dumps(report), flush=True)
    return sd, report


def fold_batchnorm(cfg, sd, i):
    """BatchNorm1d (eval, running statistics) folded into the depthwise conv of encoder block i:
    returns (weight [d, K], bias [d]) with y = sum_k w[c,k] x[c, t+k-pad] + b[c]."""
    p = f"encoder.layers.{i}.conv."
    w = sd[p + "depthwise_conv.weight"][:, 0, :]
    b = sd.get(p + "depthwise_conv.bias", torch.zeros(w.shape[0]))
    s = sd[p + "norm.weight"] / torch.sqrt(sd[p + "norm.running_var"] + cfg.enc.bn_eps)
    return w * s[:, None], (b - sd[p + "norm.running_mean"]) * s + sd[p + "norm.bias"]
