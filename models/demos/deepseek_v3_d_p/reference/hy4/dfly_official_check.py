# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Check ``dfly.Hy4DFlyReference`` against the official code, on CPU in fp32.

There is no runnable official DFly2 on this host: vLLM's and SGLang's need CUDA kernels (sparse FlashMLA, Triton).
So the check assembles the drafter from official pieces and runs them:

* the **vLLM source text** (main @ 3a1f132, ``vllm/models/hy_v4``; a copy on disk is given by ``--vllm-src``) of
  ``HYV4DFlyFusion``, ``HYV4DFlyHiddenCorrection``, ``HYV4DFlyModel.forward``, ``HYV4DecoderLayer._forward_normal``
  and ``HYV4DFlyQueryModel`` (the block, the residual pattern, the final norm and the sequential draft loop), executed
  as written with the vLLM layer classes they name replaced by plain torch equivalents (``RMSNorm`` ->
  transformers' ``HYV4VLRMSNorm``; ``ReplicatedLinear`` / ``MergedColumnParallelLinear`` / ``RowParallelLinear`` ->
  ``nn.Linear`` returning ``(y, None)``; ``SiluAndMul`` -> ``silu(x[:d]) * x[d:]``);
* **transformers 5.24.0 ``hy_v4_vl``** modules for each draft layer: ``HYV4VLAttention`` (gated MLA with the sink,
  dense, i.e. NOT the absorbed form our reference uses; a "shared" indexer layer fed the DFly picks as
  ``prev_topk_indices``; the target layer's cache rows given through a minimal cache object), ``HYV4VLMLP``,
  ``HYV4VLRMSNorm``, and ``HYV4VLRotaryEmbedding`` for the angles.

The sparse index rows are built the way ``_build_dfly_reuse_indices_kernel`` builds them (history picks < anchor,
then the causal block); vLLM's ``-1`` padding becomes a repeated valid index for transformers' scatter mask.
What is NOT official here: that index builder (transcribed), the cache object, and the greedy ``sample_fn``.

Also NOT checked by this script: the drafter's INPUT assembly. Both sides take their inputs from the same
``history_from_decode_golden`` (source row, bonus token, which hidden state, which KV rows and picks), so an error
there (an off-by-one in the anchor, say) would give identical drafts on both sides. What this checks is the drafter's
computation given those inputs. ``main`` exits non-zero when any draft differs.
"""

from __future__ import annotations

import argparse
import ast
import json
import time
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from torch import nn

from models.demos.deepseek_v3_d_p.reference.hy4.dfly import (
    DFlyDims,
    Hy4DFlyReference,
    history_from_decode_golden,
    load_dfly_weights,
)

F32 = torch.float32


def extract(path: Path, *names: str) -> str:
    """Source of top-level classes, or ``Class.method`` functions (dedented to module level), from ``path``."""
    src = path.read_text()
    tree = ast.parse(src)
    out = []
    for name in names:
        cls, _, meth = name.partition(".")
        node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls)
        if meth:
            node = next(n for n in node.body if isinstance(n, ast.FunctionDef) and n.name == meth)
        seg = ast.get_source_segment(src, node)
        if meth:
            seg = "\n".join(line[4:] if line.startswith("    ") else line for line in seg.splitlines())
        out.append(seg)
    return "\n\n".join(out)


class _Linear(nn.Linear):
    """vLLM's linear layers return ``(output, bias)``."""

    def __init__(self, in_features, out_features, bias=False, **_):
        if isinstance(out_features, (list, tuple)):
            out_features = sum(out_features)
        super().__init__(in_features, out_features, bias=bias)

    def forward(self, x):
        return super().forward(x), None


class _SiluAndMul(nn.Module):
    def forward(self, x):
        d = x.shape[-1] // 2
        return F.silu(x[..., :d]) * x[..., d:]


def official_namespace(vllm_src: Path):
    """The vLLM classes/functions above, exec'd with the stand-ins for vLLM's layers."""
    from transformers.models.hy_v4_vl.modeling_hy_v4_vl import HYV4VLRMSNorm

    class _RMSNorm(HYV4VLRMSNorm):
        def __init__(self, hidden_size, eps=1e-6, **_):
            super().__init__(hidden_size, eps=eps)

    from typing import Any, Callable

    ns = {
        "torch": torch,
        "nn": nn,
        "RMSNorm": _RMSNorm,
        "ReplicatedLinear": _Linear,
        "MergedColumnParallelLinear": _Linear,
        "RowParallelLinear": _Linear,
        "SiluAndMul": _SiluAndMul,
        "HYV4Config": Any,
        "QuantizationConfig": Any,
        "Callable": Callable,
        "HYV4DFlyForCausalLM": Any,
        "set_token_rope": lambda *a, **k: None,  # vLLM's rotary-cache hook; the attention below ropes itself
    }
    code = "\n\n".join(
        [
            extract(vllm_src / "nvidia" / "dfly.py", "HYV4DFlyFusion", "HYV4DFlyHiddenCorrection"),
            extract(vllm_src / "common" / "dfly_speculator.py", "HYV4DFlyQueryModel"),
        ]
    )
    exec(compile(code, "vllm_hy_v4_dfly_extract", "exec"), ns)
    for fn_src, name in (
        (extract(vllm_src / "nvidia" / "dfly.py", "HYV4DFlyModel.forward"), "dfly_model_forward"),
        (extract(vllm_src / "nvidia" / "model.py", "HYV4DecoderLayer._forward_normal"), "forward_normal"),
    ):
        local = {}
        exec(compile(fn_src, name, "exec"), ns, local)
        ns[name] = next(iter(local.values()))
    return ns


class _PrefixCache:
    """The target KV layer's rows ``[0, anchor)`` in front of the block's own (what the shared storage holds)."""

    def __init__(self, k_pass, k_rot):
        self.k_pass, self.k_rot = k_pass, k_rot

    def update(self, k_pass, k_rot, layer_idx, **_):
        return torch.cat([self.k_pass, k_pass], 2), torch.cat([self.k_rot, k_rot], 2)


def build_official(weights: dict, model_dir, dims: DFlyDims, vllm_src: Path):
    from transformers.models.hy_v4_vl.configuration_hy_v4_vl import HYV4VLConfig
    from transformers.models.hy_v4_vl.modeling_hy_v4_vl import (
        HYV4VLMLP,
        HYV4VLAttention,
        HYV4VLRMSNorm,
        HYV4VLRotaryEmbedding,
    )

    ns = official_namespace(vllm_src)
    cfg = HYV4VLConfig.from_pretrained(str(model_dir)).text_config  # as hf_harness.truncated_config builds it
    cfg._attn_implementation = "eager"
    cfg.num_hidden_layers = 1
    cfg.indexer_types, cfg.layer_types, cfg.mlp_layer_types = ["shared"], ["indexed_attention"], ["dense"]
    rotary = HYV4VLRotaryEmbedding(cfg)
    inter = weights["0.mlp.gate_proj.weight"].shape[0]

    class Attn(nn.Module):
        """vLLM calls ``self_attn(positions=, hidden_states=)``; here it runs transformers' HYV4VLAttention."""

        def __init__(self, i):
            super().__init__()
            self.tf = HYV4VLAttention(cfg, 0)
            p = f"{i}.self_attn."
            sd = {
                k: weights[p + k]
                for k in (
                    "q_a_proj.weight",
                    "q_a_layernorm.weight",
                    "q_b_proj.weight",
                    "kv_a_proj_with_mqa.weight",
                    "kv_a_layernorm.weight",
                    "kv_b_proj.weight",
                    "o_proj.weight",
                )
            }
            sd["gate_proj.weight"] = weights[p + "linear_gate.weight"]
            sd["sinks"] = weights[p + "learnable_sink_param"]
            self.tf.load_state_dict(sd, strict=True)
            self.ctx = None  # (prefix k_pass [1,1,A,512], k_rot [1,1,A,64], topk [1,W,K'])

        def forward(self, positions, hidden_states):
            k_pass, k_rot, topk = self.ctx
            W, A = hidden_states.shape[0], k_pass.shape[2]
            x = hidden_states.unsqueeze(0)
            pe = rotary(x, positions.view(1, 1, W).expand(3, 1, W))
            mask = torch.zeros(1, 1, W, A + W)
            mask[..., A:] = torch.full((W, W), torch.finfo(F32).min).triu(1)
            out, _, _ = self.tf(x, pe, mask, cache=_PrefixCache(k_pass, k_rot), prev_topk_indices=topk)
            return out[0]

    layers = []
    for i in range(dims.num_layers):
        layer = SimpleNamespace(
            input_layernorm=HYV4VLRMSNorm(dims.hidden_size, dims.rms_norm_eps),
            post_attention_layernorm=HYV4VLRMSNorm(dims.hidden_size, dims.rms_norm_eps),
            self_attn=Attn(i),
            mlp=HYV4VLMLP(cfg, intermediate_size=inter),
        )
        layer.input_layernorm.weight.data = weights[f"{i}.input_layernorm.weight"]
        layer.post_attention_layernorm.weight.data = weights[f"{i}.post_attention_layernorm.weight"]
        layer.mlp.load_state_dict(
            {n: weights[f"{i}.mlp.{n}"] for n in ("gate_proj.weight", "up_proj.weight", "down_proj.weight")},
            strict=True,
        )
        layers.append(layer)

    hc_cfg = SimpleNamespace(
        hidden_size=dims.hidden_size,
        rms_norm_eps=dims.rms_norm_eps,
        hidden_correction_intermediate_size=dims.hidden_size,
    )
    fusion = ns["HYV4DFlyFusion"](hc_cfg, "mtp_fusion")
    fusion.enorm.weight.data = weights["mtp_fusion.enorm.weight"]
    fusion.hnorm.weight.data = weights["mtp_fusion.hnorm.weight"]
    fusion.eh_proj.weight.data = weights["mtp_fusion.eh_proj.weight"]
    fusion.gate.data = weights["mtp_fusion.gate"]
    corr = ns["HYV4DFlyHiddenCorrection"](hc_cfg, "hidden_correction")
    corr.hidden_norm.weight.data = weights["hidden_correction.hidden_norm.weight"]
    corr.embed_norm.weight.data = weights["hidden_correction.embed_norm.weight"]
    corr.gate_up_proj.weight.data = torch.cat(
        [weights["hidden_correction.gate_proj.weight"], weights["hidden_correction.up_proj.weight"]], 0
    )
    corr.down_proj.weight.data = weights["hidden_correction.down_proj.weight"]
    norm = HYV4VLRMSNorm(dims.hidden_size, dims.rms_norm_eps)
    norm.weight.data = weights["final_norm.weight"]

    forward_normal, model_forward = ns["forward_normal"], ns["dfly_model_forward"]

    class LayerCall:
        def __init__(self, layer):
            self.l = layer
            self.self_attn = SimpleNamespace(rotary_emb=None)  # read only by the set_token_rope stub

        def __call__(self, positions, hidden, residual):
            return forward_normal(self.l, positions, hidden, residual)

    inner = SimpleNamespace(
        layers=[LayerCall(layer) for layer in layers],
        norm=norm,
        mtp_fusion=fusion,
        hidden_correction=corr,
        embed_tokens=lambda ids: weights["embed"][ids],
        query_width=None,
    )

    class Draft(nn.Module):
        """Stands in for HYV4DFlyForCausalLM: its methods as vLLM writes them, over ``inner``."""

        def __init__(self):
            super().__init__()
            self.model = inner

        def embed_input_ids(self, input_ids):
            return self.model.embed_tokens(input_ids)

        def forward(self, input_ids, positions, inputs_embeds=None):
            return model_forward(self.model, input_ids, positions, inputs_embeds)

        def apply_hidden_correction(self, hidden, previous_ids):
            return self.model.hidden_correction(hidden, self.embed_input_ids(previous_ids))

    return ns, Draft(), [layer.self_attn for layer in layers], rotary


def official_draft(ns, draft, attns, golden, step, dims: DFlyDims, W: int):
    """One draft block through the official pieces; returns (drafts [W-1], logits [W-1, V], hidden [W, D])."""
    st = history_from_decode_golden(golden, step, dims)
    A = st.anchor
    for attn, kv_layer, hist in zip(attns, dims.target_kv_layers, st.history_positions):
        lat = golden["cache"][kv_layer]["latent"][:A].to(F32)
        block = torch.full((W, W), -1, dtype=torch.long)
        for k in range(W):
            block[k, : k + 1] = torch.arange(A, A + k + 1)
        topk = torch.cat([hist.long().view(1, -1).expand(W, -1), block], 1)
        topk = torch.where(topk < 0, torch.full_like(topk, A), topk)  # vLLM's -1 pads -> a repeated valid key
        attn.ctx = (lat[None, None, :, : dims.kv_lora_rank], lat[None, None, :, dims.kv_lora_rank :], topk[None])
    draft.model.query_width = W
    logits = []

    def sample_fn(step_, corrected):
        lg = corrected @ draft.lm_head.T
        logits.append(lg[0].clone())
        return lg.argmax(-1)

    qm = ns["HYV4DFlyQueryModel"].__new__(ns["HYV4DFlyQueryModel"])
    nn.Module.__init__(qm)
    qm.model, qm.query_width, qm.sample_fn = draft, W, sample_fn
    qm.register_buffer("draft_tokens", torch.zeros(1, W - 1, dtype=torch.long), persistent=False)
    hidden_box = {}
    orig = draft.forward

    def capture(*a, **k):
        h = orig(*a, **k)
        hidden_box["h"] = h.clone()
        return h

    draft.forward = capture
    ids = torch.full((W,), dims.mask_token_id, dtype=torch.long)
    ids[0] = st.bonus
    with torch.no_grad():
        out = qm(ids, torch.arange(A, A + W), st.hidden.view(1, -1), torch.ones(1, dtype=torch.bool))
    draft.forward = orig
    return out[0].clone(), torch.stack(logits), hidden_box["h"]


def main(argv=None) -> int:
    from models.demos.deepseek_v3_d_p.reference.hy4.checkpoint import Hy4Checkpoint
    from models.experimental.hy4_preview.reference.hf_harness import load_golden

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--decode-golden", required=True, action="append")
    ap.add_argument("--vllm-src", required=True, help="a copy of vllm/models/hy_v4 (main @ 3a1f132)")
    ap.add_argument("--steps", default="0,1,2,3", help="decode steps to check (comma list or 'all')")
    ap.add_argument("--block-size", type=int, default=None)
    ap.add_argument("--threads", type=int, default=24)
    ap.add_argument("--out", default=None, help="write the summary JSON here")
    args = ap.parse_args(argv)
    torch.set_num_threads(args.threads)
    t0 = time.perf_counter()
    ckpt = Hy4Checkpoint(args.model_dir)
    dims = DFlyDims.from_config_json(ckpt.raw_config)
    W = args.block_size or dims.block_size
    weights = load_dfly_weights(ckpt, dims)
    ref = Hy4DFlyReference(weights, dims)
    ns, draft, attns, _ = build_official(weights, args.model_dir, dims, Path(args.vllm_src))
    draft.lm_head = weights["lm_head"]
    summary = {"block_size": W, "goldens": {}}
    from models.experimental.hy4_preview.checkpoint import checkpoint

    for f in args.decode_golden:
        golden = load_golden(f, checkpoint(args.model_dir))  # (the golden's model record against the drafter's)
        steps = range(golden["meta"]["steps"]) if args.steps == "all" else [int(s) for s in args.steps.split(",")]
        rows = []
        for step in steps:
            r = ref.draft(history_from_decode_golden(golden, step, dims), W)
            d_off, lg_off, h_off = official_draft(ns, draft, attns, golden, step, dims, W)
            row = {
                "step": step,
                "drafts_ref": r.drafts.tolist(),
                "drafts_official": d_off.tolist(),
                "drafts_equal": bool(torch.equal(r.drafts, d_off)),
                "logits_max_abs_diff": float((r.logits - lg_off).abs().max()),
                "logits_max_abs": float(lg_off.abs().max()),
                "hidden_max_abs_diff": float((r.hidden - h_off).abs().max()),
                "hidden_rel_fro": float((r.hidden - h_off).norm() / h_off.norm()),
            }
            print(json.dumps(row))
            rows.append(row)
        summary["goldens"][str(f)] = rows
    summary["seconds"] = time.perf_counter() - t0
    if args.out:
        Path(args.out).write_text(json.dumps(summary, indent=1))
    worst = max(r["logits_max_abs_diff"] for rows in summary["goldens"].values() for r in rows)
    same = all(r["drafts_equal"] for rows in summary["goldens"].values() for r in rows)
    print(f"max |logits diff| {worst:.3e}; drafts equal on every step: {same}; {summary['seconds']:.0f} s")
    return exit_status(summary)


def exit_status(summary: dict) -> int:
    """0 when the reference and the official pieces drafted the same tokens on every checked step, else 1 (the
    logits difference is reported, not gated: it depends on the prompt's length)."""
    rows = [r for rows in summary["goldens"].values() for r in rows]
    return 0 if rows and all(r["drafts_equal"] for r in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
