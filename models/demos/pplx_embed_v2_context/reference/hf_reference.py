# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""HF fp32 CPU reference for the pplx-embed-v2-context-0.6b text tower, with per-layer captures.

Loads `PplxContextualModel` (trust_remote_code) at the pinned revision in float32 on CPU and runs the
full model's text path exactly as `PplxContextualModel._pool` does (`model(input_ids, attention_mask,
use_cache=False)`), capturing with forward hooks:

  layer_in[i]   / layer_out[i]     decoder layer i input / output           [B, L, H]
  mixer_in[i]   / mixer_out[i]     input_layernorm output / token-mixer out  [B, L, H]
  mlp_in[i]     / mlp_out[i]       post_attention_layernorm output / MLP out [B, L, H]
  post_mixer[i]                    residual after the mixer (post-norm input) [B, L, H]
  cos, sin                         rotary_emb output                          [B, L, 64]
  final_norm_in, last_hidden       final norm input / last_hidden_state       [B, L, H]

Also used by the vision and full-model references: `load_reference_model`, `run_reference`, `make_text_batch`.
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass, field
from pathlib import Path

import torch

from models.demos.pplx_embed_v2_context.tt.config import HF_MODEL_ID, HF_REVISION


def reference_cache_dir() -> Path:
    """`PPLX_REF_CACHE_DIR` if set, else `<checkout>/../tt-cache/pplx_embed_v2_context/reference`
    (a sibling of the tt-metal checkout, outside the repository; references reach several GiB)."""
    d = os.environ.get("PPLX_REF_CACHE_DIR")
    if d:
        return Path(d)
    return Path(__file__).resolve().parents[4].parent / "tt-cache" / "pplx_embed_v2_context" / "reference"


def reference_code_hash() -> str:
    """Hash of everything that determines a cached reference: the HF revision, the transformers / torch
    versions and the source of the functions that build the inputs and run the model. Part of the
    cache key, so editing the reference code or upgrading transformers invalidates old caches."""
    import inspect

    import transformers

    parts = [HF_REVISION, transformers.__version__, torch.__version__]
    parts += [inspect.getsource(f) for f in (load_reference_model, load_tokenizer, _corpus_text, make_text_batch)]
    parts.append(inspect.getsource(run_reference))
    return hashlib.sha1("\n".join(parts).encode()).hexdigest()[:12]


def load_reference_model(attn_implementation: str = "sdpa", num_threads: int | None = None):
    """PplxContextualModel in float32 on CPU, eval mode, at HF_REVISION."""
    from transformers import AutoModel

    if num_threads:
        torch.set_num_threads(num_threads)
    model = AutoModel.from_pretrained(
        HF_MODEL_ID,
        revision=HF_REVISION,
        trust_remote_code=True,
        dtype=torch.float32,
        attn_implementation=attn_implementation,
    )
    return model.eval()


def load_tokenizer():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(
        HF_MODEL_ID, revision=HF_REVISION, padding_side="right", trust_remote_code=True
    )


def _corpus_text() -> str:
    """Deterministic natural-language text (the model card plus this repo's tech reports)."""
    from models.demos.pplx_embed_v2_context.tt.weights import resolve_snapshot

    parts = [(resolve_snapshot() / "README.md").read_text()]
    root = Path(__file__).resolve().parents[4]
    for p in sorted((root / "tech_reports").rglob("*.md"))[:40]:
        parts.append(p.read_text(errors="ignore"))
    return "\n\n".join(parts)


def make_text_batch(lengths: list[int], tokenizer=None, offset_stride: int = 997) -> tuple[torch.Tensor, torch.Tensor]:
    """Right-padded batch of real-text token windows: row b has lengths[b] tokens of the corpus
    starting at b * offset_stride; returns (input_ids [B, max L] int64, attention_mask [B, max L])."""
    tokenizer = tokenizer or load_tokenizer()
    ids = tokenizer(_corpus_text(), add_special_tokens=False, split_special_tokens=True)["input_ids"]
    need = max(lengths) + offset_stride * len(lengths)
    while len(ids) < need:
        ids = ids + ids
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    L = max(lengths)
    input_ids = torch.full((len(lengths), L), pad_id, dtype=torch.long)
    mask = torch.zeros(len(lengths), L, dtype=torch.long)
    for b, n in enumerate(lengths):
        start = b * offset_stride
        input_ids[b, :n] = torch.tensor(ids[start : start + n])
        mask[b, :n] = 1
    return input_ids, mask


@dataclass
class ReferenceOutputs:
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    last_hidden: torch.Tensor
    final_norm_in: torch.Tensor | None
    cos: torch.Tensor | None
    sin: torch.Tensor | None
    layer_in: dict[int, torch.Tensor] = field(default_factory=dict)
    layer_out: dict[int, torch.Tensor] = field(default_factory=dict)
    mixer_in: dict[int, torch.Tensor] = field(default_factory=dict)
    mixer_out: dict[int, torch.Tensor] = field(default_factory=dict)
    post_mixer: dict[int, torch.Tensor] = field(default_factory=dict)
    mlp_in: dict[int, torch.Tensor] = field(default_factory=dict)
    mlp_out: dict[int, torch.Tensor] = field(default_factory=dict)


@torch.inference_mode()
def run_reference(
    model,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
    capture_layers: tuple[int, ...] | None = None,
    capture_sublayers: tuple[int, ...] | None = None,
    capture_misc: bool = True,
) -> ReferenceOutputs:
    """Run the HF text path and capture per-layer tensors.

    capture_layers: decoder layers whose in/out are kept (None = all).
    capture_sublayers: layers whose mixer/MLP in/out and post-mixer residual are kept (None = all).
    capture_misc: keep cos/sin and the final-norm input (False for long references: last_hidden only).
    """
    lm = model.language_model
    n_layers = len(lm.layers)
    layers = set(range(n_layers) if capture_layers is None else capture_layers)
    subs = set(range(n_layers) if capture_sublayers is None else capture_sublayers)
    cap: dict = {k: {} for k in ("layer_in", "layer_out", "mixer_in", "mixer_out", "post_mixer", "mlp_in", "mlp_out")}
    misc = {}
    hooks = []

    def keep(store, i):
        def hook(_m, args, kwargs, out):
            x = args[0] if args else kwargs["hidden_states"]
            if store == "layer":
                cap["layer_in"][i] = x.detach().clone()
                cap["layer_out"][i] = (out[0] if isinstance(out, tuple) else out).detach().clone()
            elif store == "mixer":
                cap["mixer_in"][i] = x.detach().clone()
                cap["mixer_out"][i] = (out[0] if isinstance(out, tuple) else out).detach().clone()
            elif store == "mlp":
                cap["mlp_in"][i] = x.detach().clone()
                cap["mlp_out"][i] = out.detach().clone()
            elif store == "post_norm":
                cap["post_mixer"][i] = x.detach().clone()

        return hook

    for i, layer in enumerate(lm.layers):
        if i in layers:
            hooks.append(layer.register_forward_hook(keep("layer", i), with_kwargs=True))
        if i in subs:
            mixer = layer.linear_attn if layer.layer_type == "linear_attention" else layer.self_attn
            hooks.append(mixer.register_forward_hook(keep("mixer", i), with_kwargs=True))
            hooks.append(layer.mlp.register_forward_hook(keep("mlp", i), with_kwargs=True))
            hooks.append(layer.post_attention_layernorm.register_forward_hook(keep("post_norm", i), with_kwargs=True))

    def rope_hook(_m, _args, out):
        misc["cos"], misc["sin"] = out[0].detach().clone(), out[1].detach().clone()

    def norm_hook(_m, args, out):
        misc["final_norm_in"] = args[0].detach().clone()

    if capture_misc:
        hooks.append(lm.rotary_emb.register_forward_hook(rope_hook))
        hooks.append(lm.norm.register_forward_hook(norm_hook))
    try:
        out = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False, return_dict=True)
    finally:
        for h in hooks:
            h.remove()
    return ReferenceOutputs(
        input_ids=input_ids,
        attention_mask=attention_mask if attention_mask is not None else torch.ones_like(input_ids),
        last_hidden=out.last_hidden_state.detach().clone(),
        final_norm_in=misc.get("final_norm_in"),
        cos=misc.get("cos"),
        sin=misc.get("sin"),
        **cap,
    )


def cached_reference_path(
    lengths: list[int],
    capture_layers: tuple[int, ...] | None = None,
    capture_sublayers: tuple[int, ...] | None = None,
    capture_misc: bool = True,
) -> Path:
    key = f"{reference_code_hash()}|{list(lengths)}|{capture_layers}|{capture_sublayers}|{capture_misc}"
    return reference_cache_dir() / f"ref_{hashlib.sha1(key.encode()).hexdigest()[:16]}.pt"


def cached_reference(
    model_fn,
    lengths: list[int],
    capture_layers: tuple[int, ...] | None = None,
    capture_sublayers: tuple[int, ...] | None = None,
    capture_misc: bool = True,
) -> ReferenceOutputs:
    """make_text_batch(lengths) + run_reference, memoized on disk under reference_cache_dir().

    model_fn: zero-arg callable returning the HF model (only called on a cache miss).
    The cache key covers the arguments and `reference_code_hash()`.
    """
    path = cached_reference_path(lengths, capture_layers, capture_sublayers, capture_misc)
    if path.exists():
        return ReferenceOutputs(**torch.load(path, weights_only=False))
    ids, mask = make_text_batch(lengths)
    ref = run_reference(model_fn(), ids, mask, capture_layers, capture_sublayers, capture_misc)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ref.__dict__, path)
    return ref
