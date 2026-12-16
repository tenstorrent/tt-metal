# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""HuggingFace Llama conversion spec (backing ``Llama.hf_spec``) and safetensors loader wrapper."""

from __future__ import annotations

import os
from collections.abc import Iterable, Sequence, Set as AbstractSet
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ttml.formats.hf import HfCheckpoint, HfSpec, LoadResult
    from ttml.modules import AbstractModuleBase

from .. import WeightTyingType
from . import LlamaConfig, compute_swiglu_intermediate_size

__all__ = [
    "LoadResult",
    "load_from_safetensors",
    "patch_hf_config",
]

# Collapsed on read so the spec names each tensor once.
_NAME_ALIASES = {
    "wte.weight": "embed_tokens.weight",
    "transformer.wte.weight": "embed_tokens.weight",
}

# Shipped by some checkpoints; TTML derives these at runtime.
_NOT_WEIGHTS = ("rotary_emb.inv_freq",)

# Tying makes these one parameter, so the model keeps whichever name it walks first.
_TIED_SUFFIXES = ("fc/weight", "tok_emb/weight")


def _canonical(name: str) -> str:
    stripped = name.removeprefix("model.")
    stripped = _NAME_ALIASES.get(stripped, stripped)
    return stripped if stripped.startswith("lm_head.") else f"model.{stripped}"


def _biases(parameter_names: AbstractSet[str]) -> set[str]:
    """The one exemption from coverage: HF Llama ships no biases, so a model configured with them
    keeps its init values. Read off the model, so a newly biased layer needs no change here;
    ``_check_coverage`` withdraws the exemption for a checkpoint that does ship them."""
    return {name for name in parameter_names if name.endswith("/bias")}


def _check_coverage(
    parameter_names: AbstractSet[str],
    spec: HfSpec,
    checkpoint_names: frozenset[str],
) -> None:
    """Every parameter must be mapped by *spec* or be a bias the checkpoint does not carry,
    and every spec rule must land. A renamed or newly fused module shows up here instead of as a quietly
    untrained weight; so does a checkpoint that ships the biases the model was built with."""
    by_ttml = {ref.name: rule for rule in spec.rules for ref in rule.ttml.tensors}
    targets = set(by_ttml)

    def checkpoint_ships(bias: str) -> bool:
        """True if the checkpoint has a ``.bias`` beside a source of the sibling weight rule."""
        rule = by_ttml.get(bias.removesuffix("/bias") + "/weight")
        sources = tuple(ref.name for ref in rule.target.tensors) if rule else ()
        return any(source.removesuffix(".weight") + ".bias" in checkpoint_names for source in sources)

    biases = _biases(parameter_names)
    shipped_biases = sorted(bias for bias in biases if checkpoint_ships(bias))
    uncovered = sorted(parameter_names - targets - biases)
    unknown = sorted(targets - parameter_names)
    if not uncovered and not unknown and not shipped_biases:
        return

    def line(label: str, name: str) -> str:
        return f"\n  {label:<20}{name}"

    detail = "".join(line("no rule feeds", name) for name in uncovered)
    detail += "".join(line("no such parameter", name) for name in unknown)
    detail += "".join(line("bias shipped for", name) for name in shipped_biases)
    hints = []
    if uncovered or unknown:
        hints.append(f"Update _build_hf_spec() in {Path(__file__).name} to match the model.")
    if shipped_biases:
        hints.append("This loader leaves biases at their init values and cannot load the ones this checkpoint ships.")
    raise RuntimeError(f"the loader and this Llama disagree about its parameters:{detail}\n" + "\n".join(hints))


def _prepare_load(
    checkpoint: HfCheckpoint,
    parameter_names: AbstractSet[str],
    spec: HfSpec,
) -> None:
    _check_coverage(parameter_names, spec, checkpoint.names)


def patch_hf_config(config: LlamaConfig, hf_config: dict[str, Any]) -> None:
    """Keep a copied Llama ``config.json`` consistent with the exported model weights."""
    from ttml.formats.hf import sync_rope_config, sync_tie_word_embeddings

    sync_tie_word_embeddings(config.weight_tying == WeightTyingType.Enabled, hf_config)
    intermediate_size = config.intermediate_size or compute_swiglu_intermediate_size(config.hidden_size)
    head_dim = config.hidden_size // config.num_attention_heads
    for key, value in (
        ("vocab_size", config.vocab_size),
        ("hidden_size", config.hidden_size),
        ("num_hidden_layers", config.num_hidden_layers),
        ("num_attention_heads", config.num_attention_heads),
        ("num_key_value_heads", config.num_key_value_heads),
        ("intermediate_size", intermediate_size),
    ):
        if hf_config.get(key) != value:
            hf_config[key] = value
    if "head_dim" in hf_config and hf_config["head_dim"] != head_dim:
        hf_config["head_dim"] = head_dim
    if hf_config.get("rms_norm_eps", 1e-6) != config.rms_norm_eps:
        hf_config["rms_norm_eps"] = config.rms_norm_eps
    sync_rope_config(config, hf_config)


def _build_hf_spec(
    config: LlamaConfig,
    parameter_names: Iterable[str] | None = None,
    root: str | None = None,
) -> HfSpec:
    """Build the declarative HuggingFace conversion spec for a Llama configured by *config*."""
    from ttml.formats import RopePermute, TensorRef, WeightRule, resolve_root
    from ttml.formats.hf import HfSpec

    resolved_root, names = resolve_root(parameter_names, root, anchor="/ln_fc/gamma", default="Llama")
    hidden = config.hidden_size
    embedding_shape = (config.vocab_size, hidden)
    rules: list[WeightRule] = []
    if config.weight_tying == WeightTyingType.Enabled:
        tied = next(
            (
                f"{resolved_root}/{suffix}"
                for suffix in _TIED_SUFFIXES
                if names and f"{resolved_root}/{suffix}" in names
            ),
            f"{resolved_root}/{_TIED_SUFFIXES[0]}",
        )
        rules.append(WeightRule.one_to_one(tied, "model.embed_tokens.weight", embedding_shape))
    else:
        rules.append(
            WeightRule.one_to_one(f"{resolved_root}/tok_emb/weight", "model.embed_tokens.weight", embedding_shape)
        )
        rules.append(WeightRule.one_to_one(f"{resolved_root}/fc/weight", "lm_head.weight", embedding_shape))
    rules.append(WeightRule.one_to_one(f"{resolved_root}/ln_fc/gamma", "model.norm.weight", (hidden,)))

    # As the model sizes them: GroupedQueryAttention and LlamaMLP.
    head_dim = hidden // config.num_attention_heads
    q_rows, kv_rows = config.num_attention_heads * head_dim, config.num_key_value_heads * head_dim
    intermediate_size = config.intermediate_size or compute_swiglu_intermediate_size(hidden)
    q_rope = RopePermute(config.num_attention_heads)
    k_rope = RopePermute(config.num_key_value_heads)

    for layer in range(config.num_hidden_layers):
        param, hf = f"{resolved_root}/blocks/{layer}", f"model.layers.{layer}"
        rules.append(WeightRule.one_to_one(f"{param}/attention_norm/gamma", f"{hf}.input_layernorm.weight", (hidden,)))
        rules.append(
            WeightRule.one_to_one(f"{param}/mlp_norm/gamma", f"{hf}.post_attention_layernorm.weight", (hidden,))
        )
        # Block order is the contract with heads_creation, which reads [Q | K | V].
        rules.append(
            WeightRule.fuse(
                f"{param}/attention/qkv_linear/weight",
                (
                    TensorRef(f"{hf}.self_attn.q_proj.weight", (q_rows, hidden), transforms=(q_rope,)),
                    TensorRef(f"{hf}.self_attn.k_proj.weight", (kv_rows, hidden), transforms=(k_rope,)),
                    TensorRef(f"{hf}.self_attn.v_proj.weight", (kv_rows, hidden)),
                ),
            )
        )
        rules.append(
            WeightRule.one_to_one(
                f"{param}/attention/out_linear/weight", f"{hf}.self_attn.o_proj.weight", (hidden, q_rows)
            )
        )
        # Block order is the contract with swiglu_packed, which reads [gate | up].
        rules.append(
            WeightRule.fuse(
                f"{param}/mlp/w_gate_up/weight",
                (
                    TensorRef(f"{hf}.mlp.gate_proj.weight", (intermediate_size, hidden)),
                    TensorRef(f"{hf}.mlp.up_proj.weight", (intermediate_size, hidden)),
                ),
            )
        )
        rules.append(
            WeightRule.one_to_one(f"{param}/mlp/w2/weight", f"{hf}.mlp.down_proj.weight", (hidden, intermediate_size))
        )

    return HfSpec(
        rules=tuple(rules),
        patch_hf_config=partial(patch_hf_config, config),
        canonical_name=_canonical,
        ignored_key_suffixes=_NOT_WEIGHTS,
        tied_embeddings=("model.embed_tokens.weight", "lm_head.weight"),
        prepare_load=_prepare_load,
    )


def load_from_safetensors(
    model: AbstractModuleBase,
    safetensors_path: str | os.PathLike[str],
    *,
    ranks: Sequence[int] | None = None,
) -> LoadResult:
    """Load a HuggingFace Llama checkpoint into *model* via ``ttml.formats.hf.load``.

    Collective under ``tt-run`` unless *ranks* scopes the call (e.g. ``ranks=[0]`` when only rank 0 owns the model).
    """
    from ttml.formats import hf as hf_format

    return hf_format.load(model, safetensors_path, ranks=ranks)


def __getattr__(name: str) -> Any:
    if name == "LoadResult":
        from ttml.formats.hf import LoadResult

        return LoadResult
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__})
