# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""HuggingFace GPT-2 conversion spec (backing ``NanoGPT.hf_spec``) for the Python NanoGPT model.

GPT-2 uses Conv1D layers, which store weights as ``[in, out]`` where a linear layer holds ``[out, in]``, modeled with
declarative :class:`~ttml.formats.Transpose`. The spec names base weights with ``GPT2LMHeadModel.save_pretrained``'s
``transformer.`` prefix (``transformer.h.0.attn.c_attn.weight``) so both tied and untied exports load cleanly in
``transformers`` v4 and v5; the loader also accepts unprefixed hub checkpoints (``h.0.attn.c_attn.weight``).

Note: ``positional_embedding_type="fixed"`` models store a non-trainable sinusoidal tensor rather than a parameter or
buffer; loading a GPT-2 checkpoint ignores ``wpe.weight`` (reported in ``LoadResult.unused``), while exporting to HF
GPT-2 format is refused because ``GPT2LMHeadModel`` has no fixed sinusoidal positional mode.
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Sequence, Set as AbstractSet
from functools import partial
from typing import TYPE_CHECKING, Any

from .. import WeightTyingType

if TYPE_CHECKING:
    from ttml.formats import WeightRule
    from ttml.formats.hf import HfCheckpoint, HfLoadPlan, HfSpec, LoadResult
    from ttml.modules import AbstractModuleBase

    from . import NanoGPTConfig

__all__ = [
    "load_from_safetensors",
    "load_gpt2_from_safetensors",
    "patch_hf_config",
]

_PREFIX = "transformer."
_ROOT_ANCHOR = "/ln_f_gamma"
_DEFAULT_ROOT = "NanoGPT"
_VALID_POS_TYPES = ("trainable", "fixed")


def _validate_pos_type(config: NanoGPTConfig) -> str:
    pos_type = config.positional_embedding_type
    if pos_type not in _VALID_POS_TYPES:
        raise ValueError(f"NanoGPTConfig.positional_embedding_type must be one of {_VALID_POS_TYPES}, got {pos_type!r}")
    return pos_type


def _canonical_name(name: str) -> str:
    if name == "lm_head.weight" or name.startswith(_PREFIX):
        return name
    return f"{_PREFIX}{name}"


def _build_rules_for_root(
    config: NanoGPTConfig,
    resolved_root: str,
    names: AbstractSet[str] | None,
    *,
    vocab_size: int | None = None,
) -> tuple[WeightRule, ...]:
    from ttml.formats import Transpose, WeightRule
    from ttml.formats.hf import resolve_tied_name

    pos_type = _validate_pos_type(config)
    n = config.n_embd
    vocab = config.vocab_size if vocab_size is None else vocab_size
    tr_t = (Transpose(),)

    rules: list[WeightRule] = []
    if config.weight_tying == WeightTyingType.Enabled:
        tied = resolve_tied_name(resolved_root, names)
        rules.append(WeightRule.one_to_one(tied, f"{_PREFIX}wte.weight", (vocab, n)))
    else:
        rules.append(WeightRule.one_to_one(f"{resolved_root}/tok_emb/weight", f"{_PREFIX}wte.weight", (vocab, n)))
        rules.append(WeightRule.one_to_one(f"{resolved_root}/fc/weight", "lm_head.weight", (vocab, n)))
    if pos_type == "trainable":
        rules.append(
            WeightRule.one_to_one(f"{resolved_root}/pos_emb/weight", f"{_PREFIX}wpe.weight", (config.block_size, n))
        )
    rules.append(WeightRule.one_to_one(f"{resolved_root}/ln_f_gamma", f"{_PREFIX}ln_f.weight", (n,)))
    if config.bias:
        rules.append(WeightRule.one_to_one(f"{resolved_root}/ln_f_beta", f"{_PREFIX}ln_f.bias", (n,)))
    for i in range(config.n_layer):
        p, hf = f"{resolved_root}/blocks/{i}", f"{_PREFIX}h.{i}"
        rules.append(WeightRule.one_to_one(f"{p}/ln1/gamma", f"{hf}.ln_1.weight", (n,)))
        rules.append(WeightRule.one_to_one(f"{p}/ln2/gamma", f"{hf}.ln_2.weight", (n,)))
        rules.append(
            WeightRule.one_to_one(
                f"{p}/attention/qkv_linear/weight", f"{hf}.attn.c_attn.weight", (n, 3 * n), transforms=tr_t
            )
        )
        rules.append(
            WeightRule.one_to_one(
                f"{p}/attention/out_linear/weight", f"{hf}.attn.c_proj.weight", (n, n), transforms=tr_t
            )
        )
        rules.append(WeightRule.one_to_one(f"{p}/mlp/fc1/weight", f"{hf}.mlp.c_fc.weight", (n, 4 * n), transforms=tr_t))
        rules.append(
            WeightRule.one_to_one(f"{p}/mlp/fc2/weight", f"{hf}.mlp.c_proj.weight", (4 * n, n), transforms=tr_t)
        )
        rules.append(WeightRule.one_to_one(f"{p}/attention/qkv_linear/bias", f"{hf}.attn.c_attn.bias", (3 * n,)))
        rules.append(WeightRule.one_to_one(f"{p}/attention/out_linear/bias", f"{hf}.attn.c_proj.bias", (n,)))
        rules.append(WeightRule.one_to_one(f"{p}/mlp/fc1/bias", f"{hf}.mlp.c_fc.bias", (4 * n,)))
        rules.append(WeightRule.one_to_one(f"{p}/mlp/fc2/bias", f"{hf}.mlp.c_proj.bias", (n,)))
        if config.bias:
            rules.append(WeightRule.one_to_one(f"{p}/ln1/beta", f"{hf}.ln_1.bias", (n,)))
            rules.append(WeightRule.one_to_one(f"{p}/ln2/beta", f"{hf}.ln_2.bias", (n,)))
    return tuple(rules)


def _build_rules(
    config: NanoGPTConfig,
    parameter_names: Iterable[str] | None = None,
    root: str | None = None,
    *,
    vocab_size: int | None = None,
) -> tuple[WeightRule, ...]:
    from ttml.formats import resolve_root

    resolved_root, names = resolve_root(parameter_names, root, anchor=_ROOT_ANCHOR, default=_DEFAULT_ROOT)
    return _build_rules_for_root(config, resolved_root, names, vocab_size=vocab_size)


def _reject_fixed_pos_export() -> None:
    raise ValueError(
        "HF GPT2LMHeadModel has no fixed sinusoidal positional embedding mode; "
        "cannot export NanoGPT with positional_embedding_type='fixed'"
    )


def _reject_bias_false_export() -> None:
    raise ValueError("HF GPT2LMHeadModel requires LayerNorm biases; cannot export NanoGPT with bias=False")


def _check_export_compat(config: NanoGPTConfig) -> None:
    if _validate_pos_type(config) == "fixed":
        _reject_fixed_pos_export()
    if not config.bias:
        _reject_bias_false_export()


def patch_hf_config(config: NanoGPTConfig, hf_config: dict[str, Any]) -> None:
    """Keep a copied GPT-2 ``config.json`` consistent with the exported NanoGPT weights."""
    from ttml.formats.hf import sync_tie_word_embeddings

    _check_export_compat(config)
    src_vocab = hf_config.get("vocab_size")
    if isinstance(src_vocab, int) and not isinstance(src_vocab, bool) and src_vocab < config.vocab_size:
        raise ValueError(
            f"cannot export NanoGPT with vocab_size={config.vocab_size} over a source checkpoint of "
            f"vocab_size={src_vocab}: zero-padded LM-head rows would be exported as real tokens with logit 0; "
            f"build NanoGPT with vocab_size={src_vocab} instead"
        )
    # GPT-2 defaults tie_word_embeddings=True when omitted.
    sync_tie_word_embeddings(config.weight_tying == WeightTyingType.Enabled, hf_config, default=True)
    if hf_config.get("n_positions", 1024) != config.block_size:
        hf_config["n_positions"] = config.block_size
    if "n_ctx" in hf_config and hf_config["n_ctx"] != config.block_size:
        hf_config["n_ctx"] = config.block_size
    for key, value in (
        ("vocab_size", config.vocab_size),
        ("n_embd", config.n_embd),
        ("n_layer", config.n_layer),
        ("n_head", config.n_head),
    ):
        if hf_config.get(key) != value:
            hf_config[key] = value
    if hf_config.get("n_inner") not in (None, 4 * config.n_embd):
        hf_config["n_inner"] = 4 * config.n_embd


def _prepare_load(
    config: NanoGPTConfig,
    root: str | None,
    checkpoint: HfCheckpoint,
    parameter_names: AbstractSet[str],
    _spec: HfSpec,
) -> HfLoadPlan:
    from ttml.formats import resolve_root
    from ttml.formats.hf import HfLoadPlan, check_parameter_coverage

    wte_name = f"{_PREFIX}wte.weight"
    wpe_name = f"{_PREFIX}wpe.weight"

    if not parameter_names:
        raise RuntimeError("model has no parameters; cannot infer root prefix")
    resolved_root, resolved_names = resolve_root(parameter_names, root, anchor=_ROOT_ANCHOR, default=_DEFAULT_ROOT)
    pos_key = f"{resolved_root}/pos_emb/weight"

    if wte_name not in checkpoint.names:
        raise RuntimeError("no wte.weight; is this a GPT-2 checkpoint?")
    wte_shape = checkpoint.shape(wte_name)
    if len(wte_shape) != 2:
        raise RuntimeError(f"wte.weight: expected a 2-D tensor, got shape {list(wte_shape)}")
    vocab = wte_shape[0]
    if vocab <= 0:
        raise RuntimeError(f"wte.weight: expected a positive vocab size, got shape {list(wte_shape)}")
    if vocab > config.vocab_size:
        raise RuntimeError(f"the checkpoint's vocab of {vocab} does not fit the model's vocab_size {config.vocab_size}")
    if not config.bias:
        shipped_ln_biases = sorted(
            name for name in checkpoint.names if name.endswith((".ln_f.bias", ".ln_1.bias", ".ln_2.bias"))
        )
        if shipped_ln_biases:
            raise RuntimeError(
                f"NanoGPT has bias=False (no LayerNorm betas), but the checkpoint ships {len(shipped_ln_biases)} "
                f"LayerNorm bias tensor(s) (e.g. {shipped_ln_biases[0]}); set bias=True to load it."
            )

    resolved_rules = _build_rules_for_root(config, resolved_root, resolved_names, vocab_size=vocab)
    check_parameter_coverage(parameter_names, resolved_rules, model_name="NanoGPT")
    mapped_ttml = {ref.name for rule in resolved_rules for ref in rule.ttml.tensors}
    slice_rows: list[str] = []
    if pos_key in mapped_ttml and wpe_name in checkpoint.names:
        wpe_shape = checkpoint.shape(wpe_name)
        if len(wpe_shape) != 2 or wpe_shape[1] != config.n_embd:
            raise RuntimeError(
                f"wpe.weight: has shape {list(wpe_shape)}; "
                f"the model's config implies [>= {config.block_size}, {config.n_embd}]"
            )
        positions = wpe_shape[0]
        if positions < config.block_size:
            raise RuntimeError(f"wpe.weight has {positions} positions, fewer than the model's block_size")
        if positions > config.block_size:
            slice_rows.append(pos_key)

    allow_row_padding = (
        tuple(k for k in (f"{resolved_root}/tok_emb/weight", f"{resolved_root}/fc/weight") if k in mapped_ttml)
        if vocab < config.vocab_size
        else ()
    )
    return HfLoadPlan(
        rules=resolved_rules,
        allow_row_padding=allow_row_padding,
        slice_rows=slice_rows,
    )


def _build_hf_spec(
    config: NanoGPTConfig,
    parameter_names: Iterable[str] | None = None,
    root: str | None = None,
) -> HfSpec:
    """Build the declarative HuggingFace conversion spec for a NanoGPT configured by *config*."""
    from ttml.formats.hf import HfSpec

    wte_name = f"{_PREFIX}wte.weight"
    pos_type = _validate_pos_type(config)
    check_export = partial(_check_export_compat, config) if (pos_type == "fixed" or not config.bias) else None
    return HfSpec(
        rules=_build_rules(config, parameter_names, root=root),
        patch_hf_config=partial(patch_hf_config, config),
        canonical_name=_canonical_name,
        ignored_key_suffixes=(".attn.bias", ".attn.masked_bias"),
        aliases={"lm_head.weight": wte_name},
        tied_embeddings=(wte_name, "lm_head.weight"),
        prepare_load=partial(_prepare_load, config, root),
        check_export=check_export,
    )


def load_from_safetensors(
    model: AbstractModuleBase,
    safetensors_path: str | os.PathLike[str],
    config: NanoGPTConfig | None = None,
    *,
    ranks: Sequence[int] | None = None,
) -> LoadResult:
    """Load HuggingFace GPT-2 ``.safetensors`` weights into a Python NanoGPT model, through ``ttml.formats.hf.load``.

    Collective under ``tt-run`` unless *ranks* scopes the call (e.g. ``ranks=[0]`` when only rank 0 owns the model).
    """
    from ttml.formats import hf

    if config is None:
        return hf.load(model, safetensors_path, ranks=ranks)
    return hf.load(model, safetensors_path, spec=partial(_build_hf_spec, config), ranks=ranks)


load_gpt2_from_safetensors = load_from_safetensors
