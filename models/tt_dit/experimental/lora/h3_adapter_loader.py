# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""
Fuse-mode LoRA loader for ``MiniMaxH3Transformer3DModel``.

The device weights are already permuted/fused, and ``register_lora`` does not transform ``B``, so each
``B`` gets the same transforms here: ``rope_channel_permutation`` (Q/K), ``_interleave_heads`` (fused
``to_qkv``) and ``prepare_for_fused_swiglu`` (``ff1``; mandatory, since the mixin's swiglu guard misses it).

Scale is ``alpha / rank`` from a per-target ``.alpha`` tensor, else ``__metadata__`` (lightx2v Turbo),
else 1 -- never assume ``alpha == rank``. Unmapped keys raise. Dense edits (``.diff``, ``.diff_b``,
``.set_weight``) have no device form; the host merge reads them via :func:`iter_h3_dense_edits`.
"""
from __future__ import annotations

import hashlib
import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field

import torch
from loguru import logger
from safetensors import safe_open

from ...models.transformers.minimax_h3.attention_minimax_h3 import rope_channel_permutation
from ...utils.tensor import prepare_for_fused_swiglu
from .promote import promote_to_lora

_STRIP_PREFIXES = ("model.diffusion_model.", "diffusion_model.", "transformer.", "model.")

# PEFT (``.lora_A.default.weight``) and kohya (``lora_down``/``lora_up``) spellings.
_LOW_RANK_RE = re.compile(r"^(?P<base>.*)\.lora_(?P<slot>A|B|down|up)(?:\.[^.]+)?\.weight$")
_SLOT_MAP = {"A": "A", "down": "A", "B": "B", "up": "B"}

# FastVideo dense edits: suffix -> (checkpoint parameter suffix, kind).
_DENSE_SUFFIXES = {".diff": (".weight", "add"), ".diff_b": (".bias", "add"), ".set_weight": (".weight", "set")}
# Side-branch targets: the DiT blocks' q/k/v/out/ff linears; every other target merges on host.
_SIDE_RE = re.compile(r"^transformer_blocks\.\d+\.(attn\.to_[qkv]|attn\.to_out\.0|ff\.net\.0\.proj|ff\.net\.2)$")

_BLOCK_RE = re.compile(r"^(?P<stack>transformer_blocks|token_refiner\.refiner_blocks)\.(?P<idx>\d+)\.(?P<rest>.+)$")

_QKV_SUBS = {"attn.to_q": "q", "attn.to_k": "k", "attn.to_v": "v"}
_SINGLETONS = {
    "attn.to_out.0": ("attn", "to_out", None),
    "ff.net.0.proj": ("ff", "ff1", "swiglu"),
    "ff.net.2": ("ff", "ff2", None),
}

# Non-block targets; B needs no transform. `time_embedder` is fp32 (one `temb` feeds every block) but
# `register_lora` uploads bf16 A/B, so a device-side merge is bf16-rounded -- see `h3_host_deltas`.
_GLOBALS = {
    "time_embedder.linear_1": ("time_embedder", "linear_1"),
    "time_embedder.linear_2": ("time_embedder", "linear_2"),
}


@dataclass
class H3AdapterHandle:
    """Bank index per module path."""

    name: str
    indices: dict[str, int] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.indices)


def load_h3_adapter_into(
    transformer,
    path: str,
    *,
    scale: float = 1.0,
    name: str = "",
    host_prefixes: tuple[str, ...] = (),
) -> H3AdapterHandle:
    """Register one adapter file into ``transformer`` and bind it.

    ``scale`` multiplies the file's ``alpha / rank``. Targets under ``host_prefixes`` are skipped (see
    :func:`h3_host_deltas`).
    """
    name = name or path
    raw, metadata = _read(path)
    pairs, alphas = _collect_pairs(raw)
    if not pairs:
        raise RuntimeError(f"no LoRA-style keys (lora_A/lora_B, lora_down/lora_up) in {path}")

    file_alpha = _file_alpha(metadata)
    promoted = promote_to_lora(transformer)

    handle = H3AdapterHandle(name=name)
    bindings: list[tuple[object, int]] = []
    fused: dict[tuple[str, int], dict[str, dict[str, torch.Tensor]]] = {}
    unmapped: list[str] = []

    for base, ab in sorted(pairs.items()):
        if base.startswith(host_prefixes):
            continue
        if base in _GLOBALS:
            owner_name, attr = _GLOBALS[base]
            linear = getattr(getattr(transformer, owner_name), attr)
            eff = scale * _scale_of(base, ab, alphas, file_alpha)
            bank_idx = linear.register_lora(ab["A"], ab["B"], scale=eff, name=name)
            handle.indices[base] = bank_idx
            bindings.append((linear, bank_idx))
            continue
        target = _parse_target(base)
        if target is None:
            unmapped.append(base)
            continue
        stack, idx, leaf = target
        if leaf in _QKV_SUBS:
            fused.setdefault((stack, idx), {})[_QKV_SUBS[leaf]] = ab
            continue
        module, attr, transform = _SINGLETONS[leaf]
        owner = _resolve(transformer, stack, idx, module)
        linear = getattr(owner, attr)
        b = ab["B"]
        if transform == "swiglu":
            b = _pack_swiglu_rows(b)
        eff = scale * _scale_of(base, ab, alphas, file_alpha)
        bank_idx = linear.register_lora(ab["A"], b, scale=eff, name=name)
        handle.indices[f"{stack}.{idx}.{module}.{attr}"] = bank_idx
        bindings.append((linear, bank_idx))

    for (stack, idx), qkvs in sorted(fused.items()):
        attn = _resolve(transformer, stack, idx, "attn")
        bank_idx = _register_fused(attn, qkvs, scale, name, alphas, file_alpha, stack, idx)
        handle.indices[f"{stack}.{idx}.attn.to_qkv"] = bank_idx
        bindings.append((attn.to_qkv, bank_idx))

    if unmapped:
        sample = ", ".join(unmapped[:5])
        more = "" if len(unmapped) <= 5 else f" (+{len(unmapped) - 5} more)"
        roots = sorted({t.split(".")[0] for t in unmapped})
        absent = [r for r in roots if not hasattr(transformer, r)]
        detail = f"; {absent} is not a module on this transformer" if absent else ""
        raise RuntimeError(f"{len(unmapped)} adapter target(s) have no H3 destination: {sample}{more}{detail}")

    for linear, bank_idx in bindings:
        linear.bind_active(bank_idx)
    logger.info(f"{name}: bound {len(handle)} LoRA targets over {promoted} promoted linears")
    return handle


def h3_host_deltas(path: str, prefixes: tuple[str, ...], *, scale: float = 1.0) -> dict[str, torch.Tensor]:
    """fp32 ``scale * alpha / rank * B @ A`` per target under ``prefixes``, keyed ``<module>.weight``.

    For fp32 device weights, which ``register_lora``'s bf16 upload would round.
    """
    return dict(iter_h3_host_deltas(path, prefixes, scale=scale))


def iter_h3_host_deltas(
    path: str, prefixes: tuple[str, ...], *, scale: float = 1.0, keep: Callable[[str], bool] | None = None
) -> Iterator[tuple[str, torch.Tensor]]:
    """`h3_host_deltas` one target at a time, so only one dense delta is alive; `keep(module)` filters targets."""
    with safe_open(path, framework="pt", device="cpu") as handle:
        metadata = dict(handle.metadata() or {})
        raw = {
            key: handle.get_tensor(key)
            for key in handle.keys()
            if _strip_prefixes(key).startswith(prefixes)
            and _dense_target(_strip_prefixes(key)) is None
            and (keep is None or keep(_module_of(key)))
        }
    pairs, alphas = _collect_pairs(raw)
    file_alpha = _file_alpha(metadata)
    for base, ab in sorted(pairs.items()):
        yield f"{base}.weight", scale * _scale_of(base, ab, alphas, file_alpha) * (ab["B"].float() @ ab["A"].float())


def iter_h3_dense_edits(path: str, prefixes: tuple[str, ...]) -> Iterator[tuple[str, str, torch.Tensor]]:
    """``(checkpoint_key, kind, tensor)`` per dense edit under ``prefixes``; ``kind`` is ``"add"`` or ``"set"``.

    Unscaled: the file applies them after the LoRA delta at full weight.
    """
    with safe_open(path, framework="pt", device="cpu") as handle:
        for key in handle.keys():
            stripped = _strip_prefixes(key)
            target = _dense_target(stripped)
            if target is not None and stripped.startswith(prefixes):
                yield *target, handle.get_tensor(key)


def _dense_target(key: str) -> tuple[str, str] | None:
    for suffix, (param, kind) in _DENSE_SUFFIXES.items():
        if key.endswith(suffix):
            return key[: -len(suffix)] + param, kind
    return None


def is_side_target(module: str) -> bool:
    """Whether `module` runs as a side branch (not merged) when an adapter runs unmerged."""
    return _SIDE_RE.match(module) is not None


def h3_side_rank(path: str) -> int:
    """The one rank of the side-branch targets, from the file header; a multiple of the tile width."""
    with safe_open(path, framework="pt", device="cpu") as handle:
        ranks = set()
        for key in handle.keys():
            match = _LOW_RANK_RE.match(_strip_prefixes(key))
            if match and _SLOT_MAP[match.group("slot")] == "A" and is_side_target(match.group("base")):
                ranks.add(handle.get_slice(key).get_shape()[0])
    if len(ranks) != 1 or next(iter(ranks)) % 32:
        raise ValueError(f"{path}: side-branch targets need one rank that is a multiple of 32, got {sorted(ranks)}")
    return ranks.pop()


def h3_side_tensors(path: str, *, scale: float = 1.0) -> dict[str, torch.Tensor]:
    """The side-branch targets as `<module>.lora_A.weight` / `<module>.lora_B.weight`, B scaled by
    `scale * alpha / rank` (so the model applies `y = W x + B (A x)` with no further scale)."""
    with safe_open(path, framework="pt", device="cpu") as handle:
        metadata = dict(handle.metadata() or {})
        raw = {key: handle.get_tensor(key) for key in handle.keys() if is_side_target(_module_of(key))}
    pairs, alphas = _collect_pairs(raw)
    file_alpha = _file_alpha(metadata)
    out = {}
    for base, ab in sorted(pairs.items()):
        out[f"{base}.lora_A.weight"] = ab["A"]
        out[f"{base}.lora_B.weight"] = scale * _scale_of(base, ab, alphas, file_alpha) * ab["B"].float()
    return out


def zero_side_pairs(state: dict[str, torch.Tensor], rank: int) -> int:
    """Add zero `lora_A` / `lora_B` for each side-target weight in `state` the adapter leaves out (the blocks run the
    side branch on all of them); returns how many."""
    added = 0
    for key in [key for key in state if key.endswith(".weight")]:
        module = key[: -len(".weight")]
        if is_side_target(module) and f"{module}.lora_A.weight" not in state:
            out, inp = state[key].shape
            state[f"{module}.lora_A.weight"] = torch.zeros(rank, inp, dtype=torch.bfloat16)
            state[f"{module}.lora_B.weight"] = torch.zeros(out, rank)
            added += 1
    return added


def round_bf16_stochastic(tensor: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    bits = tensor.float().contiguous().view(torch.int32)
    noise = torch.randint(0, 1 << 16, bits.shape, dtype=torch.int32, generator=generator)
    return ((bits + noise) & ~0xFFFF).view(torch.float32).to(torch.bfloat16)


def file_digest(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(1 << 24):
            digest.update(chunk)
    return digest.hexdigest()


def _read(path: str) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
    with safe_open(path, framework="pt", device="cpu") as handle:
        return {key: handle.get_tensor(key) for key in handle.keys()}, dict(handle.metadata() or {})


def _file_alpha(metadata: dict[str, str]) -> float | None:
    """File-level alpha from ``__metadata__`` (diffusers publishes)."""
    raw = metadata.get("alpha") or metadata.get("training_alpha") or metadata.get("lora_alpha")
    return None if raw is None else float(raw)


def _collect_pairs(raw: dict[str, torch.Tensor]):
    pairs: dict[str, dict[str, torch.Tensor]] = {}
    alphas: dict[str, float] = {}
    rejected: list[str] = []
    for key, tensor in raw.items():
        stripped = _strip_prefixes(key)
        match = _LOW_RANK_RE.match(stripped)
        if match:
            pairs.setdefault(match.group("base"), {})[_SLOT_MAP[match.group("slot")]] = tensor
            continue
        if stripped.endswith(".alpha"):
            alphas[stripped[: -len(".alpha")]] = float(tensor.item())
            continue
        rejected.append(key)
    if rejected:
        sample = ", ".join(rejected[:5])
        raise RuntimeError(f"{len(rejected)} key(s) match no LoRA convention: {sample}")
    incomplete = [base for base, ab in pairs.items() if {"A", "B"} - set(ab)]
    if incomplete:
        raise RuntimeError(f"{len(incomplete)} half pair(s), e.g. {incomplete[0]}")
    return pairs, alphas


def _module_of(key: str) -> str:
    """The target module a file key belongs to (the stripped key itself when it follows no convention)."""
    stripped = _strip_prefixes(key)
    match = _LOW_RANK_RE.match(stripped)
    if match:
        return match.group("base")
    return stripped[: -len(".alpha")] if stripped.endswith(".alpha") else stripped


def _strip_prefixes(key: str) -> str:
    for prefix in _STRIP_PREFIXES:
        if key.startswith(prefix):
            return key[len(prefix) :]
    return key


def _parse_target(base: str) -> tuple[str, int, str] | None:
    match = _BLOCK_RE.match(base)
    if match is None:
        return None
    leaf = match.group("rest")
    if leaf not in _QKV_SUBS and leaf not in _SINGLETONS:
        return None
    return match.group("stack"), int(match.group("idx")), leaf


def _resolve(transformer, stack: str, idx: int, module: str):
    blocks = (
        transformer.transformer_blocks if stack == "transformer_blocks" else transformer.token_refiner.refiner_blocks
    )
    return getattr(blocks[idx], module)


def _scale_of(base: str, ab: dict[str, torch.Tensor], alphas: dict[str, float], file_alpha: float | None) -> float:
    rank = ab["A"].shape[0]
    alpha = alphas.get(base, file_alpha)
    return 1.0 if alpha is None else alpha / rank


def _register_fused(attn, qkvs, scale, name, alphas, file_alpha, stack, idx) -> int:
    missing = [slot for slot in ("q", "k", "v") if slot not in qkvs]
    if missing:
        raise RuntimeError(f"{stack}.{idx}.attn is missing {missing}; q/k/v share one to_qkv and must arrive together")

    ranks = {qkvs[slot]["A"].shape[0] for slot in ("q", "k", "v")}
    if len(ranks) != 1:
        raise ValueError(f"{stack}.{idx}.attn: q/k/v ranks disagree {sorted(ranks)}")
    rank = ranks.pop()

    perm = rope_channel_permutation(attn.head_dim, attn.rotary_dim)
    a_fused = torch.cat([qkvs[slot]["A"] for slot in ("q", "k", "v")], dim=0)

    # Block-diagonal B over the stacked rank. Per-source alpha/rank is folded into each block, since one
    # register_lora scale would apply to_q's alpha to k and v too.
    padded = []
    for position, slot in enumerate(("q", "k", "v")):
        b = qkvs[slot]["B"]
        if slot in ("q", "k"):
            b = _permute_rotary_rows(b, attn.num_heads, attn.head_dim, perm)
        b = b * _scale_of(f"{stack}.{idx}.attn.to_{slot}", qkvs[slot], alphas, file_alpha)
        block = torch.zeros(attn.inner_dim, 3 * rank, dtype=b.dtype)
        block[:, position * rank : (position + 1) * rank] = b
        padded.append(block)
    b_fused = _interleave_heads_rows(
        padded, attn.n_local_heads, attn.head_dim, attn.parallel_config.tensor_parallel.factor
    )

    return attn.to_qkv.register_lora(a_fused, b_fused, scale=scale, name=name)


def _permute_rotary_rows(tensor: torch.Tensor, num_heads: int, head_dim: int, perm: torch.Tensor) -> torch.Tensor:
    """Mirror of `_permute_rotary`: reorder each head's output channels. `tensor` is [num_heads*head_dim, C]."""
    return tensor.reshape(num_heads, head_dim, -1)[:, perm].reshape(tensor.shape)


def _interleave_heads_rows(tensors, n_local_heads: int, head_dim: int, n_dev: int) -> torch.Tensor:
    """Mirror of `MiniMaxH3Attention._prepare_torch_state._interleave_heads` on the row (out) axis."""
    transposed = [t.T for t in tensors]
    reshaped = [t.reshape(t.shape[0], n_dev, n_local_heads, head_dim) for t in transposed]
    merged = torch.cat(reshaped, dim=2)
    merged = merged.reshape(merged.shape[0], -1)
    return merged.T


def _pack_swiglu_rows(tensor: torch.Tensor) -> torch.Tensor:
    """Mirror of `ColParallelLinear._prepare_torch_state`'s swiglu packing on the row (out) axis."""
    return prepare_for_fused_swiglu(tensor.T, ndev=1).T
