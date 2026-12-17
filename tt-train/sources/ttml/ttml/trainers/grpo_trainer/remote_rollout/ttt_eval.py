# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""pass@k eval of HuggingFace checkpoints on TTTRolloutSampler."""

from __future__ import annotations

import gc
import os
import tempfile
from math import comb
from typing import Any, Callable, List, Sequence, Tuple
from unittest import mock

import ttnn
from ttml.common.utils import get_tt_metal_runtime_root
from ttml.datasets.gsm8k import (
    ANSWER_CLOSE,
    ANSWER_OPEN,
    FORMAT_RE,
    THINK_CLOSE,
    THINK_OPEN,
    extract_last_number,
    extract_tag_answer,
)

from .ttt_presets import bf16_attn_bfp8_mlp_optimizations, stop_and_pad
from .ttt_rollout_sampler import TTTRolloutSampler

TAGS = (THINK_OPEN, THINK_CLOSE, ANSWER_OPEN, ANSWER_CLOSE)
TOP_K = 32


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k estimator (Chen et al. 2021, eq. 1)."""
    if n - c < k:
        return 1.0
    return 1.0 - comb(n - c, k) / comb(n, k)


def score_sample(text: str, gold: str) -> dict:
    return {
        "correct_answer": gold in (extract_tag_answer(text), extract_last_number(text)),
        "tags_present": all(t in text for t in TAGS),
        "tags_exactly_once": all(text.count(t) == 1 for t in TAGS),
        "format_regex": bool(FORMAT_RE.search(text)),
    }


CRITERIA: Tuple[Tuple[str, Callable[[dict], bool]], ...] = (
    ("correct answer", lambda s: s["correct_answer"]),
    ("tags present", lambda s: s["tags_present"]),
    ("tags exactly once", lambda s: s["tags_exactly_once"]),
    ("format-regex", lambda s: s["format_regex"]),
)


def generate_on_tt(
    model_path: str,
    prompts: Sequence[Sequence[int]],
    *,
    n_samples: int,
    max_new_tokens: int,
    temperature: float,
    max_batch_size: int,
    max_seq_len: int,
    mesh_shape: Sequence[int],
    **sampler_kwargs: Any,
) -> List[List[List[int]]]:
    """Return ``completions[q][s]`` for one checkpoint, on a fresh sampler, mesh and tensor cache."""
    cache_root = os.path.join(get_tt_metal_runtime_root(), "generated", "tt-train")
    os.makedirs(cache_root, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache_root) as tmp, mock.patch.dict(os.environ, {"TT_CACHE_PATH": tmp}):
        mesh = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(*mesh_shape), offset=ttnn.MeshCoordinate(0, 0))
        sampler = None
        try:
            stop_ids, pad_id = stop_and_pad(model_path)
            sampler = TTTRolloutSampler(
                mesh_device=mesh,
                model_source=model_path,
                max_batch_size=max_batch_size,
                max_seq_len=max_seq_len,
                instruct=True,
                optimizations=bf16_attn_bfp8_mlp_optimizations,
                stop_token_ids=stop_ids,
                pad_token_id=pad_id,
                completions_per_prompt=n_samples,
                max_completion_length=max_new_tokens,
                temperature=temperature,
                top_k=TOP_K,
                dummy_weights=False,
                **sampler_kwargs,
            )
            completions = sampler.generate([list(p) for p in prompts]).completions
            return [completions[i : i + n_samples] for i in range(0, len(completions), n_samples)]
        finally:
            if sampler is not None:
                sampler.close()
            sampler = None
            gc.collect()
            ttnn.close_mesh_device(mesh)


def parse_models(entries: Sequence[str]) -> List[Tuple[str, str]]:
    """``path=display_name``; the display name defaults to the path."""
    return [tuple(s.strip() for s in e.split("=", 1)) if "=" in e else (e, e) for e in entries]


def print_tables(
    rows: List[Tuple[str, List[List[List[bool]]]]], ks: Sequence[int], temperature: float, criteria=CRITERIA
) -> None:
    """``rows[i] = (display, hits)`` with ``hits[criterion][question][sample]``."""
    header = "".join(f"{'pass@' + str(k):>9}" for k in ks)
    width = max((len(r[0]) for r in rows), default=10) + 2
    for crit_i, (crit_name, _) in enumerate(criteria):
        print(f"\n{crit_name} (T={temperature}, top-k {TOP_K})")
        print(f"  {'checkpoint':<{width}}" + header)
        for display, hits in rows:
            per_question = hits[crit_i]
            n = len(per_question[0]) if per_question else 0
            correct = [sum(q) for q in per_question]
            cells = "".join(
                f"{100 * sum(pass_at_k(n, c, k) for c in correct) / max(len(correct), 1):>8.1f}%" for k in ks
            )
            print(f"  {display:<{width}}{cells}")
