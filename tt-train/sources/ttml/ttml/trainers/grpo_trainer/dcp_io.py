# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Distributed checkpointing (DCP) save/resume helpers for GRPOTrainer.

Wraps ``ttml.distributed_checkpointing`` to save and restore:
  * policy model weights (or adapter weights only when LoRA + ``trainable_only``)
  * optimizer state (including moments & step counter)
  * LR scheduler state (via ``scheduler.get_state_dict`` / ``set_state_dict``)
  * rollout prompt-batch cursor (via ``dataloader.get_state_dict`` / ``set_state_dict``)
  * all 5 RNG streams (``ttml``, ``ttml.init``, Python, NumPy, PyTorch)

When running multi-rank MPI GRPO (``ttt_remote_sync`` / ``ttt_remote_async``),
passes ``ranks=[0]`` so trainer rank 0 checkpoints without blocking on the
rollout rank.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import ttml.distributed_checkpointing as dcp

from ttml.modules.lora import LoraModel

DCP_STATE_SUBDIR = "state"
_STEP_DIR_RE = re.compile(r"^grpo_step_(\d+)$")


def resolve_dcp_ranks(config: Any) -> Optional[List[int]]:
    """Determine ``ranks=`` for ``dcp.save`` / ``dcp.load`` under multi-rank MPI GRPO.

    In ``ttt_remote_sync`` / ``ttt_remote_async`` jobs, MPI world contains both
    the trainer rank (rank 0) and the rollout rank (rank 1). Passing ``ranks=[0]``
    lets DCP run over the trainer-only sub-communicator without blocking on
    rank 1. In non-MPI backends (``ttml_in_process_sync``, ``http_remote_sync``,
    ``http_remote_async``), returns ``None`` (all ranks in the current context).
    """
    backend = getattr(config, "backend", None)
    if getattr(backend, "transport", None) == "mpi":
        return [0]
    return None


def _stateful(obj: Any) -> Any:
    """Return ``obj`` if it exposes ``get_state_dict`` and ``set_state_dict``, else ``None``."""
    if obj is not None and hasattr(obj, "get_state_dict") and hasattr(obj, "set_state_dict"):
        return obj
    return None


def _is_rank0() -> bool:
    """Return True on rank 0 (or whenever no distributed context is initialized)."""
    try:
        import ttml

        ctx = ttml.autograd.AutoContext.get_instance()
        if not ctx.is_distributed_context_initialized():
            return True
        return int(ctx.get_distributed_context().rank()) == 0
    except Exception:  # noqa: BLE001
        return True


def _json_safe(value: Any) -> Any:
    """Best-effort JSON-safe conversion for GRPOConfig metadata stored in the DCP header."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    try:
        return _json_safe(asdict(value))
    except TypeError:
        return str(value)


def resolve_state_dir(ckpt_dir: str | os.PathLike) -> Path:
    """Return the DCP ``state/`` directory inside ``ckpt_dir`` (or ``ckpt_dir`` itself if it is already a DCP dir)."""
    p = Path(ckpt_dir)
    if (p / DCP_STATE_SUBDIR).is_dir():
        return p / DCP_STATE_SUBDIR
    return p


def is_dcp_checkpoint_dir(ckpt_dir: str | os.PathLike) -> bool:
    """Return True if ``ckpt_dir`` contains a complete DCP ``state/`` directory (or is one)."""
    p = Path(ckpt_dir)
    if not p.is_dir():
        return False
    state_dir = p / DCP_STATE_SUBDIR
    if state_dir.is_dir() and dcp.is_complete(str(state_dir)):
        return True
    return dcp.is_complete(str(p))


def find_latest_grpo_checkpoint(output_dir: str | os.PathLike) -> Optional[str]:
    """Return the newest complete GRPO DCP checkpoint directory under ``<output_dir>/checkpoints``, or ``None``."""
    ckpts_root = Path(output_dir) / "checkpoints"
    if not ckpts_root.is_dir():
        return None
    candidates: List[tuple[int, Path]] = []
    for entry in ckpts_root.iterdir():
        if not entry.is_dir():
            continue
        m = _STEP_DIR_RE.match(entry.name)
        if m is None:
            continue
        state_dir = entry / DCP_STATE_SUBDIR
        if state_dir.is_dir() and dcp.is_complete(str(state_dir)):
            candidates.append((int(m.group(1)), entry))
    if not candidates:
        return None
    candidates.sort(key=lambda pair: pair[0])
    return str(candidates[-1][1])


def save_dcp_checkpoint(
    model: Any,
    step: int,
    output_dir: str,
    *,
    tokenizer: Any = None,
    grpo_config: Any = None,
    optimizer: Any = None,
    lr_scheduler: Any = None,
    rollout_batch_source: Any = None,
    model_source: Optional[str] = None,
    learning_rate: Optional[float] = None,
) -> str:
    """Save a full, exact-resumable GRPO checkpoint using ``ttml.distributed_checkpointing``.

    Writes DCP state into ``<output_dir>/checkpoints/grpo_step_<step>/state/``
    alongside HF config, tokenizer, ``generation_config.json``, and
    ``timestamp.txt``. Returns the checkpoint directory path.
    """
    ckpt_dir = Path(output_dir) / "checkpoints" / f"grpo_step_{step}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    state_dir = ckpt_dir / DCP_STATE_SUBDIR

    is_lora = isinstance(model, LoraModel)
    lr_val = _json_safe(float(learning_rate)) if learning_rate is not None else None
    header: Dict[str, Any] = {
        "step": int(step),
        "global_step": int(step),
        "learning_rate": lr_val,
        "model_source": model_source,
        "peft_enabled": is_lora,
        "grpo_config": _json_safe(grpo_config) if grpo_config is not None else None,
    }

    save_kwargs: Dict[str, Any] = {
        "model": model,
        "optimizer": optimizer,
        "scheduler": _stateful(lr_scheduler),
        "dataloader": _stateful(rollout_batch_source),
        "header": header,
        "rng": True,
        "overwrite": True,
        "trainable_only": is_lora,
    }
    ranks = resolve_dcp_ranks(grpo_config) if grpo_config is not None else None
    if ranks is not None:
        save_kwargs["ranks"] = ranks

    dcp.save(str(state_dir), **save_kwargs)

    if _is_rank0():
        if model_source:
            try:
                from transformers import AutoConfig

                hf_config = AutoConfig.from_pretrained(model_source)
                hf_config.save_pretrained(ckpt_dir)
            except Exception as exc:
                logging.warning("Could not save HF config for %s: %s", model_source, exc)

        if tokenizer is not None:
            tokenizer.save_pretrained(ckpt_dir)

        if grpo_config is not None:
            gen_config: Dict[str, Any] = {
                "temperature": grpo_config.temperature,
                "max_new_tokens": grpo_config.max_completion_length,
            }
            if tokenizer is not None:
                gen_config["eos_token_id"] = tokenizer.eos_token_id
                gen_config["pad_token_id"] = tokenizer.pad_token_id
            with open(ckpt_dir / "generation_config.json", "w", encoding="utf-8") as f:
                json.dump(gen_config, f, indent=2)

        with open(ckpt_dir / "timestamp.txt", "w", encoding="utf-8") as f:
            f.write(datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC\n"))

    return str(ckpt_dir)


def load_dcp_checkpoint(
    ckpt_dir: str | os.PathLike,
    *,
    model: Any,
    optimizer: Any = None,
    lr_scheduler: Any = None,
    rollout_batch_source: Any = None,
    grpo_config: Any = None,
    strict: bool = True,
) -> Dict[str, Any]:
    """Restore model, optimizer, LR scheduler, prompt-batch cursor, and all RNGs from a GRPO DCP checkpoint.

    Returns the saved ``header`` dict (including ``step`` / ``global_step``).
    """
    state_dir = resolve_state_dir(ckpt_dir)
    is_lora = isinstance(model, LoraModel)

    load_kwargs: Dict[str, Any] = {
        "model": model,
        "optimizer": optimizer,
        "scheduler": _stateful(lr_scheduler),
        "dataloader": _stateful(rollout_batch_source),
        "rng": True,
        "strict": strict,
        "trainable_only": is_lora,
    }
    ranks = resolve_dcp_ranks(grpo_config) if grpo_config is not None else None
    if ranks is not None:
        load_kwargs["ranks"] = ranks

    result = dcp.load(str(state_dir), **load_kwargs)
    return dict(result.header or {})
