# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Distributed checkpointing (DCP) save/resume helpers for GRPOTrainer (#69969).

Wraps ``ttml.distributed_checkpointing`` to save and restore:
  * policy model weights (or adapter weights only when LoRA + ``trainable_only``)
  * optimizer state (including moments & step counter)
  * LR scheduler state (via ``scheduler.get_state_dict`` / ``set_state_dict``)
  * rollout prompt-batch cursor (via ``dataloader.get_state_dict`` / ``set_state_dict``)
  * all 5 RNG streams (``ttml``, ``ttml.init``, Python, NumPy, PyTorch)

Integrates cleanly with Andy's sub-communicator ``ranks=`` support (PR #67866):
when running multi-rank MPI GRPO (``ttt_remote_sync`` / ``ttt_remote_async``),
passes ``ranks=[0]`` so trainer rank 0 checkpoints without hanging on the idle
rollout rank.
"""

from __future__ import annotations

import inspect
import json
import logging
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


class _TrainableDcpModelView:
    """Adapter presenting only ``requires_grad=True`` parameters to DCP while preserving ``named_modules()``.

    Used for ``LoraModel`` when ``ttml.distributed_checkpointing`` does not yet expose
    a native ``trainable_only=`` flag (#68109): DCP writes and loads only the trainable
    adapter weights under their exact ``model/<fqn>`` keys, leaving frozen base weights
    untouched on disk and in DRAM.
    """

    def __init__(self, model: Any) -> None:
        self._model = model

    def parameters(self) -> Any:
        import ttml

        trainable = ttml.NamedParameters()
        for name, tensor in self._model.parameters().items():
            if tensor.get_requires_grad():
                trainable[name] = tensor
        return trainable

    def named_modules(self) -> Any:
        return self._model.named_modules()

    def named_buffers(self) -> List[Any]:
        return []


def _supports_kwarg(fn: Any, name: str) -> bool:
    try:
        return name in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


def resolve_dcp_ranks(config: Any, dcp_fn: Any) -> Optional[List[int]]:
    """Determine ``ranks=`` for ``dcp.save`` / ``dcp.load`` under multi-rank MPI GRPO (#67866).

    In ``ttt_remote_sync`` / ``ttt_remote_async`` jobs, MPI world contains both
    the trainer rank (rank 0) and the rollout rank (rank 1). Passing ``ranks=[0]``
    lets DCP run over the trainer-only sub-communicator without blocking on
    rank 1. In non-MPI backends (``ttml_in_process_sync``, ``dgen_sync``,
    ``dgen_async``), returns ``None`` (all ranks in the current context).
    """
    backend = getattr(config, "backend", None)
    uses_mpi = getattr(backend, "transport", None) == "mpi"
    if not uses_mpi:
        return None
    if not _supports_kwarg(dcp_fn, "ranks"):
        raise RuntimeError(
            "GRPO DCP checkpointing under MPI rollout backends (ttt_remote_sync / ttt_remote_async) "
            "requires ttml.distributed_checkpointing support for `ranks=` (PR #67866) so trainer rank 0 "
            "can checkpoint without hanging on rollout rank 1."
        )
    return [0]


def _stateful(obj: Any) -> Any:
    """Return ``obj`` if it exposes ``get_state_dict`` and ``set_state_dict``, else ``None``."""
    if obj is not None and hasattr(obj, "get_state_dict") and hasattr(obj, "set_state_dict"):
        return obj
    return None


def _json_safe(value: Any) -> Any:
    """Best-effort JSON-safe conversion for GRPOConfig metadata stored in the DCP header."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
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
    header: Dict[str, Any] = {
        "global_step": int(step),
        "learning_rate": float(learning_rate) if learning_rate is not None else None,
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
    }
    if _supports_kwarg(dcp.save, "trainable_only"):
        save_kwargs["trainable_only"] = is_lora
    elif is_lora:
        save_kwargs["model"] = _TrainableDcpModelView(model)
    ranks = resolve_dcp_ranks(grpo_config, dcp.save) if grpo_config is not None else None
    if ranks is not None:
        save_kwargs["ranks"] = ranks

    dcp.save(str(state_dir), **save_kwargs)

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

    Returns the saved ``header`` dict (including ``global_step``).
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
    }
    if _supports_kwarg(dcp.load, "trainable_only"):
        load_kwargs["trainable_only"] = is_lora
    elif is_lora:
        load_kwargs["model"] = _TrainableDcpModelView(model)
    ranks = resolve_dcp_ranks(grpo_config, dcp.load) if grpo_config is not None else None
    if ranks is not None:
        load_kwargs["ranks"] = ranks

    dcp.load(str(state_dir), **load_kwargs)
    return dict(dcp.read_header(str(state_dir)))
