# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Internal DCP checkpointing and sidecar helpers for GRPOTrainer.

Delegates distributed checkpoint save/load to :class:`ttml.trainers.DcpCheckpointing`
and directory discovery to :func:`ttml.distributed_checkpointing.find_latest` and
:func:`ttml.distributed_checkpointing._index.parse_dir_name`.

When running multi-rank MPI GRPO (``ttt_remote_sync`` / ``ttt_remote_async``),
passes ``ranks=[0]`` so trainer rank 0 checkpoints without blocking on the
rollout rank.
"""

from __future__ import annotations

import json
import logging
import math
import os
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import ttml.distributed_checkpointing as dcp
from ttml.distributed_checkpointing._index import parse_dir_name
from ttml.modules.lora import LoraModel
from ttml.trainers.dcp_checkpointing import DcpCheckpointing

DCP_STATE_SUBDIR = "state"
GRPO_CKPT_PREFIX = "grpo"


def resolve_dcp_ranks(config: Any) -> Optional[List[int]]:
    """Determine ``ranks=`` for :class:`DcpCheckpointing` under multi-rank MPI GRPO.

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


def _write_checkpoint_sidecars(
    ckpt_dir: str | os.PathLike,
    *,
    model_source: Optional[str] = None,
    tokenizer: Any = None,
    grpo_config: Any = None,
) -> None:
    """Write HF config, tokenizer, ``generation_config.json``, and ``timestamp.txt`` on rank 0."""
    if not _is_rank0():
        return
    out = Path(ckpt_dir)
    out.mkdir(parents=True, exist_ok=True)

    if model_source:
        try:
            from transformers import AutoConfig

            hf_config = AutoConfig.from_pretrained(model_source)
            hf_config.save_pretrained(out)
        except Exception as exc:
            logging.warning("Could not save HF config for %s: %s", model_source, exc)

    if tokenizer is not None:
        tokenizer.save_pretrained(out)

    if grpo_config is not None:
        gen_config: Dict[str, Any] = {
            "temperature": grpo_config.temperature,
            "max_new_tokens": grpo_config.max_completion_length,
        }
        if tokenizer is not None:
            gen_config["eos_token_id"] = tokenizer.eos_token_id
            gen_config["pad_token_id"] = tokenizer.pad_token_id
        with open(out / "generation_config.json", "w", encoding="utf-8") as f:
            json.dump(gen_config, f, indent=2)

    with open(out / "timestamp.txt", "w", encoding="utf-8") as f:
        f.write(datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC\n"))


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
    """Return the newest complete GRPO DCP checkpoint directory under ``<output_dir>/checkpoints``, or ``None``.

    Uses :func:`dcp.find_latest` (for direct ``grpo_step_<N>`` DCP directories and
    leftover ``.partial-`` warnings) and ``parse_dir_name`` (for GRPO's
    ``grpo_step_<N>/state/`` layout).
    """
    ckpts_root = Path(output_dir) / "checkpoints"
    if not ckpts_root.is_dir():
        return None

    candidates: List[tuple[int, Path]] = []
    # Check direct DCP directories under checkpoints/ (and emit dcp's leftover .partial- warnings).
    direct = dcp.find_latest(str(ckpts_root), prefix=GRPO_CKPT_PREFIX)
    if direct is not None:
        parsed_direct = parse_dir_name(direct)
        if parsed_direct is not None:
            candidates.append((parsed_direct[1], Path(direct)))

    # Check GRPO's grpo_step_<N>/state/ layout using parse_dir_name + dcp.is_complete.
    for entry in ckpts_root.iterdir():
        if not entry.is_dir():
            continue
        parsed = parse_dir_name(entry.name)
        if parsed is None or parsed[0] != GRPO_CKPT_PREFIX:
            continue
        state_dir = entry / DCP_STATE_SUBDIR
        if state_dir.is_dir() and dcp.is_complete(str(state_dir)):
            candidates.append((parsed[1], entry))

    if not candidates:
        return None
    candidates.sort(key=lambda pair: pair[0])
    return str(candidates[-1][1])


def _build_grpo_dcp_header(
    *,
    step: int,
    is_lora: bool,
    model_source: Optional[str] = None,
    learning_rate: Optional[float] = None,
    grpo_config: Any = None,
) -> Dict[str, Any]:
    lr_val = _json_safe(float(learning_rate)) if learning_rate is not None else None
    return {
        "global_step": int(step),
        "learning_rate": lr_val,
        "model_source": model_source,
        "peft_enabled": is_lora,
        "grpo_config": _json_safe(grpo_config) if grpo_config is not None else None,
    }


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
    ckpt_dir: Optional[str | os.PathLike] = None,
) -> str:
    """Save a full, exact-resumable GRPO checkpoint via :class:`ttml.trainers.DcpCheckpointing`."""
    target_ckpt = (
        Path(ckpt_dir) if ckpt_dir is not None else Path(output_dir) / "checkpoints" / f"{GRPO_CKPT_PREFIX}_step_{step}"
    )
    target_ckpt.mkdir(parents=True, exist_ok=True)
    state_dir = target_ckpt / DCP_STATE_SUBDIR

    is_lora = isinstance(model, LoraModel)
    header = _build_grpo_dcp_header(
        step=step,
        is_lora=is_lora,
        model_source=model_source,
        learning_rate=learning_rate,
        grpo_config=grpo_config,
    )
    ranks = resolve_dcp_ranks(grpo_config) if grpo_config is not None else None
    checkpointer = DcpCheckpointing(
        header=header,
        trainable_only=is_lora,
        overwrite=True,
        ranks=ranks,
    )
    trainer_view = SimpleNamespace(
        step=int(step),
        model=model,
        optimizer=optimizer,
        lr_scheduler=lr_scheduler,
        train_dataloader=rollout_batch_source,
    )
    checkpointer.save(trainer_view, state_dir)

    _write_checkpoint_sidecars(
        target_ckpt,
        model_source=model_source,
        tokenizer=tokenizer,
        grpo_config=grpo_config,
    )
    return str(target_ckpt)


def load_dcp_checkpoint(
    ckpt_dir: str | os.PathLike,
    *,
    model: Any,
    optimizer: Any = None,
    lr_scheduler: Any = None,
    rollout_batch_source: Any = None,
    grpo_config: Any = None,
) -> int:
    """Restore model, optimizer, LR scheduler, prompt-batch cursor, and RNGs via :class:`DcpCheckpointing`.

    Returns the checkpoint's saved integer step.
    """
    state_dir = resolve_state_dir(ckpt_dir)
    is_lora = isinstance(model, LoraModel)
    ranks = resolve_dcp_ranks(grpo_config) if grpo_config is not None else None
    checkpointer = DcpCheckpointing(
        header={},
        trainable_only=is_lora,
        ranks=ranks,
    )
    trainer_view = SimpleNamespace(
        step=0,
        model=model,
        optimizer=optimizer,
        lr_scheduler=lr_scheduler,
        train_dataloader=rollout_batch_source,
    )
    return checkpointer.load(trainer_view, state_dir)
