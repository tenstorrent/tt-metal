# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Export a training checkpoint's DCP state on the host with no device: HuggingFace model (full fine-tune) or PEFT
adapter (LoRA), what inference serves.

Every ``tt`` checkpoint holds a DCP state (``state/``), and an ``hf`` or ``peft`` checkpoint saved with
``resume_state: true`` holds one too. ``export_training_checkpoint(checkpoint, out_dir)`` reads the run's model and
LoRA metadata from the state's header (``resume_identity``), resolves the model provider with no device (downloading
only config/tokenizer files for the built-in ``hf`` provider, never base ``.safetensors``), and writes:

- a full fine-tune's state as a HuggingFace model directory via ``ttml.formats.hf.export_from_checkpoint``;
- a LoRA run's state as a PEFT adapter directory via ``ttml.formats.peft.export_peft_from_checkpoint``.

    python -m ttml.jobs.export runs/full/ckpt-step-100 exported/model [--dtype bfloat16] [--hf-source-dir ...]
    python -m ttml.jobs.export runs/lora/ckpt-step-100 exported/adapter [--plugin my_bringup.ttml_plugin]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

import numpy as np

from ttml.common.utils import resolve_str_path, validate_non_empty_str

from .checkpoint import IDENTITY, STATE_DIR, TRAINER_STATE
from .model import HfModelProvider, ModelSettings, build_model_provider, check_model_options
from .plugins import load_plugins


def _check_export_rank_zero(caller: str) -> None:
    from ttml.formats import check_rank_zero

    check_rank_zero(caller)
    if os.environ.get("TT_METAL_MPI_INIT") == "never":
        return
    for size_var, rank_var in (("OMPI_COMM_WORLD_SIZE", "OMPI_COMM_WORLD_RANK"), ("PMIX_SIZE", "PMIX_RANK")):
        raw_size = os.environ.get(size_var)
        if not raw_size:
            continue
        try:
            size = int(raw_size)
            rank = int(os.environ.get(rank_var, "0"))
        except ValueError:
            continue
        if size > 1 and rank != 0:
            raise RuntimeError(
                f"{caller} writes from rank 0 only (called on rank {rank} of {size} via {size_var}/{rank_var}); "
                "guard the call with `if rank == 0:` or run offline in a single process"
            )
        break


def _resolve_state_dir(checkpoint: str | os.PathLike) -> tuple[Path, Path]:
    """Return ``(ckpt_root, state_dir)`` for either ``<ckpt>`` (containing ``state/``) or ``<ckpt>/state``."""
    import ttml.distributed_checkpointing as dcp

    raw = validate_non_empty_str(resolve_str_path(checkpoint, "checkpoint"), name="checkpoint")
    ckpt_path = Path(raw).expanduser()
    state = ckpt_path / STATE_DIR
    if dcp.is_complete(str(state)):
        return ckpt_path, state
    if dcp.is_complete(str(ckpt_path)):
        return ckpt_path.resolve().parent, ckpt_path
    raise FileNotFoundError(
        f"{checkpoint} holds no complete dcp state ({STATE_DIR}/): a tt checkpoint has one, and an hf/peft one saved "
        "with resume_state"
    )


def _sft_blocks(identity: Any, state: Path) -> tuple[Mapping[str, Any], Mapping[str, Any], Mapping[str, Any]]:
    if not isinstance(identity, Mapping):
        raise ValueError(f"{state} header has invalid {IDENTITY!r} identity (expected a mapping)")
    training = identity.get("training_config")
    transformer = identity.get("transformer_config")
    sft = training.get("sft_config") if isinstance(training, Mapping) else None
    source = sft.get("model") if isinstance(sft, Mapping) else None
    if not (
        isinstance(training, Mapping)
        and isinstance(transformer, Mapping)
        and isinstance(sft, Mapping)
        and isinstance(source, Mapping)
        and isinstance(source.get("provider"), str)
        and source["provider"].strip()
        and "max_sequence_length" in transformer
    ):
        raise ValueError(
            f"{state} was not saved by an SFT ttml.jobs run (header.{IDENTITY} is missing SFT model metadata)"
        )
    raw_options = source.get("options")
    if raw_options is not None and not isinstance(raw_options, Mapping):
        raise ValueError(
            f"{state} header.{IDENTITY} has invalid sft_config.model.options "
            f"(expected a mapping or None, got {type(raw_options).__name__})"
        )
    return training, sft, transformer


def _provider(
    training: Mapping[str, Any],
    sft: Mapping[str, Any],
    transformer: Mapping[str, Any],
    *,
    hf_source_dir: Optional[str | os.PathLike] = None,
) -> Any:
    """The provider of the model the run trained, as its state's header records it, made with no device."""
    from ttml.common.config import DeviceConfig

    from .device import plan_mesh

    source = sft["model"]
    settings = ModelSettings(
        provider=source["provider"],
        name=training.get("model_source"),
        max_sequence_length=transformer["max_sequence_length"],
        revision=source.get("revision"),
        options=dict(source.get("options") or {}),
        model_type=transformer.get("model_type"),
    )
    mesh = plan_mesh(DeviceConfig({}))
    if settings.provider == "hf":
        return HfModelProvider.for_export(settings, mesh, hf_source_dir=hf_source_dir)
    check_model_options(settings)
    return build_model_provider(settings, mesh)


def _recorded_base_model(ckpt_root: Path) -> Optional[str]:
    state_file = ckpt_root / TRAINER_STATE
    if not state_file.is_file():
        return None
    try:
        loaded = json.loads(state_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    base_model = loaded.get("base_model") if isinstance(loaded, Mapping) else None
    return base_model.strip() if isinstance(base_model, str) and base_model.strip() else None


def _export_lora_checkpoint(
    state: Path,
    ckpt_root: Path,
    provider: Any,
    training: Mapping[str, Any],
    sft: Mapping[str, Any],
    out_dir: str | os.PathLike,
    *,
    dtype: Any,
) -> Path:
    from ttml.formats import peft

    lora = sft.get("lora")
    if not isinstance(lora, Mapping) or "target_modules" not in lora or "alpha" not in lora:
        raise ValueError(
            f"{state} header.{IDENTITY} has invalid sft_config.lora (expected a mapping with target_modules and alpha)"
        )
    base_model = (
        _recorded_base_model(ckpt_root)
        or getattr(provider, "base_model", None)
        or (training.get("model_source") if isinstance(training.get("model_source"), str) else None)
    )
    if not isinstance(base_model, str) or not base_model.strip():
        raise ValueError(f"{state} has no base_model_name_or_path to write into adapter_config.json")
    raw_rslora = lora.get("use_rslora", False)
    raw_dropout = lora.get("dropout", 0.0)
    if not isinstance(raw_rslora, bool):
        raise ValueError(
            f"{state} header.{IDENTITY} has invalid sft_config.lora.use_rslora (expected bool, got {raw_rslora!r})"
        )
    if isinstance(raw_dropout, bool) or not isinstance(raw_dropout, (int, float)):
        raise ValueError(
            f"{state} header.{IDENTITY} has invalid sft_config.lora.dropout (expected float, got {raw_dropout!r})"
        )
    return peft.export_peft_from_checkpoint(
        state,
        provider.hf_spec(None),
        out_dir,
        base_model,
        lora["target_modules"],
        lora["alpha"],
        use_rslora=raw_rslora,
        lora_dropout=float(raw_dropout),
        revision=sft["model"].get("revision"),
        dtype=np.float32 if dtype is None else dtype,
    )


def export_training_checkpoint(
    checkpoint: str | os.PathLike,
    out_dir: str | os.PathLike,
    *,
    plugins: Iterable[str] = (),
    dtype: Any = None,
    max_shard_size: int | str = "5GB",
    hf_source_dir: Optional[str | os.PathLike] = None,
) -> Path:
    """Write the checkpoint's DCP state (*checkpoint*: ``<checkpoint_dir>/ckpt-step-<N>`` or its ``state/`` directory)
    to *out_dir* with no device: a HuggingFace model directory for a full fine-tune, or a PEFT adapter directory for a
    LoRA run. Returns *out_dir*.

    *plugins* are loaded first, for a run whose model came from one. *hf_source_dir* overrides the HuggingFace directory
    used for ``config.json`` and tokenizer files (useful when exporting on another host where the original
    ``model_source`` path moved). For full fine-tunes, weights keep their saved dtype unless *dtype* (``float32``,
    ``bfloat16`` or ``float16``) overrides it; for LoRA runs, adapters default to ``float32`` (matching ``peft``
    checkpoints) unless *dtype* overrides it. Rank-0 / single-process only.

    Raises:
        RuntimeError: called from a non-zero rank under ``tt-run``.
        FileNotFoundError: the checkpoint holds no complete dcp state.
        ValueError: no ``ttml.jobs`` run saved it, its header metadata is invalid, or its model provider has no
            HuggingFace form.
    """
    import ttml.distributed_checkpointing as dcp
    from ttml.formats import hf

    _check_export_rank_zero("export_training_checkpoint")
    resolved_out = Path(validate_non_empty_str(resolve_str_path(out_dir, "out_dir"), name="out_dir")).expanduser()
    source_override = (
        validate_non_empty_str(resolve_str_path(hf_source_dir, "hf_source_dir"), name="hf_source_dir")
        if hf_source_dir is not None
        else None
    )
    ckpt_root, state = _resolve_state_dir(checkpoint)
    identity = dcp.read_header(str(state)).get(IDENTITY)
    if identity is None:
        raise ValueError(f"no ttml.jobs run saved {state}")
    training, sft, transformer = _sft_blocks(identity, state)
    load_plugins(plugins)
    provider = _provider(training, sft, transformer, hf_source_dir=source_override)
    if not getattr(provider, "exports_hf", False) or not callable(getattr(provider, "hf_spec", None)):
        raise ValueError(
            f"the {sft['model']['provider']!r} model provider has no HuggingFace form to export the model to"
        )
    if sft.get("lora") is not None:
        return _export_lora_checkpoint(state, ckpt_root, provider, training, sft, resolved_out, dtype=dtype)
    resolved_source = (
        getattr(provider, "hf_source_dir", None)
        if sft["model"]["provider"] == "hf" or source_override is None
        else os.path.expanduser(source_override)
    )
    return hf.export_from_checkpoint(
        state,
        provider.hf_spec,
        resolved_out,
        hf_source_dir=resolved_source,
        max_shard_size=max_shard_size,
        dtype=dtype,
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m ttml.jobs.export", description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument(
        "checkpoint",
        help="a training checkpoint with its dcp state: <checkpoint_dir>/ckpt-step-<N> (or its state/ dir)",
    )
    parser.add_argument("out_dir", help="the HuggingFace model or PEFT adapter directory to write")
    parser.add_argument(
        "--plugin",
        action="append",
        default=[],
        metavar="MODULE",
        help="load a plug-in (module or module:function) first; may be given more than once",
    )
    parser.add_argument("--dtype", choices=("float32", "bfloat16", "float16"), default=None)
    parser.add_argument(
        "--hf-source-dir",
        default=None,
        metavar="DIR",
        help="override the HuggingFace directory used for config.json and tokenizer files",
    )
    parser.add_argument(
        "--max-shard-size",
        default="5GB",
        metavar="SIZE",
        help="maximum shard size for full fine-tune HF export (default: 5GB)",
    )
    args = parser.parse_args(argv)
    print(
        export_training_checkpoint(
            args.checkpoint,
            args.out_dir,
            plugins=args.plugin,
            dtype=args.dtype,
            max_shard_size=args.max_shard_size,
            hf_source_dir=args.hf_source_dir,
        ),
        flush=True,
    )
    return 0


__all__ = [
    "export_training_checkpoint",
    "main",
]

if __name__ == "__main__":
    sys.exit(main())
