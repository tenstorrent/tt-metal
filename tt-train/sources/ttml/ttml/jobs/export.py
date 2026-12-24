# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""A full fine-tune's checkpoint as a HuggingFace model directory, on the host with no device: what inference serves.

A full fine-tune keeps the dcp state of every weight: each ``tt`` checkpoint is that state, and an ``hf`` one holds it
too with ``resume_state``. ``export_training_checkpoint(checkpoint, out_dir)`` writes it as the HuggingFace model
directory an ``hf`` checkpoint of the same step holds, file for file. The state's header records the model the run
trained (``resume_identity``): the export builds that model's provider again with no device (the plug-ins loaded),
which finds the HuggingFace checkpoint the run started from, whose config and tokenizer files it copies, and the
``hf_spec`` its weights are written by. (``ttml.formats.hf.export_from_checkpoint(ckpt_dir, (ModelClass, config),
out_dir)`` is the lower level: any trainer's dcp state, given the model class and config.)

    python -m ttml.jobs.export runs/full/ckpt-step-100 exported/model [--plugin my_bringup.ttml_plugin]

A LoRA run's state holds its adapters alone, not a model: its ``peft`` checkpoints are what a server merges.
"""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

from .checkpoint import IDENTITY, STATE_DIR
from .model import ModelSettings, build_model_provider
from .plugins import load_plugins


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
        and "provider" in source
        and "max_sequence_length" in transformer
    ):
        raise ValueError(
            f"{state} was not saved by an SFT ttml.jobs run (header.{IDENTITY} is missing SFT model metadata)"
        )
    return training, sft, transformer


def _provider(training: Mapping[str, Any], sft: Mapping[str, Any], transformer: Mapping[str, Any]) -> Any:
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
    return build_model_provider(settings, plan_mesh(DeviceConfig({})))


def export_training_checkpoint(
    checkpoint: str | os.PathLike,
    out_dir: str | os.PathLike,
    *,
    plugins: Iterable[str] = (),
    dtype: Any = None,
    max_shard_size: int | str = "5GB",
) -> Path:
    """Write the model in the full fine-tune's *checkpoint* (``<checkpoint_dir>/ckpt-step-<N>``) as a HuggingFace
    model directory at *out_dir*, with no device; returns it. *plugins* are loaded first, for a run whose model came
    from one. The weights keep the dtype they were saved in, unless *dtype* (``float32``, ``bfloat16`` or ``float16``)
    says otherwise.

    Raises:
        FileNotFoundError: the checkpoint holds no complete dcp state.
        ValueError: no ``ttml.jobs`` run saved it; it is a LoRA run's; or its model provider has no HuggingFace
            form.
    """
    import ttml.distributed_checkpointing as dcp
    from ttml.formats import hf

    state = Path(checkpoint) / STATE_DIR
    if not dcp.is_complete(str(state)):
        raise FileNotFoundError(
            f"{checkpoint} holds no complete dcp state ({STATE_DIR}/): a tt checkpoint has one, and an hf one saved with "
            "resume_state"
        )
    identity = dcp.read_header(str(state)).get(IDENTITY)
    if identity is None:
        raise ValueError(f"no ttml.jobs run saved {state}")
    training, sft, transformer = _sft_blocks(identity, state)
    if sft.get("lora") is not None:
        raise ValueError(
            f"{checkpoint} is a LoRA run's: its state holds the adapters, not the model. A server merges its peft "
            "checkpoints into the base model"
        )
    load_plugins(plugins)
    provider = _provider(training, sft, transformer)
    if not getattr(provider, "exports_hf", False) or not callable(getattr(provider, "hf_spec", None)):
        raise ValueError(
            f"the {sft['model']['provider']!r} model provider has no HuggingFace form to export the model to"
        )
    return hf.export_from_checkpoint(
        state,
        provider.hf_spec,
        out_dir,
        hf_source_dir=getattr(provider, "hf_source_dir", None),
        max_shard_size=max_shard_size,
        dtype=dtype,
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m ttml.jobs.export", description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "checkpoint", help="a full fine-tune's checkpoint with its dcp state: <checkpoint_dir>/ckpt-step-<N>"
    )
    parser.add_argument("out_dir", help="the HuggingFace model directory to write")
    parser.add_argument(
        "--plugin",
        action="append",
        default=[],
        metavar="MODULE",
        help="load a plug-in (module or module:function) first; may be given more than once",
    )
    parser.add_argument("--dtype", choices=("float32", "bfloat16", "float16"), default=None)
    args = parser.parse_args(argv)
    print(export_training_checkpoint(args.checkpoint, args.out_dir, plugins=args.plugin, dtype=args.dtype), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
