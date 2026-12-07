# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""A full fine-tune's checkpoint as a HuggingFace model directory, on the host with no device: what inference serves.

A full fine-tune keeps the dcp state of every weight: each ``tt`` checkpoint is that state, and an ``hf`` one holds it
too with ``resume_state``. ``export_training_checkpoint(checkpoint, out_dir)`` writes it as the HuggingFace model
directory an ``hf`` checkpoint of the same step holds, file for file. The state's header records the model the run
trained (``resume_identity``): the export builds that model's provider again with no device (the plug-ins loaded),
which finds the HuggingFace checkpoint the run started from, whose config and tokenizer files it copies, and the layout
its weights are written by. (The per-model ``export_hf_checkpoint(ckpt_dir, config, out_dir)`` of ``ttml.models.llama``
and the others is the lower level: any trainer's dcp state, given the model's config.)

    python -m ttml.training.export runs/full/ckpt-step-100 exported/model [--plugin my_bringup.ttml_plugin]

A LoRA run's state holds its adapters alone, not a model: its ``peft`` checkpoints are what a server merges.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

from .checkpoint import IDENTITY, STATE_DIR
from .model import ModelSettings, build_model_provider
from .plugins import load_plugins


def _provider(identity: dict) -> Any:
    """The provider of the model the run trained, as its state's header records it, made with no device."""
    from ttml.common.config import DeviceConfig

    from .device import plan_mesh

    training, transformer = identity["training_config"], identity["transformer_config"]
    source = training["sft_config"]["model"]
    settings = ModelSettings(
        provider=source["provider"],
        name=training["model_source"],
        max_sequence_length=transformer["max_sequence_length"],
        revision=source["revision"],
        options=dict(source["options"]),
        model_type=transformer["model_type"],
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
        ValueError: no ``ttml.training`` run saved it; it is a LoRA run's; or its model provider has no HuggingFace
            form.
    """
    import ttml.distributed_checkpointing as dcp
    from ttml.models.hf import export_hf_from_checkpoint

    state = Path(checkpoint) / STATE_DIR
    if not dcp.is_complete(str(state)):
        raise FileNotFoundError(
            f"{checkpoint} holds no complete dcp state ({STATE_DIR}/): a tt checkpoint has one, and an hf one saved with "
            "resume_state"
        )
    identity = dcp.read_header(str(state)).get(IDENTITY)
    if identity is None:
        raise ValueError(f"no ttml.training run saved {state}")
    if identity["training_config"]["sft_config"]["lora"] is not None:
        raise ValueError(
            f"{checkpoint} is a LoRA run's: its state holds the adapters, not the model. A server merges its peft "
            "checkpoints into the base model"
        )
    load_plugins(plugins)
    provider = _provider(identity)
    if not getattr(provider, "exports_hf", False):
        raise ValueError(
            f"the {identity['training_config']['sft_config']['model']['provider']!r} model provider has no HuggingFace "
            "form to export the model to"
        )
    names = [
        key[len("model/") :]
        for key, entry in dcp.read_index(str(state)).entries.items()
        if key.startswith("model/") and entry.role == "param"
    ]
    return export_hf_from_checkpoint(
        state, provider.hf_layout(names), out_dir, provider.hf_source_dir, max_shard_size, dtype
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m ttml.training.export", description=__doc__.split("\n\n")[0])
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
