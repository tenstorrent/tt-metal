# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Build a ttml model from a HuggingFace checkpoint directory.

The architecture comes from ``config.json`` (``model_type`` picks Llama or Qwen3), the weights from its
``.safetensors`` files through the model's HF table, and LoRA adapters go on the HF projections named
(``q_proj``, ``v_proj``, ...): an adapter per projection on a fused layer when the model runs on one device per
replica, as PEFT has it.

``check_hf`` runs every check that needs no device (a supported model type, a valid config, every tensor present with
the shape the config implies, LoRA targets the model has), so a job fails on a bad request before it opens a device.
``from_hf`` runs them and builds the model.

    spec = ttml.models.check_hf(path, max_sequence_length=1024, lora=ttml.models.HfLora(("q_proj", "v_proj")))
    built = ttml.models.from_hf(path, max_sequence_length=1024, lora=...)   # after opening the device
    trainer = SFTTrainer(built.model, ...)
    ttml.models.peft.export_peft(built.model, built.layout, out_dir, base_model_name_or_path=...)
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping

from .hf import HfCheckpoint, HfTensors

SUPPORTED_MODEL_TYPES = ("llama", "qwen3")
_DEEPSEEK = ("deepseek_v3", "deepseek_v2", "deepseek")


@dataclass(frozen=True)
class HfLora:
    """LoRA adapters on the HF projections named in *targets* (``q_proj``, ``k_proj``, ``v_proj``, ``o_proj``,
    ``gate_proj``, ``up_proj``, ``down_proj``)."""

    targets: tuple[str, ...]
    rank: int = 8
    alpha: float = 16.0
    dropout: float = 0.0
    use_rslora: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "targets", tuple(self.targets))
        if not self.targets:
            raise ValueError("HfLora needs at least one target projection")
        if self.rank < 1:
            raise ValueError(f"LoRA rank must be positive, got {self.rank}")
        if not self.alpha > 0:
            raise ValueError(f"LoRA alpha must be positive, got {self.alpha}")
        if not 0 <= self.dropout < 1:
            raise ValueError(f"LoRA dropout must be in [0, 1), got {self.dropout}")


@dataclass(frozen=True)
class HfModelSpec:
    """What ``check_hf`` found: the model type, the ttml config, the HF table and the LoRA config to apply."""

    model_type: str
    config: Any  # LlamaConfig or Qwen3Config
    layout: Mapping[str, HfTensors]
    lora_config: Any = None  # ttml.modules.LoraConfig, or None for full fine-tuning
    lora: HfLora | None = None
    tp_strategy: Any = None


@dataclass
class HfModel:
    """A model ``from_hf`` built: ``model`` is what trains (a ``LoraModel`` with LoRA), ``base`` the model under it,
    ``layout`` the base model's HF table (for ``export_hf`` and ``export_peft``)."""

    model: Any
    base: Any
    spec: HfModelSpec
    loaded: Any  # the loader's report

    @property
    def layout(self) -> Mapping[str, HfTensors]:
        return self.spec.layout


def read_hf_config(hf_dir: str | os.PathLike) -> dict:
    """The ``config.json`` of the HF checkpoint at *hf_dir*."""
    path = Path(hf_dir) / "config.json"
    if not path.is_file():
        raise FileNotFoundError(f"{Path(hf_dir)} has no config.json; is it a HuggingFace model directory?")
    return json.loads(path.read_text())


def _qwen3_config(hf_config: Mapping[str, Any], max_sequence_length: int):
    from .qwen3 import create_qwen3_config_from_hf

    fields = dict(hf_config)
    # transformers v5 writes rope_theta (and the scaling) as rope_parameters.
    rope = fields.get("rope_parameters") or {}
    if "rope_theta" not in fields and "rope_theta" in rope:
        fields["rope_theta"] = rope["rope_theta"]
    fields.setdefault("attention_bias", False)
    return create_qwen3_config_from_hf(SimpleNamespace(**fields), max_sequence_length)


def check_hf(
    hf_dir: str | os.PathLike,
    *,
    max_sequence_length: int,
    tp_strategy: Any = None,
    tp_size: int | None = None,
    lora: HfLora | None = None,
    **overrides: Any,
) -> HfModelSpec:
    """Check, with no device, that the HF checkpoint at *hf_dir* builds a ttml model and loads into it.

    *tp_size* is the size of the mesh's ``"tp"`` axis a tensor-parallel *tp_strategy* will run on: with it, how the
    model splits over that axis is checked here too, rather than when the model is built on the open mesh.
    *overrides* go to the model's config (``LlamaConfig`` fields, say ``runner_type``). Raises ``FileNotFoundError``
    for a missing directory or file, ``NotImplementedError`` for DeepSeek, ``ValueError`` for an unsupported model
    type, config, tensor-parallel split or LoRA target, and ``RuntimeError`` for a tensor that is missing, not the
    shape the config implies, or not stored as a float (a quantized checkpoint).
    """
    from .peft import lora_targets

    hf_config = read_hf_config(hf_dir)
    model_type = hf_config.get("model_type")
    if model_type in _DEEPSEEK:
        raise NotImplementedError(
            "DeepSeek has no HuggingFace loader in tt-train yet; train it from a ttml.distributed_checkpointing "
            "checkpoint instead"
        )
    if model_type not in SUPPORTED_MODEL_TYPES:
        raise ValueError(f"model_type {model_type!r} is not supported; from_hf builds {list(SUPPORTED_MODEL_TYPES)}")
    tensor_parallel = bool(tp_strategy is not None and tp_strategy.tensor_parallel)
    if model_type == "llama":
        from .llama import LlamaConfig, hf_layout

        # The TP strategy is set when the model is built: the config checks it against the open mesh.
        config = LlamaConfig.from_hf(hf_config, max_position_embeddings=max_sequence_length, **overrides)
        if tensor_parallel and tp_size is not None:
            config.check_tensor_parallel(tp_size)
        layout = hf_layout(config)
    else:
        from .qwen3 import hf_layout

        if tensor_parallel:
            raise ValueError("the Python Qwen3 runs on one device per data-parallel replica; it has no tensor parallel")
        config = replace(_qwen3_config(hf_config, max_sequence_length), **overrides)
        layout = hf_layout(config)

    with HfCheckpoint(hf_dir) as checkpoint:
        missing, mismatched = [], []
        for held in layout.values():
            for tensor in held.tensors:
                if tensor.name not in checkpoint.names:
                    missing.append(tensor.name)
                elif (shape := checkpoint.shape(tensor.name)) != tuple(tensor.shape):
                    mismatched.append(f"{tensor.name}: {list(shape)}, the config implies {list(tensor.shape)}")
    if missing or mismatched:
        detail = "".join(f"\n  missing {name}" for name in missing[:8]) + "".join(f"\n  {m}" for m in mismatched[:8])
        raise RuntimeError(f"{Path(hf_dir)} does not hold the model its config.json describes:{detail}")

    lora_config = None
    if lora is not None:
        from ttml.modules import LoraConfig

        # An adapter per projection of a fused layer, as PEFT has them, on one device and under tensor parallel.
        targets, blocks = lora_targets(layout, lora.targets)
        lora_config = LoraConfig(
            rank=lora.rank,
            alpha=lora.alpha,
            target_modules=targets,
            target_blocks=blocks,
            use_rslora=lora.use_rslora,
            lora_dropout=lora.dropout,
        )
    return HfModelSpec(model_type, config, layout, lora_config, lora, tp_strategy)


def from_hf(
    hf_dir: str | os.PathLike,
    *,
    max_sequence_length: int,
    tp_strategy: Any = None,
    lora: HfLora | None = None,
    **overrides: Any,
) -> HfModel:
    """Build the ttml model the HF checkpoint at *hf_dir* describes, load its weights, and wrap it with LoRA
    adapters on *lora*'s targets (all base weights frozen). Runs ``check_hf`` first; needs an open device. Every
    parameter of the base model must come from the checkpoint: a load that would leave one at its initial value
    raises ``RuntimeError``."""
    from ttml.modules import LoraModel

    spec = check_hf(hf_dir, max_sequence_length=max_sequence_length, tp_strategy=tp_strategy, lora=lora, **overrides)
    if spec.model_type == "llama":
        from .llama import Llama, hf_layout, load_from_safetensors

        config = replace(spec.config, tp_strategy=tp_strategy) if tp_strategy is not None else spec.config
        spec = replace(spec, config=config)
        base = Llama(spec.config)
        loaded = load_from_safetensors(base, hf_dir)
    else:
        from .qwen3 import Qwen3, hf_layout, load_from_safetensors

        base = Qwen3(spec.config)
        loaded = load_from_safetensors(base, hf_dir, spec.config)
    if loaded.left_at_init:
        names = "".join(f"\n  {name}" for name in loaded.left_at_init[:8])
        raise RuntimeError(
            f"{Path(hf_dir)} has no tensor for {len(loaded.left_at_init)} parameters of the model, which would "
            f"train from their initial values:{names}"
        )
    spec = replace(spec, layout=hf_layout(spec.config, base.parameters()))
    model = LoraModel(base, spec.lora_config) if spec.lora_config is not None else base
    return HfModel(model, base, spec, loaded)
