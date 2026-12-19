# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Training: a config in, a training run out, on the existing trainers, from components that plug in.

    from ttml.training import Training

    training = Training(callbacks=[...])
    try:
        training.setup(config)   # the YAML train.py reads, as a dict, with a strategy block: sft_config
        training.train()
    finally:
        training.cleanup()

A run's config is the YAML ``train.py`` and the GRPO examples read (``training_config``, ``device_config``,
``transformer_config``), with the strategy's own block in ``training_config``: ``sft_config`` for supervised
fine-tuning. ``ttml.training.config`` describes it; ``read_config`` reads it into the run's settings with no device.
Each component is a module of its own (``model``, ``device``, ``data``, ``checkpoint``, ``sft``), and the ones a model
bring-up or a service brings its own of are registered by name, for a config to name:

- how the model is provided: ``register_model_provider`` (``sft_config.model.provider``); a HuggingFace model type:
  ``ttml.models.register_hf_model`` (the checkpoint's ``model_type``, or ``transformer_config.model_type``);
- the data: ``register_dataset_provider`` (``sft_config.data.provider``);
- the SFT loss: ``ttml.training.sft.register_loss`` (``sft_config.loss.type``);
- the optimizer: ``ttml.optimizers.register_optimizer`` (``training_config.optimizer.type``).

Code outside ttml registers them as a plug-in, which ``load_plugins`` loads (see ``ttml.training.plugins``).

A preset (``ttml.training.presets``) is how to train a model on a kind of hardware with a method: the config's mesh,
runner and precision, and the limits it was run at. ``apply_preset(name, job)`` lays a job over one; a plug-in
registers its own with ``register_preset``.
"""

from .callbacks import TrainingCallback
from .checkpoint import CheckpointSettings
from .config import RunSettings, read_config
from .data import (
    DataSettings,
    DatasetProvider,
    InMemoryProvider,
    build_dataset_provider,
    dataset_provider_names,
    register_dataset_provider,
)
from .device import MeshPlan
from .model import BuiltModel, LoraSettings, ModelProvider, ModelSettings, model_provider_names, register_model_provider
from .plugins import PluginError, load_plugins, loaded_plugins, registered_components
from .presets import Preset, apply_preset, find_presets, get_preset, presets, register_preset
from .sft import LossSettings, SFTSettings
from .training import Training

__all__ = [
    "BuiltModel",
    "CheckpointSettings",
    "DataSettings",
    "DatasetProvider",
    "InMemoryProvider",
    "LoraSettings",
    "LossSettings",
    "MeshPlan",
    "ModelProvider",
    "ModelSettings",
    "PluginError",
    "Preset",
    "RunSettings",
    "SFTSettings",
    "Training",
    "TrainingCallback",
    "apply_preset",
    "build_dataset_provider",
    "dataset_provider_names",
    "find_presets",
    "get_preset",
    "load_plugins",
    "loaded_plugins",
    "model_provider_names",
    "presets",
    "read_config",
    "register_dataset_provider",
    "register_model_provider",
    "register_preset",
    "registered_components",
]
