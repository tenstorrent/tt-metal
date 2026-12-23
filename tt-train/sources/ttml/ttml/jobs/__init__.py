# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Training jobs: one config in, one training run out, on the existing trainers, from components that plug in.

    from ttml.jobs import TrainingJob

    job = TrainingJob(callbacks=[...])
    try:
        job.setup(config)   # the YAML train.py reads, as a dict, with a strategy block: sft_config
        job.train()
    finally:
        job.cleanup()

A run's config is the YAML ``train.py`` and the GRPO examples read (``training_config``, ``device_config``,
``transformer_config``), with the strategy's own block in ``training_config``: ``sft_config`` for supervised
fine-tuning. ``ttml.jobs.config`` describes it; ``read_config`` reads it into the run's settings with no device.
Each component is a module of its own (``model``, ``device``, ``data``, ``checkpoint``, ``sft``), and the ones a model
bring-up or a service brings its own of are registered by name, for a config to name:

- how the model is provided: ``register_model_provider`` (``sft_config.model.provider``);
- the data: ``register_dataset_provider`` (``sft_config.data.provider``);
- the SFT loss: ``ttml.jobs.sft.register_loss`` (``sft_config.loss.type``);
- the optimizer: ``ttml.optimizers.register_optimizer`` (``training_config.optimizer.type``).

Code outside ttml registers them as a plug-in, which ``load_plugins`` loads (see ``ttml.jobs.plugins``).
"""

from .callbacks import JobCallback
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
from .job import TrainingJob
from .model import (
    BuiltModel,
    LoraSettings,
    ModelProvider,
    ModelSettings,
    build_model_provider,
    model_provider_names,
    register_model_provider,
)
from .plugins import PluginError, load_plugins, loaded_plugins, registered_components
from .sft import LossSettings, SFTSettings

__all__ = [
    "BuiltModel",
    "CheckpointSettings",
    "DataSettings",
    "DatasetProvider",
    "InMemoryProvider",
    "JobCallback",
    "LoraSettings",
    "LossSettings",
    "MeshPlan",
    "ModelProvider",
    "ModelSettings",
    "PluginError",
    "RunSettings",
    "SFTSettings",
    "TrainingJob",
    "build_dataset_provider",
    "build_model_provider",
    "dataset_provider_names",
    "load_plugins",
    "loaded_plugins",
    "model_provider_names",
    "read_config",
    "register_dataset_provider",
    "register_model_provider",
    "registered_components",
]
