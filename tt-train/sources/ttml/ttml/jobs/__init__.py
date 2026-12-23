# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Training jobs: one config in, one training run out, on registered strategies and pluggable components.

    from ttml.jobs import TrainingJob

    job = TrainingJob(callbacks=[...])
    try:
        job.setup(config)   # the YAML train.py reads, as a dict, with a strategy block (e.g. sft_config)
        job.train()
    finally:
        job.cleanup()

A run's config is the YAML ``train.py`` and the GRPO examples read (``training_config``, ``device_config``,
``transformer_config``), with a registered strategy block in ``training_config`` (``sft_config`` is built in).
``ttml.jobs.config`` describes it; ``read_config`` reads it into the run's settings with no device. Each component is a module of its own (``job``, ``callbacks``, ``config``, ``device``, ``checkpoint``, ``model``,
``data``, ``plugins``, and ``strategies/``), and components a model bring-up or service adds are registered by name:

- a training strategy (e.g. GRPO, or a fused model+loss trainer): ``register_strategy``;
- a model provider: ``register_model_provider``;
- a dataset provider: ``register_dataset_provider``;
- a loss: ``register_loss``;
- an optimizer: ``ttml.optimizers.register_optimizer``.

Code outside ttml registers them as a plug-in, which ``load_plugins`` loads (see ``ttml.jobs.plugins``).
"""

from ._block import Block, read_block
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
from .strategies import JobStrategy, PreparedRun, register_strategy, strategy_config_keys, strategy_names
from .strategies.sft import LossContext, LossSettings, SFTSettings, loss_names, register_loss

__all__ = [
    "Block",
    "BuiltModel",
    "CheckpointSettings",
    "DataSettings",
    "DatasetProvider",
    "InMemoryProvider",
    "JobCallback",
    "JobStrategy",
    "LoraSettings",
    "LossContext",
    "LossSettings",
    "MeshPlan",
    "ModelProvider",
    "ModelSettings",
    "PluginError",
    "PreparedRun",
    "RunSettings",
    "SFTSettings",
    "TrainingJob",
    "build_dataset_provider",
    "build_model_provider",
    "dataset_provider_names",
    "load_plugins",
    "loaded_plugins",
    "loss_names",
    "model_provider_names",
    "read_block",
    "read_config",
    "register_dataset_provider",
    "register_loss",
    "register_model_provider",
    "register_strategy",
    "registered_components",
    "strategy_config_keys",
    "strategy_names",
]
