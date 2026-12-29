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

A run's config uses ``train.py``'s layout with a subset of its keys (``training_config``, ``device_config``,
``transformer_config``), plus a registered strategy block in ``training_config`` (``sft_config`` is built in).
``ttml.jobs.config`` describes it; ``read_config`` validates every block with strict Pydantic schemas and no device.

Note: The component and strategy registries exported here (``register_model_provider``, ``register_dataset_provider``,
``register_loss``, ``register_strategy``) are provisional while the layer-level registries (#71311, #71312, #71313)
and trainer-registration contract (#71316) are finalized.
"""

from ._block import Block, EmptyOptions
from .callbacks import JobCallback
from .checkpoint import CheckpointSettings
from .config import RunSettings, read_config
from .data import (
    DataSettings,
    DatasetProvider,
    InMemoryProvider,
    dataset_provider_names,
    register_dataset_provider,
)
from .device import MeshPlan
from .job import TrainingJob
from .model import (
    BuiltModel,
    ModelProvider,
    ModelSettings,
    register_model_provider,
)
from .plugins import PluginError, load_plugins, registered_components
from .strategies import JobStrategy, PreparedRun, register_strategy
from .strategies.sft import LossSettings, SFTSettings, register_loss

__all__ = [
    "Block",
    "BuiltModel",
    "CheckpointSettings",
    "DataSettings",
    "DatasetProvider",
    "EmptyOptions",
    "InMemoryProvider",
    "JobCallback",
    "JobStrategy",
    "LossSettings",
    "MeshPlan",
    "ModelProvider",
    "ModelSettings",
    "PluginError",
    "PreparedRun",
    "RunSettings",
    "SFTSettings",
    "TrainingJob",
    "dataset_provider_names",
    "load_plugins",
    "read_config",
    "register_dataset_provider",
    "register_loss",
    "register_model_provider",
    "register_strategy",
    "registered_components",
]
