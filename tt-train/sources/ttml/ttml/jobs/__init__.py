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
``ttml.jobs.config`` describes it; ``read_config`` validates every block with strict Pydantic schemas and no device.
"""

from ._block import Block, EmptyOptions
from .callbacks import JobCallback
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
from .strategies import JobStrategy, PreparedRun, register_strategy
from .strategies.sft import LossContext, LossSettings, SFTSettings, register_loss

__all__ = [
    "Block",
    "BuiltModel",
    "DataSettings",
    "DatasetProvider",
    "EmptyOptions",
    "InMemoryProvider",
    "JobCallback",
    "JobStrategy",
    "LossContext",
    "LossSettings",
    "MeshPlan",
    "ModelProvider",
    "ModelSettings",
    "PreparedRun",
    "RunSettings",
    "SFTSettings",
    "TrainingJob",
    "dataset_provider_names",
    "read_config",
    "register_dataset_provider",
    "register_loss",
    "register_model_provider",
    "register_strategy",
]
