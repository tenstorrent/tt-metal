# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Training jobs: a config in, a training run out, on the existing trainers.

    from ttml.jobs import SFTJobConfig, TrainingJob

    job = TrainingJob(callbacks=[...])
    try:
        job.setup(SFTJobConfig.model_validate(request))
        job.train()
    finally:
        job.cleanup()

A job's config is one class per strategy (``SFTJobConfig``) built from shared blocks: the model (a HuggingFace
checkpoint, with LoRA), the device mesh, the data, the optimizer, the run and the checkpoints. See ``job`` for what
the job does around the trainer, and ``datasets`` for where examples come from.
"""

from .config import (
    CheckpointSettings,
    DataSettings,
    DeviceSettings,
    JobConfig,
    LoraSettings,
    ModelSettings,
    RunSettings,
    SFTJobConfig,
)
from .datasets import DatasetProvider, InMemoryProvider, build_provider, provider_names, register_provider
from .job import JobCallback, TrainingJob
from . import sft_data  # registers the sst2, alpaca and custom providers

__all__ = [
    "CheckpointSettings",
    "DataSettings",
    "DatasetProvider",
    "DeviceSettings",
    "InMemoryProvider",
    "JobCallback",
    "JobConfig",
    "LoraSettings",
    "ModelSettings",
    "RunSettings",
    "SFTJobConfig",
    "TrainingJob",
    "build_provider",
    "provider_names",
    "register_provider",
]
