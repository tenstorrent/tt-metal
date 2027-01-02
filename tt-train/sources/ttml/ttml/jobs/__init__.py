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
Each component is a module of its own (``job``, ``callbacks``, ``config``, ``device``, ``checkpoint``, ``export``,
``model``, ``data``, ``plugins``, and ``strategies/``), and components a model bring-up or service adds are registered
by name:

- a training strategy (e.g. a fused model+loss trainer): ``register_strategy``;
- a model provider: ``register_model_provider``;
- a dataset provider: ``register_dataset_provider``;
- a loss: ``register_loss``;
- an optimizer: ``ttml.optimizers.register_optimizer``.

Code outside ttml registers them as a plug-in, which ``load_plugins`` loads (see ``ttml.jobs.plugins``).

A preset (``ttml.jobs.presets``) binds a registered trainable model to how it trains on a kind of hardware with a
method: the config's mesh, components, and the limits it was run at. ``apply_preset(name, job)`` lays a job over one; a
plug-in registers its own with ``register_trainable_model`` and ``register_preset``.

Note: The component, strategy, trainable-model, and preset registries exported here (``register_model_provider``,
``register_dataset_provider``, ``register_loss``, ``register_strategy``, ``register_trainable_model``,
``register_preset``) are provisional while the layer-level registries (#71311, #71312, #71313), generalized job config
(#71314), and trainer-registration contract (#71316) are finalized.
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
from .export import export_training_checkpoint
from .job import TrainingJob
from .model import (
    BuiltModel,
    ModelProvider,
    ModelSettings,
    register_model_provider,
)
from .plugins import PluginError, load_plugins, registered_components
from .presets import (
    Preset,
    TrainableModel,
    apply_preset,
    find_presets,
    get_preset,
    get_trainable_model,
    presets,
    register_preset,
    register_trainable_model,
    trainable_models,
)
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
    "Preset",
    "RunSettings",
    "SFTSettings",
    "TrainableModel",
    "TrainingJob",
    "apply_preset",
    "dataset_provider_names",
    "export_training_checkpoint",
    "find_presets",
    "get_preset",
    "get_trainable_model",
    "load_plugins",
    "presets",
    "read_config",
    "register_dataset_provider",
    "register_loss",
    "register_model_provider",
    "register_preset",
    "register_strategy",
    "register_trainable_model",
    "registered_components",
    "trainable_models",
]
