# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""``TrainingJob``: one config in, one training run out, on the existing trainers.

``TrainingJob`` holds no training loop: SFT runs ``ttml.trainers.SFTTrainer``. It puts the run's components together
and owns what is around the loop:

- ``setup(config)`` loads the plug-ins, reads the config (``ttml.jobs.config``), then has every component check
  itself with no device open: the mesh, the batch split over data-parallel devices, the optimizer, the loss, the
  provider registries, the model (its provider finds and checks it), the data, the run's length, and the state it
  resumes from. Only then does it open the device and build the model, the trainer and its data, and load that state.
  Any failure goes to ``on_setup_error`` and is re-raised.
- ``train()`` runs the trainer, which also validates before the first step and validates and saves the last
  (``sft_config``'s ``eval_on_start``, ``eval_on_end`` and ``checkpoint.save_last``). Any exception, a callback's
  included, goes to ``on_train_error`` and is re-raised; the trainer's ``on_train_end`` fires only when its run
  finished.
- ``cleanup()`` frees the run and closes the device; it can run twice, and after any failure. The callbacks stay, so
  one ``TrainingJob`` runs one config after another, as a service does.
"""

from __future__ import annotations

import gc
import logging
from typing import Any, Mapping, Optional, Sequence

import ttml
from ttml.common.utils import set_seed
from ttml.trainers import TrainerCallback

from . import sft
from .callbacks import JobCallback
from .checkpoint import Checkpoints
from .config import check_optimizer, read_config, run_length
from .data import DatasetProvider, build_dataset_provider, check_dataset_provider, load_examples
from .device import close_mesh, plan_mesh
from .model import build_model_provider, check_model_provider
from .plugins import load_plugins

logger = logging.getLogger(__name__)


class TrainingJob:
    """Runs configs (the YAML train.py reads, with a strategy block: ``ttml.jobs.config``), one at a time, on the
    existing trainers.

    Args:
        callbacks: Trainer callbacks for every run; ``JobCallback``s also get the two error hooks.
        dataset: A ``DatasetProvider`` to use instead of the one ``sft_config.data.provider`` names (tests, a service
            with its own data).
    """

    def __init__(self, callbacks: Sequence[TrainerCallback] = (), dataset: Optional[DatasetProvider] = None) -> None:
        self.callbacks = list(callbacks)
        self._dataset = dataset
        self._reset()

    def _reset(self) -> None:
        self.config: Optional[sft.SFTSettings] = None
        self.trainer: Any = None
        self.built: Any = None  # the BuiltModel
        self.tokenizer: Any = None
        self.total_steps: Optional[int] = None
        self._mesh_open = False
        self._trained = False

    @property
    def model(self) -> Any:
        """The model being trained (a ``LoraModel`` for a LoRA run)."""
        return self.built.model if self.built is not None else None

    def _fire(self, hook: str, *args: Any) -> None:
        """An error hook on every ``JobCallback``: one that raises is logged, and the others still run."""
        for cb in self.callbacks:
            if isinstance(cb, JobCallback):
                try:
                    getattr(cb, hook)(*args)
                except Exception:  # noqa: BLE001 -- the original failure is what the caller must see
                    logger.exception("%s.%s failed", type(cb).__name__, hook)

    # ── setup ──

    def setup(self, config: sft.SFTSettings | Mapping[str, Any]) -> None:
        """Check *config*, then open the device and build the run. A config is the mapping a YAML file holds (or a
        request's); it is read here, after the plug-ins load. Any failure goes to ``on_setup_error`` and is
        re-raised."""
        try:
            if self.config is not None:
                self.cleanup()
            load_plugins()
            if not isinstance(config, sft.SFTSettings):
                config = read_config(config)
            self.config = config
            self._build(config)
        except BaseException as exception:
            self._fire("on_setup_error", self, exception)
            raise

    def _build(self, config: sft.SFTSettings) -> None:
        # Pure in-memory checks first so config typos fail before downloading checkpoints or loading data.
        mesh = plan_mesh(config.device)
        mesh.check_batch(config.data.batch_size, "training_config.batch_size")
        check_optimizer(config.optimizer)
        sft.check(config)
        check_model_provider(config.model.provider)
        if self._dataset is None:
            check_dataset_provider(config.data.provider)

        # Resolve model, checkpoints, and data (still with no device open).
        model = build_model_provider(config.model, mesh)
        self.tokenizer = model.tokenizer
        checkpoints = Checkpoints(config, model) if config.checkpoint is not None else None
        dataset = (
            self._dataset
            if self._dataset is not None
            else build_dataset_provider(config.data, model.tokenizer, config.model.max_sequence_length)
        )
        examples = load_examples(dataset, config.data)
        if examples.validation:
            mesh.check_batch(
                config.data.validation_batch_size,
                "training_config.validation_batch_size (by default half of training_config.batch_size)",
            )
        elif config.run.eval_interval:
            logger.warning(
                "training_config.eval_every is %d, but the data has no validation examples: the run won't validate",
                config.run.eval_interval,
            )
        self.total_steps = run_length(config.run, examples.batches_per_epoch)
        resume = checkpoints.find_resume(self.total_steps) if checkpoints is not None else None

        # The device, then the run.
        mesh.open()
        self._mesh_open = True
        set_seed(config.run.seed)
        self.built = model.build()
        if checkpoints is not None:
            checkpoints.built = self.built
        trainer = sft.build_trainer(
            config, self.built, examples, mesh, model.tokenizer, self.total_steps, self.callbacks, checkpoints
        )
        if resume is not None:
            trainer.load_checkpoint(resume)
            logger.info("resumed from %s at step %d", resume, trainer.step)
        self.trainer = trainer

    # ── train ──

    def train(self) -> None:
        """Run the config set up last on its trainer. Runs once per ``setup``. Any exception goes to
        ``on_train_error`` and is re-raised."""
        if self.trainer is None:
            raise RuntimeError("TrainingJob.setup(config) must succeed before train()")
        if self._trained:
            raise RuntimeError("train() runs once per setup(); call setup(config) again")
        self._trained = True
        try:
            self.trainer.train()
        except BaseException as exception:
            self._fire("on_train_error", self.trainer, exception)
            raise

    # ── cleanup ──

    def cleanup(self) -> None:
        """Free the run and close the device. Safe to call more than once, and after a failure anywhere in ``setup``
        or ``train``; the callbacks are kept for the next run."""
        mesh_open = self._mesh_open
        if mesh_open:
            try:
                ttml.autograd.AutoContext.get_instance().reset_graph()
            except Exception:  # noqa: BLE001 -- nothing to reset without a device
                pass
        self._reset()
        gc.collect()
        if mesh_open:
            close_mesh()
