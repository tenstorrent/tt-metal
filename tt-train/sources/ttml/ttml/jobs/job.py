# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""``TrainingJob``: one config in, one training run out, orchestrated through a registered :class:`JobStrategy`.

``TrainingJob`` holds no training loop and imports no strategy directly. Each training method (built-in SFT, future
GRPO, or a fused specialized trainer) implements :class:`~ttml.jobs.strategies.JobStrategy` and plugs in via
:func:`~ttml.jobs.strategies.register_strategy`:

- ``setup(config)`` loads plug-ins, reads the config (``ttml.jobs.config``), delegates all pre-device validation and
  preparation to ``strategy.prepare(...)``, then opens the device mesh (when ``prepared.mesh`` is set), seeds RNGs,
  builds the model (when ``prepared.model_provider`` is set) and trainer, and loads any resume state. Any failure goes
  to ``on_setup_error`` and is re-raised.
- ``train()`` runs the trainer once per ``setup``. Any exception goes to ``on_train_error`` and is re-raised; the
  trainer's ``on_train_end`` fires only when its run finishes.
- ``cleanup()`` runs any optional ``strategy.cleanup(trainer)``, frees the run and closes the device; it can run
  twice, and after any failure. The callbacks stay, so one ``TrainingJob`` runs one config after another, as a service
  does.
"""

from __future__ import annotations

import gc
import logging
import sys
import traceback
from typing import Any, Mapping, Optional, Sequence

import ttml
from ttml.common.utils import set_seed
from ttml.trainers import TrainerCallback

from .callbacks import JobCallback
from .config import read_config
from .data import DatasetProvider
from .device import close_mesh
from .plugins import load_plugins
from .strategies import get_strategy

logger = logging.getLogger(__name__)


def _clear_exception_frames(exc: Optional[BaseException]) -> None:
    """Release local references pinned by exited frames of *exc* (cause, context, and exception groups)."""
    seen: set[int] = set()
    stack: list[BaseException] = [exc] if exc is not None else []
    while stack:
        cur = stack.pop()
        if id(cur) in seen:
            continue
        seen.add(id(cur))
        if cur.__traceback__ is not None:
            traceback.clear_frames(cur.__traceback__)
        for nxt in (cur.__cause__, cur.__context__, *getattr(cur, "exceptions", ())):
            if nxt is not None:
                stack.append(nxt)


class TrainingJob:
    """Runs configs (the YAML train.py reads, with a registered strategy block), one at a time, on the strategy's
    trainer.

    Args:
        callbacks: Trainer callbacks for every run; ``JobCallback``s also get the two error hooks.
        dataset: A ``DatasetProvider`` to use instead of the one the config names (tests, a service with its own data).
    """

    def __init__(self, callbacks: Sequence[TrainerCallback] = (), dataset: Optional[DatasetProvider] = None) -> None:
        self.callbacks = list(callbacks)
        self._dataset = dataset
        self._reset()

    def _reset(self) -> None:
        self.config: Any = None
        self.strategy: Any = None
        self.trainer: Any = None
        self._cleanup_trainer: Any = None
        self._failed_exc: Optional[BaseException] = None
        self.built: Any = None  # the BuiltModel (or None for strategies that build inside build_trainer)
        self.tokenizer: Any = None
        self.total_steps: Optional[int] = None
        self._mesh: Any = None
        self._mesh_open = False
        self._trained = False

    @property
    def model(self) -> Any:
        """The model being trained (a ``LoraModel`` for a LoRA run, or ``trainer.model`` for fused strategies)."""
        if self.built is not None:
            return self.built.model
        return getattr(self.trainer, "model", None)

    def _fire(self, hook: str, *args: Any) -> None:
        """An error hook on every ``JobCallback``: one that raises is logged, and the others still run."""
        for cb in list(self.callbacks):
            if isinstance(cb, JobCallback):
                try:
                    getattr(cb, hook)(*args)
                except Exception:  # noqa: BLE001 -- the original failure is what the caller must see
                    logger.error("%s.%s failed\n%s", type(cb).__name__, hook, traceback.format_exc().rstrip())

    # ── setup ──

    def setup(self, config: Any) -> None:
        """Check *config*, then open the device and build the run. A config is a YAML mapping or an already-parsed
        strategy settings object. Any failure goes to ``on_setup_error`` and is re-raised."""
        try:
            if self.config is not None:
                self.cleanup()
            self._failed_exc = None
            load_plugins()
            if isinstance(config, Mapping):
                config = read_config(config)
            self.config = config
            self._build(config)
        except BaseException as exception:
            self._failed_exc = exception
            self._fire("on_setup_error", self, exception)
            raise

    def _build(self, config: Any) -> None:
        strategy = get_strategy(getattr(config, "strategy", None))
        self.strategy = strategy
        prepared = strategy.prepare(config, dataset=self._dataset)
        self.strategy = prepared.strategy
        self.tokenizer = getattr(prepared.model_provider, "tokenizer", None)
        self.total_steps = prepared.total_steps

        # The device (when managed by TrainingJob), then the run.
        if prepared.mesh is not None:
            prepared.mesh.open()
            self._mesh = prepared.mesh
            self._mesh_open = True
        set_seed(prepared.seed)
        if prepared.model_provider is not None:
            self.built = prepared.model_provider.build()
            if prepared.checkpoints is not None:
                prepared.checkpoints.built = self.built
        trainer = prepared.strategy.build_trainer(prepared, self.built, self.callbacks)
        self._cleanup_trainer = trainer
        if prepared.resume_path is not None:
            resumed = trainer.load_checkpoint(prepared.resume_path)
            step = getattr(trainer, "step", resumed)
            if step is None:
                logger.info("resumed from %s", prepared.resume_path)
            else:
                logger.info("resumed from %s at step %s", prepared.resume_path, step)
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
            self._failed_exc = exception
            self._fire("on_train_error", self.trainer, exception)
            raise

    # ── cleanup ──

    def cleanup(self) -> None:
        """Free the run and close the device. Safe to call more than once, and after a failure anywhere in ``setup``
        or ``train``; the callbacks are kept for the next run."""
        strategy = self.strategy
        trainer = self._cleanup_trainer if self._cleanup_trainer is not None else self.trainer
        mesh, mesh_open = self._mesh, self._mesh_open
        failed_exc = self._failed_exc
        try:
            if strategy is not None:
                cleanup_fn = getattr(strategy, "cleanup", None)
                if callable(cleanup_fn):
                    try:
                        cleanup_fn(trainer)
                    except Exception:  # noqa: BLE001 -- always finish resetting and closing the mesh
                        logger.error("%s.cleanup failed\n%s", type(strategy).__name__, traceback.format_exc().rstrip())
                cleanup_fn = None
        finally:
            strategy = trainer = None
            if mesh_open:
                try:
                    ttml.autograd.AutoContext.get_instance().reset_graph()
                except Exception:  # noqa: BLE001 -- nothing to reset without a device
                    pass
            self._reset()
            if failed_exc is not None:
                _clear_exception_frames(failed_exc)
                failed_exc = None
            if mesh_open:
                active_exc = sys.exc_info()[1]
                if active_exc is not None:
                    _clear_exception_frames(active_exc)
                    active_exc = None
            gc.collect()
            if mesh_open:
                if mesh is not None and callable(getattr(mesh, "close", None)):
                    mesh.close()
                else:
                    close_mesh()
