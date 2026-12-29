# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""``TrainingJob``: one config in, one training run out, orchestrated through a registered :class:`JobStrategy`.

``TrainingJob`` holds no training loop and imports no strategy directly. Each training method (built-in SFT, future
GRPO, or a fused specialized trainer) implements :class:`~ttml.jobs.strategies.JobStrategy` and registers via
:func:`~ttml.jobs.strategies.register_strategy`:

- ``setup(config)`` reads the config (``ttml.jobs.config``), delegates all pre-device validation and preparation to
  ``strategy.prepare(...)``, then opens ``prepared.mesh``, seeds RNGs, and builds ``prepared.model_provider`` and the
  trainer. Any failure goes to ``on_setup_error`` and is re-raised.
- ``train()`` runs the trainer once per ``setup``. Any exception goes to ``on_train_error`` and is re-raised; the
  trainer's ``on_train_end`` fires only when its run finishes.
- ``cleanup()`` frees the run and closes the device; it can run twice, and after any failure. The callbacks stay, so one
  ``TrainingJob`` runs one config after another, as a service does.
"""

from __future__ import annotations

import gc
import inspect
import logging
import os
import sys
import traceback
from typing import Any, Mapping, Optional, Sequence

import ttml
from ttml.common.utils import set_seed
from ttml.trainers import TrainerCallback

from .callbacks import JobCallback
from .config import read_config
from .data import DatasetProvider
from .plugins import load_plugins
from .strategies import get_strategy

logger = logging.getLogger(__name__)


_TTML_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + os.sep
_ASYNC_CODE_FLAGS = inspect.CO_COROUTINE | inspect.CO_ITERABLE_COROUTINE | inspect.CO_ASYNC_GENERATOR


def _starts_in_job_frames(tb: Any) -> bool:
    """True when *tb*'s outermost frame belongs to ``ttml`` and is not a caller coroutine frame."""
    code = tb.tb_frame.f_code
    if code.co_flags & _ASYNC_CODE_FLAGS:
        return False
    return os.path.abspath(code.co_filename).startswith(_TTML_ROOT)


def _clear_exception_frames(inner_tb: Any, exc: Optional[BaseException]) -> None:
    """Release local references pinned by frames inside the job (leaving caller frames untouched, so e.g. an
    ``asyncio.to_thread(job.cleanup)`` caller's coroutine frame stays intact — including for chained exceptions raised
    while handling an earlier failure)."""
    if inner_tb is not None:
        traceback.clear_frames(inner_tb)
    if exc is None:
        return
    seen: set[int] = {id(exc)}
    stack: list[BaseException] = []
    sub = getattr(exc, "exceptions", None)
    children = sub if isinstance(sub, tuple) else ()
    for nxt in (exc.__cause__, exc.__context__, *children):
        if isinstance(nxt, BaseException):
            stack.append(nxt)
    while stack:
        cur = stack.pop()
        if id(cur) in seen:
            continue
        seen.add(id(cur))
        if cur.__traceback__ is not None and _starts_in_job_frames(cur.__traceback__):
            traceback.clear_frames(cur.__traceback__)
        sub = getattr(cur, "exceptions", None)
        children = sub if isinstance(sub, tuple) else ()
        for nxt in (cur.__cause__, cur.__context__, *children):
            if isinstance(nxt, BaseException):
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
        self._failed_frames: list[tuple[Any, BaseException]] = []
        self.built: Any = None
        self.tokenizer: Any = None
        self.total_steps: Optional[int] = None
        self._mesh: Any = None
        self._mesh_open = False
        self._prev_grad_mode: Any = None
        self._trained = False

    @property
    def model(self) -> Any:
        """The model being trained (a ``LoraModel`` for a LoRA run, or the base model for a full fine-tune)."""
        return self.built.model if self.built is not None else None

    def _fire(self, hook: str, *args: Any) -> None:
        """An error hook on every ``JobCallback``: one that raises (including ``SystemExit``) is logged, and the
        others still run so the original failure is never masked; ``KeyboardInterrupt`` still propagates."""
        for cb in list(self.callbacks):
            if isinstance(cb, JobCallback):
                try:
                    getattr(cb, hook)(*args)
                except (Exception, SystemExit):  # noqa: BLE001 -- the original failure is what the caller must see
                    logger.error("%s.%s failed\n%s", type(cb).__name__, hook, traceback.format_exc().rstrip())
                except BaseException as hook_exc:
                    self._failed_frames.append((hook_exc.__traceback__, hook_exc))
                    raise

    # ── setup ──

    def setup(self, config: Mapping[str, Any]) -> None:
        """Check *config* (a YAML config mapping), then open the device and build the run. Any failure goes to
        ``on_setup_error`` and is re-raised."""
        try:
            if self.config is not None:
                self._cleanup(suppress_close_error=False)
            self._failed_frames.clear()
            load_plugins()
            if not isinstance(config, Mapping):
                raise ValueError(f"the config must be a mapping, got {config!r}")
            parsed = read_config(config, has_dataset=self._dataset is not None, _load_plugins=False)
            self.config = parsed
            self._build(parsed)
        except BaseException as exception:
            self._failed_frames.append(
                (exception.__traceback__.tb_next if exception.__traceback__ is not None else None, exception)
            )
            self._fire("on_setup_error", self, exception)
            raise

    def _build(self, config: Any) -> None:
        strategy = get_strategy(getattr(config, "strategy", None))
        self.strategy = strategy
        prepared = strategy.prepare(config, dataset=self._dataset)
        self.strategy = prepared.strategy
        self.tokenizer = (
            getattr(prepared.model_provider, "tokenizer", None) if prepared.model_provider is not None else None
        )
        self.total_steps = prepared.total_steps

        # Open the device mesh, ensure gradients are enabled, then build the model (when provided) and trainer.
        prepared.mesh.open()
        self._mesh = prepared.mesh
        self._mesh_open = True
        ctx = ttml.autograd.AutoContext.get_instance()
        self._prev_grad_mode = ctx.get_gradient_mode() if hasattr(ctx, "get_gradient_mode") else None
        ctx.set_gradient_mode(ttml.autograd.GradMode.ENABLED)
        set_seed(prepared.seed)
        self.built = prepared.model_provider.build() if prepared.model_provider is not None else None
        if prepared.checkpoints is not None:
            prepared.checkpoints.built = self.built
        trainer = prepared.strategy.build_trainer(prepared, self.built, self.callbacks)
        # Clear prior checkpoints only after device open, model build, and trainer build all succeed.
        if prepared.checkpoints is not None and prepared.checkpoints.settings.fresh:
            prepared.checkpoints.clear_for_fresh()
        if prepared.resume_path is not None:
            step = trainer.load_checkpoint(prepared.resume_path)
            logger.info("resumed from %s at step %d", prepared.resume_path, step)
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
            self._failed_frames.append(
                (exception.__traceback__.tb_next if exception.__traceback__ is not None else None, exception)
            )
            self._fire("on_train_error", self.trainer, exception)
            raise

    # ── cleanup ──

    def cleanup(self) -> None:
        """Free the run and close the device. Safe to call more than once, and after a failure anywhere in ``setup``
        or ``train``; the callbacks are kept for the next run."""
        self._cleanup(suppress_close_error=sys.exc_info()[0] is not None)

    def _cleanup(self, *, suppress_close_error: bool) -> None:
        mesh, mesh_open = self._mesh, self._mesh_open
        failed_frames = self._failed_frames
        prev_grad_mode = self._prev_grad_mode
        if mesh_open:
            ctx = ttml.autograd.AutoContext.get_instance()
            try:
                ctx.reset_graph()
            except Exception:  # noqa: BLE001 -- nothing to reset without a device
                pass
            if prev_grad_mode is not None:
                try:
                    ctx.set_gradient_mode(prev_grad_mode)
                except Exception:  # noqa: BLE001 -- best-effort restore
                    pass
        self._reset()
        try:
            for failed_tb, failed_exc in failed_frames:
                _clear_exception_frames(failed_tb, failed_exc)
            failed_frames.clear()
            gc.collect()
        finally:
            if mesh_open:
                try:
                    mesh.close()
                except Exception:  # noqa: BLE001 -- never mask an actively unwinding exception
                    if not suppress_close_error:
                        raise
                    logger.error("mesh.close() failed during cleanup\n%s", traceback.format_exc().rstrip())
