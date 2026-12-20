# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Supervised Fine-Tuning (SFT) trainer."""

from __future__ import annotations

import logging
import os
import pickle
import sys
import warnings
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Callable, Optional

if TYPE_CHECKING:
    from ttml.modules.lora import LoraConfig

import numpy as np
import ttnn
from tqdm import tqdm

logger = logging.getLogger(__name__)

import ttml
from ttml.common.profiler_utils import profiler_marker
from ttml.common.schedulers import LambdaScheduler, linear_warmup_lambda
from ttml.common.utils import apply_precision, no_grad, resolve_str_path
from ttml.datasets import Batch, TTMLDataloader
from ttml.trainers.callback import TrainerCallback


@dataclass
class SFTConfig:
    """Configuration for :class:`SFTTrainer`.

    Training-loop cadence and default learning-rate settings live here.
    Optimizer-specific parameters should be passed via the *optimizer*
    argument of :class:`SFTTrainer` instead.

    Attributes:
        max_steps: Total number of optimiser steps.
        gradient_accumulation_steps: Micro-batches accumulated before each
            optimiser step.
        eval_interval: Run evaluation every *N* steps (0 to disable).
        save_interval: Save a checkpoint every *N* steps (0 to disable).
        checkpoint_dir: Directory for checkpoint files.
        seed: Optional RNG seed for reproducibility.
        max_seq_len: Maximum sequence length (currently unused; kept for
            backward compatibility).
        learning_rate: Used only when ``optimizer`` is ``None``: the lr of the
            default AdamW the trainer creates. With an explicit optimizer, its own
            ``lr`` (per param group) is the peak LR and this field is ignored,
            because the schedule multiplies the optimizer's initial LRs.
        warmup_steps: Linear warmup steps for the default schedule.
        max_grad_norm: Maximum gradient norm for clipping (0 to disable).
        log_interval: Update the progress bar / fire ``on_step_end``
            callbacks every *N* steps.
        gradient_checkpointing: Enable activation recomputation to reduce
            memory usage at the cost of ~30 % extra compute.  Sets the
            model's ``runner_type`` to ``MemoryEfficient``.
        eval_on_start: Also validate before the first step, after
            ``on_train_begin``, when the run starts fresh at step 0 (a resumed
            run does not, even if resumed from step 0). Without an eval
            dataloader it does nothing, as ``eval_interval`` does.
        eval_on_end: Also validate after the last step, before
            ``on_train_end``, unless the run already validated at that step
            (via ``eval_interval`` or, when 0 steps ran, ``eval_on_start``).
            Without an eval dataloader it does nothing.
        save_on_end: Also save the last step (when ``step > 0``), after its
            validation and before ``on_train_end``, unless the run just did at
            its ``save_interval`` or resumed from that step.
    """

    # ---- loop ----
    max_steps: int = 1000
    gradient_accumulation_steps: int = 1
    eval_interval: int = 200
    save_interval: int = 500
    checkpoint_dir: str = "checkpoints"
    # If non-empty, checkpoint files are named "{checkpoint_prefix}_step_{N}.pkl"
    # instead of "step_{N}.pkl".
    checkpoint_prefix: str = ""
    seed: Optional[int] = None
    max_seq_len: int = 1024
    learning_rate: float = 2e-5
    warmup_steps: int = 0
    max_grad_norm: float = 0.0
    log_interval: int = 1
    gradient_checkpointing: bool = False
    # If True, tqdm progress bar (and its loss/lr postfix) is suppressed.
    disable_progress_bar: bool = False
    # ---- start and end of the run (off by default) ----
    eval_on_start: bool = False
    eval_on_end: bool = False
    save_on_end: bool = False


class SFTTrainer:
    """Supervised fine-tuning trainer for Tenstorrent devices.

    The trainer owns the training loop, optimizer, and scheduler.  It knows
    nothing about model internals or dataset structure — only the interfaces
    defined by :class:`~ttml.modules.module_base.AbstractModuleBase` and
    :class:`~ttml.datasets.TTMLDataloader`.

    Multi-device training (DDP / FSDP / HSDP): supply a **collate function**
    that shards batch tensors across the mesh (via
    ``shard_tensor_to_mesh_mapper``); gradients are all-reduced automatically
    each step across the present ``dp`` / ``fsdp`` axes.

    Loss aggregation across devices is handled automatically via a default
    ``concat_mesh_to_tensor_composer(device, 0)``.  Pass a custom
    ``loss_composer`` to override.

    Example::

        from ttml.trainers import SFTConfig, SFTTrainer

        trainer = SFTTrainer(
            model=model,
            train_dataloader=train_loader,
            eval_dataloader=eval_loader,
            config=SFTConfig(max_steps=5_000, learning_rate=2e-5, max_grad_norm=1.0),
            optimizer={"type": "AdamW", "lr": 2e-5, "weight_decay": 0.01},
        )
        trainer.train()
    """

    def __init__(
        self,
        model: Any,
        train_dataloader: TTMLDataloader,
        eval_dataloader: Optional[TTMLDataloader],
        config: SFTConfig,
        optimizer: Any = None,
        peft_config: Optional[LoraConfig] = None,
        lr_schedule: Optional[Callable[[int], float]] = None,
        callbacks: Optional[list[TrainerCallback]] = None,
        compute_loss_func: Optional[Callable] = None,
        loss_composer: Any = None,
        attention_mask: Any = None,
        checkpoint_saver: Optional[Callable[["SFTTrainer", str], Optional[str | os.PathLike[str]]]] = None,
        checkpoint_loader: Optional[Callable[["SFTTrainer", str], int]] = None,
        *,
        lr_lambda: Optional[Callable[[int], float]] = None,
        precision: Optional[dict] = None,
    ) -> None:
        """
        Args:
            model: Model to fine-tune.
            train_dataloader: Training data loader.
            eval_dataloader: Evaluation data loader (may be ``None``).
            config: Trainer configuration.
            optimizer: One of:
                - A ``ttml.optimizers.OptimizerBase`` instance (used directly).
                - A ``dict`` with at least a ``"type"`` key, forwarded to
                  ``ttml.optimizers.create_optimizer(dict, model.parameters())``.
                - ``None`` (default) -- creates a default AdamW with
                  ``learning_rate=config.learning_rate``.
            peft_config: Optional PEFT configuration (e.g. :class:`LoraConfig`).
                When provided the model is automatically wrapped with the
                appropriate adapter (currently :class:`LoraModel`).
            lr_schedule: Deprecated, use ``lr_lambda``. Callable ``step -> LR``:
                the first param group's LR, with the other groups keeping their
                ratio to it (like the deprecated ``optimizer.set_lr``).
            callbacks: Optional list of :class:`TrainerCallback` instances.
            compute_loss_func: Optional callable ``(model_output, batch) -> loss``
                that replaces the default masked cross-entropy.  Must return a
                scalar :class:`ttml.autograd.Tensor` loss already reduced over
                batch and sequence dimensions.  When this hook is provided the
                caller is fully responsible for applying ``batch.loss_mask``
                (or any other prompt/pad masking strategy); the default masking
                logic is bypassed entirely.
            loss_composer: Optional mesh composer passed to
                ``loss.to_numpy(composer=...)`` when extracting scalar loss
                values for logging. By default a `concat_mesh_to_tensor_composer` with dim=0 is used.
                (Covers both single-device and multi-device DDP configurations.)
            attention_mask: Optional attention mask passed as the second
                argument to ``model(input_ids, mask)``.  ``None`` (default)
                lets the model generate a causal mask on the fly.
            checkpoint_saver: Optional ``(trainer, path) -> str | os.PathLike | None``
                that replaces the default thin save (which stores only
                ``{step, model_state}``).  Caller is free to serialise
                tokenizer, configs, RNG, etc.  If it returns a ``str`` or
                ``os.PathLike`` path, ``on_save`` reports that path as a ``str``.
            checkpoint_loader: Optional ``(trainer, path) -> int`` that
                restores ``model.parameters()`` from ``path`` and returns
                the step the checkpoint was taken at.  Called by
                :meth:`load_checkpoint` to support resume.
            lr_lambda: Optional callable ``step -> factor``. Every step, each
                param group's LR is set to ``factor`` times that group's initial
                LR (PyTorch's ``LambdaLR``), so param groups keep their ratios.
                ``None`` (default) -- linear warmup over
                ``config.warmup_steps``, then a constant factor of 1.
            precision: The YAML's ``training_config.precision`` block as a
                dict (e.g. ``{"master_dtype": "float32", "reduce_dtype":
                "float32"}``), applied with
                ``ttml.common.utils.apply_precision`` after the LoRA wrapping
                and before the optimizer is built from a dict or the default.
                ``None`` (default) means no block, as in ``create_optimizer``:
                the parameters keep their dtype and no reduce dtype is stored.
                With a ready optimizer instance nothing is applied, and passing
                a block raises ``ValueError``: that optimizer's state is
                already sized for the parameters' dtype.

        Note:
            When ``config.gradient_checkpointing`` is ``True`` the model's
            ``runner_type`` is switched to ``MemoryEfficient``, which
            recomputes activations during backward instead of caching them.
        """
        if config.seed is not None:
            ttml.autograd.AutoContext.get_instance().set_seed(config.seed)

        if peft_config is not None:
            from ttml.modules.lora import LoraModel

            model = LoraModel(model, peft_config)

        if config.gradient_checkpointing:
            self._enable_gradient_checkpointing(model)

        self.model = model
        self.train_dataloader = train_dataloader
        self.eval_dataloader = eval_dataloader
        self.config = config
        self.step = 0  # 0-based; incremented after each optimizer step
        self._saved_step: Optional[int] = None  # the step of the newest checkpoint saved or loaded
        self._in_eval: bool = False

        self._optimizer = self._build_optimizer(optimizer, precision)
        self._warn_about_fp32_frozen_parameters()
        if lr_schedule is not None:
            if lr_lambda is not None:
                raise ValueError("pass lr_lambda or the deprecated lr_schedule, not both")
            warnings.warn(
                "SFTTrainer(lr_schedule=...) is deprecated; pass lr_lambda (step -> factor of each param group's "
                "initial LR) instead",
                DeprecationWarning,
                stacklevel=2,
            )
            initial_lr = self._optimizer.get_initial_lr()
            if initial_lr == 0.0:
                raise ValueError("lr_schedule needs a non-zero initial LR to scale from; pass lr_lambda instead")
            lr_lambda = lambda step: lr_schedule(step) / initial_lr
        self._lr_lambda = lr_lambda if lr_lambda is not None else linear_warmup_lambda(config.warmup_steps)
        self._attention_mask = attention_mask
        self._callbacks = callbacks or []
        self._compute_loss_override = compute_loss_func
        self._loss_composer = self._build_loss_composer(loss_composer)
        self._checkpoint_saver = checkpoint_saver
        self._checkpoint_loader = checkpoint_loader
        self._mask_validated = False

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def optimizer(self):
        return self._optimizer

    @property
    def epoch(self) -> Optional[int]:
        """The 0-based epoch of the training data the last step trained on (before the first step, of the data the
        run starts on), as the train dataloader counts it (``InMemoryDataloader.epoch``); None for a dataloader that
        counts no epochs. A step whose micro-batches run past the end of an epoch is in the next one."""
        return getattr(self.train_dataloader, "epoch", None)

    def train(self) -> None:
        """Run the full training loop.

        The dataloader is cycled automatically: when one epoch ends the
        iterator is reset so that ``max_steps`` is always reached regardless
        of dataset size.

        ``config.eval_on_start``, ``eval_on_end`` and ``save_on_end`` add a
        validation before the first step and a validation and a save after
        the last.
        """
        self.model.train()
        for cb in list(self._callbacks):
            cb.on_train_begin(self)
        cfg = self.config
        validated = None  # the step this run last validated, which its end doesn't validate again
        if cfg.eval_on_start and self.step == 0 and self._saved_step is None and self.eval_dataloader is not None:
            self._eval()
            validated = self.step
        data_iter = iter(self.train_dataloader)

        def _next_batch() -> Batch:
            nonlocal data_iter
            try:
                return next(data_iter)
            except StopIteration:
                data_iter = iter(self.train_dataloader)
                return next(data_iter)

        # Compilation finishes after the first iteration of THIS run; track the starting step so the
        # marker fires on resume too, not only when self.step happens to equal 1.
        start_step = self.step
        # self.step (restored by load_checkpoint) is the step count of record, so the scheduler is not checkpointed:
        # it is built on the first step, offset to start at self.step. lr_lambda gets the 0-based step index.
        scheduler = None
        bar = tqdm(range(self.step, cfg.max_steps), desc="SFTTrainer", disable=cfg.disable_progress_bar)
        for _ in bar:
            # LR for the step about to run: applied when the scheduler is built, then by each step().
            if scheduler is None:
                scheduler = LambdaScheduler(self._optimizer, lambda step: self._lr_lambda(start_step + step))
            else:
                scheduler.step()
            lr = scheduler.get_last_lrs()[0]  # logged, like HF's ``lr_scheduler.get_last_lr()[0]``
            self._optimizer.zero_grad()

            micro_losses = []
            for _ in range(cfg.gradient_accumulation_steps):
                batch = _next_batch()
                profiler_marker(None, "dataloader_step_done")

                loss = self._compute_loss(batch)
                micro_loss = float(loss.to_numpy(ttnn.DataType.FLOAT32, composer=self._loss_composer).mean())
                micro_losses.append(micro_loss)
                profiler_marker(None, "forward_pass_done")
                for cb in list(self._callbacks):
                    cb.on_after_forward(self, batch, micro_loss)

                if cfg.gradient_accumulation_steps > 1:
                    loss = ttml.ops.binary.mul(loss, 1.0 / cfg.gradient_accumulation_steps)
                loss.backward(False)
                profiler_marker(None, "backward_pass_done")
                for cb in list(self._callbacks):
                    cb.on_after_backward(self, batch)
                ttml.autograd.AutoContext.get_instance().reset_graph()

            ttml.sync_gradients(self.model.parameters())

            for cb in list(self._callbacks):
                cb.on_before_optimizer_step(self)

            # After the sync: the norm adds up a sharded gradient's pieces over its sharded axes and counts a
            # replicated one once, so replicated copies must already match (DDP mean, partial gradients summed).
            if cfg.max_grad_norm > 0:
                ttml.core.clip_grad_norm(self.model.parameters(), cfg.max_grad_norm, 2.0, False)

            profiler_marker(None, "gradient_sync_done")

            self._optimizer.step()
            self.step += 1

            profiler_marker(None, "optimizer_step_done")

            step_loss = float(np.mean(micro_losses))
            if cfg.log_interval > 0 and self.step % cfg.log_interval == 0:
                bar.set_postfix({"loss": f"{step_loss:.4f}", "lr": f"{lr:.2e}"}, refresh=False)
            for cb in list(self._callbacks):
                cb.on_step_end(self, self.step, step_loss, lr)

            is_last = self.step == cfg.max_steps
            should_eval = self.eval_dataloader is not None and (
                (cfg.eval_interval > 0 and self.step % cfg.eval_interval == 0) or (is_last and cfg.eval_on_end)
            )
            if should_eval:
                self._eval(
                    report=lambda val_loss: bar.set_postfix(
                        {
                            "loss": f"{step_loss:.4f}",
                            "val_loss": f"{val_loss:.4f}",
                            "lr": f"{lr:.2e}",
                        },
                        refresh=False,
                    )
                )
                validated = self.step

            if cfg.save_interval > 0 and self.step % cfg.save_interval == 0 and self.step > 0:
                self._save()

            profiler_marker(None, f"iteration_{self.step}", dump_results=True)
            if self.step == start_step + 1:
                profiler_marker(None, "compilation_finished")

        if cfg.eval_on_end and validated != self.step and self.eval_dataloader is not None:
            self._eval()
        if cfg.save_on_end and self.step > 0 and self._saved_step != self.step:
            self._save()
        for cb in list(self._callbacks):
            cb.on_train_end(self)

    def _checkpoint_path(self) -> str:
        """Path used for the current-step checkpoint (honors `config.checkpoint_prefix`)."""
        name = f"step_{self.step}.pkl"
        if self.config.checkpoint_prefix:
            name = f"{self.config.checkpoint_prefix}_{name}"
        return os.path.join(self.config.checkpoint_dir, name)

    def remove_callback(self, cb: TrainerCallback) -> None:
        """Detach ``cb`` from the trainer's callback list.

        Safe to call from inside a callback method — event iteration takes a
        snapshot of the list, so the removed callback finishes the current
        event but receives no further events.
        """
        try:
            self._callbacks.remove(cb)
        except ValueError:
            # cb is not registered — removal is idempotent, so a missing entry is a no-op.
            pass

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _compute_loss(self, batch: Batch):
        """Forward pass + loss computation.

        If *compute_loss_func* was provided it is called instead of the
        default masked cross-entropy.
        """
        logits = self.model(batch.input_ids, self._attention_mask)  # [B, 1, T, V]
        if self._compute_loss_override is not None:
            return self._compute_loss_override(logits, batch)

        # Validate loss_mask normalisation: for a standard SFT collate the mask
        # should sum to B*T (one entry per token position).  A large deviation
        # usually indicates a custom collate that forgot to normalise.
        # Checked once on the first non-empty training batch — repeating it
        # would force a device→host sync every step, and eval_on_start must not
        # consume or falsely trigger training-mask validation.
        if not self._in_eval and batch.loss_mask is not None and not self._mask_validated:
            mask_np = batch.loss_mask.to_numpy(ttnn.DataType.FLOAT32, composer=self._loss_composer)
            B, _, T, _ = mask_np.shape
            expected = float(B * T)
            actual = float(mask_np.sum(dtype=np.float64))
            if np.count_nonzero(mask_np):
                self._mask_validated = True
                # use relative tolerance to avoid BF16 precision issues
                if not np.isfinite(actual) or abs(actual - expected) / expected > 0.01:
                    logger.warning(
                        "loss_mask sum (%.2f) differs from expected B*T (%d). "
                        "If you are using a custom collate function, make sure "
                        "the mask is correctly normalised.",
                        actual,
                        int(expected),
                    )

        loss = ttml.parallel.cross_entropy_loss(logits, batch.labels, ttml.ops.ReduceType.NONE)  # [B, 1, T, 1]
        if batch.loss_mask is not None:
            loss = loss * batch.loss_mask  # zero out prompt + padding
        return ttml.ops.unary.mean(loss)

    def _eval(self, report: Optional[Callable[[float], None]] = None) -> float:
        """Run one pass over the eval dataloader, fire ``on_eval_end(step, loss)`` and return the loss.

        With the default masked cross-entropy loss, the validation loss is the mean over every scored token across the
        eval dataloader (canceling bf16 ``loss_mask`` scale quantization and ignoring 0-token batches). With a custom
        ``compute_loss_func`` (which bypasses ``batch.loss_mask``), each batch is weighted by its global input-token
        count (or 1 when ``batch.input_ids`` has no shape). ``report(loss)``, when given, runs before ``on_eval_end``;
        the loop shows the loss on its progress bar. On exception, the autograd graph is reset, a stateful
        ``eval_dataloader`` is restored to its pre-eval position, and the model returns to train mode.
        """
        stateful_eval = (
            self.eval_dataloader
            if hasattr(self.eval_dataloader, "get_state_dict") and hasattr(self.eval_dataloader, "set_state_dict")
            else None
        )
        saved_eval_state = stateful_eval.get_state_dict() if stateful_eval is not None else None
        self.model.eval()
        self._in_eval = True
        total, tokens = 0.0, 0
        try:
            with no_grad():
                for batch in self.eval_dataloader:
                    loss = self._compute_loss(batch)
                    batch_loss = float(loss.to_numpy(ttnn.DataType.FLOAT32, composer=self._loss_composer).mean())
                    batch_sum, batch_tokens = self._eval_batch_contribution(batch, batch_loss)
                    ttml.autograd.AutoContext.get_instance().reset_graph()
                    if batch_tokens:  # a batch with nothing to score adds nothing, not even a NaN
                        total += batch_sum
                        tokens += batch_tokens
        except BaseException:
            if stateful_eval is not None and saved_eval_state is not None:
                stateful_eval.set_state_dict(saved_eval_state)
            raise
        finally:
            self._in_eval = False
            ttml.autograd.AutoContext.get_instance().reset_graph()
            self.model.train()
        val_loss = total / tokens if tokens else float("nan")
        if report is not None:
            report(val_loss)
        for cb in list(self._callbacks):
            cb.on_eval_end(self, self.step, val_loss)
        return val_loss

    @staticmethod
    def _tensor_num_elements(tensor: Any) -> int:
        """Global element count of *tensor*, or 1 when *tensor* carries no shape (e.g. a stub batch)."""
        if tensor is None:
            return 1
        if isinstance(tensor, ttml.autograd.Tensor):
            return int(np.prod(ttml.Sharding.from_tensor(tensor).global_shape))
        shape = getattr(tensor, "shape", None)
        if callable(shape):
            shape = shape()
        if shape is not None:
            return int(np.prod(shape))
        return 1

    def _eval_batch_contribution(self, batch: Batch, batch_loss: float) -> tuple[float, int]:
        """Return ``(weighted_loss_sum, token_count)`` for one eval batch.

        - Default masked loss with ``batch.loss_mask``: gathers the logical global mask (avoiding TP duplication and
          local-vs-global unit mismatches), requires non-negative weights, counts nonzero scored tokens, and rescales
          by ``mask.size / mask.sum()`` so bf16 quantization of ``(B*T)/K`` cancels out (assuming uniform per-token
          weights within each batch, as produced by globally-normalized collates like ``sft_collate_fn``).
        - Default loss without ``batch.loss_mask`` or custom ``compute_loss_func`` (which bypasses ``batch.loss_mask``):
          weights by the global number of input positions (falling back to 1 when ``batch.input_ids`` has no shape).
        """
        if self._compute_loss_override is not None or batch.loss_mask is None:
            n = self._tensor_num_elements(batch.input_ids)
            return batch_loss * n, n
        if isinstance(batch.loss_mask, ttml.autograd.Tensor):
            mask = np.asarray(ttml.Sharding.from_tensor(batch.loss_mask).gather(batch.loss_mask), dtype=np.float32)
        else:
            mask = np.asarray(
                batch.loss_mask.to_numpy(ttnn.DataType.FLOAT32, composer=self._loss_composer), dtype=np.float32
            )
        if not np.all(np.isfinite(mask)) or np.any(mask < 0):
            raise ValueError(
                "SFTTrainer default eval loss requires finite, non-negative loss_mask weights; "
                "pass compute_loss_func for signed or custom weights"
            )
        batch_tokens = int(np.count_nonzero(mask))
        if batch_tokens == 0:
            return 0.0, 0
        mask_sum = float(mask.sum(dtype=np.float64))
        # On the default masked-mean path, batch_loss = (1 / N) * sum_{scored}(ce_i * w), where w = mask_sum / K;
        # multiplying by (N / mask_sum) * K recovers sum_{scored}(ce_i) and cancels bf16 rounding of (B*T)/K.
        return batch_loss * (mask.size / mask_sum) * batch_tokens, batch_tokens

    def _save(self) -> None:
        """Save the current step through :meth:`_save_checkpoint` and fire ``on_save(step, path)``."""
        save_path = self._save_checkpoint()
        self._saved_step = self.step
        for cb in list(self._callbacks):
            cb.on_save(self, self.step, save_path)

    def _save_checkpoint(self) -> str:
        """Persist a checkpoint via ``checkpoint_saver`` (or the default); returns where it was written.

        The default saver stores ``{step, model_state}`` (model parameters as
        FLOAT32 numpy arrays).  When ``checkpoint_saver`` was provided to
        ``__init__`` it is called instead — callers use this hook to embed
        tokenizers, configs, RNG state, etc. A saver that writes somewhere other
        than the path it is given (a directory, say) returns that path (a ``str``
        or a ``pathlib.Path``), which ``on_save`` then reports as a ``str``; one
        that returns ``None`` wrote to the given path.
        ``ttml.trainers.DcpCheckpointing`` saves and loads full resumable checkpoints
        across meshes (bit-exact on the same mesh).

        .. note::
            When a ``peft_config`` is used and the model is wrapped in
            :class:`LoraModel`, the default saver currently saves *all*
            parameters (base + LoRA).  Ideally only the LoRA adapter weights
            should be persisted to keep checkpoints small.

            TODO: when ``peft_config`` is set, filter ``self.model.parameters()``
            to save only LoRA adapter parameters (e.g. those whose name contains
            ``lora_``).
        """
        os.makedirs(self.config.checkpoint_dir, exist_ok=True)
        path = self._checkpoint_path()

        if self._checkpoint_saver is not None:
            written = self._checkpoint_saver(self, path)
            if written is None:
                return path
            return resolve_str_path(written, "checkpoint_saver return value")

        state = {}
        for name, param in self.model.parameters().items():
            tensor = param.tensor if hasattr(param, "tensor") else param
            # In multi-device (DDP) setups parameter tensors are distributed across
            # the mesh, so the underlying host storage carries the full mesh shape
            # (e.g. [1, 64]) and ``to_numpy()`` without a composer trips the
            # single-buffer assertion in ``host_buffer::get_host_buffer``.
            # ``ttnn.get_device_tensors(device_tensor)[0]`` does not help: the
            # returned tensor still references the parent mesh storage and hits
            # the same error once moved to host.
            #
            # Aggregate via the loss composer (concat along tensor dim 0). Since
            # DDP replicates weights, every device holds an identical copy, so
            # the first ``per_replica_dim0`` rows of the concatenated array are
            # exactly one replica.
            # TODO: support TP / sharded parameters with a model-aware composer.
            param_np = tensor.to_numpy(ttnn.DataType.FLOAT32, composer=self._loss_composer)
            per_replica_dim0 = tensor.shape()[0]
            state[name] = param_np[:per_replica_dim0]

        with open(path, "wb") as f:
            pickle.dump({"step": self.step, "model_state": state}, f)
        return path

    def load_checkpoint(self, path: str) -> int:
        """Restore training state from a checkpoint and advance ``self.step``.

        Delegates to ``checkpoint_loader`` if one was supplied; otherwise reads
        the default ``{step, model_state}`` format and loads parameters with
        ``ttml.autograd.assign_numpy``, in the dtype each is stored in.  Returns
        the step the checkpoint was taken at.
        Call before :meth:`train` — the loop iterates from ``self.step`` to
        ``cfg.max_steps`` so resume picks up exactly where the run stopped.
        """
        if self._checkpoint_loader is not None:
            step = int(self._checkpoint_loader(self, path))
            self.step = self._saved_step = step
            return step

        with open(path, "rb") as f:
            ckpt = pickle.load(f)
        step = int(ckpt["step"])
        model_state = ckpt["model_state"]

        params = self.model.parameters()
        for name, arr in model_state.items():
            if name not in params:
                continue
            ttml.autograd.assign_numpy(params[name], arr)

        self.step = self._saved_step = step
        return step

    def _build_optimizer(self, optimizer: Any, precision: Optional[dict] = None):
        """Resolve the *optimizer* argument into an ``OptimizerBase``.

        * ``OptimizerBase`` instance -- returned as-is; *precision* must be ``None``.
        * ``dict`` -- forwarded to ``ttml.optimizers.create_optimizer``.
        * ``None`` -- a default AdamW is created with ``learning_rate=config.learning_rate``.

        For a dict or the default, *precision* is applied to the model first.
        """
        if isinstance(optimizer, ttml.optimizers.OptimizerBase):
            if precision is not None:
                raise ValueError(
                    "SFTTrainer: precision is applied before the optimizer is created, but this optimizer already "
                    "exists with its state sized for the current parameters. Apply the block when you create it "
                    "(ttml.common.utils.create_optimizer with the whole config), or pass the optimizer as a dict."
                )
            return optimizer

        apply_precision(self.model, precision)

        if isinstance(optimizer, dict):
            return ttml.optimizers.create_optimizer(optimizer, self.model.parameters())

        # Default: AdamW with lr from config
        return ttml.optimizers.create_optimizer(
            {"type": "AdamW", "lr": self.config.learning_rate},
            self.model.parameters(),
        )

    def _warn_about_fp32_frozen_parameters(self) -> None:
        """A frozen parameter stored in fp32, such as a LoRA base converted before it was wrapped, takes 4 bytes plus
        its 2-byte bf16 view while training only reads the view: warn once, naming one of them."""
        frozen_fp32 = [
            name
            for name, tensor in self.model.parameters().items()
            if not tensor.get_requires_grad() and tensor.dtype() == ttnn.DataType.FLOAT32
        ]
        if frozen_fp32:
            logger.warning(
                "SFTTrainer: %d frozen parameter(s), such as %s, are stored in fp32. Training doesn't update them, "
                "so they cost 6 bytes per element instead of 2; apply the precision block after freezing (for LoRA, "
                "pass it as precision=) rather than before.",
                len(frozen_fp32),
                frozen_fp32[0],
            )

    def _build_loss_composer(self, loss_composer: Optional[Any] = None):
        """Create a mesh composer for aggregating loss across devices."""
        if loss_composer is not None:
            return loss_composer
        device = ttml.autograd.AutoContext.get_instance().get_device()
        return ttml.core.distributed.concat_mesh_to_tensor_composer(device, 0)

    @staticmethod
    def _enable_gradient_checkpointing(model: Any) -> None:
        """Switch the model's runner type to ``MemoryEfficient``.

        Works with both bare models (Llama, NanoGPT) and LoraModel wrappers.
        The model config is a frozen dataclass, so we replace it wholesale.
        """
        target = model.model if hasattr(model, "model") else model
        cfg = getattr(target, "config", None)
        if cfg is None or not hasattr(cfg, "runner_type"):
            return
        target.config = replace(cfg, runner_type=ttml.models.RunnerType.MemoryEfficient)
