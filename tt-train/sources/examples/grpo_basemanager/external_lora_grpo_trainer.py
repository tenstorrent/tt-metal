# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""LoRA / off-policy MIS / KL-to-base subclass of `ttml.trainers.GRPOTrainer`.

Keeps all external-bridge, pre-built `LoraModel`, Masked Importance Sampling (MIS),
and Schulman k3 KL-to-base logic out of core `ttml.trainers.grpo_trainer`, while
reusing `GRPOTrainer`'s monitoring (`GRPOMonitor`), precision handling, optimizer /
LR-scheduler construction, callback timing, and `train()` lifecycle.
"""

from __future__ import annotations

import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import ttml
import ttnn
from ttml.common.utils import (
    apply_precision,
    create_optimizer,
    deallocate_tensors,
    no_grad,
    resolve_pad_token_id,
)
from ttml.modules import RunMode
from ttml.trainers.grpo_trainer.distributed import resolve_batch_layout
from ttml.trainers.grpo_trainer.grpo_trainer import (
    GRPOConfig,
    GRPOMonitor,
    GRPOTrainer,
    RolloutBatch,
    _build_lr_scheduler,
    iter_micro_batch,
    layout_microbatch,
    place_old_nlog_probs,
    upload_micro_advantages,
)
from ttml.trainers.grpo_trainer.rollout_batch_source import RolloutBatchSource, ScoredRolloutBatch


def compute_mis_mask_and_diagnostics(
    old_nlog_np: np.ndarray,
    new_nlog_np: np.ndarray,
    mask_np: np.ndarray,
    *,
    is_clip_min: float = 0.5,
    is_clip_max: float = 2.0,
) -> Tuple[np.ndarray, float, float, float]:
    """Compute Masked Importance Sampling indicator ``[is_clip_min, is_clip_max]`` and diagnostics on host.

    ``old_nlog_np`` and ``new_nlog_np`` are ``[B, Tp]`` negative log-probs (``-log p``), so
    ``old_nlog_np - new_nlog_np == log pi_new - log pi_old``.

    Returns ``(pg_mask_f32 [B, Tp], logp_gap_abs, is_oob_frac, ess_norm)``.
    """
    comp_bool = mask_np > 0
    raw_log_ratio = old_nlog_np - new_nlog_np
    log_ratio = np.clip(raw_log_ratio, -10.0, 10.0)
    ratio = np.exp(log_ratio)

    in_bounds = comp_bool & (ratio >= is_clip_min) & (ratio <= is_clip_max)
    n_comp = int(comp_bool.sum())
    if n_comp == 0:
        return in_bounds.astype(np.float32), 0.0, 0.0, 0.0

    raw_c = raw_log_ratio[comp_bool]
    ratio_c = ratio[comp_bool]
    in_bounds_c = in_bounds[comp_bool]
    gap_abs = float(np.abs(raw_c).mean())
    is_oob_frac = float((~in_bounds_c).mean())
    ess_num = float(ratio_c.sum() ** 2)
    ess_den = float(n_comp * (ratio_c**2).sum()) + 1e-8
    ess_norm = ess_num / ess_den
    return in_bounds.astype(np.float32), gap_abs, is_oob_frac, ess_norm


class _TrainableParametersView:
    """Thin adapter exposing only trainable (``requires_grad=True``) parameters to ``create_optimizer``."""

    def __init__(self, params: dict) -> None:
        self._params = params

    def parameters(self) -> dict:
        return self._params


def _trainable_parameters(model: Any) -> dict:
    """Filter ``model.parameters()`` to tensors with ``get_requires_grad() == True``."""
    params = model.parameters()
    if not params:
        return params
    return {
        name: tensor
        for name, tensor in params.items()
        if not hasattr(tensor, "get_requires_grad") or tensor.get_requires_grad()
    }


class ExternalLoRAGRPOTrainer(GRPOTrainer):
    """`GRPOTrainer` subclass for pre-built LoRA models with external rollout sources, MIS, and KL-to-base."""

    def __init__(
        self,
        *,
        model: Any,
        tokenizer: Any,
        rollout_batch_source: RolloutBatchSource,
        config: GRPOConfig,
        optimizer_dict: dict,
        weight_sync_hook: Optional[Callable[[Any, int], Any]] = None,
        is_clip_min: float = 0.5,
        is_clip_max: Optional[float] = 2.0,
        kl_beta: float = 0.02,
        callbacks: Optional[List[Any]] = None,
        model_source: Optional[str] = None,
    ) -> None:
        if model is None:
            raise ValueError("ExternalLoRAGRPOTrainer: 'model' is required.")
        if tokenizer is None:
            raise ValueError("ExternalLoRAGRPOTrainer: 'tokenizer' is required.")
        if rollout_batch_source is None:
            raise ValueError("ExternalLoRAGRPOTrainer: 'rollout_batch_source' is required.")
        if config is None:
            raise ValueError("ExternalLoRAGRPOTrainer: 'config' is required.")
        if optimizer_dict is None or not isinstance(optimizer_dict, dict) or "type" not in optimizer_dict:
            raise ValueError(
                "ExternalLoRAGRPOTrainer: 'optimizer_dict' must be a dict with a 'type' key."
            )
        if weight_sync_hook is not None and not callable(weight_sync_hook):
            raise TypeError("ExternalLoRAGRPOTrainer: 'weight_sync_hook' must be callable.")
        if kl_beta < 0.0:
            raise ValueError(f"ExternalLoRAGRPOTrainer: 'kl_beta' must be >= 0 (got {kl_beta}).")
        if is_clip_max is not None:
            if is_clip_min <= 0.0:
                raise ValueError(f"ExternalLoRAGRPOTrainer: 'is_clip_min' must be > 0 (got {is_clip_min}).")
            if is_clip_max < is_clip_min:
                raise ValueError(
                    f"ExternalLoRAGRPOTrainer: 'is_clip_max' ({is_clip_max}) must be >= 'is_clip_min' ({is_clip_min})."
                )

        # Initialize GRPOTrainer attributes directly so setup_ttml_model / dataset_func are skipped.
        self.config = config
        self.optimizer_dict = optimizer_dict
        self.callbacks: List[Any] = list(callbacks or [])
        self.model_source = model_source
        self.reward_funcs: List[Callable[..., List[float]]] = []
        self.reward_func = None
        self._reward_func_names: List[str] = []

        self.is_clip_min: float = float(is_clip_min)
        self.is_clip_max: Optional[float] = None if is_clip_max is None else float(is_clip_max)
        self.kl_beta: float = float(kl_beta)
        self._weight_sync_hook: Optional[Callable[[Any, int], Any]] = weight_sync_hook

        self.model: Any = model
        self.tokenizer: Any = tokenizer
        self.rollout_sampler = None

        self.metrics: dict = {}
        self.global_step: int = 0
        self._step_start_time: float = 0.0
        self._weight_sync_time_s: float = 0.0
        self._train_called: bool = False
        self._rollout_client: Any = None
        self._rollout_mesh: Any = None
        self._rollout_server: Any = None

        if not config.disable_default_monitor:
            if not any(isinstance(cb, GRPOMonitor) or type(cb).__name__ == "GRPOMonitor" for cb in self.callbacks):
                self.callbacks.append(GRPOMonitor(config))

        if hasattr(self.model, "train"):
            self.model.train()
        apply_precision(self.model, self.config.precision)

        self._batch_layout = resolve_batch_layout()
        self._pad_token = int(resolve_pad_token_id(self.tokenizer))

        all_params = self.model.parameters()
        trainable_params = _trainable_parameters(self.model)
        if all_params and not trainable_params:
            raise ValueError(
                "ExternalLoRAGRPOTrainer: pre-built model has no trainable parameters (all requires_grad=False)."
            )
        self._optimizer = create_optimizer(_TrainableParametersView(trainable_params), self.optimizer_dict)
        self._completions_per_microbatch = config.per_device_train_batch_size * self._batch_layout.num_shards
        self._monitor_cb = next((cb for cb in self.callbacks if isinstance(cb, GRPOMonitor)), None)

        self.rollout_batch_source: RolloutBatchSource = rollout_batch_source
        if hasattr(rollout_batch_source, "__len__"):
            self._num_generation_batches: Optional[int] = int(len(rollout_batch_source))
        elif getattr(rollout_batch_source, "num_batches", None) is not None:
            self._num_generation_batches = int(rollout_batch_source.num_batches)
        else:
            self._num_generation_batches = None

        sched_batches = (
            self._num_generation_batches if self._num_generation_batches is not None else config.prompts_to_train
        )
        total_optimizer_steps = max(1, sched_batches * config.num_iterations)
        self._lr_scheduler = _build_lr_scheduler(self._optimizer, config, total_optimizer_steps)

    def _record_batch_metrics(self, scored: ScoredRolloutBatch, wait_s: float) -> None:
        rollout, rewards = scored.rollout, scored.rewards
        self.metrics["generation_time_s"] = scored.generation_time_s
        self.metrics["reward_time_s"] = scored.reward_time_s
        self.metrics["rollout_wait_s"] = wait_s
        if scored.reward_components:
            for name, arr in scored.reward_components.items():
                self.metrics[f"{name}_mean"] = float(arr.mean()) if arr.size else 0.0

        self.metrics["reward_mean"] = float(rewards.mean()) if rewards.size else 0.0
        self.metrics["reward_std"] = float(rewards.std()) if rewards.size else 0.0

        if rollout.loss_mask is not None:
            lens = [
                int((np.asarray(rollout.loss_mask[i]).reshape(-1)[: len(c)] > 0).sum())
                for i, c in enumerate(rollout.completions)
            ]
        else:
            lens = [len(c) for c in rollout.completions]
        self.metrics["mean_completion_len"] = (sum(lens) / len(lens)) if lens else 0.0
        self.metrics["min_completion_len"] = min(lens) if lens else 0
        self.metrics["max_completion_len"] = max(lens) if lens else 0
        self.metrics["rollout_weight_version"] = rollout.weight_version
        self.metrics["rollouts_dropped"] = scored.rollouts_dropped

        if scored.extra_metrics:
            for key, value in scored.extra_metrics.items():
                self.metrics[key] = value

        cfg = self.config
        if cfg.log_completions and cfg.num_completions_to_print > 0:
            k = cfg.num_completions_to_print
            self.metrics["prompts"] = [self.tokenizer.decode(p) for p in rollout.prompts[:k]]
            self.metrics["completions"] = [
                self.tokenizer.decode(c, skip_special_tokens=True) for c in rollout.completions[:k]
            ]
            self.metrics["rewards"] = rewards[:k].tolist()

    def _optimize(self, batch: RolloutBatch, advantages_np: np.ndarray) -> None:
        assert (
            self.model.get_run_mode() == RunMode.TRAIN
        ), "ExternalLoRAGRPOTrainer: model left in eval mode (a sampler or callback didn't restore it)"
        self._optimizer.zero_grad()
        mb = self._completions_per_microbatch
        global_len = len(batch.completions)
        use_mis = self.is_clip_max is not None
        use_kl = self.kl_beta > 0.0
        if use_kl and not hasattr(self.model, "disable_adapter"):
            raise RuntimeError(
                "ExternalLoRAGRPOTrainer: kl_beta > 0 requires a model supporting disable_adapter() (e.g. LoraModel)."
            )

        micro_batch_logprobs = []
        mis_gaps: List[float] = []
        mis_oob_fracs: List[float] = []
        mis_ess_norms: List[float] = []
        loss_sum = 0.0
        pg_loss_sum = 0.0
        kl_sum = 0.0

        for i, (p, c) in enumerate(iter_micro_batch(batch.prompts, batch.completions, mb)):
            rows = slice(i * mb, i * mb + len(c))
            loss_mask_rows = batch.loss_mask[rows] if batch.loss_mask is not None else None
            inputs, targets, mask_np, Tp = layout_microbatch(p, c, self._pad_token, loss_mask=loss_mask_rows)
            old_np = place_old_nlog_probs(p, c, batch.logprobs[rows], Tp)

            # DRAM-safe ordering: run reference forward under no_grad() + disable_adapter()
            # BEFORE policy forward so saved activations from the grad pass are not resident
            # at the same time as the base-model forward pass.
            nlog_ref = None
            if use_kl:
                with no_grad(), self.model.disable_adapter():
                    nlog_ref = self._compute_policy_nlog_probs(inputs, targets)
                nlog_ref.set_requires_grad(False)

            nlog_new = self._compute_policy_nlog_probs(inputs, targets)
            new_np = nlog_new.to_numpy(ttnn.DataType.FLOAT32, composer=self._batch_layout.composer)

            pg_mask_np = None
            if use_mis:
                pg_mask_np, gap_abs, is_oob_frac, ess_norm = compute_mis_mask_and_diagnostics(
                    old_np,
                    new_np,
                    mask_np,
                    is_clip_min=self.is_clip_min,
                    is_clip_max=self.is_clip_max,
                )
                mis_gaps.append(gap_abs)
                mis_oob_fracs.append(is_oob_frac)
                mis_ess_norms.append(ess_norm)

            loss_stats = self._compute_mis_kl_loss_and_backward(
                nlog_new,
                mask_np,
                old_np,
                advantages_np[rows],
                global_len,
                pg_mask_np=pg_mask_np,
                nlog_ref=nlog_ref,
            )
            loss_sum += loss_stats["loss"]
            pg_loss_sum += loss_stats["pg_loss"]
            kl_sum += loss_stats["kl_to_base"]

            to_free = [nlog_new] if nlog_ref is None else [nlog_new, nlog_ref]
            deallocate_tensors(to_free)
            micro_batch_logprobs.append((old_np, new_np, mask_np, advantages_np[rows]))

        self._record_clipping_stats(micro_batch_logprobs)
        self.metrics["loss"] = loss_sum
        self.metrics["pg_loss"] = pg_loss_sum
        self.metrics["kl_to_base"] = kl_sum
        if mis_gaps:
            self.metrics["logp_gap_abs"] = float(np.mean(mis_gaps))
            self.metrics["is_oob_frac"] = float(np.mean(mis_oob_fracs))
            self.metrics["ess_norm"] = float(np.mean(mis_ess_norms))

    def _compute_mis_kl_loss_and_backward(
        self,
        nlog_new: ttml.autograd.Tensor,
        mask_np: np.ndarray,
        old_np: np.ndarray,
        adv_slice: np.ndarray,
        global_len: int,
        *,
        pg_mask_np: Optional[np.ndarray] = None,
        nlog_ref: Optional[ttml.autograd.Tensor] = None,
    ) -> Dict[str, float]:
        """Compute clamped-ratio clipped GRPO + MIS + Schulman k3 KL loss, backward, and reset_graph()."""
        new_val = nlog_new.get_value()
        nlog_old = ttml.autograd.Tensor.from_numpy(old_np, new_val.layout, new_val.dtype, self._batch_layout.mapper)
        nlog_old.set_requires_grad(False)
        assert list(nlog_old.shape()) == list(
            nlog_new.shape()
        ), f"pi_old shape {nlog_old.shape()} != pi shape {nlog_new.shape()}"

        to_deallocate: List[Any] = [nlog_old]
        B_local, Tp = [int(d) for d in nlog_new.shape()]
        ddp_world_size = self._batch_layout.grad_sync_world_size
        per_device_batch_len = float(global_len) / float(ddp_world_size)
        eps = float(self.config.epsilon)

        delta = ttml.ops.unary.clip(nlog_old - nlog_new, -10.0, 10.0)
        ratio = ttml.ops.unary.exp(delta)
        clipped_ratio = ttml.ops.unary.clip(ratio, 1.0 - eps, 1.0 + eps)

        if B_local == 1 and self._batch_layout.mapper is None:
            adv_scalar = float(adv_slice[0])
            surr1 = ratio * adv_scalar
            surr2 = clipped_ratio * adv_scalar
        else:
            adv_slice_val = upload_micro_advantages(
                adv_slice, self._batch_layout.mapper, self._batch_layout.num_shards
            )
            adv_ttml = ttml.autograd.create_tensor(adv_slice_val, requires_grad=False)
            to_deallocate.append(adv_ttml)
            surr1 = ratio * adv_ttml
            surr2 = clipped_ratio * adv_ttml
        surr = ttml.ops.binary.min(surr1, surr2)

        active_pg_mask_np = (pg_mask_np if pg_mask_np is not None else mask_np).astype(np.float32)
        if B_local == 1 and self._batch_layout.mapper is None:
            n_pg = float(active_pg_mask_np.sum())
            pg_weight_tt = ttml.autograd.Tensor.from_numpy(active_pg_mask_np, new_val.layout, new_val.dtype)
            pg_weight_tt.set_requires_grad(False)
            pg_scale = (-float(Tp) / (n_pg * per_device_batch_len)) if n_pg > 0.0 else 0.0
        else:
            pg_row_counts = np.maximum(active_pg_mask_np.sum(axis=1, keepdims=True), 1.0)
            pg_weight_np = (active_pg_mask_np / pg_row_counts).astype(np.float32)
            pg_weight_tt = ttml.autograd.Tensor.from_numpy(
                pg_weight_np, new_val.layout, new_val.dtype, self._batch_layout.mapper
            )
            pg_weight_tt.set_requires_grad(False)
            pg_scale = -float(B_local) * float(Tp) / per_device_batch_len
        to_deallocate.append(pg_weight_tt)

        weighted_surr_4d = ttml.ops.reshape.reshape(surr * pg_weight_tt, [1, 1, B_local, Tp])
        pg_loss = ttml.ops.unary.mean(weighted_surr_4d) * pg_scale
        to_deallocate.append(pg_loss)

        def _read_scalar(tensor: Any) -> float:
            arr = tensor.to_numpy(ttnn.DataType.FLOAT32, composer=self._batch_layout.composer)
            return float(np.asarray(arr, dtype=np.float32).mean())

        kl_beta = self.kl_beta
        kl_val = 0.0
        if kl_beta > 0.0 and nlog_ref is not None:
            # Schulman k3 KL estimator: exp(ref_lp - new_lp) - (ref_lp - new_lp) - 1
            # With negative log-probs: ref_lp - new_lp == new_nlog - ref_nlog.
            kl_diff = ttml.ops.unary.clip(nlog_new - nlog_ref, -10.0, 10.0)
            ones_tt = ttml.autograd.Tensor.from_numpy(
                np.ones(mask_np.shape, dtype=np.float32), new_val.layout, new_val.dtype, self._batch_layout.mapper
            )
            ones_tt.set_requires_grad(False)
            kl_tok = ttml.ops.unary.exp(kl_diff) - kl_diff - ones_tt

            comp_mask_f32 = mask_np.astype(np.float32)
            if B_local == 1 and self._batch_layout.mapper is None:
                n_comp = float(comp_mask_f32.sum())
                kl_weight_tt = ttml.autograd.Tensor.from_numpy(comp_mask_f32, new_val.layout, new_val.dtype)
                kl_weight_tt.set_requires_grad(False)
                kl_scale = (float(Tp) / (n_comp * per_device_batch_len)) if n_comp > 0.0 else 0.0
            else:
                comp_row_counts = np.maximum(comp_mask_f32.sum(axis=1, keepdims=True), 1.0)
                kl_weight_np = (comp_mask_f32 / comp_row_counts).astype(np.float32)
                kl_weight_tt = ttml.autograd.Tensor.from_numpy(
                    kl_weight_np, new_val.layout, new_val.dtype, self._batch_layout.mapper
                )
                kl_weight_tt.set_requires_grad(False)
                kl_scale = float(B_local) * float(Tp) / per_device_batch_len

            weighted_kl_4d = ttml.ops.reshape.reshape(kl_tok * kl_weight_tt, [1, 1, B_local, Tp])
            kl_loss = ttml.ops.unary.mean(weighted_kl_4d) * kl_scale
            kl_val = _read_scalar(kl_loss)
            total_loss = pg_loss + kl_loss * kl_beta
            to_deallocate.extend([ones_tt, kl_weight_tt, kl_loss, total_loss])
        else:
            total_loss = pg_loss

        pg_val = _read_scalar(pg_loss)
        total_val = _read_scalar(total_loss)

        total_loss.backward(retain_graph=False)
        ttml.autograd.AutoContext.get_instance().reset_graph()
        deallocate_tensors(to_deallocate)
        return {"loss": total_val, "pg_loss": pg_val, "kl_to_base": kl_val}

    def _apply_gradients(self) -> None:
        if self._batch_layout.fsdp_enabled:
            ttml.sync_gradients(self.model.parameters())
        elif self._batch_layout.ddp_context_enabled:
            ttml.core.distributed.synchronize_gradients(self.model.parameters())
        elif self._batch_layout.ddp_enabled:
            ttml.sync_gradients(self.model.parameters())

        for cb in self.callbacks:
            self._time_callback(cb, "on_before_optimizer_step", self)

        if self.config.use_clip_grad_norm:
            grad_norm_t = ttml.core.clip_grad_norm(
                self.model.parameters(),
                self.config.clip_grad_norm_max_norm,
            )
            if grad_norm_t is not None and hasattr(grad_norm_t, "to_numpy"):
                self.metrics["grad_norm"] = float(
                    np.asarray(grad_norm_t.to_numpy(ttnn.DataType.FLOAT32), dtype=np.float32).reshape(-1)[0]
                )
                deallocate_tensors([grad_norm_t])

        self.metrics["lr"] = self._optimizer.get_lr()
        self._optimizer.step()
        self._optimizer.zero_grad()
        if self._lr_scheduler is not None:
            self._lr_scheduler.step()

    def _run_post_step_weight_sync(self, *, is_last_mini_epoch: bool) -> None:
        """Invoke external source weight sync and/or ``weight_sync_hook`` right after an optimizer step."""
        sync_time_s = 0.0
        ran = False
        if is_last_mini_epoch:
            ran = True
            sync_time_s += float(self.rollout_batch_source.update_weights(self.model, self.global_step) or 0.0)
        if self._weight_sync_hook is not None:
            ran = True
            t0 = time.perf_counter()
            hook_result = self._weight_sync_hook(self.model, self.global_step)
            elapsed = time.perf_counter() - t0
            if isinstance(hook_result, (int, float)):
                sync_time_s += float(hook_result)
            else:
                sync_time_s += elapsed
                if isinstance(hook_result, dict):
                    self.metrics["weight_sync_info"] = hook_result
        if ran:
            self.metrics["weight_sync_time_s"] = self.metrics.get("weight_sync_time_s", 0.0) + sync_time_s

    def _train_policy(self) -> None:
        try:
            for cb in self.callbacks:
                cb.on_train_begin(self)
            for scored in self._iter_scored_batches():
                if scored.rollout.advantages is not None:
                    advantages_np = np.asarray(scored.rollout.advantages, dtype=np.float32).reshape(-1)
                    if advantages_np.shape[0] != len(scored.rollout.completions):
                        raise ValueError(
                            f"RolloutBatch.advantages length ({advantages_np.shape[0]}) != "
                            f"len(completions) ({len(scored.rollout.completions)})"
                        )
                else:
                    advantages_np = self._compute_advantages(scored.rewards)
                batch_metrics = dict(self.metrics)
                for mini_epoch in range(self.config.num_iterations):
                    if mini_epoch > 0:
                        self.metrics = {
                            **batch_metrics,
                            "generation_time_s": 0.0,
                            "reward_time_s": 0.0,
                            "rollout_wait_s": 0.0,
                            "weight_sync_time_s": 0.0,
                            "rollouts_dropped": 0,
                        }
                        self._step_start_time = time.perf_counter()
                    staleness = self.global_step - scored.rollout.weight_version
                    self.metrics["rollout_staleness_mean"] = self.metrics["rollout_staleness_max"] = staleness
                    self._optimize(scored.rollout, advantages_np)
                    self._apply_gradients()
                    self.global_step += 1
                    self._run_post_step_weight_sync(is_last_mini_epoch=(mini_epoch == self.config.num_iterations - 1))
                    self._publish_step_metrics()
        finally:
            self.rollout_batch_source.close()
        for cb in self.callbacks:
            cb.on_train_end(self)
