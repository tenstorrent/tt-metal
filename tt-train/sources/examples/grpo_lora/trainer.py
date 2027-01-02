# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""A LoRA GRPO policy trainer for scored rollouts, on a DP4 x TP4 mesh.

The caller owns the rollouts. It opens an update, accumulates the groups it has, and commits:

    with GRPOLoraTrainer(torch.load(start_state, weights_only=True)) as trainer:
        update = trainer.update(max_groups=16)
        for key, group, version in requests:
            update.accumulate(key, group, version)
        step = update.commit()
        snapshot = trainer.export()

Nothing here reads a queue or writes a file; publishing a snapshot is the caller's job.
"""

import time

import numpy as np
import torch
import ttml
import ttnn
from ttml.common.utils import get_loss_over_devices, set_seed
from ttml.models import EmbeddingPlacement, RunnerType
from ttml.models.llama import Llama, LlamaConfig, load_from_safetensors
from ttml.parallel import TPStrategy

from . import adapters, checkpoint
from .loss import MAX_RATIO, SCALE
from .objective import backward
from .trajectory import GROUP, MAX_NEW, MAX_PROMPT, VOCAB

MESH = (4, 4)
AXES = ("dp", "tp")
SEED = 2313
MAX_LAG = 8  # an update may train on a rollout at most this many steps old


def policy_config(model_path):
    """The Llama config of the policy: vocabulary-parallel TP, one replicated sequence of prompt plus answer."""
    config = LlamaConfig.from_hf(
        model_path,
        max_position_embeddings=MAX_PROMPT + MAX_NEW,
        attention_dropout=0.0,
        mlp_dropout=0.0,
        runner_type=RunnerType.Default,
        tp_strategy=TPStrategy.from_flags(True),
        embedding_placement=EmbeddingPlacement.VocabParallel,
    )
    if VOCAB > config.vocab_size:
        raise ValueError(f"the policy samples {VOCAB} tokens but the checkpoint embeds {config.vocab_size}")
    return config


class Update:
    """One optimizer step: the groups accumulated into the gradient since the last commit."""

    def __init__(self, trainer, max_groups):
        self.trainer = trainer
        self.step = trainer.step
        self.max_groups = max_groups
        self.keys = set()
        self.committed = False
        # targets counts the masked-in tokens of every group, before the IPO cutoff rejects any of them;
        # it is the denominator commit() rescales the summed gradient to a token mean with.
        self.stats = dict(scaled_sum=0.0, targets=0, rejected=0, signal=0, seconds=0.0, norm=None)
        trainer.synchronize()
        trainer.optimizer.zero_grad()
        trainer.log("backward_start", step=self.step)

    def accumulate(self, key, group, version):
        """Add one group's policy gradient, and return what it did: see ``current`` for its new log probabilities."""
        if self.committed or key in self.keys or len(self.keys) >= self.max_groups:
            raise ValueError("Invalid group for pending update")
        if not 0 <= self.step - version <= self.trainer.max_lag:
            raise ValueError(f"Group sampled by policy {version}, {self.step - version} steps behind")
        self.keys.add(key)
        started = time.monotonic()
        loss, current, applied, logit_abs = backward(self.trainer.model, group, denominator=SCALE)
        self.trainer.synchronize()
        if not np.isfinite(loss):
            raise ArithmeticError("Nonfinite policy loss")
        mask = group.mask.astype(bool)
        delta = (current - group.old)[mask]
        # The weights the device applied, not a host recomputation of them: a rejected token weighs nothing.
        weight = applied[mask]
        rejected = weight == 0.0
        capped = ~rejected & (delta >= np.log(MAX_RATIO))
        square = float(np.square(weight).sum())
        seconds = time.monotonic() - started
        metrics = dict(
            length=group.ids.shape[1],
            # The scaled sum is what backward left in the gradient: mean(gain) * -width / SCALE, summed over
            # chunks. The token mean is the comparable per-token loss, over this group's masked-in tokens.
            scaled_sum=loss,
            token_mean=loss * GROUP * SCALE / delta.size,
            generated=delta.size,
            clipped=int(rejected.sum()),
            capped=int(capped.sum()),
            cap_fraction=float(capped.mean()),
            # Kish's effective sample size of the importance weights, over this group's trained tokens.
            effective_sample_size=float(weight.sum() ** 2 / square) if square else 0.0,
            lag=self.step - version,
            trainer_logit_abs=logit_abs,
            mismatch_kl=float((np.expm1(delta.astype(np.float64)) - delta).mean()),
            mean_delta=float(delta.mean()),
            mean_abs_nats=float(np.abs(delta).mean()),
            max_abs_nats=float(np.abs(delta).max()),
            p95_abs_nats=float(np.quantile(np.abs(delta), 0.95)),
            outside=int(((delta > np.log(1.2)) | (delta < np.log(0.9))).sum()),
            seconds=seconds,
        )
        self.stats["scaled_sum"] += loss
        self.stats["targets"] += delta.size
        self.stats["rejected"] += int(rejected.sum())
        self.stats["signal"] += int((weight * np.abs(group.weights[mask]) > 0).sum())
        self.stats["seconds"] += seconds
        self.trainer.log("group", step=self.step, key=key, **metrics)
        return dict(metrics, current=current)

    def commit(self):
        """Average, rescale and clip the accumulated gradient, step AdamW, and return the new step.

        Returns ``None`` when the groups carried nothing to train on: no token left that both survived the
        IPO cutoff and sits in a group with an advantage. That is a skip, not a failure: AdamW does not step, the policy keeps its version, and the caller refills and opens another
        update. A gradient that is zero or nonfinite for any other reason still raises.
        """
        if self.committed:
            raise RuntimeError("This update is already committed")
        if not self.keys:
            raise RuntimeError("This update accumulated no group")
        self.committed = True
        trainer = self.trainer
        trainer.synchronize()
        trainer.log(
            "backward",
            step=self.step,
            groups=len(self.keys),
            scaled_sum=self.stats["scaled_sum"],
            token_mean=self.stats["scaled_sum"] * GROUP * SCALE / max(self.stats["targets"], 1),
            targets=self.stats["targets"],
            rejected=self.stats["rejected"],
            signal=self.stats["signal"],
            seconds=self.stats["seconds"],
        )
        if not self.stats["signal"]:
            trainer.log(
                "skipped",
                step=self.step,
                groups=len(self.keys),
                targets=self.stats["targets"],
                rejected=self.stats["rejected"],
            )
            return None
        started = time.monotonic()
        params = trainer.model.parameters()
        ttml.sync_gradients(params)
        gradient = next((p.get_grad().dtype for p in params.values() if p.is_grad_initialized()), None)
        # sync averages the four data-parallel rows, so this makes the gradient sum(tokens)/trained tokens.
        for p in params.values():
            if p.is_grad_initialized():
                p.set_grad(ttnn.multiply(p.get_grad(), GROUP * SCALE / self.stats["targets"]))
        norm = float(get_loss_over_devices(ttml.core.clip_grad_norm(params, 1.0)))
        if not 0 < norm < float("inf"):
            # Every empty case is already a skip, so a gradient with no norm here is one nothing explains.
            raise ArithmeticError(f"Invalid gradient norm {norm} over {self.stats['signal']} trained tokens")
        trainer.optimizer.step()
        trainer.synchronize()
        if trainer.step != self.step + 1:
            raise RuntimeError("AdamW did not advance by one step")
        self.stats["norm"] = norm
        # The gradient dtype is logged because AdamW steps on whatever clip_grad_norm leaves it, and it decides
        # how closely this reproduces a run trained before that op was rewritten.
        trainer.log(
            "optimizer", step=trainer.step, seconds=time.monotonic() - started, norm=norm, gradient=str(gradient)
        )
        return trainer.step


class GRPOLoraTrainer:
    """The policy, its LoRA factors and its AdamW state, open on the device mesh."""

    def __init__(self, state, *, model_path=None, learning_rate=None, max_lag=MAX_LAG, seed=SEED, log=None):
        self.config = state["config"]
        self.identity = self.config["identity"]
        self.max_lag = max_lag
        self._log = log
        self._previous = state["weights"]
        self._exported_step = state["step"]
        keys = list(state["weights"])
        self._param_groups = checkpoint.param_groups(state, keys, learning_rate)
        self._param_names = checkpoint.factor_names(state, keys, self._param_groups)
        self._open = None
        set_seed(seed)
        ttml.open_device_mesh(ttml.Mesh(MESH, AXES))
        try:
            if ttml.mesh().shape[0] != GROUP:
                raise ValueError(f"Expected {GROUP} data-parallel rows, one per trajectory")
            path = model_path or self.config["model"]
            self.model = Llama(policy_config(path))
            loaded = load_from_safetensors(self.model, path)
            self.mapping = adapters.install(self.model, state["weights"])
            self.optimizer = adapters.optimizer(
                self.model, self.mapping, self._param_groups[0]["lr"], state if state["step"] else None
            )
            self.synchronize()
        except BaseException:
            ttml.close_device_mesh()
            raise
        self.log(
            "model",
            step=self.step,
            factors=len(self.mapping),
            context=MAX_PROMPT + MAX_NEW,
            base_weights=len(loaded.loaded),
            left_at_init=list(loaded.left_at_init),
            backbone=Llama.__module__,
            optimizer=type(self.optimizer).__name__,
        )

    @classmethod
    def restore(cls, path, **kwargs):
        """Open a trainer on a state ``save`` wrote, or on the run's start state."""
        return cls(torch.load(path, map_location="cpu", mmap=True, weights_only=True), **kwargs)

    @property
    def step(self):
        return self.optimizer.get_state_dict()["steps"]

    def log(self, event, **fields):
        if self._log is not None:
            self._log(event, **fields)

    def synchronize(self):
        ttnn.synchronize_device(ttml.autograd.AutoContext.get_instance().get_device())

    def update(self, max_groups):
        """Open the next optimizer step, which accepts at most *max_groups* groups."""
        if self._open is not None and not self._open.committed:
            raise RuntimeError("The previous update is still open")
        self._open = Update(self, max_groups)
        return self._open

    def export(self, *, optimizer=False):
        """The current adapter as a checkpoint: the same keys, order and shapes the trainer started from."""
        step = self.step
        self.log("export_start", step=step, full=optimizer)
        started = time.monotonic()
        reuse = step == self._exported_step
        weights = self._previous if reuse else adapters.export(self.model, self.mapping, self._previous)
        changed = sum(not torch.equal(w, self._previous[k]) for k, w in weights.items())
        if not reuse and not changed:
            raise ArithmeticError("Unchanged adapter")
        snapshot = dict(step=step, config=self.config, identity=self.identity, weights=weights)
        if optimizer:
            moments = self.optimizer.get_state_dict()
            moments = {
                name: adapters.export(self.model, self.mapping, self._previous, moments[name])
                for name in ("exp_avg", "exp_avg_sq")
            }
            saved = {
                i: dict(
                    step=torch.tensor(float(step)),
                    exp_avg=moments["exp_avg"][key],
                    exp_avg_sq=moments["exp_avg_sq"][key],
                )
                for i, key in self._param_names.items()
            }
            snapshot["optimizer"] = dict(
                state=saved, param_groups=self._param_groups, param_names=dict(self._param_names)
            )
        self.synchronize()
        self._previous, self._exported_step = weights, step
        self.log("export", step=step, full=optimizer, reused=reuse, seconds=time.monotonic() - started, changed=changed)
        return snapshot

    def save(self, path):
        """Write everything a restart needs: the adapter and the AdamW moments."""
        torch.save(self.export(optimizer=True), path)

    def close(self):
        ttml.close_device_mesh()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
