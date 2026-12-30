# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""DBCache (cache-dit style) step skipping for the Wan 2.2 denoising loop.

The transformer forward is split into ``cache_head`` / ``cache_body`` / ``cache_tail`` (see
``WanTransformer3DModel``). Between head and body the host decides whether the middle blocks can
be skipped by re-applying the residual they produced on the last computed step. Decision logic
lives in :mod:`models.tt_dit.utils.dbcache`; this module owns the device buffers, the (optional)
tracers for the three pieces, and the CFG combination.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from loguru import logger

import ttnn
from models.tt_dit.utils.dbcache import DBCacheConfig, DBCacheContext
from models.tt_dit.utils.dbcache_runner import ResidualForecaster
from models.tt_dit.utils.tensor import from_torch
from models.tt_dit.utils.tracing import Tracer

if TYPE_CHECKING:
    from models.tt_dit.models.transformers.wan2_2.transformer_wan import WanTransformer3DModel


@dataclass(frozen=True)
class WanDBCacheConfig:
    """Per-expert DBCache configuration for Wan 2.2's two-stage MoE denoising.

    ``high_noise`` applies to ``transformer`` (timesteps above the boundary), ``low_noise`` to
    ``transformer_2``. Each expert keeps its own cache context, mirroring cache-dit's dual
    ``BlockAdapter`` setup for Wan 2.2.
    """

    high_noise: DBCacheConfig
    low_noise: DBCacheConfig

    @classmethod
    def default(cls, **shared: object) -> WanDBCacheConfig:
        """Default preset: the standard Wan 2.2 DBCache recipe, cache-dit's Wan 2.2 example with the
        threshold, consecutive cap and warmup interval set explicitly. F1B0, ``residual_diff_threshold=0.12``,
        at most 2 consecutive cached steps, warmup at interval 2 (the high-noise expert warms up over 4 steps
        and caches at most 8, the low-noise expert over 2 steps and at most 20), TaylorSeer order 1 and
        separate CFG decisions per branch. The cache-dit equivalent is ``--Fn 1 --Bn 0 --rdt 0.12 --mcc 2
        --warmup-interval 2 --taylorseer --taylorseer-order 1`` on top of the example's per-expert budgets.

        Measured on I2V-A14B at 1280x720 (81 frames, 40 steps, UniPC ``flow_shift=5``, boundary 0.9, BH 4x8
        Galaxy) over ten image/prompt pairs: 1.99x end-to-end against the uncached pipeline (1.93x-2.03x per
        pair; 8 H200s give 1.89x with the same recipe and inputs), mean PCC 0.935 against the uncached
        video (median ~0.965), the same cost the recipe has on the H200 (0.943), and a blind reviewer could
        not tell cached from uncached videos. The high-noise expert caches 7-8 of its 15 steps and the
        low-noise expert 14 of 25.

        This is the I2V default (`WanPipelineConfig.default` applies it for ``model_type="i2v"``). T2V is
        not cached by default: the same recipe drifts on T2V (PCC 0.90 / 18.1 dB at 480p, 0.71 / 13.4 dB at
        720p against the uncached video), so pass a config explicitly there. The quality setting is one
        override away: ``default(residual_diff_threshold=0.06, taylorseer_order=0, warmup_interval=1)``
        stays at PCC >= 0.99 on I2V and 0.98 on T2V at ~1.3x. With ``flow_shift=12``
        (the official Wan 2.2 A14B T2V schedule) even 0.06 caches the fast-changing early high-noise steps;
        use ``residual_diff_threshold=0.05`` there for PCC > 0.95 at ~1.2x.

        ``shared`` overrides the common fields.
        """
        base = DBCacheConfig(
            Fn_compute_blocks=1,
            Bn_compute_blocks=0,
            residual_diff_threshold=0.12,
            max_continuous_cached_steps=2,
            warmup_interval=2,
            taylorseer_order=1,
            cfg_diff_compute_separate=True,
        ).replace(**shared)
        return cls(
            high_noise=base.replace(max_warmup_steps=4, max_cached_steps=8),
            low_noise=base.replace(max_warmup_steps=2, max_cached_steps=20),
        )

    @classmethod
    def coerce(cls, config: WanDBCacheConfig | DBCacheConfig) -> WanDBCacheConfig:
        if isinstance(config, WanDBCacheConfig):
            return config
        if isinstance(config, DBCacheConfig):
            return cls(high_noise=config, low_noise=config)
        msg = f"expected WanDBCacheConfig or DBCacheConfig, got {type(config)}"
        raise TypeError(msg)

    def for_expert(self, idx: int) -> DBCacheConfig:
        return (self.high_noise, self.low_noise)[idx]


class ExpertCacheRunner:
    """Buffers, tracers and decision context for one Wan expert (transformer)."""

    NUM_BRANCHES = 2  # 0 = conditional, 1 = unconditional

    def __init__(
        self,
        model: WanTransformer3DModel,
        *,
        config: DBCacheConfig,
        name: str,
        persistent: bool = True,
    ) -> None:
        """``persistent=False`` builds a runner for one untraced call at an unconfigured size. It
        keeps references to the step's own tensors instead of copying them into slots, which would
        compile a copy per length, and holds them only until the call ends."""
        self.model = model
        self.mesh_device = model.mesh_device
        self.config = config
        self.persistent = persistent
        self.context = DBCacheContext(config, name=name, num_branches=self.NUM_BRANCHES)

        if config.Fn_compute_blocks + config.Bn_compute_blocks >= len(model.blocks):
            msg = (
                f"Fn_compute_blocks + Bn_compute_blocks ({config.Fn_compute_blocks} + {config.Bn_compute_blocks}) "
                f"must be < num blocks ({len(model.blocks)})"
            )
            raise ValueError(msg)

        # prep_run: the pipeline's own warmup only exercises the un-split forward, so the first
        # traced call of each piece must run once untraced to compile its programs before capture
        # ("Cannot load new binaries during trace capture"). None of the pieces mutate their inputs.
        tracer_kwargs = {"device": self.mesh_device, "prep_run": True, "clone_prep_inputs": False}
        self.head = Tracer(model.cache_head, **tracer_kwargs)
        self.body = Tracer(model.cache_body, **tracer_kwargs)
        self.tail = Tracer(model.cache_tail, **tracer_kwargs)

        # Persistent device buffers, allocated once (before any trace capture) in `ensure_buffers`.
        self.prev_fn_residual: list[ttnn.Tensor | None] = [None] * self.NUM_BRANCHES
        self.forecasters: list[ResidualForecaster | None] = [None] * self.NUM_BRANCHES
        self.velocity: list[ttnn.Tensor | None] = [None] * self.NUM_BRANCHES
        # Private input slots for the shared (cond/uncond) tracers. A Tracer copies each call's
        # inputs into the tensors it saw at capture time, so passing pipeline-owned tensors (e.g. the
        # conditional prompt buffer) directly would let the unconditional branch overwrite them.
        self.spatial_in: ttnn.Tensor | None = None
        self.prompt_in: ttnn.Tensor | None = None
        self.prev_fn_in: ttnn.Tensor | None = None
        # sum(|prev_fn_residual|) per branch, kept on the host (read back when the step computed).
        self.prev_fn_norm: list[float | None] = [None] * self.NUM_BRANCHES
        self._buffer_key: tuple | None = None

        # Optional per-piece timing (WAN_DBCACHE_PROFILE=1): synchronizes after every piece, so it
        # perturbs the total slightly; use it to attribute time, not to benchmark.
        self.profile_enabled = os.environ.get("WAN_DBCACHE_PROFILE", "0") == "1"
        self.profile: dict[str, list[float]] = {}

    # ------------------------------------------------------------------ buffers
    def ensure_buffers(self, spatial_1BNI: ttnn.Tensor, prompt_1BLP: ttnn.Tensor) -> None:
        """Allocate the input slots and per-branch residual / velocity buffers for this geometry.

        Must run before the first traced call so the buffers do not land in memory a captured trace
        treats as scratch (see ``Tracer`` caveats).
        """
        model = self.model
        _, B, n_local, _ = spatial_1BNI.shape
        d_local = model.dim // model.parallel_config.tensor_parallel.factor
        out_dim = model.proj_out.out_features
        order = self.config.taylorseer_order
        key = (
            tuple(spatial_1BNI.shape),
            spatial_1BNI.dtype,
            tuple(prompt_1BLP.shape),
            prompt_1BLP.dtype,
            d_local,
            out_dim,
            model.output_dtype,
            order,
        )
        if key == self._buffer_key:
            return
        if self._buffer_key is not None:
            msg = f"DBCache buffers were allocated for {self._buffer_key}, cannot re-allocate for {key}"
            raise RuntimeError(msg)

        if not self.persistent:
            # Only the previous Fn residual needs a value before the first step computes one.
            for branch in range(self.NUM_BRANCHES):
                self.prev_fn_residual[branch] = self._zeros((1, B, n_local, d_local), ttnn.bfloat16)
                self.forecasters[branch] = ResidualForecaster(order, None)
            self._buffer_key = key
            return

        num_residual_buffers = self.NUM_BRANCHES * (1 + 2 * (order + 1))
        logger.info(
            f"[{self.context.name}] allocating DBCache buffers: "
            f"residual [1,{B},{n_local},{d_local}] bf16 x{num_residual_buffers} (taylorseer_order={order})"
        )
        self.spatial_in = self._zeros(tuple(spatial_1BNI.shape), spatial_1BNI.dtype)
        self.prompt_in = self._zeros(tuple(prompt_1BLP.shape), prompt_1BLP.dtype)
        self.prev_fn_in = self._zeros((1, B, n_local, d_local), ttnn.bfloat16)
        for branch in range(self.NUM_BRANCHES):
            self.prev_fn_residual[branch] = self._zeros((1, B, n_local, d_local), ttnn.bfloat16)
            self.forecasters[branch] = ResidualForecaster(
                order, lambda: self._zeros((1, B, n_local, d_local), ttnn.bfloat16)
            )
            self.velocity[branch] = self._zeros((1, B, n_local, out_dim), model.output_dtype)
        self._buffer_key = key

    def release_untraced_inputs(self) -> None:
        """Drop the inputs the untraced pieces keep from their last call. A run whose last steps
        skip the body leaves the body holding an earlier step's timestep projection, which the
        next run would otherwise find still allocated."""
        for tracer in (self.head, self.body, self.tail):
            if not tracer.trace_captured:
                tracer.release_inputs()

    def release_buffers(self) -> None:
        """Free the buffers `ensure_buffers` allocated. A runner built for one call at an
        unconfigured size releases them when the call ends, so the call keeps no device memory."""
        tensors = [self.spatial_in, self.prompt_in, self.prev_fn_in, *self.prev_fn_residual, *self.velocity]
        for forecaster in self.forecasters:
            if forecaster is not None:
                tensors += [*forecaster.cur, *forecaster.prev]
        for t in tensors:
            if t is not None:
                ttnn.deallocate(t)
        self.spatial_in = self.prompt_in = self.prev_fn_in = None
        self.prev_fn_residual = [None] * self.NUM_BRANCHES
        self.forecasters = [None] * self.NUM_BRANCHES
        self.velocity = [None] * self.NUM_BRANCHES
        self._buffer_key = None

    def _zeros(self, shape: tuple[int, ...], dtype: ttnn.DataType) -> ttnn.Tensor:
        # Replicated across the mesh: every device gets its own zero-initialised shard-sized buffer.
        return from_torch(torch.zeros(shape, dtype=torch.float32), device=self.mesh_device, dtype=dtype)

    # ------------------------------------------------------------------ diff readback
    def read_sums(self, sums_1B12: ttnn.Tensor | tuple[ttnn.Tensor, ttnn.Tensor]) -> tuple[float, float]:
        """One mesh-wide readback of the packed head sums: (sum|fn - prev|, sum|fn|) over all shards.
        With a row capacity, the head returns the two as row sums (`abs_row_sums`) instead."""
        if ttnn.using_distributed_env():
            msg = "DBCache residual-diff readback is not implemented for multi-host meshes"
            raise NotImplementedError(msg)
        composer = ttnn.ConcatMeshToTensor(self.mesh_device, dim=0)
        if isinstance(sums_1B12, tuple):
            diff, cur = (float(ttnn.to_torch(t, mesh_composer=composer).double().sum()) for t in sums_1B12)
            return diff, cur
        totals = ttnn.to_torch(sums_1B12, mesh_composer=composer).double().sum(dim=(0, 1, 2))
        return float(totals[0]), float(totals[1])

    def _prev_norm(self, branch: int) -> float:
        """sum(|prev_fn_residual|) for ``branch``; computed on device once if it was never read back."""
        norm = self.prev_fn_norm[branch]
        if norm is None:
            prev = self.prev_fn_residual[branch]
            assert prev is not None
            if self.model.row_capacity is not None:
                local = self.model.abs_row_sums(prev)
            else:
                abs_prev = ttnn.abs(prev)
                local = ttnn.sum(abs_prev, dim=[2, 3], keepdim=True)
                ttnn.deallocate(abs_prev)
            composer = ttnn.ConcatMeshToTensor(self.mesh_device, dim=0)
            norm = float(ttnn.to_torch(local, mesh_composer=composer).double().sum())
            ttnn.deallocate(local)
            self.prev_fn_norm[branch] = norm
        return norm

    def _tick(self, key: str, t0: float) -> float:
        """Profiling helper: synchronize, record elapsed since ``t0`` under ``key``, return now."""
        if not self.profile_enabled:
            return t0
        ttnn.synchronize_device(self.mesh_device)
        now = time.perf_counter()
        self.profile.setdefault(key, []).append(now - t0)
        return now

    def profile_summary(self) -> dict[str, float]:
        """Mean milliseconds per recorded piece (empty unless WAN_DBCACHE_PROFILE=1)."""
        return {k: 1e3 * sum(v) / len(v) for k, v in self.profile.items() if v}

    # ------------------------------------------------------------------ lifecycle
    def reset(self) -> None:
        """Start a new denoising run for this expert."""
        self.context.reset()
        self.prev_fn_norm = [None] * self.NUM_BRANCHES
        self.profile = {}
        for forecaster in self.forecasters:
            if forecaster is not None:
                forecaster.reset()

    # ------------------------------------------------------------------ step
    def run_step(
        self,
        *,
        spatial_1BNI: ttnn.Tensor,
        prompts_1BLP: list[ttnn.Tensor],
        rope_cos_1HND: ttnn.Tensor,
        rope_sin_1HND: ttnn.Tensor,
        trans_mat: ttnn.Tensor,
        N: int | ttnn.Tensor,
        timestep: ttnn.Tensor,
        traced: bool,
        gather_output: bool = False,
        valid_11N1: ttnn.Tensor | None = None,
    ) -> list[ttnn.Tensor]:
        """Run one denoising step for each CFG branch, returning one velocity tensor per branch.

        ``prompts_1BLP[0]`` is the conditional prompt, ``prompts_1BLP[1]`` (if present) the
        unconditional one. Returned tensors are this runner's persistent buffers when more than one
        branch runs (the tracers reuse their output tensors between calls). ``valid_11N1`` masks
        the sequence padding out of the residual diff (see ``cache_head``).
        """
        cfg = self.config
        ctx = self.context
        self.ensure_buffers(spatial_1BNI, prompts_1BLP[0])
        ctx.mark_step_begin()

        rope = {"rope_cos_1HND": rope_cos_1HND, "rope_sin_1HND": rope_sin_1HND, "trans_mat": trans_mat}
        multi_branch = len(prompts_1BLP) > 1
        outputs: list[ttnn.Tensor] = []

        if self.persistent:
            assert self.spatial_in is not None and self.prompt_in is not None and self.prev_fn_in is not None
            ttnn.copy(spatial_1BNI, self.spatial_in)
            spatial_1BNI = self.spatial_in

        for branch, branch_prompt_1BLP in enumerate(prompts_1BLP):
            t0 = time.perf_counter() if self.profile_enabled else 0.0
            if self.persistent:
                # Stage this branch's inputs in the shared slots (see `spatial_in` comment).
                ttnn.copy(branch_prompt_1BLP, self.prompt_in)
                prompt_1BLP = self.prompt_in
                ttnn.copy(self.prev_fn_residual[branch], self.prev_fn_in)
                prev_fn_in = self.prev_fn_in
            else:
                prompt_1BLP = branch_prompt_1BLP
                prev_fn_in = self.prev_fn_residual[branch]

            spatial_1BND, fn_residual, sums_1B12, temb_11BD, timestep_proj_1BTD = self.head(
                spatial_1BNI,
                prompt_1BLP,
                rope_cos_1HND,
                rope_sin_1HND,
                trans_mat,
                N,
                timestep,
                prev_fn_in,
                valid_11N1,
                num_fn_blocks=cfg.Fn_compute_blocks,
                traced=traced,
            )

            t0 = self._tick("head", t0)

            decision = ctx.gate(branch)
            diff = None
            cur_norm: float | None = None
            if decision == "dynamic":
                diff_sum, cur_norm = self.read_sums(sums_1B12)
                prev_norm = self._prev_norm(branch)
                diff = diff_sum / prev_norm if prev_norm > 0.0 else float("inf")
                use_cache = ctx.decide(branch, diff)
            else:
                use_cache = decision == "cache"
            t0 = self._tick("decide", t0)

            forecaster = self.forecasters[branch]
            assert forecaster is not None
            if use_cache:
                ctx.add_cached_step(branch)
                spatial_1BND = forecaster.apply(spatial_1BND, ctx.current_step)
                t0 = self._tick("apply_cache", t0)
            else:
                spatial_1BND, bn_residual = self.body(
                    spatial_1BND,
                    prompt_1BLP,
                    timestep_proj_1BTD,
                    N,
                    **rope,
                    num_fn_blocks=cfg.Fn_compute_blocks,
                    num_bn_blocks=cfg.Bn_compute_blocks,
                    traced=traced,
                )
                if self.persistent:
                    ttnn.copy(fn_residual, self.prev_fn_residual[branch])
                else:
                    # The head's own output, a new tensor every step.
                    self.prev_fn_residual[branch] = fn_residual
                self.prev_fn_norm[branch] = cur_norm  # None if not read this step -> computed lazily
                forecaster.update(bn_residual, ctx.current_step)
                ctx.add_computed_step(branch)
                t0 = self._tick("body", t0)

            logger.debug(
                f"[{ctx.name}] step {ctx.current_step} branch {branch}: "
                f"{'CACHE' if use_cache else 'compute'} (gate={decision}, diff={diff})"
            )

            velocity = self.tail(
                spatial_1BND,
                prompt_1BLP,
                temb_11BD,
                timestep_proj_1BTD,
                N,
                **rope,
                num_bn_blocks=cfg.Bn_compute_blocks,
                gather_output=gather_output,
                traced=traced,
            )
            if multi_branch and self.persistent:
                # The tail tracer hands back the same output tensor every call; park this branch's
                # result in a private buffer before the next branch overwrites it.
                ttnn.copy(velocity, self.velocity[branch])
                velocity = self.velocity[branch]
            outputs.append(velocity)
            self._tick("tail", t0)

        return outputs
