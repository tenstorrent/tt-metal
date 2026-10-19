# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""The DBCache step of `ExpertCacheRunner` with the transformer's CFG batching (see
:mod:`models.tt_dit.models.transformers.wan2_2.cfg_batching`)."""

from __future__ import annotations

import time

from loguru import logger

import ttnn
from models.tt_dit.models.transformers.wan2_2.cfg_batching import join_passes, split_passes


class CfgBatchedStepMixin:
    """`ExpertCacheRunner.run_step` for both CFG branches in one batched forward (untraced).

    Uses the runner's model, config, context, NUM_BRANCHES, prev_fn_residual, forecasters, profile_enabled, _tick,
    _decide_branch and _record_computed.
    """

    def _run_step_cfg_batched(
        self,
        *,
        spatial_1BNI: ttnn.Tensor,
        prompts_1BLP: list[ttnn.Tensor],
        rope: dict[str, ttnn.Tensor],
        N: int | ttnn.Tensor,
        timestep: ttnn.Tensor,
        gather_output: bool,
        valid_11N1: ttnn.Tensor | None,
    ) -> list[ttnn.Tensor]:
        """Head and tail run batched. The cache decision stays per branch: the middle blocks run batched when both
        branches compute this step, and per branch otherwise."""
        cfg = self.config
        ctx = self.context
        model = self.model
        assert len(prompts_1BLP) == self.NUM_BRANCHES, "CFG batching runs exactly the cond and the uncond branch"
        prompt_1BLP, negative_prompt_1BLP = prompts_1BLP
        t0 = time.perf_counter() if self.profile_enabled else 0.0

        spatial_1BND, fn_residuals, sums, temb_11BD, timestep_proj_1BTD = model.cache_head_cfg_batched(
            spatial_1BNI,
            prompt_1BLP,
            negative_prompt_1BLP,
            rope["rope_cos_1HND"],
            rope["rope_sin_1HND"],
            rope["trans_mat"],
            N,
            timestep,
            self.prev_fn_residual,
            valid_11N1,
            num_fn_blocks=cfg.Fn_compute_blocks,
        )
        t0 = self._tick("head", t0)

        # Decide both branches in order, recording each before the next gate (as the per-branch loop does).
        use_cache: list[bool] = []
        cur_norms: list[float | None] = []
        for branch in range(self.NUM_BRANCHES):
            branch_use_cache, cur_norm, decision, diff = self._decide_branch(branch, sums[branch])
            if branch_use_cache:
                ctx.add_cached_step(branch)
            else:
                ctx.add_computed_step(branch)
            use_cache.append(branch_use_cache)
            cur_norms.append(cur_norm)
            logger.debug(
                f"[{ctx.name}] step {ctx.current_step} branch {branch}: "
                f"{'CACHE' if branch_use_cache else 'compute'} (gate={decision}, diff={diff}, cfg batched)"
            )
        t0 = self._tick("decide", t0)

        body_kwargs = {"num_fn_blocks": cfg.Fn_compute_blocks, "num_bn_blocks": cfg.Bn_compute_blocks, **rope}
        if not any(use_cache):
            spatial_1BND, bn_residual = model.cache_body(
                spatial_1BND,
                prompt_1BLP,
                timestep_proj_1BTD,
                N,
                negative_prompt_1BLP=negative_prompt_1BLP,
                **body_kwargs,
            )
            for branch, branch_bn_residual in enumerate(split_passes(bn_residual)):
                self._record_computed(branch, fn_residuals[branch], cur_norms[branch], branch_bn_residual)
            t0 = self._tick("body", t0)
        else:
            parts = list(split_passes(spatial_1BND))
            for branch in range(self.NUM_BRANCHES):
                if use_cache[branch]:
                    parts[branch] = self.forecasters[branch].apply(parts[branch], ctx.current_step)
                else:
                    parts[branch], bn_residual = model.cache_body(
                        parts[branch], prompts_1BLP[branch], timestep_proj_1BTD, N, **body_kwargs
                    )
                    self._record_computed(branch, fn_residuals[branch], cur_norms[branch], bn_residual)
            spatial_1BND = join_passes(*parts)
            t0 = self._tick("body" if not all(use_cache) else "apply_cache", t0)

        outputs = model.cache_tail_cfg_batched(
            spatial_1BND,
            prompt_1BLP,
            negative_prompt_1BLP,
            temb_11BD,
            timestep_proj_1BTD,
            N,
            **rope,
            num_bn_blocks=cfg.Bn_compute_blocks,
            gather_output=gather_output,
        )
        self._tick("tail", t0)
        return list(outputs)
