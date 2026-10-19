# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""CFG batching: the cond and the uncond pass of classifier-free guidance as one transformer forward.

Both passes share the latent and the timestep and differ only in the text, so the per-device rows of the two passes
are stacked into one tensor, the cond rows first: [1, 1, 2n, D]. Row-wise ops (norms, projections, FFN) then run
once on the 2n rows. Head-split tensors keep that order within each head ([1, H, 2n, E]). Attention must keep the
passes apart: it either folds them into the heads ([1, 2H, n, E], head 2h + b is pass b of head h) or runs once per
pass.
"""

from __future__ import annotations

import functools
import math
from collections.abc import Callable

import torch

import ttnn

from ....utils.tensor import bf16_tensor

# ---------------------------------------------------------------------------------------------- layout


def join_passes(cond: ttnn.Tensor, uncond: ttnn.Tensor) -> ttnn.Tensor:
    """Stack the rows of the two passes: [A, B, n, F] each -> [A, B, 2n, F]."""
    return ttnn.concat([cond, uncond], dim=2)


def stack_passes(x: ttnn.Tensor) -> ttnn.Tensor:
    """The same rows for both passes: [A, B, n, F] -> [A, B, 2n, F]."""
    return join_passes(x, x)


def split_passes(x: ttnn.Tensor) -> tuple[ttnn.Tensor, ttnn.Tensor]:
    """The cond and the uncond rows: [A, B, 2n, F] -> [A, B, n, F] each."""
    n = x.shape[2] // 2
    return tuple(ttnn.slice(x, [0, 0, start, 0], [x.shape[0], x.shape[1], start + n, x.shape[3]]) for start in (0, n))


def passes_as_batch(x: ttnn.Tensor) -> ttnn.Tensor:
    """[1, 1, 2n, F] -> [1, 2, n, F] (a view), so that the fused distributed RMSNorm applies RoPE to each pass."""
    return ttnn.reshape(x, (1, 2, x.shape[2] // 2, x.shape[3]))


def fold_heads(x: ttnn.Tensor) -> ttnn.Tensor:
    """[1, H, 2n, E] -> [1, 2H, n, E] (a view)."""
    return ttnn.reshape(x, (1, 2 * x.shape[1], x.shape[2] // 2, x.shape[3]))


def unfold_heads(x: ttnn.Tensor) -> ttnn.Tensor:
    """[1, 2H, n, E] -> [1, H, 2n, E] (a view)."""
    return ttnn.reshape(x, (1, x.shape[1] // 2, 2 * x.shape[2], x.shape[3]))


# ---------------------------------------------------------------------------------------------- attention

Attend = Callable[[ttnn.Tensor, ttnn.Tensor, ttnn.Tensor], ttnn.Tensor]


def attend_folded(attend: Attend, q_BHNE: ttnn.Tensor, k_BHNE: ttnn.Tensor, v_BHNE: ttnn.Tensor) -> ttnn.Tensor:
    """``attend(q, k, v)`` once, with the passes folded into the heads."""
    return unfold_heads(attend(fold_heads(q_BHNE), fold_heads(k_BHNE), fold_heads(v_BHNE)))


def attend_per_pass(attend: Attend, q_BHNE: ttnn.Tensor, k_BHNE: ttnn.Tensor, v_BHNE: ttnn.Tensor) -> ttnn.Tensor:
    """``attend(q, k, v)`` once per pass, on its rows."""
    passes = zip(split_passes(q_BHNE), split_passes(k_BHNE), split_passes(v_BHNE))
    return join_passes(*(attend(q, k, v) for q, k, v in passes))


class CfgBatchedRingSdpa:
    """Ring SDPA self-attention on the rows of both passes: folded or once per pass, whichever splits the work better.

    For the folded call, the workers take the full grid width and leave the last row to the CCL, which splits the Q
    chunks of the 2H heads more evenly than the per-pass grid (all columns but the last). A folded call is slower per
    chunk, so it is used only where its busiest worker gets fewer Q chunks than in the two per-pass calls together.
    """

    def __init__(
        self,
        *,
        mesh_device: ttnn.MeshDevice,
        num_heads: int,
        head_dim: int,
        chunk_size: tuple[int, int],
        pass_worker_grid: tuple[int, int],
    ) -> None:
        full_grid = mesh_device.compute_with_storage_grid_size()
        self.worker_grid = (full_grid.x, full_grid.y - 1)
        self.ccl_core_grid_offset = (0, self.worker_grid[1])
        self.program_config = ttnn.SDPAProgramConfig(
            compute_with_storage_grid_size=self.worker_grid,
            q_chunk_size=chunk_size[0],
            k_chunk_size=chunk_size[1],
            exp_approx_mode=False,  # NOTE: False is more correct
        )
        self.dummy_joint_input = bf16_tensor(torch.zeros((1, 2 * num_heads, 0, head_dim)), device=mesh_device)
        self._num_heads = num_heads
        self._pass_workers = pass_worker_grid[0] * pass_worker_grid[1]

    def folds(self, rows_per_pass: int) -> bool:
        chunks = self._num_heads * math.ceil(rows_per_pass / self.program_config.q_chunk_size)
        fold_workers = self.worker_grid[0] * self.worker_grid[1]
        return math.ceil(2 * chunks / fold_workers) < 2 * math.ceil(chunks / self._pass_workers)

    def __call__(
        self, ring_sdpa: Callable[..., ttnn.Tensor], q_BHNE: ttnn.Tensor, k_BHNE: ttnn.Tensor, v_BHNE: ttnn.Tensor
    ) -> ttnn.Tensor:
        """``ring_sdpa(q, k, v, folded=...)`` on the stacked passes."""
        if self.folds(q_BHNE.shape[2] // 2):
            return attend_folded(functools.partial(ring_sdpa, folded=True), q_BHNE, k_BHNE, v_BHNE)
        return attend_per_pass(ring_sdpa, q_BHNE, k_BHNE, v_BHNE)


# ---------------------------------------------------------------------------------------------- transformer


class WanCfgBatchingMixin:
    """The CFG-batched steps of `WanTransformer3DModel`: `inner_step`, `cache_head` and `cache_tail` on the stacked
    rows of both passes, each returning per pass what its unbatched counterpart returns.

    Uses the model's blocks, patch_embedding, prepare_timestep_conditioning, _run_blocks, _project_out, cache_tail,
    _fn_residual_sums, ccl_manager and parallel_config.
    """

    def inner_step_cfg_batched(
        self,
        spatial_1BNI: ttnn.Tensor,
        prompt_1BLP: ttnn.Tensor,
        negative_prompt_1BLP: ttnn.Tensor,
        rope_cos_1HND: ttnn.Tensor,
        rope_sin_1HND: ttnn.Tensor,
        trans_mat: ttnn.Tensor,
        N: int | ttnn.Tensor,
        timestep: ttnn.Tensor,
        gather_output: bool = True,
    ) -> tuple[ttnn.Tensor, ttnn.Tensor]:
        """`inner_step` of both passes; returns (cond, uncond)."""
        temb_11BD, timestep_proj_1BTD = self.prepare_timestep_conditioning(timestep)

        spatial_1BND = stack_passes(self.patch_embedding(spatial_1BNI))
        spatial_1BND = self._run_blocks(
            self.blocks,
            spatial_1BND,
            prompt_1BLP,
            timestep_proj_1BTD,
            N,
            rope_cos_1HND,
            rope_sin_1HND,
            trans_mat,
            negative_prompt_1BLP=negative_prompt_1BLP,
        )
        spatial_1BNI = self._project_out(spatial_1BND, temb_11BD, gather_output=False)
        return self._split_cfg_batched_output(spatial_1BNI, gather_output=gather_output)

    def cache_head_cfg_batched(
        self,
        spatial_1BNI: ttnn.Tensor,
        prompt_1BLP: ttnn.Tensor,
        negative_prompt_1BLP: ttnn.Tensor,
        rope_cos_1HND: ttnn.Tensor,
        rope_sin_1HND: ttnn.Tensor,
        trans_mat: ttnn.Tensor,
        N: int | ttnn.Tensor,
        timestep: ttnn.Tensor,
        prev_fn_residuals_1BND: list[ttnn.Tensor],
        valid_11N1: ttnn.Tensor | None = None,
        *,
        num_fn_blocks: int,
    ) -> tuple[ttnn.Tensor, list[ttnn.Tensor], list[ttnn.Tensor], ttnn.Tensor, ttnn.Tensor]:
        """`cache_head` of both passes. ``spatial_1BND`` holds the stacked rows; the Fn residuals and the partial sums
        are per pass, against ``prev_fn_residuals_1BND`` (one per pass)."""
        temb_11BD, timestep_proj_1BTD = self.prepare_timestep_conditioning(timestep)

        spatial_0_1BND = self.patch_embedding(spatial_1BNI)
        spatial_1BND = self._run_blocks(
            self.blocks[:num_fn_blocks],
            stack_passes(spatial_0_1BND),
            prompt_1BLP,
            timestep_proj_1BTD,
            N,
            rope_cos_1HND,
            rope_sin_1HND,
            trans_mat,
            negative_prompt_1BLP=negative_prompt_1BLP,
        )
        spatial_1BND = ttnn.clone(spatial_1BND)

        fn_residuals_1BND, sums_1B12 = [], []
        for pass_1BND, prev_fn_residual_1BND in zip(split_passes(spatial_1BND), prev_fn_residuals_1BND):
            fn_residual_1BND = ttnn.subtract(pass_1BND, spatial_0_1BND)
            ttnn.deallocate(pass_1BND)
            if valid_11N1 is not None:
                fn_residual_1BND = ttnn.multiply(fn_residual_1BND, valid_11N1)
            fn_residuals_1BND.append(fn_residual_1BND)
            sums_1B12.append(self._fn_residual_sums(fn_residual_1BND, prev_fn_residual_1BND))
        ttnn.deallocate(spatial_0_1BND)

        return spatial_1BND, fn_residuals_1BND, sums_1B12, temb_11BD, timestep_proj_1BTD

    def cache_tail_cfg_batched(
        self,
        spatial_1BND: ttnn.Tensor,
        prompt_1BLP: ttnn.Tensor,
        negative_prompt_1BLP: ttnn.Tensor,
        temb_11BD: ttnn.Tensor,
        timestep_proj_1BTD: ttnn.Tensor,
        N: int | ttnn.Tensor,
        rope_cos_1HND: ttnn.Tensor,
        rope_sin_1HND: ttnn.Tensor,
        trans_mat: ttnn.Tensor,
        *,
        num_bn_blocks: int,
        gather_output: bool = True,
    ) -> tuple[ttnn.Tensor, ttnn.Tensor]:
        """`cache_tail` of both passes; returns (cond, uncond)."""
        spatial_1BNI = self.cache_tail(
            spatial_1BND,
            prompt_1BLP,
            temb_11BD,
            timestep_proj_1BTD,
            N,
            rope_cos_1HND,
            rope_sin_1HND,
            trans_mat,
            num_bn_blocks=num_bn_blocks,
            gather_output=False,
            negative_prompt_1BLP=negative_prompt_1BLP,
        )
        return self._split_cfg_batched_output(spatial_1BNI, gather_output=gather_output)

    def _split_cfg_batched_output(
        self, spatial_1BNI: ttnn.Tensor, *, gather_output: bool
    ) -> tuple[ttnn.Tensor, ttnn.Tensor]:
        outputs = split_passes(spatial_1BNI)
        if gather_output:
            outputs = tuple(
                self.ccl_manager.all_gather_persistent_buffer(
                    output, dim=2, mesh_axis=self.parallel_config.sequence_parallel.mesh_axis
                )
                for output in outputs
            )
        return outputs
