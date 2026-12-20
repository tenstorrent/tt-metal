# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""MiniMax-H3 rectified-flow Euler scheduler.

Three conventions differ from the usual flow-match scheduler and each one is a
silent-wrong-output bug if missed:

1. ``t = 1 - sigma`` in ``[0, 1]``, and ``t = 1`` means *clean* -- the opposite
   direction from schedulers that expose ``timesteps = sigma * num_train_timesteps``.
2. The velocity is data-ward, so ``x0 = x_t + sigma * v``. Note the ``+``.
3. The sigma grid is ``linspace(1, 0, num_inference_steps)`` pushed through the
   exponential shift, terminal ``0`` included. So ``num_inference_steps`` counts
   grid points and drives ``num_inference_steps - 1`` model evaluations.

``eta = 0``, so despite the reference file being named "euler_ancestral" there is
no ancestral noise term. A request runs two of these, one per modality:
``shift=12.0`` for video and ``shift=3.0`` for audio.
"""

from __future__ import annotations

import math

import torch


def shift_sigmas(sigmas: torch.Tensor, shift: float) -> torch.Tensor:
    """The exponential shift ``s * sigma / (1 + (s - 1) * sigma)``, mapping 0 to 0 and 1 to 1.

    Public because an explicit grid passed to :meth:`MiniMaxH3Scheduler.set_timesteps` is used verbatim.
    """
    if shift <= 0:
        raise ValueError(f"shift must be positive, got {shift}")
    return shift * sigmas / (1 + (shift - 1) * sigmas)


def refine_sigmas(steps: int, denoise: float) -> torch.Tensor:
    """The video sigmas of a refine pass of ``steps`` forwards, terminal 0 included: ComfyUI's
    ``BasicScheduler("linear_quadratic", steps, denoise)``, at 0.3 the grid of the 10Eros-Max card's second pass.
    That is the last ``steps`` sigmas of the schedule over ``int(steps / denoise)`` steps, all on its quadratic
    half for a denoise up to 0.5; 3 steps at 0.3 give 0.813, 0.618, 0.347.
    """
    threshold_noise = 0.025
    total = int(steps / denoise)
    linear = total // 2
    quadratic = total - linear
    gap = linear - threshold_noise * total
    a = gap / (linear * quadratic**2)
    b = threshold_noise / linear - 2 * gap / quadratic**2
    c = a * linear**2
    sigmas = [1.0 - (a * i**2 + b * i + c) for i in range(total - steps, total)]
    return torch.tensor([*sigmas, 0.0], dtype=torch.float64)


class MiniMaxH3Scheduler:
    """Rectified-flow Euler scheduler (``eta = 0``) with an exponential sigma shift."""

    def __init__(self, shift: float = 12.0):
        if shift <= 0:
            raise ValueError(f"shift must be positive, got {shift}")
        self._shift = float(shift)
        self.sigmas: torch.Tensor | None = None
        self.grid_sigmas: torch.Tensor | None = None  # ``sigmas``, but for the last of a ``to_clean`` window
        self.timesteps: torch.Tensor | None = None
        self.num_inference_steps: int | None = None
        self._step_index: int | None = None
        self._begin_index: int | None = None

    @property
    def shift(self) -> float:
        return self._shift

    @property
    def step_index(self) -> int | None:
        return self._step_index

    def set_shift(self, shift: float) -> None:
        """Override the sigma shift. Call before :meth:`set_timesteps`."""
        if shift <= 0:
            raise ValueError(f"shift must be positive, got {shift}")
        self._shift = float(shift)

    def set_begin_index(self, begin_index: int = 0) -> None:
        self._begin_index = begin_index

    def set_timesteps(
        self,
        num_inference_steps: int | None = None,
        device: torch.device | str | None = None,
        sigmas: list[float] | torch.Tensor | None = None,
    ) -> None:
        """Build the sigma and timestep schedule.

        An explicit ``sigmas`` is used verbatim -- no shift, no deduplication.
        """
        if sigmas is None:
            if num_inference_steps is None or num_inference_steps < 2:
                raise ValueError(
                    "set_timesteps requires either an explicit sigmas schedule or "
                    f"num_inference_steps >= 2, got {num_inference_steps}"
                )
            # The rectified-flow sigma range is fixed at [1.0, 0.0], and the shift
            # maps 0 to exactly 0 so the terminal point survives it.
            base = torch.linspace(1.0, 0.0, int(num_inference_steps), dtype=torch.float32)
            # The shift compresses the grid near sigma = 1; collapse the float32
            # collisions that creates rather than stepping with ratio == 1.
            sigmas = torch.unique_consecutive(shift_sigmas(base, self._shift))
        else:
            sigmas = torch.as_tensor(sigmas, dtype=torch.float32).flatten().cpu()
            if sigmas.numel() < 2 or not bool((sigmas[1:] < sigmas[:-1]).all()) or sigmas[-1].item() != 0.0:
                raise ValueError("sigmas must hold at least two strictly decreasing values ending at 0.0")

        self.sigmas = self.grid_sigmas = sigmas.to(device=device)
        self.timesteps = (1.0 - sigmas[:-1]).to(device=device)
        self.num_inference_steps = int(self.timesteps.numel())
        self._step_index = None
        self._begin_index = None

    def index_for_timestep(self, timestep: float | torch.Tensor) -> int:
        if isinstance(timestep, torch.Tensor):
            timestep = timestep.to(self.timesteps.device)
        indices = (self.timesteps == timestep).nonzero()
        if len(indices) == 0:
            raise ValueError(f"timestep {timestep} is not in the schedule")
        return int(indices[0].item())

    def scale_noise(
        self,
        sample: torch.Tensor,
        timestep: float | torch.Tensor,
        noise: torch.Tensor,
    ) -> torch.Tensor:
        """Rectified-flow forward process ``x_t = t*x_0 + (1 - t)*noise``.

        H3 noises its conditioning anchors with this, where ``t`` is the
        ``noise_aug`` level rather than a schedule entry -- so ``timestep`` is
        taken at face value and never looked up in ``self.timesteps``.
        """
        if not isinstance(timestep, torch.Tensor):
            timestep = torch.tensor(timestep, dtype=sample.dtype, device=sample.device)
        timestep = timestep.to(device=sample.device, dtype=sample.dtype)
        while timestep.ndim < sample.ndim:
            timestep = timestep.unsqueeze(-1)
        return timestep * sample + (1.0 - timestep) * noise

    def step(
        self,
        model_output: torch.Tensor,
        timestep: float | torch.Tensor,
        sample: torch.Tensor,
    ) -> torch.Tensor:
        """One Euler (``eta = 0``) step, returning the next sample."""
        if isinstance(timestep, int) or (isinstance(timestep, torch.Tensor) and not timestep.is_floating_point()):
            raise ValueError("step() takes a scheduler.timesteps value, not an enumerate() index")

        if self._step_index is None:
            self._step_index = self.index_for_timestep(timestep) if self._begin_index is None else self._begin_index

        # The sigma for x0 comes from the *timestep* the transformer was
        # conditioned on, while the Euler ratio below reads the sigma grid. Below
        # sigma = 0.5 the float32 round trip 1 - (1 - sigma) is not exact, and the
        # reference keeps the two sources apart.
        if not isinstance(timestep, torch.Tensor):
            timestep = torch.tensor(timestep, dtype=sample.dtype)
        sigma_from_timestep = 1 - timestep.to(device=sample.device, dtype=sample.dtype)
        while sigma_from_timestep.ndim < sample.ndim:
            sigma_from_timestep = sigma_from_timestep.unsqueeze(-1)
        denoised = sample + sigma_from_timestep * model_output

        compute_dtype = torch.float32 if sample.dtype in (torch.float16, torch.bfloat16) else sample.dtype
        sigma = self.sigmas[self._step_index].to(device=sample.device, dtype=compute_dtype)
        sigma_next = self.sigmas[self._step_index + 1].to(device=sample.device, dtype=compute_dtype)
        ratio = sigma_next / sigma
        prev_sample = ratio * sample.to(dtype=compute_dtype) + (1.0 - ratio) * denoised.to(dtype=compute_dtype)

        self._step_index += 1
        return prev_sample.to(dtype=sample.dtype)

    def step_coefficient(self, i: int) -> float:
        """The scalar ``c = sigma - sigma_next`` in ``next = sample + c * model_output``, for applying the
        step on device. Matches ``step()`` up to fp32 ulp.
        """
        return float(self.sigmas[i] - self.sigmas[i + 1])

    def lcm_noise(self, i: int, sample: torch.Tensor, generator: torch.Generator) -> torch.Tensor | None:
        """The unit noise ``lcm_step(i, sample, ...)`` adds back, drawn off ``generator``; None when step ``i``
        lands on sigma 0 and draws nothing. It needs no model output, so a caller can draw it while the
        device still computes the forward and hand it to ``lcm_step`` as ``noise``.
        """
        if float(self.sigmas[i + 1]) <= 0.0:
            return None
        return torch.randn(sample.shape, generator=generator, dtype=sample.dtype)

    def lcm_step(
        self,
        i: int,
        sample: torch.Tensor,
        model_output: torch.Tensor,
        generator: torch.Generator,
        noise: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Step ``i`` of the LCM sampler, ComfyUI's ``sample_lcm`` on this flow model: the clean latent
        ``sample + sigma * model_output``, noised again to ``sigma_next`` with unit noise: ``noise`` when the
        caller drew it ahead with ``lcm_noise``, else freshly drawn off ``generator``. A step that lands on
        sigma 0 returns the clean latent and draws nothing.
        """
        sigma, sigma_next = float(self.sigmas[i]), float(self.sigmas[i + 1])
        clean = sample + sigma * model_output
        if sigma_next <= 0.0:
            return clean
        if noise is None:
            noise = torch.randn(clean.shape, generator=generator, dtype=clean.dtype)
        return (1.0 - sigma_next) * clean + sigma_next * noise

    def lcm_step_coefficients(self, i: int) -> tuple[float, float, float]:
        """``lcm_step(i, ...)`` as ``keep * sample + gain * model_output + back * noise``, for applying the
        step on device; ``back`` is 0 for a step that lands on sigma 0. Matches ``lcm_step`` up to fp32 ulp.
        """
        sigma, sigma_next = float(self.sigmas[i]), max(float(self.sigmas[i + 1]), 0.0)
        return 1.0 - sigma_next, sigma * (1.0 - sigma_next), sigma_next

    def res_multistep_step(
        self, i: int, sample: torch.Tensor, model_output: torch.Tensor, previous_clean: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Step ``i`` of res_multistep, ComfyUI's ``sample_res_multistep`` at ``eta = 0`` on this flow model, and
        this step's clean latent ``sample + sigma * model_output`` for the next step's ``previous_clean``. With no
        ``previous_clean`` (the first step) or a step that lands on sigma 0 it is the Euler step; else the
        second-order exponential step on ``t = -log(sigma)`` from this clean latent and the previous one.
        """
        sigma, sigma_next = float(self.sigmas[i]), float(self.sigmas[i + 1])
        clean = sample + sigma * model_output
        if previous_clean is None or sigma_next <= 0.0:
            return sample + (sigma - sigma_next) * model_output, clean
        t, t_next, t_prev = -math.log(sigma), -math.log(sigma_next), -math.log(float(self.sigmas[i - 1]))
        h = t_next - t
        c2 = (t_prev - t) / h
        phi1 = math.expm1(-h) / -h
        phi2 = (phi1 - 1.0) / -h
        b1, b2 = phi1 - phi2 / c2, phi2 / c2
        return math.exp(-h) * sample + h * (b1 * clean + b2 * previous_clean), clean

    @staticmethod
    def lcm_noise_generator(seed: int) -> torch.Generator:
        """The CPU generator an LCM run draws its fresh noise from: seeded with ``seed + 1``, wrapped into
        the range ``manual_seed`` takes.
        """
        return torch.Generator().manual_seed((seed + 1) % 2**64)

    def window(self, start: int, stop: int, *, to_clean: bool = False) -> "MiniMaxH3Scheduler":
        """Steps ``[start, stop)`` of this schedule as a schedule of their own. ``to_clean`` makes the last
        of them land on sigma 0, the model's clean estimate, instead of on the next step's sigma, which
        ``grid_sigmas`` keeps.
        """
        part = MiniMaxH3Scheduler(shift=self._shift)
        part.sigmas = self.sigmas[start : stop + 1].clone()
        part.grid_sigmas = self.grid_sigmas[start : stop + 1]
        if to_clean:
            part.sigmas[-1] = 0.0
        part.timesteps = self.timesteps[start:stop]
        part.num_inference_steps = stop - start
        return part
