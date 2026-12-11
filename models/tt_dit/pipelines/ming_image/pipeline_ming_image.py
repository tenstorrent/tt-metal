# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Ming-Image-0.2-Design text-to-image on one Blackhole Galaxy (4x8 mesh).

    prompt -> tokenizer (host) -> MLLM prefill (BailingMoeV2, once) -> query states -> connector (once)
           -> caption features: connector output + proj_directvlm of the MLLM hidden states
           -> DiT caption prep + context refiner (once per image)
           -> num_inference_steps x [DiT forward -> FlowMatch Euler step], latents on device, the DiT step traced
              (steps with dt = 0, i.e. the last one, are skipped: they leave the latents unchanged)
           -> VAE decode (RGBA)

The sampling follows the reference pipeline (github.com/inclusionAI/Ming-Image, `diffusion/pipeline.py`): fp32 noise
from `torch.manual_seed(seed)`, the checkpoint's FlowMatchEulerDiscreteScheduler (static shift, sigma_min 0), model
timestep (1000 - t) / 1000, latents cast to bf16 for the transformer, velocity negated, Euler step in fp32. With
guidance_scale <= 1 the reference runs no classifier-free guidance (one transformer forward per step); guidance > 1 is
not implemented here.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from loguru import logger
from PIL import Image

import ttnn

from ...encoders.ming_image.connector import MingConnector, MingConnectorConfig, load_connector_state_dict
from ...encoders.ming_image.mllm import MingMllm
from ...models.transformers.ming_image.transformer_ming_image import (
    MingImageTransformer,
    MingPrecision,
    dit_topology,
    load_ming_dit_state_dict,
)
from ...models.vae.vae_ming_image import MingVaeDecoderAdapter
from ...parallel.config import DiTParallelConfig, ParallelFactor, VaeHWParallelConfig
from ...parallel.manager import CCLManager
from ...utils import tensor as tensor_utils
from ...utils.tracing import Tracer
from ..events import DenoiseStep, PipelineEventCallback, event_section, null_callback
from ..pipeline_api import PipelineAPIMixin
from . import policy

HF_REPO = "inclusionAI/Ming-Image-0.2-Design"
_WEIGHTS_SUBFOLDERS = ("mllm", "mlp", "connector", "transformer", "vae", "scheduler")

# Per-mesh-shape presets (Blackhole). `sp` and `tp` are mesh axes (the DiT's sequence and tensor parallel axes; the
# factors are the mesh's sizes on them). The device params are what the mesh must be opened with: the 1D ring fabric
# (the DiT's collectives then run as rings), L1_SMALL for the VAE's convolutions, and a trace region for the opt-in
# encode / step traces (MING_TRACE_ENCODE, MING_TRACE_STEP). These are the stage 2 / 4 pipeline test's settings.
_PRESETS: dict[tuple[int, ...], dict] = {
    (4, 8): {
        "sp_axis": 0,
        "tp_axis": 1,
        "num_links": 2,
        "device_params": {"fabric": "ring", "l1_small_size": 32768, "trace_region_size": 400_000_000},
    },
}


def _preset(mesh_shape: Sequence[int]) -> dict:
    preset = _PRESETS.get(tuple(mesh_shape))
    if preset is None:
        msg = f"no Ming-Image preset for mesh shape {tuple(mesh_shape)}; known: {list(_PRESETS)}"
        raise ValueError(msg)
    return preset


def device_params(mesh_shape: Sequence[int]) -> dict:
    """The keyword arguments to open a mesh of `mesh_shape` with (`ttnn.open_mesh_device` / pytest `device_params`)."""
    params = dict(_preset(mesh_shape)["device_params"])
    fabric = params.pop("fabric")
    params["fabric_config"] = ttnn.FabricConfig.FABRIC_1D_RING if fabric == "ring" else ttnn.FabricConfig.FABRIC_1D
    return params


def resolve_weights_dir(weights_dir: str | os.PathLike | None = None) -> Path:
    """A local checkpoint directory as is; else MING_WEIGHTS; else the Hugging Face repo, downloaded (cached)."""
    weights = weights_dir if weights_dir is not None else os.environ.get("MING_WEIGHTS")
    if weights is not None and os.path.isdir(weights):
        return Path(weights)
    from huggingface_hub import snapshot_download

    repo = HF_REPO if weights is None else str(weights)
    logger.info(f"resolving Ming-Image weights from Hugging Face repo {repo}")
    patterns = ["config.json", *(f"{sub}/*" for sub in _WEIGHTS_SUBFOLDERS)]
    return Path(snapshot_download(repo_id=repo, allow_patterns=patterns))


# The reference processor's text-to-image chat text (BailingMM2Processor.apply_chat_template with one HUMAN text
# message and add_generation_prompt=True): a fixed system turn, the prompt, then the assistant role.
CHAT_TEMPLATE = (
    "<role>SYSTEM</role>你是一个友好的AI助手。\n\ndetailed thinking off<|role_end|>"
    "<role>HUMAN</role>{prompt}<|role_end|><role>ASSISTANT</role>"
)


def _live_buffers(device: ttnn.MeshDevice) -> set[tuple[int, int, str]]:
    """(address, size per bank, buffer type) of every allocated device buffer outside the trace region."""
    out = set()
    for b in ttnn._ttnn.reports.get_buffers(device):
        kind = str(b.buffer_type)
        if "TRACE" not in kind.upper():
            out.add((b.address, b.max_size_per_bank, kind))
    return out


class GuardedTracer:
    """A Tracer whose replay never writes a buffer someone else owns.

    A ttnn trace replays its captured intermediates at the addresses they had during capture, which were freed when
    capture ended; a buffer allocated after the capture and still alive at replay (e.g. the weights of a DiT rebuilt
    in the same process) can sit there and be overwritten. Replay writes only (a) the tracer's own inputs, outputs and
    the weights, all alive at the end of the capture, and (b) memory that was free then. So before each replay the
    live buffers are compared with those at the end of the capture: any other buffer still alive (apart from this
    call's own inputs, which are copied into the trace's inputs first) may overlap (b), and the trace is released and
    captured again with that buffer in place. The scan (``ttnn._ttnn.reports.get_buffers``) takes ~50 ms on the 4x8
    mesh.
    """

    def __init__(self, function, *, device: ttnn.MeshDevice) -> None:
        self._function = function
        self._device = device
        self._tracer: Tracer | None = None
        self._owned: set[tuple[int, int, str]] = set()
        self.captures = 0
        self.check_s = 0.0  # time of the last check

    def __call__(self, *args, **kwargs):
        mine = {a.buffer_address() for a in args if isinstance(a, ttnn.Tensor) and a.device() is not None}
        if self._tracer is not None:
            t = time.time()
            foreign = {b for b in _live_buffers(self._device) - self._owned if b[0] not in mine}
            self.check_s = time.time() - t
            if foreign:
                logger.info(
                    f"encode trace: {len(foreign)} buffers allocated since capture are alive (e.g. "
                    f"{sorted(foreign)[:4]}; this call's inputs at {sorted(mine)}); recapturing"
                )
                self.release()
        if self._tracer is None:
            self._tracer = Tracer(self._function, device=self._device, clone_prep_inputs=False)
            out = self._tracer(*args, **kwargs)
            self._owned = _live_buffers(self._device)
            self.captures += 1
            return out
        return self._tracer(*args, **kwargs)

    def release(self) -> None:
        if self._tracer is not None:
            self._tracer.release_trace()
            self._tracer = None
            self._owned = set()


class FlowMatchEulerSchedule:
    """The checkpoint's FlowMatchEulerDiscreteScheduler as the reference pipeline sets it up (sigma_min forced to 0),
    computed as diffusers does (float64 linspace and shift, then float32)."""

    def __init__(self, scheduler_dir: str | Path) -> None:
        config = json.loads((Path(scheduler_dir) / "scheduler_config.json").read_text())
        if config.get("use_dynamic_shifting"):
            msg = "dynamic shifting is not implemented (the Ming checkpoint uses a static shift)"
            raise NotImplementedError(msg)
        self.num_train_timesteps = int(config.get("num_train_timesteps", 1000))
        self.shift = float(config.get("shift", 1.0))

    def sigmas(self, num_inference_steps: int) -> tuple[torch.Tensor, torch.Tensor]:
        """(timesteps [n] float32, sigmas [n + 1] float32 ending in 0)."""
        n = self.num_train_timesteps
        t = np.linspace(1.0 * n, 0.0 * n, num_inference_steps)  # sigma_max 1, sigma_min 0 (reference override)
        s = t / n
        s = self.shift * s / (1 + (self.shift - 1) * s)
        sigmas = torch.from_numpy(s).to(dtype=torch.float32)
        timesteps = sigmas * n
        return timesteps, torch.cat([sigmas, torch.zeros(1)])


@dataclass
class MingImageTimings:
    load_s: dict[str, float] = field(default_factory=dict)
    encode_s: float = 0.0
    caption_s: float = 0.0
    step_s: list[float] = field(default_factory=list)  # per forward; dispatch times only if steps_synced is False
    steps_synced: bool = True
    loop_s: float = 0.0  # the whole sampling loop: steps plus latent upload / download
    decode_s: float = 0.0  # VAE decode (upload, decoder, download) and postprocessing to PIL
    vae_s: float = 0.0  # the VAE decode part of decode_s
    total_s: float = 0.0

    def step_median(self) -> float:
        """Median time per forward; the loop's mean when the steps were not synced one by one."""
        if not self.step_s:
            return 0.0
        return float(np.median(self.step_s)) if self.steps_synced else self.loop_s / len(self.step_s)

    def summary(self) -> str:
        steps = sum(self.step_s) if self.steps_synced else self.loop_s
        return (
            f"encode {self.encode_s:.2f}s, caption {self.caption_s:.2f}s, "
            f"{len(self.step_s)} forwards {steps:.2f}s ({steps / max(len(self.step_s), 1):.3f}s/forward), "
            f"decode {self.decode_s:.2f}s (vae {self.vae_s:.2f}s), total {self.total_s:.2f}s"
        )


class MingImagePipeline(PipelineAPIMixin):
    """Text-to-image. `MingImagePipeline.create_pipeline(mesh_device=...)` (or `MingImagePipeline(mesh_device=...,
    weights_dir=...)`) loads every component on the mesh; calling it with a prompt returns the RGBA PIL image (and
    records `last_timings`, `last_latents`); with `prompts=[...]` it returns a list of images."""

    @classmethod
    def create_pipeline(
        cls,
        *,
        mesh_device: ttnn.MeshDevice,
        weights_dir: str | os.PathLike | None = None,
        precision: str | MingPrecision | None = None,
        num_links: int | None = None,
        resolutions: Sequence[tuple[int, int]] | None = None,
        run_warmup: bool = True,
    ) -> MingImagePipeline:
        """Build the pipeline with the preset of the mesh's shape and, by default, warm it up to serve.

        `weights_dir`: a checkpoint directory, else MING_WEIGHTS, else the Hugging Face repo (downloaded). The mesh
        must be open with `device_params(mesh_device.shape)`. `resolutions` ((width, height); default
        `policy.served_resolutions(mesh_shape)`) are warmed by `warmup`: after it, no request at those sizes with a
        prompt of at most `policy.MING_IMAGE_MAX_TEXT_TOKENS` tokens compiles a program. `run_warmup=False` skips it."""
        preset = _preset(mesh_device.shape)
        pipe = cls(
            mesh_device=mesh_device,
            weights_dir=resolve_weights_dir(weights_dir),
            sp_axis=preset["sp_axis"],
            tp_axis=preset["tp_axis"],
            num_links=num_links if num_links is not None else preset["num_links"],
            precision=precision,
        )
        if run_warmup:
            pipe.warmup(sizes=resolutions)
        return pipe

    def __init__(
        self,
        *,
        mesh_device: ttnn.MeshDevice,
        weights_dir: str | Path,
        sp_axis: int = 0,
        tp_axis: int = 1,
        num_links: int = 2,
        precision: str | MingPrecision | None = None,
    ) -> None:
        """`precision`: the DiT precision, "lossless" (the default) or "low" (the low-precision configuration,
        `MingPrecision.PRESETS`), a `MingPrecision` or an override string (`MingPrecision.parse`); None reads the
        MING_PRECISION environment variable (default "lossless")."""
        from tokenizers import Tokenizer

        if not isinstance(precision, MingPrecision):
            precision = MingPrecision.parse(precision if precision is not None else os.environ.get("MING_PRECISION"))
        self.precision = precision
        logger.info(f"DiT precision: {precision}")

        self.mesh_device = mesh_device
        self.weights_dir = Path(weights_dir)
        self.load_timings: dict[str, float] = {}
        shape = tuple(mesh_device.shape)

        t = time.time()
        self.tokenizer = Tokenizer.from_file(str(self.weights_dir / "mllm" / "tokenizer.json"))
        self.schedule = FlowMatchEulerSchedule(self.weights_dir / "scheduler")

        # MLLM: the encoder tests' CCL setup (one link).
        self.mllm_ccl = CCLManager(mesh_device=mesh_device, num_links=1, topology=ttnn.Topology.Linear)
        self.mllm = MingMllm.from_checkpoint(self.weights_dir, mesh_device=mesh_device, ccl_manager=self.mllm_ccl)
        self.load_timings["mllm"] = time.time() - t

        t = time.time()
        self.connector = MingConnector(MingConnectorConfig.from_checkpoint(self.weights_dir), mesh_device=mesh_device)
        self.connector.load_torch_state_dict(load_connector_state_dict(self.weights_dir))
        self.load_timings["connector"] = time.time() - t

        t = time.time()
        # The DiT's collectives run as rings when the mesh was opened with the 1D ring fabric (stage 4: the TP
        # all-gather-matmuls, the ring SDPA's K/V gather and the norms' stats gather all get faster), else Linear.
        self.dit_ccl = CCLManager(mesh_device=mesh_device, num_links=num_links, topology=dit_topology())
        parallel = DiTParallelConfig(
            cfg_parallel=ParallelFactor(factor=1, mesh_axis=0),
            tensor_parallel=ParallelFactor(factor=shape[tp_axis], mesh_axis=tp_axis),
            sequence_parallel=ParallelFactor(factor=shape[sp_axis], mesh_axis=sp_axis),
        )
        self._dit_parallel = parallel
        self.dit = self._load_dit(precision)
        self.load_timings["dit"] = time.time() - t

        # VAE: the Qwen-Image layout on 4x8 (H over the TP axis, W over the SP axis).
        t = time.time()
        self.vae_ccl = CCLManager(mesh_device, num_links=num_links, topology=ttnn.Topology.Linear)
        self.vae = MingVaeDecoderAdapter(
            vae_dir=self.weights_dir / "vae",
            parallel_config=VaeHWParallelConfig.from_axes(mesh_device, h_axis=tp_axis, w_axis=sp_axis),
            ccl_manager=self.vae_ccl,
        )
        self.load_timings["vae"] = time.time() - t
        logger.info("loaded: " + ", ".join(f"{k} {v:.1f}s" for k, v in self.load_timings.items()))

        self._tracers: dict[tuple, Tracer] = {}
        # Sync the device after every step (per-step times in `last_timings.step_s`); off, the steps are queued
        # back to back (step_s then holds dispatch times; `loop_s` is the measured time), ~2 ms per step faster.
        self.sync_steps = False
        self.last_timings: MingImageTimings | None = None
        self.last_latents: torch.Tensor | None = None

        # The prompt encode (MLLM prefill + connector, ~2000 small ops) replays a trace per sequence bucket; it
        # needs a trace region on the mesh (device_params trace_region_size). Off by default: a replay writes the
        # capture's freed intermediates, so it is guarded (GuardedTracer), and the guard's buffer scan (~50 ms) plus
        # the recapture it forces whenever a buffer allocated since stays alive (one does across generations) cost
        # more than the ~50 ms the trace saves. MING_TRACE_ENCODE=1 turns it on.
        self.trace_encode = os.environ.get("MING_TRACE_ENCODE", "0") == "1"
        self._encode_tracers: dict[tuple[int, int], GuardedTracer] = {}

    # ------------------------------------------------------------------------------------------------------------
    # host helpers
    # ------------------------------------------------------------------------------------------------------------

    def _load_dit(self, precision: MingPrecision) -> MingImageTransformer:
        config, state = load_ming_dit_state_dict(self.weights_dir / "transformer")
        dit = MingImageTransformer.from_config(
            config,
            mesh_device=self.mesh_device,
            ccl_manager=self.dit_ccl,
            parallel_config=self._dit_parallel,
            precision=precision,
        )
        dit.load_torch_state_dict(state)
        return dit

    def set_precision(self, precision: str | MingPrecision) -> None:
        """Rebuild the DiT at another precision (releases the captured DiT step traces and the old weights).
        Run the prompt encode untraced (`trace_encode = False`) around rebuilds: with a captured encode trace the
        rebuilt DiT's output was corrupted (stage 4 job 269110)."""
        if not isinstance(precision, MingPrecision):
            precision = MingPrecision.parse(precision)
        while self._tracers:
            self._tracers.pop(next(iter(self._tracers))).release_trace()
        self.dit = None
        import gc

        gc.collect()
        self.dit = self._load_dit(precision)
        self.precision = precision
        logger.info(f"DiT precision: {precision}")

    def tokenize(self, prompt: str) -> torch.Tensor:
        """Chat-templated token ids [L_text] (no BOS, as the reference processor)."""
        ids = self.tokenizer.encode(CHAT_TEMPLATE.format(prompt=prompt), add_special_tokens=False).ids
        return torch.tensor(ids, dtype=torch.int64)

    def count_text_tokens(self, prompt: str) -> int:
        """Tokens of the chat-templated prompt (what `policy.validate_prompt` limits)."""
        return int(self.tokenize(prompt).numel())

    def latent_size(self, width: int, height: int) -> tuple[int, int]:
        r = self.vae.spatial_compression_ratio
        return 2 * (height // (r * 2)), 2 * (width // (r * 2))

    @staticmethod
    def initial_latents(latent_h: int, latent_w: int, channels: int, seed: int) -> torch.Tensor:
        """The reference's noise: randn_tensor(generator=torch.manual_seed(seed)) on CPU, fp32."""
        return torch.randn(1, channels, latent_h, latent_w, generator=torch.manual_seed(seed), dtype=torch.float32)

    # ------------------------------------------------------------------------------------------------------------
    # stages
    # ------------------------------------------------------------------------------------------------------------

    def _encode_device(self, x, cos, sin, mask, query_rows, *, directvlm_rows: int) -> tuple[ttnn.Tensor, ttnn.Tensor]:
        """MLLM prefill + connector on device (traceable): (connector output [1, 256, 2560], directvlm rows)."""
        q, dv = self.mllm.prefill_device(x, cos, sin, mask, query_rows, directvlm_rows=directvlm_rows)
        q = ttnn.reshape(q, [1, q.shape[-2], q.shape[-1]])
        return self.connector.forward(q), dv

    def encode_prompt(self, prompt: str, *, traced: bool | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Prompt -> (cap_feats [1, 256, 2560] connector output, cap_feats_2 [1, L_text, 3840] direct-VLM features).

        Every device shape depends only on the tile-padded sequence length (and L rounded up to 128 for
        proj_directvlm), so a new prompt length in the same bucket reuses the compiled programs and the trace."""
        return self._encode_ids(self.tokenize(prompt), traced=traced)

    def _encode_ids(self, text_ids: torch.Tensor, *, traced: bool | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        traced = self.trace_encode if traced is None else traced
        inputs = self.mllm.prepare_inputs(text_ids)
        text_len = inputs.text_len
        args = self.mllm.device_inputs(inputs)
        rows = self.mllm.text_rows_padded(text_len, args[0].shape[2])
        fn = self._encode_device
        if traced:
            key = (args[0].shape[2], rows)
            if key not in self._encode_tracers:
                self._encode_tracers[key] = GuardedTracer(self._encode_device, device=self.mesh_device)
            fn = self._encode_tracers[key]
        cond, dv = fn(*args, directvlm_rows=rows)
        # read back before the next call (a trace reuses its output tensors)
        cap_feats = tensor_utils.to_torch(cond).float().reshape(1, -1, cond.shape[-1])
        dv = tensor_utils.to_torch(dv)
        cap_feats_2 = dv.reshape(-1, dv.shape[-1])[:text_len].float().reshape(1, text_len, -1)
        return cap_feats, cap_feats_2

    def denoise_step(
        self, latents: torch.Tensor, t: torch.Tensor, sigma: torch.Tensor, sigma_next: torch.Tensor, caption, geometry
    ) -> torch.Tensor:
        """One reference denoising step: DiT forward at model timestep (1000 - t) / 1000, Euler step on -velocity."""
        _, _, h, w = latents.shape
        x = self.dit.upload_latents(latents.to(torch.bfloat16))
        t_freq = self.dit.upload_timestep(((1000 - t) / 1000).reshape(1))
        out = self.dit.forward(x, t_freq, caption, geometry)
        velocity = -self.dit.download_velocity(out, geometry, h, w)
        return latents + (sigma_next - sigma) * velocity

    def _step_tracer(self, key: tuple) -> Tracer:
        """One captured DiT step per (latent size, caption length); the oldest is released past MAX_TRACES."""
        if key not in self._tracers:
            while len(self._tracers) >= self.MAX_TRACES:
                self._tracers.pop(next(iter(self._tracers))).release_trace()
            self._tracers[key] = Tracer(self.dit.velocity, device=self.mesh_device, prep_run=True)
        return self._tracers[key]

    def _denoise_device(
        self,
        latents: torch.Tensor,
        timesteps,
        sigmas,
        caption,
        geometry,
        *,
        traced: bool,
        timings: MingImageTimings,
        on_event: PipelineEventCallback = null_callback,
    ) -> torch.Tensor:
        """The sampling loop with the latents on device: fp32 patchified latents [1, image_len, 64], replicated; per
        step the DiT forward (`MingImageTransformer.velocity`, bf16 input as the reference) and the fp32 Euler step
        latents + (sigma_next - sigma) * -velocity, on device. Steps with sigma_next == sigma (the last one, 0 -> 0,
        in the reference sampler too) leave the latents unchanged, so their forward is skipped.

        Traced, every input is copied into the captured trace's own input buffers on the first step (the inputs
        made for this image are allocated after the capture and may be overwritten by a replay), and the later
        steps pass those buffers back, so only the latents and the timestep change."""
        dit, mesh = self.dit, self.mesh_device
        _, _, h, w = latents.shape
        args = [
            tensor_utils.from_torch(dit.patchify(latents.float()), device=mesh, dtype=ttnn.float32),
            None,
            caption.unified_rows,
            *geometry["image_rope"],
            *geometry["unified_rope"],
            geometry["logical_n"] if geometry["logical_n"] is not None else geometry["image_len"] + caption.caption_len,
        ]
        kwargs = dict(image_len=geometry["image_len"])
        # one trace per set of shapes (and per caption length when it is a host int, not a device tensor)
        key = (h, w, geometry["caption_rows"], geometry["unified_padded"], args[-1] if isinstance(args[-1], int) else None)
        tracer = self._step_tracer(key) if traced else None
        n = len(timesteps)
        for i, ts in enumerate(timesteps):
            dt = float(sigmas[i + 1] - sigmas[i])  # fp32 difference, as the reference's (sigma_next - sigma)
            if dt == 0.0:
                logger.info(f"step {i + 1}/{n} t={float(ts):.2f}: dt = 0, skipped (output unchanged)")
                continue
            t = time.time()
            on_event(DenoiseStep(step=i + 1, total=n, sigma=float(sigmas[i])))
            with event_section(on_event, f"denoising_step_{i + 1}"):
                t_freq = dit.timestep_frequencies(((1000 - ts) / 1000).reshape(1)).reshape(1, 1, -1)
                args[1] = tensor_utils.from_torch(t_freq, device=mesh, on_host=traced)
                if tracer is not None:
                    out = tracer(*args, **kwargs, traced=True, tracer_blocking_execution=False)
                    args = [tracer.inputs[k] for k in range(len(args))]
                else:
                    out = dit.velocity(*args, **kwargs)
                # latents + dt * (-v) == latents + (-dt) * v exactly (fp32, round to nearest)
                args[0] = ttnn.add(args[0], ttnn.multiply(ttnn.typecast(out, ttnn.float32), -dt))
                if self.sync_steps:  # per-step times; else step_s holds dispatch times and the loop syncs once
                    ttnn.synchronize_device(mesh)
            timings.step_s.append(time.time() - t)
            timings.steps_synced = self.sync_steps
            logger.info(f"step {i + 1}/{n} t={float(ts):.2f}: {timings.step_s[-1]:.3f}s"
                        + ("" if self.sync_steps else " (dispatch)"))
        lat = tensor_utils.to_torch(args[0]).float()
        return dit.unpatchify(lat, h, w)

    MAX_TRACES = 2
    CAPTION_BUCKET = 128

    def __call__(
        self,
        prompt: str | None = None,
        *,
        prompts: Sequence[str] | None = None,
        negative_prompts: Sequence[str] | None = None,
        width: int = 2048,
        height: int = 2048,
        num_inference_steps: int = policy.MING_IMAGE_NUM_INFERENCE_STEPS,
        guidance_scale: float = policy.MING_IMAGE_GUIDANCE_SCALE,
        seed: int = 0,
        loop: str = "device",
        traced: bool | None = None,
        caption_bucket: int | None = CAPTION_BUCKET,
        on_event: PipelineEventCallback | None = None,
    ) -> Image.Image | list[Image.Image]:
        """`prompt` returns one image; `prompts` (the tt_dit pipeline API, `PipelineAPIMixin.run_single_prompt`)
        returns a list, one image per prompt, all with `seed`. `negative_prompts` must be None or empty: without
        classifier-free guidance (guidance 1.0) the reference has no negative prompt.

        `loop="device"` (default): latents on device, dt = 0 steps skipped, DiT step traced if `traced` (needs
        `trace_region_size` in the device params, e.g. 150 MB). Default untraced (MING_TRACE_STEP=1 turns it on): a
        trace replays its intermediates at addresses freed after capture, so any device buffer allocated after the
        capture and alive at a replay is overwritten (corrupt images in stage 4 job 269188); the trace saves ~3 ms
        per step. So `traced=True` with `prompts` (what `run_single_prompt` passes) is treated like None.
        `loop="host"`: the stage 2 loop (host latents and Euler step, every step run), kept as the reference for the
        device loop. `caption_bucket`: caption rows on device rounded up to this many
        (`MingImageTransformer.prepare_geometry`), so prompts of different lengths in a bucket share compiled
        programs and the captured trace; None rounds to 32 as the reference. All of these give final latents
        bit-identical to the stage 2 host loop. `on_event`: section events `total`, `encoder`, `denoising` (with
        `denoising_step_<n>` per forward, each after a `DenoiseStep`) and `vae`."""
        if negative_prompts and any(negative_prompts):
            msg = "negative prompts need classifier-free guidance, which Ming-Image does not run at guidance 1.0"
            raise ValueError(msg)
        if (prompt is None) == (prompts is None):
            msg = "pass exactly one of prompt or prompts"
            raise ValueError(msg)
        if traced is True and prompts is not None:
            traced = None  # the API's default request; the step trace stays opt-in (see above)
        kwargs = dict(
            width=width,
            height=height,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            seed=seed,
            loop=loop,
            traced=traced,
            caption_bucket=caption_bucket,
            on_event=on_event or null_callback,
        )
        if prompts is not None:
            return [self._generate(self.tokenize(p), **kwargs) for p in prompts]
        return self._generate(self.tokenize(prompt), **kwargs)

    def _generate(
        self,
        text_ids: torch.Tensor,
        *,
        width: int,
        height: int,
        num_inference_steps: int,
        guidance_scale: float,
        seed: int,
        loop: str,
        traced: bool | None,
        caption_bucket: int | None,
        on_event: PipelineEventCallback,
    ) -> Image.Image:
        if guidance_scale > 1.0:
            msg = "classifier-free guidance (guidance_scale > 1) is not implemented; the checkpoint's setting is 1.0"
            raise NotImplementedError(msg)
        if traced is None:
            traced = os.environ.get("MING_TRACE_STEP", "0") == "1"
        timings = MingImageTimings(load_s=dict(self.load_timings))
        sync = lambda: ttnn.synchronize_device(self.mesh_device)  # noqa: E731
        t_all = time.time()

        with event_section(on_event, "total"):
            with event_section(on_event, "encoder"):
                cap_feats, cap_feats_2 = self._encode_ids(text_ids)
                sync()
                timings.encode_s = time.time() - t_all

                t = time.time()
                latent_h, latent_w = self.latent_size(width, height)
                geometry = self.dit.prepare_geometry(
                    latent_h=latent_h, latent_w=latent_w, text_len=cap_feats_2.shape[1], caption_bucket=caption_bucket
                )
                caption = self.dit.prepare_caption(cap_feats, cap_feats_2, geometry)
                sync()
                timings.caption_s = time.time() - t

            latents = self.initial_latents(latent_h, latent_w, self.dit.in_channels, seed)
            timesteps, sigmas = self.schedule.sigmas(num_inference_steps)
            t_loop = time.time()
            with event_section(on_event, "denoising"):
                if loop == "device":
                    latents = self._denoise_device(
                        latents, timesteps, sigmas, caption, geometry, traced=traced, timings=timings, on_event=on_event
                    )
                elif loop == "host":
                    for i, ts in enumerate(timesteps):
                        t = time.time()
                        latents = self.denoise_step(latents, ts, sigmas[i], sigmas[i + 1], caption, geometry)
                        timings.step_s.append(time.time() - t)
                        logger.info(f"step {i + 1}/{num_inference_steps} t={float(ts):.2f}: {timings.step_s[-1]:.3f}s")
                else:
                    msg = f"loop must be 'device' or 'host', got {loop!r}"
                    raise ValueError(msg)
            timings.loop_s = time.time() - t_loop
            self.last_latents = latents

            t = time.time()
            with event_section(on_event, "vae"):
                pil = self.vae.decode_pil(latents)[0]  # the same pixels as postprocess(decode(latents))
            timings.vae_s = timings.decode_s = time.time() - t
        timings.total_s = time.time() - t_all
        self.last_timings = timings
        logger.info(f"generated {width}x{height}: {timings.summary()}")
        return pil

    # ------------------------------------------------------------------------------------------------------------
    # serving
    # ------------------------------------------------------------------------------------------------------------

    def warmup_text_lengths(self, max_text_tokens: int = policy.MING_IMAGE_MAX_TEXT_TOKENS) -> tuple[list[int], list[int]]:
        """Text lengths (chat-templated tokens) covering every prompt-length shape up to `max_text_tokens`: one per
        MLLM shape (sequence of text + query tokens in 32-row tiles, and directvlm rows in `mllm.TEXT_BUCKET`s), and
        one per DiT caption bucket (`CAPTION_BUCKET`)."""
        nq = self.mllm.cfg.num_query_tokens + 2  # the query tokens and their start / end markers
        mllm: dict[tuple[int, int], int] = {}
        dit: dict[int, int] = {}
        for n in range(self.count_text_tokens(""), max_text_tokens + 1):
            padded = -(-(n + nq) // 32) * 32
            mllm.setdefault((padded, self.mllm.text_rows_padded(n, padded)), n)
            caption_len, _ = self.dit.caption_lengths(n)
            dit.setdefault(-(-caption_len // self.CAPTION_BUCKET), n)
        return sorted(mllm.values()), sorted(dit.values())

    def warmup_ids(self, text_len: int) -> torch.Tensor:
        """Chat-templated token ids of `text_len` tokens: the template with a repeated word as the prompt."""
        head, tail = CHAT_TEMPLATE.split("{prompt}")
        head_ids = self.tokenizer.encode(head, add_special_tokens=False).ids
        tail_ids = self.tokenizer.encode(tail, add_special_tokens=False).ids
        word = self.tokenizer.encode("sunrise", add_special_tokens=False).ids[0]
        n = text_len - len(head_ids) - len(tail_ids)
        assert n >= 0, (text_len, len(head_ids), len(tail_ids))
        return torch.tensor([*head_ids, *([word] * n), *tail_ids], dtype=torch.int64)

    def warmup(
        self,
        sizes: Sequence[tuple[int, int]] | None = None,
        *,
        max_text_tokens: int = policy.MING_IMAGE_MAX_TEXT_TOKENS,
        num_inference_steps: int = 2,
    ) -> float:
        """Compile every program a request at `sizes` (default the mesh's served sizes) with a prompt of at most
        `max_text_tokens` tokens runs: the prompt encode at one length per MLLM sequence bucket, then a whole image
        (`num_inference_steps` = 2: one forward and the dt = 0 step) at one length per DiT caption bucket and size.
        The images are discarded. Returns the time it took (s), also kept in `warmup_s`."""
        if sizes is None:
            sizes = policy.served_resolutions(self.mesh_device.shape)
        t = time.time()
        mllm_lengths, dit_lengths = self.warmup_text_lengths(max_text_tokens)
        for n in mllm_lengths:
            self._encode_ids(self.warmup_ids(n))
        for width, height in sizes:
            for n in dit_lengths:
                self._generate(
                    self.warmup_ids(n),
                    width=width,
                    height=height,
                    num_inference_steps=num_inference_steps,
                    guidance_scale=1.0,
                    seed=0,
                    loop="device",
                    traced=None,
                    caption_bucket=self.CAPTION_BUCKET,
                    on_event=null_callback,
                )
        ttnn.synchronize_device(self.mesh_device)
        self.warmup_s = time.time() - t
        logger.info(
            f"warmup {self.warmup_s:.1f}s: sizes {list(sizes)}, encode at text lengths {mllm_lengths}, "
            f"images at text lengths {dit_lengths}"
        )
        return self.warmup_s
