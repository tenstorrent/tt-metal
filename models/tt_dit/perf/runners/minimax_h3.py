# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""MiniMax-H3 runners: the t2va pipeline.

Builds what `tests/models/minimax_h3/test_pipeline_minimax_h3.py::test_t2va_end_to_end` builds: the
pipeline from `create_pipeline` at its mesh preset (`_PRESETS_BH` / `_PRESETS_WH`), a quiet warm-up
generation at the request's shape, then the timed generations. Model code is imported inside `build`,
so importing this module stays cheap.

The video is scored; the soundtrack is generated but not scored, since the harness has no audio metrics yet.

accuracy_mode keys (tt side), each passed to `MiniMaxH3Pipeline.create_pipeline`; `{}` is the pipeline's defaults
(the lossless configuration):
- `dit_weight_dtype`: the DiT blocks' to_qkv / to_out / ff1 / ff2 weight dtype, a ttnn name ("bfloat16",
  "bfloat8_b"; lossy below bf16).
- `ff1_output_dtype`: the DiT feed-forward's ff1 -> ff2 intermediate dtype, a ttnn name (lossy below bf16).
- `dit_math_fidelity`: those four matmuls' fidelity, a MathFidelity name ("HiFi2", "LoFi"; lossy below HiFi2).
- `dit_sdpa_fidelity`: the blocks' ring SDPA QK^T / softmax @ V fidelity, a MathFidelity name (lossy below HiFi2).
- `dit_sdpa_exp_approx`: true / false, the blocks' ring SDPA approximate exp (lossy).
- `dit_fsdp`: true / false, the DiT weights sharded on the SP axis and gathered per layer (default: the preset's).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..output import Output
from ..runner import Runner, register
from ..spec import SpecError, resolve_json, resolve_text
from .wan2_2 import _section_means

TASKS = ("t2va",)
DTYPE_KEYS = ("dit_weight_dtype", "ff1_output_dtype")
DTYPE_NAMES = ("bfloat16", "bfloat8_b", "bfloat4_b")
FIDELITY_NAMES = ("LoFi", "HiFi2", "HiFi3", "HiFi4")
FIDELITY_KEYS = ("dit_math_fidelity", "dit_sdpa_fidelity")
BOOL_KEYS = ("dit_fsdp", "dit_sdpa_exp_approx")


def _pipeline_kwargs(accuracy_mode: dict[str, Any]) -> dict[str, Any]:
    """`accuracy_mode` -> `create_pipeline` kwargs (dtype names to ttnn dtypes)."""
    import ttnn

    kwargs = {key: getattr(ttnn, accuracy_mode[key]) for key in DTYPE_KEYS if key in accuracy_mode}
    for key in FIDELITY_KEYS:
        if key in accuracy_mode:
            kwargs[key] = getattr(ttnn.MathFidelity, accuracy_mode[key])
    for key in BOOL_KEYS:
        if key in accuracy_mode:
            kwargs[key] = accuracy_mode[key]
    return kwargs

# Device parameters per machine, as `tests/models/minimax_h3/common.py` opens each mesh. The pipeline takes
# its axes, links and topology from its own preset for the mesh shape, so only the open differs here.
L1_SMALL = 65536
FABRICS: dict[str, str] = {
    "bh-qb-2x2": "line_8k",
    "bh-galaxy-4x8": "ring_8k",
}


def _fabric(spec) -> str:
    name = spec.machine_spec["name"]
    if name not in FABRICS:
        raise SpecError(
            f"{spec.source or spec.id}: MiniMax-H3 has no device parameters for machine {name!r}; "
            f"machines: {sorted(FABRICS)}"
        )
    return FABRICS[name]


def _prompt_entries(inputs: dict[str, Any]) -> list[dict[str, Any]]:
    if "prompts" in inputs:
        return resolve_json(inputs["prompts"])
    return [{"text": resolve_text(inputs["prompt"])}]


def _to_uint8_clip(video) -> np.ndarray:
    """`(1, 3, F, H, W)` float in [0, 1] -> `(F, H, W, 3)` uint8; clamp and round first, a bare cast wraps."""
    assert video.ndim == 5 and video.shape[0] == 1, f"unexpected video shape {tuple(video.shape)}"
    return video[0].permute(1, 2, 3, 0).clamp(0, 1).mul(255).round().byte().cpu().numpy()


@register("minimax-h3", "pipeline")
class MiniMaxH3PipelineRunner(Runner):
    INPUT_KEYS = frozenset(
        {"task", "prompt", "prompts", "seeds", "width", "height", "num_frames", "num_inference_steps"}
    )
    TT_ACCURACY_KEYS = frozenset({*DTYPE_KEYS, *FIDELITY_KEYS, *BOOL_KEYS})

    def validate(self) -> None:
        super().validate()
        where = self.spec.source or self.spec.id
        mode = self.spec.accuracy_mode
        for key in DTYPE_KEYS:
            if key in mode and mode[key] not in DTYPE_NAMES:
                raise SpecError(f"{where}: accuracy_mode.{key} must be one of {list(DTYPE_NAMES)}")
        for key in FIDELITY_KEYS:
            if key in mode and mode[key] not in FIDELITY_NAMES:
                raise SpecError(f"{where}: accuracy_mode.{key} must be one of {list(FIDELITY_NAMES)}")
        for key in BOOL_KEYS:
            if key in mode and not isinstance(mode[key], bool):
                raise SpecError(f"{where}: accuracy_mode.{key} must be true or false")
        inputs = self.spec.input_spec
        for key in ("task", "seeds", "width", "height", "num_frames", "num_inference_steps"):
            if key not in inputs:
                raise SpecError(f"{where}: input_spec needs {key!r}")
        if inputs["task"] not in TASKS:
            raise SpecError(f"{where}: task must be one of {list(TASKS)}")
        if ("prompt" in inputs) == ("prompts" in inputs):
            raise SpecError(f"{where}: input_spec needs either 'prompt' or 'prompts'")
        prompts = _prompt_entries(inputs)
        if not prompts or not all(isinstance(p, dict) and isinstance(p.get("text"), str) for p in prompts):
            raise SpecError(f"{where}: prompts must be a non-empty list of {{'text': ..., 'vbench'?: ...}}")
        if not isinstance(inputs["seeds"], list) or not inputs["seeds"]:
            raise SpecError(f"{where}: seeds must be a non-empty list")
        _fabric(self.spec)

    def device_params(self) -> dict[str, Any]:
        from ...utils.test import line_params_8k_req_exact_devices, ring_params_8k_req_exact_devices

        params = {"line_8k": line_params_8k_req_exact_devices, "ring_8k": ring_params_8k_req_exact_devices}
        return {**params[_fabric(self.spec)], "l1_small_size": L1_SMALL}

    def build(self, mesh_device) -> None:
        from ...pipelines.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline

        self.pipeline = MiniMaxH3Pipeline.create_pipeline(
            mesh_device=mesh_device, vae_output_type="float", **_pipeline_kwargs(self.spec.accuracy_mode)
        )
        self.mesh_device = mesh_device

    def run(self) -> Output:
        import torch

        import ttnn
        from models.perf.benchmarking_utils import BenchmarkProfiler

        from ...pipelines.events import profiler_event_callback
        from ...pipelines.minimax_h3.packing import MINIMAX_H3_FPS
        from ...pipelines.minimax_h3.policy import align_num_frames

        inputs, timing = self.spec.input_spec, self.spec.output_spec.get("timing", {})
        entries = _prompt_entries(inputs)
        shape = {k: inputs[k] for k in ("width", "height", "num_frames")}

        # A quiet generation at the request's shape compiles every program the timed ones run; a few steps
        # are enough, since the denoise programs do not depend on the step count.
        for _ in range(timing.get("warmup_runs", 1)):
            with torch.no_grad(), self.pipeline.quiet():
                self.pipeline(entries[0]["text"], **shape, num_inference_steps=3, seed=inputs["seeds"][0])
        ttnn.synchronize_device(self.mesh_device)

        profiler = BenchmarkProfiler()
        clips, iterations, clip_entries = [], [], []
        for entry in entries:
            for seed in inputs["seeds"]:
                for _ in range(timing.get("timed_runs", 1)):
                    iteration = len(iterations)
                    iterations.append(iteration)
                    with profiler("run", iteration=iteration):
                        with torch.no_grad():
                            output = self.pipeline(
                                entry["text"],
                                **shape,
                                num_inference_steps=inputs["num_inference_steps"],
                                seed=seed,
                                on_event=profiler_event_callback(profiler, iteration),
                            )
                        ttnn.synchronize_device(self.mesh_device)
                clips.append(_to_uint8_clip(output.video))
                clip_entries.append(entry)

        frames = align_num_frames(inputs["num_frames"])
        return Output(
            kind="video",
            clips=clips,
            timings=_section_means(profiler, iterations),
            fps=MINIMAX_H3_FPS,
            prompt=entries[0]["text"] if len(entries) == 1 else None,
            seeds=list(inputs["seeds"]),
            prompts=[e["text"] for e in clip_entries] if "prompts" in inputs else [],
            vbench_info=[e.get("vbench") for e in clip_entries] if "prompts" in inputs else [],
            extra={"expected_shape": (frames, inputs["height"], inputs["width"], 3)},
        )

    def resolved_accuracy_mode(self) -> dict[str, Any]:
        out = dict(self.spec.accuracy_mode)
        pipeline = getattr(self, "pipeline", None)
        if pipeline is not None:
            out["resolved"] = {
                "tp_axis": pipeline.tp_axis,
                "sp_axis": pipeline.sp_axis,
                "dit_fsdp": pipeline.dit_fsdp,
                "dynamic_length": pipeline.dynamic_length,
                "coresident": pipeline.coresident,
                "ff1_output_dtype": getattr(pipeline.ff1_output_dtype, "name", pipeline.ff1_output_dtype),
                "dit_weight_dtype": getattr(pipeline.dit_weight_dtype, "name", pipeline.dit_weight_dtype),
                "dit_math_fidelity": getattr(pipeline.dit_math_fidelity, "name", pipeline.dit_math_fidelity),
                "dit_sdpa_fidelity": getattr(pipeline.dit_sdpa_fidelity, "name", pipeline.dit_sdpa_fidelity),
                "dit_sdpa_exp_approx": pipeline.dit_sdpa_exp_approx,
                "low_precision": pipeline.low_precision,
            }
        return out

    def close(self) -> None:
        pipeline = getattr(self, "pipeline", None)
        if pipeline is not None and hasattr(pipeline, "release_traces"):
            pipeline.release_traces()
