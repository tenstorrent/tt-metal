# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Wan2.2 runners: the full pipeline (t2v, i2v) and the transformer block.

The pipeline runner builds what `tests/models/wan2_2/test_performance_wan.py` builds; the block runner
does what `test_transformer_wan.py::test_wan_transformer_block` does, with the torch block as its torch
side. Model code is imported inside `build`, so importing this module stays cheap.

accuracy_mode keys (tt side):
- `quant`: per-layer precision, `QuantConfig` spelled out. Keys are the layers
  (self_attn_qkv, self_attn_out, cross_attn_q, cross_attn_kv, cross_attn_out, ffn_ff1, ffn_ff2) with
  weight_dtype, activation_dtype, math_fidelity, fp32_dest_acc, and ring_sdpa with input_dtype,
  math_fidelity, fp32_dest_acc. Dtypes are ttnn names ("bfloat16", "bfloat8_b"); fidelities are
  MathFidelity names ("LoFi", "HiFi2"). A layer left out keeps the default (bf16, HiFi2).
- `dbcache`: `null` for no step caching, a `DBCacheConfig` dict for both experts, or
  `{"high_noise": {...}, "low_noise": {...}}`. Left out, the pipeline default applies, which caches
  i2v and not t2v, so configs should always state it.
torch side: `dtype` ("fp32" or "bf16").
"""

from __future__ import annotations

import re
import time
from dataclasses import asdict, is_dataclass
from typing import Any

import numpy as np

from ..output import Output
from ..runner import Runner, register
from ..spec import SpecError, resolve_path, resolve_text

CHECKPOINTS = {
    "t2v": "Wan-AI/Wan2.2-T2V-A14B-Diffusers",
    "i2v": "Wan-AI/Wan2.2-I2V-A14B-Diffusers",
}

# One preset per machine: the rows of test_performance_wan.py, minus the mesh shape.
PRESETS: dict[str, dict[str, Any]] = {
    "bh-qb-2x2": dict(sp_axis=0, tp_axis=1, num_links=2, dynamic_load=False, is_fsdp=True, fabric="line"),
    "wh-t3k-2x4": dict(sp_axis=0, tp_axis=1, num_links=1, dynamic_load=True, is_fsdp=True, fabric="line"),
    "bh-lb-2x4": dict(sp_axis=1, tp_axis=0, num_links=2, dynamic_load=True, is_fsdp=False, fabric="line"),
    "wh-galaxy-4x8": dict(sp_axis=1, tp_axis=0, num_links=4, dynamic_load=False, is_fsdp=True, fabric="ring"),
    "bh-galaxy-4x8": dict(sp_axis=1, tp_axis=0, num_links=2, dynamic_load=False, is_fsdp=False, fabric="ring_8k"),
    "bh-galaxy-4x8-line": dict(sp_axis=1, tp_axis=0, num_links=2, dynamic_load=False, is_fsdp=False, fabric="line"),
    "bh-quad-4x32": dict(
        sp_axis=1,
        tp_axis=0,
        num_links=2,
        dynamic_load=False,
        is_fsdp=False,
        fabric="ring_8k",
        trace_region_size=150_000_000,
        traced=True,
    ),
}

LINEAR_LAYERS = (
    "self_attn_qkv",
    "self_attn_out",
    "cross_attn_q",
    "cross_attn_kv",
    "cross_attn_out",
    "ffn_ff1",
    "ffn_ff2",
)
LINEAR_FIELDS = frozenset({"weight_dtype", "activation_dtype", "math_fidelity", "fp32_dest_acc"})
SDPA_FIELDS = frozenset({"input_dtype", "math_fidelity", "fp32_dest_acc"})
DBCACHE_EXPERTS = frozenset({"high_noise", "low_noise"})

_INDEXED_SECTION = re.compile(r"_\d+$")


# ----------------------------------------------------------------------------- shared helpers


def _preset(spec) -> dict[str, Any]:
    name = spec.machine_spec["name"]
    if name not in PRESETS:
        raise SpecError(
            f"{spec.source or spec.id}: Wan2.2 has no preset for machine {name!r}; presets: {sorted(PRESETS)}"
        )
    return PRESETS[name]


def _device_params(preset: dict[str, Any]) -> dict[str, Any]:
    from ...utils.test import (
        line_params_req_exact_devices,
        ring_params_8k_req_exact_devices,
        ring_params_req_exact_devices,
    )

    params = {
        "line": line_params_req_exact_devices,
        "ring": ring_params_req_exact_devices,
        "ring_8k": ring_params_8k_req_exact_devices,
    }[preset["fabric"]]
    params = dict(params)
    if "trace_region_size" in preset:
        params["trace_region_size"] = preset["trace_region_size"]
    return params


def _topology(preset: dict[str, Any]):
    import ttnn

    return ttnn.Topology.Linear if preset["fabric"] == "line" else ttnn.Topology.Ring


def _validate_quant(quant: Any, where: str) -> None:
    if not isinstance(quant, dict):
        raise SpecError(f"{where}: accuracy_mode.quant must be an object of layer -> settings")
    for layer, settings in quant.items():
        if layer == "ring_sdpa":
            allowed = SDPA_FIELDS
        elif layer in LINEAR_LAYERS:
            allowed = LINEAR_FIELDS
        else:
            raise SpecError(f"{where}: unknown quant layer {layer!r}; layers: {[*LINEAR_LAYERS, 'ring_sdpa']}")
        unknown = set(settings) - allowed
        if unknown:
            raise SpecError(f"{where}: unknown quant fields {sorted(unknown)} on {layer}; fields: {sorted(allowed)}")


def _validate_dbcache(dbcache: Any, where: str) -> None:
    if dbcache is None:
        return
    if not isinstance(dbcache, dict):
        raise SpecError(f"{where}: accuracy_mode.dbcache must be null or an object")
    if set(dbcache) & DBCACHE_EXPERTS and set(dbcache) != DBCACHE_EXPERTS:
        raise SpecError(f"{where}: accuracy_mode.dbcache needs both high_noise and low_noise, or neither")


def quant_config_from_dict(quant: dict[str, Any]):
    import ttnn

    from ...pipelines.wan.quant_config import LinearQuantConfig, QuantConfig, SDPAQuantConfig

    def convert(settings: dict[str, Any]) -> dict[str, Any]:
        out = {}
        for key, value in settings.items():
            if key.endswith("_dtype"):
                out[key] = None if value is None else getattr(ttnn, value)
            elif key == "math_fidelity":
                out[key] = getattr(ttnn.MathFidelity, value)
            else:
                out[key] = value
        return out

    kwargs = {layer: LinearQuantConfig(**convert(quant.get(layer, {}))) for layer in LINEAR_LAYERS}
    kwargs["ring_sdpa"] = SDPAQuantConfig(**convert(quant.get("ring_sdpa", {})))
    return QuantConfig(**kwargs)


def dbcache_from_dict(dbcache: dict[str, Any] | None):
    if dbcache is None:
        return None
    from ...pipelines.wan.dbcache import WanDBCacheConfig
    from ...utils.dbcache import DBCacheConfig

    def one(fields: dict[str, Any]) -> DBCacheConfig:
        fields = dict(fields)
        if fields.get("steps_computation_mask") is not None:
            fields["steps_computation_mask"] = tuple(fields["steps_computation_mask"])
        return DBCacheConfig(**fields)

    if set(dbcache) == DBCACHE_EXPERTS:
        return WanDBCacheConfig(high_noise=one(dbcache["high_noise"]), low_noise=one(dbcache["low_noise"]))
    return WanDBCacheConfig.coerce(one(dbcache))


def _plain(value: Any) -> Any:
    """Dataclasses and ttnn enums as JSON-friendly values, for result.json."""
    if is_dataclass(value):
        return {k: _plain(v) for k, v in asdict(value).items()}
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    return getattr(value, "name", str(value))


def _section_means(profiler, iterations: list[int]) -> dict[str, float]:
    names = {name for _, name in profiler.start_times if not _INDEXED_SECTION.search(name)}
    out = {}
    for name in sorted(names):
        values = [profiler.get_duration(name, i) for i in iterations if profiler.contains_step(name, i)]
        if values:
            out[name] = float(np.mean(values))
    return out


def _to_uint8_clip(frames: Any) -> np.ndarray:
    if hasattr(frames, "detach"):
        frames = frames.detach().cpu().numpy()
    return np.asarray(frames)


# ----------------------------------------------------------------------------- pipeline


@register("wan2.2", "pipeline")
class Wan22PipelineRunner(Runner):
    TT_ACCURACY_KEYS = frozenset({"quant", "dbcache"})
    INPUT_KEYS = frozenset(
        {
            "task",
            "prompt",
            "negative_prompt",
            "seeds",
            "width",
            "height",
            "num_frames",
            "num_inference_steps",
            "guidance_scale",
            "guidance_scale_2",
            "image",
        }
    )

    def validate(self) -> None:
        super().validate()
        where = self.spec.source or self.spec.id
        inputs = self.spec.input_spec
        for key in ("task", "prompt", "seeds", "width", "height", "num_frames", "num_inference_steps"):
            if key not in inputs:
                raise SpecError(f"{where}: input_spec needs {key!r}")
        if inputs["task"] not in CHECKPOINTS:
            raise SpecError(f"{where}: task must be one of {sorted(CHECKPOINTS)}")
        if (inputs["task"] == "i2v") != ("image" in inputs):
            raise SpecError(f"{where}: an i2v config needs an 'image', and only i2v takes one")
        if not isinstance(inputs["seeds"], list) or not inputs["seeds"]:
            raise SpecError(f"{where}: seeds must be a non-empty list")
        _validate_quant(self.spec.accuracy_mode.get("quant", {}), where)
        _validate_dbcache(self.spec.accuracy_mode.get("dbcache"), where)
        _preset(self.spec)

    def device_params(self) -> dict[str, Any]:
        return _device_params(_preset(self.spec))

    def _image(self):
        from PIL import Image

        inputs = self.spec.input_spec
        image = inputs["image"]
        if image == {"generator": "fractal"}:
            from ...tests.models.wan2_2.common import create_fractal_image

            return create_fractal_image(inputs["width"], inputs["height"])
        if isinstance(image, dict) and set(image) == {"file"}:
            return Image.open(resolve_path(image)).convert("RGB")
        raise SpecError(f"{self.spec.source}: image must be {{'generator': 'fractal'}} or {{'file': path}}")

    def build(self, mesh_device) -> None:
        from ...parallel.config import DiTParallelConfig, EncoderParallelConfig, VaeHWParallelConfig
        from ...pipelines.wan.pipeline_wan import WanPipeline, WanPipelineConfig
        from ...pipelines.wan.pipeline_wan_i2v import WanPipelineI2V
        from ...pipelines.wan.quant_config import set_quant_config

        preset = _preset(self.spec)
        inputs, mode = self.spec.input_spec, self.spec.accuracy_mode
        task = inputs["task"]
        shape = tuple(mesh_device.shape)
        sp_axis, tp_axis = preset["sp_axis"], preset["tp_axis"]
        h_factor, w_factor = shape[tp_axis], shape[sp_axis]
        kwargs: dict[str, Any] = dict(
            mesh_shape=mesh_device.shape,
            dit_parallel_config=DiTParallelConfig.from_tuples(
                cfg=(1, 0), sp=(w_factor, sp_axis), tp=(h_factor, tp_axis)
            ),
            vae_parallel_config=VaeHWParallelConfig.from_tuples(height=(h_factor, tp_axis), width=(w_factor, sp_axis)),
            encoder_parallel_config=EncoderParallelConfig.from_tuple((h_factor, tp_axis)),
            num_links=preset["num_links"],
            dynamic_load=preset["dynamic_load"],
            topology=_topology(preset),
            is_fsdp=preset["is_fsdp"],
            model_type=task,
            checkpoint_name=CHECKPOINTS[task],
            height=inputs["height"],
            width=inputs["width"],
            num_frames=inputs["num_frames"],
        )
        if "dbcache" in mode:
            kwargs["cache_config"] = dbcache_from_dict(mode["dbcache"])
        self.config = WanPipelineConfig.default(**kwargs)
        self.mesh_device = mesh_device
        self.traced = bool(preset.get("traced", False))
        pipeline_cls = WanPipelineI2V if task == "i2v" else WanPipeline
        self.pipeline = pipeline_cls(device=mesh_device, config=self.config)
        self.quant = None
        if "quant" in mode:
            self.quant = quant_config_from_dict(mode["quant"])
            set_quant_config(self.pipeline, self.quant)
        self.image = self._image() if task == "i2v" else None

    def run(self) -> Output:
        import torch

        import ttnn
        from models.perf.benchmarking_utils import BenchmarkProfiler

        from ...pipelines.events import profiler_event_callback

        inputs, timing = self.spec.input_spec, self.spec.output_spec.get("timing", {})
        prompt = resolve_text(inputs["prompt"])
        call = dict(
            prompts=[prompt],
            image_prompt=self.image,
            traced=self.traced,
            **{k: inputs[k] for k in ("guidance_scale", "guidance_scale_2") if k in inputs},
        )
        if "negative_prompt" in inputs:
            call["negative_prompts"] = [resolve_text(inputs["negative_prompt"])]

        for _ in range(timing.get("warmup_runs", 1 if self.traced else 0)):
            with torch.no_grad():
                self.pipeline(**call, num_inference_steps=2, seed=inputs["seeds"][0])  # compiles, captures traces
        ttnn.synchronize_device(self.mesh_device)
        if ttnn.using_distributed_env():
            ttnn.distributed_context_barrier()

        profiler = BenchmarkProfiler()
        clips, iterations = [], []
        for seed in inputs["seeds"]:
            for _ in range(timing.get("timed_runs", 1)):
                iteration = len(iterations)
                iterations.append(iteration)
                with profiler("run", iteration=iteration):
                    with torch.no_grad():
                        frames = self.pipeline(
                            **call,
                            num_inference_steps=inputs["num_inference_steps"],
                            on_event=profiler_event_callback(profiler, iteration),
                            seed=seed,
                            output_type="uint8",
                        )
                    ttnn.synchronize_device(self.mesh_device)
            clips.append(_to_uint8_clip(frames[0]))

        extra: dict[str, Any] = {"expected_shape": (inputs["num_frames"], inputs["height"], inputs["width"], 3)}
        if self.image is not None:
            from ...pipelines.wan.pipeline_wan_i2v import center_crop_to_aspect

            seed_image = center_crop_to_aspect(self.image, inputs["width"], inputs["height"])
            extra["seed_image"] = np.asarray(seed_image.resize((inputs["width"], inputs["height"])))
        return Output(
            kind="video",
            clips=clips,
            timings=_section_means(profiler, iterations),
            fps=16,
            prompt=prompt,
            seeds=list(inputs["seeds"]),
            extra=extra,
        )

    def resolved_accuracy_mode(self) -> dict[str, Any]:
        from ...pipelines.wan.quant_config import QuantConfig

        out: dict[str, Any] = {}
        if "name" in self.spec.accuracy_mode:
            out["name"] = self.spec.accuracy_mode["name"]
        config = getattr(self, "config", None)
        if config is None:
            return {**dict(self.spec.accuracy_mode), **out}
        out["quant"] = _plain(self.quant or QuantConfig.default())
        out["dbcache"] = _plain(config.cache_config)
        return out

    def close(self) -> None:
        pipeline = getattr(self, "pipeline", None)
        if pipeline is not None and hasattr(pipeline, "release_traces"):
            pipeline.release_traces()


# ----------------------------------------------------------------------------- transformer block

# Wan2.2 A14B transformer, as in tests/models/wan2_2/test_transformer_wan.py.
DIM = 5120
FFN_DIM = 13824
NUM_HEADS = 40
HEAD_DIM = DIM // NUM_HEADS
PATCH_SIZE = (1, 2, 2)
CROSS_ATTN_NORM = True
EPS = 1e-6


def _block_inputs(inputs: dict[str, Any]):
    """The test's random inputs, from the config's seed, identical on both sides."""
    import torch

    from ...utils.mochi import stack_cos_sin

    p_t, p_h, p_w = PATCH_SIZE
    n = (inputs["T"] // p_t) * (inputs["H"] // p_h) * (inputs["W"] // p_w)
    generator = torch.Generator().manual_seed(inputs.get("seed", 0))
    spatial = torch.randn((1, n, DIM), generator=generator)
    prompt = torch.randn((1, inputs["prompt_seq_len"], DIM), generator=generator)
    temb = torch.randn((1, 6, DIM), generator=generator)
    rope_cos = torch.randn(1, n, 1, HEAD_DIM // 2, generator=generator)
    rope_sin = torch.randn(1, n, 1, HEAD_DIM // 2, generator=generator)
    torch_rope_cos, torch_rope_sin = stack_cos_sin(rope_cos, rope_sin)
    return n, spatial, prompt, temb, torch_rope_cos, torch_rope_sin


def _torch_block(block_index: int):
    import torch
    from diffusers import WanTransformer3DModel as TorchWanTransformer3DModel
    from huggingface_hub import constants as hf_constants

    from ...utils.hf_local_mirror import ensure_cached

    ensure_cached(CHECKPOINTS["t2v"])
    parent = TorchWanTransformer3DModel.from_pretrained(
        CHECKPOINTS["t2v"],
        subfolder="transformer",
        torch_dtype=torch.float32,
        trust_remote_code=True,
        local_files_only=hf_constants.HF_HUB_OFFLINE,
    )
    block = parent.blocks[block_index]
    block.eval()
    return block


@register("wan2.2", "transformer_block")
class Wan22TransformerBlockRunner(Runner):
    TT_ACCURACY_KEYS = frozenset()
    TORCH_ACCURACY_KEYS = frozenset({"dtype"})
    INPUT_KEYS = frozenset({"T", "H", "W", "prompt_seq_len", "seed", "block"})
    SUPPORTS_TORCH = True

    def validate(self) -> None:
        super().validate()
        where = self.spec.source or self.spec.id
        for key in ("T", "H", "W", "prompt_seq_len"):
            if key not in self.spec.input_spec:
                raise SpecError(f"{where}: input_spec needs {key!r}")
        if self.spec.accuracy_mode.get("dtype", "fp32") not in ("fp32", "bf16"):
            raise SpecError(f"{where}: accuracy_mode.dtype must be 'fp32' or 'bf16'")
        if self.is_tt:
            _preset(self.spec)

    def device_params(self) -> dict[str, Any]:
        return _device_params(_preset(self.spec))

    def build(self, mesh_device) -> None:
        import torch

        self.mesh_device = mesh_device
        self.torch_block = _torch_block(self.spec.input_spec.get("block", 0))
        if not self.is_tt:
            dtype = {"fp32": torch.float32, "bf16": torch.bfloat16}[self.spec.accuracy_mode.get("dtype", "fp32")]
            self.torch_block = self.torch_block.to(dtype)
            return

        from ...models.transformers.wan2_2.transformer_wan import WanTransformerBlock
        from ...parallel.config import DiTParallelConfig, ParallelFactor
        from ...parallel.manager import CCLManager

        preset = _preset(self.spec)
        shape = tuple(mesh_device.shape)
        self.sp_axis, self.tp_axis = preset["sp_axis"], preset["tp_axis"]
        parallel_config = DiTParallelConfig(
            tensor_parallel=ParallelFactor(mesh_axis=self.tp_axis, factor=shape[self.tp_axis]),
            sequence_parallel=ParallelFactor(mesh_axis=self.sp_axis, factor=shape[self.sp_axis]),
            cfg_parallel=None,
        )
        ccl_manager = CCLManager(mesh_device=mesh_device, num_links=preset["num_links"], topology=_topology(preset))
        self.tt_block = WanTransformerBlock(
            dim=DIM,
            ffn_dim=FFN_DIM,
            num_heads=NUM_HEADS,
            cross_attention_norm=CROSS_ATTN_NORM,
            eps=EPS,
            mesh_device=mesh_device,
            ccl_manager=ccl_manager,
            parallel_config=parallel_config,
            is_fsdp=preset["is_fsdp"],
        )
        self.tt_block.load_torch_state_dict(self.torch_block.state_dict())
        del self.torch_block

    def run(self) -> Output:
        import torch

        n, spatial, prompt, temb, rope_cos, rope_sin = _block_inputs(self.spec.input_spec)
        if not self.is_tt:
            dtype = next(self.torch_block.parameters()).dtype
            start = time.perf_counter()
            with torch.no_grad():
                out = self.torch_block(
                    hidden_states=spatial.to(dtype),
                    encoder_hidden_states=prompt.to(dtype),
                    temb=temb.to(dtype),
                    rotary_emb=[rope_cos.to(dtype), rope_sin.to(dtype)],
                )
            return Output(kind="tensor", tensor=out.float(), timings={"run": time.perf_counter() - start})
        return self._run_tt(n, spatial, prompt, temb, rope_cos, rope_sin)

    def _run_tt(self, n, spatial, prompt, temb, torch_rope_cos, torch_rope_sin) -> Output:
        import ttnn

        from ...utils.mochi import get_rot_transformation_mat
        from ...utils.padding import pad_vision_seq_parallel
        from ...utils.tensor import bf16_tensor, bf16_tensor_2dshard, from_torch

        mesh, sp_axis, tp_axis = self.mesh_device, self.sp_axis, self.tp_axis
        sp_factor = tuple(mesh.shape)[sp_axis]
        rope_cos = pad_vision_seq_parallel(torch_rope_cos.permute(0, 2, 1, 3), num_devices=sp_factor)
        rope_sin = pad_vision_seq_parallel(torch_rope_sin.permute(0, 2, 1, 3), num_devices=sp_factor)
        spatial_padded = pad_vision_seq_parallel(spatial.unsqueeze(0), num_devices=sp_factor)
        tensors = dict(
            spatial_1BND=bf16_tensor_2dshard(spatial_padded, device=mesh, shard_mapping={sp_axis: 2, tp_axis: 3}),
            prompt_1BLP=bf16_tensor(prompt.unsqueeze(0), device=mesh),
            temb_1BTD=from_torch(temb.unsqueeze(0), device=mesh, dtype=ttnn.float32, mesh_axes=[..., tp_axis]),
            N=n,
            rope_cos=from_torch(rope_cos, device=mesh, dtype=ttnn.float32, mesh_axes=[..., sp_axis, None]),
            rope_sin=from_torch(rope_sin, device=mesh, dtype=ttnn.float32, mesh_axes=[..., sp_axis, None]),
            trans_mat=bf16_tensor(get_rot_transformation_mat(), device=mesh),
        )
        timing = self.spec.output_spec.get("timing", {})
        for _ in range(timing.get("warmup_runs", 1)):
            self.tt_block(**tensors)
        ttnn.synchronize_device(mesh)
        durations = []
        out = None
        for _ in range(max(1, timing.get("timed_runs", 1))):
            start = time.perf_counter()
            out = self.tt_block(**tensors)
            ttnn.synchronize_device(mesh)
            durations.append(time.perf_counter() - start)
        concat_dims = [None, None]
        concat_dims[sp_axis], concat_dims[tp_axis] = 2, 3
        out = ttnn.to_torch(
            out, mesh_composer=ttnn.ConcatMesh2dToTensor(mesh, dims=concat_dims, mesh_shape=tuple(mesh.shape))
        )
        out = out[:, :, :n, :].squeeze(0)
        return Output(kind="tensor", tensor=out.float(), timings={"run": float(np.mean(durations))})

    def resolved_accuracy_mode(self) -> dict[str, Any]:
        if self.is_tt:
            return dict(self.spec.accuracy_mode)
        return {"dtype": "fp32", **self.spec.accuracy_mode}
