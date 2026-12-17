# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Wan2.2 runners: the full pipeline (t2v, i2v) and the transformer block.

The pipeline runner builds what `tests/models/wan2_2/test_performance_wan.py` builds; the block runner
runs `test_transformer_wan.py::test_wan_transformer_block` through the code they share
(models/transformers/wan2_2/block_io.py), with the torch block as its torch side. Model code is imported inside `build`, so importing this module stays cheap.

accuracy_mode keys (tt side):
- `quant`: per-layer precision, `QuantConfig` spelled out. Keys are the layers
  (self_attn_qkv, self_attn_out, cross_attn_q, cross_attn_kv, cross_attn_out, ffn_ff1, ffn_ff2) with
  weight_dtype, activation_dtype, math_fidelity, fp32_dest_acc, and ring_sdpa with input_dtype,
  math_fidelity, fp32_dest_acc. Dtypes are ttnn names ("bfloat16", "bfloat8_b"); fidelities are
  MathFidelity names ("LoFi", "HiFi2"). A layer left out keeps the default (bf16, HiFi2).
  ffn_ff1 also takes output_dtype, the dtype of the ff1 -> ff2 intermediate (e.g. "bfloat8_b").
- `dbcache`: `null` for no step caching, a `DBCacheConfig` dict for both experts, or
  `{"high_noise": {...}, "low_noise": {...}}`. Left out, the pipeline default applies, which caches
  i2v and not t2v, so configs should always state it.
- `kernels`: speed settings that keep the math (up to op order). `ring_sdpa_chunks`: `[q, k]`, the ring
  SDPA chunk sizes (default from WanAttention.sdpa_chunk_size_map); `fused_all_gather_matmul`: gather the
  QKV/Q, attention-out and ff1 inputs inside the fused all-gather-matmul (default true; applies on a
  Linear topology at TP=2 only). Left out, the model's defaults apply.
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
from ..spec import SpecError, resolve_json, resolve_path, resolve_text

TASKS = ("t2v", "i2v")  # WanPipeline and WanPipelineI2V; each picks its own checkpoint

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
FF1_FIELDS = LINEAR_FIELDS | {"output_dtype"}  # output_dtype: the ff1 -> ff2 intermediate
SDPA_FIELDS = frozenset({"input_dtype", "math_fidelity", "fp32_dest_acc"})
DBCACHE_EXPERTS = frozenset({"high_noise", "low_noise"})
KERNEL_FIELDS = frozenset({"ring_sdpa_chunks", "fused_all_gather_matmul"})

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
        elif layer == "ffn_ff1":
            allowed = FF1_FIELDS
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


def _validate_kernels(kernels: Any, where: str) -> None:
    if not isinstance(kernels, dict):
        raise SpecError(f"{where}: accuracy_mode.kernels must be an object")
    unknown = set(kernels) - KERNEL_FIELDS
    if unknown:
        raise SpecError(f"{where}: unknown kernels fields {sorted(unknown)}; fields: {sorted(KERNEL_FIELDS)}")
    chunks = kernels.get("ring_sdpa_chunks")
    if chunks is not None and not (
        isinstance(chunks, list)
        and len(chunks) == 2
        and all(isinstance(c, int) and c > 0 and c % 32 == 0 for c in chunks)
    ):
        raise SpecError(f"{where}: kernels.ring_sdpa_chunks must be [q, k], positive multiples of 32")
    if not isinstance(kernels.get("fused_all_gather_matmul", True), bool):
        raise SpecError(f"{where}: kernels.fused_all_gather_matmul must be true or false")


def apply_kernels(pipeline, kernels: dict[str, Any]) -> None:
    """Set the kernel options on every transformer block. They are module attributes read at forward
    time, so they survive weight eviction and need applying once."""
    for state in pipeline.transformer_states:
        for block in state.model.blocks:
            if "fused_all_gather_matmul" in kernels:
                block.set_fused_all_gather_on_linear(kernels["fused_all_gather_matmul"])
            if "ring_sdpa_chunks" in kernels:
                block.attn1.set_ring_sdpa_chunk_size(*kernels["ring_sdpa_chunks"])


def resolved_kernels(pipeline) -> dict[str, Any]:
    block = pipeline.transformer_states[0].model.blocks[0]
    return {
        "ring_sdpa_chunks": list(block.attn1.ring_sdpa_chunk_size),
        "fused_all_gather_matmul": bool(block.fuse_ff1_all_gather_on_linear),
    }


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


def _prompt_entries(inputs: dict[str, Any]) -> list[dict[str, Any]]:
    """A multi-prompt config's prompts: `{"text", "id"?, "vbench"?, "text_targets"?}` entries, inline or
    from a JSON file. `text_targets` lists the words the prompt asks to see written (`text_fidelity`)."""
    return resolve_json(inputs["prompts"])


def _to_uint8_clip(frames: Any) -> np.ndarray:
    if hasattr(frames, "detach"):
        frames = frames.detach().cpu().numpy()
    return np.asarray(frames)


# ----------------------------------------------------------------------------- pipeline


@register("wan2.2", "pipeline")
class Wan22PipelineRunner(Runner):
    TT_ACCURACY_KEYS = frozenset({"quant", "dbcache", "kernels"})
    INPUT_KEYS = frozenset(
        {
            "task",
            "prompt",
            "prompts",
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
        for key in ("task", "seeds", "width", "height", "num_frames", "num_inference_steps"):
            if key not in inputs:
                raise SpecError(f"{where}: input_spec needs {key!r}")
        if ("prompt" in inputs) == ("prompts" in inputs):
            raise SpecError(f"{where}: input_spec needs either 'prompt' or 'prompts'")
        if "prompts" in inputs:
            prompts = _prompt_entries(inputs)
            if not prompts or not all(isinstance(p, dict) and isinstance(p.get("text"), str) for p in prompts):
                raise SpecError(f"{where}: prompts must be a non-empty list of {{'text': ..., 'vbench'?: ...}}")
            for p in prompts:
                targets = p.get("text_targets")
                if targets is not None and not (
                    isinstance(targets, list) and targets and all(isinstance(t, str) and t.strip() for t in targets)
                ):
                    raise SpecError(f"{where}: text_targets must be a non-empty list of non-empty strings")
        if inputs["task"] not in TASKS:
            raise SpecError(f"{where}: task must be one of {list(TASKS)}")
        if (inputs["task"] == "i2v") != ("image" in inputs):
            raise SpecError(f"{where}: an i2v config needs an 'image', and only i2v takes one")
        if not isinstance(inputs["seeds"], list) or not inputs["seeds"]:
            raise SpecError(f"{where}: seeds must be a non-empty list")
        _validate_quant(self.spec.accuracy_mode.get("quant", {}), where)
        _validate_dbcache(self.spec.accuracy_mode.get("dbcache"), where)
        _validate_kernels(self.spec.accuracy_mode.get("kernels", {}), where)
        _preset(self.spec)

    def device_params(self) -> dict[str, Any]:
        return _device_params(_preset(self.spec))

    def _image(self):
        from PIL import Image

        inputs = self.spec.input_spec
        image = inputs["image"]
        if image == {"generator": "fractal"}:
            from ...utils.fractal import create_fractal_image

            return create_fractal_image(inputs["width"], inputs["height"])
        if isinstance(image, dict) and set(image) == {"file"}:
            return Image.open(resolve_path(image)).convert("RGB")
        raise SpecError(f"{self.spec.source}: image must be {{'generator': 'fractal'}} or {{'file': path}}")

    def build(self, mesh_device) -> None:
        from ...pipelines.wan.pipeline_wan import WanPipeline, parallel_overrides
        from ...pipelines.wan.pipeline_wan_i2v import WanPipelineI2V
        from ...pipelines.wan.quant_config import set_quant_config

        preset = _preset(self.spec)
        inputs, mode = self.spec.input_spec, self.spec.accuracy_mode
        overrides: dict[str, Any] = {
            **parallel_overrides(mesh_device.shape, sp_axis=preset["sp_axis"], tp_axis=preset["tp_axis"]),
            "num_links": preset["num_links"],
            "dynamic_load": preset["dynamic_load"],
            "topology": _topology(preset),
            "is_fsdp": preset["is_fsdp"],
        }
        if "dbcache" in mode:
            overrides["cache_config"] = dbcache_from_dict(mode["dbcache"])
        pipeline_cls = WanPipelineI2V if inputs["task"] == "i2v" else WanPipeline
        # default_config + the constructor, as create_pipeline does, keeping the config for result.json.
        self.config = pipeline_cls.default_config(
            mesh_device=mesh_device,
            height=inputs["height"],
            width=inputs["width"],
            num_frames=inputs["num_frames"],
            config_overrides=overrides,
        )
        self.pipeline = pipeline_cls(device=mesh_device, config=self.config)
        self.mesh_device = mesh_device
        self.traced = bool(preset.get("traced", False))
        self.quant = None
        if "quant" in mode:
            self.quant = quant_config_from_dict(mode["quant"])
            set_quant_config(self.pipeline, self.quant)
        if "kernels" in mode:
            apply_kernels(self.pipeline, mode["kernels"])
        self.image = self._image() if inputs["task"] == "i2v" else None

    def run(self) -> Output:
        import torch

        import ttnn
        from models.perf.benchmarking_utils import BenchmarkProfiler

        from ...pipelines.events import profiler_event_callback

        inputs, timing = self.spec.input_spec, self.spec.output_spec.get("timing", {})
        if "prompts" in inputs:
            entries = _prompt_entries(inputs)
        else:
            entries = [{"text": resolve_text(inputs["prompt"])}]
        call = dict(
            image_prompt=self.image,
            traced=self.traced,
            **{k: inputs[k] for k in ("guidance_scale", "guidance_scale_2") if k in inputs},
        )
        if "negative_prompt" in inputs:
            call["negative_prompts"] = [resolve_text(inputs["negative_prompt"])]

        for _ in range(timing.get("warmup_runs", 1 if self.traced else 0)):
            with torch.no_grad():
                self.pipeline(  # compiles, captures traces
                    **call, prompts=[entries[0]["text"]], num_inference_steps=2, seed=inputs["seeds"][0]
                )
        ttnn.synchronize_device(self.mesh_device)
        if ttnn.using_distributed_env():
            ttnn.distributed_context_barrier()

        profiler = BenchmarkProfiler()
        # Prompt-major: each prompt with every seed.
        clips, iterations, clip_entries = [], [], []
        for entry in entries:
            for seed in inputs["seeds"]:
                for _ in range(timing.get("timed_runs", 1)):
                    iteration = len(iterations)
                    iterations.append(iteration)
                    with profiler("run", iteration=iteration):
                        with torch.no_grad():
                            frames = self.pipeline(
                                **call,
                                prompts=[entry["text"]],
                                num_inference_steps=inputs["num_inference_steps"],
                                on_event=profiler_event_callback(profiler, iteration),
                                seed=seed,
                                output_type="uint8",
                            )
                        ttnn.synchronize_device(self.mesh_device)
                clips.append(_to_uint8_clip(frames[0]))
                clip_entries.append(entry)

        extra: dict[str, Any] = {"expected_shape": (inputs["num_frames"], inputs["height"], inputs["width"], 3)}
        if self.image is not None:
            extra["seed_image"] = self.image  # sanity.first_frame_pcc crops and resizes it as the pipeline does
        return Output(
            kind="video",
            clips=clips,
            timings=_section_means(profiler, iterations),
            fps=16,
            prompt=entries[0]["text"] if len(entries) == 1 else None,
            seeds=list(inputs["seeds"]),
            prompts=[e["text"] for e in clip_entries] if "prompts" in inputs else [],
            vbench_info=[e.get("vbench") for e in clip_entries] if "prompts" in inputs else [],
            text_targets=[e.get("text_targets") for e in clip_entries] if "prompts" in inputs else [],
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
        out["kernels"] = resolved_kernels(self.pipeline)
        return out

    def close(self) -> None:
        pipeline = getattr(self, "pipeline", None)
        if pipeline is not None and hasattr(pipeline, "release_traces"):
            pipeline.release_traces()


# ----------------------------------------------------------------------------- transformer block


def _block_layout(spec):
    from ...models.transformers.wan2_2.block_io import layout_for_machine

    try:
        return layout_for_machine(spec.machine_spec["name"])
    except KeyError as e:
        raise SpecError(f"{spec.source or spec.id}: {e.args[0]}") from None


@register("wan2.2", "transformer_block")
class Wan22TransformerBlockRunner(Runner):
    """`test_wan_transformer_block`, through models/transformers/wan2_2/block_io.py: the same mesh layout per
    machine, inputs, device upload and torch reference. The torch side reads and writes the reference in
    the golden cache, TT_DIT_TEST_GOLDEN_CACHE_DIR or else ~/.cache/tt_dit/golden, which the test shares
    when that variable is set."""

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
            _block_layout(self.spec)

    def device_params(self) -> dict[str, Any]:
        return _block_layout(self.spec).device_params()

    def build(self, mesh_device) -> None:
        import torch

        from ...models.transformers.wan2_2.block_io import load_torch_transformer, random_block_inputs

        inputs = self.spec.input_spec
        self.mesh_device = mesh_device
        parent, self.commit_hash = load_torch_transformer()
        self.config = parent.config
        self.inputs = random_block_inputs(
            self.config,
            T=inputs["T"],
            H=inputs["H"],
            W=inputs["W"],
            prompt_seq_len=inputs["prompt_seq_len"],
            seed=inputs.get("seed", 0),
        )
        torch_block = parent.blocks[inputs.get("block", 0)].eval()
        del parent
        if not self.is_tt:
            dtype = {"fp32": torch.float32, "bf16": torch.bfloat16}[self.spec.accuracy_mode.get("dtype", "fp32")]
            self.torch_block = torch_block.to(dtype)
            return

        from ...models.transformers.wan2_2.block_io import block_kwargs
        from ...models.transformers.wan2_2.transformer_wan import WanTransformerBlock
        from ...parallel.config import DiTParallelConfig, ParallelFactor
        from ...parallel.manager import CCLManager

        self.layout = _block_layout(self.spec)
        shape = tuple(mesh_device.shape)
        sp_axis, tp_axis = self.layout.sp_axis, self.layout.tp_axis
        parallel_config = DiTParallelConfig(
            tensor_parallel=ParallelFactor(mesh_axis=tp_axis, factor=shape[tp_axis]),
            sequence_parallel=ParallelFactor(mesh_axis=sp_axis, factor=shape[sp_axis]),
            cfg_parallel=None,
        )
        ccl_manager = CCLManager(
            mesh_device=mesh_device, num_links=self.layout.num_links, topology=self.layout.topology
        )
        self.tt_block = WanTransformerBlock(
            **block_kwargs(self.config),
            mesh_device=mesh_device,
            ccl_manager=ccl_manager,
            parallel_config=parallel_config,
            is_fsdp=self.layout.is_fsdp,
        )
        self.tt_block.load_torch_state_dict(torch_block.state_dict())

    def run(self) -> Output:
        if not self.is_tt:
            return self._run_torch()
        return self._run_tt()

    def _run_torch(self) -> Output:
        from ...models.transformers.wan2_2.block_io import torch_block_reference
        from ...utils.golden import DEFAULT_HARNESS_GOLDEN_DIR

        start = time.perf_counter()
        out = torch_block_reference(
            self.torch_block, self.inputs, commit_hash=self.commit_hash, golden_dir=DEFAULT_HARNESS_GOLDEN_DIR
        )
        # From the golden cache this times a file read, not the block; a cpu reference reports no speedup anyway.
        return Output(kind="tensor", tensor=out.float(), timings={"run": time.perf_counter() - start})

    def _run_tt(self) -> Output:
        import ttnn

        from ...models.transformers.wan2_2.block_io import block_inputs_to_device, gather_block_output

        mesh, sp_axis, tp_axis = self.mesh_device, self.layout.sp_axis, self.layout.tp_axis
        tensors = block_inputs_to_device(self.inputs, mesh, sp_axis=sp_axis, tp_axis=tp_axis)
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
        out = gather_block_output(out, mesh, sp_axis=sp_axis, tp_axis=tp_axis, n=self.inputs.n).squeeze(0)
        return Output(kind="tensor", tensor=out.float(), timings={"run": float(np.mean(durations))})

    def resolved_accuracy_mode(self) -> dict[str, Any]:
        if self.is_tt:
            return dict(self.spec.accuracy_mode)
        return {"dtype": "fp32", **self.spec.accuracy_mode}
