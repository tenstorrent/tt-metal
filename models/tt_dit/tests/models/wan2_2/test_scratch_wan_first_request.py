# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Scratch: Wan 2.2 I2V on a 2x4 mesh at its Wormhole preset, untraced, configured for one size and
frame count, then asked for others. With WAN_SCRATCH_MAX_TOKENS the pipeline is built with
`max_tokens` covering the cases run and takes the others itself; without it the test lets them
through as before: the size and frame count lookups compute the padded length per call, the per-size
VAE encoder and decoder fall back to the configured one, and the valid-row buffer of a new padded
length is allocated when first asked for. Each expert is cut to its first WAN_SCRATCH_LAYERS layers
(default 4), cached under its own subfolder. Each case runs twice, and the test prints per run the
wall time, the program-cache entries and kernel binaries it added, and the DRAM per chip before and
after. Run with an empty TT_METAL_CACHE so the kernels can be counted, and with
SCRATCH_LOG_CACHE_MISS=1 SCRATCH_MISS_SIGNAL=1 for a Python stack at every miss."""

import contextlib
import faulthandler
import math
import os
import re
import signal
import sys
import time
from pathlib import Path

import pytest
import torch

import ttnn
from models.tt_dit.layers.module import Module

if os.environ.get("SCRATCH_MISS_SIGNAL"):
    faulthandler.register(signal.SIGUSR1, file=sys.stderr, all_threads=False)

from ....models.transformers.wan2_2 import transformer_wan
from ....pipelines.wan import pipeline_wan, pipeline_wan_i2v
from ....pipelines.wan.pipeline_wan import WanPipelineConfig
from ....pipelines.wan.pipeline_wan_i2v import ImagePrompt, WanPipelineI2V
from ....utils import tensor
from ....utils.test import line_params_req_exact_devices, ring_params_8k_req_exact_devices
from .common import DEMO_PROMPT, demo_image

# (width, height, frames); the first is the configured one.
CASES = [(832, 480, 81), (480, 832, 81), (960, 544, 81), (832, 480, 49), (624, 624, 33), (1280, 720, 81)]


def _kernels(root: Path) -> int:
    return sum(1 for _ in root.glob("*/kernels/*/*"))


def _dram_mb(device: ttnn.MeshDevice) -> float:
    view = ttnn.get_memory_view(device, ttnn.BufferType.DRAM)
    return view.total_bytes_allocated_per_bank * view.num_banks / 1e6


_BYTES = {
    ttnn.bfloat16: 2,
    ttnn.float32: 4,
    ttnn.uint32: 4,
    ttnn.int32: 4,
    ttnn.bfloat8_b: 1.0625,
    ttnn.bfloat4_b: 0.5625,
}


def _tensor_mb(t: ttnn.Tensor) -> float:
    """The DRAM one chip holds for a device tensor, in MB."""
    if t.storage_type() != ttnn.StorageType.DEVICE or not t.is_allocated():
        return 0.0
    shard = ttnn.get_device_tensors(t)[0]
    return math.prod(shard.padded_shape) * _BYTES.get(t.dtype, 2) / 1e6


def _account(obj: object, path: str, out: dict[str, float], seen: set[int], depth: int = 0) -> None:
    """Adds the device tensors reachable from ``obj`` to ``out``, by the top two path components.
    Modules count only when loaded, as one entry each."""
    if id(obj) in seen or depth > 8:
        return
    seen.add(id(obj))
    key = ".".join(path.split(".")[:2])
    if isinstance(obj, ttnn.Tensor):
        out[key] = out.get(key, 0.0) + _tensor_mb(obj)
    elif isinstance(obj, Module):
        if obj.is_loaded():
            mb = sum(_tensor_mb(p.data) for m in [obj, *_submodules(obj)] for _, p in m.named_parameters())
            out[f"module {path}"] = out.get(f"module {path}", 0.0) + mb
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _account(v, f"{path}[{k}]" if depth else str(k), out, seen, depth + 1)
    elif isinstance(obj, (list, tuple, set)):
        for v in obj:
            _account(v, path, out, seen, depth + 1)
    elif hasattr(obj, "__dict__") and type(obj).__module__.startswith(("models.", "ttnn")):
        for k, v in vars(obj).items():
            _account(v, f"{path}.{k}" if path else k, out, seen, depth + 1)


def _submodules(m: Module) -> list[Module]:
    out = []
    for _, c in m.named_children():
        out += [c, *_submodules(c)]
    return out


class _Fallback(dict):
    """A per-size dict that answers an unknown size with the configured size's value."""

    def __missing__(self, key: object) -> object:
        return next(iter(self.values()))


_MESH = tuple(int(n) for n in os.environ.get("WAN_SCRATCH_MESH", "2x4").split("x"))


@pytest.mark.timeout(10000)
@pytest.mark.parametrize(
    ("mesh_device", "device_params"),
    [
        (
            _MESH,
            # The Blackhole 4x8 preset runs a Ring.
            {
                **(ring_params_8k_req_exact_devices if _MESH == (4, 8) else line_params_req_exact_devices),
                "trace_region_size": 256 * 1024 * 1024,
            },
        )
    ],
    indirect=True,
)
def test_wan_first_request(*, mesh_device: ttnn.MeshDevice, monkeypatch: pytest.MonkeyPatch) -> None:
    kernel_root = Path(os.environ["TT_METAL_CACHE"])
    layers = int(os.environ.get("WAN_SCRATCH_LAYERS", "4"))
    # A comma list gives the cases their step counts in turn.
    step_list = [int(n) for n in os.environ.get("WAN_SCRATCH_STEPS", "2").split(",")]

    model_cls = transformer_wan.WanTransformer3DModel
    monkeypatch.setattr(transformer_wan, "WanTransformer3DModel", lambda **kw: model_cls(num_layers=layers, **kw))
    state_dict = transformer_wan.WanCheckpoint.state_dict

    def first_layers(self: transformer_wan.WanCheckpoint) -> dict[str, torch.Tensor]:
        keep = lambda k: (m := re.match(r"blocks\.(\d+)\.", k)) is None or int(m.group(1)) < layers
        return {k: v for k, v in state_dict(self).items() if keep(k)}

    monkeypatch.setattr(transformer_wan.WanCheckpoint, "state_dict", first_layers)
    spec = WanPipelineI2V._transformer_spec

    def own_subfolder(self: WanPipelineI2V, idx: int) -> dict:
        s = spec(self, idx)
        return {**s, "subfolder": f"{s['subfolder']}_scratch_layers{layers}"}

    monkeypatch.setattr(WanPipelineI2V, "_transformer_spec", own_subfolder)
    # The image encoder runs out of DRAM on a Wormhole 2x4 when it encodes all frames at once, as at
    # the stack tip; chunked like the Blackhole 2x2's, it fits.
    # Unset, the pipeline keeps its shipped chunk sizes.
    if os.environ.get("WAN_SCRATCH_ENCODER_CHUNK") == "full":
        # All frames at once, as on meshes without a chunk size (Blackhole 2x4).
        monkeypatch.delitem(pipeline_wan_i2v._ENCODER_T_CHUNK_BY_MESH, tuple(mesh_device.shape), raising=False)
    elif os.environ.get("WAN_SCRATCH_ENCODER_CHUNK"):
        chunk = int(os.environ["WAN_SCRATCH_ENCODER_CHUNK"])
        monkeypatch.setitem(pipeline_wan_i2v._ENCODER_T_CHUNK_BY_MESH, tuple(mesh_device.shape), chunk)

    if os.environ.get("WAN_SCRATCH_BH_PRESET"):
        # The Blackhole preset of this mesh on a Wormhole mesh: its parallel split, links, FSDP and buckets.
        monkeypatch.setitem(
            pipeline_wan._PRESETS_WH, tuple(mesh_device.shape), pipeline_wan._PRESETS_BH[tuple(mesh_device.shape)]
        )
    width0, height0, frames0 = CASES[0]
    cases = CASES[: int(os.environ.get("WAN_SCRATCH_NUM_CASES", len(CASES)))]
    if os.environ.get("WAN_SCRATCH_CASES"):
        # An explicit list, as WxHxF separated by commas.
        cases = [tuple(int(n) for n in c.split("x")) for c in os.environ["WAN_SCRATCH_CASES"].split(",")]
    max_tokens = None
    if os.environ.get("WAN_SCRATCH_MAX_TOKENS"):
        max_tokens = max(((f - 1) // 4 + 1) * (h // 16) * (w // 16) for w, h, f in cases)
        print(f"WAN max tokens {max_tokens}", flush=True)
    t0 = time.perf_counter()
    config = WanPipelineConfig.default(
        mesh_shape=mesh_device.shape,
        model_type="i2v",
        checkpoint_name="Wan-AI/Wan2.2-I2V-A14B-Diffusers",
        resolutions=[(width0, height0)],
        num_frames=frames0,
        max_tokens=max_tokens,
        # WAN_SCRATCH_VAE_CHUNK: another mesh's VAE frame chunk, to show its programs here.
        **(
            {"vae_t_chunk_size": int(os.environ["WAN_SCRATCH_VAE_CHUNK"])}
            if os.environ.get("WAN_SCRATCH_VAE_CHUNK")
            else {}
        ),
    )
    if os.environ.get("WAN_SCRATCH_ROW_CAPACITY") and max_tokens is None:
        # The transformer's row capacity: the largest padded length of the cases run, per SP device.
        sp = config.dit_parallel_config.sequence_parallel.factor
        tokens = max(((f - 1) // 4 + 1) * (h // 16) * (w // 16) for w, h, f in cases)
        row_capacity = -(-tokens // (32 * sp)) * 32
        print(f"WAN row capacity {row_capacity} per device, {row_capacity * sp} tokens", flush=True)
        build = transformer_wan.WanCheckpoint.build
        monkeypatch.setattr(
            transformer_wan.WanCheckpoint,
            "build",
            lambda self, **kw: build(self, **kw, row_capacity=row_capacity),
        )
    pipe = WanPipelineI2V(device=mesh_device, config=config, run_warmup=False)
    if os.environ.get("WAN_SCRATCH_WARMUP"):
        pipe._warmup()

    class _Lengths(dict):
        """Every size is supported, at the padded length of the call's frame count."""

        def __contains__(self, key: object) -> bool:
            return True

        def __getitem__(self, key: tuple[int, int]) -> int:
            return pipe._padded_sequence_length(*key)

    class _ValidRows(dict):
        def __missing__(self, n: int) -> ttnn.Tensor:
            sp_axis = pipe.parallel_config.sequence_parallel.mesh_axis
            self[n] = tensor.from_torch(
                torch.zeros([1, 1, n, 1]), device=pipe.mesh_device, mesh_axes=[None, None, sp_axis, None]
            )
            return self[n]

    if max_tokens is None:
        pipe._padded_sequence_lengths = _Lengths()
        pipe._valid_rows = _ValidRows(pipe._valid_rows)
        pipe._vaes = _Fallback(pipe._vaes)
        pipe._vae_encoders = _Fallback(pipe._vae_encoders)

    def entries() -> int:
        return mesh_device.num_program_cache_entries()

    print(
        f"WAN loaded in {time.perf_counter() - t0:.0f} s, entries {entries()}, "
        f"kernels {_kernels(kernel_root)}, DRAM/chip {_dram_mb(mesh_device):.0f} MB",
        flush=True,
    )
    image = demo_image()
    if os.environ.get("WAN_SCRATCH_ACCOUNT"):
        # The tensors the pipeline holds after the warm-up, to compare with those after each first run.
        held: dict[str, float] = {}
        _account(vars(pipe), "", held, set())
        for name, mb in sorted(held.items(), key=lambda kv: -kv[1]):
            print(f"WAN_HELD warmup {mb:9.3f} MB {name}", flush=True)
    transient = bool(os.environ.get("WAN_SCRATCH_TRANSIENT"))
    for case_idx, (w, h, frames) in enumerate(cases):
        steps = step_list[case_idx % len(step_list)]
        if max_tokens is None:
            pipe._num_frames = frames
        length = pipe._padded_sequence_length(w, h)
        # WAN_SCRATCH_TRANSIENT: each padded length's buffers are released after its two runs, so
        # that every case fits in DRAM and shows all its programs. It frees the DiT CCL pairs first
        # allocated for the case and the pipeline's and DBCache's per-length buffers.
        scope = pipe.dit_ccl_manager.transient_ping_pong_buffers() if transient else contextlib.nullcontext()
        with scope:
            run_case(pipe, image, w, h, frames, steps, kernel_root, entries)
            # WAN_SCRATCH_TRACED: the configured case once more, traced, for the eager-traced gap.
            if os.environ.get("WAN_SCRATCH_TRACED") and (w, h, frames) == cases[0]:
                run_case(pipe, image, w, h, frames, steps, kernel_root, entries, traced=True)
        if transient:
            for ts in pipe.transformer_states:
                ts.cache_runners.pop(length, None)
            for buffers in (pipe._latent_buffers, pipe._condition_buffers, pipe._rope_slots, pipe._valid_rows):
                buffers.pop(length, None)
            print(f"WAN released length {length}: DRAM/chip {_dram_mb(mesh_device):.0f} MB", flush=True)
    if os.environ.get("WAN_SCRATCH_TRACED_LAST"):
        # The configured case traced once more after the new sizes: it must still need nothing new.
        w, h, frames = cases[0]
        run_case(pipe, image, w, h, frames, step_list[0], kernel_root, entries, traced=True)


def run_case(pipe, image, w, h, frames, steps, kernel_root, entries, traced=False) -> None:
    mesh_device = pipe.mesh_device
    for run in ("traced first", "traced repeat") if traced else ("first", "repeat"):
        print(f"WAN_STEP begin {w}x{h}x{frames} {run} at {time.time():.3f}", file=sys.stderr, flush=True)
        e0, k0, d0 = entries(), _kernels(kernel_root), _dram_mb(mesh_device)
        t = time.perf_counter()
        video = pipe(
            prompts=[DEMO_PROMPT],
            image_prompt=[ImagePrompt(image=image.resize((w, h)), frame_pos=0)],
            num_inference_steps=steps,
            guidance_scale=3.5,
            guidance_scale_2=3.5,
            boundary_ratio=0.9,
            seed=0,
            **({"cache_config": None} if os.environ.get("WAN_SCRATCH_NO_DBCACHE") else {}),
            traced=traced,
            width=w,
            height=h,
            **({"num_frames": frames} if pipe._max_tokens is not None and not traced else {}),
        )
        ttnn.synchronize_device(mesh_device)
        dt = time.perf_counter() - t
        print(f"WAN_STEP end {w}x{h}x{frames} {run} at {time.time():.3f}", file=sys.stderr, flush=True)
        print(
            f"WAN {w}x{h}x{frames} {run} ({steps} steps): {dt:.2f} s, {entries() - e0} entries, "
            f"{_kernels(kernel_root) - k0} kernels, DRAM/chip {d0:.0f} -> {_dram_mb(mesh_device):.0f} MB "
            f"({round((_dram_mb(mesh_device) - d0) * 1e6):+d} bytes)",
            flush=True,
        )
        cached = [s["cached_steps"] for s in pipe.cache_summary()]
        print(f"WAN_DBCACHE {w}x{h}x{frames} {run}: cached steps per expert and branch {cached}", flush=True)
        if run == "first" and os.environ.get("WAN_SCRATCH_OUT"):
            # The first, middle and last frames side by side, to check the video.
            import numpy as np
            from PIL import Image

            v = np.asarray(video)
            v = v.reshape(-1, *v.shape[-3:])
            strip = np.concatenate([v[0], v[len(v) // 2], v[-1]], axis=1).astype(np.uint8)
            Image.fromarray(strip).save(Path(os.environ["WAN_SCRATCH_OUT"]) / f"wan_{w}x{h}x{frames}_{len(v)}f.png")
        if run == "first" and os.environ.get("WAN_SCRATCH_ACCOUNT"):
            held: dict[str, float] = {}
            _account(vars(pipe), "", held, set())
            for name, mb in sorted(held.items(), key=lambda kv: -kv[1]):
                print(f"WAN_HELD {w}x{h}x{frames} {mb:9.3f} MB {name}", flush=True)
            print(f"WAN_HELD {w}x{h}x{frames} {sum(held.values()):9.1f} MB total", flush=True)
