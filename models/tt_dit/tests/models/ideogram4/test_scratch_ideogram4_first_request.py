# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Scratch: Ideogram 4 on a 2x4 mesh (its SP4 x TP2 preset), or with IDEOGRAM_SCRATCH_MESH=2x2 on a
2x2 one (SP2 x TP2), untraced and without a warm-up. The transformers are cut to their first
IDEOGRAM_SCRATCH_LAYERS layers (default 4) so that they fit, dropping the later layers' weights at
load. The first case compiles everything at 1024x1024, then each case runs twice, and the test
prints per run the wall time, the program-cache entries and kernel binaries it added, and the DRAM
per chip before and after. Run with an empty TT_METAL_CACHE so the kernels can be counted, and with
SCRATCH_LOG_CACHE_MISS=1 SCRATCH_MISS_SIGNAL=1 for a Python stack at every miss."""

import faulthandler
import os
import re
import signal
import sys
import time
from pathlib import Path

import pytest
import torch

import ttnn

if os.environ.get("SCRATCH_MISS_SIGNAL"):
    faulthandler.register(signal.SIGUSR1, file=sys.stderr, all_threads=False)

from ....pipelines.ideogram4 import pipeline_ideogram4
from ....pipelines.ideogram4.pipeline_ideogram4 import Ideogram4Pipeline
from ....utils import tensor
from ....utils.test import line_params, ring_params

PROMPT = "A red apple on a wooden table, with the word 'FRESH' painted on a small sign."
CASES = [(1024, 1024), (1152, 864), (720, 1280), (1344, 768), (896, 1152)]
STEPS_PRESET = os.environ.get("IDEOGRAM_SCRATCH_PRESET", "V4_TURBO_12")


def _kernels(root: Path) -> int:
    return sum(1 for _ in root.glob("*/kernels/*/*"))


def _dram_mb(device: ttnn.MeshDevice) -> float:
    view = ttnn.get_memory_view(device, ttnn.BufferType.DRAM)
    return view.total_bytes_allocated_per_bank * view.num_banks / 1e6


_MESH = tuple(int(n) for n in os.environ.get("IDEOGRAM_SCRATCH_MESH", "2x4").split("x"))


@pytest.mark.timeout(7000)
@pytest.mark.parametrize(
    ("mesh_device", "device_params"),
    [
        (
            _MESH,
            # The BH Galaxy preset runs a Ring, as test_pipeline_class_ideogram4 opens it.
            {
                **(ring_params if _MESH == (4, 8) else line_params),
                "l1_small_size": 32768,
                "trace_region_size": 60000000,
            },
        )
    ],
    indirect=True,
)
def test_ideogram4_first_request(*, mesh_device: ttnn.MeshDevice, monkeypatch: pytest.MonkeyPatch) -> None:
    kernel_root = Path(os.environ["TT_METAL_CACHE"])
    layers = int(os.environ.get("IDEOGRAM_SCRATCH_LAYERS", "4"))
    config_cls = pipeline_ideogram4.modeling_ideogram4.Ideogram4Config
    monkeypatch.setattr(
        pipeline_ideogram4.modeling_ideogram4,
        "Ideogram4Config",
        lambda **kw: config_cls(**{"num_layers": layers, **kw}),
    )
    # Ideogram has no 2x2 preset; on a QuietBox 2 the scratch run uses SP2 x TP2.
    monkeypatch.setitem(
        pipeline_ideogram4._PRESETS,
        (2, 2),
        {"tp": (2, 0), "sp": (2, 1), "num_links": 1, "topology": ttnn.Topology.Linear},
    )
    if os.environ.get("IDEOGRAM_SCRATCH_TP4"):
        # The 2x4 preset's TP2 overflows a Wormhole core's L1 in the fused RMS norm at the stack
        # tip, so the scratch run puts TP4 on the 4-wide axis and SP2 on the other.
        preset = {**pipeline_ideogram4._PRESETS[(2, 4)], "tp": (4, 1), "sp": (2, 0)}
        monkeypatch.setitem(pipeline_ideogram4._PRESETS, (2, 4), preset)
    load = pipeline_ideogram4._dq

    def load_first_layers(path):
        sd = load(path)
        if "transformer/" not in path:  # the text encoder keeps all its layers
            return sd
        keep = lambda k: (m := re.search(r"(?:^|\.)layers\.(\d+)\.", k)) is None or int(m.group(1)) < layers
        return {k: v for k, v in sd.items() if keep(k)}

    monkeypatch.setattr(pipeline_ideogram4, "_dq", load_first_layers)
    t0 = time.perf_counter()
    links = {"num_links": int(os.environ["IDEOGRAM_SCRATCH_LINKS"])} if os.environ.get("IDEOGRAM_SCRATCH_LINKS") else {}
    pipe = Ideogram4Pipeline.create_pipeline(
        mesh_device=mesh_device, height=1024, width=1024, run_warmup=False, **links
    )
    if os.environ.get("IDEOGRAM_SCRATCH_STUB_ENCODER"):
        # The text encoder hangs on a Wormhole 2x4 at the stack tip. It runs at a fixed length
        # whatever the image size, so for counting the programs per size it is replaced by random
        # features at the prompt's real token count.
        def encode(prompt: str, *, warm_readback: bool = False) -> tuple[torch.Tensor, int]:
            n_text = pipe.count_text_tokens(prompt)
            return torch.randn(1, n_text, pipe.model_config.llm_features_dim).to(torch.bfloat16), n_text

        monkeypatch.setattr(pipe, "_encode", encode)

    if os.environ.get("IDEOGRAM_SCRATCH_STUB_VAE"):
        # The VAE decode hangs on a QuietBox 2 at 1024x1024, upstream main included. For counting
        # the transformer's programs per size, the decode keeps its latent work (denorm, readback,
        # unpatch) and returns gray instead of running the VAE.
        stage = pipe.decode_stage

        def decode(z: ttnn.Tensor, *, grid_h: int, grid_w: int) -> torch.Tensor:
            z = z * stage.latent_scale + stage.latent_shift
            z_torch = tensor.to_torch(z, mesh_axes=[None, None, None])
            z_nchw = pipeline_ideogram4.unpatchify_latent(z_torch, grid_h=grid_h, grid_w=grid_w, patch=stage.patch)
            b, _, h, w = z_nchw.shape
            return torch.zeros(b, 3, h * 8, w * 8)

        monkeypatch.setattr(stage, "decode", decode)

    # The pipeline runs on its own submesh, which has its own allocator and program cache.
    devices = [mesh_device, pipe.mesh_device]

    def entries() -> int:
        return sum(d.num_program_cache_entries() for d in devices)

    print(
        f"IDEO loaded in {time.perf_counter() - t0:.0f} s, entries {entries()}, "
        f"kernels {_kernels(kernel_root)}, DRAM/chip {_dram_mb(pipe.mesh_device):.0f} MB",
        flush=True,
    )
    for i, (w, h) in enumerate(CASES):
        for run in ("first", "repeat"):
            print(f"IDEO_STEP begin {w}x{h} {run}", file=sys.stderr, flush=True)
            e0, k0, d0 = entries(), _kernels(kernel_root), _dram_mb(pipe.mesh_device)
            t = time.perf_counter()
            img = pipe(prompts=[PROMPT], preset=STEPS_PRESET, seed=1234, traced=False, width=w, height=h)[0]
            ttnn.synchronize_device(mesh_device)
            dt = time.perf_counter() - t
            print(f"IDEO_STEP end {w}x{h} {run}", file=sys.stderr, flush=True)
            print(
                f"IDEO {w}x{h} {run}: {dt:.2f} s, {entries() - e0} entries, "
                f"{_kernels(kernel_root) - k0} kernels, DRAM/chip {d0:.0f} -> {_dram_mb(pipe.mesh_device):.0f} MB",
                flush=True,
            )
            if run == "first" and i < 2:
                img.save(f"/tmp/ideogram-scratch-{w}x{h}.png")
