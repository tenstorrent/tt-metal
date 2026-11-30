# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Scratch: the effect of single commits, each switched off with KLEIN_OFF (see utils/scratch_off.py).

One process per KLEIN_OFF value, with an empty TT_METAL_CACHE, so kernel compiles can be counted. FLUX.2
klein 4B is built with resolutions 1024² and 2048² and warmed at 1024² (no traces). Then, per size of
KLEIN_WH (WxH, comma-separated) and for text to image and an edit, the first request is measured (kernels
compiled, program-cache entries added, DRAM kept, wall time), then KLEIN_RUNS more (median wall and
sections). The output's 64x64 thumbnail goes in the log, for PSNR between processes.

KLEIN_AB names switches that act at call time; each is then also measured in this process, alternating
off and on around the same pipeline (median of KLEIN_RUNS each), with the PSNR between their images.

Every result is one line starting with "TOGGLE " followed by JSON. A request that fails is recorded with
its error and the test continues.
"""

import base64
import io
import json
import os
import statistics
import time
import traceback
from collections import defaultdict
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import ttnn
from models.tt_dit.pipelines.events import SectionEnd, SectionStart

from ....pipelines.flux2.pipeline_flux2 import Flux2Pipeline
from ..scratch_op_hook import kernel_count
from .device_params import line_params_flux2_klein

_PROMPT = "a lighthouse on a cliff, golden hour"


def _dram(mesh_device: ttnn.MeshDevice) -> int:
    view = ttnn.get_memory_view(mesh_device, ttnn.BufferType.DRAM)
    return view.total_bytes_allocated_per_bank * view.num_banks


def _rss() -> int:
    """This process's resident host memory in bytes."""
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) * 1024
    return 0


def _thumb(image: Image.Image) -> str:
    buf = io.BytesIO()
    image.convert("RGB").resize((64, 64), Image.Resampling.BILINEAR).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def _psnr(a: Image.Image, b: Image.Image) -> float:
    x = np.asarray(a.convert("RGB"), dtype=np.float64)
    y = np.asarray(b.convert("RGB"), dtype=np.float64)
    mse = float(np.mean((x - y) ** 2))
    return float("inf") if mse == 0 else 10 * np.log10(255**2 / mse)


def _emit(record: dict) -> None:
    print("TOGGLE " + json.dumps(record), flush=True)
    out = os.environ.get("KLEIN_OUT_DIR")
    if out:
        Path(out).mkdir(parents=True, exist_ok=True)
        with open(Path(out) / "toggles.jsonl", "a") as f:
            f.write(json.dumps(record) + "\n")


@pytest.mark.timeout(10800)
@pytest.mark.parametrize(
    "mesh_device, device_params",
    [
        [(2, 4), line_params_flux2_klein],
        [(2, 2), line_params_flux2_klein],
        [(4, 8), line_params_flux2_klein],
    ],
    ids=["2x4", "2x2", "4x8"],
    indirect=["mesh_device", "device_params"],
)
def test_klein_toggles(*, mesh_device: ttnn.MeshDevice, model_location_generator) -> None:
    toggle = os.environ.get("KLEIN_OFF", "")
    kernel_root = Path(os.environ["TT_METAL_CACHE"])
    sizes = [
        tuple(int(v) for v in s.split("x"))
        for s in os.environ.get("KLEIN_WH", "1200x864,2048x512,1536x1536").split(",")
    ]
    runs = int(os.environ.get("KLEIN_RUNS", "5"))
    ab = [t for t in os.environ.get("KLEIN_AB", "").split(",") if t]
    reference = Image.effect_noise((1536, 1152), 64).convert("RGB")
    ref_sizes = [
        tuple(int(v) for v in r.split("x")) for r in os.environ.get("KLEIN_REF_WH", "").split(",") if r
    ]
    refs = {None: reference, **{r: Image.effect_noise(r, 64).convert("RGB") for r in ref_sizes}}
    entries = mesh_device.num_program_cache_entries

    sections: dict[str, float] = defaultdict(float)
    starts: dict[str, float] = {}

    def on_event(event: object) -> None:
        if isinstance(event, SectionStart):
            starts[event.name] = time.perf_counter()
        elif isinstance(event, SectionEnd) and event.name in starts:
            sections[event.name] += time.perf_counter() - starts.pop(event.name)

    def request(w: int, h: int, edit: bool, ref: tuple[int, int] | None = None) -> tuple[Image.Image, float, dict[str, float]]:
        sections.clear()
        t0 = time.perf_counter()
        images = pipeline(
            prompts=[_PROMPT],
            images=[refs[ref]] if edit else None,
            num_inference_steps=4,
            seed=0,
            width=w,
            height=h,
            traced=False,
            on_event=on_event,
        )
        ttnn.synchronize_device(mesh_device)
        return images[0], time.perf_counter() - t0, dict(sections)

    base = {"off": toggle, "mesh": "x".join(str(v) for v in mesh_device.shape)}

    k0, e0, d0, r0, t0 = kernel_count(kernel_root), entries(), _dram(mesh_device), _rss(), time.perf_counter()
    try:
        pipeline = Flux2Pipeline.create_pipeline(
            mesh_device=mesh_device,
            checkpoint_name=model_location_generator("black-forest-labs/FLUX.2-klein-4B"),
            resolutions=[(1024, 1024), (2048, 2048)],
            trace_warmup=False,
        )
    except Exception as error:  # noqa: BLE001 - a failure is a result
        _emit({**base, "phase": "build", "error": f"{type(error).__name__}: {error}"[:2000]})
        raise
    _emit(
        {
            **base,
            "phase": "build",
            "s": round(time.perf_counter() - t0, 2),
            "kernels": kernel_count(kernel_root) - k0,
            "entries": entries() - e0,
            "dram_mib": round((_dram(mesh_device) - d0) / 2**20, 1),
            "host_rss_mib": round((_rss() - r0) / 2**20, 1),
        }
    )

    cases = [(w, h, edit, None) for w, h in [(1024, 1024), *sizes] for edit in (False, True)]
    cases += [(1024, 1024, True, r) for r in ref_sizes]
    for w, h, edit, ref in cases:
        record = {**base, "phase": "size", "size": f"{w}x{h}", "edit": edit}
        if ref is not None:
            record["ref"] = f"{ref[0]}x{ref[1]}"
        try:
            k, e, d, rss = kernel_count(kernel_root), entries(), _dram(mesh_device), _rss()
            image, wall, _ = request(w, h, edit, ref)
            record.update(
                first_s=round(wall, 3),
                kernels=kernel_count(kernel_root) - k,
                entries=entries() - e,
                dram_kept_mib=round((_dram(mesh_device) - d) / 2**20, 2),
                host_rss_mib=round((_rss() - rss) / 2**20, 1),
            )
            walls, secs = [], defaultdict(list)
            for _ in range(runs):
                image, wall, sec = request(w, h, edit, ref)
                walls.append(wall)
                for name, s in sec.items():
                    secs[name].append(s)
            record.update(
                median_ms=round(1000 * statistics.median(walls), 1),
                runs_ms=[round(1000 * x, 1) for x in walls],
                sections_ms={
                    n: round(1000 * statistics.median(v), 1) for n, v in secs.items() if not n.startswith("denoising_")
                },
                after_runs_kernels=kernel_count(kernel_root) - k,
                after_runs_entries=entries() - e,
                after_runs_dram_kept_mib=round((_dram(mesh_device) - d) / 2**20, 2),
                after_runs_host_rss_mib=round((_rss() - rss) / 2**20, 1),
                thumb=_thumb(image),
            )
        except Exception as error:  # noqa: BLE001 - a failure is a result
            record["error"] = f"{type(error).__name__}: {error}"[:2000]
            record["trace"] = traceback.format_exc()[-3000:]
        _emit(record)

    # Call-time switches, off and on in turn around the same pipeline.
    for name in ab:
        for w, h, edit in cases:
            record = {**base, "phase": "ab", "toggle": name, "size": f"{w}x{h}", "edit": edit}
            try:
                walls = {"on": [], "off": []}
                secs = {"on": defaultdict(list), "off": defaultdict(list)}
                images = {}
                for i in range(2 * runs + 2):
                    state = "off" if i % 2 else "on"
                    os.environ["KLEIN_OFF"] = ",".join(t for t in (toggle, name if state == "off" else "") if t)
                    image, wall, sec = request(w, h, edit, ref)
                    images[state] = image
                    if i >= 2:  # one warm run each
                        walls[state].append(wall)
                        for n, s in sec.items():
                            secs[state][n].append(s)
                record.update(
                    {f"{state}_median_ms": round(1000 * statistics.median(walls[state]), 1) for state in ("on", "off")},
                    on_sections_ms={
                        n: round(1000 * statistics.median(v), 1)
                        for n, v in secs["on"].items()
                        if not n.startswith("denoising_")
                    },
                    off_sections_ms={
                        n: round(1000 * statistics.median(v), 1)
                        for n, v in secs["off"].items()
                        if not n.startswith("denoising_")
                    },
                    psnr_off_vs_on=round(_psnr(images["off"], images["on"]), 2),
                )
            except Exception as error:  # noqa: BLE001 - a failure is a result
                record["error"] = f"{type(error).__name__}: {error}"[:2000]
            finally:
                os.environ["KLEIN_OFF"] = toggle
            _emit(record)
