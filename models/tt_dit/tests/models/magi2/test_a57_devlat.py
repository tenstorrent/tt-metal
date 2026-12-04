# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""a57: the preview denoising loop with the latents, CFG combine and UniPC update on device (MAGI2_DEVICE_LATENTS=1)
vs on the host. 1 s: final latents after a few steps, device vs host (and host vs host for the run-to-run spread).
10 s: N consecutive pipeline steps timed, host and device alternated."""

import json
import os
import time

import torch
from loguru import logger

from models.tt_dit.pipelines.magi2.pipeline_magi2 import Magi2Pipeline
from models.tt_dit.tests.models.magi2.test_pipeline_magi2 import FULL_SECONDS, HEIGHT, MESH, SEED, TEXT_TOKENS, WIDTH, _ckpt


def _pcc(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    return float(torch.corrcoef(torch.stack([a, b]))[0, 1])


@MESH
def test_device_latents(mesh_device):
    pipe = Magi2Pipeline(mesh_device, _ckpt())
    pipe.load_transformer(os.environ.get("MAGI2_DIT_CACHE"))
    pipe.transformer.speculate, pipe.transformer.trace = False, False
    gen = torch.Generator().manual_seed(SEED)
    texts = [torch.randn(n, 5120, generator=gen).to(torch.bfloat16) * 0.5 for n in TEXT_TOKENS]

    def run(device: bool, seconds: float, steps: int):
        os.environ["MAGI2_DEVICE_LATENTS"] = "1" if device else "0"
        t0 = time.time()
        v, a = pipe.sample(texts[0], texts[1], seconds=seconds, width=WIDTH, height=HEIGHT,
                           num_inference_steps=steps, seed=SEED)  # fmt: skip
        total = time.time() - t0
        st = pipe.step_times
        per = [round(b - a_, 4) for a_, b in zip([0.0] + st[:-1], st)]
        return v, a, {"device": device, "total_s": round(total, 4), "step_deltas_s": per}

    out = {"small": {}, "full": []}
    small_steps = int(os.environ.get("A57_SMALL_STEPS", 4))
    hv, ha, _ = run(False, 1.0, small_steps)
    dv, da, _ = run(True, 1.0, small_steps)
    hv2, ha2, _ = run(False, 1.0, small_steps)
    out["small"] = {
        "steps": small_steps,
        "pcc_dev_host_video": _pcc(dv, hv), "pcc_dev_host_audio": _pcc(da, ha),
        "pcc_host_host_video": _pcc(hv2, hv), "pcc_host_host_audio": _pcc(ha2, ha),
        "maxabs_dev_host_video": float((dv - hv).abs().max()), "maxabs_host_host_video": float((hv2 - hv).abs().max()),
    }  # fmt: skip
    logger.info(f"A57 SMALL {json.dumps(out['small'])}")
    full_steps = int(os.environ.get("A57_FULL_STEPS", 5))
    seconds = float(os.environ.get("MAGI2_SECONDS", FULL_SECONDS))
    for device in (False, True, False, True):
        _, _, r = run(device, seconds, full_steps)
        # steady per-step: end of step 1 -> end of the run (the device run's includes the final read), over N - 1
        st = pipe.step_times
        r["steady_step_s"] = round((st[-1] - st[0]) / (full_steps - 1), 4)
        out["full"].append(r)
        logger.info(f"A57 FULL {json.dumps(r)}")
    out_dir = os.environ.get("MAGI2_OUTPUT", "magi2_output")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "a57_devlat.json"), "w") as f:
        json.dump(out, f, indent=1)
    s = out["small"]
    assert s["pcc_dev_host_video"] >= 0.9999 and s["pcc_dev_host_audio"] >= 0.9999, s
