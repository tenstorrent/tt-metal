# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""pi0.7 16-chip socket pipeline (rows 0-1 of a BH Galaxy) vs the PyTorch reference: eager and traced actions PCC,
traced latency, and a second inference with new noise through the same traces.

    HF_MODEL=/path/to/gemma-3-4b-it pytest -s models/experimental/pi0_7/tests/pcc/test_pcc_pi07_pipeline16.py

The chips are picked like pi0.5's 16-chip pipeline (cached in ~/.cache/tt-metal/pi05/decode16_visible_devices.json);
do not set TT_VISIBLE_DEVICES.

PI07_SUBGOALS=3 adds 3 subgoal images after the 4 cameras (prefix 1,088 -> 1,856 tokens).
PI07_HISTORY=6 gives each camera 6 MEM frames (1 s apart, the example image last), split over a chip pair of row 0;
the reference then runs full_variant's MEM encoder for the cameras.
"""
import os
import statistics
import time

import torch
import ttnn

from models.experimental.pi0_5.tt.tt_bh_glx.mesh_setup import open_decode_16_mesh
from models.experimental.pi0_7.reference.inputs import example_inputs
from models.experimental.pi0_7.reference.torch_pi07 import (
    Pi07Config,
    Pi07Reference,
    init_pi07_heads,
    load_gemma3_weights,
)
from models.experimental.pi0_7.tt.pipeline_16 import Pi07Pipeline16

CKPT = os.environ.get("HF_MODEL", "/home/user/hf_models/gemma-3-4b-it")
NSG = int(os.environ.get("PI07_SUBGOALS", "0"))
HIST = int(os.environ.get("PI07_HISTORY", "1"))


def pcc(a, b):
    a, b = a.flatten().double(), b.flatten().double()
    a, b = a - a.mean(), b - b.mean()
    return float(a @ b / (a.norm() * b.norm()))


def test_pi07_pipeline16():
    cfg = Pi07Config()
    weights = {**load_gemma3_weights(CKPT), **init_pi07_heads(cfg)}
    ref = Pi07Reference(cfg, weights)
    images, tokens, mask, state, noise = example_inputs(cfg, CKPT)
    if NSG:  # subgoal views from their own generator, so the camera images stay the same
        sg = torch.rand(1, NSG, *images.shape[2:], generator=torch.Generator().manual_seed(2)) * 2 - 1
        images = torch.cat([images, sg], 1)
    if HIST > 1:  # camera-major frames, oldest first; the example image is each camera's newest frame
        cams = images[:, :4]
        old = torch.rand(1, 4, HIST - 1, *cams.shape[2:], generator=torch.Generator().manual_seed(3)) * 2 - 1
        frames = torch.cat([old, cams[:, :, None]], 2)  # [1, 4, K, 3, H, W]
        from models.experimental.pi0_7.full_variant.torch_pi07_full import Pi07FullConfig, Pi07FullReference

        vis = Pi07FullReference(
            Pi07FullConfig(), {k: v for k, v in weights.items() if k.startswith(("vision.", "proj."))}
        )
        stock = ref.embed_images

        def embed_images(imgs):  # cameras through MEM (the frames above), subgoal views through the stock tower
            cam = vis.project_vision(vis.encode_frames(frames[0])).reshape(1, -1, cfg.width)
            return torch.cat([cam, stock(imgs[:, 4:])], 1) if imgs.shape[1] > 4 else cam

        ref.embed_images = embed_images
    noise2 = torch.randn(noise.shape, generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        want = ref.sample_actions(images, tokens, mask, state, noise, num_subgoals=NSG)[0]
        want2 = ref.sample_actions(images, tokens, mask, state, noise2, num_subgoals=NSG)[0]

    with open_decode_16_mesh(l1_small_size=24576, trace_region_size=400_000_000) as h:
        t0 = time.time()
        pipe = Pi07Pipeline16(
            h,
            cfg,
            weights,
            l1_mlp=os.environ.get("PI07_L1_MLP", "1") == "1",
            l1_kv=os.environ.get("PI07_L1_KV", "1") == "1",
            num_subgoals=NSG,
            history=HIST,
        )
        print(f"\npipeline init {time.time() - t0:.0f}s, stages {pipe.bounds}")
        if HIST > 1:  # the TT inputs: every camera frame (camera-major), then the subgoal views
            images = torch.cat([frames.flatten(1, 2), images[:, 4:]], 1)
        pipe.set_inputs(images, tokens, mask, state, noise)
        eager = pipe.build()
        res = {"eager actions": pcc(eager, want)}

        ts = []
        for _ in range(20):
            pipe.set_inputs(images, tokens, mask, state, noise)
            for m in [pipe.pmesh, *pipe.dmeshes]:
                ttnn.synchronize_device(m)
            t = time.perf_counter()
            pipe.replay()
            ts.append((time.perf_counter() - t) * 1000)
        res["traced actions"] = pcc(pipe.actions(), want)
        pipe.set_inputs(images, tokens, mask, state, noise2)
        pipe.replay()
        res["traced actions, new noise"] = pcc(pipe.actions(), want2)
        split = []  # (row 0 done, all done): row 0 = vision + prefix + K/V sends, the rest is the 5 denoise steps
        for _ in range(20):
            pipe.set_inputs(images, tokens, mask, state, noise)
            for m in [pipe.pmesh, *pipe.dmeshes]:
                ttnn.synchronize_device(m)
            split.append(pipe.replay_timed())
        # throughput mode: alternate the two noises so a mixed-up result order would show in the PCCs
        n = 20
        outs, per = pipe.stream([(images, tokens, state, (noise, noise2)[i % 2]) for i in range(n)])
        res["stream actions (min of 20)"] = min(pcc(o, (want, want2)[i % 2]) for i, o in enumerate(outs))
        for k, v in res.items():
            print(f"  {k:28s} PCC {v:.5f}")
        print(f"  traced e2e {statistics.median(ts):.1f} ms (median of 20; min {min(ts):.1f})")
        r0, end = (statistics.median(x) for x in zip(*split))
        print(f"  row 0 (vision + prefix + K/V send) done at {r0:.1f} ms; denoise after that {end - r0:.1f} ms")
        print(f"  throughput mode: {per:.1f} ms per inference ({1000 / per:.1f} inferences/s)")
        pipe.close()
    assert min(res.values()) > 0.95, res
