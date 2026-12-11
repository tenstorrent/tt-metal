# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""pi0.7 full variant on 16 chips vs full_variant's PyTorch reference: MEM history frames, subgoal images, one state
token per history frame, training-time RTC and CFG on the episode metadata (one prefix pass with the uncond tail rows,
a cond and an uncond expert pass per step).

    pytest -s -p no:timeout --noconftest models/experimental/pi0_7/full_variant/test_pcc_pi07_full16.py

PI07_RTC=0 / PI07_CFG=0 switch RTC / CFG off (to measure what they cost); PI07_SUBGOALS (default 3); PI07_FABRIC
(default FABRIC_2D_TORUS_Y: ring CCLs on row 0; FABRIC_2D = line).
"""
import os
import statistics
import time

import torch
import ttnn

from models.experimental.pi0_5.tt.tt_bh_glx.mesh_setup import open_decode_16_mesh
from models.experimental.pi0_7.full_variant.torch_pi07_full import Pi07FullConfig, Pi07FullReference, tokenize_prompt
from models.experimental.pi0_7.reference.inputs import example_inputs
from models.experimental.pi0_7.reference.torch_pi07 import (
    Pi07Config,
    Pi07Reference,
    init_pi07_heads,
    load_gemma3_weights,
)
from models.experimental.pi0_7.tt.pipeline_16 import Pi07Pipeline16

CKPT = os.environ.get("HF_MODEL", "/home/user/hf_models/gemma-3-4b-it")
NSG = int(os.environ.get("PI07_SUBGOALS", "3"))
RTC = os.environ.get("PI07_RTC", "1") == "1"
CFG = os.environ.get("PI07_CFG", "1") == "1"
HIST, KH = 6, 6  # MEM frames per camera, state tokens (one per history frame)
# text region = 64 rows: cond text + states (+ the uncond tail with CFG: its control-mode tokens + the states again)
CFG_ROWS = 16 if CFG else 0
TEXT = 64 - KH - CFG_ROWS


def pcc(a, b):
    a, b = a.flatten().double(), b.flatten().double()
    a, b = a - a.mean(), b - b.mean()
    return float(a @ b / (a.norm() * b.norm()))


def test_pi07_full16():
    cfg, fcfg = Pi07Config(), Pi07FullConfig()
    weights = {**load_gemma3_weights(CKPT), **init_pi07_heads(cfg)}
    ref = Pi07FullReference(fcfg, weights)
    images, _, _, _, noise = example_inputs(cfg, CKPT)
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(CKPT)
    cond, unc, n_head = tokenize_prompt(
        tok, "peel vegetables", subtask="pick up the peeler", speed=8000, quality=5, mistake=False, control_mode="joint"
    )
    assert len(cond) <= TEXT, (len(cond), TEXT)
    ids_c = torch.zeros(1, TEXT, dtype=torch.long)
    m_c = torch.zeros(1, TEXT, dtype=torch.bool)
    ids_c[0, : len(cond)], m_c[0, : len(cond)] = torch.tensor(cond), True
    tail = unc[n_head:]  # what the uncond prompt has after the shared head (the control mode)
    ut = CFG_ROWS - KH if CFG else 0
    ids_t = torch.zeros(1, ut, dtype=torch.long)
    m_t = torch.zeros(1, ut, dtype=torch.bool)
    if CFG:
        assert len(tail) <= ut, (len(tail), ut)
        ids_t[0, : len(tail)], m_t[0, : len(tail)] = torch.tensor(tail), True
    tokens, mask = torch.cat([ids_c, ids_t], 1), torch.cat([m_c, m_t], 1)

    g = torch.Generator().manual_seed(3)
    cams = images[:, :4]
    old = torch.rand(1, 4, HIST - 1, *cams.shape[2:], generator=g) * 2 - 1
    frames = torch.cat([old, cams[:, :, None]], 2)  # [1, 4, K, 3, H, W], the example image newest
    sg = torch.rand(1, NSG, *cams.shape[2:], generator=torch.Generator().manual_seed(2)) * 2 - 1
    states = torch.randn(1, KH, cfg.state_dim, generator=torch.Generator().manual_seed(4))
    prev = torch.randn(cfg.action_horizon, cfg.action_dim, generator=torch.Generator().manual_seed(5))
    noise2 = torch.randn(noise.shape, generator=torch.Generator().manual_seed(1))

    with torch.no_grad():
        img = ref.project_vision(ref.encode_frames(frames[0])).reshape(1, -1, cfg.width)
        sge = Pi07Reference.embed_images(ref, sg) if NSG else None
        pc = ref.embed_prefix_full(None, ids_c, m_c, states, image_emb=img, subgoal_emb=sge)[:3]
        unc_t = torch.tensor([unc])
        pu = ref.embed_prefix_full(
            None, unc_t, torch.ones_like(unc_t, dtype=torch.bool), states, image_emb=img, subgoal_emb=sge
        )[:3]

        def want(nz, d=0, beta=0.0):
            kw = dict(prefix_actions=prev[None], delay=d) if d else {}
            if CFG:
                kw.update(uncond_prefix=pu, beta=beta)
            return ref.sample_actions_full(pc, nz, **kw)[0]

        D, B = (5 if RTC else 0), (1.7 if CFG else 0.0)
        wants = {"main": want(noise, D, B), "noise2": want(noise2, D, B)}
        if RTC or CFG:
            wants["changed"] = want(noise, 3 if RTC else 0, 1.3 if CFG else 0.0)
        wants["plain"] = want(noise)  # RTC d = 0, beta = 0

    res = {}
    # the rows as rings: row 0's CCLs run as rings (the in-row sockets lose ~20% bandwidth; net -0.6 ms)
    fab = getattr(ttnn.FabricConfig, os.environ.get("PI07_FABRIC", "FABRIC_2D_TORUS_Y"))
    with open_decode_16_mesh(l1_small_size=24576, trace_region_size=400_000_000, fabric_config=fab) as h:
        t0 = time.time()
        pipe = Pi07Pipeline16(
            h, cfg, weights, num_subgoals=NSG, history=HIST, num_states=KH, text_len=TEXT, cfg_rows=CFG_ROWS, rtc=RTC
        )
        print(
            f"\npipeline init {time.time() - t0:.0f}s (RTC {RTC}, CFG {CFG}, text {TEXT}, prefix {pipe.prefix.prefix_len})"
        )
        pipe.prefix.cfg_head = n_head
        if RTC:
            pipe.set_rtc(D, prev)
        if CFG:
            pipe.set_cfg(B)
        tt_images = torch.cat([frames.flatten(1, 2), sg], 1)
        run = lambda nz: (pipe.set_inputs(tt_images, tokens, mask, states, nz), pipe.replay(), pipe.actions())[
            -1
        ]  # noqa
        pipe.set_inputs(tt_images, tokens, mask, states, noise)
        res["eager"] = pcc(pipe.build(), wants["main"])
        res["traced"] = pcc(run(noise), wants["main"])
        res["traced, new noise"] = pcc(run(noise2), wants["noise2"])
        if RTC:
            got = run(noise)
            res["RTC rows kept"] = float((got[:D] - prev[:D]).abs().max() < 0.05)  # fp32 x_t, bf16 upload of prev
        ts, split = [], []
        for _ in range(20):
            pipe.set_inputs(tt_images, tokens, mask, states, noise)
            for m in [pipe.pmesh, *pipe.dmeshes]:
                ttnn.synchronize_device(m)
            t = time.perf_counter()
            pipe.replay()
            ts.append((time.perf_counter() - t) * 1000)
            pipe.set_inputs(tt_images, tokens, mask, states, noise)
            for m in [pipe.pmesh, *pipe.dmeshes]:
                ttnn.synchronize_device(m)
            split.append(pipe.replay_timed())
        n = 20
        outs, per = pipe.stream([(tt_images, tokens, states, (noise, noise2)[i % 2]) for i in range(n)])
        res["stream (min of 20)"] = min(pcc(o, wants[("main", "noise2")[i % 2]]) for i, o in enumerate(outs))
        if RTC or CFG:  # new delay / beta through the same traces
            if RTC:
                pipe.set_rtc(3, prev)
            if CFG:
                pipe.set_cfg(1.3)
            res["new delay / beta"] = pcc(run(noise), wants["changed"])
            if RTC:
                pipe.set_rtc(0)
            if CFG:
                pipe.set_cfg(0.0)
            res["d = 0, beta = 0"] = pcc(run(noise), wants["plain"])
        for k, v in res.items():
            print(f"  {k:24s} {v:.5f}")
        r0, end = (statistics.median(x) for x in zip(*split))
        print(
            f"  traced e2e {statistics.median(ts):.1f} ms (min {min(ts):.1f}); row 0 {r0:.1f} ms, denoise {end - r0:.1f} ms"
        )
        print(f"  throughput mode: {per:.1f} ms per inference")
        pipe.close()
    assert min(res.values()) > 0.99, res
