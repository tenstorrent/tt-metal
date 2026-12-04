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
def test_device_latents_debug(mesh_device):
    """One step at 1 s, each stage of DeviceDenoiseState.step compared with the host path."""
    import ttnn
    from models.tt_dit.models.transformers.magi2.transformer_magi2 import PreviewSequencePair
    from models.tt_dit.pipelines.magi2.pipeline_magi2 import (DeviceDenoiseState, flow_unipc_scheduler,
                                                              set_flow_timesteps, unipc_linear_coefficients)  # fmt: skip

    pipe = Magi2Pipeline(mesh_device, _ckpt())
    pipe.load_transformer(os.environ.get("MAGI2_DIT_CACHE"))
    model, c = pipe.transformer, pipe.config
    model.speculate, model.trace = False, False
    gen = torch.Generator().manual_seed(SEED)
    texts = [torch.randn(n, 5120, generator=gen).to(torch.bfloat16) * 0.5 for n in TEXT_TOKENS]
    (t_len, h, w), n_audio = pipe.latent_shape(1.0, WIDTH, HEIGHT)
    latent = torch.randn(1, c.z_dim, t_len, h, w, generator=gen)
    audio = torch.randn(1, n_audio, c.audio_channels, generator=gen)
    seqs = model.cfg_sequences((t_len, h, w), n_audio, list(TEXT_TOKENS))
    rows = [model.prepare_text(s, x) for s, x in zip(seqs, texts)]
    pair, pair_rows = PreviewSequencePair(*seqs), model.pair_text_rows(rows)
    lay = model.layout
    res = {"p": [s.padded for s in seqs], "n": [s.n for s in seqs], "local": list(pair.local), "nv": seqs[0].n_video}
    tv = latent[0].permute(1, 2, 3, 0).reshape(-1, c.z_dim)
    ta = audio[0]
    xh = pair.rows([model._noisy_rows(s, tv, ta) for s in pair.seqs])
    st = DeviceDenoiseState(model, pair, latent, audio, c.video_guidance, c.audio_guidance,
                            unipc_linear_coefficients(4, c.shift))  # fmt: skip
    x1 = st._resize(st.x, st.p0, st.p1)
    xd = ttnn.concat([ttnn.mesh_partition(st.x, 2, cluster_axis=lay.sp_axis),
                      ttnn.mesh_partition(x1, 2, cluster_axis=lay.sp_axis)], dim=2)  # fmt: skip
    a, b = lay.rows_to_torch(xh).float(), lay.rows_to_torch(xd).float()
    res["in_shape"] = [list(a.shape), list(b.shape)]
    res["in_maxabs"] = float((a - b).abs().max()) if a.shape == b.shape else -1
    # per device: every one of the 32 devices' rows
    dh = [ttnn.to_torch(d).float() for d in ttnn.get_device_tensors(xh)]
    dd = [ttnn.to_torch(d).float() for d in ttnn.get_device_tensors(xd)]
    res["in_dev_maxabs"] = [round(float((p - q).abs().max()), 4) for p, q in zip(dh, dd)]
    sched = flow_unipc_scheduler(c.shift)
    set_flow_timesteps(sched, 4, c.shift)
    t = float(sched.timesteps[0])
    (hvc, hac), (hvu, hau) = model.forward_cfg(pair, pair_rows, tv, ta, t)
    out = model.forward_cfg_device(pair, pair_rows, xh, t)
    (vc, ac), (vu, au) = [model._split(s, o) for s, o in zip(pair.seqs, pair.to_host(out))]
    res["devfwd_vs_hostfwd"] = [float((p - q).abs().max()) for p, q in ((vc, hvc), (ac, hac), (vu, hvu), (au, hau))]
    (hvc2, hac2), _ = model.forward_cfg(pair, pair_rows, tv, ta, t)
    res["hostfwd_repeat"] = [float((hvc2 - hvc).abs().max()), float((hac2 - hac).abs().max())]
    from models.tt_dit.models.transformers.magi2 import layers_magi2 as lm

    r0, r1 = pair.local
    o0 = ttnn.slice(out, [0, 0, 0, 0], [1, 1, r0, 64])
    o1 = ttnn.slice(out, [0, 0, r0, 0], [1, 1, r0 + r1, 64])
    g0 = lm.all_gather(lay.ccl_manager, o0, dim=2, mesh_axis=lay.sp_axis)
    g1 = lm.all_gather(lay.ccl_manager, o1, dim=2, mesh_axis=lay.sp_axis)
    res["gather_shapes"] = [list(g0.shape), list(g1.shape)]
    nv, na = st.nv, st.na
    for name, g, (v_, a_) in (("cond", g0, (vc, ac)), ("unc", g1, (vu, au))):
        devs = [ttnn.to_torch(d).float().reshape(-1, 64) for d in ttnn.get_device_tensors(g)]
        res[f"{name}_dev_spread"] = round(max(float((d - devs[0]).abs().max()) for d in devs), 4)
        d0 = devs[0]
        res[f"{name}_video_maxabs"] = float((d0[:nv, :48] - v_).abs().max())
        res[f"{name}_audio_maxabs"] = float((d0[nv : nv + na] - a_).abs().max())
    logger.info(f"A57 DEBUG {json.dumps(res)}")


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
