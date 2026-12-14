"""t1917: the LightX2V job of task 1542's float32 CPU run on the device, read after each forward.

Passes (T1917_PASSES, each one pipeline call in the same process, forward-first set-up):
  free   the device runs alone; saved per forward k: its input rows, the model output, and the rows handed to the decodes
  fed    before forward k the device's target rows and sound rows are replaced with the CPU run's input to its forward k
         (forwardNN.pt of ref1542.py: x, xa); the device keeps its own condition rows and prompt embeddings
  fedc   fed, and the condition rows are the CPU run's as well (only when the device's own agree in layout: PCC > 0.9)
  fede   fedc, and the prompt embeddings are the CPU run's (T1917_CPU/embeds.pt, a plain tensor [1, n, 5120])
Requests (T1917_REQ): a44 (task 1524's arm lxr-fl: ref2va, first + last anchored, seed 44, noise by name) and
fl (t2va, image= / last_image=, seed 42, the pipeline's own noise).
Hooks live here; nothing in the tree changes. No seconds are read.
"""

import hashlib
import json
import os
import signal
import time
import traceback
from pathlib import Path

import numpy as np
import pytest
import torch
import ttnn
from loguru import logger
from PIL import Image

from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pm
from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3_turbo as pt
from models.tt_dit.pipelines.minimax_h3.packing_ref2va import MiniMaxH3Reference
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir

ROOT = Path(os.environ["T1917_ROOT"])
IN = Path(os.environ["T1917_IN"])
LORA = os.environ["T1917_LORA"]
ARM = os.environ["T1917_ARM"]
REQ = os.environ.get("T1917_REQ", "a44")
PASSES = [p for p in os.environ.get("T1917_PASSES", "free").split(",") if p]
CPU = Path(os.environ["T1917_CPU"]) if os.environ.get("T1917_CPU") else None
FRAMES = int(os.environ.get("T1917_FRAMES", "243"))
DEADLINE = float(os.environ.get("T1917_DEADLINE", "0"))
H, W = 768, 1344
TASK = "ref2va" if REQ == "a44" else "t2va"


def _append(row):
    row = {"arm": ARM, "req": REQ, "task": TASK, "frames": FRAMES, **row}
    with open(ROOT / "rows.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")
    logger.info("T1917 ROW " + json.dumps(row)[:600])


def _tsha(x):
    return hashlib.sha256(x.detach().float().cpu().contiguous().numpy().tobytes()).hexdigest()[:16]


def _pcc(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / (a.norm() * b.norm() + 1e-30))


def _host(t, channels, n):
    x = t if isinstance(t, torch.Tensor) else pm.local_device_to_torch(t)
    return x.detach().float().reshape(-1, channels)[:n].to(torch.bfloat16).cpu().clone()


def _refs():
    src = IN / "a44" if REQ == "a44" else IN
    return [Image.open(src / n).convert("RGB") for n in ("first.jpg", "last.jpg")]


def _a44_noise():
    """Task 1524's noise (as drive1908.py _a44): video and sound as seed 44 draws them with no condition ahead, each
    anchor's condition noise from its own seed."""
    seeds = {"first": 44 + 1000003, "last": 44 + 2000003}
    draw0 = pm.draw_request_latents

    def draw(generator, **kw):
        _, video, audio = draw0(torch.Generator().manual_seed(44), **{**kw, "condition_latent_shapes": ()})
        shapes = tuple(kw.get("condition_latent_shapes") or ())
        if len(shapes) != 2:
            raise RuntimeError(f"a44 expects two anchors, the pipeline asked noise for {shapes}")
        parts = [
            pm.keyframe_condition_noise(
                (s,), kw["latent_channels"], kw["patch_size"], generator=torch.Generator().manual_seed(seeds[n])
            )
            for n, s in zip(("first", "last"), shapes)
        ]
        cond = torch.cat(parts)
        _append({"kind": "draw", "video_sha": _tsha(video), "audio_sha": _tsha(audio), "condition_sha": _tsha(cond)})
        return cond, video, audio

    pm.draw_request_latents = draw


def _hooks(pipeline, transformer, st):
    """st: pass, on, rec, cpu (the CPU run's forward files), and the row counts the denoise wrapper fills in."""
    fwd0, bs0, dn0 = transformer.forward, pipeline._before_step, pipeline._denoise
    decv0, deca0 = pipeline._decode_video, pipeline._decode_audio

    def forward(*a, **k):
        out = fwd0(*a, **k)
        if st.get("on"):  # the model output, read before the sampler scales it in place
            v, va = out
            st["rec"]["v"].append(_host(v, st["c"], st["nv"]))
            st["rec"]["va"].append(_host(va, st["ca"], st["na"]))
        return out

    def before_step(tr, i):
        bs0(tr, i)
        if not st.get("on"):
            return
        rec = st["rec"]
        # what the device holds: its input to forward i (free), the latent after the fed-in step i - 1 (fed passes)
        rec["x"].append(_host(pipeline._tt_video.value, st["c"], st["nv"]))
        rec["xa"].append(_host(pipeline._tt_audio.value, st["ca"], st["na"]))
        if st["pass"].startswith("fed"):
            cpu = st["cpu"][i]
            for held, rows in ((pipeline._tt_video, cpu["x"][0][st["nc"] :]), (pipeline._tt_audio, cpu["xa"][0])):
                cap = int(held.value.shape[2])
                held.update(
                    pipeline._pad_host_rows(rows.float(), cap).reshape(1, 1, cap, -1),
                    traced=False,
                    dtype=ttnn.bfloat16,
                    device=pipeline.mesh_device,
                )

    def denoise(tr, layout, prompt_embeds, video_rows, audio_rows, scheduler, audio_scheduler, *a, **k):
        if not st.get("on"):
            return dn0(tr, layout, prompt_embeds, video_rows, audio_rows, scheduler, audio_scheduler, *a, **k)
        nc, nca = int(layout.num_condition_video_rows), int(layout.num_condition_audio_rows)
        st.update(nc=nc, nv=int(video_rows.shape[0]) - nc, c=int(video_rows.shape[-1]))
        st.update(na=int(audio_rows.shape[0]) - nca, ca=int(audio_rows.shape[-1]))
        rec, info = st["rec"], {"kind": "denoise", "pass": st["pass"], "nc": nc, "nca": nca, "nv": st["nv"], "na": st["na"]}
        try:
            info["video_coef"] = [float(scheduler.step_coefficient(i)) for i in range(4)]
            info["audio_coef"] = [float(audio_scheduler.step_coefficient(i)) for i in range(4)]
        except Exception as e:  # noqa: BLE001
            info["coef_error"] = repr(e)[:200]
        rec["cond"] = video_rows[:nc].detach().float().to(torch.bfloat16).clone()
        try:
            emb = pm.local_device_to_torch(prompt_embeds).detach().float()
            info["embeds"] = list(emb.shape)
            if st["pass"] == "free":
                rec["embeds"] = emb.to(torch.bfloat16).clone()
        except Exception as e:  # noqa: BLE001
            info["embeds_error"] = repr(e)[:200]
            emb = None
        if st.get("cpu") and nc:
            cpu_cond = st["cpu"][0]["x"][0][:nc].float()
            info["cond_pcc_cpu"] = round(_pcc(video_rows[:nc], cpu_cond), 6)
            if st["pass"] in ("fedc", "fede"):
                if info["cond_pcc_cpu"] > 0.9:
                    video_rows = video_rows.clone()
                    video_rows[:nc] = cpu_cond.to(video_rows.dtype)
                    info["cond"] = "cpu"
                else:
                    info["cond"] = "own (layout differs)"
        if st["pass"] == "fede":
            cpu_emb = torch.load(CPU / "embeds.pt", map_location="cpu", weights_only=True).float()
            if emb is not None and list(cpu_emb.shape) == list(emb.shape):
                info["embeds_pcc_cpu"] = round(_pcc(emb, cpu_emb), 6)
                prompt_embeds = pm.bf16_tensor(cpu_emb, device=pipeline.mesh_device)
                info["embeds_fed"] = "cpu"
            else:
                info["embeds_fed"] = f"own (cpu shape {list(cpu_emb.shape)})"
        _append(info)
        return dn0(tr, layout, prompt_embeds, video_rows, audio_rows, scheduler, audio_scheduler, *a, **k)

    def decode_video(vae, rows, nlf, lh, lw, cond, *a, **k):
        if st.get("on"):
            try:
                host = (rows if isinstance(rows, torch.Tensor) else pm.local_device_to_torch(rows)).detach().float()
                host = host.reshape(-1, st["c"])
                st["rec"]["final"] = host[-st["nv"] :].to(torch.bfloat16).clone()
                st["rec"]["final_info"] = {"rows": list(host.shape), "nlf": int(nlf), "lh": int(lh), "lw": int(lw), "cond": int(cond)}
            except Exception as e:  # noqa: BLE001  the clip still counts
                _append({"kind": "rows-failed", "what": "video", "error": repr(e)[:300]})
        return decv0(vae, rows, nlf, lh, lw, cond, *a, **k)

    def decode_audio(decoder, rows, n, cond=0, *a, **k):
        if st.get("on"):
            try:
                host = (rows if isinstance(rows, torch.Tensor) else pm.local_device_to_torch(rows)).detach().float()
                st["rec"]["finala"] = host.reshape(-1, st["ca"])[-st["na"] :].to(torch.bfloat16).clone()
            except Exception as e:  # noqa: BLE001
                _append({"kind": "rows-failed", "what": "audio", "error": repr(e)[:300]})
        return deca0(decoder, rows, n, cond, *a, **k)

    object.__setattr__(transformer, "forward", forward)
    pipeline._before_step, pipeline._denoise = before_step, denoise
    pipeline._decode_video, pipeline._decode_audio = decode_video, decode_audio


def _run(mesh_device):
    ROOT.mkdir(parents=True, exist_ok=True)
    pipeline = pt.MiniMaxH3TurboPipeline.create_pipeline(
        lora_path=LORA,
        lora_strength=1.0,
        mesh_device=mesh_device,
        weights_dir=weights_dir("text_encoder", "vae", "audio_vae"),
        task=TASK,
        vae_output_type="yuv420",
        warmup=False,
        dit_fsdp=False,
    )
    transformer = pipeline._prepare_transformer()
    keys = ("MINIMAX_H3_DYNAMIC_LENGTH", "LTX_TRACED", "H3_SOL_ATTN", "MINIMAX_H3_LOWRES_STEPS", "MINIMAX_H3_VIDEO_SHIFT")
    keys += ("MINIMAX_H3_AUDIO_SHIFT", "MINIMAX_H3_ADALN_PRECOMPUTE", "MINIMAX_H3_ADALN_MIXED_TILES")
    keys += ("MINIMAX_H3_FOLD_NORM_WEIGHT", "MINIMAX_H3_PROMPT_REUSE", "MINIMAX_H3_KEYFRAME_REUSE", "MINIMAX_H3_AGMM_MODE")
    keys += ("MINIMAX_H3_QKV_MM_FIDELITY", "MINIMAX_H3_FF_UP_MM_FIDELITY", "MINIMAX_H3_SDPA_MM_FIDELITY", "MINIMAX_H3_SAMPLER")
    _append(
        {
            "kind": "pipeline",
            "lora": Path(LORA).name,
            "passes": PASSES,
            "trace_audio": pipeline.trace_audio,
            "trace_denoise": pipeline.trace_denoise,
            "adaln_precompute": getattr(pipeline, "_adaln_precompute", None),
            "env": {k: os.environ.get(k) for k in keys},
        }
    )
    if pipeline.trace_denoise:
        raise RuntimeError("the denoise loop is traced: the per-forward reads do not see its forwards")
    first, last = _refs()
    if REQ == "a44":
        prompt = (IN / "a44" / "prompt.txt").read_text().split("Generated video:", 1)[-1].strip()
        seed = 44
        kwargs = {"references": [MiniMaxH3Reference(image=first, anchor="first"), MiniMaxH3Reference(image=last, anchor="last")]}
        _a44_noise()
    else:
        prompt = (IN / "prompt.txt").read_text().strip()
        seed = 42
        kwargs = {"image": first, "last_image": last}
    st = {"on": False}
    if CPU is not None and (CPU / "forward00.pt").exists():
        st["cpu"] = [torch.load(CPU / f"forward{k:02d}.pt", map_location="cpu", weights_only=True) for k in range(4)]
    _hooks(pipeline, transformer, st)
    for p in PASSES:
        if (ROOT / "stop").exists():
            break
        if DEADLINE and DEADLINE - time.time() < 60:
            _append({"kind": "pass-skipped", "pass": p, "why": "under 60 s left"})
            break
        if p != "free" and "cpu" not in st:
            _append({"kind": "pass-skipped", "pass": p, "why": "no CPU files"})
            continue
        st.update({"pass": p, "on": True, "rec": {"v": [], "va": [], "x": [], "xa": []}})
        try:
            result = pipeline(prompt, seed=seed, num_inference_steps=5, num_frames=FRAMES, height=H, width=W, **kwargs)
        except Exception as exc:  # noqa: BLE001
            if p == "free":
                raise
            _append({"kind": "pass-failed", "pass": p, "error": f"{type(exc).__name__}: {str(exc)[:400]}"})
            logger.error("T1917 PASS FAILED\n" + traceback.format_exc()[-2500:])
            break
        finally:
            st["on"] = False
        rec = st["rec"]
        torch.save(rec, ROOT / f"{p}-{ARM}.pt")
        row = {"kind": "pass", "pass": p, "forwards": len(rec["v"]), "final": "final" in rec, "finala": "finala" in rec}
        if "cpu" in st and len(rec["x"]) > 0:
            row["noise_pcc_cpu"] = round(_pcc(rec["x"][0], st["cpu"][0]["x"][0][st["nc"] :]), 6)
            row["v0_pcc_cpu"] = round(_pcc(rec["v"][0], st["cpu"][0]["v"][0][st["nc"] :]), 6)
        if p == "free":
            frames = np.asarray(result.video)
            np.save(ROOT / f"frames-{ARM}.npy", frames)
            row["frames_shape"] = list(frames.shape)
        _append(row)
        if p == "free":
            (ROOT / f"done-{ARM}").touch()


@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t1917(mesh_device):
    signal.signal(signal.SIGTERM, lambda *_: (ROOT / "stop").touch())
    try:
        _run(mesh_device)
    except Exception as exc:  # noqa: BLE001
        _append({"kind": "failed", "error": f"{type(exc).__name__}: {str(exc)[:400]}"})
        logger.error("T1917 FAILED\n" + traceback.format_exc()[-3000:])
        (ROOT / f"failed-{ARM}").touch()
        raise
