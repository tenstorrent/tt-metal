"""t1917: the LightX2V job of task 1542's float32 CPU run on the device, read after each forward.

Passes (T1917_PASSES, each one pipeline call in the same process; the set-up is forward-first unless `first` leads):
  free   the device runs alone; saved per forward k: its input rows, the model output, and the rows handed to the decodes
  first  free under the capture-first set-up of drive1908.py (T1908_SETUP=first, its lines 423-433): the sound decode
         is warmed and its traces captured after the model load and before the first forward. Only as the first pass;
         every later pass of the process then runs on that set-up too (its rows say so: "setup"). Saved with the keys
         of free as first-<arm>.pt and frames-first-<arm>.npy.
  fed    before forward k the device's target rows and sound rows are replaced with the CPU run's input to its forward k
         (forwardNN.pt of ref1542.py: x, xa); the device keeps its own condition rows and prompt embeddings
  fedc   fed, and the condition rows are the CPU run's as well (only when the device's own agree in layout: PCC > 0.9)
  fede   fedc, and the prompt embeddings are the CPU run's (T1917_CPU/embeds.pt, a plain tensor [1, n, 5120]) on the
         device's true prompt rows [0, n); the padded rows after them stay the device's own
Requests (T1917_REQ): a44 (task 1524's arm lxr-fl: ref2va, first + last anchored, seed 44, noise by name) and
fl (t2va, image= / last_image=, seed 42, the pipeline's own noise; its files are T1917_FL_PROMPT, T1917_FL_FIRST and
T1917_FL_LAST under T1917_IN, by default prompt.txt, first.jpg, last.jpg; the prompt file is used whole, stripped).
Every pass prints "PROMPT_LEN true=<n> padded=<m>" (the prompt's token rows and the rows the device padded them to)
and, with embeds.pt at hand, "EMBEDS_PCC <value> rows=<n>" (the device's own embeddings against the CPU's on rows [0, n)).
Hooks live here; nothing in the tree changes. The seconds in the rows (load_s, s) size the next job: they measure nothing.

drive1917e.py (run 7596) is drive1917.py for two more cells, with these differences:
  T1917_MODEL  lx (the LightX2V adapter folded in, as before) or v1t (the served ErosMax file: the plain pipeline with
               serving's load keys in the job's environment, its weights read from the cache or the job fails, and
               serving's dense ladder, as tt-project/t1886/orig/drive1856.py builds it)
  T1917_REQ    eros: fl (image= / last_image=, seed 42) with serving's request keys of the stream recipe (STREAM below)
               put in the environment right before each pipeline call
  CPU files    the forwardNN.pt that exist (fl243 and eros have forward00.pt only): a fed pass feeds the CPU's input at
               the forwards that have a file and leaves the device's own at the later ones
  two passes   a request that calls _denoise more than once (small pass, full pass, refine) is recorded and fed in its
               first _denoise call only; `final` is kept only when the request had one _denoise call. In fede the CPU's
               prompt rows are lent to a first-stage call (the pipeline keeps its own tensor for the later stages).
  deadline     no new forward starts with under T1917_STEP_MARGIN s (45) to T1917_DEADLINE: the pass ends there by
               itself, what it recorded is saved as cut-<pass>-<arm>.pt, and no later pass runs.
  fed passes   with T1917_STOP_FED=1 (the default) a fed pass whose CPU files end before its forwards do ends by itself
               after the fed forwards (the device runs nothing the read does not use); it is saved under its own name,
               and no later pass runs in the process: such a pass goes last.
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
MODEL = os.environ.get("T1917_MODEL", "lx")
STEP_MARGIN = float(os.environ.get("T1917_STEP_MARGIN", "45"))
STOP_FED = os.environ.get("T1917_STOP_FED", "1") == "1"
# serving's request keys of the ErosMax stream recipe (4 small + 2 full): TWO_PASS_ENV and MINIMAX_H3_LOWRES_STEPS of
# tt-project/t1886/orig/drive1856.py:143-219, the keyframe key of R5-PLAN.md, prompt reuse off as that driver sets it
STREAM = {
    "MINIMAX_H3_PROMPT_KEYFRAMES": "0",
    "MINIMAX_H3_SAMPLER": "lcm",
    "MINIMAX_H3_LOWRES_SCALE": "2/3",
    "MINIMAX_H3_LOWRES_UPSCALE": "learned",
    "MINIMAX_H3_REFINE_STEPS": "2",
    "MINIMAX_H3_LOWRES_STEPS": "4",
    "MINIMAX_H3_PROMPT_REUSE": "0",
}
H3_BUCKET_STEP, H3_DENSE_TOP = 2048, 131072


class _Deadline(Exception):
    """Raised between forwards when the job's time is nearly over: the pass ends there by itself."""


class _FedDone(Exception):
    """Raised before the first forward that has no CPU file, in a fed pass: the read needs nothing after it."""
PASSES = [p for p in os.environ.get("T1917_PASSES", "free").split(",") if p]
CPU = Path(os.environ["T1917_CPU"]) if os.environ.get("T1917_CPU") else None
FRAMES = int(os.environ.get("T1917_FRAMES", "243"))
DEADLINE = float(os.environ.get("T1917_DEADLINE", "0"))
H, W = 768, 1344
TASK = "ref2va" if REQ == "a44" else "t2va"
FL = {k: os.environ.get("T1917_FL_" + k.upper()) or d for k, d in (("prompt", "prompt.txt"), ("first", "first.jpg"), ("last", "last.jpg"))}
OWN = ("free", "first")  # the passes that run on the device's own input
KNOWN = OWN + ("fed", "fedc", "fede")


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


def _files():
    """prompt, first picture, last picture of the request (an absolute T1917_FL_* name stands as it is)."""
    if REQ == "a44":
        return [IN / "a44" / n for n in ("prompt.txt", "first.jpg", "last.jpg")]
    return [IN / FL[k] for k in ("prompt", "first", "last")]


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


def _guard_cache():
    """tt-project/t1886/orig/drive1856.py's guard: the served file's weights load from the cache or the job fails."""
    load0 = pm.cache.load_model

    def load(tt_model, **kw):
        sub, get0 = str(kw.get("subfolder", "")), kw.get("get_torch_state_dict")
        if not (sub.startswith("transformer") or sub.startswith("comfy_pruned")) or get0 is None or tt_model.is_loaded():
            return load0(tt_model, **kw)

        def get():
            raise RuntimeError(f"the cached weights of {sub} did not load as a cache hit: nothing converted, nothing written")

        kw["get_torch_state_dict"] = get
        kw["create_cache"] = False
        return load0(tt_model, **kw)

    pm.cache.load_model = load


def _served_ladder(pipeline):
    """Serving's dense ladder (served_ladder of tt-project/t1886/orig/drive1856.py:439): what it did, as a row part."""
    ladder, sp = getattr(pipeline, "bucket_ladder", None), getattr(pipeline, "sp_factor", None)
    step = H3_BUCKET_STEP
    if (
        not ladder
        or not isinstance(sp, int)
        or getattr(pipeline, "trace_denoise", False)
        or not getattr(pipeline, "bucket_denoise", False)
        or getattr(pipeline, "dynamic_length", False)
        or step % (sp * 32)
    ):
        return {"applied": False, "rungs": len(ladder) if ladder else 0}
    top = min(H3_DENSE_TOP, ladder[-1])
    extra = {r for r in range(step * -(-ladder[0] // step), top + 1, step)} - set(ladder)
    if extra:
        pipeline.bucket_ladder = tuple(sorted(set(ladder) | extra))
    return {"applied": True, "added": len(extra), "rungs": len(pipeline.bucket_ladder)}


def _hooks(pipeline, transformer, st):
    """st: pass, on, rec, cpu (the CPU run's forward files), and the row counts the denoise wrapper fills in."""
    fwd0, bs0, dn0 = transformer.forward, pipeline._before_step, pipeline._denoise
    decv0, deca0 = pipeline._decode_video, pipeline._decode_audio

    def forward(*a, **k):
        out = fwd0(*a, **k)
        if st.get("on") and st.get("live"):  # the model output, read before the sampler scales it in place
            v, va = out
            st["rec"]["v"].append(_host(v, st["c"], st["nv"]))
            st["rec"]["va"].append(_host(va, st["ca"], st["na"]))
        return out

    def before_step(tr, i):
        bs0(tr, i)
        if not st.get("on"):
            return
        if DEADLINE and DEADLINE - time.time() < STEP_MARGIN:
            raise _Deadline(f"{DEADLINE - time.time():.0f} s left before forward {i + 1} of _denoise call {st.get('calls')}")
        if not st.get("live"):
            return
        rec = st["rec"]
        # what the device holds: its input to forward i (free), the latent after the fed-in step i - 1 (fed passes)
        rec["x"].append(_host(pipeline._tt_video.value, st["c"], st["nv"]))
        rec["xa"].append(_host(pipeline._tt_audio.value, st["ca"], st["na"]))
        if st["pass"].startswith("fed") and i >= len(st["cpu"]) and STOP_FED:
            raise _FedDone(f"forwards 1-{i} were fed; the CPU run has no file for forward {i + 1}")
        if st["pass"].startswith("fed") and i < len(st["cpu"]):
            rec["fed_forwards"] = i + 1
            cpu = st["cpu"][i]
            for held, rows in ((pipeline._tt_video, cpu["x"][0][st["nc"] :]), (pipeline._tt_audio, cpu["xa"][0])):
                cap = int(held.value.shape[2])
                held.update(
                    pipeline._pad_host_rows(rows.float(), cap).reshape(1, 1, cap, -1),
                    traced=False,
                    dtype=ttnn.bfloat16,
                    device=pipeline.mesh_device,
                )
            # the check that the feed took (run 7630): the held rows read back from the device after the feed, against
            # the CPU's rows as bfloat16. rec["x"] above is taken before the feed, so it cannot show this.
            try:
                chk = {"forward": i + 1}
                for name, held, rows, ch, n in (
                    ("video", pipeline._tt_video, cpu["x"][0][st["nc"] :], st["c"], st["nv"]),
                    ("sound", pipeline._tt_audio, cpu["xa"][0], st["ca"], st["na"]),
                ):
                    got = _host(held.value, ch, n)
                    want = rows.detach().float().reshape(-1, ch)[:n].to(torch.bfloat16).cpu()
                    d = got.double() - want.double()
                    chk[name] = {
                        "pcc": round(_pcc(got, want), 6),
                        "rel_rms": round(float(d.norm() / (want.double().norm() + 1e-30)), 6),
                        "equal": bool(torch.equal(got, want)),
                        "rows": int(got.shape[0]),
                        "sha_held": _tsha(got),
                        "sha_cpu": _tsha(want),
                    }
                rec.setdefault("fed_check", []).append(chk)
            except Exception as exc:  # noqa: BLE001  the pass counts without the check
                rec.setdefault("fed_check", []).append({"forward": i + 1, "error": repr(exc)[:200]})

    def denoise(tr, layout, prompt_embeds, video_rows, audio_rows, scheduler, audio_scheduler, *a, **k):
        if not st.get("on"):
            return dn0(tr, layout, prompt_embeds, video_rows, audio_rows, scheduler, audio_scheduler, *a, **k)
        st["calls"] = st.get("calls", 0) + 1
        staged = bool(k.get("first_stage") or (len(a) > 2 and a[2]) or k.get("keep_prompt"))
        if st["calls"] > 1:  # a later stage of the same request: not recorded, not fed
            shape = [list(video_rows.shape), list(audio_rows.shape)]
            _append({"kind": "denoise-later", "pass": st["pass"], "call": st["calls"], "rows": shape, "staged": staged})
            return dn0(tr, layout, prompt_embeds, video_rows, audio_rows, scheduler, audio_scheduler, *a, **k)
        nc, nca = int(layout.num_condition_video_rows), int(layout.num_condition_audio_rows)
        st.update(nc=nc, nv=int(video_rows.shape[0]) - nc, c=int(video_rows.shape[-1]))
        st.update(na=int(audio_rows.shape[0]) - nca, ca=int(audio_rows.shape[-1]))
        rec, info = st["rec"], {"nc": nc, "nca": nca, "nv": st["nv"], "na": st["na"]}
        head = {"kind": "denoise", "pass": st["pass"], "setup": st["setup"], "staged": staged}
        info["rows"] = [list(video_rows.shape), list(audio_rows.shape)]
        try:  # the prompt's own token rows: what _denoise reads as l_len
            n_true = int(layout.text_indices.shape[0])
        except Exception as e:  # noqa: BLE001
            n_true, head["l_len_error"] = None, repr(e)[:200]
        try:
            info["video_coef"] = [float(scheduler.step_coefficient(i)) for i in range(4)]
            info["audio_coef"] = [float(audio_scheduler.step_coefficient(i)) for i in range(4)]
        except Exception as e:  # noqa: BLE001
            info["coef_error"] = repr(e)[:200]
        rec["cond"] = video_rows[:nc].detach().float().to(torch.bfloat16).clone()
        try:
            emb = pm.local_device_to_torch(prompt_embeds).detach().float()
            info["embeds"] = list(emb.shape)
            if st["pass"] in OWN:
                rec["embeds"] = emb.to(torch.bfloat16).clone()
        except Exception as e:  # noqa: BLE001
            info["embeds_error"] = repr(e)[:200]
            emb = None
        try:
            padded = int(emb.shape[1] if emb is not None else prompt_embeds.shape[1])
        except Exception:  # noqa: BLE001
            padded = None
        head.update(l_len=n_true, padded=padded)
        rec["prompt_len"] = {"true": n_true, "padded": padded}
        print(f"\nPROMPT_LEN true={n_true} padded={padded} arm={ARM} pass={st['pass']}", flush=True)
        ce = st.get("cpu_emb")  # the CPU run's embeddings, [n, 5120]
        if ce is None or emb is None or not n_true:
            print(f"\nEMBEDS_PCC not read ({st.get('cpu_emb_why', 'no device read')}) arm={ARM} pass={st['pass']}", flush=True)
        else:
            rows = min(n_true, int(ce.shape[0]))
            val = _pcc(emb.reshape(-1, emb.shape[-1])[:rows], ce[:rows])
            head.update(embeds_pcc_cpu=round(val, 6), embeds_rows=rows)
            note = "" if int(ce.shape[0]) == n_true else f" (lengths differ: device {n_true}, cpu {int(ce.shape[0])})"
            print(f"\nEMBEDS_PCC {val:.6f} rows={rows}{note} arm={ARM} pass={st['pass']}", flush=True)
        if st.get("cpu"):
            info["cpu_rows"] = [list(st["cpu"][0]["x"].shape), list(st["cpu"][0]["xa"].shape)]
            if info["cpu_rows"][0][1] != nc + st["nv"] or info["cpu_rows"][1][1] not in (st["na"], st["na"] + nca):
                if st["pass"] not in OWN:
                    raise RuntimeError(f"the CPU files hold rows {info['cpu_rows']}, the device {nc} + {st['nv']} and {st['na']}")
                info["cpu_rows_differ"] = True
        if st.get("cpu") and nc and not info.get("cpu_rows_differ"):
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
            if ce is None or emb is None or not n_true:
                head["embeds_fed"] = "own (no CPU embeddings, or the device's were not read)"
            elif emb.dim() != 3 or int(emb.shape[0]) != 1 or int(ce.shape[0]) != n_true or ce.shape[1] != emb.shape[2]:
                head["embeds_fed"] = f"own (cpu {list(ce.shape)}, device true rows {n_true} of {list(emb.shape)})"
            elif k.get("stage") is not None:
                head["embeds_fed"] = "own (the caller reads its prompt tensor again after this stage)"
            elif staged:
                # _denoise does not free the prompt tensor of a first stage: the caller hands it to the later stages.
                # The fed copy is lent to this call alone and freed after the pipeline call (st["lent"]).
                fed = emb.clone()
                fed[0, :n_true] = ce
                prompt_embeds = pm.bf16_tensor(fed, device=pipeline.mesh_device)
                st.setdefault("lent", []).append(prompt_embeds)
                head["embeds_fed"] = f"cpu rows 0-{n_true - 1}, the device's own after (lent to the first stage)"
            else:
                # the device's padded tensor with its true rows replaced; the pipeline's own upload form (prompt reuse).
                # The device's own tensor is freed first, as _denoise would free it: the copy takes its place.
                fed = emb.clone()
                fed[0, :n_true] = ce
                ttnn.deallocate(prompt_embeds)
                prompt_embeds = pm.bf16_tensor(fed, device=pipeline.mesh_device)
                head["embeds_fed"] = f"cpu rows 0-{n_true - 1}, the device's own after"
        _append({**head, **info})
        st["live"] = True
        try:
            return dn0(tr, layout, prompt_embeds, video_rows, audio_rows, scheduler, audio_scheduler, *a, **k)
        finally:
            st["live"] = False

    def decode_video(vae, rows, nlf, lh, lw, cond, *a, **k):
        if st.get("on") and st.get("calls") == 1:
            try:
                host = (rows if isinstance(rows, torch.Tensor) else pm.local_device_to_torch(rows)).detach().float()
                host = host.reshape(-1, st["c"])
                st["rec"]["final"] = host[-st["nv"] :].to(torch.bfloat16).clone()
                st["rec"]["final_info"] = {"rows": list(host.shape), "nlf": int(nlf), "lh": int(lh), "lw": int(lw), "cond": int(cond)}
            except Exception as e:  # noqa: BLE001  the clip still counts
                _append({"kind": "rows-failed", "what": "video", "error": repr(e)[:300]})
        return decv0(vae, rows, nlf, lh, lw, cond, *a, **k)

    def decode_audio(decoder, rows, n, cond=0, *a, **k):
        if st.get("on") and st.get("calls") == 1:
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
    odd = [p for p in PASSES if p not in KNOWN]
    if odd or "first" in PASSES[1:]:
        raise RuntimeError(f"passes {PASSES}: unknown {odd}; first sets the process up and can only lead")
    t0 = time.perf_counter()
    ladder = None
    if MODEL == "v1t":
        _guard_cache()
        pipeline = pm.MiniMaxH3Pipeline.create_pipeline(
            mesh_device=mesh_device,
            weights_dir=weights_dir("transformer", "text_encoder", "vae", "audio_vae"),
            task=TASK,
            vae_output_type="yuv420",
            warmup=False,
        )
        ladder = _served_ladder(pipeline)
    elif MODEL == "lx":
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
    else:
        raise RuntimeError(f"T1917_MODEL {MODEL}: lx or v1t")
    transformer = pipeline._prepare_transformer()
    keys = ("MINIMAX_H3_DYNAMIC_LENGTH", "LTX_TRACED", "H3_SOL_ATTN", "MINIMAX_H3_LOWRES_STEPS", "MINIMAX_H3_VIDEO_SHIFT")
    keys += ("MINIMAX_H3_AUDIO_SHIFT", "MINIMAX_H3_ADALN_PRECOMPUTE", "MINIMAX_H3_ADALN_MIXED_TILES")
    keys += ("MINIMAX_H3_FOLD_NORM_WEIGHT", "MINIMAX_H3_PROMPT_REUSE", "MINIMAX_H3_KEYFRAME_REUSE", "MINIMAX_H3_AGMM_MODE")
    keys += ("MINIMAX_H3_QKV_MM_FIDELITY", "MINIMAX_H3_FF_UP_MM_FIDELITY", "MINIMAX_H3_SDPA_MM_FIDELITY", "MINIMAX_H3_SAMPLER")
    keys += ("H3_TRANSFORMER_LAYOUT", "H3_VAE_TILE_OVERLAP", "MINIMAX_H3_LOWRES_UPSCALER", "TT_DIT_HOST_WEIGHT_CACHE")
    _append(
        {
            "kind": "pipeline",
            "model": MODEL,
            "lora": Path(LORA).name if MODEL == "lx" else None,
            "file": Path(os.environ.get("H3_TRANSFORMER_FILE", "")).name or None,
            "ladder": ladder,
            "bucket_denoise": getattr(pipeline, "bucket_denoise", None),
            "dynamic_length": getattr(pipeline, "dynamic_length", None),
            "shift": [str(getattr(pipeline, n, None)) for n in ("video_shift", "audio_shift")],
            "request_env": STREAM if REQ == "eros" else None,
            "passes": PASSES,
            "load_s": round(time.perf_counter() - t0, 1),
            "trace_audio": pipeline.trace_audio,
            "trace_denoise": pipeline.trace_denoise,
            "adaln_precompute": getattr(pipeline, "_adaln_precompute", None),
            "env": {k: os.environ.get(k) for k in keys},
        }
    )
    if pipeline.trace_denoise:
        raise RuntimeError("the denoise loop is traced: the per-forward reads do not see its forwards")
    files = _files()
    first, last = (Image.open(f).convert("RGB") for f in files[1:])
    if REQ == "a44":
        prompt = files[0].read_text().split("Generated video:", 1)[-1].strip()
        seed = 44
        kwargs = {"references": [MiniMaxH3Reference(image=first, anchor="first"), MiniMaxH3Reference(image=last, anchor="last")]}
        _a44_noise()
    else:
        prompt = files[0].read_text().strip()
        seed = 42
        kwargs = {"image": first, "last_image": last}
    _append(
        {
            "kind": "request",
            "seed": seed,
            "files": [f.name for f in files],
            "prompt_chars": len(prompt),
            "prompt_sha": hashlib.sha256(prompt.encode()).hexdigest()[:16],
            "pictures": [list(first.size), list(last.size)],
        }
    )
    st = {"on": False, "setup": "forward-first", "cpu_emb_why": "no embeds.pt"}
    if CPU is not None and (CPU / "forward00.pt").exists():
        have = [k for k in range(4) if (CPU / f"forward{k:02d}.pt").exists()]
        have = have[: next((i for i, k in enumerate(have) if k != i), len(have))]  # forward 1 on, with no gap
        st["cpu"] = [torch.load(CPU / f"forward{k:02d}.pt", map_location="cpu", weights_only=True) for k in have]
        _append({"kind": "cpu-files", "folder": CPU.name, "forwards": len(have)})
    if CPU is not None and (CPU / "embeds.pt").exists():
        try:
            cpu_emb = torch.load(CPU / "embeds.pt", map_location="cpu", weights_only=True).float()
            st["cpu_emb"] = cpu_emb.reshape(-1, cpu_emb.shape[-1])
        except Exception as e:  # noqa: BLE001  the passes that do not feed it still count
            st["cpu_emb_why"] = "embeds.pt did not load: " + repr(e)[:160]
    _hooks(pipeline, transformer, st)
    if PASSES[:1] == ["first"]:
        if not pipeline.trace_audio:
            _append({"kind": "pass-skipped", "pass": "first", "why": "trace_audio is off: there is nothing to capture first"})
            PASSES.remove("first")
        else:
            # drive1908.py's capture-first set-up (T1908_SETUP=first, lines 423-433): no other key differs
            t1 = time.perf_counter()
            trace_audio = pipeline.trace_audio
            pipeline._warming_audio_trace = True
            pipeline.trace_audio = False
            try:
                pipeline._warm_audio_decode()
                pipeline._capture_audio(True)
            finally:
                pipeline.trace_audio = trace_audio
                pipeline._warming_audio_trace = False
            st["setup"] = "capture-first"
            _append({"kind": "traces", "setup": st["setup"], "s": round(time.perf_counter() - t1, 1)})
    for p in list(PASSES):
        if (ROOT / "stop").exists():
            break
        if DEADLINE and DEADLINE - time.time() < 60:
            _append({"kind": "pass-skipped", "pass": p, "why": "under 60 s left"})
            break
        if p not in OWN and "cpu" not in st:
            _append({"kind": "pass-skipped", "pass": p, "why": "no CPU files"})
            continue
        if p == "fede" and "cpu_emb" not in st:
            _append({"kind": "pass-skipped", "pass": p, "why": st["cpu_emb_why"]})
            continue
        st.update({"pass": p, "on": True, "live": False, "calls": 0})
        st["rec"] = {"v": [], "va": [], "x": [], "xa": [], "setup": st["setup"]}
        if REQ == "eros":
            os.environ.update(STREAM)
        t1 = time.perf_counter()
        cut = ended = None
        try:
            result = pipeline(prompt, seed=seed, num_inference_steps=5, num_frames=FRAMES, height=H, width=W, **kwargs)
        except _Deadline as exc:  # between two forwards: what the pass recorded so far is kept, nothing more runs
            cut = str(exc)
        except _FedDone as exc:
            ended = str(exc)
        except Exception as exc:  # noqa: BLE001
            if p in OWN:
                raise
            _append({"kind": "pass-failed", "pass": p, "error": f"{type(exc).__name__}: {str(exc)[:400]}"})
            logger.error("T1917 PASS FAILED\n" + traceback.format_exc()[-2500:])
            break
        finally:
            st["on"] = False
            for t in st.pop("lent", []):
                try:
                    ttnn.deallocate(t)
                except Exception as exc:  # noqa: BLE001
                    _append({"kind": "lent-not-freed", "error": repr(exc)[:200]})
        rec = st["rec"]
        rec["denoise_calls"] = st["calls"]
        torch.save(rec, ROOT / (f"cut-{p}-{ARM}.pt" if cut else f"{p}-{ARM}.pt"))
        row = {"kind": "pass-cut" if cut else "pass", "pass": p, "setup": st["setup"], "s": round(time.perf_counter() - t1, 1)}
        row.update(forwards=len(rec["v"]), final="final" in rec, finala="finala" in rec, denoise_calls=st["calls"])
        row["fed_forwards"] = rec.get("fed_forwards", 0)
        if rec.get("fed_check"):
            row["fed_check"] = rec["fed_check"]
        row["adaln_precompute_end"] = getattr(pipeline, "_adaln_precompute", None)
        if "cpu" in st and len(rec["x"]) > 0 and len(rec["v"]) > 0:
            try:
                row["noise_pcc_cpu"] = round(_pcc(rec["x"][0], st["cpu"][0]["x"][0][st["nc"] :]), 6)
                row["v0_pcc_cpu"] = round(_pcc(rec["v"][0], st["cpu"][0]["v"][0][st["nc"] :]), 6)
            except Exception as exc:  # noqa: BLE001  the saved pass counts without these two
                row["pcc_cpu_error"] = repr(exc)[:200]
        if cut or ended:
            row["why"] = cut or ended
            _append(row)
            (ROOT / (f"cut-{ARM}" if cut else f"done-{p}-{ARM}")).touch()
            break
        if p in OWN:
            frames = np.asarray(result.video)
            np.save(ROOT / (f"frames-{ARM}.npy" if p == "free" else f"frames-{p}-{ARM}.npy"), frames)
            row["frames_shape"] = list(frames.shape)
        _append(row)
        if p in OWN:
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
