# t1106 job driver, one model load with MINIMAX_H3_LOWRES_UPSCALER (run1106.sh labels `rows` and `land`).
#   Before any request, for each first-pass size (30x40 -> 48x64, 26x46 -> 48x84 and, again, 32x56 -> 48x84): the
#     whole net on the real first-pass latents of two scenes against the host upscaler's unchunked upscale of the same
#     latents (PCC, largest difference, call times, stage split); for the two new heights the device resize alone
#     against F.interpolate first.
#   rows: then the two-pass recipe as ONE request with upscale kind `learned` at 1024x768 (first pass 640x480, latent
#     30x40: hedgehog seed 42, alley seed 6), the request without any setting whose bytes task 1102 has, hedgehog at
#     1024x768 again (a steady time, its AdaLN rows still in the tables), task 1104's request at 1344x768 (latent
#     32x56, for its upscale time).
#   land (the landing head): the request without any setting, the learned request at 1024x768, then the audio trace
#     switched on as the serving worker's last warm request does it: the learned request again (it captures the
#     trace), again (it replays it) and the request without any setting (replay); last the alley request with the
#     host upscale of the same first pass swapped in for the device net (prep1106h.py; the shimmer table's
#     like-for-like row). Each upscale and each clip's bytes are checked against this task's job 990.
#   Last: the net once more at each size (its buffers after the traces).
# Every forward dense (H3_SOL_ATTN=0). A failed probe or request is a recorded row, never the job's end.
import hashlib
import json
import os
import re
import signal
import time
import traceback
import zlib
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from loguru import logger
from PIL import Image
from safetensors.torch import load_file

import ttnn
from models.tt_dit.models.vae.minimax_h3.latent_upscaler_minimax_h3 import chip_shapes
from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pm
from models.tt_dit.pipelines.minimax_h3 import policy
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir

ROOT = Path(os.environ["T1106_ROOT"])
DEADLINE = float(os.environ["T1106_DEADLINE"])
JOB = os.environ.get("T1106_JOB", "")
CLIPS = os.environ["T1106_CLIPS"]  # rows: ITEMS; land: LAND
CASES = json.loads(Path(os.environ["T1106_CASES"]).read_text())
assert not any(w in c["video_prompt"] for c in CASES.values() for w in ("Reference sheet", "Top Row", "Generated video:")), "sheet prompt"
REF = Path(os.environ["T1106_DATA"]) / "ref"
L94 = Path("/home/smarton/fasth3/data/t1094/out/ad0eadcc6592-v1tm025")  # task 1094's first-pass and host-upscaled latents
L01 = Path("/home/smarton/fasth3/data/t1101/out/ad0eadcc6592-v1tm025")  # task 1101's
FRAMES_DIR = {(1344, 768): Path("/home/smarton/fasth3/data/t1094/frames/1344x768"),
              (1024, 768): Path("/home/smarton/fasth3/data/t1101/frames/1024x768")}

FRAMES = 243
# first-pass latent: its target latent, the first-pass latent's file, the host's chunked and unchunked upscales of it
SIZES = {
    "30x40": ((48, 64), L01 / "p1-p4x640-fl-{}.safetensors", L01 / "up-l-p4x640-fl-{}.safetensors", "up-unchunked-p4x640-{}.safetensors"),
    "26x46": ((48, 84), L01 / "p1-p4x736-fl-{}.safetensors", L01 / "up-l-p4x736-fl-{}.safetensors", "up-unchunked-p4x736-{}.safetensors"),
    "32x56": ((48, 84), L94 / "p1-046-fl-{}.safetensors", L94 / "up-046-fl-{}.safetensors", "up-unchunked-{}.safetensors"),
}
TREE_4X8 = (18944, 20224, 21760, 23296, 25088, 26880, 28928, 31232, 33536, 36096, 38912, 41984, 45312, 48896, 52736,
            56832, 61184, 66048)
LADDER = tuple(sorted(set(TREE_4X8) | set(range(20480, 70000, 2048)) | {76800, 77824, 120320}))  # task 1094's and 1101's
SETTINGS = ("MINIMAX_H3_SAMPLER", "MINIMAX_H3_LOWRES_STEPS", "MINIMAX_H3_LOWRES_SCALE", "MINIMAX_H3_REFINE_STEPS",
            "MINIMAX_H3_REFINE_DENOISE", "MINIMAX_H3_LOWRES_UPSCALE")
L1024 = {"MINIMAX_H3_SAMPLER": "lcm", "MINIMAX_H3_LOWRES_STEPS": "4", "MINIMAX_H3_LOWRES_SCALE": "5/8",
         "MINIMAX_H3_REFINE_STEPS": "2", "MINIMAX_H3_LOWRES_UPSCALE": "learned"}
L1344 = {"MINIMAX_H3_SAMPLER": "lcm", "MINIMAX_H3_LOWRES_STEPS": "8", "MINIMAX_H3_LOWRES_SCALE": "2/3",
         "MINIMAX_H3_REFINE_STEPS": "3", "MINIMAX_H3_LOWRES_UPSCALE": "learned"}  # task 1104's request
# task 1102's job 933, tree 3c029caa2783; task 1104's jobs 951 and 955 too
CRC_1102 = {"d4-fl-c4-s42": "a851c9e3", "d4t-fl-c4-s42": "a851c9e3"}
R990 = Path(os.environ["T1106_DATA"]) / "rows"  # this task's job 990, head 1e65a37d3ef8
CRC_990 = dict.fromkeys(("2pl-1024-fl-c4-s42", "2plt-1024-fl-c4-s42", "2plt2-1024-fl-c4-s42"), "f393db19")
AS_990 = {**dict.fromkeys(CRC_990, "2pl-1024-fl-c4-s42"), "2ph-1024-fl-ca-s6": "2pl-1024-fl-ca-s6"}  # job 990's request
HOST_UP = {"2ph-1024-fl-ca-s6": "up-host-2pl-1024-fl-ca-s6.safetensors"}
UNTRACED = {"2plt-1024-fl-c4-s42": "2pl-1024-fl-c4-s42", "2plt2-1024-fl-c4-s42": "2pl-1024-fl-c4-s42", "d4t-fl-c4-s42": "d4-fl-c4-s42"}
# name, case, seed, (width, height), settings, low-res latent, mode. Mode "": the audio decode untraced, as the
# worker's warm requests; "traced": pipeline.trace_audio on, as its last warm request (the capture) and every served
# one (replays); "host": the host upscale of the same first pass returned in place of the device net's
ITEMS = [
    ("2pl-1024-fl-c4-s42", "4", 42, (1024, 768), L1024, "30x40", ""),
    ("2pl-1024-fl-ca-s6", "a", 6, (1024, 768), L1024, "30x40", ""),
    ("d4-fl-c4-s42", "4", 42, (1344, 768), {}, None, ""),
    ("2plr-1024-fl-c4-s42", "4", 42, (1024, 768), L1024, "30x40", ""),
    ("2pl-fl-c4-s42", "4", 42, (1344, 768), L1344, "32x56", ""),
]
LAND = [
    ("d4-fl-c4-s42", "4", 42, (1344, 768), {}, None, ""),
    ("2pl-1024-fl-c4-s42", "4", 42, (1024, 768), L1024, "30x40", ""),
    ("2plt-1024-fl-c4-s42", "4", 42, (1024, 768), L1024, "30x40", "traced"),
    ("2plt2-1024-fl-c4-s42", "4", 42, (1024, 768), L1024, "30x40", "traced"),
    ("d4t-fl-c4-s42", "4", 42, (1344, 768), {}, None, "traced"),
    ("2ph-1024-fl-ca-s6", "a", 6, (1024, 768), L1024, "30x40", "traced host"),
]
KEEP = ("packed sequence", "adaLN tables", "program cache misses", "denoise breakdown", "VAE decode profile",
        "device (dispatch)", "blend  ", "attention: ", "anchors=", "keyframe", "prompt encode", "ignored", "sampler",
        "low-res first", "refine pass", "learned latent upscale")


def _term(*_):
    raise KeyboardInterrupt("SIGTERM")


def _append(name, rec):
    with open(ROOT / name, "a") as f:
        f.write(json.dumps({"job": JOB, **rec}) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _numbers(profile):
    return {k: round(float(v), 4) for k, v in (profile or {}).items() if isinstance(v, (int, float, np.floating))}


def _latent(path):
    return load_file(str(path))["latent"].float()


def _against(got, want):
    a, b = got.double().flatten(), want.double().flatten()
    d, a0, b0 = (a - b), a - a.mean(), b - b.mean()
    return {"pcc": round(float((a0 @ b0) / (a0.norm() * b0.norm())), 6), "max_abs": round(float(d.abs().max()), 4),
            "rmse": round(float(d.pow(2).mean().sqrt()), 5), "ref_abs_max": round(float(b.abs().max()), 3),
            "ref_std": round(float(b.std()), 4)}


@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t1106_job(mesh_device):
    signal.signal(signal.SIGTERM, _term)
    ROOT.mkdir(parents=True, exist_ok=True)
    for m in ("stopped", "done"):
        (ROOT / m).unlink(missing_ok=True)
    for f in ROOT.glob("*.ok") if CLIPS == "land" else ():  # a retried landing job runs every request again, in one
        f.unlink()  # process: each traced request's programs are compiled before the trace is captured
    stopped, short = [], []
    switches = {k: v for k, v in sorted(os.environ.items()) if k.startswith(("MINIMAX_H3_", "H3_", "LTX_"))}
    assert {k: v for k, v in switches.items() if k.startswith("H3_SOL_")} == {"H3_SOL_ATTN": "0"}, switches
    assert not any(k in os.environ for k in SETTINGS), "a request setting is in the job's own environment"
    errors_file = ROOT / "errors.json"
    errors = json.loads(errors_file.read_text()) if errors_file.exists() else {}
    build = {}
    net_class = pm.LatentUpscaler

    def timed_build(*a, **kw):
        t = time.perf_counter()
        net = net_class(*a, **kw)
        build["s"] = round(time.perf_counter() - t, 3)
        return net

    pm.LatentUpscaler = timed_build
    t0 = time.perf_counter()
    pipeline = MiniMaxH3Pipeline.create_pipeline(
        mesh_device=mesh_device,
        weights_dir=weights_dir("transformer", "text_encoder", "vae", "audio_vae"),
        task="t2va",
        vae_output_type="yuv420",
        warmup=False,
        bucket_ladder=LADDER,
    )
    assert pipeline._lowres_weights() == policy.EROS_MAX_V1_TURBO_MYSTIC_025, pipeline._lowres_weights()
    assert (pipeline.video_shift, pipeline.audio_shift) == (12.0, 3.0)
    assert pipeline._pdd is None and pipeline._requested_sol_schedule() is None
    assert pipeline._latent_upscaler is not None
    pipeline._warming_audio_trace, pipeline.trace_audio = getattr(pipeline, "trace_audio", False), False  # as task 1094
    vae = pipeline._vae
    _append("setup.jsonl", {"kind": "load", "load_s": round(time.perf_counter() - t0, 3), "upscaler_build_s": build.get("s"),
                            "weights": pipeline._lowres_weights(), "transformer_file": str(pipeline.transformer_file),
                            "trace_denoise": pipeline.trace_denoise, "ladder": list(pipeline.bucket_ladder),
                            "switches": switches, "attention": "dense ring (H3_SOL_ATTN=0)", "clips": CLIPS})
    net = pipeline._latent_upscaler
    rows, cols = tuple(mesh_device.shape)
    seen = []

    def upload(x, whole):  # as the net's own: rows over the rows of chips (whole: all of them on each), frames over the columns
        mapper = ttnn.ShardTensor2dMesh(mesh_device, dims=(None if whole else 2, 1), mesh_shape=(rows, cols))
        return ttnn.from_torch(x.contiguous(), dtype=ttnn.bfloat16, device=mesh_device, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=mapper)

    def gather(x):
        chips = ttnn.get_device_tensors(x)
        return torch.cat([torch.cat([ttnn.to_torch(chips[i * cols + j]) for j in range(cols)], dim=1) for i in range(rows)], dim=2).float()

    def probe_row(rec, fn):
        try:
            out = fn(rec)
            rec["ok"] = True
        except Exception as e:  # noqa: BLE001 - a probe's failure is a row
            out = None
            rec.update(ok=False, error=f"{type(e).__name__}: {e}"[:1500], trace=traceback.format_exc()[-1500:])
        _append("results.jsonl", rec)
        logger.info(f"t1106 probe {json.dumps(rec)[:600]}")
        return out

    def resize_alone(name):
        def run(rec):
            (h, w), size = (int(v) for v in name.split("x")), SIZES[name][0]
            x = torch.randn(1, 72, h, w, 640, generator=torch.Generator().manual_seed(0))
            low, high, whole = chip_shapes(72, h, w, size, (rows, cols))
            rec.update(size=name, whole_rows=whole)
            got, times = None, []
            for _ in range(2):
                dev = upload(x, whole)
                ttnn.synchronize_device(mesh_device)
                t = time.perf_counter()
                y = net.resize(dev, low, high, whole)
                ttnn.synchronize_device(mesh_device)
                times.append(round(time.perf_counter() - t, 4))
                got = gather(y)
                del dev, y
            want = F.interpolate(x[0].permute(0, 3, 1, 2), size=size, mode="bilinear").permute(0, 2, 3, 1)[None]
            rec.update(first_s=times[0], steady_s=times[1], **_against(got, want))
        return run

    def whole_net(name, case, reps):
        def run(rec):
            size, low_file, chunked, unchunked = SIZES[name]
            low = _latent(str(low_file).format(case))
            rec.update(size=name, case=case, low_shape=list(low.shape), resize="device")
            times = []
            for _ in range(1 + reps):
                t = time.perf_counter()
                out = pipeline._learned_upscale(low, size)
                times.append(round(time.perf_counter() - t, 3))
            rec.update(first_call_s=times[0], call_s=times[1:], out_shape=list(out.shape), finite=bool(torch.isfinite(out).all()))
            rec["host_chunked"] = _against(out, _latent(str(chunked).format(case)))
            rec["host_unchunked"] = _against(out, _latent(REF / unchunked.format(case)))
            if CLIPS == "land":  # the landing head's net against job 990's, bit for bit
                rec["vs_job_990_max_abs"] = float((out - torch.from_numpy(np.load(R990 / f"dev-up-{name}-{case}.npy"))).abs().max())
            return out
        return run

    def split(name):  # one call with a device sync around each stage
        def run(rec):
            size, low_file = SIZES[name][:2]
            low, spans, names = _latent(str(low_file).format("c4-s42")), {}, ("bind", "_stage", "resize")

            def timed(key, fn):
                def call(*a, **kw):
                    ttnn.synchronize_device(mesh_device)
                    t = time.perf_counter()
                    out = fn(*a, **kw)
                    ttnn.synchronize_device(mesh_device)
                    spans.setdefault(key, []).append(round(time.perf_counter() - t, 4))
                    return out
                return call

            before = {n: net.__dict__.get(n) for n in names}
            try:
                for n in names:
                    object.__setattr__(net, n, timed(n, getattr(net, n)))
                t = time.perf_counter()
                pipeline._learned_upscale(low, size)
                total = time.perf_counter() - t
            finally:
                for n in names:
                    object.__delattr__(net, n) if before[n] is None else object.__setattr__(net, n, before[n])
            whole = chip_shapes(*low.shape[2:], size, (rows, cols))[2]
            t = time.perf_counter()
            dev = upload(F.pad(low[0].permute(1, 2, 3, 0), (0, 8))[None], whole)
            ttnn.synchronize_device(mesh_device)
            up = time.perf_counter() - t
            del dev
            parts = {"bind": spans["bind"][0], "blocks_low": spans["_stage"][0], "resize": spans["resize"][0],
                     "blocks_high": spans["_stage"][1], "upload_alone": round(up, 4)}
            parts["conv_in_tail_readback_host"] = round(total - sum(v for k, v in parts.items() if k != "upload_alone"), 4)
            rec.update(size=name, total_s=round(total, 4), parts_s=parts, resize="device")
        return run

    first = {}  # size -> the hedgehog upscale before any request
    try:
        for name in SIZES:
            if chip_shapes(72, *(int(v) for v in name.split("x")), SIZES[name][0], (rows, cols))[2]:
                probe_row({"probe": "resize alone"}, resize_alone(name))
            out = probe_row({"probe": "whole net, before any request"}, whole_net(name, "c4-s42", 3))
            if out is not None:
                first[name] = out
                if CLIPS == "rows":
                    np.save(ROOT / f"dev-up-{name}-c4-s42.npy", out.numpy())
                probe_row({"probe": "stage split"}, split(name))
                out = probe_row({"probe": "whole net, before any request"}, whole_net(name, "ca-s6", 2))
                if out is not None and CLIPS == "rows":
                    np.save(ROOT / f"dev-up-{name}-ca-s6.npy", out.numpy())
    except KeyboardInterrupt as e:
        stopped.append(f"stopped by a signal in the probes: {e}")
    inner = pipeline._learned_upscale

    def capture(latents, size):
        out = inner(latents, size)
        seen.append((latents.detach().float().cpu().clone(), out.detach().float().cpu().clone()))
        return out

    pipeline._learned_upscale = capture
    items = [i for i in (ITEMS if CLIPS == "rows" else LAND) if (i[5] in first if i[5] else True)]
    warm = set()

    def render(name, case, seed, size, settings, lowres, mode):
        width, height = size
        first_n = int(settings.get("MINIMAX_H3_LOWRES_STEPS", 4))
        refine = int(settings.get("MINIMAX_H3_REFINE_STEPS", 0))
        shape = (size, lowres)
        need = 14.0 + (first_n * 0.8 + refine * 2.0 if lowres else first_n * 2.0) * 1.05 + (0.0 if shape in warm else 45.0)
        if time.time() + need > DEADLINE:
            short.append(f"out of time before {name}: {DEADLINE - time.time():.0f} s left, needs about {need:.0f} s")
            return False
        marks, steps, lines = {}, [], []
        if "traced" in mode:
            if shape not in warm:
                raise RuntimeError("its sizes did not run before the audio trace: not run under a live trace")
            pipeline.trace_audio, pipeline._warming_audio_trace = True, False
        if "host" in mode:
            swap = _latent(REF / HOST_UP[name])

            def swapped(latents, target):
                assert tuple(target) == tuple(swap.shape[-2:]), (target, swap.shape)
                seen.append((latents.detach().float().cpu().clone(), swap.clone()))
                return swap.to(latents.dtype)

            pipeline._learned_upscale = swapped

        def on_event(event):
            now, k = time.perf_counter(), type(event).__name__
            if k == "DenoiseStep":
                steps.append(now)
            elif k in ("SectionStart", "SectionEnd"):
                marks.setdefault(event.name, []).append(now)

        sink = logger.add(lambda m: lines.append(m.record["message"][:300])
                          if any(k in m.record["message"] for k in KEEP) else None, level="INFO")
        keys = {}
        for k, n in (("image", 0), ("last_image", FRAMES - 1)):
            keys[k] = Image.open(FRAMES_DIR[size] / f"c{case}-s{seed}-f{n}.png").convert("RGB")
            assert keys[k].size == size, keys[k].size
        os.environ["MINIMAX_H3_PROMPT_REUSE"] = "0"
        os.environ.update(settings)
        vae.last_decode_profile = None
        seen.clear()
        load1 = round(os.getloadavg()[0], 1)
        error = out = None
        t = time.perf_counter()
        try:
            out = pipeline(CASES[case]["video_prompt"], seed=seed, on_event=on_event, num_inference_steps=first_n + 1,
                           num_frames=FRAMES, height=height, width=width, **keys)
        except Exception as e:  # noqa: BLE001 - recorded
            error = e
        finally:
            end = time.perf_counter()
            for k in SETTINGS:
                os.environ.pop(k, None)
            logger.remove(sink)
            pipeline._learned_upscale = capture
        start = marks.get("denoising", [t])[0]
        rec = {"name": name, "case": case, "seed": seed, "width": width, "height": height, "settings": settings,
               "num_inference_steps": first_n + 1, "first_forwards": first_n, "refine_forwards": refine,
               "upscaler_resident": True, "lowres": lowres, "mode": mode, "trace_audio": bool(pipeline.trace_audio),
               "resize": ("host upscale swapped in" if "host" in mode else "device") if lowres else None,
               "prompt_kind": "clean prompt", "prompt_head": CASES[case]["video_prompt"][:80],
               "prompt_sha256": hashlib.sha256(CASES[case]["video_prompt"].encode()).hexdigest()[:12],
               "attention": "dense ring (H3_SOL_ATTN=0)", "render_s": round(end - t, 3),
               "to_denoise_s": round(start - t, 3), "step_s": [round(y - x, 3) for x, y in zip([start, *steps], steps)],
               "sections_at": {n: [round(x - t, 3) for x in m] for n, m in marks.items()},
               "sections_s": {n: round(sum(m[1::2]) - sum(m[0::2]), 3) for n, m in marks.items() if len(m) % 2 == 0},
               "decode_profile": _numbers(getattr(vae, "last_decode_profile", None)), "load1": load1,
               "pst": time.strftime("%H:%M PST %m-%d", time.gmtime(time.time() - 8 * 3600)), "log": lines[:80]}
        misses = [x.split("misses:", 1)[1] for x in lines if "program cache misses" in x and "misses:" in x]
        rec["cache_misses"] = sum(int(n) for n in re.findall(r": (\d+)", misses[-1])) if misses else None
        if shape not in warm or rec["cache_misses"]:
            rec["not_steady"] = f"first request of its sizes in this job: {shape not in warm}, {rec['cache_misses']} cache misses"
        warm.add(shape)
        up = [re.search(r"learned latent upscale to \S+ ([\d.]+)s", x) for x in lines]
        rec["upscale_s"] = [float(m.group(1)) for m in up if m]
        new = [x for x in lines if "low-res first" in x or "refine pass" in x]
        if error is None and len(steps) != first_n + refine:
            error = AssertionError(f"{len(steps)} forwards, wanted {first_n} + {refine}")
        if error is None and lowres:
            want = (f"low-res first stage: {first_n} of {first_n} forwards at latent {lowres}", f"refine pass: {refine} forwards")
            if not all(any(w in x for x in new) for w in want):
                error = AssertionError(f"not the two-pass path: {new}")
        if error is None and lowres and len(seen) != 1:
            error = AssertionError(f"the learned upscaler ran {len(seen)} times in the request")
        if error is None and not lowres and (new or seen):
            error = AssertionError(f"a request without the settings took a new branch: {new} {len(seen)}")
        if error is not None:
            rec["error"] = f"{type(error).__name__}: {error}"[:800]
            errors[name] = errors.get(name, 0) + 1
            errors_file.write_text(json.dumps(errors))
        else:
            rec.update(sampling_rate=int(out.sampling_rate), fps=float(out.fps))
            frames = out.video.numpy() if hasattr(out.video, "numpy") else np.asarray(out.video)
            if CLIPS == "rows" or "host" in mode:
                frames.tofile(ROOT / f"{name}.yuv")
            rec["raw"] = {"shape": list(frames.shape), "dtype": str(frames.dtype)}
            rec["crc32"] = f"{zlib.crc32(memoryview(np.ascontiguousarray(frames)).cast('B')):08x}"
            if name in CRC_1102:
                rec["bytes_as_task_1102"] = rec["crc32"] == CRC_1102[name]
            if CLIPS == "land" and name in CRC_990:
                rec["bytes_as_job_990"] = rec["crc32"] == CRC_990[name]
            audio = out.audio[0].detach().cpu().float()
            np.save(ROOT / f"{name}.aud.npy", audio.numpy())
            if name in UNTRACED and (ROOT / f"{UNTRACED[name]}.aud.npy").exists():
                rec["audio_vs_untraced"] = _against(audio, torch.from_numpy(np.load(ROOT / f"{UNTRACED[name]}.aud.npy")))
            if seen:  # the request's own first-pass latent and its upscale, beside the two-call files of tasks 1094 and 1101
                low, high = seen[0]
                if CLIPS == "rows":
                    np.save(ROOT / f"{name}.low.npy", low.numpy())
                    np.save(ROOT / f"{name}.up.npy", high.numpy())
                elif name in AS_990:  # the same request in job 990: its first pass, and the device net's upscale of it
                    rec["first_pass_vs_job_990_max_abs"] = float((low - torch.from_numpy(np.load(R990 / f"{AS_990[name]}.low.npy"))).abs().max())
                    if "host" not in mode:
                        rec["upscaled_vs_job_990_max_abs"] = float((high - torch.from_numpy(np.load(R990 / f"{AS_990[name]}.up.npy"))).abs().max())
                key = f"c{case}-s{seed}"
                rec["first_pass_vs_two_call"] = _against(low, _latent(str(SIZES[lowres][1]).format(key)))
                rec["upscaled_vs_two_call_host"] = _against(high, _latent(str(SIZES[lowres][2]).format(key)))
            (ROOT / f"{name}.ok").write_text(JOB + "\n")
            rec["kept"] = rec["ok"] = True
        _append("renders.jsonl", rec)
        if rec.get("kept"):
            _append("results.jsonl", {k: v for k, v in rec.items() if k != "log"})
        logger.info(f"t1106 {name}: {'kept' if rec.get('kept') else rec.get('error')} render {rec['render_s']} s steps {rec['step_s']}")
        return True

    def todo():
        return [i for i in items if not (ROOT / f"{i[0]}.ok").exists() and errors.get(i[0], 0) < 2]

    try:
        for item in ([] if stopped else todo()):
            try:
                if not render(*item):
                    break
            except Exception as e:  # noqa: BLE001 - an item's own set-up or saving failed: recorded, the job goes on
                errors[item[0]] = errors.get(item[0], 0) + 1
                errors_file.write_text(json.dumps(errors))
                _append("renders.jsonl", {"name": item[0], "error": f"outside the pipeline call: {type(e).__name__}: {e}"[:800]})
                logger.info(f"t1106 {item[0]}: {type(e).__name__}: {e}")
        pipeline._learned_upscale = inner
        for name, before in ({} if stopped else first).items():  # the net's buffers after the traces were captured and replayed

            def after(rec, name=name, before=before):
                out = whole_net(name, "c4-s42", 1)(rec)
                rec["vs_before_any_request_max_abs"] = round(float((out - before).abs().max()), 6)

            probe_row({"probe": "whole net, after the requests"}, after)
    except KeyboardInterrupt as e:
        stopped.append(f"stopped by a signal: {e}")
    left = [i[0] for i in todo()]
    if stopped:
        (ROOT / "stopped").write_text(stopped[0] + "\n")
    else:
        (ROOT / "done").write_text(f"{JOB} left: {' '.join(left) or 'none'}\n")
    _append("setup.jsonl", {"kind": "end", "stopped": stopped[:1], "short": short[:1], "left": left, "errors": errors})
