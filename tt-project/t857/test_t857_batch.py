# t857 batched e2e check of the ltx-rt landing head of #769's matmul gains (FastH3 #857; from
# tt-project/t769/test_t769_batch.py: one model load per job, every arm in the same job on the same box). 10Eros-Max
# H3 clips as sulphur serves them (4x8 ring mesh, l1_small 32768, 640 MiB trace region, t2va, yuv420, 8 steps,
# 1344x768, bucketed and untraced, a denoise rung every 2048 rows), t2v only. The pipeline is built once under the
# first arm; an arm (ARMS below) is switched in the live blocks by `_apply_arm`, which redoes what the block and its
# attention do at construction with the arm's environment (checked at start: applying the arm the pipeline was built
# with must change nothing). Differs from t769's driver only where the landing head does: the arms are the head's
# default and its off switches, the FF up / to_qkv default is the head's (LoFi for a pruned checkpoint on Blackhole),
# and there is no HiFi2 edge-block option (fbdc36cd1a9f is not landed). Each clip also records the host's load.
# T857_PLAN is a JSON list of phases: {"frames", "cases", "seeds", "arms", "save"}. A round is one (seed, case); its
# arms run back to back in an order that rotates by round. Each clip writes gen_<arm>_t2v_<case>_s<seed>_
# f<frames>.json (wall, sections, per-step seconds, round, job, `cold` = the arm's first clip of this process at
# this length, which compiles its programs: a valid video, not a timing sample) and, in a `save` phase, an mp4.
# Resumable: existing files are skipped; `complete` is written when nothing is left.
# Copied into the tree's models/tt_dit/tests/models/minimax_h3/ for one job and removed after it.
import json
import os
import signal
import socket
import time
from pathlib import Path

import pytest

import ttnn
from models.tt_dit.pipelines.events import DenoiseStep, SectionEnd, SectionStart
from models.tt_dit.utils.test import ring_params

_term = []


def _on_term(signum, frame):  # the job's time limit: unwind like Ctrl-C so the fixture closes the mesh
    _term.append(signum)
    if len(_term) == 1:
        raise KeyboardInterrupt("SIGTERM")


signal.signal(signal.SIGTERM, _on_term)

OUT = Path(os.environ.get("T857_OUT", "/tmp/t857"))
CASES_DIR = Path(os.environ.get("T857_CASES", "/home/smarton/fasth3/data/t769/cases"))
END = float(os.environ.get("T857_END", "0"))  # epoch by which the last clip must have ended (0: no guard)
PLAN = json.loads(os.environ.get("T857_PLAN", "[]"))
JOB = os.environ.get("SLURM_JOB_ID") or os.environ.get("T857_JOB") or str(os.getpid())
HEIGHT, WIDTH, STEPS = 768, 1344, 9  # 9 sigmas = the 8 forwards sulphur serves

# name: MINIMAX_H3_AGMM_MODE, MINIMAX_H3_FF_UP_MM_FIDELITY, MINIMAX_H3_QKV_MM_FIDELITY ("" = unset).
ENV = ("MINIMAX_H3_AGMM_MODE", "MINIMAX_H3_FF_UP_MM_FIDELITY", "MINIMAX_H3_QKV_MM_FIDELITY")
ARMS = {
    "default": ("", "", ""),  # the landing head as it ships: BALANCED pins, LoFi FF up and to_qkv
    "mid": ("accurate", "", ""),  # stage 1 off: the table blockings, LoFi FF up and to_qkv
    "off": ("accurate", "hifi2", "hifi2"),  # the three off switches: ltx-rt before the landing
}

# sulphur's open_mesh: ring_params (default fabric router config) + these two.
MESH = [pytest.param((4, 8), {**ring_params, "trace_region_size": 640 << 20, "l1_small_size": 32768}, id="4x8")]

DIAG = {"on": False, "calls": {}}
# (class, in features, out features) of the DiT block's cross-chip matmuls; ff1 packs [gate | up].
OPS = {
    ("col", 5376, 21504): "to_qkv",
    ("col", 5376, 28672): "ff_up",
    ("col", 7168, 5376): "to_out",
    ("row", 14336, 5376): "ff_down",
}


def _timed(kind, fn):
    def wrapper(self, *args, **kwargs):
        if not DIAG["on"]:
            return fn(self, *args, **kwargs)
        key = (kind, getattr(self, "in_features", 0), getattr(self, "out_features", 0))
        ttnn.synchronize_device(self.mesh_device)
        t = time.perf_counter()
        out = fn(self, *args, **kwargs)
        ttnn.synchronize_device(self.mesh_device)
        DIAG["calls"].setdefault(OPS.get(key, f"other_{kind}_{key[1]}x{key[2]}"), []).append(
            (time.perf_counter() - t) * 1e3
        )
        return out

    return wrapper


def _dense_ladder(pipeline):
    """sulphur's h3_dense_ladder (worker.py): a denoise bucket every 2048 rows."""
    ladder, step = pipeline.bucket_ladder, 2048
    assert pipeline.bucket_denoise and not pipeline.trace_denoise and not pipeline.dynamic_length
    extra = {r for r in range(step * -(-ladder[0] // step), min(131072, ladder[-1]) + 1, step)} - set(ladder)
    pipeline.bucket_ladder = tuple(sorted(set(ladder) | extra))
    print(f"[t857] dense ladder: {len(ladder)} -> {len(pipeline.bucket_ladder)} rungs", flush=True)


def _program(pins):
    if not pins:
        return "table"
    out = {}
    for name, pin in pins.items():
        c, k = pin.matmul_config, pin.compute_kernel_config
        out[name] = (
            f"{c.M_block_size},{c.K_block_size},{c.N_block_size} sb {c.subblock_h}x{c.subblock_w} "
            f"transposed {pin.transpose_core_grid} fp32 {k.fp32_dest_acc_en} {k.math_fidelity}"
        )
    return out


def _state(pipeline):
    """Every block's arm-dependent settings, as plain data."""
    out = []
    for block in pipeline._transformer.transformer_blocks:
        ff1 = block.ff.ff1.compute_config
        out.append(
            {
                "ff1_pins": _program(block._ff1_pins),
                "qkv_pins": _program(block.attn._qkv_pins),
                "out_pins": _program(block.attn._out_pins),
                "ff_up_fidelity": str(block.ff1_compute_kernel_config.math_fidelity),
                "ff1_linear": f"{ff1.math_fidelity} fp32 {ff1.fp32_dest_acc_en}",
                "qkv_fidelity": str(block.attn.qkv_compute_kernel_config.math_fidelity),
            }
        )
    return out


def _set_env(arm):
    for var, value in zip(ENV, ARMS[arm]):
        if value:
            os.environ[var] = value
        else:
            os.environ.pop(var, None)


def _apply_arm(pipeline, arm):
    """Switch the built transformer to `arm`: the same statements as MiniMaxH3TransformerBlock.__init__ and
    MiniMaxH3Attention.__init__ run for the FF up and to_qkv / to_out matmul settings, under the arm's environment."""
    from models.tt_dit.models.transformers.minimax_h3.agmm_config import agmm_pins, resolve_agmm_mode
    from models.tt_dit.utils.device_constants import BLACKHOLE_COMPUTE_GRID, compute_grid_key
    from models.tt_dit.utils.tensor import math_fidelity_from_env

    _set_env(arm)
    blocks = pipeline._transformer.transformer_blocks

    def config(mesh_device, var, default):
        return ttnn.init_device_compute_kernel_config(
            mesh_device.arch(),
            math_fidelity=math_fidelity_from_env(var, default),
            math_approx_mode=True,
            fp32_dest_acc_en=True,
            packer_l1_acc=True,
        )

    for block in blocks:
        grid = block.mesh_device.compute_with_storage_grid_size()
        mode = resolve_agmm_mode(None, full_grid=grid, pruned=block.adaln_curve)
        lofi_default = block.adaln_curve and compute_grid_key(grid) == BLACKHOLE_COMPUTE_GRID
        fidelity = ttnn.MathFidelity.LoFi if lofi_default else ttnn.MathFidelity.HiFi2
        block.ff1_compute_kernel_config = config(block.mesh_device, "MINIMAX_H3_FF_UP_MM_FIDELITY", fidelity)
        block._ff1_pins = None
        if block.use_fused_agmm:
            block._ff1_pins = agmm_pins(
                *block._ff1_kn,
                full_grid=grid,
                num_links=block.ccl_manager.num_links,
                compute_kernel_config=block.ff1_compute_kernel_config,
                mode=mode,
                dynamic_length=block.dynamic_length,
            )
        ff1_config = block.ff1_compute_kernel_config
        if block._ff1_pins is not None:
            ff1_config = next(iter(block._ff1_pins.values())).compute_kernel_config
        block.ff.ff1.compute_config = ff1_config  # the linear's own config: `_ff1_kwargs` passes none

        attn = block.attn
        attn.qkv_compute_kernel_config = config(attn.mesh_device, "MINIMAX_H3_QKV_MM_FIDELITY", fidelity)
        attn._qkv_pins = attn._out_pins = None
        if attn.use_fused_agmm and (attn.dynamic_length or attn.is_sequence_parallel):
            pin_kwargs = dict(
                full_grid=attn.full_grid,
                num_links=attn.ccl_manager.num_links,
                mode=mode,
                dynamic_length=attn.dynamic_length,
            )
            attn._qkv_pins = agmm_pins(
                attn.hidden_size,
                3 * attn.inner_dim // block.tp_factor,
                compute_kernel_config=attn.qkv_compute_kernel_config,
                **pin_kwargs,
            )
            attn._out_pins = agmm_pins(
                attn.inner_dim,
                attn.hidden_size // block.tp_factor,
                compute_kernel_config=attn.mm_compute_kernel_config,
                **pin_kwargs,
            )
    state = _state(pipeline)
    rec = {
        "arm": arm,
        "env": dict(zip(ENV, ARMS[arm])),
        "first": state[0],
        "mid": state[len(state) // 2],
        "last": state[-1],
        "distinct": len({json.dumps(s, sort_keys=True) for s in state}),
    }
    (OUT / f"arm_{arm}.json").write_text(json.dumps(rec, indent=1))
    return state


def _gen(pipeline, prompt, seed, frames, tag, save, extra=None):
    from models.tt_dit.utils.video import Audio, export_video_audio_yuv

    ev = []

    def on_event(e):
        ev.append((type(e).__name__, getattr(e, "name", None), time.perf_counter()))

    started = time.time()
    t0 = time.perf_counter()
    out = pipeline(
        prompt,
        num_frames=frames,
        height=HEIGHT,
        width=WIDTH,
        seed=seed,
        num_inference_steps=STEPS,
        on_event=on_event,
    )
    wall = time.perf_counter() - t0

    sections, open_, steps, last = {}, {}, [], None
    for kind, name, t in ev:
        if kind == SectionStart.__name__:
            open_[name] = t
            if name == "denoising":
                last = t
        elif kind == SectionEnd.__name__ and name in open_:
            sections[name] = round(t - open_.pop(name), 4)
        elif kind == DenoiseStep.__name__ and last is not None:
            steps.append(round(t - last, 4))
            last = t
    rec = {"tag": tag, "seed": seed, "frames": frames, "wall_s": round(wall, 4), "sections": sections, "steps": steps}
    rec.update({"job": JOB, "host": socket.gethostname().split(".")[0], "started": round(started, 1)}, **(extra or {}))
    rec.update(_host_state())
    if save:  # outside every timed region
        mp4 = OUT / f"{tag}.mp4"
        tmp = OUT / f"{tag}.part.mp4"
        audio = Audio(waveform=out.audio[0], sampling_rate=out.sampling_rate)
        export_video_audio_yuv(out.video, str(tmp), fps=out.fps, audio=audio)
        tmp.rename(mp4)
        rec["mp4"] = mp4.name
    print(
        f"[t857] gen {tag}: wall {wall:.2f}s | "
        + " ".join(f"{k} {v:.2f}" for k, v in sections.items())
        + " | steps "
        + " ".join(f"{s:.3f}" for s in steps),
        flush=True,
    )
    del out
    return rec


def _host_state():
    mem = dict(line.split(":") for line in open("/proc/meminfo"))
    free = lambda key: round(int(mem[key].split()[0]) / 2**20, 1)
    return {"load1": round(os.getloadavg()[0], 1), "mem_free_gb": free("MemFree"), "mem_avail_gb": free("MemAvailable")}


def _room(need_s):
    return END <= 0 or time.time() + need_s < END


def _work(phase):
    """(clips still to run, diag arms still to run) of a phase, in run order."""
    frames, arms = phase["frames"], phase["arms"]
    clips = []
    for index, (seed, case) in enumerate((s, c) for s in phase["seeds"] for c in phase["cases"]):
        active = arms + (phase.get("speed_arms", []) if index < phase.get("speed_rounds", 0) else [])
        turn = index % len(active)
        order = active[turn:] + active[:turn]
        for arm in order:
            tag = f"{arm}_t2v_{case}_s{seed}_f{frames}"
            if not (OUT / f"gen_{tag}.json").exists():
                save = bool(phase.get("save")) and arm in arms
                clips.append({"arm": arm, "case": case, "seed": seed, "tag": tag, "round": index, "save": save})
    diag = [arm for arm in phase.get("diag", []) if not (OUT / f"diag_{arm}_f{frames}.json").exists()]
    return clips, diag


@pytest.mark.parametrize(("mesh_device", "device_params"), MESH, indirect=["mesh_device", "device_params"])
def test_t857_batch(mesh_device):
    import models.tt_dit.utils.tensor as tensor_utils
    from models.tt_dit.layers.linear import ColParallelLinear, RowParallelLinear
    from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline
    from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir

    OUT.mkdir(parents=True, exist_ok=True)
    assert PLAN, "T857_PLAN is empty"
    for phase in PLAN:
        for arm in phase["arms"] + phase.get("speed_arms", []) + phase.get("diag", []):
            assert arm in ARMS, f"unknown arm {arm}"
    todo = [(phase, *_work(phase)) for phase in PLAN]
    todo = [(phase, clips, diag) for phase, clips, diag in todo if clips or diag]
    if not todo:
        (OUT / "complete").write_text("ok\n")
        print("[t857] nothing left", flush=True)
        return
    cases = json.loads((CASES_DIR / "cases.json").read_text())
    print(f"[t857] tree {tensor_utils.__file__}", flush=True)
    assert tuple(mesh_device.shape) == (4, 8), f"mesh is {tuple(mesh_device.shape)}, not 4x8"
    submesh = mesh_device.create_submesh(ttnn.MeshShape(4, 8))
    ColParallelLinear.forward = _timed("col", ColParallelLinear.forward)
    RowParallelLinear.forward = _timed("row", RowParallelLinear.forward)
    RowParallelLinear.forward_fused_addcmul = _timed("row", RowParallelLinear.forward_fused_addcmul)

    first = todo[0][1][0]["arm"] if todo[0][1] else todo[0][2][0]
    _set_env(first)
    t = time.perf_counter()
    pipeline = MiniMaxH3Pipeline.create_pipeline(
        mesh_device=submesh,
        weights_dir=weights_dir("transformer", "text_encoder", "vae", "audio_vae"),
        task="t2va",
        vae_output_type="yuv420",
        warmup=False,
    )
    load_s = time.perf_counter() - t
    print(f"[t857] pipeline built in {load_s:.1f}s under arm {first}", flush=True)
    built = _state(pipeline)
    assert _apply_arm(pipeline, first) == built, f"_apply_arm({first}) differs from the pipeline as built"
    block = pipeline._transformer.transformer_blocks[0]
    info = {
        "job": JOB,
        "host": socket.gethostname().split(".")[0],
        "load_s": round(load_s, 1),
        "built_under": first,
        "blocks": len(built),
        "ff_down_fidelity": str(block.mm_compute_kernel_config.math_fidelity),
        "sdpa_fidelity": str(block.attn.sdpa_matmul_fidelity),
        "persistent_ccl_buffers": pipeline.use_persistent_ccl_buffers,
        "env": {k: v for k, v in os.environ.items() if k.startswith(("MINIMAX_H3_", "H3_", "LTX_"))},
    }
    (OUT / f"load_{JOB}.json").write_text(json.dumps(info, indent=1))
    print(f"[t857] load {json.dumps(info)}", flush=True)
    _dense_ladder(pipeline)

    current, warmed, walls, done, stopped = first, set(), {}, 0, None

    def run(arm, case, seed, frames, tag, save, extra):
        nonlocal current
        if arm != current:
            _apply_arm(pipeline, arm)
            current = arm
        cold = (arm, frames) not in warmed
        rec = _gen(pipeline, cases[case]["t2v"], seed, frames, tag, save, {"arm": arm, "cold": cold, **extra})
        warmed.add((arm, frames))
        if not cold:
            walls[frames] = rec["wall_s"]
        return rec

    def need(arm, frames, clips=1):
        # a cold clip compiles its programs (from the kernel cache at best); a saved clip also exports
        one = 1.4 * walls.get(frames, 24 if frames > 200 else 15) + 15
        return clips * one + (45 if (arm, frames) not in warmed else 0)

    try:
        length = None
        for phase, clips, diag in todo:
            frames = phase["frames"]
            if frames != length:  # a new rung allocates: drop the audio trace, as sulphur's guard does
                pipeline.release_traces()
                length = frames
            for clip in clips:
                if not _room(need(clip["arm"], frames)):
                    stopped = f"no room for {clip['tag']}, {END - time.time():.0f}s left"
                    break
                rec = run(clip["arm"], clip["case"], clip["seed"], frames, clip["tag"], clip["save"], {"round": clip["round"]})
                (OUT / f"gen_{clip['tag']}.json").write_text(json.dumps(rec, indent=1))
                done += 1
            if stopped:
                break
            for arm in diag:
                cold = (arm, frames) not in warmed
                if not _room(need(arm, frames, 3 if cold else 2)):
                    stopped = f"no room for diag {arm} f{frames}, {END - time.time():.0f}s left"
                    break
                if cold:
                    run(arm, phase["cases"][0], 100, frames, f"{arm}_warm_f{frames}", False, {})
                DIAG["calls"] = {}
                DIAG["on"] = True
                try:
                    rec = run(arm, phase["cases"][0], phase["seeds"][0], frames, f"{arm}_diag_f{frames}", False, {})
                finally:
                    DIAG["on"] = False
                forwards = STEPS - 1
                ops = {
                    k: {"calls": len(v), "ms_per_step": round(sum(v) / forwards, 2)} for k, v in DIAG["calls"].items()
                }
                (OUT / f"diag_{arm}_f{frames}.json").write_text(json.dumps({"gen": rec, "ops": ops}, indent=1))
                print(f"[t857] diag {arm} f{frames} {json.dumps(ops)}", flush=True)
                done += 1
            if stopped:
                break
    finally:
        pipeline.release_traces()  # as the tree's own H3 tests do before the mesh closes
    ttnn.synchronize_device(submesh)
    if stopped:
        print(f"[t857] {stopped}", flush=True)
    else:
        (OUT / "complete").write_text("ok\n")
    print(f"[t857] done {done} clips this job; stopped: {stopped}", flush=True)
