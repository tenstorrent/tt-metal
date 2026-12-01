#!/usr/bin/env python3
"""t1094: the two-pass recipe as an fp32 PyTorch reference on the CPU, built on task 1029's reference.

What it is: tt-project/t1029/ref1029.py (the official diffusers MiniMax-H3 modules of PR 14355 with a 10Eros-Max
checkpoint loaded as fp32; its header lists its three departures) with, added here, only what the two-pass recipe
needs: a settable size, the lcm step and the explicit sigma list of our tree's scheduler.py (the same file the
device pipeline uses: x0 = x + sigma v; x = (1 - sigma_next) x0 + sigma_next noise, step noise from the seed + 1
generator, video drawn before sound), and the second pass's start (0.813 noise + 0.187 upscaled latent; sound
0.5208 noise + 0.4792 first-pass sound rows).
Limits, stated wherever a reference row is shown: a text job (ref1029 has no start-frame path: it asserts a layout
with no condition rows), 4 s (107 frames) first, attention dense and fp32 on every forward.

    ref1094.py run    --pr P --tree T --ckpt F --embeds E --seed 42 --frames 107 --height 416 --width 736 --out DIR
                      [--start up.safetensors --audio-from DIR1/final.pt]     second pass when --start is given
    ref1094.py latent --pr P --tree T --rows-file DIR/final.pt --frames 107 --height 416 --width 736 --out x.safetensors
    ref1094.py mp4    --pr P --tree T --rgb ref.rgb.npy --out clip.mp4
"""
import argparse
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
FIRST = [1.0, 0.988235, 0.972973, 0.952381, 0.923077, 0.878049, 0.8, 0.631579, 0.0]  # SIGMAS.txt, first pass video
TAIL = [0.813, 0.618, 0.347, 0.0]                                                    # SIGMAS.txt, second pass video
VIDEO_SHIFT, AUDIO_SHIFT = 12.0, 3.0


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


r = load("ref1029", str(HERE.parent / "t1029" / "ref1029.py"))


def audio_sigma(s):
    base = s / (VIDEO_SHIFT - (VIDEO_SHIFT - 1.0) * s)
    return AUDIO_SHIFT * base / (1.0 + (AUDIO_SHIFT - 1.0) * base)


def cmd_run(a):
    from diffusers.modular_pipelines.minimax_h3.before_denoise import MiniMaxH3SetTimestepsStep
    from diffusers.schedulers.scheduling_minimax_h3 import MiniMaxH3Scheduler as Official
    from safetensors.torch import load_file

    torch.set_num_threads(a.threads)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    packing, comfy = r.tree_modules(a.tree)
    sched = r.load_by_path("t1094_scheduler", f"{a.tree}/models/tt_dit/pipelines/minimax_h3/scheduler.py")
    config = json.loads(Path(a.models, "transformer/config.json").read_text())
    patch = tuple(config["patch_size"])
    s = r.shapes(a.frames)
    text_embeds = torch.load(a.embeds)["prompt_embeds"].float()
    if text_embeds.ndim == 2:
        text_embeds = text_embeds[None]
    num_text = text_embeds.shape[1]
    text_tags = torch.full((num_text,), r.TEXT_TAG, dtype=torch.long)
    lay = r.layout_dict(r.official_layout(text_tags, s, patch))
    r.log(f"size {a.width}x{a.height}, {a.frames} frames: latent {s}, sequence {lay['position_ids'].shape[0]} "
          f"({num_text} text, {lay['audio_indices'].numel()} sound, {lay['video_indices'].numel()} video rows)")

    video_rows, audio_rows = r.draw_noise(packing, a.seed, s, config["in_channels"], config["audio_in_channels"], patch)
    vs, au_s = sched.MiniMaxH3Scheduler(shift=VIDEO_SHIFT), sched.MiniMaxH3Scheduler(shift=AUDIO_SHIFT)
    if a.start:
        tail_a = [audio_sigma(x) for x in TAIL]
        vs.set_timesteps(sigmas=TAIL)
        au_s.set_timesteps(sigmas=tail_a)
        up_rows = packing.patchify_video_latents(load_file(a.start)["latent"].float(), patch)
        first_audio = torch.load(a.audio_from)["audio_rows"].float()
        assert up_rows.shape == video_rows.shape and first_audio.shape == audio_rows.shape, (up_rows.shape, video_rows.shape)
        video_rows = (1.0 - TAIL[0]) * up_rows + TAIL[0] * video_rows
        audio_rows = (1.0 - tail_a[0]) * first_audio + tail_a[0] * audio_rows
        want = TAIL
    else:
        vs.set_timesteps(9)
        au_s.set_timesteps(9)
        if len(vs.sigmas) != 9:  # the argument counts forwards, not sigma points
            vs.set_timesteps(8)
            au_s.set_timesteps(8)
        want = FIRST
    got = [float(x) for x in vs.sigmas]
    assert len(got) == len(want) and max(abs(x - y) for x, y in zip(got, want)) < 2e-6, f"video sigmas {got}"
    n = len(vs.timesteps)
    r.log(f"video sigmas {got} sound sigmas {[round(float(x), 6) for x in au_s.sigmas]}")
    # the official Euler step and our scheduler agree on the sign of the model output: x0 = x + sigma v
    off = Official(shift=VIDEO_SHIFT)
    off.set_timesteps(n + 1)
    if len(off.timesteps) != 8 and not a.start:
        off.set_timesteps(n)
    x, v = torch.randn(4, 8), torch.randn(4, 8)
    off._step_index = None
    step = off.step(v, off.timesteps[0], x, return_dict=False)[0]
    s0, s1 = float(off.sigmas[0]), float(off.sigmas[1])
    gap = (step - (x + (s0 - s1) * v)).abs().max().item()
    assert gap < 1e-4, f"official Euler step is not x + (sigma - sigma_next) v: gap {gap}"
    if not a.start:
        tg = (off.timesteps[:n].double() - vs.timesteps.double()).abs().max().item() if len(off.timesteps) == n else None
        r.log(f"official scheduler against ours on the 9-point schedule: timesteps max gap {tg}; Euler sign check gap {gap:.1e}")

    generator = sched.MiniMaxH3Scheduler.lcm_noise_generator(a.seed)
    first = 0
    for i in range(n, 0, -1):
        if (out / f"fwd{i}.pt").exists():
            done = torch.load(out / f"fwd{i}.pt")
            video_rows, audio_rows, first = done["video_rows"], done["audio_rows"], i
            generator.set_state(done["generator"])
            r.log(f"resumed after forward {i}")
            break
    if first < n:
        r.log(f"loading {a.ckpt} as fp32")
        t0 = time.time()
        state = load_file(a.ckpt)
        table = state["adaln_t_table"].float()
        state = comfy.convert_comfy_state_dict(state)
        state.pop("adaln_t_table", None)
        state = {k: v.float() for k, v in state.items()}
        config["time_embed_dim"] = table.shape[1]
        model = r.build_model(config)
        missing, unexpected = model.load_state_dict(state, strict=False, assign=True)
        del state
        bad = [k for k in missing if not k.startswith("time_embedder.")]
        assert not bad and not unexpected, f"missing {bad[:5]} unexpected {list(unexpected)[:5]}"
        r.log(f"loaded in {time.time() - t0:.0f} s")
    for i in range(first, n):
        t, ta = float(vs.timesteps[i]), float(au_s.timesteps[i])
        ts, ti = MiniMaxH3SetTimestepsStep.build_row_timesteps(
            lay["video_indices"], lay["audio_indices"], 0, 0, num_text, t, ta, t, 1.0)
        t0 = time.time()
        v, au = r.forward(model, lay, video_rows, audio_rows, text_embeds, ts, ti, table=table,
                          curve_fn=comfy.adaln_curve_embedding, rows=a.rows, head_chunk=a.head_chunk,
                          resume=out / f"blk_f{i + 1}.pt", tag=f"forward {i + 1}")
        video_rows = vs.lcm_step(i, video_rows, v.float(), generator)
        audio_rows = au_s.lcm_step(i, audio_rows, au.float(), generator)
        name = out / f"fwd{i + 1}.pt"
        torch.save({"video_rows": video_rows, "audio_rows": audio_rows, "t": t, "t_audio": ta,
                    "generator": generator.get_state()}, str(name) + ".tmp")
        os.replace(str(name) + ".tmp", name)
        (out / f"blk_f{i + 1}.pt").unlink(missing_ok=True)
        r.log(f"forward {i + 1} done in {time.time() - t0:.0f} s (wall, pauses included): t {t:.5f} sound t {ta:.5f}")
    final = {"video_rows": video_rows, "audio_rows": audio_rows}
    if a.start:  # the sound decoded is the first pass's, as in the workflow
        final["audio_rows"] = torch.load(a.audio_from)["audio_rows"]
    torch.save(final, str(out / "final.pt") + ".tmp")
    os.replace(str(out / "final.pt") + ".tmp", out / "final.pt")
    r.log("run done")


def cmd_latent(a):
    from safetensors.torch import save_file

    packing, _ = r.tree_modules(a.tree)
    config = json.loads(Path(a.models, "transformer/config.json").read_text())
    s = r.shapes(a.frames)
    rows = torch.load(a.rows_file)["video_rows"].float()
    latent = packing.unpatchify_video_tokens(rows, s["F"], s["H"], s["W"], config["in_channels"], tuple(config["patch_size"]))
    save_file({"latent": latent.contiguous()}, a.out + ".tmp")
    os.replace(a.out + ".tmp", a.out)
    r.log(f"latent {tuple(latent.shape)} mean {latent.mean():.4f} std {latent.std():.4f} -> {a.out}")


def cmd_mp4(a):
    import numpy as np

    frames = np.load(a.rgb)  # (F, H, W, 3) uint8
    f, h, w, _ = frames.shape
    loss = a.out[:-4] + ".qp0.mp4"
    src = ["/usr/bin/ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", "24", "-i", "-"]
    x264 = ["-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-threads", "4", "-an"]
    subprocess.run([*src, *x264, "-qp", "0", loss], input=frames.tobytes(), check=True)
    subprocess.run(["/usr/bin/ffmpeg", "-v", "error", "-y", "-i", loss, *x264, "-crf", "17", a.out + ".tmp.mp4"], check=True)
    os.replace(a.out + ".tmp.mp4", a.out)
    r.log(f"{f} frames {w}x{h}: lossless copy {loss}, export (x264 veryfast crf 17, no sharpen) {a.out}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["run", "latent", "mp4"])
    p.add_argument("--pr", required=True)
    p.add_argument("--tree", required=True)
    p.add_argument("--models", default="/home/smarton/models/minimax-h3")
    p.add_argument("--ckpt")
    p.add_argument("--embeds")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--frames", type=int, default=107)
    p.add_argument("--height", type=int, default=768)
    p.add_argument("--width", type=int, default=1344)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--rows", type=int, default=64)
    p.add_argument("--pool", type=int, default=4)
    p.add_argument("--head-chunk", type=int, default=56)
    p.add_argument("--start")
    p.add_argument("--audio-from")
    p.add_argument("--rows-file")
    p.add_argument("--rgb")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    assert a.threads <= 4 and a.pool <= 4, "the CPU cap of this box: 4 threads"
    r.HEIGHT, r.WIDTH, r.POOL = a.height, a.width, a.pool
    sys.path.insert(0, str(Path(a.pr) / "src"))
    {"run": cmd_run, "latent": cmd_latent, "mp4": cmd_mp4}[a.cmd](a)


if __name__ == "__main__":
    main()
