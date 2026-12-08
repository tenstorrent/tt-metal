"""selftest1524.py DRIVER READER: CPU start proof of one job of task 1524 (T1524_JOB), no device opened.
The driver module is loaded as the job loads it (the build's ttnn, the staged tree) and its _run() goes through every
arm against a stand-in pipeline that follows the real request flow on CPU with the tree's own functions
(prepare_keyframe_image / prepare_references / encode_references / draw_request_latents / patchify), so the driver's
hooks, noise, saves, checkpoint, deadline skip and SIGTERM path all run. Checked besides: the input files, the weights
folders, the staged transformer leaf under the name head's code asks for, the canvas, the row order the swap relies on."""
import importlib.util
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch
from PIL import Image

JOB = os.environ["T1524_JOB"]
spec = importlib.util.spec_from_file_location("drive_t1524", sys.argv[1])
d = importlib.util.module_from_spec(spec)
spec.loader.exec_module(d)
pm = d.pm
from models.tt_dit.pipelines.minimax_h3 import conditioning, packing, pipeline_minimax_h3_turbo as turbo  # noqa: E402

J = d.JOBS[JOB]
C, LH, LW, NLF, PATCH = 16, d.HEIGHT // 16, d.WIDTH // 16, 72, (1, 2, 2)
PER = (LH // 2) * (LW // 2)
TMP = Path(os.environ["T1524_SELFTEST_DIR"])
calls = {"create": 0, "kill_at": None, "cut": False}
DenoiseStep = type("DenoiseStep", (), {})
Section = type("Section", (), {"__init__": lambda self, name: setattr(self, "name", name)})


def y_of(picture):  # the TV-range luma of a picture, as read1524.py
    a = np.asarray(picture, dtype=np.float32)
    return (219 / 255) * (0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]) + 16.0


def fake_moments(pixels):  # (1, 3, 1, H, W) -> [mean, logvar] moments (1, 2C, 1, h, w), h and w even
    x = torch.as_tensor(np.asarray(pixels.float().cpu()))[0, :, 0]
    h, w = (x.shape[1] // 32) * 2, (x.shape[2] // 32) * 2
    small = torch.nn.functional.adaptive_avg_pool2d(x.mean(0, keepdim=True)[None], (h, w))[0, 0]
    mean = torch.zeros(1, C, 1, h, w)
    mean[0, 0, 0], mean[0, 1, 0] = small / max(float(small.abs().max()), 1.0), 0.25
    return torch.cat([mean, torch.full_like(mean, -30.0)], dim=1)


class Stub:
    patch_size, trace_audio, coresident = PATCH, True, False

    def __init__(self, kw):
        self.task, self.video_shift, self.audio_shift = kw["task"], float(kw["video_shift"]), float(kw["audio_shift"])
        env = os.environ.get("MINIMAX_H3_DIT_FSDP")
        self.dit_fsdp = env == "1" if env is not None else bool(kw.get("dit_fsdp"))  # the tree's order: env, then kwarg
        self.lora_path, self.vae_output_type, self._vae = Path(kw["lora_path"]), kw["vae_output_type"], object()
        self.hyperflow = object() if "hyperflow" in self.lora_path.name else None
        self.first_rows = self.picture_y = None

    def _dit_weight_mode(self):
        return "resident_adaln_fsdp" if self.dit_fsdp else "resident_adaln"

    def _build_schedulers(self, n):
        return types.SimpleNamespace(sigmas=torch.linspace(1, 0, n)), types.SimpleNamespace(sigmas=torch.linspace(1, 0, n))

    def _encode_keyframes(self, vae, keyframes):
        rows = []
        for k in keyframes:
            pixels = torch.as_tensor(np.asarray(k)).permute(2, 0, 1)[None, :, None].float()
            rows.append(conditioning.keyframe_condition_rows(conditioning.sample_posterior(fake_moments(pixels)), [0.0] * C, [1.0] * C, PATCH))
        return torch.cat(rows)

    def _decode_video(self, vae, rows, nlf, lh, lw, cond, on_frames=None):
        assert rows.shape[0] == cond + nlf * PER, (rows.shape, cond)
        pm.unpatchify_video_tokens(rows[cond:], nlf, lh, lw, C, PATCH)  # the real unpack takes the rows
        off = 0.0 if torch.equal(rows[cond:cond + PER].float(), self.first_rows.float()) else -9.0
        frames = np.full((d.FRAMES, d.HEIGHT * 3 // 2, d.WIDTH), 128, np.uint8)
        frames[:, :d.HEIGHT] = np.clip(np.rint(self.picture_y + off), 0, 255).astype(np.uint8)
        if on_frames is not None:
            on_frames(frames)
        return frames

    def __call__(self, prompt, *, image=None, last_image=None, references=None, num_frames=124, height=None, width=None,
                 num_inference_steps=None, seed=0, on_event=None):
        assert isinstance(prompt, str) and len(prompt) > 200 and (height, width) == (d.HEIGHT, d.WIDTH)
        assert packing.resolve_canvas_size(width, height) == (height, width), "the canvas is not kept"
        steps = num_inference_steps or 9  # None: the HyperFlow file's own grid
        common = dict(latent_channels=C, num_latent_frames=NLF, latent_height=LH, latent_width=LW, num_audio_latents=250,
                      audio_latent_channels=32, patch_size=PATCH)
        gen = torch.Generator().manual_seed(seed)
        if references is None:
            sources = [k for k in (image, last_image) if k is not None]
            keyframes = [packing.prepare_keyframe_image(k, height, width, stretch=(i == 0)) for i, k in enumerate(sources)]
            self._build_schedulers(steps)
            noise, video_rows, _ = pm.draw_request_latents(gen, condition_latent_shapes=((1, LH, LW),) * len(keyframes), **common)
            rows = self._encode_keyframes(self._vae, keyframes)
            self.first_rows, self.picture_y = rows[:PER].clone(), y_of(keyframes[0])
        else:
            prepared, num_frames = pm.prepare_references(references, num_frames, 48000, reference_resize_mode="match",
                                                         target_height=height, target_width=width)
            self._build_schedulers(steps)
            rows, _ = pm.encode_references(prepared, encode_clip=fake_moments, encode_video=None, encode_audio=None,
                                           latents_mean=[0.0] * C, latents_std=[1.0] * C, audio_latents_mean=[0.0] * 32,
                                           audio_latents_std=[1.0] * 32, patch_size=PATCH, audio_latent_channels=32, raw_pixels=True)
            noise, video_rows, _ = pm.draw_request_latents(gen, condition_latent_shapes=pm.reference_condition_shapes(prepared), **common)
            at = 0
            for r in prepared:
                if r.anchor == "first":
                    self.first_rows, self.picture_y = rows[at:at + r.num_video_rows].clone(), y_of(r.image)
                at += r.num_video_rows
            assert [r.anchor for r in prepared][-1] in ("first", "last") and at == rows.shape[0]
        condition_rows = 0.999 * rows + 0.001 * noise
        on_event(Section("denoise"))
        for i in range(steps - 1):
            if calls["kill_at"] == i:
                os.kill(os.getpid(), signal.SIGTERM)
                time.sleep(0.5)
            on_event(DenoiseStep())
        target = 0.1 * video_rows
        target[:PER] = self.first_rows + 0.05
        video = self._decode_video(self._vae, torch.cat([condition_rows, target]), NLF, LH, LW, condition_rows.shape[0], on_frames=None)
        if calls["cut"]:  # the clock of the deadline proof: the first arm used the budget up
            d.DEADLINE = time.time() + 5
        return types.SimpleNamespace(video=video, audio=None, sampling_rate=48000, num_frames=video.shape[0], fps=24, video_format="yuv420")


class StubClass:
    @staticmethod
    def create_pipeline(**kw):
        calls["create"] += 1
        assert kw["mesh_device"] is None and kw["warmup"] is False and kw["lora_strength"] == 1.0 and Path(kw["weights_dir"]).is_dir()
        model = types.SimpleNamespace(is_loaded=lambda: False)
        pm.cache.load_model(model, subfolder="transformer_x", get_torch_state_dict=lambda: {}, create_cache=True)  # the guard is in place
        pm.cache.load_model(model, subfolder="vae_x", get_torch_state_dict=lambda: {}, create_cache=True)
        return Stub(kw)


def run(root, deadline=0.0, kill_at=None, cut=False):
    d.ROOT, d.DEADLINE, calls["kill_at"], calls["cut"] = Path(root), deadline, kill_at, cut
    seen = []
    pm.cache.load_model = lambda m, **kw: seen.append((kw["subfolder"], kw["create_cache"]))
    d.test_t1524.__wrapped__(None) if hasattr(d.test_t1524, "__wrapped__") else d.test_t1524(None)
    return seen


def arm_json(root, arm):
    return json.loads((Path(root) / arm / "arm.json").read_text())


# 1. inputs, weights folders, the transformer leaf under head's name, the row order of the swap
for n in ("first.jpg", "last.jpg", "sheet.jpg", "prompt.txt"):
    assert (d.EX / n).is_file(), n
assert Path(J["adapter"]).is_file()
wd = Path(d.weights_dir(*J["parts"]))
assert all((wd / p).is_dir() for p in J["parts"]), wd
digest = turbo._file_digest(Path(J["adapter"]))
leaf = f"{J['parts'][0]}_{'resident_adaln_fsdp' if J['fsdp'] else 'resident_adaln'}_{Path(J['adapter']).stem}_{digest[:12]}_x{1.0!r}"
leaf_dir = Path(os.environ["TT_DIT_CACHE_DIR"]) / "minimax-h3" / leaf / "TP4_0_SP8_1_mesh4x8_bf16"
assert (leaf_dir / "cache_dict.json").is_file(), f"no staged leaf {leaf_dir}"
assert (os.environ.get("MINIMAX_H3_DIT_FSDP") == "1") == J["fsdp"], "the sharded-weights switch does not fit the job"
x = torch.zeros(1, C, 3, 4, 6)
x[:, :, 0] = 1.0
rows = pm.patchify_video_latents(x, PATCH)
assert rows.shape == (3 * 6, C * 4) and bool((rows[:6] == 1).all()) and bool((rows[6:] == 0).all()), "rows are not frame-major"
text = d.prompts()
assert text["sheet"].startswith(d.LOCKLINE) and "Generated video:" not in text["plain"] and len(text["plain"]) > 200
print(f"SELFTEST1524 {JOB}: inputs ok, weights {wd}, leaf {leaf} ({len(list(leaf_dir.iterdir()))} files), {len(J['arms'])} arms {[a[0] for a in J['arms']]}")

d.MiniMaxH3TurboPipeline = StubClass
arms = [a[0] for a in J["arms"]]

# 2. every arm, no deadline
A = TMP / f"{JOB}-all"
shutil.rmtree(A, ignore_errors=True)
t0 = time.time()
seen = run(A)
assert seen == [("transformer_x", False), ("vae_x", True)], seen  # a transformer load may not write a cache
shas, firsts = set(), set()
for arm, layout, _ in J["arms"]:
    r = arm_json(A, arm)
    assert r["forwards"] == J["forwards"] and not r["notes"], (arm, r["forwards"], r["notes"])
    assert r["frames"]["shape"] == [243, 1152, 1344] and (A / arm / "frames.yuv").stat().st_size == 243 * 1152 * 1344
    assert r["decode"]["num_condition_video_rows"] == sum(b["rows"][0] for b in r["anchors"]["blocks"])
    assert [b["name"] for b in r["anchors"]["blocks"]] == d.names_of(layout) == r["names"], (arm, r["anchors"]["blocks"])
    assert r["anchors"]["state"] == "clean" and all((A / arm / f"anchor-{n}.png").is_file() for n in r["names"])
    assert r["swap"]["done"] and r["swap"]["shape"] == [25, 1152, 1344] and not (A / arm / "swap.started").exists(), r["swap"]
    assert abs(r["swap"]["y_mean"][0] - r["frames"]["y_mean"]["0"] - 9.0) < 0.6, (r["swap"]["y_mean"], r["frames"]["y_mean"])
    assert len(r["noise"]) == 1 and r["noise"][0]["how"].startswith("by name"), r["noise"]
    saved = torch.load(A / arm / "rows.pt")
    anchors = torch.load(A / arm / "anchors.pt")
    assert saved["rows"].shape[0] == saved["num_condition_video_rows"] + NLF * PER and (r["prompt_kind"] == "sheet") == ("r" in layout)
    first = next(b for b in anchors["blocks"] if b["name"] == "first")
    assert first["rows"].shape == (PER, C * 4)
    shas.add((r["noise"][0]["video_sha"], r["noise"][0]["audio_sha"]))
    firsts.add(_ := d._sha(first["rows"]))
assert len(shas) == 1, f"the arms do not share their start noise: {shas}"
_, v, a = pm.draw_request_latents(torch.Generator().manual_seed(d.SEED), condition_latent_shapes=(), latent_channels=C, num_latent_frames=NLF,
                                  latent_height=LH, latent_width=LW, num_audio_latents=250, audio_latent_channels=32, patch_size=PATCH)
assert (d._sha(v), d._sha(a)) in shas, "the start noise is not seed 44's plain draw"
done = json.loads((A / f"job-{JOB}" / "done").read_text())
assert done == {"kept": arms, "skipped": []} and calls["create"] == 1
sha_file = TMP / "video-noise.sha"  # the same in every job
if sha_file.exists():
    assert sha_file.read_text() == d._sha(v), "the jobs do not share their video noise"
sha_file.write_text(d._sha(v))
print(f"SELFTEST1524 {JOB}: all arms kept in {time.time() - t0:.0f} s on stand-ins, video noise {d._sha(v)}, hooks and saves ok")

# 3. a second run: every arm is kept, nothing is built
run(A)
assert calls["create"] == 1 and (A / f"job-{JOB}" / "done").exists()

# 4. the reader on the first arm's files
out = subprocess.run([sys.executable, sys.argv[2], str(A / arms[0]), str(d.EX / "first.jpg")], capture_output=True, text=True)
print(out.stdout.rstrip())
assert out.returncode == 0, out.stderr[-800:]
got = {ln.split(":")[0].split(" against")[0].strip(): float(ln.split("difference ")[1].split()[0]) for ln in out.stdout.splitlines()
       if "against the cover-cropped picture" in ln and " frame   0 " in ln}
assert abs(got["(b) device decode frame   0"] + 9) < 1.0 and abs(got["(c) latent-0 swap decode frame   0"]) < 1.0, got
assert "target latent frame 0 less the clean rows: mean difference +0.05000" in out.stdout

# 5. the deadline: the first arm fits, the rest are skipped and logged
B = TMP / f"{JOB}-deadline"
shutil.rmtree(B, ignore_errors=True)
run(B, deadline=time.time() + J["arms"][0][2] + 30, cut=True)
done = json.loads((B / f"job-{JOB}" / "done").read_text())
assert done["kept"] == arms[:1] and done["skipped"] == arms[1:], done
logged = [json.loads(ln) for ln in (B / f"job-{JOB}" / "arms.jsonl").read_text().splitlines()]
assert [x["arm"] for x in logged if x["kind"] == "skipped"] == arms[1:]

# 6. SIGTERM inside the first arm: a clean end, nothing kept, then the next run goes on
S = TMP / f"{JOB}-term"
shutil.rmtree(S, ignore_errors=True)
run(S, kill_at=1)
assert (S / f"job-{JOB}" / "stopped").exists() and not (S / f"job-{JOB}" / "done").exists() and not (S / arms[0] / "arm.json").exists()
assert signal.getsignal(signal.SIGTERM) in (signal.SIG_DFL, None)
run(S, deadline=time.time() + J["arms"][0][2] + 30)
assert not (S / f"job-{JOB}" / "stopped").exists() and arm_json(S, arms[0])["forwards"] == J["forwards"]
for folder in (A, B, S):
    shutil.rmtree(folder, ignore_errors=True)
print(f"SELFTEST1524 {JOB} ok")
