#!/usr/bin/env python3
"""comfy_ref1490.py COMFY_DIR OUT.json: the noise ComfyUI draws for the card's two-pass job, as hashes of its own
tensors, for seeds 42-47 at 10 s: the first pass at 896x512 (8 LCM forwards) and the second at 1344x768 (3).

Per seed and pass: `prepare_noise` (the start noise, and in the second pass the fresh noise the upscaled latent is
noised back with; the same seed in both passes) and the draws of `default_noise_sampler` on the CPU (one a step
that does not land on sigma 0, over the packed latent), unpacked to the picture [1, 24, T, H, W] and the sound
[1, 32, 2, T]. Hashes are sha256 of the fp32 bytes of those tensors, in that order.

Run with the project's python, -I -B, from outside COMFY_DIR. Nothing of ComfyUI is imported: the sources of the
functions in PINS are cut out with ast, checked against their pinned hashes and executed alone, beside torch,
numpy, math and a two-method stand-in for `comfy.nested_tensor.NestedTensor`."""
import ast
import hashlib
import json
import math
import pathlib
import sys
import types

import numpy as np
import torch

PINS = {
    "comfy/sample.py": {"prepare_noise_inner": "e3fe80d3808cbbbb", "prepare_noise": "546d96eff3423ce5"},
    "comfy/k_diffusion/sampling.py": {"default_noise_sampler": "948af31024aac687"},
    "comfy/utils.py": {"pack_latents": "c67e49aaade7cf6e", "unpack_latents": "247e088bafcbe9cb"},
    "comfy_extras/nodes_minimax_h3.py": {
        "align_frame_count": "325a44f65f6c3a3f",
        "video_latent_t": "482570d0fa693fe5",
        "temporal_shape": "6a2c1d14517f5f32",
    },
}
# nodes_minimax_h3.py lines 36-37 and `_av_latent` (98-103): 24 picture channels at 1/16 size, sound [B, 32, 2, T]
CONSTANTS = {"FPS": 24, "AUDIO_LATENT_FPS": 40}
LENGTH = 241  # 10 s; `temporal_shape` aligns it to 243 frames
PASSES = {"small": (896, 512, 8), "full": (1344, 768, 3)}  # width, height, forwards
SEEDS = range(42, 48)


class NestedTensor:
    is_nested = True

    def __init__(self, tensors):
        self.tensors = list(tensors)

    def unbind(self):
        return self.tensors


def load(root):
    space = {"torch": torch, "np": np, "math": math, **CONSTANTS}
    space["comfy"] = types.SimpleNamespace(nested_tensor=types.SimpleNamespace(NestedTensor=NestedTensor))
    for rel, names in PINS.items():
        text = (root / rel).read_text()
        found = {n.name: n for n in ast.parse(text).body if isinstance(n, ast.FunctionDef) and n.name in names}
        for name, pin in names.items():
            src = ast.get_source_segment(text, found[name])
            got = hashlib.sha256(src.encode()).hexdigest()[:16]
            if got != pin:
                raise SystemExit(f"{rel}:{name} is {got}, pinned {pin}: read the source again before any run")
            exec(compile(src, f"{rel}:{name}", "exec"), space)
    return types.SimpleNamespace(**space)


def sha(*tensors):
    h = hashlib.sha256()
    for t in tensors:
        assert t.dtype == torch.float32, t.dtype
        h.update(t.contiguous().numpy().tobytes())
    return h.hexdigest()


def one_pass(c, seed, width, height, forwards):
    _, latent_t, audio_t = c.temporal_shape(LENGTH)
    video = torch.zeros([1, 24, latent_t, height // 16, width // 16])
    audio = torch.zeros([1, 32, 2, audio_t])
    latent = NestedTensor((video, audio))
    start = c.prepare_noise(latent, seed).unbind()
    x, shapes = c.pack_latents(latent.unbind())
    draw = c.default_noise_sampler(x, seed=seed)
    steps = [c.unpack_latents(draw(None, None), shapes) for _ in range(forwards - 1)]
    return {
        "video_shape": list(video.shape),
        "audio_shape": list(audio.shape),
        "packed_shape": list(x.shape),
        "start": sha(*start),
        "steps": sha(*(t for step in steps for t in step)),
        "start_video": sha(start[0])[:16],
        "start_audio": sha(start[1])[:16],
        "step_draws": [[sha(v)[:16], sha(a)[:16]] for v, a in steps],
    }


def main():
    root, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
    if pathlib.Path.cwd().resolve().is_relative_to(root.resolve()):
        raise SystemExit("run from outside COMFY_DIR")
    c = load(root)
    rows = {
        "torch": torch.__version__,
        "frames": list(c.temporal_shape(LENGTH)),
        "pins": PINS,
        "seeds": {str(s): {name: one_pass(c, s, *spec) for name, spec in PASSES.items()} for s in SEEDS},
    }
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(rows, indent=1) + "\n")
    tmp.rename(out)
    for seed, passes in rows["seeds"].items():
        for name, row in passes.items():
            print(seed, name, row["video_shape"], row["audio_shape"], row["start"][:16], row["steps"][:16])


if __name__ == "__main__":
    main()
