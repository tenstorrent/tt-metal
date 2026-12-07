#!/usr/bin/env python3
"""Task 1417: give a CPU reference clip (one pass at full size) the device twin's start noise.

The authors' code (ComfyUI RandomNoise) and our pipeline draw different streams for the same seed. This draws the request
noise as ltx-rt 74d30a3909cd does (pipeline_minimax_h3.draw_request_latents: one generator seeded with the request seed, the
keyframe condition noise first, then the video latents, then the audio rows), checks it against the hashes the twin's job
logged (sha256 of the float32 rows, first 16 hex) and writes it over the p2 start noise that ref1417.py --noise-only kept
in OUT. Layouts as tt-project/t1342/drive_t1342.py _ref_rows: the 5-D video latent as it is; audio rows (channels x latents,
latent channels) <-> (1, latent channels, channels, latents).
usage: devnoise1417.py OUT SEED WANT_VIDEO16 WANT_AUDIO16
exit: 0 replaced; 3 no candidate draw gives the twin's hashes; 5 the draw that does is not in the authors' layout (nothing
written in both cases); an assertion: shapes or the read-back differ.
"""
import hashlib
import json
import os
import sys

import numpy as np
import torch

out, seed, want_v, want_a = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]


def sha(t):
    return hashlib.sha256(t.detach().float().contiguous().numpy().tobytes()).hexdigest()


def patchify(x, patch):  # packing.patchify_video_latents at 74d30a3909cd
    pt, ph, pw = patch
    b, c, f, h, w = x.shape
    x = x.reshape(b, c, f // pt, pt, h // ph, ph, w // pw, pw).permute(0, 2, 4, 6, 1, 3, 5, 7)
    return x.reshape(-1, c * pt * ph * pw).contiguous()


vfile, afile, nfile = (os.path.join(out, n) for n in ("p2-noise-video.npy", "p2-noise-audio.npy", "noise.json"))
v0, a0 = np.load(vfile, allow_pickle=False), np.load(afile, allow_pickle=False)
assert v0.ndim == 5 and a0.ndim == 4, f"unexpected kept noise shapes {v0.shape} {a0.shape}"
_, C, F, H, W = v0.shape
_, AC, ACH, AT = a0.shape
hit, tried = None, []
for keyframes in (1, 2, 0):
    for c, f, h, w, patch, same in ((C, F, H, W, (1, 1, 1), True), (C, F, H, W, (1, 2, 2), True), (C // 4, F, H * 2, W * 2, (1, 2, 2), False), (F, C, H, W, (1, 1, 1), False)):
        g = torch.Generator().manual_seed(seed)
        for _ in range(keyframes):
            torch.randn((1, c, 1, h, w), generator=g, dtype=torch.float32)
        video = torch.randn((1, c, f, h, w), generator=g, dtype=torch.float32)
        audio_rows = torch.randn((AT * ACH, AC), generator=g, dtype=torch.float32)
        got = (sha(patchify(video, patch))[:16], sha(audio_rows)[:16])
        tried.append({"keyframes": keyframes, "latent": [1, c, f, h, w], "patch": list(patch), "video": got[0], "audio": got[1]})
        if got == (want_v, want_a):
            hit = (keyframes, patch, same, video, audio_rows)
            break
    if hit:
        break
if not hit:
    print(f"devnoise1417: no draw gives the twin's hashes {want_v} / {want_a}; tried {json.dumps(tried)}")
    sys.exit(3)
keyframes, patch, same, video, audio_rows = hit
if not same:
    print(f"devnoise1417: the matching draw {tried[-1]} is not in the authors' latent layout {v0.shape}: needs a mapping")
    sys.exit(5)
audio = audio_rows.reshape(ACH, AT, AC).permute(2, 0, 1)[None].contiguous()
assert tuple(video.shape) == v0.shape and tuple(audio.shape) == a0.shape, f"shapes {tuple(video.shape)} {tuple(audio.shape)}"


def put(path, t, like):
    keep = os.path.join(out, "comfy-" + os.path.basename(path))
    if not os.path.exists(keep):
        os.rename(path, keep)  # the authors' own draw stays beside it
    tmp = path + ".tmp.npy"
    np.save(tmp, t.numpy().astype(like.dtype))
    os.replace(tmp, path)
    return torch.from_numpy(np.load(path, allow_pickle=False))


v1, a1 = put(vfile, video, v0), put(afile, audio, a0)
back = (sha(patchify(v1, patch))[:16], sha(a1[0].permute(1, 2, 0).reshape(-1, AC))[:16])
assert back == (want_v, want_a), f"the written noise reads back as {back} (kept dtype {v0.dtype})"
rec = json.load(open(nfile))
old = {k: rec["p2"][k] for k in ("noise_video_sha256", "noise_audio_sha256")}
rec["p2"]["noise_video_sha256"], rec["p2"]["noise_audio_sha256"] = sha(v1), sha(a1)
for name, obj in ((nfile, rec), (os.path.join(out, "noise-device.json"), {
        "seed": seed, "twin_video_sha16": want_v, "twin_audio_sha16": want_a, "keyframe_draws_first": keyframes,
        "patch": list(patch), "latent": list(v0.shape), "audio": list(a0.shape), "dtype": str(v0.dtype),
        "authors_draw": old, "source": "ltx-rt 74d30a3909cd pipeline_minimax_h3.draw_request_latents"})):
    with open(name + ".tmp", "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(name + ".tmp", name)
print(f"devnoise1417: seed {seed}: the twin's start noise {want_v} / {want_a} is set ({keyframes} keyframe draw first, patch {patch})")
