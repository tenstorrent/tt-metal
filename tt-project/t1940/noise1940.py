"""Task 1940, on blx04 (CPU only): the device's seed 42 start noise of both passes of the served ErosMax fast recipe,
from the rows the device job a1 saved, in the authors' layout, as the files ref1940.py reads (the layout of
tt-project/t1495/ref1495.py's stage_noise and tt-project/t1437/devnoise1437.py's noise-device.json).

    noise1940.py <device lat folder> <out folder>

Rows -> authors' layout: video rows (N, 96) are patches (1, 2, 2) of a (1, 24, F, H, W) latent in the order frame, row,
column; sound rows (810, 32) are (channel 2, time 405, 32) -> (1, 32, 2, 405)."""
import hashlib
import json
import os
import sys

import numpy as np

src, out = sys.argv[1], sys.argv[2]
FRAMES, F = 243, 72
SIZE = {"p1": (896, 512), "p2": (1344, 768)}
FILES = {"p1": ("06-02lowres_noise_rows.o.npy", "03-"), "p2": ("05-02draw_request_latents.o.1.npy", "07-")}
ACH, AT, AC = 2, 405, 32


def sha(x):
    return hashlib.sha256(np.ascontiguousarray(x, dtype=np.float32).tobytes()).hexdigest()


def one(prefix, end):
    got = [f for f in sorted(os.listdir(src)) if f.startswith(prefix) and f.endswith(end)]
    assert len(got) == 1, (prefix, end, got)
    return got[0]


os.makedirs(out, exist_ok=True)
rec = {"seed": 42, "frames": FRAMES}
source = {}
for tag, (vfile, aprefix) in FILES.items():
    w, h = SIZE[tag]
    H, W = h // 16, w // 16
    rows = np.load(os.path.join(src, vfile)).astype(np.float32)
    assert rows.shape == (F * (H // 2) * (W // 2), 96), (tag, rows.shape)
    video = rows.reshape(1, F, H // 2, W // 2, 24, 1, 2, 2).transpose(0, 4, 1, 5, 2, 6, 3, 7).reshape(1, 24, F, H, W)
    # back to rows the way the tree patchifies: the round trip must give the device's rows
    back = video.reshape(1, 24, F, 1, H // 2, 2, W // 2, 2).transpose(0, 2, 4, 6, 1, 3, 5, 7).reshape(-1, 96)
    assert np.array_equal(back, rows), tag
    afile = one(aprefix, ".o.2.npy")
    arows = np.load(os.path.join(src, afile)).astype(np.float32)
    assert arows.shape == (ACH * AT, AC), (tag, arows.shape)
    audio = arows.reshape(ACH, AT, AC).transpose(2, 0, 1)[None]
    assert np.array_equal(audio[0].transpose(1, 2, 0).reshape(-1, AC), arows), tag
    video, audio = np.ascontiguousarray(video), np.ascontiguousarray(audio)
    for name, x in ((f"{tag}-noise-video", video), (f"{tag}-noise-audio", audio)):
        np.save(os.path.join(out, name + ".part.npy"), x)
        os.replace(os.path.join(out, name + ".part.npy"), os.path.join(out, name + ".npy"))
    rec[tag] = {"size": [w, h], "video": list(video.shape), "audio": list(audio.shape),
                "packed": [1, 1, int(video.size + audio.size)], "noise_video_sha256": sha(video),
                "noise_audio_sha256": sha(audio), "step_noises": 0}
    source[tag] = {"video_rows": vfile, "audio_rows": afile, "video_rows_sha16": sha(rows)[:16], "audio_rows_sha16": sha(arows)[:16],
                   "video_mean_std": [float(video.mean()), float(video.std())], "audio_mean_std": [float(audio.mean()), float(audio.std())]}
    print(tag, list(video.shape), list(audio.shape), rec[tag]["noise_video_sha256"][:16], rec[tag]["noise_audio_sha256"][:16],
          "video mean %.4f std %.4f, sound mean %.4f std %.4f" % (*source[tag]["video_mean_std"], *source[tag]["audio_mean_std"]))
json.dump(rec, open(os.path.join(out, "noise.json"), "w"), indent=1)
json.dump({"seed": 42, "patch": [1, 2, 2], "dtype": "float32", "authors_draw": False, "sampler": "euler: no step noise",
           "source": {"folder": src, "job": "yyz2-c21u08 job a1 of task 1940 (base-s42-f243-ja1-c1)", **source}},
          open(os.path.join(out, "noise-device.json"), "w"), indent=1)
print("NOISE1940 ok")
