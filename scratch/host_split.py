"""Task 1716: host-only parts of ref2va reference conditioning on CPU, first use and warm, for the request of the
device check (first+last anchors at 1344x768 and a 5 s soundtrack). The encoders are stand-ins that return at once:
their device forwards and transfers are NOT in these rows. Usage: host_split.py first.jpg last.jpg ref.wav"""
import json, sys, time, wave
import numpy as np, torch
from PIL import Image
from models.tt_dit.pipelines.minimax_h3 import references as R
from models.tt_dit.pipelines.minimax_h3.packing_ref2va import MiniMaxH3Reference

first, last, wav = sys.argv[1:4]


def moments(pixels):
    base = torch.nn.functional.avg_pool2d(pixels[0, :, 0].float(), 8).mean(0) / 255
    return torch.stack([base * (c + 1) for c in range(8)])[None, :, None]


def audio(waveform):
    return waveform.reshape(2, -1, R.MINIMAX_H3_AUDIO_HOP).mean(-1)[:, None].repeat(1, 32, 1)


def request(kept):
    t = {}
    t0 = time.perf_counter()
    pics = [Image.open(first).convert("RGB"), Image.open(last).convert("RGB")]
    [p.load() for p in pics]
    t["picture_file_decode"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    with wave.open(wav) as w:
        rate, n, ch = w.getframerate(), w.getnframes(), w.getnchannels()
        data = np.frombuffer(w.readframes(n), dtype=np.int16).reshape(-1, ch).T.astype(np.float32) / 32768
    t["audio_file_decode"] = time.perf_counter() - t0
    refs = [
        MiniMaxH3Reference(image=pics[0], anchor="first"),
        MiniMaxH3Reference(image=pics[1], anchor="last"),
        MiniMaxH3Reference(audio=torch.from_numpy(data.copy()), sample_rate=rate),
    ]
    t0 = time.perf_counter()
    prepared, frames = R.prepare_references(refs, 243, 32000, target_height=768, target_width=1344)
    t["prepare_references(resize+resample)"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    keys = [R.reference_media_key(r.image) for r in prepared if r.kind == "image"]
    keys += [R.reference_media_key(r.waveform) for r in prepared if r.has_audio]
    t["media_keys(sha256, new in the cut)"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    rows = R.encode_references(
        prepared,
        encode_clip=None,
        encode_video=None,
        encode_audio=audio,
        latents_mean=[0.1] * 4,
        latents_std=[2.0] * 4,
        audio_latents_mean=[0.1] * 32,
        audio_latents_std=[2.0] * 32,
        raw_pixels=True,
        encode_clips=lambda px: [moments(p) for p in px],
        kept=kept,
    )
    t["encode_references(host side, stand-in encoders)"] = time.perf_counter() - t0
    return t, rows, rate, data.shape


kept = {}
out = []
for name in ("first use", "warm (rows kept)", "warm 2"):
    t, rows, rate, shape = request(kept)
    out.append((name, t))
t_nokeep = request({})[0]
out.append(("as before the cut (nothing kept)", t_nokeep))
print(
    json.dumps(
        {
            "load1": open("/proc/loadavg").read().split()[0],
            "wav": [rate, list(shape)],
            "kept": len(kept),
            "rows": [{"request": n, **{k: round(v * 1000, 1) for k, v in t.items()}} for n, t in out],
        }
    )
)
