#!/usr/bin/env python
"""t1795: is the dark middle of clips with reference pictures a colour-space issue?  CPU evidence.

One picture goes through the start/last picture path (fl2va keyframes), the reference picture path
(anchored and free) and the authors' code; the tensor that enters the VAE encoder and the clean
condition rows after it are compared.  The same picture is then written into video files (our own
export and foreign colour tags), read back as a reference video is read, and compared again.

usage: colour1795.py <tree at origin/ltx-rt>      (CPU only; run it through fasth3-cpu)
"""
import importlib
import importlib.util
import json
import os
import subprocess
import sys
import time
import types

import numpy as np
import torch
from PIL import Image, ImageOps

TREE = sys.argv[1]
OUT = "/home/smarton/fasth3/data/ref-colour"
VAE_DIR = "/home/smarton/models/minimax-h3/vae"
ARM = "/home/smarton/fasth3/data/t1524/lxr-fl"  # device clip: reference route, first + last pictures, no sheet
PIC = ARM + "/anchor-first.png"  # 1344x768, the picture the device arm and the authors' run both read
PIC_LAST = ARM + "/anchor-last.png"
JPG = "/home/smarton/chat-int/deploy/monitor/mode_matrix_inputs/ex4/first.jpg"  # its 1920x1088 source
W, H = 1344, 768
torch.set_num_threads(4)
torch.set_grad_enabled(False)

# Our tree's picture modules, without the package __init__ that needs a built ttnn.
for name in ("models", "models.tt_dit", "models.tt_dit.pipelines", "models.tt_dit.pipelines.minimax_h3"):
    mod = types.ModuleType(name)
    mod.__path__ = [os.path.join(TREE, *name.split("."))]
    sys.modules[name] = mod
P = "models.tt_dit.pipelines.minimax_h3."
cond = importlib.import_module(P + "conditioning")
packing = importlib.import_module(P + "packing")
pref = importlib.import_module(P + "packing_ref2va")
refs = importlib.import_module(P + "references")

# The authors' code (diffusers 0.40.0 with the released modular pipeline).
from diffusers.models.autoencoders.autoencoder_kl_minimax_h3 import AutoencoderKLMiniMaxH3  # noqa: E402
from diffusers.modular_pipelines.minimax_h3 import references as a_refs  # noqa: E402
from diffusers.modular_pipelines.minimax_h3.encoders import encode_vae_condition  # noqa: E402
from diffusers.utils import load_image  # noqa: E402

A_MEAN, A_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
res = {"tree": subprocess.run(["git", "-C", TREE, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()}
RESUME = os.environ.get("COLOUR1795_RESUME") == "1"  # keep the parts an earlier run already wrote
ROWS_FOR = ("ours_export", "bt709_tv_untagged", "bt601_full_untagged")
if RESUME:
    res.update(json.load(open(OUT + "/colour1795.json")))
t0 = time.time()


def log(*a):
    print(f"[{time.time() - t0:6.1f}s]", *a, flush=True)


def save():
    tmp = OUT + "/colour1795.json.tmp"
    with open(tmp, "w") as f:
        json.dump(res, f, indent=1)
    os.replace(tmp, OUT + "/colour1795.json")


def stats(t):
    t = t.float()
    c = t.reshape(t.shape[0], 3, -1) if t.dim() == 5 else t.reshape(1, 3, -1)
    return {
        "shape": list(t.shape),
        "min": [round(float(v), 6) for v in c.amin(dim=(0, 2))],
        "max": [round(float(v), 6) for v in c.amax(dim=(0, 2))],
        "mean": [round(float(v), 6) for v in c.mean(dim=(0, 2))],
    }


def pcc(a, b):
    return float(np.corrcoef(a.flatten().double().numpy(), b.flatten().double().numpy())[0, 1])


def rows_cmp(a, b):
    a, b = a.reshape(-1, a.shape[-1]).float(), b.reshape(-1, b.shape[-1]).float()
    d = a - b
    return {
        "pcc": round(pcc(a, b), 6),
        "max_abs_diff": round(float(d.abs().max()), 6),
        "mean_offset": round(float(d.mean()), 6),
        "max_abs_mean_offset_per_row_channel": round(float(d.mean(dim=0).abs().max()), 6),
        "rows": list(a.shape),
    }


def luma601(rgb):  # full-range BT.601 luma of uint8 RGB, 0..255
    rgb = np.asarray(rgb, dtype=np.float64)
    return 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]


def tv(y):  # how the read scripts map a picture's luma onto a clip's stored Y plane
    return 16.0 + y * 219.0 / 255.0


def u8_cmp(a, b):
    a, b = np.asarray(a), np.asarray(b)
    d = a.astype(np.float64) - b.astype(np.float64)
    return {
        "max_abs_diff_levels": float(np.abs(d).max()),
        "mean_diff_rgb_levels": [round(float(v), 3) for v in d.reshape(-1, 3).mean(axis=0)],
        "luma_mean_diff_levels_full": round(float((luma601(a) - luma601(b)).mean()), 3),
        "luma_mean_diff_levels_tv": round(float((luma601(a) - luma601(b)).mean() * 219 / 255), 3),
        "luma_mean_abs_diff_levels_full": round(float(np.abs(luma601(a) - luma601(b)).mean()), 3),
    }


# ---------------------------------------------------------------- 0. the uint8 -> tensor map, no VAE
# Every value 0..255 in each channel through both normalisers and the authors' formula.
ramp = np.zeros((16, 256, 3), dtype=np.uint8)
ramp[:] = np.arange(256, dtype=np.uint8)[None, :, None]
ramp_img = Image.fromarray(ramp)
k = cond.normalize_keyframe_pixels(ramp_img)  # (1, 3, 1, H, W)
r = refs.normalize_reference_pixels(torch.from_numpy(ramp)[None])  # frames-first uint8 -> (1, 3, T, H, W)
a = torch.from_numpy(ramp).permute(2, 0, 1)[None, :, None].float().div(255.0)
a = (a - torch.tensor(A_MEAN).view(1, 3, 1, 1, 1)) / torch.tensor(A_STD).view(1, 3, 1, 1, 1)
v = torch.arange(256, dtype=torch.float32) / 255.0
ideal = torch.stack([(v - m) / s for m, s in zip(A_MEAN, A_STD)])  # (3, 256): linear, 0 -> -m/s, 255 -> (1-m)/s
res["ramp"] = {
    "what": "values 0..255 in every channel; the tensor each normaliser makes against (v/255 - mean)/std",
    "keyframe_vs_reference_max_abs_diff": float((k - r.reshape(k.shape)).abs().max()),
    "keyframe_vs_authors_max_abs_diff": float((k - a).abs().max()),
    "keyframe_vs_linear_full_range_max_abs_diff": float((k[0, :, 0, 0, :] - ideal).abs().max()),
    "value0": [round(float(x), 4) for x in k[0, :, 0, 0, 0]],
    "value255": [round(float(x), 4) for x in k[0, :, 0, 0, 255]],
    "pixel_mean_std_ours": [list(cond.MINIMAX_H3_PIXEL_MEAN), list(cond.MINIMAX_H3_PIXEL_STD)],
    "pixel_mean_std_authors": [list(A_MEAN), list(A_STD)],
}
log("ramp", res["ramp"])
save()

# ---------------------------------------------------------------- 1. the VAE encoder, on CPU in fp32
log("loading the VAE")
vae = AutoencoderKLMiniMaxH3.from_pretrained(VAE_DIR, torch_dtype=torch.float32).eval()
vae.decoder = None
LAT_MEAN, LAT_STD = vae.config.latents_mean, vae.config.latents_std
seen = []
vae.encoder.register_forward_pre_hook(lambda m, args: seen.append(args[0].detach().clone()))
log("VAE loaded")


def via_keyframe(img, stretch):
    """fl2va: what pipeline __call__ does with `image` / `last_image` (l.2876, l.2908, _encode_keyframes_host)."""
    seen.clear()
    src = ImageOps.exif_transpose(img).convert("RGB")
    key = packing.prepare_keyframe_image(src, H, W, stretch=stretch)
    rows = cond.encode_keyframes([key], vae._encode_clip, LAT_MEAN, LAT_STD, (1, 2, 2))
    return seen[-1], rows, key


def via_reference(img, anchor):
    """ref2va: prepare_references + encode_references, as _call_ref2va calls them (host encoder)."""
    seen.clear()
    prepared, _ = refs.prepare_references(
        [pref.MiniMaxH3Reference(image=img, anchor=anchor)], 243, 16000, target_height=H, target_width=W
    )
    rows, _ = refs.encode_references(
        prepared,
        encode_clip=vae._encode_clip,
        encode_video=None,
        encode_audio=None,
        latents_mean=LAT_MEAN,
        latents_std=LAT_STD,
        audio_latents_mean=[0.0] * 32,
        audio_latents_std=[1.0] * 32,
        patch_size=(1, 2, 2),
    )
    return seen[-1], rows, prepared[0].image


def via_authors(path_or_img):
    """The authors' code: load_image, then encode_vae_condition as its keyframe and reference steps call it."""
    seen.clear()
    img = load_image(path_or_img)
    px = torch.from_numpy(np.array(img)).permute(2, 0, 1)[None, :, None]
    lat = encode_vae_condition(vae, px, A_MEAN, A_STD)
    return seen[-1], packing.patchify_video_latents(lat, (1, 2, 2)), img


pic = Image.open(PIC)
log("picture", pic.size, pic.mode)
kp, kr, kimg = via_keyframe(pic, stretch=True)
log("keyframe path done")
if not RESUME:
    rp, rr, rimg = via_reference(Image.open(PIC), "first")
    log("anchored reference path done")
    fp_, fr, fimg = via_reference(Image.open(PIC), None)
    log("free reference path done", fimg.size)
    ap, ar, aimg = via_authors(PIC)
    log("authors' path done")
    res["picture"] = {
        "file": PIC,
        "pixels_keyframe": stats(kp),
        "pixels_reference_anchored": stats(rp),
        "pixels_reference_free": stats(fp_),
        "pixels_authors": stats(ap),
        "free_reference_size": list(fimg.size),
        "pixels_max_abs_diff": {
            "keyframe_vs_reference_anchored": float((kp - rp).abs().max()),
            "keyframe_vs_reference_free": float((kp - fp_).abs().max()) if kp.shape == fp_.shape else "other size",
            "keyframe_vs_authors": float((kp - ap).abs().max()),
        },
        "rows_keyframe_vs_reference_anchored": rows_cmp(kr, rr),
        "rows_keyframe_vs_reference_free": rows_cmp(kr, fr) if kr.numel() == fr.numel() else "other size",
        "rows_keyframe_vs_authors": rows_cmp(kr, ar),
    }
    log(json.dumps(res["picture"], indent=1))
    save()

# The rows the device made for the same pictures on the reference route (task 1524, arm lxr-fl).
dev_blocks = {}
try:
    dev = torch.load(ARM + "/anchors.pt", map_location="cpu")
    dev_blocks = {b["name"]: b["rows"].float() for b in dev["blocks"]}
    res["device_rows_1524"] = {
        "what": "clean rows the device encoder made on the reference route (anchors.pt of the recorded clip) "
        "against the start-picture path here on CPU in fp32; offsets are device minus CPU",
        "state": dev.get("state"),
        "first": rows_cmp(dev_blocks["first"], kr),
    }
    log("device rows", json.dumps(res["device_rows_1524"]))
except Exception as e:  # the record's layout is not ours to assume
    res["device_rows_1524"] = {"error": repr(e)}
    log("device rows: could not read", repr(e))
save()

if not RESUME:
    # The 1920x1088 source through both resizes (geometry: the first keyframe is stretched, an anchor is cover-cropped).
    jpg = Image.open(JPG)
    jp, jr, jimg = via_keyframe(jpg, stretch=True)
    cp, cr, cimg = via_keyframe(jpg, stretch=False)
    sp, sr, simg = via_reference(Image.open(JPG), "first")
    res["source_jpg"] = {
        "file": JPG,
        "size": list(jpg.size),
        "pixels_keyframe_stretched": stats(jp),
        "pixels_keyframe_cover": stats(cp),
        "pixels_reference_anchored": stats(sp),
        "pixels_max_abs_diff": {
            "keyframe_cover_vs_reference_anchored": float((cp - sp).abs().max()),
            "keyframe_stretched_vs_reference_anchored": float((jp - sp).abs().max()),
        },
        "luma_mean_levels_tv": {
            "keyframe_stretched": round(float(tv(luma601(jimg)).mean()), 3),
            "keyframe_cover": round(float(tv(luma601(cimg)).mean()), 3),
            "reference_anchored": round(float(tv(luma601(simg)).mean()), 3),
        },
        "rows_keyframe_cover_vs_reference_anchored": rows_cmp(cr, sr),
        "rows_keyframe_stretched_vs_reference_anchored": rows_cmp(jr, sr),
    }
    log(json.dumps(res["source_jpg"], indent=1))
    save()

# ---------------------------------------------------------------- 2. a frame from a video file against the picture
rgb = np.asarray(Image.open(PIC).convert("RGB"))


def to_yuv420(rgb):  # BT.601, limited range, as the device's rgb_to_yuv does it; PyAV's yuv420p layout
    f = rgb.astype(np.float64)
    R, G, B = f[..., 0], f[..., 1], f[..., 2]
    y = 16 + 219 * (0.299 * R + 0.587 * G + 0.114 * B) / 255
    u = 128 + 224 * (-0.168736 * R - 0.331264 * G + 0.5 * B) / 255
    v_ = 128 + 224 * (0.5 * R - 0.418688 * G - 0.081312 * B) / 255
    h, w = y.shape
    sub = lambda p: p.reshape(h // 2, 2, w // 2, 2).mean(axis=(1, 3))  # noqa: E731
    out = np.empty((h * 3 // 2, w), dtype=np.uint8)
    q = lambda p: np.clip(np.rint(p), 0, 255).astype(np.uint8)  # noqa: E731
    out[:h] = q(y)
    out[h : h + h // 4] = q(sub(u)).reshape(h // 4, w)
    out[h + h // 4 :] = q(sub(v_)).reshape(h // 4, w)
    return out


class _Quiet:
    def __getattr__(self, name):
        return lambda *a, **k: None


if "loguru" not in sys.modules:
    try:
        import loguru  # noqa: F401
    except ImportError:
        sys.modules["loguru"] = types.SimpleNamespace(logger=_Quiet())
spec = importlib.util.spec_from_file_location("t1795_video", os.path.join(TREE, "models/tt_dit/utils/video.py"))
video = importlib.util.module_from_spec(spec)
sys.modules["t1795_video"] = video  # dataclasses look the module up by name
spec.loader.exec_module(video)

N = 25
files = {}
# (a) our own export: the tree's exporter fed BT.601 limited planes, as a served clip is written.
files["ours_export"] = OUT + "/v-ours-export.mp4"
try:
    video.export_video_audio_yuv(np.repeat(to_yuv420(rgb)[None], N, axis=0), files["ours_export"], fps=24)
except Exception as e:
    log("our export failed", repr(e)[:300])
    files.pop("ours_export")
# (b) the first 25 frames of a real device clip through the same exporter.
real = np.memmap(ARM + "/frames.yuv", dtype=np.uint8, mode="r").reshape(-1, H * 3 // 2, W)
files["device_frames_export"] = OUT + "/v-device-frames-export.mp4"
try:
    video.export_video_audio_yuv(np.ascontiguousarray(real[:N]), files["device_frames_export"], fps=24)
except Exception as e:
    log("export of the device frames failed", repr(e)[:300])
    files.pop("device_frames_export")
# (c) foreign files, made with ffmpeg from the same picture.
FF = ["/usr/bin/ffmpeg", "-v", "error", "-y", "-loop", "1", "-framerate", "24", "-i", PIC, "-frames:v", str(N)]
X264 = ["-c:v", "libx264", "-crf", "12", "-preset", "veryfast"]
foreign = {
    "bt709_tv_tagged": (
        ["-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p"],
        ["-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv"],
    ),
    "bt709_tv_untagged": (["-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p"], []),
    "bt601_full_tagged": (
        ["-vf", "scale=out_color_matrix=bt601:out_range=pc,format=yuv420p"],
        ["-colorspace", "smpte170m", "-color_range", "pc"],
    ),
    "bt709_full_tagged": (
        ["-vf", "scale=out_color_matrix=bt709:out_range=pc,format=yuv420p"],
        ["-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "pc"],
    ),
    "bt601_full_untagged": (["-vf", "scale=out_color_matrix=bt601:out_range=pc,format=yuv420p"], []),
}
for name, (vf, tags) in foreign.items():
    files[name] = f"{OUT}/v-{name.replace('_', '-')}.mp4"
    done = subprocess.run(FF + vf + X264 + tags + [files[name]], capture_output=True, text=True)
    if done.returncode:
        log("ffmpeg failed", name, done.stderr[-300:])
        files.pop(name)

res["video"] = {}
mid = N // 2
def video_row(name, path):
    probe = subprocess.run(
        ["/usr/bin/ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=pix_fmt,color_range,color_space,color_transfer,color_primaries", "-of", "json", path],
        capture_output=True, text=True,
    )  # fmt: skip
    tags = json.loads(probe.stdout)["streams"][0] if probe.returncode == 0 else {"error": probe.stderr[-200:]}
    frames, fps, _ = pref.decode_reference_video(path)
    a_frames = a_refs._decode_video_file(path)[0]
    row = {"file": path, "tags": tags, "frames": list(frames.shape), "fps": fps,
           "ours_vs_authors_decode_max_abs_diff": float(np.abs(frames.astype(int) - a_frames.astype(int)).max())}  # fmt: skip
    if name == "device_frames_export":
        # No picture to hold against: the decoded frame's luma against the Y plane the device wrote.
        y_file = tv(luma601(frames[mid]))
        y_dev = real[mid, :H].astype(np.float64)
        row["decoded_luma_minus_device_Y_mean_levels_tv"] = round(float((y_file - y_dev).mean()), 3)
        row["decoded_luma_minus_device_Y_mean_abs_levels_tv"] = round(float(np.abs(y_file - y_dev).mean()), 3)
    else:
        row["frame_vs_picture_uint8"] = u8_cmp(frames[mid], rgb)
        if name in ROWS_FOR:  # one VAE encode each: the files where a shift can show, and our own
            vp, vr, _ = via_keyframe(Image.fromarray(frames[mid]), stretch=True)
            row["pixels_frame"] = stats(vp)
            row["pixels_max_abs_diff_vs_picture"] = float((vp - kp).abs().max())
            row["rows_frame_vs_picture"] = rows_cmp(vr, kr)
        # as a reference video is prepared: resample to 24 fps, onto the canvas
        try:
            prepared, _ = refs.prepare_references(
                [pref.MiniMaxH3Reference(video=frames, fps=fps)], 243, 16000, target_height=H, target_width=W
            )
            pf = np.asarray(prepared[0].frames)
            row["prepared_reference_frames"] = list(pf.shape)
            if pf.shape[1:] == rgb.shape:
                row["prepared_frame_vs_picture_uint8"] = u8_cmp(pf[min(mid, len(pf) - 1)], rgb)
        except Exception as e:
            row["prepared_reference_frames"] = "not prepared: " + repr(e)[:200]
    res["video"][name] = row
    log(name, json.dumps(row))
    save()


for name, path in files.items():
    try:
        video_row(name, path)
    except Exception as e:  # one file's failure does not stop the others
        res["video"][name] = {"file": path, "error": repr(e)[:300]}
        log(name, "failed", repr(e)[:300])
        save()

# ---------------------------------------------------------------- 3. what the device clip of record shows, and what a mismatch would look like
y_first, y_last = luma601(rgb), luma601(np.asarray(Image.open(PIC_LAST).convert("RGB")))
arm = {str(i): round(float(real[i, :H].mean()), 3) for i in (0, 8, 24, 120, len(real) - 1)}
lin = lambda c: np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)  # noqa: E731
enc = lambda c: np.where(c <= 0.0031308, c * 12.92, 1.055 * np.clip(c, 0, None) ** (1 / 2.4) - 0.055)  # noqa: E731
f = rgb.astype(np.float64) / 255
res["record_1524_lxr_fl"] = {
    "what": "device clip on the reference route with the first and last picture only (no sheet), seed 44: "
    "stored Y means, against the pictures' luma mapped as the read scripts map it (16 + y*219/255)",
    "clip_Y_mean": arm,
    "first_picture_luma_tv": round(float(tv(y_first).mean()), 3),
    "last_picture_luma_tv": round(float(tv(y_last).mean()), 3),
    "frame0_minus_first_picture": round(arm["0"] - float(tv(y_first).mean()), 3),
    "last_frame_minus_last_picture": round(arm[str(len(real) - 1)] - float(tv(y_last).mean()), 3),
    "frame24_minus_first_picture": round(arm["24"] - float(tv(y_first).mean()), 3),
    "frame120_minus_first_picture": round(arm["120"] - float(tv(y_first).mean()), 3),
}
res["mismatch_signatures"] = {
    "what": "the luma change of this picture, in levels of the clip's Y plane, if its values were misread on the way "
    "in: each one moves the anchored frame itself by this much, and no such offset is seen at frame 0",
    "limited_values_fed_as_full (16..235 into the encoder)": round(float((tv(tv(y_first)) - tv(y_first)).mean()), 3),
    "full_values_expanded_as_limited": round(
        float((tv(np.clip((y_first - 16) * 255 / 219, 0, 255)) - tv(y_first)).mean()), 3
    ),
    "sRGB_decoded_to_linear": round(float((tv(luma601(lin(f) * 255)) - tv(y_first)).mean()), 3),
    "linear_encoded_to_sRGB": round(float((tv(luma601(enc(f) * 255)) - tv(y_first)).mean()), 3),
}
log(json.dumps(res["record_1524_lxr_fl"], indent=1))
log(json.dumps(res["mismatch_signatures"], indent=1))
# The device's rows for the last picture against the start-picture path on CPU (one more encode).
if dev_blocks.get("last") is not None:
    _, lr, _ = via_keyframe(Image.open(PIC_LAST), stretch=False)
    res["device_rows_1524"]["last"] = rows_cmp(dev_blocks["last"], lr)
    log("device rows, last", json.dumps(res["device_rows_1524"]["last"]))
    save()
res["wall_s"] = round(time.time() - t0, 1)
save()
log("DONE")
