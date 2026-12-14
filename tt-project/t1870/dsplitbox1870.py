"""t1870 decode split, ON yyz2-d30u08, CPU only, light reads: the device-side borders of one arm at frames 0, 8, 24, 120.

Reads (never writes) the arm's saved files: dump/vae-latent.npy (hash check: file and array bytes),
dump/vae-rgb-raw.npy (mmap, four frames), s42/frames.yuv (memmap, planar yuv420), clips/<arm>-s42.mp4 (PyAV of the
box's venv, decoded up to frame 120). Writes under <out>/<arm>: dev-raw-fNNN.npy (fp32 [3,H,W] as the device VAE
returned it), yuv-y.npy and mp4-y.npy (uint8 [4,H,W], Y planes as stored), still-mask.npy (bool [H,W]), box.json.

Still pixels: the tree's h3_clip_measures.still_mask on the raw YUV, the way picture_offsets uses it: the stored Y
planes, the 16 px border dropped, |5x5 mean of frame 24 - 5x5 mean of frame 8| < 3.
Use: python -u dsplitbox1870.py <tree> <t1870 folder> <out> <arm> [<arm> ...]
"""
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

FRAMES = (0, 8, 24, 120)
W, H, N = 1344, 768, 243
MARGIN = 16
MEAN = np.array([0.485, 0.456, 0.406], np.float32).reshape(3, 1, 1)
STD = np.array([0.229, 0.224, 0.225], np.float32).reshape(3, 1, 1)


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def y_tv(rgb):  # rgb [3,H,W] in 0-1 -> BT.601 tv-range Y (16-235), float
    return 16.0 + 219.0 * (0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2])


def main():
    tree, q, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    try:
        spec = importlib.util.spec_from_file_location(
            "h3cm", tree / "models/tt_dit/tests/models/ltx/tools/h3_clip_measures.py")
        h3cm = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(h3cm)
        mask_from = "the tree's h3_clip_measures.trim + still_mask"
    except Exception as e:  # noqa: BLE001
        h3cm, mask_from = None, f"inline copy of the tree's still_mask (import failed: {type(e).__name__})"

    for arm in sys.argv[4:]:
        o = out / arm
        o.mkdir(parents=True, exist_ok=True)
        info = {"arm": arm, "frames": list(FRAMES), "mask_from": mask_from}
        dump = q / "out" / arm / "dump"
        lat = np.load(dump / "vae-latent.npy", mmap_mode="r")
        info["latent"] = {"file_sha256": sha(dump / "vae-latent.npy"),
                          "array_bytes_sha256": hashlib.sha256(np.ascontiguousarray(lat).tobytes()).hexdigest(),
                          "shape": list(lat.shape), "dtype": str(lat.dtype)}

        # raw YUV: Y planes, the still mask, mean Y of every frame
        yuv = np.memmap(q / "out" / arm / "s42" / "frames.yuv", dtype=np.uint8, mode="r")
        assert yuv.size == N * H * W * 3 // 2, yuv.size
        yuv = yuv.reshape(N, H * 3 // 2, W)
        ysel = np.stack([np.array(yuv[f, :H]) for f in FRAMES])
        np.save(o / "yuv-y.npy", ysel)
        y8, y24 = np.array(yuv[8, :H], np.float32), np.array(yuv[24, :H], np.float32)
        pair = np.zeros((25, H, W), np.float32)
        pair[8], pair[24] = y8, y24
        if h3cm is not None:
            (trimmed,) = h3cm.trim(pair, MARGIN)
            inner = h3cm.still_mask(trimmed)
        else:
            def bms(a, k=5):
                c = np.cumsum(np.cumsum(np.pad(a, ((k, 0), (k, 0))), 0), 1)
                return (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) / (k * k)
            t = pair[:, MARGIN:-MARGIN, MARGIN:-MARGIN]
            inner = np.abs(bms(t[24]) - bms(t[8])) < 3
        mask = np.zeros((H, W), bool)
        mask[MARGIN:-MARGIN, MARGIN:-MARGIN] = inner
        np.save(o / "still-mask.npy", mask)
        info["still"] = {"share_of_frame": float(mask.mean()), "share_inside_margin": float(inner.mean())}
        info["yuv_mean_y_stored"] = [float(np.array(yuv[f, :H]).mean(dtype=np.float64)) for f in range(N)]
        info["yuv_mean_y_stored_still"] = [float(np.array(yuv[f, :H])[mask].mean(dtype=np.float64)) for f in range(N)]

        # device float RGB: four frames by mmap; which mapping to 0-1 does the stored YUV agree with?
        raw_path = dump / "vae-rgb-raw.npy"
        if raw_path.exists():
            raw = np.load(raw_path, mmap_mode="r")
            info["dev_raw"] = {"shape": list(raw.shape), "dtype": str(raw.dtype), "frames": {}}
            for k, f in enumerate(FRAMES):
                x = np.array(raw[0, :, f], np.float32)
                np.save(o / f"dev-raw-f{f:03d}.npy", x)
                a = np.clip((x + 1.0) * 0.5, 0, 1)        # [-1, 1] pixels (pixel_denorm folded into proj_out)
                b = np.clip(x * STD + MEAN, 0, 1)         # ImageNet-normalized pixels
                yy = ysel[k].astype(np.float32)
                info["dev_raw"]["frames"][str(f)] = {
                    "min": float(x.min()), "max": float(x.max()), "mean": float(x.mean(dtype=np.float64)),
                    "mean_abs_y_diff_if_minus1_1": float(np.abs(y_tv(a) - yy).mean()),
                    "mean_abs_y_diff_if_imagenet": float(np.abs(y_tv(b) - yy).mean())}
        else:
            info["dev_raw"] = {"missing": str(raw_path)}

        # MP4: PyAV of this venv, decoded in order up to the last wanted frame, Y planes as stored
        try:
            import av

            mp4 = q / "clips" / f"{arm}-s42.mp4"
            with av.open(str(mp4)) as c:
                s = c.streams.video[0]
                s.thread_type = "AUTO"
                s.codec_context.thread_count = 8
                cc = s.codec_context
                info["mp4"] = {"av": av.__version__, "library_versions": {k: list(v) for k, v in av.library_versions.items()},
                               "codec": cc.name, "pix_fmt": cc.pix_fmt, "width": cc.width, "height": cc.height,
                               "frames_in_stream": s.frames, "color_range": int(getattr(cc, "color_range", -1) or 0),
                               "colorspace": int(getattr(cc, "colorspace", -1) or 0)}
                got, means = {}, []
                for n, fr in enumerate(c.decode(s)):
                    if n == 0:
                        info["mp4"]["frame_format"] = fr.format.name
                        info["mp4"]["key_frame_0"] = bool(fr.key_frame)
                    yp = np.frombuffer(fr.planes[0], np.uint8).reshape(fr.height, fr.planes[0].line_size)[:, : fr.width]
                    means.append(float(yp.mean(dtype=np.float64)))
                    if n in FRAMES:
                        got[n] = yp.copy()
                    if n >= max(FRAMES):
                        break
                np.save(o / "mp4-y.npy", np.stack([got[f] for f in FRAMES]))
                info["mp4"]["mean_y_stored_frames_0_to_120"] = means
        except Exception as e:  # noqa: BLE001
            info["mp4"] = {"error": f"{type(e).__name__}: {str(e)[:300]}"}

        (o / "box.json").write_text(json.dumps(info, indent=1) + "\n")
        short = {k: info[k] for k in ("arm", "mask_from", "latent", "still")}
        short["dev_raw"] = info["dev_raw"].get("frames", info["dev_raw"])
        short["mp4"] = {k: v for k, v in info["mp4"].items() if k not in ("mean_y_stored_frames_0_to_120", "library_versions")}
        print(json.dumps(short), flush=True)


if __name__ == "__main__":
    main()
