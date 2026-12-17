# Task 1923: the two measures of the owner's agent's rows, rebuilt (no file of its folders is run).
#  flick:   still-area flicker = mean |frame - previous| (grey levels) on the stillest quarter of 32x32
#           blocks, frames 24..end, on a 672x384 grey copy (definition read from the agent's flick.py).
#  shimmer: fine-detail shimmer in a patch = mean |(hp[t-1] + hp[t+1]) / 2 - hp[t]| with hp = picture minus its
#           5x5 box blur, frames 215..242, full-size grey. This form and the wall patch PATCH give the agent's
#           figures on its own clips within about 3 % (calib2_1923.py; a - 2b + c reads twice as much).
import subprocess, sys, os, json
import numpy as np
from scipy.ndimage import uniform_filter

FF = ["ffmpeg", "-nostdin", "-loglevel", "error"]
PATCH = (1024, 120, 128, 128)  # x, y, w, h: lilac wall right of the small frame, up to the poster's left edge


def read_gray(path, size=None, first=0, last=None, raw=None):
    """Grey frames (T, H, W) float32. raw=(W, H): path is planar yuv420p frames (.npy or .yuv)."""
    if raw:
        W, H = raw
        a = (
            np.load(path, mmap_mode="r")
            if path.endswith(".npy")
            else np.memmap(path, np.uint8).reshape(-1, H * 3 // 2, W)
        )
        a = a[first : last + 1 if last is not None else None, :H, :]
        # tv range luma to the full-range grey ffmpeg gives for a tv-range clip
        y = np.clip((a.astype(np.float32) - 16.0) * (255.0 / 219.0), 0, 255)
        if size:
            raise ValueError("no scaling of raw frames here: encode first")
        return y
    vf = []
    if first or last is not None:
        vf.append(f"select='between(n\\,{first}\\,{last if last is not None else 10**9})'")
    if size:
        vf.append(f"scale={size[0]}:{size[1]}")
    cmd = (
        FF
        + ["-i", path]
        + (["-vf", ",".join(vf), "-vsync", "0"] if vf else [])
        + ["-pix_fmt", "gray", "-f", "rawvideo", "-"]
    )
    p = subprocess.run(cmd, capture_output=True, check=True)
    if size:
        W, H = size
    else:
        q = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=width,height",
                "-of",
                "csv=p=0",
                path,
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        W, H = map(int, q.stdout.strip().split(","))
    return np.frombuffer(p.stdout, np.uint8).reshape(-1, H, W).astype(np.float32)


def flick(path):
    W, H = 672, 384
    f = read_gray(path, size=(W, H))[24:]
    d = np.abs(np.diff(f, axis=0))
    b = d.reshape(d.shape[0], H // 32, 32, W // 32, 32).mean(axis=(0, 2, 4))
    v = np.sort(b.ravel())
    q = v[: max(1, len(v) // 4)]
    return {
        "still_quarter": float(q.mean()),
        "median": float(np.median(v)),
        "all": float(v.mean()),
        "frames": int(f.shape[0]),
    }


def shimmer_map(path, first=215, last=242, raw=None):
    """Per-pixel mean |(hp[t-1] + hp[t+1]) / 2 - hp[t]| over the frames first..last. (H, W) float32."""
    f = read_gray(path, first=first, last=last, raw=raw)
    hp = f - uniform_filter(f, size=(1, 5, 5), mode="nearest")
    d2 = (hp[2:] + hp[:-2]) / 2 - hp[1:-1]
    return np.abs(d2).mean(axis=0), np.sqrt((d2**2).mean(axis=0)), f.shape[0]


def patch_mean(m, patch=PATCH):
    x, y, w, h = patch
    return float(m[y : y + h, x : x + w].mean())


if __name__ == "__main__":
    patch = PATCH if sys.argv[1] == "-" else tuple(int(v) for v in sys.argv[1].split(","))
    for p in sys.argv[2:]:
        a, r, n = shimmer_map(p)
        fl = flick(p)
        print(
            json.dumps(
                {
                    "clip": os.path.basename(p),
                    "shimmer": round(patch_mean(a, patch), 4),
                    "flick": round(fl["still_quarter"], 4),
                    "frames": fl["frames"] + 24,
                    "patch": patch,
                }
            )
        )
