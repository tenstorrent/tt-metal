"""Task 2056: what every reader shares (paths, the clip's frames, the result file).

Arms: `srv` = decode tile overlap 64 as served (LEFT), `ov32` = overlap 32 (RIGHT). Lines: PASSLINE.md.
Clips: <out>/<model>/clip-<arm>-s<seed>.mp4 (243 frames, 1344x768). Every frame read is the mp4 decoded by ffmpeg to
rawvideo yuv420p; luma = its Y plane as it is (limited range, no scaling). T2056_OUT / T2056_READ / T2056_PRIV replace
the three folders (a test on other clips)."""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tt-project" / "t1966" / "h3tools"))
D = Path("/home/smarton/fasth3/data/t2056")
P = Path("/home/smarton/fasth3/private/t2056")
MODELS = {"flash": 6, "lx": 4, "hf": 8}  # forwards a clip
ARMS = ("srv", "ov32")
OVERLAP = {"srv": 64, "ov32": 32}
LABEL = {"srv": "overlap 64 (served)", "ov32": "overlap 32"}
SEEDS = (42, 43, 44)
W, H, FRAMES = 1344, 768, 243
AT = (0, 8, 24, 120)
NOTE = "luma lines are read on raw clips; the serving host corrects them for users"
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"


def out_dir(model):
    return Path(os.environ.get("T2056_OUT") or D / "out" / model)


def read_dir(model):
    p = Path(os.environ.get("T2056_READ") or D / "read" / model)
    p.mkdir(parents=True, exist_ok=True)
    return p


def priv_dir(model):
    p = Path(os.environ.get("T2056_PRIV") or P / model)
    p.mkdir(parents=True, exist_ok=True)
    return p


def clip(model, arm, seed):
    return out_dir(model) / ("clip-%s-s%s.mp4" % (arm, seed))


def start_picture(model):
    return D / "in" / "flash" / "first.png" if model == "flash" else Path("/home/smarton/fasth3/data/t1912/in/home.png")


def yuv(path):
    """The clip's frames as they are: frames x (W*H*3/2) of yuv420p (uint8)."""
    p = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-map", "0:v:0", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"],
        capture_output=True,
    )
    raw, one = p.stdout, W * H * 3 // 2
    if p.returncode or not raw or len(raw) % one:
        raise RuntimeError("cannot read %s: ffmpeg rc %s, %d bytes, %s" % (path, p.returncode, len(raw), p.stderr[-200:]))
    return np.frombuffer(raw, np.uint8).reshape(-1, one)


def luma(a):
    """frames x H x W view of the Y plane."""
    return a[:, : W * H].reshape(-1, H, W)


def rgb(frame):
    """One yuv420p frame, BT.601 limited range, as uint8 RGB (score1066.rgb)."""
    f = frame.astype(np.float32)
    y = (f[: W * H].reshape(H, W) - 16) * (255 / 219)
    u, v = (
        (f[a : a + W * H // 4].reshape(H // 2, W // 2).repeat(2, 0).repeat(2, 1) - 128) * (255 / 224)
        for a in (W * H, W * H * 5 // 4)
    )
    x = np.stack([y + 1.402 * v, y - 0.344136 * u - 0.714136 * v, y + 1.772 * u], -1)
    return np.clip(x + 0.5, 0, 255).astype(np.uint8)


def full_range(path):
    p = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=color_range", "-of", "csv=p=0", str(path)],
        capture_output=True,
        text=True,
    )
    return p.stdout.strip() == "pc"


def save(path, obj):
    tmp = Path(str(path) + ".part")
    tmp.write_text(json.dumps(obj, indent=1) + "\n")
    tmp.rename(path)


def load(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def r(v, n=4):
    return None if v is None else round(float(v), n)


def args():
    if len(sys.argv) != 3 or sys.argv[1] not in MODELS:
        sys.exit("usage: %s <flash|lx|hf> <seed>" % Path(sys.argv[0]).name)
    return sys.argv[1], int(sys.argv[2])
