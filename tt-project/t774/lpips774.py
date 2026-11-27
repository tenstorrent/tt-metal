"""t774: LPIPS (alex) of each cached clip against its uncached one, 8 frames at full size.
Run: fasth3-score --py lpips774.py <out folder>. Clips are <case>_<arm>.mp4, arm `off` the uncached one."""
import subprocess
import sys
from pathlib import Path

import lpips
import numpy as np
import torch


def frames(path, n=8, w=1344, h=768):
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-vf", "select='not(mod(n\\,20))'", "-vsync", "0"]
    raw = subprocess.run(cmd + ["-frames:v", str(n), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    return torch.from_numpy(np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3).copy()).permute(0, 3, 1, 2).float() / 127.5 - 1


model = lpips.LPIPS(net="alex")
out = Path(sys.argv[1])
for ref in sorted(out.glob("*_off.mp4")):
    case, r = ref.name[: -len("_off.mp4")], frames(ref)
    for clip in sorted(out.glob(case + "_*.mp4")):
        if clip != ref:
            with torch.no_grad():
                print(f"LPIPS {case} {clip.stem[len(case) + 1:]} {model(r, frames(clip)).mean().item():.4f}", flush=True)
