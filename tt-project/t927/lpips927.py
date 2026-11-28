"""t927: LPIPS (alex) of each cached clip against its uncached one, 8 frames spread over the clip at full size.
Run: TORCH_HOME=/home/smarton/fasth3/data/t927/torch fasth3-cpu <python_env>/bin/python -I lpips927.py <out folder>
<frames per clip>. Clips are <case>_<arm>.mp4, arm `off` the uncached one. torchmetrics carries LPIPS's linear
layers; torchvision fetches the AlexNet backbone into TORCH_HOME once (hash-checked)."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from torchmetrics.functional.image.lpips import learned_perceptual_image_patch_similarity as lpips

out, step = Path(sys.argv[1]), max(1, (int(sys.argv[2]) - 1) // 8)
torch.set_num_threads(4)


def frames(path, n=8, w=1344, h=768):
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-vf", f"select='not(mod(n\\,{step}))'", "-vsync", "0"]
    raw = subprocess.run(cmd + ["-frames:v", str(n), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    return torch.from_numpy(np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3).copy()).permute(0, 3, 1, 2).float() / 127.5 - 1


for ref in sorted(out.glob("*_off.mp4")):
    case, r = ref.name[: -len("_off.mp4")], frames(ref)
    for clip in sorted(out.glob(case + "_*.mp4")):
        if clip != ref and ".part" not in clip.name:
            with torch.no_grad():
                print(f"LPIPS {case} {clip.stem[len(case) + 1:]} {lpips(frames(clip), r, net_type='alex').item():.4f}", flush=True)
