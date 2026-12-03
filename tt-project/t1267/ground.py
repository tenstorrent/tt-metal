"""Ground for the rule's dB limit: frame 0 of task 1194's start-picture pairs against the start picture."""
import subprocess, sys
import numpy as np
from PIL import Image

C = "/home/smarton/fasth3/private/hyperflow-8fwd/cpu-1344/clips/"
PIC = "/home/smarton/fasth3/private/hyperflow-8fwd/cpu-1344/stills/start-picture.png"
W, H = 1344, 768


def frame0(clip):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", clip, "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw[: W * H], np.uint8).reshape(H, W).astype(np.float64)


im = Image.open(PIC).convert("RGB")
print("picture", im.size)
a = np.asarray(im.resize((W, H), Image.LANCZOS) if im.size != (W, H) else im, np.float64)
pic = 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]
for name in ("cpu-lightx2v-4fwd", "twin-lightx2v-4fwd", "cpu-hyperflow-8fwd", "twin-hyperflow-8fwd"):
    y = np.clip((frame0(C + name + ".lossless.mkv") - 16) * 255 / 219, 0, 255)
    d = y - pic
    psnr = 10 * np.log10(255 ** 2 / np.mean(d ** 2))
    d0 = d - d.mean()
    psnr0 = 10 * np.log10(255 ** 2 / np.mean(d0 ** 2))
    print(f"{name}: psnr {psnr:.2f} dB, mean removed {psnr0:.2f} dB, mean diff {d.mean():+.2f}")
