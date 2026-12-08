"""The control beside task 1520's rows: what the trims did to each clip, read apart from what the clip's content does.

Per pair: whether every luma plane of the trims-on clip equals the trims-off clip's byte for byte, the chroma gain
the trims applied at frame 0 (the picture gain) and from frame 8 on, and whether the ramp trim took a rise out of
frames 0-8 (gain at 8 below the gain at 0) or left the clip's own change alone. Usage: control1520.py DST CLIPS OUT
"""
import json
import sys
from pathlib import Path

import numpy as np


def luma_equal(on_path, off_path, w, h):
    size = w * h * 3 // 2
    on, off = np.memmap(on_path, np.uint8, "r"), np.memmap(off_path, np.uint8, "r")
    if on.size != off.size or on.size % size:
        return None, 0
    n = on.size // size
    differ = sum(
        not np.array_equal(on[k * size : k * size + w * h], off[k * size : k * size + w * h]) for k in range(n)
    )
    return differ == 0, n


def main(dst, clips, out):
    lines = []
    for path in sorted(Path(dst).glob("ex4s-*.json")):
        row = json.loads(path.read_text())
        name, w, h = row["name"], row["width"], row["height"]
        _, seconds, size, seed = name.split("-")
        stem = f"{clips}/v1t-ex4s-{seconds}-{size}-f8-%s-{seed}.yuv"
        equal, n = luma_equal(stem % "2p", stem % "2o", w, h)
        on, off = row["on"], row["off"]
        gains = [a / b for a, b in zip(on["ratio"], off["ratio"])]
        ramp_gain = gains[1] / gains[0]
        lines.append(
            f"{name} n={n} luma_bytes_equal={equal} gain_f0={gains[0]:.4f} gain_f8={gains[1]:.4f} "
            f"gain_last={gains[-1]:.4f} ramp_gain={ramp_gain:.4f} ramp_trimmed={int(ramp_gain < 0.995)} "
            f"off_f0-8={min(off['ramp']):.4f}-{max(off['ramp']):.4f} on_f0-8={min(on['ramp']):.4f}-{max(on['ramp']):.4f} "
            f"off_clip={off['ratio_min']:.4f}-{off['ratio_max']:.4f} on_clip={on['ratio_min']:.4f}-{on['ratio_max']:.4f}"
        )
        print(lines[-1], flush=True)
    Path(out).write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:4])
