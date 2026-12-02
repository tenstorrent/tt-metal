"""cut1140.py <clip.mp4> <stills folder>: the page's scene detector on one clip, model-free.

The rule is page1140.py's: a cut is a frame whose whole-frame change from the frame before is over 6 times the clip's
median change and over 8 grey levels. Prints one line for a notify: the cut's time or none, the two still windows
(first.py's: sign text 1150,300,192 and leaves 0,270,192) from frame 24 up to the first cut after frame 30 (the clip's
end without one), and the paths of two stills: 12 frames before and after that cut, frames 60 and 180 without one.
Run with `python -I` from another folder than the clips, through fasth3-cpu."""
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # -I leaves the script's folder out
import method1140 as M  # noqa: E402

FPS = 24


def window(g, x0, y0, side, a, b):  # page1140.py's
    d = np.diff(g[a:b, y0 : y0 + side, x0 : x0 + side], axis=0)
    return round(float(np.abs(d - d.mean((1, 2), keepdims=True)).mean()), 3) if len(d) else None


def still(clip, k, out):
    subprocess.run([M.FFMPEG, "-v", "error", "-y", "-i", str(clip), "-vf", f"select=eq(n\\,{k})", "-frames:v", "1", "-q:v", "2", str(out)],
                   check=True)
    return out


def main():
    clip, folder = Path(sys.argv[1]), Path(sys.argv[2])
    folder.mkdir(parents=True, exist_ok=True)
    w, h = M.size(clip)
    g = M.read(str(clip), w, h, "gray")
    whole = np.abs(np.diff(g, axis=0)).mean((1, 2))
    limit = max(8.0, 6 * float(np.median(whole)))
    cuts = [int(t) + 1 for t in np.nonzero(whole > limit)[0]]
    late = [c for c in cuts if c > 30]
    end = late[0] if late else len(g)
    wins = ", ".join(f"{name} {window(g, x0, y0, side, 24, end)}" for name, (x0, y0, side) in M.WINDOWS.items()) if (w, h) == (1344, 768) else "not 1344x768"
    a, b = (max(0, end - 12), min(len(g) - 1, end + 12)) if late else (60, min(180, len(g) - 1))
    sa, sb = (still(clip, k, folder / f"{clip.stem}-f{k:03d}.jpg") for k in (a, b))
    if late:
        where = f"cut at {end / FPS:.2f} s (frame {end} of {len(g)})" + (f"; all frames flagged: {cuts}" if len(cuts) > 1 else "")
        side = f"stills 12 frames before and after the cut: {sa} , {sb}"
    else:
        where = f"no cut ({len(g)} frames)" + (f"; flagged inside the first 30 frames: {cuts}" if cuts else "")
        side = f"stills at frames {a} and {b}: {sa} , {sb}"
    print(f"CUT {clip.stem}: scene detector: {where}; still windows from frame 24 to {'the cut' if late else 'the end'} "
          f"(mean change a frame, grey levels): {wins}; {side}")


if __name__ == "__main__":
    main()
