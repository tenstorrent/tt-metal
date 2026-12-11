#!/usr/bin/env python3
"""Task 1495: a first read of a finished clip while its fetch still runs: frames 0..24 and 120 of the 243 are here.
D and dy on the lossless frames 0..12 by the code of the final rows (look1490.read on the frames as yuv420p, as
rows1495.py makes it), the look sheets of rows1495.py without frame 242, the sign window against frame 0 and the whole
luma at 0, 8, 24, 120. No raw export here, so no flicker row and no fur detail row: rows1495.py gives those on all frames.

  first1495.py <frames folder> <out folder> <tag, e.g. W-s43-first>
Run on blx04: tt-project/harness/bin/fasth3-cpu python_env/bin/python -I tt-project/t1495/first1495.py ...
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rows1495 as r  # noqa: E402  (reads sys.argv[2] as its out folder)

np, Image, lk, m, m31 = r.np, r.Image, r.lk, r.m, r.m31


def luma(p):
    a = np.asarray(Image.open(p).convert("RGB"), np.float32)
    return 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]


def main():
    src, tag = Path(sys.argv[1]), sys.argv[3]
    r.OUT.mkdir(parents=True, exist_ok=True)
    assert Image.open(src / "0000.png").size == (m.W, m.H)
    yuv = r.OUT / f"{tag}-f0-{lk.N - 1}.yuv"
    m31.ff("-framerate", m.FPS, "-start_number", "0", "-i", src / "%04d.png", "-frames:v", str(lk.N), "-vf",
           f"scale=out_color_matrix=bt601:out_range=tv:flags={m.ACC}", "-pix_fmt", "yuv420p", "-f", "rawvideo", yuv)
    raw = yuv.read_bytes()
    assert len(raw) == lk.N * m.W * m.H * 3 // 2, len(raw)
    rows = {"tag": tag, "read_on": f"lossless frames 0..{lk.N - 1} of the 1344x768 clip (PNG as yuv420p)", "lossless": lk.read(raw)}
    sx, sy, sw, sh = m31.WIN["sign"]
    y = {t: luma(src / f"{t:04d}.png") for t in (0, 8, 12, 24, 120)}
    s0 = y[0][sy:sy + sh, sx:sx + sw].ravel()
    rows["sign_pcc_to_f0"] = {str(t): round(float(np.corrcoef(s0, y[t][sy:sy + sh, sx:sx + sw].ravel())[0, 1]), 4) for t in (8, 12, 24, 120)}
    rows["sign_step_f23_f24"] = round(float(np.abs(luma(src / "0024.png") - luma(src / "0023.png"))[sy:sy + sh, sx:sx + sw].mean()), 4)
    rows["luma_whole_png"] = {str(t): round(float(y[t].mean()), 2) for t in (0, 8, 24, 120)}
    r.LOOK = (0, 8, 12, 24, 120)
    r.sheet(src, tag, rows["lossless"]["dy_1_12"])
    (r.OUT / f"rows-{tag}.json").write_text(json.dumps(rows, indent=1))
    ll = rows["lossless"]
    print(f"{tag}: D lossless {ll['D']} px (edge {ll['edge']}); dy 1-12 {ll['dy_1_12']}; dx {ll['dx_1_12']}\n"
          f"  sign pcc to f0 {rows['sign_pcc_to_f0']}; sign |f24-f23| {rows['sign_step_f23_f24']}; whole luma {rows['luma_whole_png']}")


if __name__ == "__main__":
    main()
