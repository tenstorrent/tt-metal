"""Task 1526, run 5857: posted rows beside line 2 (PULSE) and line 9 (flash, pulse, colour shift) for the 15 s text
clips, where pulse1432.py's still mask finds no still pixel (a text clip moves everywhere over 15 s).
Whole frame less a 16 px border, pulse1432.py's own series() and region(): amp = step level at the latent-frame starts
(t mod 17 in 5, 9, 13) minus the level at the 11 other phases, grey levels. Beside it per clip: the mean Y, U, V of the
clip (a colour shift) and the largest frame-to-frame jump of the frame's mean Y (a flash).
  fasth3-cpu python scratch/pulsefull1526.py <root with out/> <out.txt>
"""
import subprocess
import sys

import numpy as np

sys.path.insert(0, "/home/smarton/fasth3/tt-metal/tt-project/t1438")
import pulse1432 as P  # noqa: E402

W, H = P.W, P.H
BOX = (16, 16, W - 32, H - 32)
SCENES = {"mo": ("mos", (44, 42, 43)), "sc1": ("sc1s", (43, 44, 45))}
ARMS = ("flashoff", "flashon", "flashld")


def planes(path):
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-threads", "4", "-i", path, "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"],
        capture_output=True,
        check=True,
    ).stdout
    a = np.frombuffer(raw, np.uint8).reshape(-1, H * W * 3 // 2)
    y = np.ascontiguousarray(a[:, : H * W]).reshape(-1, H, W)
    u = a[:, H * W : H * W + H * W // 4].mean(axis=1)
    v = a[:, H * W + H * W // 4 :].mean(axis=1)
    return y, u, v


def main(root, out):
    lines = [
        __doc__.strip().splitlines()[0],
        "box %s; rows per clip, then three-seed means; DENSE2 (flashld) is the spread arm" % (BOX,),
    ]
    means = {}
    for sc, (pre, seeds) in SCENES.items():
        for arm in ARMS:
            rows = []
            for s in seeds:
                name = "%s-%s-%s-n362-f6-t-s%d" % (arm, sc, pre, s)
                y, u, v = planes("%s/out/%s-%s/%s.mp4" % (root, arm, sc, name))
                r = P.region(P.series(y, box=BOX))
                my = y.reshape(len(y), -1).mean(axis=1)
                jump = float(np.abs(np.diff(my[1:])).max())
                row = (r["amp"], r["R"], r["F"], r["amp4"], float(my.mean()), float(u.mean()), float(v.mean()), jump)
                rows.append(row)
                lines.append(
                    "%-34s amp %+.4f  R %.3f  F %.3f  amp4 %.4f  period %d(ac %+.2f)  Y %.2f  U %.2f  V %.2f  maxYjump %.3f"
                    % (name, row[0], row[1], row[2], row[3], r["period"], r["ac"], row[4], row[5], row[6], row[7])
                )
                print(lines[-1], flush=True)
            m = np.array(rows).mean(axis=0)
            means[(sc, arm)] = m
            lines.append(
                "MEAN %-12s amp %+.4f  R %.3f  F %.3f  amp4 %.4f  Y %.2f  U %.2f  V %.2f  maxYjump %.3f"
                % ((arm + "-" + sc,) + tuple(m))
            )
    for sc in SCENES:
        off, on, ld = (means[(sc, a)] for a in ARMS)
        lines.append(
            "AGAINST flashoff-%s: ON amp %+.4f (DENSE2 %+.4f)  R %+.3f (%+.3f)  Y %+.2f (%+.2f)  U %+.2f (%+.2f)  V %+.2f (%+.2f)  maxYjump %+.3f (%+.3f)"
            % (
                sc,
                on[0] - off[0],
                ld[0] - off[0],
                on[1] - off[1],
                ld[1] - off[1],
                on[4] - off[4],
                ld[4] - off[4],
                on[5] - off[5],
                ld[5] - off[5],
                on[6] - off[6],
                ld[6] - off[6],
                on[7] - off[7],
                ld[7] - off[7],
            )
        )
    open(out + ".tmp", "w").write("\n".join(lines) + "\n")
    import os

    os.replace(out + ".tmp", out)
    print("\n".join(lines[-8:]))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
