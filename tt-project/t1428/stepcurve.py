#!/usr/bin/env python3
"""Step curve of the chunk-join fix, drawn from task #1299's own rows (tt-project/t1299/rows-device.txt).

The step of the join fix is too small to see in a difference video, so the page shows the measured curve:
s[t] = mean |frame t - frame t-1| on the leaves window, lossless frames, in grey levels a frame, for the frames
around three joins. Nothing is measured here: the numbers are copied from that file.
Run: tt-project/harness/bin/fasth3-cpu /home/smarton/fasth3/tt-metal/python_env/bin/python tt-project/t1428/stepcurve.py
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = "/home/smarton/fasth3/private/fix-evidence/made/chunk-join/step-curve.png"
FRAMES = [(16, 17, 18, 19, 20, 21, 22), (33, 34, 35, 36, 37, 38, 39), (50, 51, 52, 53, 54, 55, 56)]
ROWS = {
    "float join on the CPU (reference)": ("#555555", "--", [
        (0.606, 1.039, 1.192, 0.532, 0.784, 0.990, 1.148), (0.485, 0.897, 1.074, 0.527, 0.483, 0.502, 0.876),
        (0.464, 0.877, 1.041, 0.473, 0.460, 0.499, 0.785)]),
    "before the fix (blx04 job 366)": ("#c0392b", "-", [
        (0.631, 1.091, 1.236, 0.572, 0.989, 1.026, 1.196), (0.503, 0.947, 1.095, 0.583, 0.670, 0.540, 0.927),
        (0.483, 0.936, 1.077, 0.525, 0.666, 0.547, 0.852)]),
    "after the fix (blx04 job 707)": ("#1f77b4", "-", [
        (0.631, 1.091, 1.266, 0.596, 0.841, 1.040, 1.228), (0.503, 0.947, 1.126, 0.599, 0.532, 0.563, 0.968),
        (0.483, 0.936, 1.107, 0.544, 0.517, 0.564, 0.891)]),
}


def main():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True)
    for i, ax in enumerate(axes):
        for label, (colour, style, rows) in ROWS.items():
            ax.plot(FRAMES[i], rows[i], style, color=colour, marker="o", markersize=4, linewidth=1.6, label=label)
        fade = FRAMES[i][4]
        ax.axvline(fade, color="#999999", linewidth=0.8, linestyle=":")
        ax.annotate("fade frame %d" % fade, (fade, 1.27), ha="center", fontsize=8, color="#555555")
        ax.set_xticks(FRAMES[i])
        ax.set_xlabel("frame")
        ax.set_ylim(0.4, 1.32)
        ax.grid(True, alpha=0.25)
    axes[0].set_ylabel("change from the frame before, grey levels (of 255)")
    axes[0].legend(loc="lower left", fontsize=8)
    fig.suptitle("Chunk-join step on the leaves window, seed 44, lossless frames (task #1299's rows). At the fade frame the "
                 "old join sits about 0.2 grey levels\nover the float join, the fix about 0.05: under 2 of 255 levels even at "
                 "8 times gain, so no difference video can show it.", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(OUT + ".tmp.png", dpi=110)
    os.replace(OUT + ".tmp.png", OUT)
    print(OUT)


if __name__ == "__main__":
    main()
