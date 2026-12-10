"""Task 1633, CPU only: the pulse of a tx10 clip (RULE-add-1633.txt) on the whole frame.

pulse1432.py read takes the rule's pulse on the pixels that stay put through the clip. Scene mo of tx10 has none
(still 0%, its 'still' row is null), so this takes the same measure, with pulse1432.py's own luma, series and region,
on the whole frame without the 16 px border: amp = the mean change at the latent-frame starts minus the mean at the
plain phases, in grey levels (the frame's own mean change is taken out of every step).
Usage: pulse1634c.py PULSE1432_DIR OUT.json CLIP.mp4      (python -I, under fasth3-cpu)
"""
import json
import sys

sys.path.insert(0, sys.argv[1])
import pulse1432 as p  # noqa: E402


def main():
    out, clip = sys.argv[2:4]
    y = p.luma(clip)
    box = (p.M, p.M, p.W - 2 * p.M, p.H - 2 * p.M)
    whole = p.region(p.series(y, box=box))
    del whole["s"]
    with open(out, "w") as f:
        json.dump({"clip": clip, "frames": int(len(y)), "box": list(box), "whole": whole}, f)
    print(clip, "frames", len(y), "whole frame amp %.4f L %.4f plain %.4f" % (whole["amp"], whole["L"], whole["plain"]))


main()
