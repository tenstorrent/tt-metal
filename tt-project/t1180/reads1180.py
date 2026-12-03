#!/usr/bin/env python3
"""reads1180.py [landing line] [default-path job line]: the text of task #1180's page (reads.json beside the clips).

Written after the measure, the stills and the crops were read; the numbers are copied from measure.json,
firstpass.json, the bgstab rows and the VBench logs of this task. Run with python -I, then `post1180.py page`.
"""
import json
import sys
from pathlib import Path

OUT = Path("/home/smarton/fasth3/private/v1t-ref-sol")
VB = Path("/home/smarton/fasth3/data/t1180/vb")
DIMS = ("subject_consistency", "background_consistency", "imaging_quality", "motion_smoothness")


def vbench():
    """Per dimension: both arms' two seeds, their means, and the rule's 'worse' test for arm A.

    Returns the page's lines, the dimensions arm A is worse on and {dimension: (mean A, mean B)} of the scored ones."""
    got = {}
    for log in sorted(VB.glob("*.log")):
        for line in log.read_text().splitlines():
            if line.startswith("VB "):
                row = json.loads(line[3:])
                arm, seed = row["tag"].replace("-ms", "").split("-")[-2:]
                for dim in DIMS:
                    if dim in row:
                        got[(dim, arm, seed)] = row[dim]
    lines, worse, means = [], [], {}
    for dim in DIMS:
        cells = [got.get((dim, arm, seed)) for arm in "ab" for seed in ("s42", "s44")]
        if None in cells:
            lines.append(f"{dim}: not scored yet")
            continue
        a42, a44, b42, b44 = cells
        mean_a, mean_b = (a42 + a44) / 2, (b42 + b44) / 2
        means[dim] = (mean_a, mean_b)
        margin = max(0.01, abs(b42 - b44))
        is_worse = mean_a < mean_b - margin
        if is_worse:
            worse.append(dim)
        lines.append(f"{dim}: A (ddds) {a42:.4f} / {a44:.4f}, mean {mean_a:.4f}; B (dddd) {b42:.4f} / {b44:.4f}, mean {mean_b:.4f}; "
                     f"margin {margin:.4f}: A {'worse' if is_worse else 'not worse'}")
    return lines, worse, means


def main():
    landing = sys.argv[1] if len(sys.argv) > 1 else "The landing is pending."
    default_job = sys.argv[2] if len(sys.argv) > 2 else "The default-path job is pending."
    vb_lines, worse, _ = vbench()
    vb = ("VBench of both arms (seeds 42 / 44; reported beside, by the rule's section 6; A is 'worse' when its two-seed mean is under B's "
          "by more than the larger of 0.01 and the gap between B's own two seeds):\n  " + "\n  ".join(vb_lines)
          + ("\n  Worse on: " + ", ".join(worse) + "." if worse else "\n  Arm A is worse on no scored dimension."))
    reads = {
        "head": "Verdict: not clean. Sol attention on the last forward makes the still background change about 1.2 times as much "
                "from frame to frame as all dense does, on both seeds. " + landing,
        "rendered": "2026-12-02 about 17:56 PST",
        "tree": "9f36011a7d29",
        "job": "304",
        "verdict": "Not clean (rule section 5: the entry stays only if both seeds are clean).\n"
                   "Seed 42: Sol adds flicker by the numbers (median r 1.216 over 5 still windows; the rule's line is 1.20).\n"
                   "Seed 44: undecided by the numbers (only 3 fully still windows; the rule needs 4), median r 1.198 on those 3; "
                   "the coordinator's decision of 16:25 PST 12-02 counts undecided as not clean.\n"
                   + landing + "\n" + default_job + "\n" + vb,
        "s42": "By eye (stills, difference stills x8, A-minus-B maps and 4x crops at the worst frames 85, 153 and 52): arm A's difference "
               "stills carry more grain in the still background (the wooden pillar's fine vertical streaks, the trees above it) than arm "
               "B's; the maps show an even faint haze with vertical streaks, no bright patch and no tile seam; the colour stills look alike; "
               "no ghost edges, doubled detail or colour blocks.\n"
               "Mean frame-to-frame change over the still windows: A 0.389, B 0.323 grey levels a frame. Moving windows: r 0.98-1.05.\n"
               "Background stability (bgstab): the camera is still (0.025 px a frame; its sheet rule needs 0.5), so it does not apply; "
               "reported only: swim 0.1885 (A) against 0.1846 (B), ratio 1.02.\n"
               "Audio, each arm alone: alike. -13.6 LUFS in both, true peak -1.4 (A) / -1.3 (B) dBFS, no sample at full scale, noise "
               "floor -54.5 / -54.4 dBFS. No clipping, no added noise.",
        "s44": "By eye (worst frames 107, 179 and 111): the same as seed 42, a little weaker: more fine grain in arm A's difference stills "
               "on the still background, an even faint haze in the maps, no patch, seam, ghost edge or colour block; colour stills alike.\n"
               "Mean frame-to-frame change over the 3 still windows: A 0.388, B 0.328 grey levels a frame. Windows that just miss the "
               "rule's stillness line read the same way (r 1.03 to 1.36); moving windows: r 0.98-1.05.\n"
               "Background stability (bgstab): the camera is still (0.028 px a frame), so it does not apply; reported only: swim 0.1568 "
               "(A) against 0.1537 (B), ratio 1.02.\n"
               "Audio, each arm alone: alike. -13.4 (A) / -13.5 (B) LUFS, true peak -1.1 dBFS in both, no sample at full scale, noise "
               "floor -49.7 / -49.6 dBFS. No clipping, no added noise.",
        "not_checked": "The tt-metal main arm and a CPU reference made with the authors' code are not part of this task.\n"
                       "Nobody watched the clips in motion: an AI read stills, difference stills, maps and crops.\n"
                       "One case (ex2, a still medium shot), one size (1344x768), one length (10 s), 2 seeds.\n"
                       "Seed 44 has only 3 fully still windows, one short of the rule's 4.\n"
                       "What serving sets was read from sulphur's source (ltx_server/h3.py sets H3_SOL_ATTN=0 for h3-10eros-max-r2v); "
                       "the live worker was not inspected.\n"
                       "Job 304's own 'kept' lines print 'pattern ssss' for arm B: a label fault of the driver, fixed since. Arm B ran "
                       "dense on every forward: its log says 'attention: dense ring', its Sol schedule is None and its last forward "
                       "takes 2.30 s against 1.50 s sparse.",
    }
    tmp = OUT / ".reads.json"
    tmp.write_text(json.dumps(reads, indent=1))
    tmp.replace(OUT / "reads.json")
    print("READS1180 wrote", OUT / "reads.json", "| worse:", worse or "none", "|", "; ".join(vb_lines))


if __name__ == "__main__":
    main()
