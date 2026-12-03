#!/usr/bin/env python3
"""send_a.py [--dry]: the rows of job (a) (the pick on ex4, 16 clips) from fold1226.py's rows.json as one `ttp note`, the one
ordered `ttp notify` starting 'pick over 16 clips:' (coordinator's update of 04:35 PST) and a progress line on obligation o473.
Sends only when all 16 clips are measured; the verdict words are RULE-EXT.txt's clause 1, computed by fold1226.py's judge()."""
import json, subprocess, sys
from pathlib import Path

ROOT = Path("/home/smarton/fasth3/tt-metal")
OUT = Path("/home/smarton/fasth3/private/lx-chain-runaway/t1226")
TTP = str(ROOT / "tt-project/harness/bin/ttp")
r = json.loads((OUT / "rows.json").read_text())["ex4-mlev085"]
v, t, n = r["verdict"], r["tone"], r["clips"]
f = lambda x, p=2: " ".join(f"{y:.{p}f}" for y in x)
row = f(r["d_last"])
tone = (f"luma mean {t[0]['luma_mean']:.0f} -> {t[-1]['luma_mean']:.0f}, spread {t[0]['luma_spread']:.1f} -> {t[-1]['luma_spread']:.1f}, "
        f"saturation {t[0]['saturation']:.0f} -> {t[-1]['saturation']:.0f}, under 24 {100 * t[0]['dark_share']:.1f}% -> {100 * t[-1]['dark_share']:.1f}%, "
        f"over 232 {100 * t[0]['bright_share']:.1f}% -> {100 * t[-1]['bright_share']:.1f}%")
level = v["ext1_text"] if v["ext1_text"].startswith(("holds", "passes")) else "does not hold: " + v["ext1_text"]
tone_v = "tone clause met" if v["ext2_tone_raw"] else "tone clause NOT met (" + ", ".join(v["ext2_fail_raw"]) + ")"
join_v = f"joins {min(r['join']):.2f}-{max(r['join']):.2f} (limit {v['join_limit']})" + ("" if v["ext4_joins"] else f": over at clips {v['joins_over_at_clip']}")
soft = (f"frames 0-24 under 0.8 at clips {v['first25_under_0.8']}" if v["first25_under_0.8"] else "no clip's first second under 0.8") + \
       (f", middle frame under 0.8 at clips {v['d_mid_under_0.8']}" if v["d_mid_under_0.8"] else ", no middle frame under 0.8")
head = (f"D {row} (last/first {v['last_over_first']:.2f}, highest {v['highest']:.2f}; limits 0.8-1.25 and 1.6); {tone}; {level} by RULE-EXT.txt clause 1; "
        f"{tone_v}; {join_v}; {soft}.")
note = (f"rows (a), the pick on the hedgehog picture, clips 1-{n}, chat scale: {head} Mid-clip D {f(r['d_mid'])}. "
        f"Stills not looked at yet (sheets/t1226-ex4-mlev085-*.jpg under /home/smarton/fasth3/private/lx-chain-runaway). "
        f"The second picture (as served, then the pick) renders next in the same chain.")
notify = (f"pick over 16 clips: {head} Hedgehog start picture, LightX2V 4 forwards as served, seeds 44-59, blx04 (task #1226). "
          f"This is the measured row only: I have not looked at the stills yet, and the second start picture renders next.")
print("NOTE:", note, "\n\nNOTIFY:", notify, f"\n\n(note {len(note)} chars, notify {len(notify)} chars)")
if "--dry" in sys.argv:
    sys.exit(0)
if n != 16:
    print(f"only {n} of 16 clips measured: nothing sent"); sys.exit(4)
rc = 0
for cmd in ([TTP, "note", note], [TTP, "notify", "--severity", "normal", notify], [TTP, "obligation", "progress", "o473", "16-clip row measured: " + head]):
    p = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)
    print(cmd[1], "rc", p.returncode, (p.stdout + p.stderr).strip()[-300:])
    rc = rc or p.returncode
sys.exit(rc)
