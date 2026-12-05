#!/usr/bin/env bash
# Task 1332, cell web-served: the fur-window and whole-frame rows of the chat's own old Eros clips rendered by serving
# (read only): oe-s*.mp4 = the start-picture web job, oe4-s*.mp4 = old Eros at 4 steps. Serving's export as it is
# (old Eros gets no export sharpen); no clip is rendered here. Same tool call as fur1332.sh. Resumes: a clip with a
# row is skipped. CPU work through harness/bin/fasth3-cpu (one process at a time, nice 19, CPUs 16-23). No device, no kill.
set -u
T=/home/smarton/fasth3/tt-metal/tt-project
R=/home/smarton/fasth3/private/blur-olderos
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
CPU=$T/harness/bin/fasth3-cpu
CHAT=/home/smarton/chat-run
PIC=$CHAT/chili/ex4-first.jpg
B1=$CHAT/cb/b1
export TZ=America/Los_Angeles
mkdir -p "$R/fur" "$R/pf16" "$R/log"
say() { echo "web1332 $(date '+%H:%M:%S PST'): $*"; }
one() { # <clip> <fur|pf16> <BOX>
    local out="$R/$2/$(basename "$1" .mp4).txt"
    [ -s "$out" ] && return 0
    [ -f "$1" ] || { say "missing $1"; return 0; }
    if BOX=$3 MARGIN=16 "$CPU" "$PY" -I "$CHAT/perframe.py" "$PIC" "$1" > "$out.tmp" 2>> "$R/log/web.err"; then mv "$out.tmp" "$out"; else
        say "perframe failed on $1"; rm -f "$out.tmp"
    fi
}
sha=$(sha256sum "$CHAT/perframe.py" | cut -c1-64)
say "tool sha256 $sha MARGIN=16"
for s in 44 42 43; do for a in oe oe4; do one "$B1/$a-s$s.mp4" fur 100,330,320,240; one "$B1/$a-s$s.mp4" pf16 ""; done; done
"$PY" -I - "$R" "$sha" <<'PYEOF'
import sys, time, pathlib
R, sha = pathlib.Path(sys.argv[1]), sys.argv[2]
F7 = (0, 2, 4, 8, 12, 24, 120)
def row(folder, stem):
    t = (R / folder / (stem + ".txt")).read_text().splitlines()
    fl = float(t[0].split("flicker")[1].split()[0])
    fr = [int(x) for x in t[1].split(":")[1].split()]
    de = dict(zip(fr, (float(x) for x in t[2].split(":")[1].split())))
    lu = dict(zip(fr, (float(x) for x in t[3].split(":")[1].split())))
    return fl, de, lu
def three(folder, a):
    rows = [row(folder, "%s-s%d" % (a, s)) for s in (44, 42, 43)]
    m = lambda i, f: sum(r[i][f] for r in rows) / 3
    return sum(r[0] for r in rows) / 3, {f: m(1, f) for f in F7}, {f: m(2, f) for f in F7}, rows
out = ["TABLE-WEB.txt  task 1332, cell web-served: old Eros as serving renders it (the chat's clips, serving's own export, no sharpen); written %s PST 12-05" % time.strftime("%H:%M"),
       "tool /home/smarton/chat-run/perframe.py sha256 %s; MARGIN=16; fur window BOX=100,330,320,240; whole frame = no BOX" % sha,
       "clips /home/smarton/chat-run/cb/b1/ (made by /home/smarton/chat-run/cbench.sh through serving's /v1 as test jobs): oe-s*.mp4 = start-picture web job at serving's own steps, oe4-s*.mp4 = first+last-frame job with 4 steps asked (the stream shape), soe-s*.mp4 = stream clip, ttc-s*.mp4 = TT Console; hedgehog ex4, 10 s 1344x768, seeds 44 42 43; three-seed means",
       "steps: by task 1311's read of serving's code (not re-read here) old Eros (h3-10eros) runs 4 forwards on web jobs and streams (EROS_STEPS = 5 grid points; serving's h3.py:425, 585-588 at aca13af825f1; /home/smarton/fasth3/private/console-compare/READ.txt lines 99-100, 163-165). oe and oe4 differ in the task (start picture only against first+last frame), not in a step count this task has read from a job record.",
       "", "detail against the start picture at frames 0 2 4 8 12 24 120 | flicker | luma 8 / 24 / 120 | frame 24 per seed 44 / 42 / 43"]
for folder, name, line in (("fur", "fur window", "line 2.09 / 2.15 / 2.01 at 8 / 24 / 120"), ("pf16", "whole frame, border out", "line 1.20 / 1.32 / 1.22 at 8 / 24 / 120")):
    out.append("%s (%s)" % (name, line))
    for a, what in (("ttc", "TT Console"), ("oe", "old Eros web job, start picture"), ("oe4", "old Eros first+last frame, 4 steps"), ("soe", "old Eros stream clip")):
        try:
            fl, de, lu, rows = three(folder, a)
        except Exception as e:
            out.append("  %-4s no row (%s)" % (a, str(e)[:60])); continue
        out.append("  %-4s %s | %.3f | %s | %s   %s" % (a, " ".join("%.2f" % de[f] for f in F7), fl, " / ".join("%+.1f" % lu[f] for f in (8, 24, 120)),
                                                   " / ".join("%.2f" % r[1][24] for r in rows), what))
(R / "TABLE-WEB.txt.tmp").write_text("\n".join(out) + "\n"); (R / "TABLE-WEB.txt.tmp").rename(R / "TABLE-WEB.txt")
print("\n".join(out))
PYEOF
say "done"
