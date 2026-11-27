#!/bin/bash
# t849 step 4: blx04's and exabox's motion_smoothness and dynamic_degree of the one clip, side by side.
# Read-only (one sacct read over the shared exabox connection); writes only /home/smarton/fasth3/data/t849/vb/compare.txt.
ROOT=/home/smarton/fasth3/tt-metal; V=/home/smarton/fasth3/data/t849/vb
{
python3 - "$V" "$ROOT" <<'PY'
import json, sys
V, ROOT = sys.argv[1:3]
def vb(path, dim):
    try:
        for line in open(path, errors="replace"):
            if line.startswith("VB "):
                d = json.loads(line[3:])
                if dim in d:
                    return d[dim]
    except (OSError, ValueError):
        pass
    return None
src = {
    "motion_smoothness": ("/home/smarton/fasth3/data/t807/vb/eros8_f158_c@1.68_s0.ms.log", V + "/exa_ms.log"),
    "dynamic_degree": (ROOT + "/tt-project/state/runs/3194/score849c.log", V + "/exa_dd.log"),
}
print("clip /home/smarton/fasth3/data/t807/out/v1/eros8_f158/c@1.68/t2v_s0.mp4")
for dim, (b, e) in src.items():
    x, y = vb(b, dim), vb(e, dim)
    if x is None or y is None:
        print("%s: blx04 %r exabox %r: a value is missing (%s | %s)" % (dim, x, y, b, e))
    elif isinstance(x, bool) or isinstance(y, bool):
        print("%s: blx04 %r exabox %r: %s" % (dim, x, y, "same" if x == y else "DIFFERENT"))
    else:
        print("%s: blx04 %.16g exabox %.16g: abs diff %.3g (%s)" % (dim, x, y, abs(x - y), "same" if x == y else "not bit-equal"))
PY
echo "job 241748: $(timeout 60 $ROOT/tt-project/harness/bin/fasth3-exabox-conn ssh "TZ=America/Los_Angeles sacct -j 241748 -X -n -P -o jobid,nodelist,start,end,state,elapsed 2>/dev/null | grep -vi topology" 2>/dev/null || echo 'record not read (connection down): read it from tt-project/exabox/JOBS.md')"
} > $V/compare.txt.new 2>&1; mv $V/compare.txt.new $V/compare.txt; cat $V/compare.txt
