#!/bin/bash
# t890, detached (run 3331): the dense score lines still open (fast, motion_smoothness) on blx04's places, after
# post890c's fast lines (never beside them: one clip of this task at a time). The exabox list (score890x) cannot
# submit its job yet (sbatch: "Unspecified error" behind other tasks' score jobs); lines it scores meanwhile are
# skipped here. Then the tables and the sheet. No device work.
G=/home/smarton/fasth3/tt-metal; D=$G/tt-project/t890; R=/home/smarton/fasth3/data/t890
H=$G/tt-project/harness/bin; PY="$G/python_env/bin/python -I"; S=$G/tt-project/state/runs/3331
say() { echo "[score890m] $(TZ=America/Los_Angeles date '+%F %T %Z') $*"; }
t0=$(date +%s)
while [ ! -e $S/post890c.rc ] && [ $(($(date +%s) - t0)) -lt 10800 ]; do sleep 30; done
say "post890c: $(cat $S/post890c.rc 2>/dev/null || echo 'no rc after 3 h')"
[ -e $S/post890c.rc ] || exit 1
$PY $D/vblist890.py --all | grep -E '/dense__[a-z0-9_]+\.(fast|ms)\.log$' > $R/vb/list-dense.txt
n=$(grep -c . $R/vb/list-dense.txt)
if [ "$n" -gt 0 ]; then
  say "scoring $n dense line(s) on blx04's places"
  $H/fasth3-score --local --list $R/vb/list-dense.txt; say "score rc=$?"
fi
$PY $D/vbsum890.py > $R/post/vbsum.txt 2>&1; v=$?
$PY $D/sheet890.py > $R/post/sheet.txt 2>&1; s=$?
left=$($PY $D/vblist890.py --count)
say "vbsum rc=$v sheet rc=$s, score lines left $left"
[ "$v$s" = 00 ]
