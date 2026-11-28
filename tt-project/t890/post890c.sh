#!/bin/bash
# t890 post-processing, round c (run 3331), detached: no device work; the job chain has ended (jobs 919, 929).
# post890.sh was stopped at 20:35 PST 11-27: it sat in `fasth3-score --exabox --list` whose second exabox job could
# not be submitted, so the CPU steps and the dense scores never started (the dense clips came with job 929).
# 1. the CPU steps (audio export, PSNR and look images, speech check; one fasth3-cpu process at a time), beside
# 2. the fast lines still open (dense, the late maskheld clip) on blx04's 4 places, then
# 3. the motion_smoothness and dynamic_degree lines through `fasth3-score --list` (exabox when it has room, else
#    the 4 places). The tables and the sheet are rebuilt after each stage.
# Ends with /home/smarton/fasth3/data/t890/post.done ("<rc> <lines left>"). A rerun resumes: every step skips what it has.
G=/home/smarton/fasth3/tt-metal; D=$G/tt-project/t890; R=/home/smarton/fasth3/data/t890
H=$G/tt-project/harness/bin
PY="$G/python_env/bin/python -I"
mkdir -p $R/vb $R/post
rm -f $R/post.done
say() { echo "[post890c] $(TZ=America/Los_Angeles date '+%F %T %Z') $*"; }
tables() {
  $PY $D/vbsum890.py > $R/post/vbsum.txt 2>&1; v=$?
  $PY $D/time890.py > $R/post/time.txt 2>&1; t=$?
  $PY $D/sheet890.py > $R/post/sheet.txt 2>&1; s=$?
}
cpu_steps() {
  $H/fasth3-cpu $PY $D/audio890.py > $R/post/audio.log 2>&1; a=$?
  $H/fasth3-cpu $PY $D/frames890.py > $R/post/frames.log 2>&1; f=$?
  $H/fasth3-cpu $PY $D/speech890.py > $R/post/speech.log 2>&1; p=$?
  echo "audio rc=$a frames rc=$f speech rc=$p" >> $R/post/steps.rc
}
cpu_steps & cpu_pid=$!
$PY $D/vblist890.py | grep '\.fast\.log$' > $R/vb/list-fast.txt
n=$(grep -c . $R/vb/list-fast.txt)
if [ "$n" -gt 0 ]; then
  say "scoring $n fast line(s) on blx04's places"
  $H/fasth3-score --local --list $R/vb/list-fast.txt; say "fast rc=$?, $($PY $D/vblist890.py --count) line(s) left"
fi
wait $cpu_pid
tables; say "after the fast lines: steps $(tail -1 $R/post/steps.rc), vbsum rc=$v time rc=$t sheet rc=$s"
ttp progress report result --key fast "t890: fast VBench lines and the CPU steps are in ($R/post/vbsum.txt, sheet /home/smarton/fasth3/private/held-masks-sheet/index.html)" || true
strikes=0
while :; do
  $PY $D/vblist890.py > $R/vb/list-rest.txt
  n=$(grep -c . $R/vb/list-rest.txt); [ "$n" = 0 ] && break
  say "scoring $n line(s) (motion_smoothness, dynamic_degree)"
  $H/fasth3-score --list $R/vb/list-rest.txt; rc=$?
  left=$($PY $D/vblist890.py --count)
  if [ "$left" -lt "$n" ]; then strikes=0; else strikes=$((strikes + 1)); fi
  say "score rc=$rc, $left line(s) left, strikes $strikes"
  tables
  [ $strikes -ge 3 ] && { say "scoring made no progress 3 times in a row: going on without the rest"; break; }
  [ "$left" = "$n" ] && sleep 120
done
cpu_steps
tables
left=$($PY $D/vblist890.py --count)
say "audio rc=$a frames rc=$f speech rc=$p vbsum rc=$v time rc=$t sheet rc=$s, score lines left $left"
rc=0; [ "$a$f$p$v$t$s" = 000000 ] && [ "$left" = 0 ] || rc=1
echo "$rc $left" > $R/post.done
exit $rc
