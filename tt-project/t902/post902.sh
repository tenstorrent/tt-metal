#!/bin/bash
# t902 post-processing, detached beside the job chain (ttp detach post902 --idle-ok ...): no device work.
# Waits for the chain's end (chain902.done, or the detached chain's rc file), then: the times table at once; the
# audio export and the PSNR and look images, one fasth3-cpu process at a time; beside them the VBench scoring through
# `fasth3-score --list` (18 clips: it sends them to exabox CPUs by itself); the tables and this task's page fragments
# are rebuilt after every round. The page itself (index.html) is rebuilt by the wake, with the written reading.
# Ends with /home/smarton/fasth3/data/t902/post.done ("<rc> <score lines left>"). A rerun resumes: every step skips what it has.
G=/home/smarton/fasth3/tt-metal; D=$G/tt-project/t902; R=/home/smarton/fasth3/data/t902
H=$G/tt-project/harness/bin
PY="$G/python_env/bin/python -I"
LIST=$R/vb/list.txt
CHAIN_RC=${CHAIN_RC:-$G/tt-project/state/runs/3273/chain902.rc}  # the detached chain's end, should it die without its marker
mkdir -p $R/vb $R/post
rm -f $R/post.done
rep() { ttp progress report result "$*" || true; }  # a counted result: keeps order o93 on time while this job runs
say() { echo "[post902] $(TZ=America/Los_Angeles date '+%F %T %Z') $*"; }
tables() {
  $PY $D/vbsum902.py > $R/post/vbsum.txt 2>&1; v=$?
  $PY $D/time902.py > $R/post/time.txt 2>&1; t=$?
  $PY $D/page902.py > $R/post/page.txt 2>&1; s=$?
}
cpu_steps() {
  $H/fasth3-cpu $PY $D/export902.py > $R/post/export.log 2>&1; a=$?
  $H/fasth3-cpu $PY $D/frames902.py > $R/post/frames.log 2>&1; f=$?
  echo "export rc=$a frames rc=$f" >> $R/post/steps.rc
  rep "t902: audio export rc=$a ($R/audio902.json), look images and PSNR rc=$f ($R/psnr902.json)"
}
until [ -e $D/chain902.done ] || [ -e $CHAIN_RC ]; do sleep 60; done
tables
clips=$(ls $R/out/v1/*/*.mp4 2>/dev/null | grep -vc /cold_)
say "chain ended ($(cat $D/chain902.done 2>/dev/null)): $clips clip(s), times table rc=$t ($R/post/time.txt)"
rep "t902: device chain ended ($(cat $D/chain902.done 2>/dev/null)), $clips of 18 clips in $R/out/v1"
ttp obligation --task 902 progress o93 "t902: the device job ended (chain902.done: $(cat $D/chain902.done 2>/dev/null)); $clips of 18 clips in $R/out/v1, times table $R/post/time.txt; export, look images and scoring run" || true
cpu_steps & cpu_pid=$!
strikes=0
while :; do
  $PY $D/vblist902.py > $LIST.tmp && mv $LIST.tmp $LIST
  n=$(grep -c . $LIST)
  [ "$n" -gt 0 ] || break
  say "scoring $n line(s)"
  $H/fasth3-score --list $LIST; rc=$?
  left=$($PY $D/vblist902.py --count)
  if [ "$left" -lt "$n" ]; then strikes=0; else strikes=$((strikes + 1)); fi
  say "score rc=$rc, $left line(s) left, strikes $strikes"
  [ "$left" -lt "$n" ] && rep "t902: VBench scoring round done, $((n - left)) line(s) scored, $left left ($R/vb)"
  tables
  [ $strikes -ge 3 ] && { say "scoring made no progress 3 times in a row: going on without the rest"; break; }
  [ "$left" = "$n" ] && sleep 120
done
wait $cpu_pid
# a rerun after the chain's end: the CPU steps run again here (each skips or redoes cheaply), then the tables
[ -s $R/audio902.json ] && [ -s $R/psnr902.json ] || cpu_steps
tables
left=$($PY $D/vblist902.py --count)
say "export and frames: $(tail -1 $R/post/steps.rc); vbsum rc=$v time rc=$t page rc=$s, score lines left $left"
rc=0; [ "$(tail -1 $R/post/steps.rc)" = "export rc=0 frames rc=0" ] && [ "$v$t$s" = 000 ] && [ "$left" = 0 ] && [ "$clips" = 18 ] || rc=1
echo "$rc $left" > $R/post.done
rep "t902: post-processing ended rc=$rc, $clips of 18 clips, $left score line(s) left ($R/post.done)"
ttp obligation --task 902 progress o93 "t902: post-processing ended rc=$rc ($clips of 18 clips, $left score line(s) left): $R/audio902.json, time902.json, psnr902.json, vbsum902.json; the reading and the page follow" || true
exit $rc
