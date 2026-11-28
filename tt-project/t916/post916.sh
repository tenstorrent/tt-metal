#!/bin/bash
# t916 post-processing behind the device chain, CPU only (launched with ttp detach): waits for chain916c to end, then
#   1. sheet916.py: first pass (PSNR, PCC, audio cosine), sound after sulphur's served export, frames, crops, page;
#   2. VBench of both arms through fasth3-score: the landing-head (tip) clips (more than 4 clips go
#      to the exabox CPUs by themselves; this script starts, stops and times no scoring process);
#   3. vb916.py sum and the page again, after each list.
# A rerun resumes: sheet.json and the VBench logs keep what is done. Log: the detach log of this job.
#   post916.sh [chain=chain916c] [group=tip]
set -o pipefail
D=$(cd "$(dirname "$0")" && pwd); P=/home/smarton/fasth3/tt-metal/tt-project; R=/home/smarton/fasth3/data/t916
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
C=${1:-chain916c}; G=${2:-tip}
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
n=0; until [ -e $D/$C.done ]; do
  n=$((n + 1)); [ $n -le 720 ] || { echo "[post916] $C not done after 12 h"; exit 4; }; sleep 60; done
echo "[post916] $C ended ($(cat $D/$C.done)) $(now)"; cat $D/$C.results 2>/dev/null
ls $R/out/hifi/f*/$G/*.mp4 > /dev/null 2>&1 && ls $R/out/lofi/f*/$G/*.mp4 > /dev/null 2>&1 || { echo "[post916] no $G clips from both arms"; exit 5; }
fail=0
sheet() { $P/harness/bin/fasth3-cpu $PY -I $D/sheet916.py "$@" || { echo "[post916] sheet916 $* failed rc=$?"; fail=1; }; }
sheet measure
ttp progress report result --key t916-sheet "first pass and sheet written $(now): /home/smarton/fasth3/private/lofi-lightx2v-sheet/index.html" || true
for g in $G; do
  $PY -I $D/vb916.py list $g || { fail=1; continue; }
  [ -s $R/vb/list.$g ] || { echo "[post916] no $g pairs to score"; continue; }
  $P/harness/bin/fasth3-score --list $R/vb/list.$g || { echo "[post916] fasth3-score list.$g rc=$?"; fail=1; }
  $PY -I $D/vb916.py sum > $R/vb/sum.log 2>&1 || { echo "[post916] vb916 sum failed"; tail -5 $R/vb/sum.log; fail=1; }
  sheet page
  ttp progress report result --key t916-vbench-$g "VBench $g clips scored $(now): $(tail -1 $R/vb/vbench.txt 2>/dev/null)" || true
done
cat $R/vb/vbench.txt 2>/dev/null
echo "[post916] done fail=$fail $(now)"
exit $fail
