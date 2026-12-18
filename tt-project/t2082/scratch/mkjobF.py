"""Task 2082: writes jobF2082.sh from task 2080's job2080.sh (phase b, HyperFlow-Flash): a clip list (arm:seed) instead
of the arm list, task 2082's own folders and inputs, driveF2082.py, the tries rule and the per-clip check of jobS2082.sh.
The tree, the build, the weight cache and the keys stay job2080.sh's (job 432's).

  python mkjobF.py ../../t2080/job2080.sh ../jobF2082.sh
"""
import sys
from pathlib import Path

src = Path(sys.argv[1]).read_text()
n_total = [0]


def sub(old, new, count=1):
    global src
    assert src.count(old) == count, (old[:70], src.count(old))
    src = src.replace(old, new)
    n_total[0] += 1


def cut(start, end, new=""):  # replaces src[start mark : end mark) by new; each mark is there once
    global src
    assert src.count(start) == 1 and src.count(end) == 1, (start[:60], src.count(start), end[:60], src.count(end))
    a, b = src.index(start), src.index(end)
    assert a < b, (start[:60], end[:60])
    src = src[:a] + new + src[b:]
    n_total[0] += 1


src = src.replace("T2080", "T2082").replace("job2080", "jobF2082").replace("test_t2080", "test_f2082")
src = src.replace("drive2080.py", "driveF2082.py").replace("env2080.yaml", "env2082.yaml")
cut(
    "# Task 2080, job B:",
    "set -uo pipefail\n",
    """# Task 2082, Flash job: jobF2082.sh <name> <budget seconds 150..570> <clips arm:seed,...>
# One blx04 broker job = HyperFlow-Flash clips (task ref2va, ref2va_bf16, 6 forwards, dense, 243 frames, 1344x768) of
# driveS2082.py's arms: J = job 432's request, K = task 1785's, P / L / V / E = job 432's with only the prompt / the
# voice level / the voice file / the two pictures swapped, Kp / Kl / Ke = task 1785's with one input swapped back.
# One unsaved warm clip of job 432's request (seed 41) before the process's first clip, as job 432 had.
# From task 2080's job B script (phase b): the tree, build, weight cache and keys are job 432's.
# Per clip: frames/flash-swap-<arm>-s<seed>.yuv, sound/flash-swap-<arm>-s<seed>-raw.wav, a row in rows.jsonl.
# A clip whose row is in rows.jsonl is skipped, so a resend resumes.
# Exit 0 = complete, 7 = more to do (send again), 6 = failed, 3 = a file is missing, 2 = usage.
""",
)
sub("PHASE=${1:?phase}; BUDGET=${2:?budget}", "PHASE=${1:?name of the job folder}; BUDGET=${2:?budget}; CLIPS=${3:?clips arm:seed,...}")
cut(
    "case $PHASE in\n",
    "Q=/home/smarton/fasth3/data/t2080;",
    """for c in ${CLIPS//,/ }; do
  [[ $c =~ ^(J|K|P|L|V|E|Kp|Kl|Ke|Q[1-5]):[0-9]+$ ]] || { echo "jobF2082: clip $c is not arm:seed of J K P L V E Kp Kl Ke Q1-Q5"; exit 2; }
done
""",
)
sub("Q=/home/smarton/fasth3/data/t2080; D=$Q/kit; O=$Q/out/$PHASE", "Q=/home/smarton/fasth3/data/t2082; D=$Q/kit; O=$Q/out/$PHASE")
sub(
    "IN=/home/smarton/fasth3/data/flash-fl-voice-packet/fixture   #",
    "IN=$Q/in; FX=/home/smarton/fasth3/data/flash-fl-voice-packet/fixture   # task 1785's inputs and the lowered voice; job 432's:",
)
sub(
    "$D/fasth3_ab.py $IN/anchor-first.png $IN/anchor-last.png $IN/voice.wav \\\n         $IN/prompt-served.txt $V6",
    "$FX/anchor-first.png $FX/anchor-last.png $FX/voice.wav $FX/prompt-served.txt \\\n"
    "         $IN/ex4-first.png $IN/ex4-last.png $IN/voiceA.wav $IN/voice-m6p4.wav $IN/prompt-1785.txt \\\n"
    "         $V6",
)
sub(
    """MAXT=4; MAXTO=3
if [ $TRIES -gt $MAXT ] && [ ! -s $O/setup.jsonl ]; then
  echo "the pipeline was not built in $MAXT jobs of 570 s (cold weight or kernel build does not fit)" > $O/failed-$PHASE
""",
    """MAXT=6; MAXTO=3
if [ $TRIES -gt $MAXT ]; then
  echo "$PHASE was not complete after $MAXT jobs of 570 s" > $O/failed-$PHASE
""",
)
sub("T2082_ARMS=$ARMS T2082_FRAMES=243 T2082_SEED=42 ", "T2082_CLIPS=$CLIPS T2082_FRAMES=243 ")
sub('grep -E "^T2082 " $RUNLOG | cut -c1-900 | tail -n 40', 'grep -E "^T2082F " $RUNLOG | cut -c1-1300 | tail -n 40')
cut(
    "  n=0; want=0\n",
    "fi\necho \"---- last 20 lines of $RUNLOG\"",
    """  n=0; want=0; nrow=0; nowav=
  for c in ${CLIPS//,/ }; do
    want=$((want + 1)); ok=1; nm=flash-swap-${c%%:*}-s${c##*:}
    [ -s $O/frames/$nm.yuv ] || ok=0
    grep -q "\\"name\\": \\"$nm\\"" $O/rows.jsonl 2>/dev/null || ok=0
    nrow=$((nrow + ok))
    [ -s $O/sound/$nm-raw.wav ] || { ok=0; nowav="$nowav $nm"; }
    n=$((n + ok))
  done
  [ $n = $want ] && { echo "$JOB" > $O/complete-$PHASE; echo "jobF2082: $PHASE complete, $n clips"; exit 0; }
  if [ $nrow = $want ]; then   # every clip has its frames and row, so a resend would skip them all: the sound stays missing
    echo "every clip has its frames and row, but no sound file for:$nowav (wav_error in rows.jsonl)" > $O/failed-$PHASE
    cat $O/failed-$PHASE; exit 6
  fi
""",
)
assert "ARMS" not in src and "fasth3_ab" not in src and "SEED=42" not in src and "t2080" not in src, src
Path(sys.argv[2]).write_text(src)
print("patched", n_total[0], "places,", len(src.splitlines()), "lines")
