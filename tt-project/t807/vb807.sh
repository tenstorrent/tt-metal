#!/bin/bash
# t807: partial VBench (CPU only, nice 19) on blx04 over the v1.0 6 s clips, in #707's VBench venv (read-only use).
# Scoring goes through harness/bin/fasth3-score (user msg 1108: at most 4 scoring processes on blx04, 2 threads each),
# one clip after another; a clip with a result is skipped.
# It runs beside chain807 and takes work as the chain's clips appear:
#   1. the dense clips of eros8_f158 and eros4_f158 (seeds 0-4), once the dense arm's done marker is there;
#   2. once eval-v1.done exists: every Sol arm of out/v1/eval.json that misses the gate (mean PSNR under 23 dB or
#      mean audio cosine under 0.88), 5 seeds, both forward counts;
#   3. then motion_smoothness for the same clips of eros8_f158 (the forward count sulphur serves).
# Sets: fast = subject_consistency, background_consistency, imaging_quality (about 3 min a clip);
# ms = motion_smoothness (about 10 min a clip). dynamic_degree (19 min a clip) is left out: that is the "partial".
# Ends when the chain has ended (chain807.done) or eval-v1.done is there, and nothing is left; writes the summary
# with vbsum807.py after each round. Results: /home/smarton/fasth3/data/t807/vb/<cell>_<arm>_s<seed>.<set>.log
set -o pipefail
P=/home/smarton/fasth3/tt-metal; D=$P/tt-project/t807; R=/home/smarton/fasth3/data/t807
O=$R/vb; MARK=done.0+1+2+3+4; SCORE=$P/tt-project/harness/bin/fasth3-score
export TMPDIR=$R/tmp
mkdir -p $O $R/tmp; cd $R || exit 3
say() { echo "[vb807 $(TZ=America/Los_Angeles date '+%H:%M:%S PST')] $*"; }
dims() { case $1 in fast) echo subject_consistency,background_consistency,imaging_quality;; ms) echo motion_smoothness;; esac; }
missing_arms() { # the Sol arms of a v1 cell that miss the gate, from eval807's eval.json
  $P/python_env/bin/python -I - "$R/out/v1/eval.json" "$1" <<'EOF'
import json, sys
for r in json.load(open(sys.argv[1])):
    if r["cell"] == sys.argv[2] and r.get("base") not in (None, "dense") and r.get("psnr_mean") is not None and not r.get("gate_mean"):
        print(r["arm"])
EOF
}
work() { # prints "<cell> <arm> <seed> <set>" for every clip that is ready and has no result (a clip that failed twice
  # is left out, unless called as `work all`)
  local cell arm s set arms F
  for set in fast ms; do
    for cell in eros8_f158 eros4_f158; do
      [ $set = ms ] && [ $cell != eros8_f158 ] && continue
      arms=dense
      [ -e $D/eval-v1.done ] && [ -s $R/out/v1/eval.json ] && arms="dense $(missing_arms $cell | tr '\n' ' ')"
      for arm in $arms; do
        [ -e $R/out/v1/$cell/$arm/$MARK ] || continue
        for s in 0 1 2 3 4; do
          grep -qs '^VB ' $O/${cell}_${arm}_s$s.$set.log && continue
          F=$O/.fail_${cell}_${arm}_s$s.$set
          [ "$1" != all ] && [ -f $F ] && [ "$(wc -l < $F)" -ge 2 ] && continue
          echo "$cell $arm $s $set"
        done
      done
    done
  done
}
say "start"
while :; do
  ended=0; { [ -e $D/chain807.done ] || [ -e $D/eval-v1.done ]; } && ended=1
  todo=$(work)
  if [ -z "$todo" ]; then
    [ $ended = 1 ] && break
    sleep 60; continue
  fi
  # the fast set first: the ms clips wait until no fast clip is ready
  echo "$todo" | grep -q ' fast$' && todo=$(echo "$todo" | grep ' fast$')
  say "round: $(echo "$todo" | wc -l) clips ($(echo "$todo" | awk '{print $1"/"$2"/"$4}' | sort -u | tr '\n' ' '))"
  while read -r cell arm s set; do
    echo "$R/out/v1/$cell/$arm/t2v_s$s.mp4 ${cell}_${arm}_s$s $(dims $set) $O/${cell}_${arm}_s$s.$set.log"
  done <<<"$todo" > $O/.round.list
  $SCORE --list $O/.round.list
  while read -r cell arm s set; do  # work leaves out a clip that failed twice
    grep -qs '^VB ' $O/${cell}_${arm}_s$s.$set.log || echo x >> $O/.fail_${cell}_${arm}_s$s.$set
  done <<<"$todo"
  nice -n 19 $P/python_env/bin/python -I $D/vbsum807.py $O > $D/vbench-v1.md 2> $D/vbench-v1.err || say "vbsum807 rc=$?"
done
nice -n 19 $P/python_env/bin/python -I $D/vbsum807.py $O > $D/vbench-v1.md 2> $D/vbench-v1.err
left=$(work all | wc -l); say "end: $left ready clips without a result"
date -u '+%F %T UTC' > $D/vb807.done
[ "$left" = 0 ]
