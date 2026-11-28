#!/bin/bash
# t857: the rerun's stop condition and the push, model-free (go857.sh's pattern: no model run is spent between the
# device job and the push). Waits for chain857b (the land2 job on the re-picked head), then pushes the code-only
# head only when every check below holds. Anything else: no push, and gate857.verdict says why (the wake decides).
#   1 the chain ended 0 and out_land2/complete exists
#   2 gate857.py: each arm ran its switches, and each stage gains at least 38 ms a steady step
#   3 the default seed-0 clip is the one of job 905 that was looked at (every frame's PSNR at least 35 dB: the
#     same patch on the new base); a different clip needs a look first
#   4 `ttp checks` passed on the head, the worktree is at the head, and origin/ltx-rt is still the base
# After a push that landed the head unrebased it records the commit that supersedes #769.
# Launch: ttp detach gate857 --idle-ok "waits on the blx04 broker, then the push train" -- bash <this file>
# Exits 0 once it has a verdict: the last line of gate857.verdict starts PUSHED, REBASED, NOPUSH or PUSHFAIL.
set -o pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; D=$P/t857; R=/home/smarton/fasth3/data/t857; W=$P/worktrees/t857
TTP=$P/harness/bin/ttp; RUN=${TTP_RUN_DIR:?start it from a worker run}
HEAD_SHA=006e48b30d37628099290cab727142536ebf1302; BASE=d7b4928b5cae2cc9817e0cb2b1a2a41847d027fc
V=$D/gate857.verdict; O=$R/out_land2; L=$R/look_land2
say() { echo "$(TZ=America/Los_Angeles date '+%F %T %Z') $*" | tee -a $V; }
end() { say "$*"; $TTP progress report result --key t857-gate "$(echo "$*" | cut -c1-300)" > /dev/null 2>&1; exit 0; }
: > $V
for _ in $(seq 1 1080); do [ -e $RUN/chain857b.rc ] && break; sleep 30; done
[ -e $RUN/chain857b.rc ] || end "NOPUSH chain857b did not end within 9 h"
[ "$(cat $D/chain857.done 2> /dev/null)" = 0 ] && [ -e $O/complete ] ||
  end "NOPUSH chain rc $(cat $RUN/chain857b.rc) done '$(cat $D/chain857.done 2> /dev/null)': $(tail -2 $D/chain857.results | tr '\n' ' ')"
python3 $D/gate857.py $O $D/gate857.table.json >> $V 2>&1 || end "NOPUSH switches or stop condition: the FAIL lines above"
say "stop condition passed on the numbers"

A=$R/out_land/default_t2v_ex1_s0_f243.mp4; B=$O/default_t2v_ex1_s0_f243.mp4
[ -r $B ] || end "NOPUSH no default seed-0 clip in $O"
mkdir -p $L
if cmp -s $A $B; then
  say "default seed-0 clip: the same bytes as job 905's"
else
  $P/harness/bin/fasth3-cpu ffmpeg -v error -y -i $B -i $A -lavfi "psnr=stats_file=$L/psnr_vs_905.txt" -f null - >> $V 2>&1
  min=$(grep -o 'psnr_avg:[0-9.a-z]*' $L/psnr_vs_905.txt | cut -d: -f2 | sort -g | head -1)
  say "default seed-0 clip against job 905's: lowest frame PSNR ${min:-none} dB"
  if ! python3 -c "import sys; m = sys.argv[1]; sys.exit(0 if m == 'inf' or float(m) >= 35 else 1)" "${min:-0}"; then
    for t in 1.0 5.0 9.0; do
      $P/harness/bin/fasth3-cpu ffmpeg -v error -y -ss $t -i $B -frames:v 1 $L/default_$t.png >> $V 2>&1
    done
    end "NOPUSH the default clip is not job 905's (a look comes first): frames in $L"
  fi
fi

for _ in $(seq 1 120); do $TTP checks --result $RUN > /dev/null 2>&1 && break; sleep 30; done
$TTP checks --result $RUN --passed >> $V 2>&1 || end "NOPUSH ttp checks did not pass on $HEAD_SHA: $(tail -2 $RUN/checks.out | tr '\n' ' ' | cut -c1-300)"
cd $W || end "NOPUSH no worktree $W"
[ "$(git rev-parse HEAD)" = $HEAD_SHA ] && git diff --quiet HEAD || end "NOPUSH the worktree is not at $HEAD_SHA, or has changes"
timeout 120 git fetch -q origin ltx-rt || end "NOPUSH fetch failed (GitHub ssh)"
tip=$(git rev-parse FETCH_HEAD)
[ "$tip" = $BASE ] || end "NOPUSH ltx-rt moved to $tip (the job ran on $BASE): $(git diff --stat $BASE $tip | tail -1)"

out=$($TTP push --detach 2>&1); rc=$?
echo "$out" | tail -8 >> $V
m=$(echo "$out" | sed -n 's/^marker: //p' | tail -1)
[ $rc = 0 ] && [ -n "$m" ] || end "PUSHFAIL ttp push --detach rc $rc, no marker"
echo "$m" > $D/push.marker
say "push started: $m"
for _ in $(seq 1 360); do $TTP push --result "$m" > /dev/null 2>&1 && break; sleep 30; done
$TTP push --result "$m" --pushed >> $V 2>&1; rc=$?
timeout 120 git fetch -q origin ltx-rt; tip=$(git rev-parse FETCH_HEAD)
[ $rc = 0 ] || end "PUSHFAIL the push ended without landing (probe rc $rc); ltx-rt is $tip"
git merge-base --is-ancestor $HEAD_SHA $tip ||
  end "REBASED ltx-rt $tip does not contain $HEAD_SHA: the push rebased it onto $(git diff --stat $BASE $tip | tail -1)"
[ -e $D/superseded.done ] || { $TTP task FastH3 superseded 769 $HEAD_SHA >> $V 2>&1 && date > $D/superseded.done; } ||
  say "the supersede record of #769 failed: the wake records it"
end "PUSHED $HEAD_SHA is on origin/ltx-rt (tip $tip)"
