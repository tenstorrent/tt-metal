#!/bin/bash
# chain832b.sh: the tail of t832's chain, for the batch the 09:40 PST update added (tag eros158: 10Eros-Max 6 s
# Sol, 4 forwards, default against 2 and 3 low-res forwards, seeds 0-4). Mechanical steps only:
#  1 submit eros158 (submit832.sh never submits a tag twice), wait for its run and fetch it, rows;
#  2 wait for chain832 (run 3138) to end: its post832.sh must not run beside ours;
#  3 post832.sh once more: it now covers eros158 too and skips clips already scored.
# Launch: ttp detach chain832b --idle-ok "waits on exabox Slurm jobs" -- bash tt-project/t832/chain832b.sh
# A relaunch adopts what is there ($S names the run, $D/ended-eros158 marks it fetched). Exit: the first failed step.
set -eo pipefail
cd /home/smarton/fasth3/tt-metal
X=tt-project/exabox/submit.sh; T=tt-project/t832; D=/home/smarton/fasth3/data/t832; S=$D/exa.runs
E=/home/smarton/fasth3/data/exabox; PY=python_env/bin/python; tag=eros158; ph=eros_f158_sol
export TZ=America/Los_Angeles
log() { echo "[chain832b $(date '+%H:%M:%S %Z')] $*" | tee -a $D/chain.summary; }
report() { timeout 60 ttp progress report "$1" --key "t832-$2" "$3" > /dev/null 2>&1 || true; }
trap 'rc=$?; [ $rc = 0 ] || { log "ended with exit $rc"; report failure chain832b "chain832b ended with exit $rc, see $D/chain.summary"; }' EXIT
run_of() { sed -n "s/^$1 //p" $S | tail -1; }

if [ -z "$(run_of $tag)" ]; then
  $T/submit832.sh $tag > $D/chain-sub-$tag.log 2>&1 || true
  [ -n "$(run_of $tag)" ] || { log "1: $tag was not submitted, see $D/chain-sub-$tag.log"; exit 3; }
  log "1: $tag submitted: $(run_of $tag)"
fi
run=$(run_of $tag); n=0; fails=0
until [ -e $D/ended-$tag ]; do  # at most 6 h of 2-minute rounds
  n=$((n + 1)); [ $n -le 180 ] || { log "1: run $run did not end in 6 h"; exit 4; }
  sleep 120
  $X status $run > $D/status-$tag.txt 2>&1 || continue
  if ! $X fetch $run > $D/fetch-$tag.log 2>&1; then
    fails=$((fails + 1)); [ $fails -lt 5 ] && continue
    log "1: run $run ended but 5 fetches failed ($D/fetch-$tag.log)"; exit 5
  fi
  tail -4 $D/status-$tag.txt > $D/ended-$tag
done
$PY $T/rows832.py --json $D/rows-$tag.json $E/$run/out/$ph/results.jsonl > $D/rows-$tag.txt 2>&1 || log "1: rows832.py exit $?"
jobs=$(ls $E/$run | sed -n 's/^job-\([0-9]*\)\.rc$/\1/p; s/^h3-\([0-9]*\)\.log$/\1/p' | sort -u | tr '\n' ' ')
log "1: run $run ended and fetched; jobs: $jobs; done file: $([ -e $E/$run/out/$ph/done ] && echo yes || echo no); $(grep -c '"kind": "timed"' $E/$run/out/$ph/results.jsonl || true) timed gens"
report result eros158 "exabox run $run fetched, jobs $jobs, rows in $D/rows-$tag.txt"
for o in o93 o130; do timeout 60 ttp obligation progress $o "t832: exabox run $run ($tag, 3 low-res of 4 forwards, 10Eros-Max 6 s) fetched, rows in $D/rows-$tag.txt" > /dev/null 2>&1 || true; done

n=0
while :; do  # 2: chain832's own end (0 ended, 4 failed or gone, 1 running); at most 8 h
  rc=0; ttp detach --check tt-project/state/runs/3138/chain832.rc > /dev/null 2>&1 || rc=$?
  [ $rc = 1 ] || break
  n=$((n + 1)); [ $n -le 240 ] || { log "2: chain832 still running after 8 h"; exit 6; }
  sleep 120
done
log "2: chain832 ended (check rc $rc)"
prc=0; bash $T/post832.sh > $D/post2.log 2>&1 || prc=$?
log "3: post832.sh exit $prc: $(tail -1 $D/post2.log)"
report result post "post832.sh exit $prc; table $D/table-all.md, scores $D/vbsum.txt"
exit $prc
