#!/bin/bash
# t1007 exabox chain (coordinator update 20:17 PST 11-28): the Mystic file copy (xcopy1007.sh, about 7 h), then one
# self-ending Slurm batch job per label through tt-project/exabox/submit.sh (x1007.sh; 30 min limit, never 20; the
# wrapper picks a node FastH3 has cleared; no pinned node, no preempt, no salloc).
#   xchain1007.sh <label>...   label 'warm' first: one Sol clip, which converts the Mystic weights into the shared
#                              cache /data/smarton/fasth3/dit_cache/eros and compiles the 15 s kernels, untimed
# A cell another box took (claimlib.sh) is skipped. A label that fails ends the chain.
# Launch: ttp detach xchain1007 --idle-ok "waits on the exabox copy and Slurm jobs" -- bash tt-project/t1007/xchain1007.sh warm r4 t4 i4 r8 t8 i8 p4
# State: xrun-<label>.run (the run's name; a relaunch adopts it), results: xchain.results, end marker: xchain.done
set -o pipefail
ROOT=/home/smarton/fasth3/tt-metal; T=$ROOT/tt-project/t1007; TTP=$ROOT/tt-project/harness/bin/ttp
SUB=$ROOT/tt-project/exabox/submit.sh; CONN=$ROOT/tt-project/harness/bin/fasth3-exabox-conn
R=/home/smarton/fasth3/data/t1007; D=/home/smarton/fasth3/data/exabox; RES=$T/xchain.results
. $T/claimlib.sh
M=$T/xchain.done; rm -f $M; FAIL=0
trap 'rc=$?; [ $rc = 0 ] && rc=$FAIL; echo $rc > $M' EXIT
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
bash $T/xcopy1007.sh || { rc=$?; echo "copy ended $rc $(now)" >> $RES; $TTP progress report failure --key t1007-copy "Mystic file copy to exabox ended $rc" > /dev/null 2>&1; exit $rc; }
if [ ! -e $T/xcopy.noted ]; then
  $TTP note "t1007 staged on exabox: /data/smarton/fasth3/models/10eros-max-mystic/v1tm.safetensors (0.75 fuse, 40,222,982,784 bytes, sha256 2e280b95...c3917f0fa as on blx04; .sha256ok beside it). Shared folder for every FastH3 exabox check; converted weights follow in /data/smarton/fasth3/dit_cache/eros/minimax-h3/." > /dev/null 2>&1
  $TTP progress report result --key t1007-copy "Mystic file staged and checked on exabox" > /dev/null 2>&1; touch $T/xcopy.noted
fi
cd $ROOT || exit 1
for label in "$@"; do
  sf=$T/xrun-$label.run
  if [ ! -s $sf ]; then
    if [ $label != warm ]; then take $label exabox || { echo "$label: blx04 has it, skipped $(now)" >> $RES; continue; }; fi
    run=; for n in $(seq 30); do
      out=$($SUB tt-project/worktrees/t1007 tt-project/t1007/x1007.sh --share-build --with $T/drive_t1007.py --with $T/fasth3_ab.py \
        --with $R/fixtures.tgz --with $T/$label.plan --env T1007_LABEL=$label --env FH_SHARE_KERNELS=1 --time 30 --repeat 4 \
        --name t1007-$label --purpose "t1007 $label: 15 s Mystic (0.75 fuse) clips, dense against Sol, one model load" 2>&1); rc=$?
      echo "$out" | tail -4
      run=$(grep -oE '^run=[A-Za-z0-9._-]+' <<<"$out" | tail -1 | cut -d= -f2)
      [ $rc != 0 ] || [ -z "$run" ] || break
      run=; case $rc in 75|255) until $CONN up > /dev/null 2>&1; do sleep 60; done; sleep 60;; *) break;; esac
    done
    if [ -z "$run" ]; then
      [ $label = warm ] || gave_up $label exabox
      echo "$label: submit failed rc=$rc: $(tail -1 <<<"$out" | cut -c1-200) $(now)" >> $RES; FAIL=$((FAIL + 1)); break
    fi
    echo $run > $sf; [ $label = warm ] || took $label exabox
    [ -e $T/xfirst.noted ] || { $TTP note "t1007: first exabox job submitted: run $run ($label)" > /dev/null 2>&1; touch $T/xfirst.noted; }
  fi
  run=$(cat $sf); t0=$(date +%s)
  until timeout 60 $SUB status $run > /dev/null 2>&1; do
    [ $(( $(date +%s) - t0 )) -lt 43200 ] || { echo "$label: run $run not over after 12 h $(now)" >> $RES; FAIL=$((FAIL + 1)); exit 0; }
    sleep 60
  done
  for n in 1 2 3 4 5; do $SUB fetch $run 2>&1 | tail -1; [ -s $D/$run/run.rc ] && break; sleep 60; done
  rrc=$(tr '\n' ' ' < $D/$run/run.rc 2>/dev/null)
  node=$(grep -ohE 'host=[A-Za-z0-9-]+' $D/$run/run.log 2>/dev/null | tail -1)
  echo "$label run=$run rc=[$rrc] $node clips=$(ls $D/$run/out/*/*.mp4 2>/dev/null | wc -l) box=exabox $(now)" >> $RES
  if grep -q 'RUN_RC=0' <<<"$rrc"; then
    $TTP progress report result --key t1007-x-$label "exabox run $run ($label, $node): rc 0, clips $(ls $D/$run/out/*/*.mp4 2>/dev/null | wc -l)" > /dev/null 2>&1 || true
  else
    $TTP progress report failure --key t1007-x-$label "exabox run $run ($label, $node): [$rrc]" > /dev/null 2>&1 || true
    echo "chain stopped after $label" >> $RES; FAIL=$((FAIL + 1)); break
  fi
done
echo "chain done fail=$FAIL $(now)" >> $RES
