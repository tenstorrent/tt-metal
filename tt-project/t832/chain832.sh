#!/bin/bash
# chain832.sh: t832's chain over its exabox runs; every step is mechanical, results are judged by the task's
# next model run. Launch (it waits on Slurm jobs most of its life):
#   ttp detach chain832 --idle-ok "waits on exabox Slurm jobs" -- bash tt-project/t832/chain832.sh
# A relaunch adopts what is there: runs are named in $S (submit832.sh never submits a tag twice), an ended and
# fetched run has $D/ended-<tag>.
#  A  step 1: wait for run eros243, fetch it, rows; no 4-forward group in it: one more run (eros243b).
#     Stop condition: the default's median whole clip minus k=2 at 896x512's, 4 forwards, under 1.0 s:
#     $D/STOP is written and step C is skipped.
#  B  wait for the base transformer on exabox (stage-base.sh's STAGE_RC=0; one more pass if a download failed).
#  C  LightX2V, HyperFlow and standard H3 side by side: the 158-frame run, then the 243-frame run of each model
#     (two runs of one model never convert its weights at once). A run that ends out of time with progress gets
#     one more run (tag + b); a model whose run fails stops alone.
#  D  post832.sh: rows of every run, side-by-side sheets, audio figures, then VBench of the new clips through
#     fasth3-score --list (the only way scoring starts).
# One status call a minute at most, each through submit.sh (it takes the exabox lock and the one connection).
# Exit 0: all steps ran (see $D/chain.summary for what ended how); 4: step 1 gave no row.
cd /home/smarton/fasth3/tt-metal || exit 2
X=tt-project/exabox/submit.sh; T=tt-project/t832; D=/home/smarton/fasth3/data/t832; S=$D/exa.runs
E=/home/smarton/fasth3/data/exabox; PY=python_env/bin/python; CONN=tt-project/harness/bin/fasth3-exabox-conn
export TZ=America/Los_Angeles
log() { echo "[chain832 $(date '+%H:%M:%S %Z')] $*" | tee -a $D/chain.summary; }
note() { timeout 60 ttp note "$1" > /dev/null 2>&1 || echo "[chain832] note not sent: $1"; }
run_of() { sed -n "s/^$1 //p" $S | tail -1; }
phase_of() {  # <tag>
  local t=${1%b}
  case $t in
    eros*) echo eros_f${t#eros}_sol;; base*) echo base_f${t#base}_dense;;
    hyperflow*) echo hyperflow_f${t#hyperflow}_sol;; lightx2v*) echo lightx2v_f${t#lightx2v}_sol;;
  esac
}
poll() {  # <tag>: 0 once its run has ended and is fetched ($D/ended-<tag>), 1 while it runs; one status call
  local tag=$1 run ph j line msg=""
  [ -e $D/ended-$tag ] && return 0
  run=$(run_of $tag); ph=$(phase_of $tag)
  $X status $run > $D/status-$tag.txt 2>&1 || return 1
  if ! $X fetch $run > $D/fetch-$tag.log 2>&1; then  # a run that never started has nothing to fetch
    echo x >> $D/fetchfail-$tag
    [ "$(wc -l < $D/fetchfail-$tag)" -ge 5 ] || { echo "[chain832] $tag: fetch failed, next round"; return 1; }
    { echo "fetch failed 5 times"; tail -3 $D/status-$tag.txt; } > $D/ended-$tag
    log "$tag: run $run ended but 5 fetches failed ($D/fetch-$tag.log): counted as failed"; return 0
  fi
  $PY $T/rows832.py --json $D/rows-$tag.json $E/$run/out/$ph/results.jsonl > $D/rows-$tag.txt 2>&1
  for j in $(ls $E/$run | sed -n 's/^job-\([0-9]*\)\.rc$/\1/p; s/^h3-\([0-9]*\)\.log$/\1/p' | sort -u); do
    line=$(grep -m1 "^| $j |" tt-project/exabox/JOBS.md | awk -F'|' '{for (i = 3; i <= 8; i++) gsub(/^ +| +$/, "", $i); print $3 ", " $6 " to " $7 ", " $8}')
    msg="$msg job $j: ${line:-not in JOBS.md};"
  done
  tail -4 $D/status-$tag.txt > $D/ended-$tag
  log "$tag: run $run ended and fetched;$msg done file: $([ -e $E/$run/out/$ph/done ] && echo yes || echo no)"
  note "progress: exabox run $run ($tag) ended and is fetched:$msg rows in $D/rows-$tag.txt"
  for o in o93 o130; do
    timeout 60 ttp obligation progress $o "t832: exabox run $run ($tag) fetched, rows in $D/rows-$tag.txt" > /dev/null 2>&1
  done
  return 0
}
saving() {  # <rows json>: the default's median wall minus k=2@2/3's at 4 forwards, both timed by one job; or none
  $PY - "$1" <<'EOF'
import json, sys
try:
    rows = json.load(open(sys.argv[1]))
except (OSError, ValueError):
    rows = []
d = [r for r in rows if r["forwards"] == 4 and r["k"] == 0]
a = [r for r in rows if r["forwards"] == 4 and r["k"] == 2 and d and (r["group"], r["job"]) == (d[-1]["group"], d[-1]["job"])]
print(f"{d[-1]['wall'] - a[-1]['wall']:.3f} {d[-1]['wall']} {a[-1]['wall']}" if a else "none")
EOF
}

# A: step 1
log "A: step 1, run $(run_of eros243)"
until poll eros243; do sleep 60; done
tag=eros243; read -r sav dwall awall <<< "$(saving $D/rows-$tag.json)"
if [ "$sav" = none ]; then
  log "A: no finished 4-forward group in run $(run_of eros243): one more run"
  $T/submit832.sh eros243b > $D/chain-sub-eros243b.log 2>&1
  [ -n "$(run_of eros243b)" ] || { log "A: eros243b was not submitted, see $D/chain-sub-eros243b.log"; exit 4; }
  until poll eros243b; do sleep 60; done
  tag=eros243b; read -r sav dwall awall <<< "$(saving $D/rows-$tag.json)"
fi
[ "$sav" != none ] || { log "A: no step 1 row after two runs"; note "progress: t832 step 1 gave no timed row after two runs; chain stops"; exit 4; }
log "A: 10Eros-Max 10 s Sol 4 forwards: default $dwall s, k=2 at 896x512 $awall s, saving $sav s ($D/rows-$tag.txt)"
note "progress: t832 step 1 timed in repeated blocks on exabox: 10Eros-Max 10 s Sol 4 forwards, default $dwall s, k=2 at 896x512 $awall s, saving $sav s"
if $PY -c "import sys; sys.exit(0 if float('$sav') < 1.0 else 1)"; then
  echo "saving $sav s under 1.0 s" > $D/STOP; log "A: stop condition met (saving $sav s under 1.0 s): step 3 skipped"
else
  rm -f $D/STOP
  # B: the base transformer
  stage_rc() { ttp lock exabox -- timeout 100 $CONN ssh 'tail -1 /data/smarton/fasth3/t832/stage-base.log' 2> /dev/null | sed -n 's/^STAGE_RC=//p' | tail -1; }
  tries=0; staged=0; rounds=0
  while [ $rounds -lt 90 ]; do  # at most 90 minutes
    rounds=$((rounds + 1)); rc=$(stage_rc)
    [ "$rc" = 0 ] && { staged=1; break; }
    if [ -n "$rc" ]; then
      tries=$((tries + 1)); [ $tries -le 2 ] || break
      log "B: stage-base.sh ended with STAGE_RC=$rc: one more pass (checked files are skipped)"
      ttp lock exabox -- timeout 100 $CONN ssh 'cd /data/smarton/fasth3/t832 && mv stage-base.log stage-base.log.$(date +%s) && { nohup bash stage-base.sh > stage-base.log 2>&1 < /dev/null & } ; sleep 1; echo restarted' 2> /dev/null
    fi
    sleep 60
  done
  if [ $staged = 0 ]; then
    log "B: the base transformer did not stage ($tries failed passes, $rounds minutes): step 3 not run"
  else
    log "B: base transformer staged"
    # C: three models side by side
    declare -A ST TRY
    for m in lightx2v hyperflow base; do ST[$m]=s158; done
    advance() {  # <model>: one step; a w state makes one status call
      local m=$1 fr tag ph run
      case ${ST[$m]} in
        s158|s243) fr=${ST[$m]#s}; tag=$m$fr${TRY[$m$fr]}
          $T/submit832.sh $tag > $D/chain-sub-$tag.log 2>&1
          if [ -n "$(run_of $tag)" ]; then log "C: $tag submitted: $(run_of $tag)"; ST[$m]=w$fr
          else log "C: $tag was not submitted, see $D/chain-sub-$tag.log"; ST[$m]=failed; fi;;
        w158|w243) fr=${ST[$m]#w}; tag=$m$fr${TRY[$m$fr]}; ph=$(phase_of $tag); run=$(run_of $tag)
          poll $tag || return 0
          if [ -e $E/$run/out/$ph/done ]; then
            if [ $fr = 158 ]; then ST[$m]=s243; else ST[$m]=done; fi
          elif [ -z "${TRY[$m$fr]}" ] && [ "$(grep -oE 'JOB_RC=[0-9]+' $D/status-$tag.txt | tail -1)" = JOB_RC=75 ]; then
            TRY[$m$fr]=b; ST[$m]=s$fr; log "C: $tag ended out of time with progress kept: one more run"
          else
            ST[$m]=failed; log "C: $tag ended without finishing: $(tr '\n' ' ' < $D/ended-$tag)"
          fi;;
      esac
    }
    while :; do
      busy=0
      for m in lightx2v hyperflow base; do
        case ${ST[$m]} in
          s*) busy=1; advance $m;;
          w*) busy=1; advance $m; sleep 60;;
        esac
      done
      [ $busy = 1 ] || break
    done
    log "C: ended: lightx2v ${ST[lightx2v]}, hyperflow ${ST[hyperflow]}, base ${ST[base]}"
    note "progress: t832 step 3 runs ended: lightx2v ${ST[lightx2v]}, hyperflow ${ST[hyperflow]}, base ${ST[base]}; sheets, audio figures and VBench next"
  fi
fi
# D: rows, sheets, audio figures, VBench
bash $T/post832.sh > $D/post.log 2>&1; prc=$?
log "D: post832.sh rc $prc ($D/post.log)"
log "chain done"
exit 0
