#!/bin/bash
# aftermain1160.sh: the model-free wait for the tt-metal main pair of task #1160 (chains mhf243 and mlx243, started by
# the worker with ttp detach at 15:50 PST 2026-12-02 after its own read of the ltx-rt crops gave 10 s by the rule).
# It judges nothing: every verdict is read from the stills by the worker at its wake.
#   1. waits for mhf243.done and mlx243.done beside this file (chain1160.sh writes them; it retries a dropped job itself);
#   2. about every 90 min writes one progress line (job ids, states, paths) as a note and on the obligations o413, o440;
#   3. when both clips are kept: post1160.py for pair-main-10s, then zoom1160.py and edge1160.py on it (CPU, fasth3-cpu);
#   4. writes aftermain1160.done with one line on what is there.
# Launch: ttp detach t1160-aftermain --idle-ok "waits on the blx04 broker" -- bash aftermain1160.sh
set -o pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; D=$P/t1160; R=/home/smarton/fasth3/data/t1160
RES=/home/smarton/fasth3/private/hyperflow-8fwd/size-length
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python3
HF=$R/out/mhf/main-hf-ex4s-n243-f8-a-s44.json; HFY=$R/out/mhf/frames/main-hf-ex4s-n243-f8-a-s44.yuv
LX=$R/out/mlx/main-lx-ex4s-n243-f4-a-s44.json; LXY=$R/out/mlx/frames/main-lx-ex4s-n243-f4-a-s44.yuv
LOG=$D/aftermain1160.log; BEAT=5400; START=$(date +%s); LIMIT=$((START + 8 * 3600)); last_beat=$START
now() { TZ=America/Los_Angeles date '+%H:%M PST'; }
log() { echo "$(now) $*" >> $LOG; }
finish() { echo "$(now) $*" > $D/aftermain1160.done.tmp && mv $D/aftermain1160.done.tmp $D/aftermain1160.done; log "done: $*"; exit 0; }
ids_of() { awk -F'\t' '$2 == "job" { print $3 }' $D/$1.state 2>/dev/null | sort -un | tr '\n' ' ' | sed 's/ $//'; }
job_state() {
  local out st ex
  out=$(tt-device-mcp status -j "$1" 2>&1) || { echo "state not read"; return; }
  st=$(echo "$out" | sed -n 's/^Status: *//p' | head -1 | awk '{print $1}')
  ex=$(echo "$out" | sed -n 's/^Exit: *//p' | head -1 | awk '{print $1}')
  case $st in queued | running) echo "$st" ;; '') echo "state not read" ;; *) echo "$st exit ${ex:--}" ;; esac
}
line_of() {
  local n=$1 id s=
  for id in $(ids_of $n); do s="$s${s:+, }job $id $(job_state $id)"; done
  [ ! -e $D/$n.done ] || s="$s, chain ended $(cat $D/$n.done)"
  echo "$n: ${s:-no job yet}"
}
beat() {
  local t
  t="task #1160 progress $(now), blx04, tt-metal main pair at 10 s: $(line_of mhf243); $(line_of mlx243). Records and frames under $R/out/mhf/ and $R/out/mlx/, chain logs $D/mhf243.results and $D/mlx243.results, reads under $RES/ (rule: ${RES%/size-length}/RULE-SIZE-LENGTH.txt)"
  log "$t"
  ttp note "$t" >> $LOG 2>&1 || true
  ttp obligation progress o413 "$t" >> $LOG 2>&1 || true
  ttp obligation progress o440 "$t" >> $LOG 2>&1 || true
  last_beat=$(date +%s)
}

rm -f $D/aftermain1160.done
log "start, pid $$"
while [ ! -e $D/mhf243.done ] || [ ! -e $D/mlx243.done ]; do
  [ "$(date +%s)" -lt $LIMIT ] || { beat; finish "timeout: the main chains had not both ended after 8 h: $(line_of mhf243); $(line_of mlx243)"; }
  [ $(($(date +%s) - last_beat)) -lt $BEAT ] || beat
  sleep 60
done
beat
codes="mhf243=$(cat $D/mhf243.done) mlx243=$(cat $D/mlx243.done)"
{ [ -s $HF ] && [ -s $HFY ] && [ -s $LX ] && [ -s $LXY ]; } || finish "main chains ended ($codes) but a clip is not kept: nothing read; see $D/mhf243.results and $D/mlx243.results"
mkdir -p $R/tmp
(cd $R/tmp && $P/harness/bin/fasth3-cpu $PY -I -B $D/post1160.py $RES pair-main-10s=$HF,$LX) >> $D/aftermain1160.post.log 2>&1; prc=$?
log "post1160.py pair-main-10s: rc $prc: $(tail -1 $D/aftermain1160.post.log | cut -c1-200)"
[ $prc = 0 ] || finish "main chains ended ($codes); the read failed (rc $prc): see $D/aftermain1160.post.log"
(cd $R/tmp && $P/harness/bin/fasth3-cpu $PY -I -B $D/zoom1160.py $RES pair-main-10s) > $D/zoom-main.log 2>&1; zrc=$?
(cd $R/tmp && $P/harness/bin/fasth3-cpu $PY -I -B $D/edge1160.py pair-main-10s $HFY $LXY 120) > $D/edge-main.log 2>&1; erc=$?
finish "main pair at 10 s read ($codes): post rc 0, zoom rc $zrc ($D/zoom-main.log), edge rc $erc ($D/edge-main.log); rows $RES/rows.txt, page $RES/index.html"
