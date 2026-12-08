#!/bin/bash
# task 1525: seq1525.sh <K>   the scene sc<K> of cases1525.json, one chain (one job in blx04's line) at a time:
#   1. the pilot: arm O (dense) at seed 43, with seeds 44 and 45 as the job's optional clips (one model load);
#   2. the pilot check (CPU): post1525.sh pilot <K>. Invalid: stop here with pilot<K>.invalid (the prompt is changed
#      by the next run, as sc<K+1>; at most 3 pilots). Valid: pilot<K>.valid, O's seed-43 clip is kept;
#   3. arm O2 (flasho2b<K>), arm S (flashsb<K>), seeds 43, 44, 45, and a top-up of O only if the pilot job did not
#      keep seeds 44 and 45;
#   4. the post step (CPU) and the VBench list through fasth3-score (never on blx04).
# A chain that is done (.done reads 0) is skipped, so a rerun resumes. Caps (chain1525.sh): 3 pilot jobs, 4 others.
# Detached: ttp detach seq1525 --idle-ok "waits on the blx04 broker" -- bash tt-project/t1525/seq1525.sh <K>
set -u
P=/home/smarton/fasth3/tt-metal/tt-project; D=$P/t1525; R=/home/smarton/fasth3/data/t1525
K=${1:?scene number}; SC=sc$K
export PORT_SHA=297e7379abb5fa9e4d31004895664834fcf8151a
log() { echo "[seq] $(TZ=America/Toronto date '+%m-%d %H:%M EST') $*" >> $D/seq1525.log; }
end() { echo "$1" > $D/seq$K.end; log "end: $1"; exit ${2:-0}; }
rm -f $D/seq$K.end
c() { echo "${SC}s-n243-f6-t-s$1"; }
kept() { [ -s $R/out/$1/flash$2-$(c $3).json ] && [ -s $R/out/$1/frames/flash$2-$(c $3).yuv ]; }
chain() {  # chain <name> <label> <plan> <optional>; returns 1 when the sequence must stop
  local name=$1 label=$2 plan=$3 opt=$4 rc
  if ls $D/*.safety_stop > /dev/null 2>&1; then end "a device-fault stop is on record: nothing more submitted" 4; fi
  if [ "$(cat $D/$name.done 2>/dev/null)" = 0 ]; then log "$name already done"; return 0; fi
  log "$name ($label) starts"
  bash $D/chain1525.sh $name $label "$plan" "$opt" 2 < /dev/null >> $D/seq1525.log 2>&1
  rc=$(cat $D/$name.done 2>/dev/null || echo none)
  log "$name ended rc=$rc: $(tail -1 $D/$name.results 2>/dev/null | cut -c1-200)"
  case $rc in 99) end "device fault after a job of $name: stopped" 5 ;; esac
  return 0
}
# 1. pilot
chain pilot$K flashob$K "w$(c 43),$(c 43)" "$(c 44),$(c 45)"
kept flashob$K O 43 || end "pilot: no O clip of seed 43 kept under flashob$K (see pilot$K.results)" 6
# 2. pilot check
if [ ! -e $D/pilot$K.valid ]; then
  out=$(bash $D/post1525.sh pilot $K 2>&1); prc=$?
  log "pilot check rc=$prc: $out"
  case $prc in
  0) echo "$out" > $D/pilot$K.valid ;;
  1) echo "$out" > $D/pilot$K.invalid; ttp note "task #1525 pilot of scene $SC reads invalid ($out): the prompt is changed, nothing more submitted" >> $D/seq1525.log 2>&1 || true
     end "pilot invalid: $out" 0 ;;
  *) end "pilot check could not run: $out" 7 ;;
  esac
  ttp note "task #1525 pilot of scene $SC reads valid ($out): O's seed-43 clip kept; arms O2 and S follow" >> $D/seq1525.log 2>&1 || true
fi
# 3. the other arms; O's top-up last and only if needed
ALL="w$(c 43),$(c 43),$(c 44),$(c 45)"
chain o2b$K flasho2b$K "$ALL" -
chain sb$K flashsb$K "$ALL" -
need=; for s in 44 45; do kept flashob$K O $s || need="$need,$(c $s)"; done
[ -z "$need" ] || chain ob$K flashob$K "w$(c 43)$need" -
# 4. post and VBench
out=$(bash $D/post1525.sh all $K 2>&1); log "post rc=$?: $(echo "$out" | tail -3 | tr '\n' ' ')"
L=$R/post-$SC/vb/list
if [ -s $L ]; then
  $P/harness/bin/fasth3-score --list $L >> $D/score$K.log 2>&1; src=$?
  log "fasth3-score --list rc=$src: $(tail -1 $D/score$K.log | cut -c1-300)"
  [ $src = 0 ] || end "renders and post done; scoring rc=$src (75: no route now; rerun: fasth3-score --list $L)" 0
fi
end "all done"
