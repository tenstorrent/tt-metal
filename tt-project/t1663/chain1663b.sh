#!/bin/bash
# t1663 stage-check chain, blx04 side. One device job on lane yyz2-d30u08 (driver job j2s of drive1663.py: arm lxr-fl
# three times from the same noise: as it is, with the CPU reference's encoder output in every prompt row, with only
# its four huge rows), under the lane's `ttp lock`, 570 s at most, then the fetch and the compares:
#   1. `stage1663.sh scripts` (3 tries) and ref-embeds.pt (mkref1663.py's file) to the lane's in/t1663
#   2. up to 4 jobs, tags j3..j6: a job that stops on time (7), loses its ssh (255) or leaves an arm out is followed by
#      the next tag (the driver skips arms that have their arm.json). Busy (75): a minute later again, no tag used.
#   3. fetch out/t1663/{lxr-fl-b,lxr-fl-refenc,lxr-fl-ref4,job-j2s}, *.jsonl, run.log (no *.yuv, no file over 200 MB)
#   4. cmp1663.py per arm against the CPU reference of task 1542 -> CMP-<arm>.txt, cmp1663-<arm>.json
#   5. cmp1663b.py -> CMP-1663b.txt (its last line starts `STAGE: `)
# Ends with `CHAIN1663B DONE ...` (exit 0) or `CHAIN1663B FAILED: <what>` (exit 1); the exit code also goes to
# $D/chainb/done. The tags that ran are in $D/chainb/state: a relaunch goes on with the next tag.
# The chain signals nothing on the lane; a job ends by itself inside its budget.
# Usage: ttp detach chain1663b --idle-ok "waits on the lane job" -- bash /home/smarton/fasth3/tt-metal/tt-project/t1663/chain1663b.sh
set -uo pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; H=$P/t1663; TTP=$P/harness/bin/ttp
BOX=yyz2-d30u08; LOCK=yyz2-d30u08; T=/mnt/raid/smarton/fasth3-d30u08
D=/home/smarton/fasth3/data/t1663; CD=$D/chainb; ST=$CD/state; DONE=$CD/done
REF=/home/smarton/fasth3/data/t1542/ref-lxr-fl-s44
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python
ARMS="lxr-fl-b lxr-fl-refenc lxr-fl-ref4"
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15"
RS=(nice -n 19 rsync -a --partial --timeout=120 --max-size=200m --exclude='*.yuv' --rsync-path="nice -n 19 ionice -c3 rsync" -e "$SSH")
say() { echo "$(TZ=America/Toronto date '+%H:%M:%S EST') $*"; }
fin() { echo "$1" > $DONE; exit "$1"; }
rs() {  # rs <what> <rsync args...>: 30 tries, 15 s apart
  local what=$1 i; shift
  for i in $(seq 30); do
    "${RS[@]}" "$@" >> $CD/fetch.log 2>&1 && return 0
    sleep 15
  done
  say "$what: rsync failed 30 times: $(tail -n 1 $CD/fetch.log | cut -c1-200)"; return 1
}
have() {  # the arms whose arm.json is on the lane (a count); 255 when the lane does not answer
  local n
  n=$($SSH $BOX "for a in $ARMS; do [ -e $T/out/t1663/\$a/arm.json ] && echo \$a; done | wc -l" 2>/dev/null) || return 255
  echo "${n:-0}"
}

mkdir -p $CD; rm -f $DONE; touch $ST
[ -s $D/stage/ref-embeds.pt ] || { say "CHAIN1663B FAILED: no $D/stage/ref-embeds.pt (mkref1663.py makes it)"; fin 1; }

ok=; for i in 1 2 3; do bash $H/stage1663.sh scripts > $CD/stage-scripts.log 2>&1 && { ok=1; break; }; sleep 20; done
[ -n "$ok" ] || { say "CHAIN1663B FAILED: stage1663.sh scripts: $(tail -n 1 $CD/stage-scripts.log | cut -c1-200)"; fin 1; }
rs ref-embeds $D/stage/ref-embeds.pt $BOX:$T/in/t1663/ref-embeds.pt || { say "CHAIN1663B FAILED: ref-embeds.pt did not reach the lane"; fin 1; }
say "staged: scripts and ref-embeds.pt"

jobs=0; got=0
for tag in j3 j4 j5 j6; do
  grep -q "^$tag " $ST && continue
  rc=75
  for try in $(seq 90); do
    $TTP occupancy $BOX --step test > $CD/$tag.occ 2>&1; rc=$?
    [ $rc = 0 ] || [ $rc = 75 ] || { say "CHAIN1663B FAILED: $tag: occupancy check rc=$rc: $(tail -n 1 $CD/$tag.occ | cut -c1-200)"; fin 1; }
    if [ $rc = 0 ]; then
      $TTP lock $LOCK -- bash $H/chain1663.sh _job $BOX $T $tag 570 j2s > $CD/$tag.log 2>&1; rc=$?
    fi
    [ $rc = 75 ] || break
    say "$tag: busy (rc 75), try $try: $(tail -n 1 $CD/$tag.log 2>/dev/null | cut -c1-160)"; sleep 60
  done
  [ $rc != 75 ] || { say "CHAIN1663B FAILED: $tag: the lane stayed busy for 90 tries"; fin 1; }
  echo "$tag rc=$rc" >> $ST; jobs=$((jobs + 1))
  say "$tag: rc=$rc: $(tail -n 1 $CD/$tag.log | cut -c1-220)"
  case $rc in 0 | 7 | 255) ;; *) say "CHAIN1663B FAILED: job $tag rc=$rc (log $CD/$tag.log)"; fin 1 ;; esac
  for i in $(seq 20); do got=$(have) && break; sleep 15; done
  say "$tag: $got of 3 arms have their record"
  [ "$got" = 3 ] && break
done
[ "$got" = 3 ] || { say "CHAIN1663B FAILED: $got of 3 arms after $jobs jobs (state $ST)"; fin 1; }

for a in $ARMS job-j2s; do
  mkdir -p $D/$a; rs "fetch $a" $BOX:$T/out/t1663/$a/ $D/$a/ || { say "CHAIN1663B FAILED: fetch of $a"; fin 1; }
done
rs "fetch logs" --include='*.jsonl' --include='run.log' --exclude='*' $BOX:$T/out/t1663/ $D/ || say "the logs were not fetched (not needed for the compare)"
say "fetched: $(for a in $ARMS; do printf '%s %s files; ' $a $(ls $D/$a | wc -l)); done)"

cd $P || fin 1
[ -e $D/cmp1663-lxr-fl.json ] || cp -p $D/cmp1663.json $D/cmp1663-lxr-fl.json
crc=0
for a in $ARMS; do
  timeout 900 harness/bin/fasth3-cpu $PY -I t1663/cmp1663.py $D/$a $REF > $D/CMP-$a.txt 2>&1; r=$?
  [ $r = 0 ] && mv -f $D/cmp1663.json $D/cmp1663-$a.json || { crc=$r; say "cmp1663.py $a rc=$r: $(tail -n 1 $D/CMP-$a.txt | cut -c1-200)"; }
done
cp -p $D/cmp1663-lxr-fl.json $D/cmp1663.json
timeout 900 harness/bin/fasth3-cpu $PY -I t1663/cmp1663b.py $D $REF > $D/CMP-1663b.txt 2>&1; brc=$?
say "$(grep '^STAGE: ' $D/CMP-1663b.txt | tail -n 1 | cut -c1-600)"
if [ $crc = 0 ] && [ $brc = 0 ] && grep -q '^STAGE: ' $D/CMP-1663b.txt; then
  say "CHAIN1663B DONE jobs=$jobs table $D/CMP-1663b.txt"; fin 0
fi
say "CHAIN1663B FAILED: compare (cmp1663.py rc=$crc, cmp1663b.py rc=$brc; the dumps are in $D)"; fin 1
