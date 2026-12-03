#!/bin/bash
# after1203.sh: model-free. Waits at most 10 min for task 1205's second job to be in blx04's line, runs the LightX2V
# chain (4 chained first+last-frame clips), exports the joined video and notifies; then phase2.sh (the h3-10eros chain)
# if one is there; last the leaf compare's table.
P=/home/smarton/fasth3/tt-metal/tt-project; D=$P/t1203; R=/home/smarton/fasth3/data/t1203
V=/home/smarton/fasth3/private/lightx2v-served; X=$V/chain4; export PATH=$P/harness/bin:$PATH
T=ex4s-n243-f4-e-s44; PLAN=$T-k1,$T-k2,$T-k3,$T-k4
now() { TZ=America/Los_Angeles date '+%H:%M PST %m-%d'; }
kept() { ls $R/out/$1/$1-$T-k*.json 2>/dev/null | grep -c . || true; }
inline() { tt-device-mcp status 2>/dev/null | awk '/^RECENT/ { exit } /t1205\// { c++ } END { print c + 0 }'; }
( s=$(( $(TZ=America/Los_Angeles date -d '2026-12-03 00:25' +%s) - $(date +%s) )); [ $s -le 0 ] || sleep $s
  [ -e $D/notified.lx ] || ttp notify --severity normal "task #1203 chained test at $(now): the LightX2V chain has $(kept lxhc) of 4 clips rendered on blx04 (lossless frames under $R/out/lxhc); joins not read yet; the h3-10eros chain has not started. Rule: $X/RULE.txt" ) > $D/notify0025.log 2>&1 &
n=0; while [ $n -lt 10 ] && [ "$(inline)" -lt 2 ]; do n=$((n + 1)); sleep 60; done
T1203_CAP=6 bash $D/chain1203.sh lx lxhc $PLAN - 3
if [ "$(kept lxhc)" -ge 4 ]; then
  O=$R/out/lxhc/lxhc-$T
  if fasth3-cpu bash $D/export1203.sh $X/lx-chain4.mp4 $O-k1.yuv $O-k2.yuv $O-k3.yuv $O-k4.yuv > $D/export-lx.log 2>&1; then
    touch $D/notified.lx
    ttp notify --severity normal "task #1203 at $(now): the LightX2V chain exists, 4 first+last-frame clips of 10 s, each from the previous clip's last frame, ltx-rt 51a4e808fa4c with the served h3-fast switches, seeds 44-47, as one video: blx04:$X/lx-chain4.mp4 (clips beside it). Joins not read yet; the h3-10eros chain comes next." >> $D/lx.log 2>&1
  fi
fi
[ ! -e $D/phase2.sh ] || bash $D/phase2.sh >> $D/phase2.log 2>&1
python3 $D/leafsum.py $V/leafcheck-fl2v-v1.3.jsonl $V/step1-weights.txt > /dev/null 2>&1
touch $D/after1203.done
