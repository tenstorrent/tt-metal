#!/bin/bash
# replay1638.sh (task 1638; from t1623/copy1623ops.sh and t1623/pipe1623ops.sh): once the fp32-arm ops dump is complete
# on blx04, cut the row subsets (fasth3-cpu), copy each block's tensors to f201's HOST CPUs (lane folder
# /home/smarton/fasth3-f201/t1638; never f201's device), run t1623/ops1623.py there (nice 19, 24 threads, started
# detached on the box) and fetch out/ to /home/smarton/fasth3/data/t1638/ops-out. Block 00 first, then 24.
# replay1638.sh [stage]   stage = only the files that do not come from the dump (site, src, cpu references)
# Launch: ttp detach replay1638 --idle-ok "waits on the dump, the slow link to f201 and its host CPUs" -- bash tt-project/t1638/replay1638.sh
set -u
ROOT=/home/smarton/fasth3/tt-metal; H=$ROOT/tt-project/t1623; H8=$ROOT/tt-project/t1638
LABEL=${LABEL:-flashofp32refpops}; CHAIN=${CHAIN:-opsfp32}
Q=/home/smarton/fasth3/data/t1638; D=$Q/dev/$LABEL/blocks; ST=$Q/ops-stage; L=$Q/ops-out
R=/home/smarton/fasth3-f201/t1638
SSH="ssh -o BatchMode=yes -o ConnectTimeout=20 f201"
END=$(( $(date +%s) + ${CAP_S:-7200} ))
now() { TZ=America/Toronto date '+%H:%M:%S %Z'; }
late() { if [ "$(date +%s)" -ge "$END" ]; then echo "$(now) gave up after ${CAP_S:-7200} s: $1"; exit 3; fi; }
# the route to f201 drops now and then (06:15 EST: "ssh: connect to host 127.0.0.1 port 2223: Connection refused"): retry
rs() { local i; for i in 1 2 3 4 5 6 7 8; do nice -n 19 ionice -c3 rsync -a --partial --inplace -e "ssh -o BatchMode=yes -o ConnectTimeout=20" "$@" && return 0
  echo "$(now) rsync try $i failed: ${*: -1}"; sleep 15; done; return 1; }
sshr() { local i rc; for i in 1 2 3 4 5 6 7 8; do $SSH "$@"; rc=$?; [ $rc -ne 255 ] && return $rc; echo "$(now) ssh try $i failed"; sleep 15; done; return 255; }
mkdir -p "$ST" "$L"

if [ ! -e "$Q/stage.done" ]; then
  sshr "test -e /home/smarton/fasth3-f201/READY && mkdir -p $R/dev $R/cpu $R/out $R/site $R/src" || { echo "f201: no READY or no ssh"; exit 5; }
  rs /home/smarton/fasth3/data/t1124/venv-ref/lib/python3.10/site-packages/diffusers "f201:$R/site/" || exit 1
  rs /home/smarton/fasth3/data/t1446/src-gh-flash/repo/src/ "f201:$R/src/" || exit 1
  rs "$ROOT/tt-project/t1577/cmp1577.py" "$H/ops1623.py" "$H8/run1638ops.sh" "f201:$R/" || exit 1
  rs /home/smarton/fasth3/data/t1577/f32-f0/blocks/layout.pt /home/smarton/fasth3/data/t1577/f32-f0/blocks/blocks.json "f201:$R/cpu/" || exit 1
  rs /home/smarton/fasth3/data/t1577/f32-f0/forward00.pt "f201:$R/cpu/forward00-f32.pt" || exit 1
  rs /home/smarton/fasth3/data/t1517/bf16-f0/forward00.pt "f201:$R/cpu/forward00-bf16-t1517.pt" || exit 1
  touch "$Q/stage.done"; echo "$(now) staged site, src, cpu references on f201"
fi
[ "${1:-}" = stage ] && exit 0

# the dump: wait for the chain's last line, then require a complete dump of the fp32 path
until grep -q "$CHAIN: chain ends with" "$Q/$CHAIN.log" 2>/dev/null; do late "the dump chain"; sleep 20; done
grep -q "$CHAIN: chain ends with 0" "$Q/$CHAIN.log" || { echo "$(now) no replay: $(tail -1 "$Q/$CHAIN.log")"; exit 4; }
python3 -c "import json,sys; sys.exit(0 if json.load(open('$D/meta.json')).get('complete') is True else 1)" || { echo "$(now) no replay: meta.json is not complete"; exit 4; }
grep -a 'T1608 ring SDPA' "$Q/dev/$LABEL/run.log" | cut -c1-300 | sort | uniq -c | head -5
echo "$(now) dump complete"

copy_block() {  # <NN>: the whole x, n1, k, v, kn and every 8th row of q, qn, att, ares, gate
  local b=$1 f pids="" rc=0
  for f in x n1 k v kn; do rs "$D/block$b-$f.pt" "f201:$R/dev/" & pids="$pids $!"; done
  nice -n 19 "$ROOT/tt-project/harness/bin/fasth3-cpu" "$ROOT/python_env/bin/python" "$H/subset1623.py" "$D" "$ST" "$b" || rc=1
  rs "$ST"/block$b-*-s8.pt "f201:$R/dev/" || rc=1
  for f in $pids; do wait "$f" || rc=1; done
  [ $rc = 0 ] && sshr "touch $R/copy-b$b.done" && echo "$(now) block $b copied" || { echo "$(now) block $b copy FAILED"; return 1; }
}
start_replay() {  # <NN>
  local b=$1 n=$((10#$1))
  while :; do "$ROOT/tt-project/harness/bin/ttp" occupancy f201 --step test > /dev/null 2>&1; [ $? -eq 75 ] || break; late "f201 held by a stream"; sleep 60; done
  sshr "cd $R && { test -e out/run-b$b.started || { touch out/run-b$b.started; rm -f out/run-b$b.rc; BLOCKS=$n setsid nohup bash -c './run1638ops.sh > out/run-b$b.log 2>&1; echo \$? > out/run-b$b.rc' > /dev/null 2>&1 < /dev/null & }; }" || { echo "$(now) block $b replay not started"; exit 1; }
  echo "$(now) block $b replay started"
}
fetch_replay() {  # <NN>
  local b=$1
  until $SSH "test -e $R/out/run-b$b.rc"; do late "replay of block $b"; sleep 20; done
  rs "f201:$R/out/" "$L/" || exit 1
  echo "$(now) block $b replay rc $(cat "$L/run-b$b.rc")"
  grep -o 'd att device [0-9.]*\|d att bf16 [0-9.]*' "$L/ops-b$b.md" | tr '\n' ';'; echo
}

rs "$D/entry.pt" "$D/meta.json" "$D/rope-cos.pt" "$D/rope-sin.pt" "f201:$R/dev/" || exit 1
copy_block 00 || exit 1
start_replay 00
copy_block 24 & CP=$!
fetch_replay 00
wait $CP || exit 1
start_replay 24
fetch_replay 24
[ "$(cat "$L/run-b00.rc")" = 0 ] && [ "$(cat "$L/run-b24.rc")" = 0 ] || { echo "$(now) a replay failed"; exit 6; }
echo "$(now) pipe done"
