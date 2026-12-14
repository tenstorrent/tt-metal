#!/bin/bash
# Task 1900 chain, on blx04 under `ttp detach --step none t1900-chain --idle-ok "waits on the yyz2-d30u08 broker"`:
# waits for the sender of job e1, sends e2 once when e1 stopped on time (code 7) and the broker queue is short, then
# fetches the clips and logs and scores the clips (CPU, through fasth3-cpu). No third job and no resend after a
# failure: those are decisions of the next run. Every send goes through templates/broker-box/send.sh.
#   chain1900.sh <the rc file of e1's `ttp detach`>
# Ends 0 when the fetch ran; $D/chain.status names the codes and what was scored.
set -u
R=/home/smarton/fasth3/tt-metal
H=$R/tt-project/harness
S=$H/templates/broker-box/send.sh
O=$R/tt-project/t1900/broker
D=/home/smarton/fasth3/data/t1900
BOX=yyz2-d30u08
Q=/mnt/raid/smarton/fasth3-d30u08/t1900
PY=/home/smarton/fasth3/data/ecapa/venv/bin/python
E1RC=$1
T1=${T1:-e1} T2=${T2:-e2} # the job tags (a second pair after a fixed failure: T1=e3 T2=e4)
SSH="ssh -o BatchMode=yes -o ConnectTimeout=20"
say() { echo "chain1900 $(TZ=America/Los_Angeles date +%H:%M:%S) PST: $*"; }
code_of() { sed -n 's/^RC \([0-9]*\) .*/\1/p' "$O/$1.rec" 2> /dev/null | head -n 1; }

n=0
until [ -s "$E1RC" ]; do
  n=$((n + 1))
  [ $n -le 240 ] || { say "80 minutes and e1's sender has not ended"; exit 75; }
  sleep 20
done
c1=$(code_of $T1)
say "$T1 ended: code ${c1:-none} (sender: $(head -c 20 "$E1RC" | tr '\n' ' '))"
c2=
if [ "${c1:-}" = 7 ]; then
  n=0 w=
  while :; do # the queue is short: at most 2 jobs wait at the broker
    if st=$(timeout 40 $SSH $BOX "tt-device-mcp status" 2> /dev/null); then
      w=$(printf '%s\n' "$st" | awk '/^QUEUED/{q=1;next} q&&/^ +[0-9]+ +[0-9]+ /{n++} END{print n+0}')
      [ "$w" -le 2 ] && break
    fi
    n=$((n + 1))
    [ $n -le 40 ] || { say "40 minutes and the queue is not short (${w:-no answer}): e2 not sent"; w=long; break; }
    sleep 60
  done
  if [ "$w" != long ]; then
    say "$T2: sent with $w jobs waiting"
    $S run $BOX 1900 $T2 570 "eros voice scene: the clips left" -- bash $Q/r1900.sh erosmax lightx2v
    say "$T2's sender ended $?"
    c2=$(code_of $T2)
  fi
fi

mkdir -p $D/out $D/jobs $D/rc $D/clips $D/rows/snd
got=no
for t in 1 2 3; do
  if timeout 600 $H/bin/ttp copy -- rsync -a --partial --timeout=120 --exclude '*.part.mp4' -e "$SSH" \
    "$BOX:$Q/out/" "$D/out/"; then
    got=yes
    break
  fi
  say "fetch try $t failed"
  sleep 30
done
timeout 300 $H/bin/ttp copy -- rsync -a --partial --timeout=120 -e "$SSH" "$BOX:$Q/jobs/" "$D/jobs/" || say "no job logs"
timeout 120 $H/bin/ttp copy -- rsync -a --timeout=60 -e "$SSH" "$BOX:$Q/rc/" "$D/rc/" || say "no rc files"
for m in erosmax lightx2v; do
  if [ -d $D/out/$m/clips ]; then
    cp -p $D/out/$m/clips/*.mp4 $D/out/$m/clips/*.npy $D/clips/ 2> /dev/null
  fi
  if [ -e $D/out/$m/results.jsonl ]; then cp -p $D/out/$m/results.jsonl $D/clips/results-$m.jsonl; fi
  say "$m: $(ls $D/out/$m 2> /dev/null | tr '\n' ' ')"
done
clips=$(ls $D/clips/*.mp4 2> /dev/null | wc -l)
rows=no
if [ "$clips" -gt 0 ]; then
  rm -f $D/rows/pair-*.json $D/rows/ecapa.json $D/rows/table.md
  $H/bin/fasth3-cpu $PY -I $R/tt-project/t1900/rows1900.py prep $D/clips $D/rows &&
    HF_HUB_OFFLINE=1 $H/bin/fasth3-cpu $PY -I $R/tt-project/t1886/rows1886.py ecapa $D/rows \
      /home/smarton/fasth3/data/ecapa/dl-ecapa &&
    $PY -I $R/tt-project/t1900/rows1900.py table $D/rows && rows=yes
fi
echo "$T1 ${c1:-none} $T2 ${c2:-not-sent} fetched $got clips $clips rows $rows" > $D/chain.status
say "$(cat $D/chain.status)"
[ $got = yes ]
