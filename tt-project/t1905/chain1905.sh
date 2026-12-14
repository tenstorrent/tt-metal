#!/bin/bash
# Task 1905 chain, on blx04 under `ttp detach --step none t1905-chain --idle-ok "waits on the yyz2-d30u08 broker"`:
# waits until no job of tasks 1891, 1895, 1901 and 1903 runs or waits at the yyz2-d30u08 broker (message id 5963: the
# box goes to them first), sends the ONE job of this task through templates/broker-box/send.sh, fetches its clips and
# logs and scores the clips (CPU, through fasth3-cpu). No second job and no resend: a stop on time keeps the clips it
# has (the plan renders the plain twins of seed 43 last).
#   chain1905.sh [tag]     (v1)
# Ends 0 when the fetch ran; $D/chain.status names the code and what was scored.
set -u
R=/home/smarton/fasth3/tt-metal
H=$R/tt-project/harness
S=$H/templates/broker-box/send.sh
O=$R/tt-project/t1905/broker
D=/home/smarton/fasth3/data/t1905
BOX=yyz2-d30u08
Q=/mnt/raid/smarton/fasth3-d30u08/t1905
PY=/home/smarton/fasth3/data/ecapa/venv/bin/python
TAG=${1:-v1}
FIRST='/t(1891|1895|1901|1903)/'
SSH="ssh -o BatchMode=yes -o ConnectTimeout=20"
say() { echo "chain1905 $(TZ=America/Los_Angeles date +%H:%M:%S) PST: $*"; }
code_of() { sed -n 's/^RC \([0-9]*\) .*/\1/p' "$O/$1.rec" 2> /dev/null | head -n 1; }

mkdir -p $D/out $D/jobs $D/rc $D/clips $D/rows/snd $D/look
if [ ! -e "$O/$TAG.job" ]; then # a job that was sent is adopted by send.sh, never sent twice
  n=0
  while :; do
    if st=$(timeout 40 $SSH $BOX "tt-device-mcp status" 2> /dev/null) && printf '%s\n' "$st" | grep -q '^QUEUED'; then
      act=$(printf '%s\n' "$st" | sed '/^RECENT/,$d')
      if ! printf '%s\n' "$act" | grep -qE "$FIRST"; then
        say "gate open: no job of tasks 1891, 1895, 1901, 1903 runs or waits ($(printf '%s\n' "$act" | grep -c job.sh) other jobs there)"
        break
      fi
      echo "$(printf '%s\n' "$act" | grep -E "$FIRST" | cut -c1-140 | head -n 4)" > $D/gate.last
    fi
    n=$((n + 1))
    [ $n -le 70 ] || { say "70 looks and the tasks named first still have jobs there: not sent"; echo "gate closed" > $D/chain.status; exit 75; }
    sleep 60
  done
fi
say "$TAG: sending"
$S run $BOX 1905 $TAG 570 "eros voice prompt: 8 clips, one ErosMax load" -- bash $Q/r1905.sh erosmax
say "$TAG's sender ended $?"
c1=$(code_of $TAG)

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
m=erosmax
if [ -d $D/out/$m/clips ]; then cp -p $D/out/$m/clips/*.mp4 $D/out/$m/clips/*.npy $D/clips/ 2> /dev/null; fi
if [ -e $D/out/$m/results.jsonl ]; then cp -p $D/out/$m/results.jsonl $D/clips/results-$m.jsonl; fi
say "$m: $(ls $D/out/$m 2> /dev/null | tr '\n' ' ')"
clips=$(ls $D/clips/*.mp4 2> /dev/null | wc -l)
rows=no
if [ "$clips" -gt 0 ]; then
  rm -f $D/rows/pair-*.json $D/rows/ecapa.json $D/rows/table.md
  cp -p /home/smarton/fasth3/data/t1900/rows/snd/ref-male3.npy $D/rows/snd/ref-male3.npy
  $H/bin/fasth3-cpu $PY -I $R/tt-project/t1905/rows1905.py prep $D/clips $D/rows &&
    HF_HUB_OFFLINE=1 $H/bin/fasth3-cpu $PY -I $R/tt-project/t1886/rows1886.py ecapa $D/rows \
      /home/smarton/fasth3/data/ecapa/dl-ecapa &&
    $PY -I $R/tt-project/t1905/rows1905.py table $D/rows && rows=yes
  # a strip of frames 0, 120 and 240 of each clip, to look at what was rendered
  $H/bin/fasth3-cpu bash -c 'for f in "$0"/clips/*.mp4; do ffmpeg -loglevel error -y -i "$f" -vf "select=eq(n\,0)+eq(n\,120)+eq(n\,240),scale=448:256,tile=3x1" -frames:v 1 "$0/look/strip-$(basename "$f" .mp4).jpg"; done' $D ||
    say "no strips"
fi
echo "$TAG ${c1:-none} fetched $got clips $clips rows $rows" > $D/chain.status
say "$(cat $D/chain.status)"
[ $got = yes ]
