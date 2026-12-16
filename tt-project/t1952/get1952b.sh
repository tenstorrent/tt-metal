#!/bin/bash
# Task 1952: goes on with the fetch of the card's ref2va file (get1952.sh's single connection fell from 37 MB/s to
# 1 MiB/s after 13 G): the rest in 6 ranges at once, each resuming by its own size and dropping a connection that
# stays under 2 MB/s for 20 s; then the pieces are joined and the sha256 is checked against the card's.
# Public file, no token. Exit: 0 there and equal, 6 failed (pieces kept for a rerun), 75 another fetch runs.
set -uo pipefail
D=/home/smarton/fasth3/data/t1952/ref2va; F=$D/v1r.safetensors; N=6
URL=https://huggingface.co/TenStrip/10Eros-Max/resolve/main/10Eros_Max_8stepTurbo_v1.0_ref2va_orthfix.safetensors
SIZE=40222934056; SHA=de05ba910c5c360f0d5a0f51c6130dcde3c48ba76a64ccf04e2f61446a8b9c3b
say() { echo "$(TZ=America/Los_Angeles date '+%m-%d %H:%M:%S PST') $*" >> $D/get.log; }
exec 9> $D/get.lock; flock -n 9 || { echo "T1952 get: another fetch holds the lock"; exit 75; }
[ -e $F ] && { say "GET_DONE already there"; exit 0; }
[ -e $D/segs.plan ] || stat -c %s $F.part > $D/segs.plan
have=$(cat $D/segs.plan)
[ "$(stat -c %s $F.part)" = "$have" ] || { say "GET_FAIL the part is $(stat -c %s $F.part) B, the plan says $have"; exit 6; }
rest=$((SIZE - have)); len=$(((rest + N - 1) / N))
say "GET_RANGES part $have B, $N ranges of $len B"
seg() {  # <i>: bytes have+i*len .. have+(i+1)*len-1 into seg<i>
  local i=$1 a b want f=$D/seg$1 t=0 got
  a=$((have + i * len)); b=$((have + (i + 1) * len - 1)); [ $b -lt $SIZE ] || b=$((SIZE - 1)); want=$((b - a + 1))
  while :; do
    got=$(stat -c %s $f 2> /dev/null || echo 0)
    [ $got -ge $want ] && break
    t=$((t + 1)); [ $t -le 300 ] || return 6
    nice -n 19 ionice -c 3 curl -sS -L --fail --speed-limit 2000000 --speed-time 20 -r $((a + got))-$b "$URL" >> $f 2>> $D/get.err
    sleep 2
  done
  [ "$(stat -c %s $f)" = "$want" ]
}
pids=; for i in $(seq 0 $((N - 1))); do seg $i & pids="$pids $!"; done
bad=0; for p in $pids; do wait $p || bad=1; done
[ $bad = 0 ] || { say "GET_FAIL a range did not complete: $(ls -l $D | awk '/seg[0-9]/ {printf "%s=%s ", $9, $5}')"; exit 6; }
nice -n 19 ionice -c 3 cat $F.part $(for i in $(seq 0 $((N - 1))); do echo $D/seg$i; done) > $F.join || { say "GET_FAIL join"; exit 6; }
[ "$(stat -c %s $F.join)" = $SIZE ] || { say "GET_FAIL joined size $(stat -c %s $F.join)"; rm -f $F.join; exit 6; }
got=$(nice -n 19 sha256sum $F.join | cut -d' ' -f1)
if [ "$got" = $SHA ]; then
  mv $F.join $F && rm -f $F.part $D/seg[0-9] $D/segs.plan && echo "$SHA  v1r.safetensors" > $D/SHA256SUMS
  say "GET_DONE sha256 equal, $SIZE B"; exit 0
fi
say "GET_MISMATCH sha256 $got"; rm -f $F.join; exit 6
