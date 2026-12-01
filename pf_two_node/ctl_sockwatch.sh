#!/bin/bash
# pfrate 12-01: run on the P host during a window (no Python, no GIL): every second, the kernel queues of P's connections to D (Recv-Q = bytes D sent that P has not read yet).
# A long control-socket stall with a big Recv-Q on P = P not reading (relay off / broken); Recv-Q ~0 while D reports a blocked send = the hold is on D's side.
# usage: ctl_sockwatch.sh <D ip> <D port> <out file>      (stop with kill)
D=$1; PORT=$2; OUT=$3
while true; do
  echo "$(date -u +%FT%T.%3NZ) $(ss -tnH dst $D:$PORT 2>/dev/null | awk '{printf "%s/%s ", $2, $3}')" >> $OUT
  sleep 1
done
