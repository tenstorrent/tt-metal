#!/bin/bash
# test6367.sh: on the project host, detached. The block equality tests the coordinator ordered on 2026-12-15 15:55 PST
# (ltx-rt-mac's note facac4c1c6baf89c), before any thread change or host move of an ex2 render:
#   (a) from one saved ex2 state, the next block with 15 threads and with 30 threads on yyz2-c31u02: equal byte for byte?
#   (c) one block computed on yyz2-c31u02 with 15 threads against the same block as yyz2-d26u08's own render computed it.
# States: forward00.pt of ex2 seed 46 (there since 15:58 PST) and of ex2 seed 45 (when its forward 1 ends), each copied
# here and on to yyz2-c31u02 with sha256 equal on the three hosts. Arms (bin/blocktest6367.sh, one at a time, in test
# folders, never in a render's folder): s46 t15, s46 t30, s45 t15; beside them the source box's own run.log line of
# block 1 of forward 2 (s46 computes it with 30 loop threads, s45 with 15). Lines go to RESULTS; it changes no render.
set -uo pipefail
ROOT=/home/smarton/fasth3/tt-metal; X=$ROOT/tt-project/t1895/author; TTP=$ROOT/tt-project/harness/bin/ttp
T=/mnt/raid/smarton/fasth3-t1895; S=/home/smarton/fasth3/data/t1895-author/test6367
A=yyz2-d26u08; B=yyz2-c31u02; CPUS=${CPUS:-0,3,20-31,32,35,52-63}
RSH="ssh -o BatchMode=yes -o ConnectTimeout=12 -o ServerAliveInterval=30"
say() { echo "[test6367 $(date -u +%FT%TZ)] $*"; }
lockB() { timeout 290 $TTP lock --cpu $B -- "$@"; }
mkdir -p $S
lockB bash -c "$RSH $B 'mkdir -p $T/test6367' && $TTP copy -- rsync -a $X/blocktest6367.sh $B:$T/bin/blocktest6367.sh" < /dev/null || { say "STOP: the test script did not reach $B"; exit 4; }
stage() {  # stage SEED: forward00.pt of ex2 seed SEED from the source box to here and to the test box
  local K=$1 h="" hb="" i
  for i in $(seq 120); do
    h=$(timeout 40 $RSH $A "cd $T/ref-ex2-s$K && [ -s forward00.pt ] && sha256sum forward00.pt | cut -d' ' -f1" < /dev/null) || h=""
    [ ${#h} = 64 ] && break; h=""; sleep 20
  done
  [ -n "$h" ] || { say "no forward00.pt of ex2 s$K on $A within 40 min"; return 1; }
  mkdir -p $S/in-ex2-s$K
  timeout 900 $TTP copy -- rsync -a --partial $A:$T/ref-ex2-s$K/forward00.pt $S/in-ex2-s$K/forward00.pt < /dev/null || { say "copy of s$K from $A failed"; return 1; }
  [ "$(sha256sum $S/in-ex2-s$K/forward00.pt | cut -d' ' -f1)" = "$h" ] || { say "the copy of s$K here differs"; return 1; }
  for i in 1 2 3; do
    lockB bash -c "$RSH $B 'mkdir -p $T/test6367/in-ex2-s$K' && $TTP copy -- rsync -a --partial $S/in-ex2-s$K/forward00.pt $B:$T/test6367/in-ex2-s$K/forward00.pt" < /dev/null &&
      hb=$(lockB $RSH $B "sha256sum $T/test6367/in-ex2-s$K/forward00.pt | cut -d' ' -f1" < /dev/null | grep -E '^[0-9a-f]{64}$' | tail -1)
    [ "$hb" = "$h" ] && break; sleep 20
  done
  [ "$hb" = "$h" ] || { say "forward00.pt of s$K on $B differs ($hb)"; return 1; }
  echo "$h" > $S/in-ex2-s$K/SHA256; echo "STATE ex2-s$K forward00.pt sha256=$h equal on $A, the project host and $B" >> $S/RESULTS
  say "forward00.pt of ex2 s$K is on $B, sha256 $h equal on the three hosts"
}
arm() {  # arm SEED TAG LOOP_THREADS
  local K=$1 TAG=$2 LOOP=$3 r="" i
  lockB $TTP detach --remote $B --dir $T/detach test6367-s$K-$TAG -- env CPUS=$CPUS bash $T/bin/blocktest6367.sh ex2 $K $TAG $LOOP < /dev/null 2>&1 | head -3
  for i in $(seq 150); do
    sleep 20
    r=$(lockB $RSH $B "cat $T/test6367/ex2-s$K-$TAG/RESULT 2>/dev/null" < /dev/null | grep -E '^(OK|FAIL) ' | tail -1)
    [ -n "$r" ] && break
  done
  r=${r:-"FAIL ex2-s$K $TAG no RESULT within 50 min"}; echo "$r" >> $S/RESULTS; say "$r"
}
own() {  # own SEED: the source box's own line of block 1 of forward 2
  local K=$1 l="" i
  for i in $(seq 90); do
    l=$(timeout 40 $RSH $A "cd $T/ref-ex2-s$K && grep -E 'forward 2: block 1/50 state saved' run.log | tail -1; grep -E 'threads: |render: ' run.log $T/detach/ref-ex2-s$K*.log 2>/dev/null | tail -2" < /dev/null) || l=""
    grep -q 'state saved' <<< "$l" && break; l=""; sleep 20
  done
  [ -n "$l" ] || { echo "OWN ex2-s$K none within 30 min" >> $S/RESULTS; return 1; }
  echo "OWN ex2-s$K host=$A block=f2-b01 tensor_sha256=$(sed -n 's/.*tensor sha256 \([0-9a-f]\{64\}\).*/\1/p' <<< "$l" | head -1) file_sha256=$(sed -n 's/.*file sha256 \([0-9a-f]\{64\}\).*/\1/p' <<< "$l" | head -1) | $(grep -vE 'state saved' <<< "$l" | tr '\n' ' ' | cut -c1-260)" >> $S/RESULTS
  say "own s$K: $(tail -1 $S/RESULTS | cut -c1-200)"
}
stage 46 && { arm 46 t15 0; arm 46 t30 30; }
own 46
stage 45 && arm 45 t15 0
own 45
date -u +%FT%TZ > $S/DONE; say "done: $(grep -c . $S/RESULTS) lines in $S/RESULTS"
