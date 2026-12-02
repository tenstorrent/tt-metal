#!/bin/bash
# seq1122.sh: the jobs of the 23:17 PST 12-01 update, queued in its order while at most 3 of this task's jobs wait in blx04's broker
# (the spec's cap), each as its own chain1122.sh chain; and one early notify a job (early1122.sh). Started detached; waits on the broker.
set -u
P=/home/smarton/fasth3/tt-metal/tt-project
D=$P/t1122
cd $D || exit 1
say() { echo "$(date -u +%H:%M:%S) UTC seq: $*"; }
waiting() {  # this task's jobs in the broker's QUEUED section; empty when the status cannot be read
  tt-device-mcp status 2>/dev/null | awk '/^QUEUED/ { q = 1; ok = 1; next } /^RECENT/ { q = 0; ok = 1 } q && /\/t1122\// { n++ } END { if (ok) print n + 0 }'
}
early() { bash $D/early1122.sh "$@" > $D/early.$1.log 2>&1 & }
chain() {  # <name> <label> <plan> <optional> <max jobs>
  local n
  while :; do
    n=$(waiting)
    [ -n "$n" ] && [ "$n" -lt 3 ] && break
    sleep 60
  done
  say "start chain $1 ($2): $n of ours waiting"
  bash $D/chain1122.sh "$@" > $D/$1.chain.out 2>&1 &
  for i in $(seq 1 120); do  # until it has a job id (or ended): the next chain counts it
    grep -q "job" $D/$1.state 2>/dev/null && break
    [ -e $D/$1.done ] && break
    sleep 15
  done
  sleep 20
}
# early notifies of the jobs already queued (096 hf.d, 103 lx, 105 lx.e)
early lx-a lx lx-ex4-10-f4-a-s42 lx-ex1-10-f4-a-s42
early lx-e lx.e lx-ex4-10-f4-e-s42 lx-ex1-10-f4-e-s42
early hf-d hf.d hf-ex4-10-f8-d-s42 hf-ex1-10-f8-d-s42
# (i) HyperFlow on main, 10 s text seed 42 first
early hf-e hf.e hf-ex4-10-f8-e-s42 hf-ex1-10-f8-e-s42
chain j6 hf.e ex4-10-f8-e-s42,ex1-10-f8-e-s42 ex4-6-f8-e-s42,ex1-6-f8-e-s42,ex4-10-f8-e-s43 2
# (ii) LightX2V arm d
early lx-d lx.d lx-ex4-10-f4-d-s42 lx-ex1-10-f4-d-s42
chain j7 lx.d ex4-10-f4-d-s42,ex1-10-f4-d-s42 ex4-6-f4-d-s42,ex1-6-f4-d-s42,ex4-10-f4-d-s43,ex1-10-f4-d-s43 2
# (iii) HyperFlow on the ex4 start frame, seed 44, as served; (iv) 6 s text
early hf-s44 hf hf-ex4s-10-f8-a-s44
chain j8 hf ex4s-10-f8-a-s44,ex4-6-f8-a-s42,ex1-6-f8-a-s42 ex4s-10-f8-c-s44,ex4-6-f8-c-s42,ex1-6-f8-c-s42,ex4-6-f8-b-s42,ex1-6-f8-b-s42,ex1-10-f8-a-s43,ex1-10-f8-b-s43,ex1-10-f8-c-s43 2
early hf-d-s44 hf.d hf-ex4s-10-f8-d-s44
chain j9 hf.d ex4s-10-f8-d-s44 ex4-6-f8-d-s42,ex1-6-f8-d-s42,ex4-10-f8-d-s43 2
say "all chains started; waiting for them"
wait
say "done: $(for n in j2 j4 j5 j6 j7 j8 j9; do printf '%s=%s ' $n "$(cat $D/$n.done 2>/dev/null || echo none)"; done)"
