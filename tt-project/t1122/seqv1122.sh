#!/bin/bash
# seqv1122.sh: the variant chains of the 02:02 PST 12-02 update (the msg 2377 exception, thing 1: the as-served and
# full-attention arms). The ErosMax low-step file (v1t.safetensors) at 6 and 8 forwards, then Mystic 0.25 on it
# (v1tm025.safetensors) at 8. One chain after the other, so at most one variant job of this task waits in blx04's broker at a
# time: LightX2V and HyperFlow on base H3 keep the device first. Each chain gets its job-id notify (sub1122.sh) and its job-end
# notify (arm1122.sh). Launch: ttp detach --idle-ok "waits on the blx04 broker" seqv -- bash seqv1122.sh
set -u
P=/home/smarton/fasth3/tt-metal/tt-project
D=$P/t1122
cd $D || exit 1
say() { echo "$(TZ=America/Los_Angeles date '+%H:%M:%S PST') seqv: $*"; }
chain() {  # <name> <label> <what> <plan> <optional>
  local n=$1 label=$2 what=$3 plan=$4 opt=$5 names
  names=$(echo "$plan,$opt" | tr ',' '\n' | sed "s/^/$label-/" | tr '\n' ' ')
  bash $D/arm1122.sh $n $label $names > $D/arm.$n.log 2>&1 &
  bash $D/sub1122.sh $n $n.1 "$what" > $D/sub.$n.log 2>&1 &
  say "start chain $n ($label)"
  bash $D/chain1122.sh $n $label $plan $opt 2 > $D/$n.chain.out 2>&1
  say "chain $n ended: $(cat $D/$n.done 2>/dev/null)"
}
chain j10 v1t "the ErosMax low-step file (v1t.safetensors) as served against full attention, 6 and 8 forwards, ex4 seed 42 at 10 s and 6 s first" \
  ex4-10-f6-a-s42,ex4-10-f6-c-s42,ex4-6-f6-a-s42,ex4-6-f6-c-s42,ex4-10-f8-a-s42,ex4-10-f8-c-s42,ex4-6-f8-a-s42,ex4-6-f8-c-s42 \
  ex1-6-f6-a-s42,ex1-6-f6-c-s42,ex4s-6-f6-a-s44,ex4s-6-f6-c-s44,ex4s-10-f6-a-s44,ex4s-10-f6-c-s44,ex1-10-f6-a-s42,ex1-10-f6-c-s42,ex4-10-f6-b-s42
chain j11 v1tm025 "the ErosMax low-step file with Mystic 0.25 (v1tm025.safetensors) as served against full attention, 8 forwards, ex4 seed 42 at 10 s and 6 s first" \
  ex4-10-f8-a-s42,ex4-10-f8-c-s42,ex4-6-f8-a-s42,ex4-6-f8-c-s42,ex1-6-f8-a-s42,ex1-6-f8-c-s42 \
  ex4s-6-f8-a-s44,ex4s-6-f8-c-s44,ex4s-10-f8-a-s44,ex4s-10-f8-c-s44,ex1-10-f8-a-s42,ex1-10-f8-c-s42,ex4-10-f8-b-s42
say "both variant chains ended"
