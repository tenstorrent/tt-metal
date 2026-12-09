#!/bin/bash
# Task 1516 probe (read-only, one ssh over FastH3's shared exabox connection): is one of FastH3's bh_wan_machines nodes
# idle, so the byte match can be submitted there with --node and displace nobody? (The partition cancels a running job
# for a new one: `sbatch --test-only` of 09:57 EST 12-08 said "Preempts: 263967".)
# exit 0: a node is idle, named on the one line; exit 1: not yet, the same line each time (detail in tmp/t1516/probe-idle.last).
# `sinfo -t idle` also lists drained nodes, so the state column is compared to exactly "idle".
R=/home/smarton/fasth3/tt-metal
C=$R/tt-project/harness/bin/fasth3-exabox-conn
L=$R/tt-project/exabox/remote/fh-lib.sh
S=$R/tmp/t1516; mkdir -p $S
WAIT="t1516: waiting for an idle bh_wan_machines node of FastH3's (exabox, read by sinfo over the shared connection)"
notyet() { echo "$(TZ=America/Toronto date '+%F %T %Z') $1" > $S/probe-idle.last; echo "$WAIT"; exit 1; }
B=$R/tt-project/t1516/state  # bad.<node>: its pre-check failed; left out for 24 h from the mark's time (the charter: until a later pre-check passes), or until the mark is removed
T=$S/probe-idle.stamp        # at most one read of the cluster per 10 minutes: a younger answer is repeated
if [ -s $T ] && [ $(( $(date +%s) - $(stat -c %Y $T) )) -lt 600 ]; then
  l=$(cat $T); [ "$l" = notyet ] || { echo "$l"; exit 0; }; echo "$WAIT"; exit 1
fi
$C up > /dev/null 2>&1 || notyet "shared connection not up"
echo notyet > $T
out=$(timeout 40 $C ssh "sinfo -h -p bh_wan_machines -N -o '%N %T'" 2> /dev/null) || notyet "sinfo did not answer"
[ -n "$out" ] || notyet "sinfo gave no rows"
ours=$(sed -n 's/^FH_OURS="\(.*\)"$/\1/p' $L)
off=$(sed -n 's/^FH_KEEP_OFF="\(.*\)"$/\1/p; s/^FH_HELD="\(.*\)"$/\1/p' $L | tr ' ' '\n' | cut -d: -f1)
idle=$(awk '$2=="idle"{print $1}' <<< "$out" | sort -u | while read -r n; do
  case " $ours " in *" $n "*) grep -qx "$n" <<< "$off" || [ -n "$(find $B/bad.$n -mmin -1440 2>/dev/null)" ] || echo "$n";; esac; done | paste -sd' ')
[ -n "$idle" ] || notyet "none idle and not marked bad ($(ls $B 2>/dev/null | grep '^bad\.' | paste -sd' ')): $(sort -u <<< "$out" | paste -sd';')"
echo "$(TZ=America/Toronto date '+%F %T %Z') idle: $idle" > $S/probe-idle.last
echo "t1516: idle bh_wan_machines node(s) of FastH3's now: $idle" | tee $T
