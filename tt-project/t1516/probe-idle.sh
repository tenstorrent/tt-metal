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
marked() { [ -n "$(find $B/bad.$1 -mmin -1440 2>/dev/null)" ] && [ ! $B/retest.$1 -nt $B/bad.$1 ]; }  # retest.<node> newer than the mark: a repair of the node was reported, so one new pre-check may test it (a failed one touches the mark again)
T=$S/probe-idle.stamp        # at most one read of the cluster per 10 minutes: a younger answer is repeated
if [ -s $T ] && [ $(( $(date +%s) - $(stat -c %Y $T) )) -lt 600 ]; then
  l=$(cat $T); [ "$l" = notyet ] || { echo "$l"; exit 0; }; echo "$WAIT"; exit 1
fi
$C up > /dev/null 2>&1 || notyet "shared connection not up"
echo notyet > $T
ours=$(sed -n 's/^FH_OURS="\(.*\)"$/\1/p' $L)
hc=$(sed -n 's/^FH_HC_LOGS=\(\S*\).*/\1/p' $L)
# The same read also takes the cluster's last fabric health job of each node (run 5941, 12-08: the probe passed on an idle
# bh-glx-120-b04u08, and fh-submit.sh then refused the pre-check three times, "last fabric health check of it did not
# pass (263787|...|PREEMPTED)": a launch and a model wake for nothing). Same rule as fh-submit.sh: the last one that is
# not PENDING, of 3 days, is COMPLETED or there is none, and its log says 32 chips on the bus, 32 bound, or has no such line.
rs="sinfo -h -p bh_wan_machines -N -o '%N %T'
r=\$(sacct -a -N ${ours// /,} -S now-3days -X -n -P -o JobID,JobName,State 2>/dev/null); echo \"==fh rc=\$?\"
awk -F'|' '\$2 ~ /^fabric-health-/ && \$3 != \"PENDING\" {n=\$2; sub(/^fabric-health-/,\"\",n); last[n]=\$1 \"|\" \$3} END {for (n in last) print n \"|\" last[n]}' <<< \"\$r\" | while IFS='|' read -r n j s; do
  b=\$(grep -ohE '[0-9]+ chip\\(s\\) on the bus, [0-9]+ bound' $hc/\$n-slurm-\$j.log 2>/dev/null | tail -1); echo \"\$n|\$j|\$s|\$b\"; done
echo ==end"
all=$(timeout 50 $C ssh "echo $(base64 -w0 <<< "$rs") | base64 -d | bash" 2> /dev/null) || notyet "the cluster read did not answer"
out=$(sed '/^==fh/,$d' <<< "$all")
[ -n "$out" ] || notyet "sinfo gave no rows"
grep -qx '==fh rc=0' <<< "$all" && grep -qx '==end' <<< "$all" || notyet "sacct did not answer (fabric health records unread): $(sort -u <<< "$out" | paste -sd';')"
fh=$(sed -n '/^==fh/,/^==end/p' <<< "$all" | grep -v '^==')
fhbad() {  # prints why node $1 would be refused by the submit guard's fabric health rule; nothing when it passes
  local r; r=$(grep "^$1|" <<< "$fh" | tail -1); [ -n "$r" ] || return 0
  case $r in *'|COMPLETED|'|*'|COMPLETED|32 chip(s) on the bus, 32 bound') ;; *) echo "$r";; esac
}
off=$(sed -n 's/^FH_KEEP_OFF="\(.*\)"$/\1/p; s/^FH_HELD="\(.*\)"$/\1/p' $L | tr ' ' '\n' | cut -d: -f1)
idle=$(awk '$2=="idle"{print $1}' <<< "$out" | sort -u | while read -r n; do
  case " $ours " in *" $n "*) grep -qx "$n" <<< "$off" || marked $n || [ -n "$(fhbad $n)" ] || echo "$n";; esac; done | paste -sd' ')
[ -n "$idle" ] || notyet "none idle, not marked bad ($(ls $B 2>/dev/null | grep '^bad\.' | paste -sd' ')) and with a passed fabric health check (last per node: $(paste -sd';' <<< "$fh")): $(sort -u <<< "$out" | paste -sd';')"
echo "$(TZ=America/Toronto date '+%F %T %Z') idle: $idle" > $S/probe-idle.last
echo "t1516: idle bh_wan_machines node(s) of FastH3's now: $idle" | tee $T
