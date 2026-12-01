#!/bin/bash
# t1104: what follows the port job without a model run. Started detached:
#   ttp detach after1104 --idle-ok "waits on the blx04 broker" -- bash tt-project/t1104/after1104.sh <landing head>
# 1 waits for the port chain's end; 2 if gate1104.py passes, starts the default-path job on the landing head (label
# default; the job cap of the task: 4 jobs with the spike) beside 3 the export and measures (cpu1104.sh under
# fasth3-cpu), then waits for both. Exit 0: all ran; 31: port chain failed; 32: gate failed (CPU work still ran when
# the clips exist); else the failing step's code.
LAND=${1:?landing head}
P=/home/smarton/fasth3/tt-metal/tt-project; D=$P/t1104; R=/home/smarton/fasth3/data/t1104
PY=/home/smarton/fasth3/tt-metal/python_env/bin/python; L=$D/after1104.log
say() { echo "$(TZ=America/Los_Angeles date '+%m-%d %H:%M PST') $*" | tee -a $L; }
n=0; until [ -e $D/chain1104-port.done ]; do n=$((n + 1)); [ $n -le 1440 ] || { say "no end of the port chain after 8 h"; exit 30; }; sleep 20; done
say "port chain ended: $(cat $D/chain1104-port.done)"
[ -s $R/port/results.jsonl ] || { say "no results of the port job"; exit 31; }
RC=0; CH=
if $PY -I $D/gate1104.py >> $L 2>&1; then
  used=$(grep -c . $D/chain1104-port.ran 2>/dev/null || echo 1)
  export T1104_MAXJOBS=$((used >= 2 ? 1 : 2))
  say "gate passed: default-path job on $LAND (at most $T1104_MAXJOBS)"
  bash $D/chain1104.sh $LAND default >> $L 2>&1 & CH=$!
else
  say "gate failed: no default-path job"; RC=32
fi
if [ -e $R/port/2pl-fl-c4-s42.ok ] && [ -e $R/port/2pl-fl-ca-s6.ok ]; then
  $P/harness/bin/fasth3-cpu bash $D/cpu1104.sh >> $L 2>&1 || { c=$?; say "cpu work rc $c"; [ $RC != 0 ] || RC=$c; }
else
  say "no learned-kind clips: no export"; [ $RC != 0 ] || RC=33
fi
if [ -n "$CH" ]; then wait $CH || { c=$?; say "default chain rc $c"; [ $RC != 0 ] || RC=$c; }; fi
say "ends: $RC"; exit $RC
