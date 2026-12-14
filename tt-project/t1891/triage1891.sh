#!/bin/bash
# t1891: the command of TT_METAL_DISPATCH_TIMEOUT_COMMAND_TO_EXECUTE. tt-metal runs it (blocking) at the dispatch
# timeout, inside the hung process's broker job, after it wrote the Inspector folder and before it throws.
# It only reads: tt-triage's op scripts (L1 reads) and the tensix PCs over the debug bus (the tensix-only copy
# dump_callstacks_tensix: no ethernet or DRAM core, no halt, no gdb), then the semaphores (L1 reads).
# It ends by itself before the arm's deadline (T1891_DEADLINE), so nothing of it outlives the job. Always exit 0.
L=/mnt/raid/smarton/fasth3-d30u08; Q=$L/t1891
OUT=${T1891_ROOT:-$Q/out/triage}; INSP=${T1891_INSP:-$PWD/generated/inspector}; TAG=${T1891_TRIAGE_TAG:-triage}
mkdir -p "$OUT"; LOG=$OUT/$TAG.log
now=$(date +%s); end=$((${T1891_DEADLINE:-$((now + 120))} - 8))
echo "triage start $(TZ=America/Los_Angeles date +%H:%M:%S) PST, $((end - now)) s to use, cwd $PWD" >> "$LOG"
export PYTHONPATH=$Q/pylibs PYTHONUNBUFFERED=1
# Inspector data: the folder the process wrote at the timeout (port 1 = no live server). The live RPC server cannot
# deliver getPrograms here (290 MB, over capnp's default limit; job g5), and the box copy of the folder loader has
# the limit raised. Such a process aborts at interpreter exit after its output is written: rc 134 is not a failure.
PORT=1
stage() { # name, share in percent of the time left, the tt-triage options
  local name=$1 pct=$2 t0 t; shift 2
  t0=$(date +%s); t=$(((end - t0) * pct / 100))
  if [ $t -lt 10 ]; then echo "stage $name: skipped, $((end - t0)) s left" >> "$LOG"; return; fi
  timeout -k 3 $t "$L/venv/bin/python" "$Q/triage/tt-triage.py" --disable-colors --disable-progress \
    --skip-version-check --inspector-rpc-port=$PORT --inspector-log-path="$INSP" "$@" > "$OUT/$TAG-$name.txt" 2>&1
  local rc=$?; echo "stage $name: rc $rc after $(($(date +%s) - t0)) s (limit $t s), $(wc -l < "$OUT/$TAG-$name.txt") lines" >> "$LOG"
}
stage ops 45 --run=dump_running_operations --run=dump_op_mesh
stage stacks 80 -v --run=dump_callstacks_tensix
stage sem 100 --run=dump_semaphores --run=dump_fast_dispatch
echo "triage end $(TZ=America/Los_Angeles date +%H:%M:%S) PST" >> "$LOG"
exit 0
