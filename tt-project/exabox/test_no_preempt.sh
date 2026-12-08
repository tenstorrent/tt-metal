#!/bin/bash
# CPU-only: FastH3 never preempts on exabox (task #1516). Before every submit and before every move of a pending job
# Slurm is asked with `sbatch --test-only` for the same request; fh_preempts (fh-lib.sh) reads the answer and
# fh_no_preempt refuses, one "[fh-guard] refused" line with the job ids and return 75, unless the answer names a
# start time and no job it would preempt. Canned answers here (the first is the cluster's own of 12-08, run 5636);
# fh-submit.sh and fh-move.sh as a whole are tested in harness/bin/tests/test_fh_yield.py.
set -u
X=$(dirname "$(readlink -f "$0")"); S=$(mktemp -d); trap 'rm -rf $S' EXIT; fails=0
mkdir -p $S/bin $S/root; export FH_ROOT=$S/root; . "$X/remote/fh-lib.sh"
is() {  # <label> <the line fh_preempts must print (a prefix for "error")> <answer>
  local got; got=$(printf '%s' "$3" | fh_preempts)
  case $got in "$2"|"$2 "*) [ "$2" != error ] || [ "$(wc -l <<<"$got")" = 1 ] || got=;; *) got="!$got";; esac
  case $got in ''|'!'*) echo "FAIL parser: $1: got [${got#!}], want [$2]"; fails=1;; *) echo "ok   parser: $1 -> $got";; esac
}
START='sbatch: Job 264667 to start at 2026-12-08T18:20:59 using 1 processors on nodes bh-glx-120-b05u08 in partition bh_wan_machines'
is "preempts one job" "preempts 263967" "$START
sbatch:   Preempts: 263967"
is "preempts several jobs, an array task among them" "preempts 263967 264001 264418_3" "$START
sbatch:   Preempts: 263967,264001 264418_3"
is "preempts, behind the topology warning" "preempts 263967" "sbatch: warning: topology/tree: no switch for node x
$START
sbatch:   Preempts: 263967
"
is "the same job named twice counts once" "preempts 263967" "$START
sbatch:   Preempts: 263967
sbatch:   Preempts: 263967"
is "lower case, one line" "preempts 5" "sbatch: Job 7 to start at 2026-12-08T18:20:59 on nodes n; preempts job 5"
is "does not preempt" "ok" "$START"
is "does not preempt, behind the topology warning" "ok" "sbatch: warning: Topology plugin: nothing
$START
"
is "an error answer" "error" "sbatch: error: Batch job submission failed: Requested node configuration is not available"
is "no answer at all" "error no answer" ""
is "a start time is not enough when the preempt line has no id" "error" "$START
sbatch:   Preempts:"
is "a preempt error without a start time" "error" "sbatch: error: Job would preempt, which QOS forbids"
is "some other text" "error" "sbatch: Submitted batch job 12"

# fh_no_preempt with a stub sbatch: it passes --test-only and the request, and returns 0 or 75 with one line
cat > $S/bin/sbatch <<'STUB'
#!/bin/bash
echo "$*" >> "$S/sbatch.log"
case " $* " in *" --test-only "*) cat "$S/answer" >&2; exit "$(cat "$S/rc")";; esac
echo 77
STUB
chmod +x $S/bin/sbatch; export S; PATH=$S/bin:$PATH
ask() {  # <label> <want rc> <words the line must have> <sbatch's exit code> <answer>
  local out rc; printf '%s\n' "$5" > $S/answer; echo "$4" > $S/rc; : > $S/sbatch.log
  out=$(fh_no_preempt "this device job (x, 10 min) on bh-glx-120-b05u08" -p bh_wan_machines -w bh-glx-120-b05u08 -N 1 --exclusive --time=10 job.sbatch); rc=$?
  local calls; calls=$(cat $S/sbatch.log)
  if [ $rc = "$2" ] && [ "$calls" = "--test-only -p bh_wan_machines -w bh-glx-120-b05u08 -N 1 --exclusive --time=10 job.sbatch" ] &&
     { [ $rc = 0 ] && [ -z "$out" ] || { [ $rc = 75 ] && [ "$(wc -l <<<"$out")" = 1 ] && [[ $out == "[fh-guard] refused: this device job"*"$3"* ]]; }; }; then echo "ok   fh_no_preempt: $1 -> rc $rc"
  else echo "FAIL fh_no_preempt: $1: rc $rc, calls [$calls]: $out"; fails=1; fi
}
ask "would preempt" 75 "would preempt job(s) 263967 (the answer of sbatch --test-only)" 0 "$START
sbatch:   Preempts: 263967"
ask "would not preempt" 0 "" 0 "$START"
ask "an error answer" 75 "named no start time" 1 "sbatch: error: Batch job submission failed: Invalid partition name specified"
ask "no answer" 75 "named no start time" 0 ""
for v in FH_PREEMPT FH_FORCE FH_ALLOW_PREEMPT FH_SKIP_TEST_ONLY; do export $v=1; done
ask "would preempt, with override-looking variables set" 75 "would preempt job(s) 263967" 0 "$START
sbatch:   Preempts: 263967"
[ $fails = 0 ] && echo "test_no_preempt: all ok" || echo "test_no_preempt: FAILED"
exit $fails
