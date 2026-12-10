#!/usr/bin/env bash
# usage: run.sh <name> [harness args...]; G6_KNOBS passes through. Profiles on this checkout's chip (lane 0).
set -u
R=/localdev/pmilojevic/campaign/bh-qb-15/slots/chip3
E=$R/ttnn/ttnn/operations/gen_to_memory_config/perf_experiments/decode_pull_interleaved
H=/localdev/pmilojevic/campaign/group6/ab/to_memory_config_r7
cd "$R"
export TT_METAL_HOME=$R PYTHONPATH=$R TT_METAL_PROFILER_PROGRAM_SUPPORT_COUNT=20000 TRACY_NO_WEB_SERVER=1
source python_env/bin/activate
export TT_METAL_CORE_GRID_OVERRIDE_TODEPRECATE="${TT_METAL_CORE_GRID_OVERRIDE_TODEPRECATE-10,9}"
NAME=$1; shift
mkdir -p $E/logs
export LOG=$E/logs/$NAME.jsonl E H
.claude/skills/tooling/scripts/chip_run.sh 0 "r5_$NAME" -t 1800 -- \
  bash -c 'python -m tracy -p -r -t "$CHIP_RUN_TRACY_PORT" $E/knob_harness.py --scenarios $H/scenarios.json --log "$LOG" "$@"' ab "$@" > $E/logs/$NAME.out 2>&1
CSV=$(ls -t $R/generated/chip_runs/r5_$NAME/profiler/reports/*/ops_perf_results_*.csv | head -1)
grep -E "KNOB|CHIP_RUN:" $E/logs/$NAME.out | tail -5
python $E/summarize.py "$CSV" "$LOG"
