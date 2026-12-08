#!/bin/bash
# retry_when probe of task 1472 (read-only): exit 1 with one fixed line while the two detached
# CPU reads run; exit 0 once both ended, or as soon as one ended with a failure (so the wake reads it).
R=/home/smarton/fasth3/tt-metal/tt-project/state/runs
T=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp
"$T" detach --check "$R/5434/still1472.rc" >/dev/null 2>&1; a=$?
"$T" detach --check "$R/5403/stage1472b.rc" >/dev/null 2>&1; b=$?
if [ "$a" -eq 0 ] && [ "$b" -eq 0 ]; then echo "task 1472: both CPU reads ended"; exit 0; fi
if [ "$a" -gt 1 ] || [ "$b" -gt 1 ]; then echo "task 1472: a CPU read ended with a failure (still1472=$a stage1472b=$b)"; exit 0; fi
echo "task 1472: waiting on the CPU reads still1472 and stage1472b on blx04"; exit 1
