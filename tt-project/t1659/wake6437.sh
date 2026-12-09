#!/bin/bash
# wake6437.sh: the model-free wake check of task 1659 after run 6437 (the bf16 row is read). Read-only. Exit 0 once
# chain hf1659b (the HyperFlow twin render on yyz2-c21u08, watched from the project host) has ended either way;
# 1 while it runs. It prints the same line each time.
t=/home/smarton/fasth3/tt-metal/tt-project
"$t/harness/bin/ttp" detach --check "$t/state/runs/6420/hf1659b.rc" > /dev/null 2>&1
case $? in 0|2|4) echo "chain hf1659b ended"; exit 0 ;; esac
echo "waiting: the HyperFlow twin render on yyz2-c21u08 (chain hf1659b)"; exit 1
