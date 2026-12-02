#!/bin/bash
# Task 1135: after1135.sh <file>[:<file>...] <command...>: start the command once one of the files exists (the rc file
# of the job before it, whatever its exit code, or that job's DONE mark), so only one heavy process of this task runs
# at a time.
set -u
FILES=${1:?file[:file...]}; shift
IFS=: read -r -a files <<< "$FILES"
any() { local f; for f in "${files[@]}"; do [ -e "$f" ] && return 0; done; return 1; }
end=$(( $(date +%s) + 36000 ))
until any; do
    [ "$(date +%s)" -lt "$end" ] || { echo "gave up waiting for $FILES"; exit 3; }
    sleep 30
done
exec "$@"
