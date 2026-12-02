#!/bin/bash
# Task 1135: after1135.sh <rc file> <command...>: start the command once the rc file of the job before it exists
# (whatever its exit code), so only one heavy process of this task runs at a time.
set -u
RC=${1:?rc file}; shift
end=$(( $(date +%s) + 36000 ))
until [ -e "$RC" ]; do
    [ "$(date +%s)" -lt "$end" ] || { echo "gave up waiting for $RC"; exit 3; }
    sleep 30
done
exec "$@"
