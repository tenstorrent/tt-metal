#!/bin/bash
# usage: rmd30-1800.sh check|remove
# The four ledger entries of task 1800 on yyz2-d30u08, one guarded call per entry (freed space per entry).
# Allowed references: files of finished tasks 1756, 1760 (t1756/) and 1761 (bin/jobda1761.sh, entry 9940).
set -u
here=$(cd "$(dirname "$0")" && pwd); mode=${1:-check}
A=yyz2-d30u08; B=/mnt/raid/smarton/fasth3-d30u08
ALLOW='^(t1756/(job|boxread)(1756|1760)\.sh|bin/jobda1761\.sh)$'
run() { id=$1; shift; echo "=== ENTRY $id"; "$here/rm1800.sh" "$mode" "$A" "$B" "$ALLOW" "$@"; echo "ENTRY $id rc $?"; }
run 10045 bin/jobda1755.sh t1755da 'jobs/jobda1755-*' 'jobs/t1755k*'
run 9927 tree-08102a75f145 tasks/t1755-r.env
run 9933 tree-3ed8f129018b tree-6c8126af8f31
run 9974 tree-3dba04a274bc
