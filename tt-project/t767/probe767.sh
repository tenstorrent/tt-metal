#!/bin/bash
# t767: retry_when probe. Exit 0 once the exabox batch ended or <n> of its jobs (the build counts) ended; 1 while
# it waits; 255 when exabox cannot be reached. Usage: probe767.sh <submit log of the run> [n; default 3]
D=$(dirname "$(readlink -f "$0")"); RUN=$(sed -n 's/^run=//p' "$1" 2>/dev/null | tail -1)
[ -n "$RUN" ] || { [ -e "${1%.log}.rc" ] && grep -qv '^0' "${1%.log}.rc" && { echo "t767: the submit failed"; exit 0; }; echo "t767: waiting for the exabox submit"; exit 1; }
out=$(timeout 50 $D/../exabox/submit.sh status $RUN 2>&1); rc=$?
case $rc in 0) echo "t767: exabox run $RUN ended"; exit 0;; 1) ;; *) echo "t767: exabox not reachable (rc $rc)"; exit 255;; esac
n=$(grep -c '^JOB_RC=' <<<"$out"); echo "t767: exabox run $RUN: $n jobs ended, waiting for ${2:-3}"
[ "$n" -ge "${2:-3}" ]
