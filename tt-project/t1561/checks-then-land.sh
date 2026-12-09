#!/bin/bash
# t1561: `ttp checks` on the land head in the land worktree (ttp push needs it there), then land1561.sh with the same args.
# Usage: checks-then-land.sh <sha to push> <chain rc file> <sha the device checks ran on> <ltx-rt tip the push head is built on>
# Exit 2: the checks did not pass, nothing pushed (their log: checks1561.log beside this job's log). Else land1561.sh's code.
set -u
P=/home/smarton/fasth3/tt-metal/tt-project; T=$P/harness/bin/ttp; W=$P/worktrees/t1561-land
cd $W || exit 2
[ "$(git rev-parse HEAD)" = "$1" ] && [ -z "$(git status --porcelain)" ] || { echo "the land worktree is not clean at ${1:0:12}"; exit 2; }
$T checks --target origin/ltx-rt > "${TTP_RUN_DIR:-/tmp}/checks1561.log" 2>&1; rc=$?
tail -6 "${TTP_RUN_DIR:-/tmp}/checks1561.log" | cut -c1-300
[ $rc = 0 ] || { $T progress report failure --key t1561-land "ttp checks on ${1:0:12} ended rc=$rc, nothing pushed" || true; exit 2; }
$T progress report result --key t1561-checks "ttp checks passed on ${1:0:12}" || true
exec bash $P/worktrees/t1561/tt-project/t1561/land1561.sh "$@"
