#!/bin/bash
# Starts a t916 chain once another one has ended (one FastH3 job at a time on blx04):
#   wait916.sh <the other chain's done marker> <command...>
M=${1:?marker}; shift; n=0
until [ -e "$M" ]; do
  n=$((n + 1)); [ $n -le 720 ] || { echo "[wait916] $M not there after 12 h: nothing started"; exit 4; }; sleep 60; done
echo "[wait916] $M is there ($(cat "$M")) $(TZ=America/Los_Angeles date '+%H:%M PST'): $*"
exec "$@"
