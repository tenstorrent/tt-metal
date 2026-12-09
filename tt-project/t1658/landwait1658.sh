#!/bin/bash
# t1658: wait for the dry cases' DRYALL line (at most 40 min), then land what passed. Safe to run twice.
L=${1:?dry log}; shift; i=0
while ! grep -q 'DRYALL rc' "$L" && [ $i -lt 120 ]; do sleep 20; i=$((i + 1)); done
exec bash /home/smarton/fasth3/tt-metal/tt-project/t1658/land1658.sh "$L" "$@"
