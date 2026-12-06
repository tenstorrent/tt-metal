#!/bin/bash
# Task #1392: run by the daemon (on_pass_cmd) once post1392b of run 5004 has ended. Model-free: writes the done
# hand-off kept in handoff-done.json (its follow-up carries part B's read), so no further model run of this task spends.
set -u
D=/home/smarton/fasth3/tt-metal/tt-project/t1392
[ -n "${TTP_RESULT:-}" ] || { echo "TTP_RESULT is not set"; exit 1; }
cp "$D/handoff-done.json" "$TTP_RESULT.tmp" && mv "$TTP_RESULT.tmp" "$TTP_RESULT" && echo "done hand-off written to $TTP_RESULT"
