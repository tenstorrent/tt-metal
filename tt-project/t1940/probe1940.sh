#!/bin/bash
# Task 1940: the wait of run 7728's hand-off (read-only, model-free). Exit 0: wake a run, 1: not yet.
#   probe1940.sh [<epoch of the latest wake> [tiny]]    tiny: also wake when the tiny try-out is done
L=/home/smarton/fasth3/data/t1940; R=$L/rec; S=/home/smarton/fasth3/tt-metal/tt-project/state/runs
n() { [ -f "$1" ] && wc -l < "$1" || echo 0; }
why=""
[ "$(date +%s)" -ge "${1:-1797396000}" ] && why="the time of the latest wake has come"
[ "$(date -d "$(uptime -s)" +%s)" -gt 1797387000 ] && why="blx04 was restarted: the watchers are gone"
[ -e "$S/7728/t1940-rec.rc" ] && why="watcher t1940-rec has ended"
[ "$(n "$R/STARTS-s42")" -ge 2 ] && why="the recipe run was started again"
[ "$(n "$R/STARTS-tiny")" -ge 2 ] && why="the tiny try-out was started again"
[ "$(n "$R/CSTARTS")" -ge 1 ] && why="the conditioning was started again"
[ "${2:-}" = tiny ] && [ -s "$R/tiny/done-latents.json" ] && why="the tiny try-out of the recipe is done"
[ "$(sort -u "$L/c31/PULLED" 2> /dev/null | wc -l)" -ge 2 ] && why="the full decode of the device latents is home"
[ -n "$why" ] && { echo "t1940: wake: $why"; exit 0; }
echo "t1940: waiting for the full decode of the device latents, a restart or the latest wake time"; exit 1
