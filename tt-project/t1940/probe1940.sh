#!/bin/bash
# Task 1940: the wait between runs (read-only, model-free). Exit 0: wake a run, 1: not yet.
#   probe1940.sh <epoch of the latest wake> <stage> [<lines of STARTS-s42 at the hand-off, default 4>]
# stage: fwd1  = forward 1 of the recipe is home and the full decode of the device latents too
#        small = the small pass and the learned upscale of the recipe are home
#        tail  = the end-pose decode of the recipe's own latents is home;  full = its full decode too
#        4th argument (optional): the epoch by which rows1940.sh must have sent the end-pose row, else it wakes
#        rows  = rows1940.sh has sent the rows of the recipe's full clip (after the full decode is home and measured)
#        rate  = the small-pass rows are sent by prog1940.sh and the full-size forward has its first block line
#        time  = only the latest wake time
# Whatever the stage, it wakes when a watcher has ended, the recipe run was started again or blx04 was restarted.
L=/home/smarton/fasth3/data/t1940; R=$L/rec; S=/home/smarton/fasth3/tt-metal/tt-project/state/runs
n() { [ -f "$1" ] && wc -l < "$1" || echo 0; }
u() { sort -u "$1" 2> /dev/null | wc -l; }
why=""
case ${2:-time} in
  fwd1) [ -s "$R/s42/p1-x0-0-video.npy" ] && [ "$(u "$L/c31/PULLED")" -ge 2 ] && why="forward 1 of the recipe and the full decode of the device latents are home" ;;
  small) [ -s "$R/s42/p1-done.json" ] && [ -s "$R/s42/p2-up-video.npy" ] && why="the small pass and the upscale of the recipe are home" ;;
  rate) [ -e "$L/meas/posted-small" ] && [ -s "$L/meas/p2-block.txt" ] && why="the small-pass rows are sent and the full-size forward has its first block line" ;;
  tail) [ "$(u "$L/c31ref/PULLED")" -ge 1 ] && why="the end-pose decode of the recipe's latents is home" ;;
  full) [ "$(u "$L/c31ref/PULLED")" -ge 2 ] && why="the full decode of the recipe's latents is home" ;;
  rows) [ -e "$L/meas/posted-ref-full" ] && why="the rows of the recipe's full clip are sent" ;;
esac
[ "$(date +%s)" -ge "${1:-1797396000}" ] && why="the time of the latest wake has come"
[ "$(date -d "$(uptime -s)" +%s)" -gt 1797387000 ] && why="blx04 was restarted: the watchers are gone"
[ -e "$S/7728/t1940-rec.rc" ] && [ ! -s "$R/s42/done-latents.json" ] && why="watcher t1940-rec has ended without the recipe's latents"
[ -e "$S/7736/t1940-refdec.rc" ] && [ "$(u "$L/c31ref/PULLED")" -lt 2 ] && why="watcher t1940-refdec has ended before its two decodes"
[ -e "$S/7745/t1940-prog2.rc" ] && [ "$(u "$L/c31ref/PULLED")" -lt 2 ] && why="watcher t1940-prog2 has ended early"
[ -e "$S/7784/t1940-rows.rc" ] && [ ! -e "$L/meas/posted-ref-full" ] && why="watcher t1940-rows has ended before the rows of the full clip"
[ -n "${4:-}" ] && [ "$(date +%s)" -ge "$4" ] && [ ! -e "$L/meas/posted-ref-tail" ] && why="the end-pose row of the recipe is not sent 20 min before its told time"
[ "$(n "$R/STARTS-s42")" -gt "${3:-4}" ] && why="the recipe run was started again"
[ -n "$why" ] && { echo "t1940: wake: $why"; exit 0; }
echo "t1940: waiting (stage ${2:-time}): the recipe run in the authors' code on yyz2-c21u08 and the decodes on yyz2-c31u02"; exit 1
