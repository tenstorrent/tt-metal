#!/bin/bash
# Task 1417 wake probe after run 5231 (read-only, run from the project root): exit 0 when both served-recipe CPU clips
# (seeds 44 and 42) have their rows' inputs (post/<NAME>/DONE or GIVEUP), when one has waited 20 minutes for the other,
# when the post driver has ended, or at the deadline (09:55 PST 12-07); exit 1 with one constant line until then.
D=/home/smarton/fasth3/data/t1417/post; a=$D/cpu-served-s44; b=$D/cpu-served-s42
have() { [ -e "$1/DONE" ] || [ -e "$1/GIVEUP" ]; }
if have $a && have $b; then echo 't1417: both served-recipe clips are ready for their rows'; exit 0; fi
if [ -n "$(find $a/DONE $a/GIVEUP $b/DONE $b/GIVEUP -mmin +20 2> /dev/null | head -n 1)" ]; then echo 't1417: one served-recipe clip has waited 20 minutes for its rows'; exit 0; fi
if [ -e /home/smarton/fasth3/tt-metal/tt-project/state/runs/5172/bfpost1417.rc ]; then echo 't1417: the post driver ended'; exit 0; fi
if [ "$(date +%s)" -ge 1796666100 ]; then echo 't1417: deadline 09:55 PST passed with a served-recipe clip missing'; exit 0; fi
echo 't1417: waits on the served-recipe CPU clips of seeds 44 and 42'; exit 1
