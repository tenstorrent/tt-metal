#!/bin/bash
# Task 1495, blx04: one line on an arm's Beanfield render, from the files on blx04 only (no ssh).
#   status1495.sh W|N
ARM=${1:-}
case "$ARM" in W | N) ;; *) echo "usage: status1495.sh W|N"; exit 3 ;; esac
D=/home/smarton/fasth3/data/t1495/$ARM; ST=$D/go.state
get() { sed -n "s/^$1=//p" "$ST" 2> /dev/null | tail -n 1; }
one() { head -n 1 "$1" 2> /dev/null | tr -d '\n' | cut -c1-"${2:-200}"; }
[ -d "$D" ] || { echo "arm $ARM: not launched (no $D)"; exit 0; }
pid=$(one "$D/chain.pid" 10 | tr -dc 0-9); chain="not running"
[ -n "$pid" ] && tr '\0' ' ' < "/proc/$pid/cmdline" 2> /dev/null | grep -q "go1495.sh $ARM" && chain="running (pid $pid)"
[ "$chain" = "not running" ] && [ -e "$D/EXIT" ] && chain="ended, EXIT $(one "$D/EXIT" 5)"
line="arm $ARM: chain $chain; box $(get box | grep . || echo none); job $(get job | grep . || echo none)"
[ -e "$D/FWD1" ] && line="$line; FWD1 $(one "$D/FWD1" 12) s"
[ -e "$D/P1-FRAMES" ] && line="$line; P1-FRAMES yes"
[ -e "$D/CLIP" ] && line="$line; CLIP yes ($(one "$D/CLIP" 60))"
[ -n "$(get left)" ] && [ ! -e "$D/CLIP" ] && line="$line; left: $(get left)"
[ -e "$D/FAILED" ] && line="$line; FAILED: $(one "$D/FAILED" 300)"
[ -e "$D/progress" ] && line="$line; progress: $(one "$D/progress" 400)"
echo "$line"
