#!/bin/bash
# Task 1436, on yyz2-c31u02 (run through bfrun1436.sh): put the rows the first box (yyz2-d35u08) wrote for render A before this
# box's own in results.txt and rows.txt, so the rows stay one series and the watcher counts forward 1. Safe to run twice.
# The rows are those of /home/smarton/fasth3/data/t1436/move/box-d35u08/ on blx04. Nothing outside /home/smarton/fasth3-ref1436.
B=/home/smarton/fasth3-ref1436
K=ex4-s43-f107-served4-olderos
pre() {  # pre FILE: the lines on stdin go before FILE's own, unless FILE already names the first box
  local f=$B/$1
  if grep -q 'yyz2-d35u08' "$f" 2> /dev/null; then echo "$1: already has the first box's rows"; cat > /dev/null; return 0; fi
  { cat; if [ -e "$f" ]; then cat "$f"; fi; } > "$f.new" && mv "$f.new" "$f" && echo "$1: $(grep -c . "$f") rows now"
}
pre results.txt <<ROWS
2026-12-07T14:24:12Z NOISE $K: the device twin's start noise 8507da4331f361f4 / 95aa470226dcbd33 is set (on yyz2-d35u08)
2026-12-07T15:39:25Z RATE $K: p2-fwd-0.json took 4161.3 s (piece 4213 s with the stages before it), 26 threads on cpus 6-31, forwards kept 1 (on yyz2-d35u08)
ROWS
pre rows.txt <<ROWS
2026-12-07T15:39:25Z $K piece 1 rc 7 in 4213 s; forwards kept 1; newest p2-fwd-0.json 4161.3 s; 26 threads on cpus 6-31 (on yyz2-d35u08; moved to $(hostname -s) 18:20Z, pieces count from 1 again)
ROWS
echo "$(hostname -s) $(date -u +%FT%TZ): forwards kept $(ls $B/ref/$K | grep -c -- '-fwd-[0-9]*\.json$'); driver $(cat $B/job/driver.pid 2> /dev/null) $(grep -qa bf1436 /proc/$(cat $B/job/driver.pid 2> /dev/null)/cmdline 2> /dev/null && echo alive || echo gone); load $(cut -d' ' -f1-3 /proc/loadavg); run.log: $(tail -n 1 $B/ref/$K/run.log | cut -c1-160)"
