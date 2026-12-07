#!/bin/bash
# task 1417, on a Beanfield box: start the fetch, and when asked restart the render driver (own pid from job/driver.pid only).
# usage: [RESTART=1] [SMOKE=0] [ARMS1=1] bfstart1417.sh [card] [r2v]   ARMS1: keep only the first arm, the rest goes to arms-later.txt
B=/home/smarton/fasth3-ref1417; cd $B || exit 2; mkdir -p job
if [ "${ARMS1:-0}" = 1 ] && [ ! -e arms-later.txt ]; then sed -n '2,$p' arms.txt > arms-later.txt; sed -n 1p arms.txt > arms.txt.new && mv arms.txt.new arms.txt; fi
if [ "${RESTART:-0}" = 1 ]; then
  p=$(cat job/driver.pid 2>/dev/null)
  if [ -n "$p" ] && [ -r "/proc/$p/cmdline" ] && tr '\0' ' ' < "/proc/$p/cmdline" | grep -q bf1417.sh; then
    kill "$p"; for i in 1 2 3 4 5 6; do [ -e "/proc/$p" ] || break; sleep 1; done
  fi
  BF1417_SMOKE=${SMOKE:-0} setsid nohup bash code/bf1417.sh >> job/driver.out 2>&1 < /dev/null &
fi
setsid nohup bash code/bffetch1417.sh "$@" >> job/fetch.log 2>&1 < /dev/null &
sleep 3
echo "$(hostname -s) $(date -u +%FT%TZ) driver $(cat job/driver.pid 2>/dev/null) fetch $(cat job/fetch.pid 2>/dev/null) arms $(grep -c . arms.txt): $(cut -d' ' -f1 arms.txt | tr '\n' ' ')"
