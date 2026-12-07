#!/bin/bash
# Task 1417: clean-up of a Beanfield box after its render is copied back to blx04. Run from blx04 as
#   ssh <alias> bash -s < bfclean1417.sh
# It stops our guard by its recorded pid (its own process group), refuses while a driver, fetch or waiting start of ours is
# alive, removes /home/smarton/fasth3-ref1417 and nothing else, and prints one CLEAN line. Safe to run twice.
main() {
  B=/home/smarton/fasth3-ref1417
  [ -d "$B" ] || { echo "CLEAN: $B is already gone on $(hostname)"; return 0; }
  for p in driver next fetch; do
    f=$B/job/$p.pid
    [ -e "$f" ] || continue
    pid=$(cat "$f")
    if [ -n "$pid" ] && kill -0 "$pid" 2> /dev/null; then
      echo "CLEAN: refused, $p pid $pid is alive: $(ps -o args= -p "$pid" | cut -c1-100)"; return 3
    fi
  done
  f=$B/job/guard.pid
  if [ -e "$f" ]; then
    pid=$(cat "$f")
    if [ -n "$pid" ] && kill -0 "$pid" 2> /dev/null; then
      a=$(ps -o args= -p "$pid")
      case "$a" in
        *guard1417.sh*) kill -- "-$pid" 2> /dev/null || kill "$pid"; sleep 2
          kill -0 "$pid" 2> /dev/null && { echo "CLEAN: guard $pid did not stop"; return 4; }
          echo "guard $pid stopped" ;;
        *) echo "CLEAN: refused, guard.pid $pid is not our guard: $a"; return 5 ;;
      esac
    fi
  fi
  rm -rf -- "$B"
  [ -e "$B" ] && { echo "CLEAN: $B is still there on $(hostname)"; return 7; }
  echo "CLEAN: removed $B on $(hostname) at $(date -u +%FT%TZ); left in /home/smarton: $(ls -d /home/smarton/fasth3-ref* 2> /dev/null | tr '\n' ' ')"
}
main
