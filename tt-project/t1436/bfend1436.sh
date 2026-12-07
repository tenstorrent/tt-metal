#!/bin/bash
# Task 1436, on a Beanfield box our render leaves for good: end our processes by the pids our own launchers recorded
# (job/driver.pid and its children whose command line is in our folder, job/paused.pids, job/guard.pid, job/fetch.pid),
# never by name or pattern, then remove our folder. A paused (SIGSTOP) process cannot act on SIGTERM, so the driver and the
# render get SIGKILL, the driver first (it would start the next piece). usage: bfend1436.sh look|end   (safe to run twice)
B=/home/smarton/fasth3-ref1436
main() {
  local mode=${1:-look} d g f p c ours="" left
  cd / || exit 2
  mine() { c=$(tr '\0' ' ' < /proc/$1/cmdline 2> /dev/null); case "$c" in *"$2"*) return 0 ;; *) return 1 ;; esac; }
  kids() { for c in $(ps -o pid= --ppid "$1"); do echo "$c"; kids "$c"; done; }
  leftover() {  # a read-only look: processes whose command line is in our folder, this script and its ssh shell left out
    for p in /proc/[0-9]*; do
      c=$(tr '\0' ' ' < $p/cmdline 2> /dev/null)
      case "$c" in *bfend1436*) ;; *fasth3-ref1436*) echo "${p#/proc/} $(echo "$c" | cut -c1-120)" ;; esac
    done
  }
  if [ ! -d $B ]; then echo "$(hostname -s) $(date -u +%FT%TZ): no $B here; processes of ours left: $(leftover | wc -l)"; leftover; exit 0; fi
  d=$(cat $B/job/driver.pid 2> /dev/null); g=$(cat $B/job/guard.pid 2> /dev/null); f=$(cat $B/job/fetch.pid 2> /dev/null)
  if [ -n "$d" ] && mine "$d" bf1436; then
    for p in $(kids "$d"); do mine "$p" fasth3-ref1436 && ours="$ours $p"; done
  else echo "no live driver by job/driver.pid (${d:-none})"; d=""; fi
  for p in $(cat $B/job/paused.pids 2> /dev/null); do
    case " $ours " in *" $p "*) ;; *) mine "$p" fasth3-ref1436/code/ref1436.py && ours="$ours $p" ;; esac
  done
  [ -n "$g" ] && mine "$g" guard1436 || g=""
  [ -n "$f" ] && mine "$f" bffetch1436 || f=""
  echo "$(hostname -s) $(date -u +%FT%TZ) $mode: driver ${d:-none}, render${ours:- none}, guard ${g:-none}, fetch ${f:-none}"
  [ -n "$d$ours$g$f" ] && ps -o pid,ppid,stat,nlwp,rss,etimes,args -p "$(echo $d $ours $g $f | tr ' ' ',')" | cut -c1-150
  [ "$mode" = end ] || { echo "left over by command line:"; leftover; exit 0; }
  [ -n "$d" ] && kill -KILL "$d"
  for p in $ours; do kill -KILL "$p"; done
  [ -n "$g" ] && kill -TERM "$g"
  [ -n "$f" ] && kill -TERM "$f"
  for p in 1 2 3 4 5 6 7 8 9 10; do left=$(leftover); [ -z "$left" ] && break; sleep 2; done
  if [ -n "$left" ]; then echo "still there, folder kept:"; echo "$left"; exit 5; fi
  rm -rf $B
  echo "$(hostname -s) $(date -u +%FT%TZ): ended driver ${d:-none}, render${ours:- none}, guard ${g:-none}, fetch ${f:-none}; folder $( [ -e $B ] && echo STILL THERE || echo removed); $(free -g | awk 'NR == 2 {print "memory used " $3 " G, free " $4 " G"}'); $(uptime | sed 's/.*load/load/')"
  [ ! -e $B ]
}
main "$@"; exit $?
