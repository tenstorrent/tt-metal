#!/bin/bash
# run1840.sh <name>: one broker job of task 1840 on yyz2-c21u08 (tt-device-mcp run-bg -t 600 --preemptable), from the
# 21:20 PST update of 12-13: once the box's device broker answers, a device job goes through it.
#   p0, p0-2  private kernel root, define 2 (the twin): fills the kernel cache, a warm-up and one row clip per kind
#   b0, b0-2  private root, define 8194 (max pass skipped): compiles its dense attention kernels, the same clips
#   ab, ab-2, ab-3  the picture job, both arms in one job: the twin then the arm, each its own process: text seeds
#             42-44 and first + last seeds 42-44 behind a warm-up clip per kind, from the same noise
# Writes jobs/<name>.log and jobs/<name>.rc: 0 done, 7 stopped on time (send it again under the next name: finished
# clips are skipped), 6 failed, 75 / 76 not started (lane closed, host load, chips held, soak live).
# A SIGTERM from the broker reaches job1840.sh, which stops its driver at the next clip end and exits 7.
set -u
T=/mnt/raid/smarton/fasth3-c21u08; Q=$T/t1840
name=${1:?job name}
E=served-sol5d1-79d8c58b378a-a29b7b89691c
TX=st1s-n243-f4-t; FL=ex4s-n243-f4-e
COLD=w$TX-s42-d3,$TX-s42-d3,w$FL-s42-d3,$FL-s42-d3
PLAN=w$TX-s42-d3,$TX-s42-d3,$TX-s43-d3,$TX-s44-d3,w$FL-s42-d3,$FL-s42-d3,$FL-s43-d3,$FL-s44-d3
mkdir -p $Q/jobs
CH=
trap '[ -z "$CH" ] || kill -TERM $CH 2> /dev/null' TERM INT HUP
run() { # <tag> <budget> <label> <plan> <env file suffix>
  local rc
  $Q/job1840.sh flash $1 $2 $3 $4 $E$5.env flash &
  CH=$!
  while :; do wait $CH; rc=$?; kill -0 $CH 2> /dev/null || break; done
  CH=
  return $rc
}
body() {
  local n ra rb
  [ -e $T/READY ] && [ ! -e $T/HOLD ] || { echo "T1840 not started: the lane is closed"; return 75; }
  awk '{exit !($1 < 44)}' /proc/loadavg || { echo "T1840 not started: host load $(cut -d' ' -f1 /proc/loadavg) is 44 or more"; return 75; }
  case $name in *-[0-9]) n=${name##*-} ;; *) n=1 ;; esac
  case $name in
    p0|p0-2) run t1840p0x$n 555 t1840p0-served $COLD -pack2 ;;
    b0|b0-2) run t1840b0x$n 555 t1840b0-served $COLD -pack8194 ;;
    ab|ab-2|ab-3)
      run t1840px$n 272 t1840p-served $PLAN -pack2; ra=$?
      case $ra in 0|7) ;; *) echo "T1840 ab rc p=$ra: the arm is not started"; return $ra ;; esac
      run t1840bx$n 272 t1840b-served $PLAN -pack8194; rb=$?
      echo "T1840 ab rc p=$ra b=$rb"
      [ $ra = 0 ] && [ $rb = 0 ] && return 0
      case $rb in 0|7) return 7 ;; *) return 6 ;; esac ;;
    *) echo "T1840: no job $name"; return 2 ;;
  esac
}
body > $Q/jobs/$name.log 2>&1
rc=$?
echo $rc > $Q/jobs/$name.rc.tmp && mv -f $Q/jobs/$name.rc.tmp $Q/jobs/$name.rc
tail -n 6 $Q/jobs/$name.log
exit $rc
