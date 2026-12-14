#!/bin/bash
# chain1882.sh: task 1882's five broker jobs on yyz2-d30u08, in the spec's order: A text, B text, C text,
# B first + last, A first + last. Each through the broker-box kit (send.sh run: device-lint, occupancy, submit,
# probe, collect), quiet option on, budget 570 s (the broker limit stays 600 s, preemptable). A job that stops on
# time (rc 7) or opens nothing (rc 75) is sent again under a new tag and job name, at most 3 sends per arm; the driver
# skips clips whose mp4 exists. Run under `ttp detach chain1882 --idle-ok "waits on the yyz2-d30u08 broker"`.
# Arms to run: all five, or the names given as arguments (atext btext ctext bfl afl).
H=/home/smarton/fasth3/tt-metal/tt-project/harness; S=$H/templates/broker-box/send.sh
export BROKER_BOX_QUIET=1 BROKER_BOX_STATE=/home/smarton/fasth3/data/t1882/broker
K=/mnt/raid/smarton/fasth3-d30u08/t1882
plan() { # plan <scene> <forwards> <mode> <twin tail> <suffix>: the warm arm clip, then per seed the dense twin and the arm
  local p="w${1}s-n243-f$2-$3-s42-d0$5" s
  for s in 42 43 44; do p="$p,${1}s-n243-f$2-$3-s$s-d$4$5,${1}s-n243-f$2-$3-s$s-d0$5"; done
  echo "$p"
}
arm() { # arm <name> <label> <plan> <what>
  local base=$1 label=$2 p=$3 what=$4 n rc name
  for n in "" b c; do
    name=$base$n
    echo "== $name sent $(TZ=America/Los_Angeles date +%H:%M:%S) PST"
    "$S" run yyz2-d30u08 1882 "$name" 570 "$what" -- bash $K/r1882.sh "$name" "$label" "$p" "${p%%,*}"; rc=$?
    echo "== $name ended rc $rc $(TZ=America/Los_Angeles date +%H:%M:%S) PST"
    ttp progress report result --key "$name" "broker job of tag $name ended, sender rc $rc" > /dev/null 2>&1
    case $rc in 7 | 75) ;; *) break ;; esac
  done
}
want=${*:-atext btext ctext bfl afl}
for a in $want; do
  case $a in
  atext) arm atext t1882at-served "$(plan st1 6 t 5 '')" "Flash 6 forwards NVIDIA schedule, text, timing with dense twins" ;;
  btext) arm btext t1882bt-served "$(plan st1 4 t 3 '')" "Flash 4 forwards NVIDIA schedule, text, timing with dense twins" ;;
  ctext) arm ctext t1882ct-served "$(plan st1 4 t 3 -r)" "Flash 4 forwards NVIDIA schedule with the two-thirds first forward, text, timing with twins" ;;
  bfl) arm bfl t1882bf-served "$(plan ex4 4 e 3 '')" "Flash 4 forwards NVIDIA schedule, first + last, timing with dense twins" ;;
  afl) arm afl t1882af-served "$(plan ex4 6 e 5 '')" "Flash 6 forwards NVIDIA schedule, first + last, timing with dense twins" ;;
  *) echo "unknown arm $a" ;;
  esac
done
echo "== chain ended $(TZ=America/Los_Angeles date +%H:%M:%S) PST"
