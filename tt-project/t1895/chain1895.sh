#!/bin/bash
echo "$0: STOP: yyz2-d30u08 is no longer ours (owner's word, 2026-12-15, message id 6290). This script names that box: give it a new box before it runs." >&2; exit 3
# chain1895.sh [scene ...]: task 1895's cohort jobs on yyz2-d30u08, one broker job per scene of the frozen cohort:
# the warm arm clip, then per seed (45, 46) the dense twin D and arm A from the same noise, in one process.
# Each through the broker-box kit (send.sh run: device-lint, occupancy, submit, probe, collect), budget 570 s (the
# broker limit stays 600 s, preemptable), no quiet option: quality jobs, their seconds are not clean.
# Before each send it reads the broker's list and waits while a job of task 1891 or 1893 runs or is queued (they go
# first). A job that stops on time (rc 7) or opens nothing (rc 75) is sent again under a new name, at most 3 sends
# per scene; the driver skips clips whose mp4 exists. Nothing is sent before the fixture manifest is frozen
# (COHORT.frozen names its sha256 and the scenes). Run under
# `ttp detach chain1895 --step none --idle-ok "waits on the yyz2-d30u08 broker" -- bash tt-project/t1895/chain1895.sh`.
H=/home/smarton/fasth3/tt-metal/tt-project/harness; S=$H/templates/broker-box/send.sh
A=/home/smarton/fasth3/data/flash-sol/a-fl-acceptance
export BROKER_BOX_STATE=/home/smarton/fasth3/data/t1895/broker
K=/mnt/raid/smarton/fasth3-d30u08/t1895
E="ssh -o BatchMode=yes -o ConnectTimeout=12"
now() { TZ=America/Los_Angeles date +%H:%M:%S; }
[ -s $A/COHORT.frozen ] || { echo "no $A/COHORT.frozen: the fixture manifest is not frozen, nothing sent"; exit 3; }
msha=$(sed -n 's/^manifest sha256: //p' $A/COHORT.frozen)
[ "$(sha256sum < $A/MANIFEST.json | cut -c1-64)" = "$msha" ] || { echo "MANIFEST.json is not the frozen one ($msha), nothing sent"; exit 3; }
[ "$(timeout 40 $E yyz2-d30u08 "sha256sum < $K/MANIFEST.json" | cut -c1-64)" = "$msha" ] || { echo "the box's MANIFEST.json is not the frozen one, nothing sent"; exit 3; }
want=${*:-$(sed -n 's/^scenes: //p' $A/COHORT.frozen)}
mkdir -p $BROKER_BOX_STATE
others_first() { # waits while a broker job of task 1891 or 1893 runs or is queued; gives up after about 90 min
  local n l
  for n in $(seq 45); do
    l=$(timeout 40 $E yyz2-d30u08 'tt-device-mcp status 2>&1') || { echo "broker list not read ($(now) PST)"; sleep 60; continue; }
    l=$(echo "$l" | awk '/^RECENT/ {exit} /\/t189[13]\//')
    [ -z "$l" ] && return 0
    echo "behind: $(echo "$l" | head -n 2 | cut -c1-110 | tr '\n' ';') ($(now) PST)"; sleep 120
  done
  return 1
}
job() { # job <scene>
  local sc=$1 label=t1895$1-served p s n rc name
  p="w${sc}s-n243-f6-e-s45-d0"; for s in 45 46; do p="$p,${sc}s-n243-f6-e-s$s-d5,${sc}s-n243-f6-e-s$s-d0"; done
  for n in ${SFX:-"- b c"}; do # SFX: the names' suffixes of a later round (a first round that opened nothing keeps its records)
    name=$sc${n#-}
    others_first || { echo "== $name not sent: jobs of tasks 1891 or 1893 held the queue for 90 min ($(now) PST)"; return 1; }
    echo "== $name sent $(now) PST"
    "$S" run yyz2-d30u08 1895 "$name" 570 "Flash arm A first + last acceptance cohort, scene $sc, seeds 45 and 46 with dense twins (quality job, seconds not clean)" \
      -- bash $K/r1895.sh "$name" "$label" "$p" "${p%%,*}"; rc=$?
    echo "== $name ended rc $rc $(now) PST"
    ttp progress report result --key "$name" "broker job of tag $name ended, sender rc $rc" > /dev/null 2>&1
    case $rc in 7 | 75) ;; *) break ;; esac
  done
}
for sc in $want; do job "$sc"; done
echo "== chain ended $(now) PST"
