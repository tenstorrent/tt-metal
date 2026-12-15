#!/bin/bash
# chain1895c.sh [scene ...]: makes task 1895's cohort clips again on yyz2-c21u08, for their lossless frames and sound
# (those of the frozen clips were lost with yyz2-d30u08; owner's word 2026-12-15, message id 6290; coordinator's
# update of 10:46 PST 12-15: only through the broker on yyz2-c21u08, at most 600 s, the hash check first).
# chain1895.sh for the c21u08 lane: one broker job per scene (the warm arm clip, then per seed the dense twin D and
# arm A from the same noise), through the broker-box kit (send.sh run: device-lint, occupancy, submit, probe,
# collect), budget 570 s, preemptable, no quiet option (quality jobs, their seconds are not clean and are no timing).
# After each scene check1895c.sh compares every re-made clip with the frozen one by sha256 (frames, mp4, sound,
# noise, latent). The next scene is sent only when all are equal; if one differs the chain stops and writes
# remake/STOPPED (ltx-rt-mac decides; the clips are not used). Same kit, tree, build, env file, cases and pictures
# as the frozen clips; box/r1895c.sh differs from r1895.sh in the lane folder only.
# Before each send it waits while another FastH3 job is running or queued at the broker (they go first).
# Run under `ttp detach chain1895c --step none --idle-ok "waits on the yyz2-c21u08 broker" -- bash tt-project/t1895/chain1895c.sh`.
D=/home/smarton/fasth3/tt-metal/tt-project; H=$D/harness; S=$H/templates/broker-box/send.sh
A=/home/smarton/fasth3/data/flash-sol/a-fl-acceptance; M=$A/remake
export BROKER_BOX_STATE=/home/smarton/fasth3/data/t1895/broker-c21u08
B=yyz2-c21u08; K=/mnt/raid/smarton/fasth3-c21u08/t1895
E="ssh -o BatchMode=yes -o ConnectTimeout=12"
now() { TZ=America/Los_Angeles date +%H:%M:%S; }
[ -s $A/COHORT.frozen ] || { echo "no $A/COHORT.frozen: nothing sent"; exit 3; }
msha=$(sed -n 's/^manifest sha256: //p' $A/COHORT.frozen)
[ "$(sha256sum < $A/MANIFEST.json | cut -c1-64)" = "$msha" ] || { echo "MANIFEST.json is not the frozen one ($msha), nothing sent"; exit 3; }
[ "$(timeout 40 $E $B "sha256sum < $K/MANIFEST.json" | cut -c1-64)" = "$msha" ] || { echo "the box's MANIFEST.json is not the frozen one, nothing sent"; exit 3; }
want=${*:-$(sed -n 's/^scenes: //p' $A/COHORT.frozen)}
mkdir -p $BROKER_BOX_STATE $M
others_first() { # waits while another FastH3 job runs or is queued at the broker; gives up after about 90 min
  local n l
  for n in $(seq 45); do
    l=$(timeout 40 $E $B 'tt-device-mcp status 2>&1') || { echo "broker list not read ($(now) PST)"; sleep 60; continue; }
    l=$(echo "$l" | awk '/^RECENT/ {exit} /fasth3-c21u08\//')
    [ -z "$l" ] && return 0
    echo "behind: $(echo "$l" | head -n 2 | cut -c1-110 | tr '\n' ';') ($(now) PST)"; sleep 120
  done
  return 1
}
job() { # job <scene>: 0 the scene's job ended 0, else its code
  local sc=$1 label=t1895$1-served p s n rc=1 name
  p="w${sc}s-n243-f6-e-s45-d0"; for s in 45 46; do p="$p,${sc}s-n243-f6-e-s$s-d5,${sc}s-n243-f6-e-s$s-d0"; done
  for n in ${SFX:-"m n o"}; do # names apart from the first jobs' (ex4, ex4b, ex4r, ...); SFX: a later round
    name=$sc$n
    others_first || { echo "== $name not sent: other FastH3 jobs held the queue for 90 min ($(now) PST)"; return 1; }
    echo "== $name sent $(now) PST"
    "$S" run $B 1895 "$name" 570 "Flash arm A first + last acceptance cohort made again for its lossless frames, scene $sc, seeds 45 and 46 with dense twins (quality job, seconds not clean)" \
      -- bash $K/r1895c.sh "$name" "$label" "$p" "${p%%,*}"; rc=$?
    echo "== $name ended rc $rc $(now) PST"
    ttp progress report result --key "$name" "broker job of tag $name ended, sender rc $rc" > /dev/null 2>&1
    case $rc in 7 | 75) ;; *) break ;; esac
  done
  return $rc
}
for sc in $want; do
  [ -s $M/$sc.check ] && grep -q "^CHECK1895C $sc: all four clips equal" $M/$sc.check && { echo "== $sc: already made again and equal"; continue; }
  job "$sc" || { echo "$sc: the job did not end 0 ($(now) PST)" > $M/STOPPED; echo "== chain stopped: the job of $sc did not end 0"; exit 1; }
  bash $D/t1895/check1895c.sh "$sc"; c=$?
  [ $c = 2 ] && { sleep 90; bash $D/t1895/check1895c.sh "$sc"; c=$?; }
  [ $c = 0 ] || { echo "$sc: hash check rc $c ($(now) PST): see $M/$sc.check" > $M/STOPPED; echo "== chain stopped: the hash check of $sc gave rc $c; nothing more sent"; exit 1; }
done
echo "== chain ended $(now) PST: $want made again, every clip equal to the frozen one"
