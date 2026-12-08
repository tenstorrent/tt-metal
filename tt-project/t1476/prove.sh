#!/bin/bash
# tt-project/t1476/prove.sh (task 1476, run 5630): spec steps 4-5 by itself, once the route to yyz2-d26u02 is back.
# Launched with `ttp detach prove1476 --idle-ok ...`; it waits (a read each 60 s, 6 h at most) and then
#   A  waits until the bridge port listens and Quad and tt-buddy read the box as free;
#   B  gives the box's check mirror a base (harness/bin/fasth3-checks-seed-mirror) and records it in the ledger;
#   C  `ttp checks --spill-probe` until it passes (the harness's own known-good run on the host);
#   D  one real `ttp checks` of the Flash land head that blx04 last passed (run 5506, 297e7379abb5), started while
#      blx04's load is over 32: it must reach the host within 300 s, pass, and pass the same test ids as run 5506;
#   E  a second such run, same conditions;
#   F  only then: the proof file the waiting pushes look for, and the `CHECKS spill:` note.
# A step that fails while the box answers: no proof file, `ttp notify` starting SPILL OFF. It never sets a key,
# never touches the load gate and starts nothing on the host but ttp's own checks and the seeding.
# Results: /home/smarton/fasth3/data/t1476/prove/ (result.txt, done = "<rc> <why>"; rc 0 proved, 1 failed, 3 not run).
set -u
ROOT=/home/smarton/fasth3/tt-metal
H=$ROOT/tt-project/harness
A=yyz2-d26u02
D=/home/smarton/fasth3/data/t1476
OUT=$D/prove
WT=$D/wt
HEAD=297e7379abb5fa9e4d31004895664834fcf8151a
REF=$ROOT/tt-project/state/runs/5506/checks.log
RD=${TTP_RUN_DIR:-}
END=$(($(date +%s) + 6 * 3600))
mkdir -p "$OUT" || exit 1
cd "$H" || exit 1
rm -f "$OUT/done"
: > "$OUT/result.txt"

res() { echo "$1" >> "$OUT/result.txt"; echo "$(TZ=America/Toronto date '+%H:%M:%S %Z') $1"; }
box_up() { ss -ltn 2> /dev/null | grep -q '127.0.0.1:2254 ' && "$H/bin/fasth3-checks-spill-pre" --box "$A" > /dev/null 2>&1; }
switch_on() { ttp config FastH3 delivery.checks_spill_hosts 2> /dev/null | grep -q "\"$A\""; }
finish() { # finish RC WHY
    res "end rc=$1 $2"
    [ -d "$WT" ] && git -C "$ROOT" worktree remove --force "$WT" > /dev/null 2>&1
    echo "$1 $2" > "$OUT/done.tmp" && mv "$OUT/done.tmp" "$OUT/done"
    exit "$1"
}
fail() { # fail STEP WHY: told to the coordinator when the box answers; a dropped route it already knows
    if box_up; then
        ttp notify --severity normal "SPILL OFF: the proof of task #1476 failed at $1: $2. No proof file was made." > /dev/null 2>&1
        res "notified rc=$?"
        finish 1 "failed at $1: $2"
    fi
    finish 3 "the route to $A dropped at $1: $2"
}
ids() { grep -ohE 'PASSED [^[:cntrl:]]+' "$@" 2> /dev/null | sed 's/[[:space:]]*$//' | sort -u; }

[ -n "$RD" ] && [ -d "$RD" ] || finish 3 "no TTP_RUN_DIR: ttp checks has nowhere to write its log"
ids "$REF" > "$OUT/ref.ids"
[ "$(wc -l < "$OUT/ref.ids")" -ge 1000 ] || finish 3 "blx04's reference log $REF has no passed test ids"
git -C "$ROOT" cat-file -e "$HEAD^{commit}" 2> /dev/null || finish 3 "$HEAD is gone from the repository"
res "start pid=$$ ref_ids=$(wc -l < "$OUT/ref.ids")"

# A: the route and the box
until box_up; do
    [ "$(date +%s)" -lt "$END" ] || finish 3 "the route to $A did not come back within 6 h"
    sleep 60
done
res "box up"

# B: the mirror's base
n=0
until ttp occupancy "$A" --step test > /dev/null 2>&1; do
    n=$((n + 1))
    [ $n -lt 30 ] || finish 3 "ttp occupancy held $A for 30 min"
    sleep 60
done
n=0
while :; do
    "$H/bin/fasth3-checks-seed-mirror" "$A" > "$OUT/seed.out" 2>&1
    rc=$?
    [ $rc = 0 ] && break
    [ $rc = 75 ] || fail "the mirror seeding" "$(tail -n 1 "$OUT/seed.out" | cut -c1-200)"
    n=$((n + 1))
    [ $n -lt 30 ] || finish 3 "the mirror seeding found $A not free for 30 min: $(tail -n 1 "$OUT/seed.out" | cut -c1-200)"
    sleep 60
done
mirror=$(grep -oE 'MIRROR_OK [a-z]+ [^ ]+ [0-9a-f]{40}' "$OUT/seed.out" | tail -n 1)
how=$(echo "$mirror" | cut -d' ' -f2)
mdir=$(echo "$mirror" | cut -d' ' -f3)
res "seeded: $mirror"
if [ "$how" != there ] && [ -n "$mdir" ]; then
    ttp machines change add "$A" "FastH3 task #1476: ttp's check mirror $mdir got the objects of /mnt/raid/smarton/fasth3-checks/seed.git as hard links and the ref refs/heads/base/<ltx-rt tip>, so a spilled check sends only its own commits" \
        --undo "ttp lock --shared --timeout 120 $A -- ssh -o BatchMode=yes $A rm -rf $mdir" \
        --until-probe "! ttp config FastH3 delivery.checks_spill_hosts | grep -q $A" > "$OUT/ledger.out" 2>&1
    res "ledger rc=$? $(tail -n 1 "$OUT/ledger.out" | cut -c1-120)"
fi

# the switch is the coordinator's: wait until it names the box (it may have set [] while the route was down)
until switch_on; do
    [ "$(date +%s)" -lt "$END" ] || finish 3 "delivery.checks_spill_hosts did not name $A within 6 h: the mirror has its base, steps 4-5 did not run"
    sleep 60
done

# C: the harness's own probe
n=0
until ttp checks --spill-probe "$A" > "$OUT/probe.out" 2>&1; do
    n=$((n + 1))
    [ $n -lt 45 ] || fail "the spill probe" "$(tail -n 1 "$OUT/probe.out" | cut -c1-200)"
    sleep 60
done
res "probe ok after $n waits: $(tail -n 1 "$OUT/probe.out" | cut -c1-160)"

# D, E: real runs
if [ ! -d "$WT" ]; then
    git -C "$ROOT" worktree add -q --detach "$WT" "$HEAD" > "$OUT/wt.out" 2>&1 || fail "the worktree" "$(tail -n 1 "$OUT/wt.out" | cut -c1-200)"
fi
run_check() { # run_check NAME: sets R_REACHED R_WALL R_LOAD
    local name=$1 n=0 t0 pid rc line="ttp remote check: checking ${HEAD:0:12} on $A"
    R_REACHED=
    while :; do
        R_LOAD=$(cut -d' ' -f1 /proc/loadavg)
        [ "${R_LOAD%.*}" -ge 32 ] && break
        n=$((n + 1))
        [ $n -lt 120 ] || finish 3 "blx04's load stayed under 32 for 2 h: the gate parks no run ($name)"
        sleep 60
    done
    for f in checks.log checks.json; do [ -e "$RD/$f" ] && mv -f "$RD/$f" "$RD/$f.before-$name"; done
    t0=$(date +%s)
    timeout 2700 ttp checks --fresh --target origin/ltx-rt --worktree "$WT" > "$OUT/$name.out" 2>&1 &
    pid=$!
    while kill -0 "$pid" 2> /dev/null; do
        if [ -z "$R_REACHED" ] && cat "$OUT/$name.out" "$RD/checks.log" 2> /dev/null | grep -q "$line"; then
            R_REACHED=$(($(date +%s) - t0))
            res "$name reached $A after ${R_REACHED}s (load $R_LOAD at its start)"
        fi
        sleep 5
    done
    wait "$pid"
    rc=$?
    R_WALL=$(($(date +%s) - t0))
    cp -f "$RD/checks.log" "$OUT/$name.log" 2> /dev/null
    cp -f "$RD/checks.json" "$OUT/$name.json" 2> /dev/null
    if [ -z "$R_REACHED" ] && cat "$OUT/$name.out" "$OUT/$name.log" 2> /dev/null | grep -q "$line"; then R_REACHED=$R_WALL; fi
    ids "$OUT/$name.out" "$OUT/$name.log" > "$OUT/$name.ids"
    res "$name rc=$rc wall=${R_WALL}s reached=${R_REACHED:-never} ids=$(wc -l < "$OUT/$name.ids") load=$R_LOAD counts=$(grep -ohE '[0-9]+ passed(, [0-9]+ skipped)?' "$OUT/$name.log" 2> /dev/null | tr '\n' ';' | cut -c1-200)"
    [ -n "$R_REACHED" ] || fail "$name" "the run did not reach $A (rc $rc after ${R_WALL}s, load $R_LOAD)"
    [ "$R_REACHED" -le 300 ] || fail "$name" "the run reached $A only after ${R_REACHED}s, over 5 minutes"
    [ "$rc" = 0 ] || fail "$name" "ttp checks ended rc $rc on $A: $(tail -n 1 "$OUT/$name.out" | cut -c1-160)"
    cmp -s "$OUT/ref.ids" "$OUT/$name.ids" || fail "$name" "its passed test ids differ from blx04's run 5506 ($(wc -l < "$OUT/$name.ids") against $(wc -l < "$OUT/ref.ids"))"
}
run_check D
dr=$R_REACHED dw=$R_WALL dl=$R_LOAD
run_check E
er=$R_REACHED ew=$R_WALL el=$R_LOAD

# F: the proof file and the note
touch "$D/spill-proved" || finish 1 "could not write $D/spill-proved"
res "proved"
ttp note "KEYS: spill proved on $A: a real ttp checks of the Flash land head 297e7379abb5 ran there twice and passed the same $(wc -l < "$OUT/D.ids") test ids as its last blx04 pass (run 5506): ${dw} s and ${ew} s on the host against 198 s; proof file $D/spill-proved made." > /dev/null 2>&1
ttp note "CHECKS spill: $A, the three pytest checks of FastH3's ttp checks and ttp push (ltx-unit-tests, ltx-ref-tests, h3-host-tests) now run on its host CPUs (8 cores, nice 19) when blx04's load gate would park them; check 1 (push-branch-code-only, 0.1 s) stays on blx04. Proof on the Flash land head 297e7379abb5: $(wc -l < "$OUT/D.ids") passed test ids, the same ids as its last blx04 pass (run 5506, 198 s), in ${dw} s and ${ew} s on the host; the runs reached the host ${dr} s and ${er} s after their start with blx04's load at $dl and $el. A push or checks run that was already waiting at the gate does not pick the spill up by itself: end it and run it again. Undo: ttp config FastH3 delivery.checks_spill_hosts '[]'. Proof file $D/spill-proved made." > /dev/null 2>&1
res "note rc=$?"
finish 0 "proved: D ${dw}s reached ${dr}s load $dl; E ${ew}s reached ${er}s load $el"
