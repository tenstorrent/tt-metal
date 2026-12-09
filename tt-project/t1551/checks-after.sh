#!/bin/bash
# t1551: after the checks stage on yyz2-c31u02 (detached job stage-checks1551) ends: seed the check mirror, record
# it in the box's ledger, run the full overflow pre-check. Markers in $D: CHECKS_READY or CHECKS_FAILED; log checks.log.
R=/home/smarton/fasth3/tt-metal; H=$R/tt-project/harness; D=/home/smarton/fasth3/data/t1551; A=yyz2-c31u02
S=$R/tt-project/state/runs/5888/stage-checks1551
say() { echo "$(TZ=America/Toronto date '+%H:%M EST %m-%d') $*" >> "$D/checks.log"; }
fail() { say "FAILED: $*"; touch "$D/CHECKS_FAILED"; exit 1; }
cd "$R" || exit 1
n=0
while [ ! -e "$S.rc" ]; do
    sleep 30; n=$((n + 1))
    [ "$n" -gt 200 ] && fail "the stage did not end in 100 min"
done
say "stage ended: rc $(head -c 40 "$S.rc" | tr '\n' ' '), $(grep -E '^STAGE_' "$S.log" | tail -n 1 | cut -c1-200)"
grep -q '^STAGE_OK ' "$S.log" || fail "no STAGE_OK in $S.log: $(tail -n 2 "$S.log" | tr '\n' ' ' | cut -c1-300)"
t=0
while :; do
    t=$((t + 1))
    out=$("$H/bin/fasth3-checks-seed-mirror" "$A" 2>&1); rc=$?
    say "seed-mirror try $t rc $rc: $(printf '%s\n' "$out" | tail -n 1 | cut -c1-260)"
    [ "$rc" -eq 0 ] && break
    { [ "$rc" -eq 75 ] && [ "$t" -lt 6 ]; } || fail "the mirror seed did not pass"
    sleep 120
done
m=$(printf '%s\n' "$out" | sed -n 's/^.*MIRROR_OK [^ ]* \([^ ]*\) [0-9a-f]* .*$/\1/p' | tail -n 1)
case $m in
    /*/check-mirrors/*.git)
        ttp machines change add "$A" "FastH3 check mirror $m (bare git, the base of FastH3's spilled ttp checks runs); task 1551" \
            --undo "ssh $A 'rm -rf $m'" --expires 2026-12-15 >> "$D/checks.log" 2>&1 || fail "the ledger entry for $m was not written" ;;
    *) fail "no mirror path in the seed's answer: add its ledger entry by hand" ;;
esac
"$H/bin/fasth3-checks-spill-pre" "$A" > "$D/pre.out" 2>&1; rc=$?
say "full pre-check rc $rc: $(tail -n 1 "$D/pre.out" | cut -c1-260)"
[ "$rc" -eq 0 ] || fail "the pre-check refuses $A"
touch "$D/CHECKS_READY"
say "CHECKS_READY: a spilled FastH3 checks run may go to $A"
