#!/bin/bash
# seed-stage.sh <alias> (task 1799): stages FastH3's checks runtime on a spill host with the project's own tool,
# bin/fasth3-checks-stage (the box fetches the packages itself, only what differs crosses the shared ssh route),
# then gives the box its check mirror under /mnt/raid/smarton. It replaces copy-stage.sh, whose 1.5 GB copy from
# yyz2-c31u02 crossed that route at about 200 KiB/s. Each try starts only while the pre-hook's --box guard passes
# (no FastH3 device job holds or waits on the box's lock) and `ttp occupancy` shows no stream; the stage's batches
# take the box's shared lock, so they wait behind any device job. The box's ledger entry is made before the first
# write. PROVE=1: one small spilled `ttp checks` run on the box at the end (log <key>.t1799-prove.log).
# Exit 0 SEED_STAGE_OK, 75 the box stayed busy (a rerun resumes), 1 failed with the reason in the log.
set -u
A=${1:?usage: seed-stage.sh <alias>}
K=${A#yyz2-}
ROOT=/home/smarton/fasth3/tt-metal
H=$ROOT/tt-project/harness
S=$ROOT/tt-project/state/fasth3-checks-stage
T=/mnt/raid/smarton/fasth3-checks
export PATH="$H/bin:$PATH"
say() { echo "seed-stage $A $(TZ=America/Los_Angeles date +%H:%M:%S) PST: $*"; }
guard() {
    "$H/bin/fasth3-checks-spill-pre" --box "$A" 2>&1 | tail -n 1 | cut -c1-220
    [ "${PIPESTATUS[0]}" = 0 ] || return 1
    ttp occupancy "$A" --step test > /dev/null 2>&1 || { echo "the box is held (ttp occupancy)"; return 1; }
}
on() { ttp lock --shared --timeout 120 "$A" -- timeout "$1" "$H/bin/ssh" -o BatchMode=yes -o ConnectTimeout=15 "$A" "$2" < /dev/null; }
cd "$ROOT" || exit 1
mkdir -p "$S"
key=$(PYTHONDONTWRITEBYTECODE=1 python3 -c 'import sys; sys.path.insert(0, sys.argv[1]); from ttp import remotecheck; print(remotecheck.mirror_key(sys.argv[2], sys.argv[3]))' "$H/runtime" "$ROOT" origin/ltx-rt) || key=
case $key in '' | *[!0-9a-f]*) say "no mirror key"; exit 1 ;; esac

# 1. the stage, one box at a time on this host (the stage tool reads python_env through fasth3-cpu)
n=0
fails=0
while :; do
    n=$((n + 1))
    [ "$n" -gt "${TRIES:-240}" ] && { say "the box stayed busy"; exit 75; }
    out=$(guard) || { say "not now (try $n): $out"; sleep 30; continue; }
    if [ ! -s "$S/$K.t1799-ledger" ]; then
        ttp machines change add "$A" "FastH3 task 1799: checks stage under $T (made by bin/fasth3-checks-stage, about 4 GB) and the check mirror's base under $T/check-mirrors (ttp accepts only a path ending check-mirrors/<key>.git; link ~/.tt-project/check-mirrors/$key.git), so FastH3's CPU-only checks spill here" \
            --undo "ssh $A 'rm -rf $T; rm -f /home/smarton/.tt-project/check-mirrors/$key.git'; rm -f $S/$K.json $S/$K.mirror $S/$K.t1799-done" \
            --expires 2026-12-20T23:59 > "$S/$K.t1799-ledger.tmp" 2>&1 || { say "ledger entry failed: $(tail -n 1 "$S/$K.t1799-ledger.tmp" | cut -c1-200)"; exit 1; }
        mv "$S/$K.t1799-ledger.tmp" "$S/$K.t1799-ledger"
        say "ledger: $(head -c 120 "$S/$K.t1799-ledger")"
    fi
    flock /tmp/fasth3-t1799-stage.lock "$H/bin/fasth3-checks-stage" "$A" > "$S/$K.t1799-stage.log" 2>&1 < /dev/null
    rc=$?
    say "fasth3-checks-stage rc $rc: $(tail -n 1 "$S/$K.t1799-stage.log" | cut -c1-200)"
    [ "$rc" = 0 ] && grep -q STAGE_OK "$S/$K.t1799-stage.log" && break
    [ "$rc" = 75 ] || fails=$((fails + 1))
    [ "$fails" -ge 12 ] && { say "the stage failed $fails times"; exit 1; }
    sleep 60
done

# 2. the check mirror's base, kept under /mnt/raid/smarton (a link in ttp's mirror folder)
out=$(guard) || { say "busy before the mirror: $out"; exit 75; }
out=$(on 60 "m=\$HOME/.tt-project/check-mirrors/$key.git; [ -e \"\$m\" ] || { mkdir -p \$HOME/.tt-project/check-mirrors $T/check-mirrors/$key.git && ln -s $T/check-mirrors/$key.git \"\$m\"; }; ls -ld \"\$m\" | cut -c1-200" 2>&1 | tail -n 1)
say "mirror folder: $out"
out=$("$H/bin/fasth3-checks-seed-mirror" "$A" 2>&1 | tail -n 2)
case $out in *MIRROR_OK*) say "$(printf '%s' "$out" | tail -n 1 | cut -c1-240)" ;; *) say "the mirror base failed: $out"; exit 1 ;; esac

# 3. what the pre-hook says now, and the size
say "hook (run mode): $("$H/bin/fasth3-checks-spill-pre" "$A" 2>&1 | tail -n 1 | cut -c1-220)"
say "size and free: $(on 60 "du -sh $T | cut -f1; df -BG --output=avail /mnt/raid | tail -n 1" 2>&1 | tail -n 2 | tr '\n' ' ')"
date > "$S/$K.t1799-done"
echo "SEED_STAGE_OK $A"

# 4. one small spilled checks run on the box
if [ "${PROVE:-0}" = 1 ]; then
    W=$ROOT/tt-project/worktrees/t1799-prove
    [ -d "$W" ] || nice -n 19 git -C "$ROOT" worktree add -q --detach "$W" origin/ltx-rt > "$S/$K.t1799-prove.log" 2>&1
    (cd "$W" && ttp checks --target origin/ltx-rt --host "$A" --no-device -- pytest -q models/tt_dit/tests/unit/test_h3_clip_measures.py) >> "$S/$K.t1799-prove.log" 2>&1 < /dev/null
    say "PROVE rc $?: $(tail -n 3 "$S/$K.t1799-prove.log" | cut -c1-200 | tr '\n' '|')"
fi
exit 0
