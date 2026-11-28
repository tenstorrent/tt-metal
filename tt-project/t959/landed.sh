#!/bin/bash
# t959: after the detached push of the step cache ended: if it is on origin/ltx-rt, tell the project, mark
# task 919 superseded, record o174's progress and write the done hand-off. Run model-free by the daemon
# (on_pass_cmd). Safe to run twice: each step that worked leaves $D/sent.<step>. No note goes to sulphur.
set -u
R=/home/smarton/fasth3/tt-metal
T=$R/tt-project/t959
D=/home/smarton/fasth3/data/t959/land
ttp=$R/tt-project/harness/bin/ttp
m=$(head -1 "$D/marker" 2>/dev/null)
[ -n "$m" ] || { echo "t959 landed: no push marker in $D/marker"; exit 1; }
if ! "$ttp" push --result "$m" --pushed; then
    echo "t959 landed: the push ended without landing"
    "$ttp" push --result "$m" 2>&1 | tail -12
    exit 4
fi
git -C "$R" fetch -q origin ltx-rt 2>/dev/null
F=models/tt_dit/tests/unit/test_minimax_h3_step_cache.py
git -C "$R" cat-file -e "origin/ltx-rt:$F" 2>/dev/null || { echo "t959 landed: the step cache is not on origin/ltx-rt"; exit 5; }
sha=$(git -C "$R" log origin/ltx-rt -1 --abbrev=11 --format=%h --fixed-strings \
    --grep="the Sol warm-up comment names block_stack")
[ -n "$sha" ] || { echo "t959 landed: no commit found for the step cache head"; exit 5; }
[ -e "$D/landed.when" ] || TZ=America/Los_Angeles date -r "$m" +"%H:%M PST" > "$D/landed.when"
when=$(cat "$D/landed.when")
bad=0
once() {
    local n=$1
    shift
    [ -e "$D/sent.$n" ] && return 0
    if "$@"; then : > "$D/sent.$n"; else echo "t959 landed: step $n FAILED"; bad=1; fi
}
once note "$ttp" note "landed: $sha step cache for many-step H3 (off unless MINIMAX_H3_STEP_CACHE is set) on ltx-rt"
once s919 "$ttp" task FastH3 superseded 919 "$sha"
once o174 "$ttp" obligation progress o174 "$sha on origin/ltx-rt at $when 11-28: step cache for many-step H3, off unless MINIMAX_H3_STEP_CACHE is set. blx04 jobs 053-055: 1e-12 bit-equal to unset, 30 of 49 steps reused at 0.08807 (25.3 s a clip), 36 of 49 at 0.13306 (18.3 s), unset 60.4 s. Tasks 927, 932 and 940 rebase onto it."
[ $bad = 0 ] || { echo "t959 landed: $sha is on ltx-rt ($when); do the FAILED steps by hand, then hand off done from $T/result-done.json"; exit 8; }
echo "t959 landed: $sha at $when"
[ -n "${TTP_RESULT:-}" ] || exit 0
sed -e "s/@SHA@/$sha/g" -e "s/@WHEN@/$when/g" "$T/result-done.json" > "$TTP_RESULT"
