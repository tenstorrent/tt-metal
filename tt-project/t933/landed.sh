#!/bin/bash
# t933: after the detached push of the Sol L1 fix ended: if the fix is on origin/ltx-rt, tell the project and
# sulphur, record the obligations and write the done hand-off. Run model-free by the daemon (on_pass_cmd).
# Safe to run twice: each step that worked leaves $D/sent.<step>.
set -u
R=/home/smarton/fasth3/tt-metal
T=$R/tt-project/t933
D=/home/smarton/fasth3/data/t933/land
ttp=$R/tt-project/harness/bin/ttp
m=$(grep -o -- '--result [^ ]*' "$D/push.out" 2>/dev/null | head -1 | cut -d' ' -f2)
[ -n "$m" ] || { echo "t933 landed: no push marker in $D/push.out"; exit 1; }
if ! "$ttp" push --result "$m" --pushed; then
    echo "t933 landed: the push ended without landing"
    "$ttp" push --result "$m" 2>&1 | tail -12
    exit 4
fi
git -C "$R" fetch -q origin ltx-rt 2>/dev/null
M=models/tt_dit/parallel/manager.py
git -C "$R" grep -q get_sol_gather_semaphores origin/ltx-rt -- $M || { echo "t933 landed: the fix is not on origin/ltx-rt"; exit 5; }
sha=$(git -C "$R" log origin/ltx-rt -1 --abbrev=11 --format=%h -S"def get_sol_gather_semaphores" -- $M)
[ -n "$sha" ] || { echo "t933 landed: no commit found for the fix"; exit 5; }
[ -e "$D/landed.when" ] || TZ=America/Los_Angeles date -r "$m" +"%H:%M PST" > "$D/landed.when"
when=$(cat "$D/landed.when")
text=$(sed "s/@SHA@/$sha/g" "$T/note-landed-to-sulphur.txt")
bad=0
once() {
    local n=$1
    shift
    [ -e "$D/sent.$n" ] && return 0
    if "$@"; then : > "$D/sent.$n"; else echo "t933 landed: step $n FAILED"; bad=1; fi
}
tell_sulphur() { "$ttp" note --reply f99f8634c1917e0e "$text" || "$ttp" note --to sulphur "$text"; }
once note "$ttp" note "landed: $sha Sol L1 fix"
once sulphur tell_sulphur
once o180 "$ttp" obligation progress o180 "$sha on origin/ltx-rt at $when 11-28 (Sol L1 fix), blx04 job 046"
once o93 "$ttp" obligation progress o93 "$sha on origin/ltx-rt at $when 11-28: Sol L1 fix, 6 Sol shapes in one process (blx04 job 046)"
[ $bad = 0 ] || { echo "t933 landed: $sha is on ltx-rt ($when); do the FAILED steps by hand, then hand off done from $T/result-done.json"; exit 8; }
echo "t933 landed: $sha at $when"
[ -n "${TTP_RESULT:-}" ] || exit 0
sed -e "s/@SHA@/$sha/g" -e "s/@WHEN@/$when/g" "$T/result-done.json" > "$TTP_RESULT"
