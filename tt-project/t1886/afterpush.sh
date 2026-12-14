#!/bin/bash
# t1886 after the push: the landed note, line 1 of the serve file, the note to sulphur.
# Run inside a worker run of task 1886 (it calls `ttp note`). Each step runs once (stamps in $S).
set -u
ROOT=/home/smarton/fasth3/tt-metal
W=$ROOT/tt-project/worktrees/t1886
M=$ROOT/tt-project/state/pushes/t1886-20261214-141719-1193097.json
F=/home/smarton/fasth3/private/serve/LTX-RT-SERVE.txt
S=/home/smarton/fasth3/data/t1886/afterpush
SUBJECT='minimax_h3: Flash encodes a reference voice at its own length'
mkdir -p "$S"
"$ROOT/tt-project/harness/bin/ttp" push --result "$M" > "$S/result.txt" 2>&1
rc=$?
tail -1 "$S/result.txt" | cut -c1-300
[ $rc -eq 0 ] || { echo "afterpush: the push has not landed (rc $rc)"; exit 1; }
git -C "$W" fetch -q origin ltx-rt || { echo "afterpush: fetch failed"; exit 1; }
SHA=$(git -C "$W" log origin/ltx-rt -n 40 --format='%H %s' | grep -F "$SUBJECT" | head -1 | cut -d' ' -f1)
[ ${#SHA} -eq 40 ] || { echo "afterpush: no commit '$SUBJECT' on origin/ltx-rt"; exit 1; }
echo "afterpush: landed $SHA"
NOW=$(TZ=America/Los_Angeles date +"%H:%M PST %m-%d")
if [ ! -e "$S/landed.done" ]; then
    ttp note "landed: $SHA minimax_h3: Flash encodes a reference voice at its own length (hop-aligned, no zero pad to 15.1 s before the encoder); one fixed device shape with the pad rows masked; LightX2V, ErosMax and HyperFlow unchanged; no key changes" && : > "$S/landed.done"
fi
if [ ! -e "$S/serve.done" ]; then
    CUR=$(head -1 "$F" | sed -n 's/^serve: \([0-9a-f]\{40\}\).*/\1/p')
    if [ ${#CUR} -ne 40 ]; then
        echo "afterpush: line 1 of $F has no sha: left as it is"
    elif [ "$CUR" = "$SHA" ] || git -C "$W" merge-base --is-ancestor "$SHA" "$CUR" 2> /dev/null; then
        echo "afterpush: line 1 is already at or past $SHA"; : > "$S/serve.done"
    elif git -C "$W" merge-base --is-ancestor "$CUR" "$SHA"; then
        {
            echo "serve: $SHA  # moved $NOW: Flash encodes a reference voice at its own length (hop-aligned, no zero pad to 15.1 s before the encoder; one fixed device shape, pad rows masked); only Flash reference-voice clips change, no key changes (device check t1886 on yyz2-d30u08: seconds, padded length 79872 and traces unchanged; encoder output bit-equal with the voice split on and off; a new voice with the split off costs about 0.06 s more on its first clip)"
            tail -n +2 "$F"
        } > "$F.t1886.tmp" && mv "$F.t1886.tmp" "$F" && : > "$S/serve.done" && echo "afterpush: line 1 moved from $CUR"
    else
        echo "afterpush: line 1 ($CUR) is not an ancestor of $SHA: left as it is"
    fi
fi
if [ ! -e "$S/sulphur.done" ]; then
    ttp note --to sulphur "Please take ltx-rt $SHA at your next deploy: no key changes, nothing to warm again. What changes for reference-voice jobs: only on Flash the reference voice is now encoded at its own length (padded to a whole 800-sample hop), as the authors do, and no longer zero-padded to 15.1 s before the encoder; that pad changed the voice's last 15 latent rows. LightX2V, ErosMax and HyperFlow are unchanged. Unchanged on Flash: the encoder keeps its one fixed device shape (the pad rows are zeroed inside), so padded length (79872 in my cells), traces (1 at the first clip, 0 after) and seconds stay: a 10 s 6-forward clip with a kept voice 15.84-15.89 s before and after, with a new voice 15.95-16.02 s both ways. With the voice encoder's chip split off (MINIMAX_H3_AUDIO_T_SHARD=0) the encoder output is bit-equal to split on and a new voice costs about 0.06 s more on its first clip (encode 0.74 s against 0.68 s). Rows, before / after from the same noise, seeds 42-44, yyz2-d30u08 broker: speaker likeness with a voice alone 0.562 -> 0.578 (mean of 3), still under the 0.68 line; with first + last + voice it stays near zero on both sides (0.03 -> 0.05): Flash does not match the voice there, before or after; sound level, clipping, noise floor and speech share no worse; both pictures hold, no darkening. The voice encoder hang on yyz2-d35u02 (order 5857) is task 1891's; my jobs ran clean with the split on and off. [Authored by AI]" && : > "$S/sulphur.done"
fi
ls "$S"
