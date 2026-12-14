#!/bin/bash
# post-land.sh: task 1823's steps once its code commit is on origin/ltx-rt. Each step leaves a marker in $D, so a
# second run repeats nothing. Exit 0: all done; 1: the commit is not on ltx-rt yet; 2: a step failed (see $D/post.log).
set -u
ROOT=/home/smarton/fasth3/tt-metal
W=${POST_REPO:-$ROOT}
D=/home/smarton/fasth3/data/flash-4dense-guard/post
SERVE=/home/smarton/fasth3/private/serve/LTX-RT-SERVE.txt
CODE=ec4e4c36866e92cd97a4095b78a9c6636fa393a3
SUBJECT='minimax_h3 Flash: a request of 4 forwards runs every forward dense'
mkdir -p "$D"
say() { echo "$(TZ=America/Los_Angeles date '+%H:%M:%S PST') $*" | tee -a "$D/post.log"; }
git -C "$W" fetch -q origin ltx-rt || { say "fetch failed"; exit 1; }
TIP=$(git -C "$W" rev-parse origin/ltx-rt)
SHA=
if git -C "$W" merge-base --is-ancestor "$CODE" "$TIP"; then
  SHA=$CODE
else # landed as a copy on a moved tip: the same subject and the same patch
  want=$(git -C "$W" show "$CODE" | git -C "$W" patch-id --stable | cut -d' ' -f1)
  for c in $(git -C "$W" log -40 --format=%H --fixed-strings --grep="$SUBJECT" "$TIP"); do
    [ "$(git -C "$W" show "$c" | git -C "$W" patch-id --stable | cut -d' ' -f1)" = "$want" ] && { SHA=$c; break; }
  done
fi
[ -n "$SHA" ] || { echo "not on ltx-rt yet (tip ${TIP:0:12})"; exit 1; }
NOW=$(TZ=America/Los_Angeles date '+%H:%M')
[ -e "$D/SHA" ] || { echo "$SHA" > "$D/SHA"; echo "$NOW" > "$D/SEEN"; }
SEEN=$(cat "$D/SEEN")
if [ ! -e "$D/landed.done" ]; then
  ttp note "landed: $SHA flash: a 4-step job runs every forward dense" >> "$D/post.log" 2>&1 || { say "landed note failed"; exit 2; }
  touch "$D/landed.done"
fi
# The serve line moves only forward and only to the tip.
OLD=$(sed -n '1s/^serve: \([0-9a-f]\{40\}\).*/\1/p' "$SERVE")
if [ ! -e "$D/serve.done" ]; then
  if [ "$TIP" = "$SHA" ] && [ -n "$OLD" ] && git -C "$W" merge-base --is-ancestor "$OLD" "$SHA"; then
    if [ "$OLD" != "$SHA" ]; then
      tmp=$(mktemp "$SERVE.XXXXXX") || exit 2
      { echo "serve: $SHA  # moved $NOW PST 12-13: Flash 4-step dense guard"; tail -n +2 "$SERVE"; } > "$tmp" \
        && chmod --reference="$SERVE" "$tmp" && mv "$tmp" "$SERVE" || { say "serve line write failed"; exit 2; }
      ttp note "SERVE line: $OLD -> $SHA at $NOW PST" >> "$D/post.log" 2>&1
      say "serve line: $OLD -> $SHA"
    fi
    echo moved > "$D/serve.done"
  else
    say "serve line left at ${OLD:0:12}: tip ${TIP:0:12}, commit ${SHA:0:12}"
    echo "left" > "$D/serve.left"
  fi
fi
if [ -e "$D/serve.done" ]; then S="FastH3's serve line names this commit."
else S="FastH3's serve line does not name this commit yet (ltx-rt moved past it); it follows."; fi
if [ ! -e "$D/sulphur.done" ]; then
  TEXT="Request: when your proof of the split voice warm-up key runs, please send the seconds your own worker start gains with it. Our +31.6 s at a worker start is an upper bound, from a process that had run nothing else.
For your information, on ltx-rt since $SEEN PST 12-13: https://github.com/tenstorrent/tt-metal/commit/$SHA . A Flash job with MINIMAX_H3_FLASH_STEPS_JOB=4 alone now runs every forward dense, whatever sparse keys the worker or the job has. Your two keys stay harmless: H3_SOL_DENSE_JOB=1 is no longer needed, MINIMAX_H3_LOWRES_STEPS=0 works as before (low-res first steps are not touched). 6-forward jobs are unchanged. Device check (10 s 1344x768 text, seed 42, worker sparse 2-4, key 4 alone): frames and sound equal the 4-step dense record by hash, 9.74 s; the 6-forward clip equals its twin, 11.61 s. $S The tests commit 38482fb60f57 (tests only) is on ltx-rt since 19:07 PST. [Authored by AI]"
  [ "${#TEXT}" -lt 1000 ] || { say "note is ${#TEXT} characters"; exit 2; }
  ttp note --to sulphur "$TEXT" > "$D/sulphur.out" 2>&1 || { say "note to sulphur failed: $(tail -1 "$D/sulphur.out")"; exit 2; }
  cat "$D/sulphur.out" >> "$D/post.log"
  touch "$D/sulphur.done"
  ID=$(grep -aoE '\b[0-9a-f]{16}\b' "$D/sulphur.out" | head -1)
  ttp note "SENT flash 4-step dense guard: ${ID:-see $D/sulphur.out}" >> "$D/post.log" 2>&1
fi
say "POST1823 DONE sha $SHA serve $(cat "$D/serve.done" 2>/dev/null || echo left)"
