#!/bin/bash
# post-land.sh: task 1823's steps once its code commit is on origin/ltx-rt: the landed note, the serve line (only if
# the commit is the tip), the note to sulphur with the commit, the SENT note. Each step leaves a marker in $D, so a
# second run repeats nothing. Exit 0: all done; 1: the commit is not on ltx-rt yet; 2: a step failed ($D/post.log).
set -u
ROOT=/home/smarton/fasth3/tt-metal
W=${POST_REPO:-$ROOT}
D=/home/smarton/fasth3/data/flash-4dense-guard/post
SERVE=/home/smarton/fasth3/private/serve/LTX-RT-SERVE.txt
CODES="7927a5153b704d5713465170faedf4ea2d70e2d9 ec4e4c36866e92cd97a4095b78a9c6636fa393a3"  # the code commit on tip 232250cdd29c, and before the rebase
SUBJECT='minimax_h3 Flash: a request of 4 forwards runs every forward dense'
mkdir -p "$D"
exec 9> "$D/lock"; flock -n 9 || { echo "another post-land.sh runs"; exit 1; }
say() { echo "$(TZ=America/Los_Angeles date '+%H:%M:%S PST') $*" | tee -a "$D/post.log"; }
git -C "$W" fetch -q origin ltx-rt || { say "fetch failed"; exit 1; }
TIP=$(git -C "$W" rev-parse origin/ltx-rt)
SHA=
for c in $CODES; do
  git -C "$W" merge-base --is-ancestor "$c" "$TIP" 2>/dev/null && { SHA=$c; break; }
done
if [ -z "$SHA" ]; then # landed as a copy on a moved tip: the same subject and the same patch
  want=$(git -C "$W" show "${CODES%% *}" | git -C "$W" patch-id --stable | cut -d' ' -f1)
  for c in $(git -C "$W" log -60 --format=%H --fixed-strings --grep="$SUBJECT" "$TIP"); do
    [ "$(git -C "$W" show "$c" | git -C "$W" patch-id --stable | cut -d' ' -f1)" = "$want" ] && { SHA=$c; break; }
  done
fi
[ -n "$SHA" ] || { echo "not on ltx-rt yet (tip ${TIP:0:12})"; exit 1; }
[ "${1:-}" = "--probe" ] && { echo "on ltx-rt as ${SHA:0:12} (tip ${TIP:0:12})"; exit 0; }
NOW=$(TZ=America/Los_Angeles date '+%H:%M'); DAY=$(TZ=America/Los_Angeles date '+%m-%d')
[ -e "$D/SHA" ] || { echo "$SHA" > "$D/SHA"; echo "$NOW PST $DAY" > "$D/SEEN"; }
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
      { echo "serve: $SHA  # moved $NOW PST $DAY: Flash 4-step dense guard"; tail -n +2 "$SERVE"; } > "$tmp" \
        && chmod --reference="$SERVE" "$tmp" && mv "$tmp" "$SERVE" || { say "serve line write failed"; exit 2; }
      ttp note "SERVE line: $OLD -> $SHA at $NOW PST" >> "$D/post.log" 2>&1
      say "serve line: $OLD -> $SHA"
    fi
    echo moved > "$D/serve.done"
  else
    say "serve line left at ${OLD:0:12}: tip ${TIP:0:12}, commit ${SHA:0:12}"
    echo left > "$D/serve.left"
  fi
fi
if [ -e "$D/serve.done" ]; then S="FastH3's serve line names this commit."
else S="FastH3's serve line does not name it yet (ltx-rt moved past it)."; fi
if [ ! -e "$D/sulphur.done" ]; then
  if [ -e "$D/note1.done" ]; then
    HEAD="For your information, the commit promised in note $(cat "$D/note1.done"):"; TAIL=
  else
    HEAD="Request: when your proof of the split voice warm-up key runs, please send the seconds your own worker start gains with it (our +31.6 s is an upper bound, from a process that had run nothing else). For your information:"
    TAIL=" The tests commit 38482fb60f57 (tests only) is on ltx-rt since 19:07 PST 12-13."
  fi
  TEXT="$HEAD the Flash 4-step dense guard is on ltx-rt since $SEEN: https://github.com/tenstorrent/tt-metal/commit/$SHA . A Flash job with MINIMAX_H3_FLASH_STEPS_JOB=4 alone now runs every forward dense, whatever sparse keys the worker or the job has. Your two keys stay harmless: H3_SOL_DENSE_JOB=1 is no longer needed, MINIMAX_H3_LOWRES_STEPS=0 works as before. 6-forward jobs are unchanged. Device check (10 s 1344x768 text, key 4 alone, worker sparse 2-4): frames and sound equal the 4-step dense record by hash, 9.74 s; the 6-forward clip equals its twin, 11.61 s. $S$TAIL [Authored by AI]"
  [ "${#TEXT}" -lt 1000 ] || { say "note is ${#TEXT} characters"; exit 2; }
  ttp note --to sulphur "$TEXT" > "$D/sulphur.out" 2>&1 || { say "note to sulphur failed: $(tail -1 "$D/sulphur.out")"; exit 2; }
  cat "$D/sulphur.out" >> "$D/post.log"
  touch "$D/sulphur.done"
  ID=$(grep -aoE '\b[0-9a-f]{16}\b' "$D/sulphur.out" | head -1)
  ttp note "SENT flash 4-step dense guard: ${ID:-see $D/sulphur.out}" >> "$D/post.log" 2>&1
fi
say "POST1823 DONE sha $SHA serve $(cat "$D/serve.done" 2>/dev/null || echo left)"
