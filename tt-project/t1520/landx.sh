#!/bin/bash
# landx.sh: lands the 4, 6 and 8 s 1344x768 commit (branch ttp/t1520-landx, worktree t1520-landx) once the 5 s one is
# on ltx-rt: rebase onto the tip, `ttp checks`, `ttp push`, the `landed:` note and the note to sulphur. Start it only
# after the rows of job j4 (ROWS.txt lines 31-39) passed lines 1-4 on three seeds for all three lengths, the sheet
# and a difference video were looked at, and sulphur-x.txt (with @SHA@) was written from those rows.
# Safe to run again: each step leaves a file and is skipped when it is there.
# Exits 0 landed and noted, 2 checks or push did not pass (x.checks, x.push), 3 the branch is not the expected one,
# 4 gave up waiting (6 h for the 5 s commit, 6 h for the push), 5 sulphur-x.txt is missing.
set -u
T=$(cd "$(dirname "$0")" && pwd)
LAND=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t1520-landx
SUBJ="ErosMax's colour trims cover the 4, 6 and 8 s 1344x768 two-pass start-picture clips"
[ -s "$T/sulphur-x.txt" ] || { echo "sulphur-x.txt missing"; exit 5; }
# The 5 s commit lands first (land5s.sh): this branch sits on it.
n=0
until [ -s "$T/5s.landed" ]; do n=$((n + 1)); [ $n -lt 720 ] || exit 4; sleep 30; done
if [ ! -s "$T/x.landed" ]; then
  cd "$LAND" || exit 3
  if [ ! -s "$T/x.marker" ]; then
    git fetch -q origin ltx-rt || exit 3
    git rebase -q origin/ltx-rt > "$T/x.rebase" 2>&1 || { git rebase --abort; echo "rebase failed: see x.rebase"; exit 3; }
    [ "$(git log --format=%s origin/ltx-rt..HEAD)" = "minimax_h3: $SUBJ" ] || { echo "branch holds more than the one commit"; exit 3; }
    ttp checks --target origin/ltx-rt > "$T/x.checks" 2>&1 || { echo "checks did not pass: see x.checks"; exit 2; }
    ttp push --detach > "$T/x.pushout" 2>&1
    grep -o '/home/smarton/fasth3/tt-metal/tt-project/state/pushes/[^ ]*\.json' "$T/x.pushout" | head -1 > "$T/x.marker"
    [ -s "$T/x.marker" ] || { echo "no push marker: see x.pushout"; exit 2; }
  fi
  M=$(cat "$T/x.marker")
  n=0
  until ttp push --result "$M" > /dev/null 2>&1; do n=$((n + 1)); [ $n -lt 720 ] || exit 4; sleep 30; done
  ttp push --result "$M" --pushed > "$T/x.push" 2>&1 || exit 2
  git -C "$LAND" fetch -q origin ltx-rt || exit 3
  sha=$(git -C "$LAND" log -1 --format=%H --fixed-strings --grep="$SUBJ" origin/ltx-rt)
  [ -n "$sha" ] || exit 3
  echo "$sha" > "$T/x.landed"
fi
sha=$(cat "$T/x.landed")
if [ ! -e "$T/x.noted" ]; then
  ttp note "landed: ${sha:0:12} (https://github.com/tenstorrent/tt-metal/commit/$sha) minimax_h3: ErosMax v1t two-pass start-picture clips at 4, 6 and 8 s 1344x768 take both colour trims (frames 0-8 held at the start picture's colour, picture gain on the whole clip); keys MINIMAX_H3_CHROMA_RAMP_TRIM=0 (both off) and MINIMAX_H3_CHROMA_PICTURE_REF=0 (picture gain off); rows /home/smarton/fasth3/private/erosmax-colour/t1520/ROWS.txt lines 31-39" > /dev/null 2>&1 && : > "$T/x.noted"
fi
if [ ! -e "$T/x.sulphur" ]; then
  ttp note --to sulphur "$(sed "s/@SHA@/$sha/" "$T/sulphur-x.txt")" > "$T/x.sulphur.out" 2>&1 && : > "$T/x.sulphur"
fi
[ -e "$T/x.noted" ] && [ -e "$T/x.sulphur" ]
