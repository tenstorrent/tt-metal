#!/bin/bash
# land1552.sh: lands the two as-is commits of task 1552 (square 768x768 at 4, 8, 10 and 15 s; 15 s 1344x768) from
# branch ttp/t1552-erosmax-colour-land: rebase onto the ltx-rt tip, `ttp checks`, `ttp push`, the `landed:` notes,
# one note to sulphur per commit (sulphur-sq.txt, sulphur-15.txt with @SHA@) and the landing lines of the page.
# Safe to run again: each step leaves a file and is skipped when it is there.
# Exits 0 landed and noted, 2 checks or push did not pass (land.checks, land.push), 3 the branch or the fetch is
# not as expected, 4 gave up waiting for the push (6 h), 5 a note text is missing.
set -u
T=$(cd "$(dirname "$0")" && pwd)
LAND=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t1552-land
PAGE=/home/smarton/fasth3/private/erosmax-colour/t1552
SQ="ErosMax's colour trims cover the 4, 8, 10 and 15 s 768x768 two-pass start-picture clips"
L15="ErosMax's colour trims cover the 15 s 1344x768 two-pass start-picture clip"
URL=https://github.com/tenstorrent/tt-metal/commit
[ -s "$T/sulphur-sq.txt" ] && [ -s "$T/sulphur-15.txt" ] && [ -s "$T/landing-lines.txt" ] || { echo "note text missing"; exit 5; }
if [ ! -s "$T/land.shas" ]; then
  cd "$LAND" || exit 3
  if [ ! -s "$T/land.marker" ]; then
    git fetch -q origin ltx-rt || exit 3
    git rebase -q origin/ltx-rt > "$T/land.rebase" 2>&1 || { git rebase --abort; echo "rebase failed: see land.rebase"; exit 3; }
    [ "$(git log --reverse --format=%s origin/ltx-rt..HEAD | tr '\n' '|')" = "minimax_h3: $SQ|minimax_h3: $L15|" ] ||
      { echo "branch is not the two commits"; exit 3; }
    # The pairs of job 290 were rendered on tree 73465035f199: the trims' files must be the same on this head.
    git diff --quiet 73465035f199 HEAD -- models/tt_dit/pipelines/minimax_h3 ||
      { echo "minimax_h3 pipeline files differ from the rendered tree"; exit 3; }
    git rev-parse HEAD > "$T/land.head"
    ttp checks --target origin/ltx-rt > "$T/land.checks" 2>&1 || { echo "checks did not pass: see land.checks"; exit 2; }
    ttp push --detach > "$T/land.pushout" 2>&1
    grep -o '/home/smarton/fasth3/tt-metal/tt-project/state/pushes/[^ ]*\.json' "$T/land.pushout" | head -1 > "$T/land.marker"
    [ -s "$T/land.marker" ] || { echo "no push marker: see land.pushout"; exit 2; }
  fi
  M=$(cat "$T/land.marker")
  n=0
  until ttp push --result "$M" > /dev/null 2>&1; do n=$((n + 1)); [ $n -lt 720 ] || exit 4; sleep 30; done
  ttp push --result "$M" --pushed > "$T/land.push" 2>&1 || exit 2
  git fetch -q origin ltx-rt || exit 3
  a=$(git log -1 --format=%H --fixed-strings --grep="$SQ" origin/ltx-rt)
  b=$(git log -1 --format=%H --fixed-strings --grep="$L15" origin/ltx-rt)
  [ -n "$a" ] && [ -n "$b" ] || exit 3
  echo "$a $b" > "$T/land.shas"
fi
read -r a b < "$T/land.shas"
if [ ! -e "$T/land.noted-sq" ]; then
  ttp note "landed: $a ($URL/$a) minimax_h3: ErosMax v1t two-pass start-picture clips at 4, 8, 10 and 15 s 768x768 take the colour trims as they are (still blocks at frames 0, 8, 24 nearer the start picture on all twelve pairs, luma byte-equal); off switch MINIMAX_H3_CHROMA_RAMP_TRIM=0" > "$T/land.noted-sq.out" 2>&1 && : > "$T/land.noted-sq"
fi
if [ ! -e "$T/land.noted-15" ]; then
  ttp note "landed: $b ($URL/$b) minimax_h3: ErosMax v1t two-pass start-picture clips at 15 s 1344x768 take the colour trims as they are (nearer the start picture at frames 0, 8, 24, 120 and last on three seeds, luma byte-equal; seed 44's last frame 1.081 misses the band); off switch MINIMAX_H3_CHROMA_RAMP_TRIM=0" > "$T/land.noted-15.out" 2>&1 && : > "$T/land.noted-15"
fi
if [ ! -e "$T/land.sulphur-sq" ]; then
  ttp note --to sulphur "$(sed "s/@SHA@/$a/" "$T/sulphur-sq.txt")" > "$T/land.sulphur-sq.out" 2>&1 && : > "$T/land.sulphur-sq"
fi
if [ ! -e "$T/land.sulphur-15" ]; then
  ttp note --to sulphur "$(sed "s/@SHA@/$b/" "$T/sulphur-15.txt")" > "$T/land.sulphur-15.out" 2>&1 && : > "$T/land.sulphur-15"
fi
if grep -q '^LANDING-LINES$' "$PAGE/README.md"; then
  sed -e "s/@SQ@/$a/g" -e "s/@L15@/$b/g" "$T/landing-lines.txt" > "$T/land.lines"
  sed -e "/^LANDING-LINES\$/{r $T/land.lines" -e "d}" "$PAGE/README.md" > "$PAGE/README.md.new" && mv "$PAGE/README.md.new" "$PAGE/README.md"
fi
[ -e "$T/land.noted-sq" ] && [ -e "$T/land.noted-15" ] && [ -e "$T/land.sulphur-sq" ] && [ -e "$T/land.sulphur-15" ] &&
  : > "$T/land1552.done"
