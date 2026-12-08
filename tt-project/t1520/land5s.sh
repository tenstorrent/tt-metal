#!/bin/bash
# land5s.sh: lands the 5 s 1344x768 commit once its `ttp checks` passed (rc file of the detached checks), then sends
# the `landed:` note and the note to sulphur. Safe to run again: each step leaves a file and is skipped when it is there.
# Exits 0 landed and noted, 2 checks or push did not pass (5s.push has the push's words), 3 the head or commit is not
# the expected one, 4 gave up waiting.
set -u
T=$(cd "$(dirname "$0")" && pwd)
LAND=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t1520-land
RC=/home/smarton/fasth3/tt-metal/tt-project/state/runs/5806/checks5s.rc
HEAD5=0ec2c4ce7830
if [ ! -s "$T/5s.landed" ]; then
  n=0
  until [ -s "$RC" ]; do n=$((n + 1)); [ $n -lt 720 ] || exit 4; sleep 30; done
  [ "$(tr -d '[:space:]' < "$RC")" = 0 ] || { echo "checks rc $(cat "$RC")"; exit 2; }
  cd "$LAND" || exit 3
  case "$(git rev-parse HEAD)" in $HEAD5*) ;; *) echo "land head is not $HEAD5"; exit 3 ;; esac
  if [ ! -s "$T/5s.marker" ]; then
    ttp push --detach > "$T/5s.pushout" 2>&1
    grep -o '/home/smarton/fasth3/tt-metal/tt-project/state/pushes/[^ ]*\.json' "$T/5s.pushout" | head -1 > "$T/5s.marker"
    [ -s "$T/5s.marker" ] || { echo "no push marker: see 5s.pushout"; exit 2; }
  fi
  M=$(cat "$T/5s.marker")
  n=0
  until ttp push --result "$M" > /dev/null 2>&1; do n=$((n + 1)); [ $n -lt 720 ] || exit 4; sleep 30; done
  ttp push --result "$M" --pushed > "$T/5s.push" 2>&1 || exit 2
  git -C "$LAND" fetch -q origin ltx-rt || exit 3
  sha=$(git -C "$LAND" log -1 --format=%H --fixed-strings --grep="ErosMax's colour trims cover the 5 s 1344x768 two-pass start-picture clip" origin/ltx-rt)
  [ -n "$sha" ] || exit 3
  echo "$sha" > "$T/5s.landed"
fi
sha=$(cat "$T/5s.landed")
if [ ! -e "$T/5s.noted" ]; then
  ttp note "landed: ${sha:0:12} (https://github.com/tenstorrent/tt-metal/commit/$sha) minimax_h3: ErosMax v1t two-pass start-picture clips at 5 s 1344x768 take both colour trims (frames 0-8 held at the start picture's colour, luma untouched); keys MINIMAX_H3_CHROMA_RAMP_TRIM=0 (both off) and MINIMAX_H3_CHROMA_PICTURE_REF=0 (picture gain off); rows /home/smarton/fasth3/private/erosmax-colour/t1520/ROWS.txt lines 1-3" && : > "$T/5s.noted"
fi
if [ ! -e "$T/5s.sulphur" ]; then
  ttp note --to sulphur "$(sed "s/@SHA@/$sha/" "$T/sulphur-5s.txt")" > "$T/5s.sulphur.out" 2>&1 && : > "$T/5s.sulphur"
fi
[ -e "$T/5s.noted" ] && [ -e "$T/5s.sulphur" ]
