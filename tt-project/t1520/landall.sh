#!/bin/bash
# landall.sh: lands the 5 s 1344x768 commit (worktree t1520-land), then the 4, 6 and 8 s one (worktree t1520-landx),
# each with its own `ttp push`, its `landed:` note and its note to sulphur. Takes the place of land5s.sh and landx.sh.
# A push starts only once the spill host yyz2-d26u02 answers and its pre-run hook passes (or blx04's own load is far
# under its limit), and one that then waits over 3 min at blx04's load gate is stopped with `ttp push --stop` and
# waits for the gate again (the task's push rule; the load limit itself is never touched).
# Safe to run again: each step leaves a file and is skipped when it is there.
# Exits 0 both landed and noted, 2 a push did not pass (<prefix>.push has its words), 3 a branch is not the expected
# one, 4 gave up waiting (8 h), 5 a note text is missing.
set -u
T=$(cd "$(dirname "$0")" && pwd)
ROOT=/home/smarton/fasth3/tt-metal
PRE=$ROOT/tt-project/harness/bin/fasth3-checks-spill-pre
DEADLINE=$(($(date +%s) + 8 * 3600))
[ -s "$T/sulphur-5s.txt" ] && [ -s "$T/sulphur-x.txt" ] || { echo "a sulphur note text is missing"; exit 5; }
say() { echo "$(TZ=America/Toronto date '+%H:%M:%S %Z') $*"; }

gate() {
  while :; do
    if timeout 14 ssh -o BatchMode=yes -o ConnectTimeout=8 yyz2-d26u02 true 2> /dev/null && "$PRE" yyz2-d26u02 > /dev/null 2>&1; then
      CHOST="--host yyz2-d26u02"; say "gate: the spill host answers"; return 0
    fi
    read -r l1 l5 _ < /proc/loadavg
    if awk -v a="$l1" -v b="$l5" 'BEGIN { exit !(a < 20 && b < 24) }'; then CHOST=""; say "gate: blx04 load $l1 $l5"; return 0; fi
    [ "$(date +%s)" -lt "$DEADLINE" ] || return 4
    sleep 90
  done
}

# land WORKTREE PREFIX SUBJECT: leaves the landed sha in PREFIX.landed
land() {
  local W=$1 P=$2 S=$3 M L sha t0 rc pushed=
  [ -s "$T/$P.landed" ] && return 0
  cd "$W" || return 3
  while :; do
    git fetch -q origin ltx-rt || return 3
    sha=$(git log -1 --format=%H --fixed-strings --grep="$S" origin/ltx-rt)
    [ -n "$sha" ] && break
    [ -z "$pushed" ] || { say "$P: the push says pushed, but the commit is not on origin/ltx-rt"; return 3; }
    if [ ! -s "$T/$P.marker" ]; then
      gate || return 4
      git fetch -q origin ltx-rt || return 3
      git rebase -q origin/ltx-rt > "$T/$P.rebase" 2>&1 || { git rebase --abort; say "$P: rebase failed, see $P.rebase"; return 3; }
      [ "$(git log --format=%s origin/ltx-rt..HEAD)" = "minimax_h3: $S" ] || { say "$P: the branch does not hold exactly the one commit"; return 3; }
      # `ttp push` lands only a head that `ttp checks` passed on, and the rebase makes a new head
      # a waiting checks run does not pick the spill host by itself (run 5862 sat at blx04's load gate): name it
      say "$P: ttp checks ${CHOST:-here} on $(git rev-parse --short=12 HEAD)"
      timeout 2700 ttp checks $CHOST --target origin/ltx-rt > "$T/$P.checks" 2>&1; rc=$?
      [ $rc != 124 ] || { say "$P: ttp checks ran out of its 45 min, back to the gate"; sleep 120; continue; }
      [ $rc = 0 ] || { say "$P: ttp checks did not pass (rc $rc), see $P.checks"; return 2; }
      ttp push --detach > "$T/$P.pushout" 2>&1
      grep -o "$ROOT/tt-project/state/pushes/[^ ]*\.json" "$T/$P.pushout" | head -1 > "$T/$P.marker"
      [ -s "$T/$P.marker" ] || { say "$P: no push marker, see $P.pushout"; return 2; }
      say "$P: push started, $(cat "$T/$P.marker")"
    fi
    M=$(cat "$T/$P.marker"); L=${M%.json}.log; t0=
    until ttp push --result "$M" > /dev/null 2>&1; do
      [ "$(date +%s)" -lt "$DEADLINE" ] || return 4
      sleep 30
      if tail -n 2 "$L" 2> /dev/null | grep -q "waiting to start: the host's load\|no spill host could take the checks"; then
        [ -n "$t0" ] || t0=$(date +%s)
        if [ $(($(date +%s) - t0)) -ge 200 ]; then
          ttp push --stop "$M" --why "task 1520: over 3 min at blx04's load gate with no spill host; starts again once yyz2-d26u02 answers" >> "$T/$P.stops" 2>&1
          rc=$?
          if [ $rc = 0 ]; then say "$P: push stopped at the load gate, back to the gate"; mv "$T/$P.marker" "$T/$P.marker.stopped"; sleep 300; continue 2; fi
          t0=
        fi
      else
        t0=
      fi
    done
    ttp push --result "$M" --pushed > "$T/$P.push" 2>&1 || { say "$P: the push did not land, see $P.push"; return 2; }
    pushed=1
  done
  echo "$sha" > "$T/$P.landed"
  say "$P: landed $sha"
}

notes() { # PREFIX "what landed" "rows lines"
  local P=$1 sha
  sha=$(cat "$T/$P.landed")
  if [ ! -e "$T/$P.noted" ]; then
    ttp note "landed: ${sha:0:12} (https://github.com/tenstorrent/tt-metal/commit/$sha) minimax_h3: ErosMax v1t two-pass start-picture clips at $2 1344x768 take both colour trims (frames 0-8 held at the start picture's colour, picture gain on the whole clip, luma untouched); keys MINIMAX_H3_CHROMA_RAMP_TRIM=0 (both off) and MINIMAX_H3_CHROMA_PICTURE_REF=0 (picture gain off); rows /home/smarton/fasth3/private/erosmax-colour/t1520/ROWS.txt lines $3" > /dev/null 2>&1 && : > "$T/$P.noted"
  fi
  if [ ! -e "$T/$P.sulphur" ]; then
    ttp note --to sulphur "$(sed "s/@SHA@/$sha/" "$T/sulphur-$P.txt")" > "$T/$P.sulphur.out" 2>&1 && : > "$T/$P.sulphur"
  fi
  [ -e "$T/$P.noted" ] && [ -e "$T/$P.sulphur" ]
}

land $ROOT/tt-project/worktrees/t1520-land 5s "ErosMax's colour trims cover the 5 s 1344x768 two-pass start-picture clip" || exit $?
notes 5s "5 s" "1-3"; n5=$?
land $ROOT/tt-project/worktrees/t1520-landx x "ErosMax's colour trims cover the 4, 6 and 8 s 1344x768 two-pass start-picture clips" || exit $?
notes x "4, 6 and 8 s" "31-39"; nx=$?
[ $n5 = 0 ] && [ $nx = 0 ]
