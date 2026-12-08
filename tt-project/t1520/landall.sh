#!/bin/bash
# landall.sh: lands the 5 s 1344x768 commit (worktree t1520-land), then the 4, 6 and 8 s one (worktree t1520-landx),
# each with its own `ttp push`, its `landed:` note and its note to sulphur. Takes the place of land5s.sh and landx.sh.
# `ttp checks` runs on each rebased land head first (`ttp push` lands only a head they passed on). With spill host
# yyz2-d26u02 banned by the account, checks and pushes park at blx04's load gate and keep their place; one parked
# there is started again only when the spill host can take it (the task's push rule; the load limit is never touched).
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

SPILL=yyz2-d26u02
# The spill host can take a checks run: it answers, its pre-run hook passes and the account's
# checks.no_spill_hosts does not name it (it did from about 18:00 EST on 12-08: then checks run only on blx04,
# parked at its load gate with their place kept until the load is under the guard).
spill_ok() {
  local st
  timeout 14 ssh -o BatchMode=yes -o ConnectTimeout=8 $SPILL true 2> /dev/null || return 1
  "$PRE" $SPILL > /dev/null 2>&1 || return 1
  st=$(timeout 60 ttp checks --slot-status 2> /dev/null)
  echo "$st" | grep -q 'check runs per host' || return 1
  ! echo "$st" | grep 'checks.no_spill_hosts' | grep -q "$SPILL"
}

# run_checks PREFIX: `ttp checks` on the land head; 0 passed, 4 out of time, else its exit code. A run parked at
# blx04's load gate keeps its place; it is started again (at most 3 times) only when the spill host can take it.
run_checks() {
  local P=$1 pid rc n=0
  while :; do
    ttp checks --target origin/ltx-rt > "$T/$P.checks" 2>&1 &
    pid=$!
    say "$P: ttp checks (pid $pid) on $(git rev-parse --short=12 HEAD)"
    while kill -0 $pid 2> /dev/null; do
      sleep 60
      if [ "$(date +%s)" -ge "$DEADLINE" ]; then kill $pid; wait $pid; return 4; fi
      if [ $n -lt 3 ] && tail -n 1 "$T/$P.checks" | grep -q "waiting outside the queue\|checks.load_guard" && spill_ok; then
        n=$((n + 1)); say "$P: the spill host can take the checks: starting the parked run again ($n)"
        kill $pid; wait $pid; continue 2
      fi
    done
    wait $pid; return $?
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
      git fetch -q origin ltx-rt || return 3
      git rebase -q origin/ltx-rt > "$T/$P.rebase" 2>&1 || { git rebase --abort; say "$P: rebase failed, see $P.rebase"; return 3; }
      [ "$(git log --format=%s origin/ltx-rt..HEAD)" = "minimax_h3: $S" ] || { say "$P: the branch does not hold exactly the one commit"; return 3; }
      # `ttp push` lands only a head that `ttp checks` passed on, and the rebase makes a new head
      run_checks "$P"; rc=$?
      [ $rc != 4 ] || { say "$P: out of time waiting for ttp checks"; return 4; }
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
        if [ $(($(date +%s) - t0)) -ge 200 ] && spill_ok; then
          ttp push --stop "$M" --why "task 1520: over 3 min at blx04's load gate while spill host yyz2-d26u02 can take the checks; starts again there" >> "$T/$P.stops" 2>&1
          rc=$?
          if [ $rc = 0 ]; then say "$P: push stopped at the load gate, back to the gate"; mv "$T/$P.marker" "$T/$P.marker.stopped"; sleep 30; continue 2; fi
          t0=$(date +%s)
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
  ttp progress report result --key "t1520-land-$P" "landed $sha on ltx-rt" > /dev/null 2>&1 || true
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
