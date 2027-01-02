#!/bin/bash
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
# run_test.sh <Suite.Test> [more tests] : run tests on Quasar ttsim: one process per test, a
# fresh kernel cache and working folder each time (device-code edits take effect), and a time limit.
# Prints one verdict line per test with its log. Exit code 0 when every test passes or skips.
# Each test runs from its own test program, and a test the loop reruns with another setting
# (fast dispatch, the watcher, ATT) runs with that setting, as in the loop. A test added since the
# loop listed the programs runs from the program that lists it now, with no other setting.
set -u
if [ -z "${QUASAR_LOOP_ENV:-}" ] || [ ! -f "$QUASAR_LOOP_ENV" ]; then
  echo "run_test.sh: QUASAR_LOOP_ENV is not set; it is set inside a loop attempt" >&2
  exit 2
fi
. "$QUASAR_LOOP_ENV"
[ $# -gt 0 ] || { echo "usage: run_test.sh <Suite.Test> [more tests]" >&2; exit 2; }
out="${QUASAR_LOOP_ATTEMPT_DIR:-/tmp}/test_runs"
mkdir -p "$out"
status=0
for t in "$@"; do
  # the test's line in the loop's test map: name, program, rerun name, variables it unsets, settings ("-": none)
  line=$(awk -F'\t' -v t="$t" '$1 == t { print; exit }' "$QUASAR_LOOP_TEST_MAP")
  if [ -z "$line" ]; then  # not in the map, so added since: the program that lists this exact name now
    while IFS= read -r b; do
      if (cd "$out" && timeout -k 10 120 "$b" --gtest_list_tests --gtest_filter="$t" 2>/dev/null) |
        awk '/^[^ ]/ { s = ($1 ~ /^[A-Za-z0-9_\/]+\.$/) ? $1 : "" } /^  / && s != "" { print s $1 }' | grep -qxF -- "$t"; then
        line="$t"$'\t'"$b"$'\t-\t-\t-'
        break
      fi
    done < <(cut -f2 "$QUASAR_LOOP_TEST_MAP" | sort -u)
  fi
  if [ -z "$line" ]; then
    echo "UNKNOWN $t  (no program of the loop lists this test; give the full Suite.Test name)"
    status=1
    continue
  fi
  IFS=$'\t' read -r _ bin label unset_vars set_vars <<< "$line"
  mode=() note=""
  if [ "$label" != "-" ]; then
    note=" ($label)"
    if [ "$unset_vars" != "-" ]; then
      for v in $unset_vars; do mode+=(-u "$v"); done
    fi
    if [ "$set_vars" != "-" ]; then
      read -r -a extra <<< "$set_vars"
      mode+=("${extra[@]}")
    fi
    mode=(env ${mode[@]+"${mode[@]}"})
  fi
  stem="$out/$(printf '%s' "$t" | tr -c 'A-Za-z0-9_.-' '_')_$(date +%H%M%S)"
  work=$(mktemp -d "$stem.XXXXXX.files")  # its own, even for the same test twice in one second
  log="${work%.files}.log"
  cache=$(mktemp -d "$out/cache.XXXXXX")
  # the test's own working folder: the files it writes (watcher, DPRINT) land there
  (cd "$work" && TT_METAL_CACHE="$cache" TT_METAL_LOGS_PATH="$work" timeout --foreground -k 30 \
    "$QUASAR_LOOP_TEST_TIMEOUT" ${mode[@]+"${mode[@]}"} "$bin" --gtest_filter="$t") > "$log" 2>&1
  rc=$?
  rm -rf "$cache"
  rmdir "$work" 2>/dev/null && files="" || files="  files: $work"
  if grep -qF "[       OK ] $t (" "$log"; then
    [ $rc -eq 0 ] && v=PASS || v="CRASH-AFTER-PASS(rc=$rc)"
  elif grep -qF "[  SKIPPED ] $t" "$log"; then
    # a suite whose set-up threw is reported as skipped: that is a failure
    grep -qE 'thrown in SetUpTestSuite\(\)|: SetUpTestSuite or TearDownTestSuite' "$log" && v=FAIL || v=SKIP
  elif grep -qF "[  FAILED  ] $t" "$log"; then v=FAIL
  elif [ $rc -eq 124 ] || [ $rc -eq 137 ]; then v=TIMEOUT
  else v="CRASH(rc=$rc)"
  fi
  case $v in PASS|SKIP) ;; *) status=1 ;; esac
  echo "$v $t$note  log: $log$files"
done
exit $status
