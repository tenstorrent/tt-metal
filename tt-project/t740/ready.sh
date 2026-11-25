#!/bin/bash
# t740, read-only on production. Default: the wait probe. Exit 0 once production worker logs of jobs that
# started on a tree whose checked-out head had the 8-thread cap (6d1c5938810) hold 40 warm 10Eros fl2va
# requests from 2 or more jobs, or at the deadline (09:00 PST 12-02). Exit 1: not yet.
# --settle (the wait's on_pass_cmd): write the tables to the data folder and, on a clear pass, the note to
# sulphur and the done hand-off. Anything else exits 1, so a model run judges it. Safe to run twice.
# Without the cap the slow mode comes and goes (11-23: 55 of 60 slow; 11-24: 42 of 167), hence 40 from 2 jobs.
set -u
here=$(cd "$(dirname "$0")" && pwd)
data=/home/smarton/fasth3/data/t740
pipe=models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3.py
L=/var/log/tt-device-broker
capped=() uncapped=()
shopt -s nullglob
for f in $L/2026-11-2[3-9]_*.log $L/2026-11-30_*.log $L/2026-12-0*.log; do # jobs started 11-23 UTC or later
    head -8 "$f" | grep -q '^OWNER: *ltx-host' || continue
    ws=$(head -8 "$f" | sed -n 's/^WORKSPACE: *//p')
    b=$(basename "$f")
    start=$(date -u -d "${b:0:10} ${b:11:2}:${b:13:2}:${b:15:2}" +%s) || continue
    # the tree's head when the job started: the newest reflog entry not after it
    sha=$(git -C "$ws" log -g --format='%H %gd' --date=unix HEAD 2>/dev/null |
        awk -v s="$start" '{t = $2; gsub(/[^0-9]/, "", t); if (t + 0 <= s) {print $1; exit}}')
    if [ -n "$sha" ] && git -C "$ws" grep -q 'cap_torch_threads(_CALL_TORCH_THREADS)' "$sha" -- "$pipe" 2>/dev/null; then
        capped+=("$f")
    else
        uncapped+=("$f")
    fi
done

eros_fl2va() { # the warm 10Eros fl2va requests of the given logs, one per line
    [ $# -gt 0 ] && python3 -I "$here/phases740.py" --tsv "$@" | awk -F'\t' '$3 == "h3-10eros" && $4 == "fl2va"'
}

if [ "${1:-}" != --settle ]; then
    rows=$(eros_fl2va "${capped[@]}")
    n=$(printf '%s' "$rows" | grep -c .)
    jobs=$(printf '%s' "$rows" | cut -f1 | sort -u | grep -c .)
    echo "production jobs on a capped head: ${#capped[@]}; warm 10Eros fl2va in them: $n from $jobs job(s), need 40 from 2"
    [ "$n" -ge 40 ] && [ "$jobs" -ge 2 ] && exit 0
    [ "$(date +%s)" -ge "$(date -u -d '2026-12-02 17:00:00' +%s)" ] && { echo "deadline 09:00 PST 12-02 reached"; exit 0; }
    exit 1
fi

mkdir -p "$data"
eros_fl2va "${capped[@]}" >"$data/after_capped.tsv"
eros_fl2va "${uncapped[@]}" >"$data/before_uncapped.tsv"
{
    echo "# t740 after check ($(TZ=America/Los_Angeles date '+%Y-%m-%d %H:%M %Z'), ready.sh --settle)"
    echo
    python3 -I - "$data/before_uncapped.tsv" "$data/after_capped.tsv" <<'EOF'
import statistics as st
import sys


def load(path):
    return [(f[0], float(f[5]), float(f[6])) for f in (l.rstrip("\n").split("\t") for l in open(path)) if len(f) > 6]


def stats(g):
    tp = sorted(r[1] for r in g)
    return len(tp), len({r[0] for r in g}), st.median(tp), tp[int(len(tp) * 0.9)], sum(x < 1.0 for x in tp), st.median(r[2] for r in g)


before, after = load(sys.argv[1]), load(sys.argv[2])
print("Warm 10Eros fl2va requests on sulphur's blx04 worker, all clip lengths. tokens->packed is the encoder and")
print("keyframe VAE encode stage; the slow host mode shows there. Pass bars: near 0.7 s, preamble at most 0.2 s.")
print()
print("| | requests | jobs | tokens->packed median | p90 | under 1.0 s | preamble median |")
print("|---|---|---|---|---|---|---|")
print("| no cap, 11-20 to 11-22 (243 frames) | 172 | | 2.12 s | 2.39 s | 0 | 0.40 s |")
for name, g in (("no cap, since 11-23", before), ("8-thread cap", after)):
    if g:
        print("| %s | %d | %d | %.2f s | %.2f s | %d | %.2f s |" % ((name,) + stats(g)))
    else:
        print(f"| {name} | 0 | | | | | |")
print()
if not after or not before:
    print("VERDICT: unclear (no requests on a capped head yet)" if not after else "VERDICT: unclear (no uncapped requests to compare)")
    sys.exit(0)
(n, jobs, med, p90, fast, pre), (bn, _, bmed, _, bfast, bpre) = stats(after), stats(before)
if n >= 40 and jobs >= 2 and fast >= 0.95 * n and med <= 0.90:
    print("VERDICT: pass" if pre <= 0.2 else "VERDICT: pass on tokens-to-packed; the preamble bar is not met")
else:
    print("VERDICT: unclear (a clear pass needs 40 requests from 2 jobs, 95% under 1.0 s and a median of at most 0.90 s)")
print(
    f"SUMMARY: with the cap, {fast} of {n} warm 10Eros fl2v requests ({jobs} jobs) took under 1.0 s from tokens to"
    f" packed sequence (median {med:.2f} s, p90 {p90:.2f} s). Without it, {bfast} of {bn} did since 11-23 (median"
    f" {bmed:.2f} s) and 0 of 172 on 11-20 to 11-22 (median 2.12 s). Without the cap the slow mode comes and goes, so"
    f" this is strong evidence, not proof. Preamble median: {pre:.2f} s with the cap, {bpre:.2f} s without"
    + ("." if pre <= 0.2 else "; that is above the 0.2 s bar, but on blx04 the preamble was the same in fast and slow requests.")
)
EOF
    echo
    echo "## Jobs on a capped head, every weights/task/frames row"
    echo
    [ ${#capped[@]} -gt 0 ] && python3 -I "$here/phases740.py" "${capped[@]}"
} >"$data/AFTER.md.tmp"
mv "$data/AFTER.md.tmp" "$data/AFTER.md"
sed -n '1,/^## Jobs/p' "$data/AFTER.md"
grep -q '^VERDICT: pass' "$data/AFTER.md" || exit 1
s=$(sed -n 's/^SUMMARY: //p' "$data/AFTER.md")
if [ ! -e "$data/sulphur-note.sent" ]; then
    ttp note --to sulphur "FastH3 #740 result: the 8-thread torch cap (ltx-rt 6d1c5938810) takes 10Eros fl2v out of the slow host mode on your blx04 worker: $s Nothing is needed from you. Tables: $data/AFTER.md [authored by AI]" || {
        echo "note to sulphur not sent"
        exit 1
    }
    touch "$data/sulphur-note.sent"
fi
python3 -I - "$(sed -n 's/^VERDICT: //p' "$data/AFTER.md")" "$s" "$data" >"${TTP_RESULT:?}.tmp" <<'EOF' || exit 1
import json
import sys

verdict, s, data = sys.argv[1:]
json.dump(
    {
        "status": "done",
        "outcome": "kept",
        "cells": ["prod-fl2v-after"],
        "no_push": "read-only check: notes and probe scripts only",
        "summary": f"Verdict: {verdict}. On sulphur's blx04 production worker, {s} Read-only: no device job, nothing"
        " written in sulphur's trees. Sulphur was told the before and after numbers by note.",
        "artifacts": [f"{data}/AFTER.md", f"{data}/NOTES.md", f"{data}/after_capped.tsv", f"{data}/before_uncapped.tsv"],
    },
    sys.stdout,
)
EOF
mv "$TTP_RESULT.tmp" "$TTP_RESULT"
