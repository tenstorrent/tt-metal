#!/bin/bash
# t1561: the landing after chain1561, with no model run (pattern: tt-project/t999/land999.sh).
# Usage: land1561.sh <tested sha> <chain rc file>
# Waits for the chain's end. Lands only when HEADCHECK.txt says LAND CHECK PASS, the land worktree is clean at the
# tested sha and origin/ltx-rt is still the commit that head was built on. Then: the landed note, the note to sulphur,
# the supersede of task 1540, the o569 receipt, one line in LTX-RT-SERVE.txt and final.json (the hand-off).
# Exit 0: landed and posted, final.json written. 3: nothing pushed (the check failed, or the worktree or ltx-rt is not
# what was tested). 4: the push ended without landing. 5: landed, the commit not found. 6: landed, a note failed.
set -u
S=$1; RC=$2; S12=${S:0:12}
P=/home/smarton/fasth3/tt-metal/tt-project; T=$P/harness/bin/ttp
W=$P/worktrees/t1561-land; EV=/home/smarton/fasth3/data/t1561; H=$EV/HEADCHECK.txt
BASE=ba296b215de653fbed0076d0a75e3e1915e176db
SUBJ="ring joint SDPA takes extra worker cores"
SERVE=/home/smarton/fasth3/private/serve/LTX-RT-SERVE.txt
NUM="Flash 15 s first + last steady calls 27.70-27.81 s with it, 28.54-28.57 s without; the author's table says 27.77 s"
fail() { echo "$2"; $T progress report failure --key t1561-land "$2" || true; exit "$1"; }

n=0
while [ ! -s "$RC" ] && ! grep -q '^CHAIN1561 DONE' $H 2>/dev/null; do
  n=$((n + 1)); [ $n -le 900 ] || fail 3 "chain1561 did not end in 15 h"; sleep 60
done
sleep 5
grep -q '^CHAIN1561 DONE' $H 2>/dev/null || fail 3 "chain1561 ended (rc=$(cat "$RC" 2>/dev/null)) without its head check file"
hc=$(grep -E '^(HEADCHECK|op test:|LAND CHECK)' $H | cut -c1-240 | tr '\n' ';' | sed 's/;$//; s/;/; /g')
grep -q '^LAND CHECK PASS' $H || fail 3 "the head check on $S12 did not pass, nothing is landed: $hc"
$T progress report result --key t1561-headcheck "head check on $S12 passed: $hc" || true

cd $W || fail 3 "no land worktree $W"
[ "$(git rev-parse HEAD)" = "$S" ] && [ -z "$(git status --porcelain)" ] || fail 3 "the land worktree is not clean at $S12"
tip=$(git ls-remote origin refs/heads/ltx-rt | cut -f1)
[ "$tip" = "$BASE" ] || fail 3 "ltx-rt moved from ${BASE:0:12} to ${tip:0:12}: rebase the one commit and judge whether the head check must run again"

out=$($T push --detach 2>&1); rc=$?; echo "$out" | tail -8
marker=$(echo "$out" | sed -n 's/^marker: *//p' | head -1)
[ -n "$marker" ] || fail 4 "ttp push gave no marker (rc=$rc)"
echo "$marker" > $EV/land1561.marker
while :; do $T push --result "$marker" --pushed; r=$?; [ $r = 1 ] || break; sleep 20; done
[ $r = 0 ] || { $T push --result "$marker" 2>&1 | tail -12; fail 4 "the push of $S12 ended without landing (rc=$r)"; }

git fetch -q origin ltx-rt || true
sha=$(python3 -I -c "import json, sys; print(json.load(open(sys.argv[1])).get('sha') or '')" "$marker" 2>/dev/null)
if [ -z "$sha" ] || ! git merge-base --is-ancestor "$sha" origin/ltx-rt 2>/dev/null; then
  sha=$(git log origin/ltx-rt -40 --format='%H %s' | grep -F "$SUBJ" | head -1 | cut -d' ' -f1)
fi
[ -n "$sha" ] || fail 5 "the push of $S12 says landed, but the commit was not found on ltx-rt"
url=https://github.com/tenstorrent/tt-metal/commit/$sha
now=$(TZ=America/Toronto date '+%H:%M EST %m-%d')
reb=; [ "$sha" = "$S" ] || reb=" The push landed it as a new commit; the device checks ran on $S12."
echo "$sha" > $EV/land1561.sha

$T note "landed: $sha ($url) the ring joint SDPA takes two extra worker cores at Flash's 15 s first + last rung (112 instead of 110, Q 256 / K 512); key MINIMAX_H3_FLOOR_RUNG_SDPA_EXTRA_CORES, off value 0; $NUM" || echo "landed note failed"

msg="Request: count ltx-rt commit $sha ($url) as validated for serving (o635). It is on by default and makes Flash's 15 s first + last clip about 0.8 s a call faster: $NUM. Off key: MINIMAX_H3_FLOOR_RUNG_SDPA_EXTRA_CORES=0. It changes only the dense ring SDPA at rung 14208 (Flash 15 s first + last): 112 worker cores instead of 110, Q 256 / K 512.$reb Checks on blx04 on head $S12: $hc. The byte checks: Flash 10 s first + last and HyperFlow 8-step (rendered with H3_VAE_DECODER_MM_FIDELITY=off) against the base's clips, Flash 15 s first + last against this cut's measured clip. VBench 3-seed means with / without: subject 0.97345 / 0.97353, background 0.98206 / 0.98243, imaging 0.78708 / 0.78712, motion smoothness 0.99529 / 0.99519, dynamic degree equal. Flicker row (static_leaves): 0.15500 with, 0.14833 without. FastH3 task #1561."
[ ${#msg} -lt 3800 ] || msg="${msg:0:3800} ..."
sn=sent
$T note --to sulphur "$msg [Authored by AI]" || sn=failed
echo "note to sulphur: $sn"

$T task FastH3 superseded 1540 "$sha" && echo "task 1540 superseded" || echo "supersede of task 1540 failed"
ev="landed $sha on ltx-rt ($url): $NUM; head check on $S12: $hc"
$T obligation receipt o569 "$ev" || $T obligation progress o569 "$ev" || echo "o569 not filed"
$T progress report result --key t1561-land "landed $sha at $now" || true
if [ -w "$SERVE" ] && ! grep -q "$sha" "$SERVE"; then
  [ -z "$(tail -c1 "$SERVE")" ] || echo >> "$SERVE"
  echo "validated on top of next: $sha  # Flash 15 s first + last extra SDPA cores (27.70-27.81 s a call against 28.54-28.57 s); off key MINIMAX_H3_FLOOR_RUNG_SDPA_EXTRA_CORES=0; FastH3 task 1561; set $(TZ=America/Los_Angeles date '+%F %H:%M PST')" >> "$SERVE"
fi
[ $sn = sent ] || fail 6 "landed $sha, but the note to sulphur was not sent"

python3 -I - "$sha" "$S" "$hc" "$now" "$reb" > $EV/final.json.tmp <<'E' && mv $EV/final.json.tmp $EV/final.json && echo "final hand-off written"
import json, sys
sha, tested, hc, now, reb = sys.argv[1:6]
url = "https://github.com/tenstorrent/tt-metal/commit/" + sha
vb = ("subject 0.97345/0.97353, background 0.98206/0.98243, imaging 0.78708/0.78712, "
      "motion smoothness 0.99529/0.99519")
op = next((p for p in hc.split("; ") if p.startswith("op test:")), "op test: see HEADCHECK.txt")
ex = next((p for p in hc.split("; ") if p.startswith("HEADCHECK")), "see HEADCHECK.txt")
d = {
 "status": "done",
 "outcome": "landed",
 "summary": f"Landed on ltx-rt at {now}: {url} (commit {sha}), by ttp push from the land branch.{reb} The ring joint SDPA takes "
   "two extra worker cores at Flash's 15 s first + last rung (112 instead of 110, Q 256 / K 512), key "
   "MINIMAX_H3_FLOOR_RUNG_SDPA_EXTRA_CORES, off value 0. Flash 15 s first + last steady calls 27.70-27.81 s with it, "
   f"28.54-28.57 s without; the author's table says 27.77 s. Checks on blx04 on head {tested[:12]}: {hc}. VBench 3-seed "
   f"means with/without: {vb}. The landed note, the note to sulphur (validated for serving, o635), the supersede of task "
   "#1540, the o569 receipt and a line in LTX-RT-SERVE.txt were made by tt-project/t1561/land1561.sh. No gap-table row: "
   "that table counts seconds on the 10 s clip, which this cut does not touch.",
 "message": f"Landed on ltx-rt at {now}: {url}\n\n"
   "Flash 15 s first + last now matches the author's time: steady calls 27.70-27.81 s with the cut, 28.54-28.57 s "
   "without. The author's table says 27.77 s.\n\n"
   "- What it is: two extra worker cores for the attention at that clip's size (112 instead of 110). On by default; "
   "off key MINIMAX_H3_FLOOR_RUNG_SDPA_EXTRA_CORES=0.\n"
   f"- Checks on blx04 on the landed code: {hc}. Flash 10 s first + last and HyperFlow 8-step keep the base's bytes.\n"
   f"- VBench, 3-seed means with/without: {vb}. The three small misses are inside the seed spread.\n"
   "- Flicker (static leaves): 0.15500 with, 0.14833 without.\n"
   "- Flash 10 s first + last is not touched by this cut: 15.43 s against the author's 15.22 s, 0.21 s left.\n"
   "- sulphur has the commit as validated for serving.",
 "cells": {"op-test": "passed: " + op, "vbench-rows": "holds: " + vb + " (tt-project/t1561/vb-rows.txt)",
           "exact-head": "passed on " + tested[:12] + ": " + ex, "landing": "landed " + sha + " " + url,
           "note-sulphur": "sent"},
 "no_push": "the code reached ltx-rt through this task's own ttp push from the land branch: " + sha,
 "artifacts": [url, "/home/smarton/fasth3/data/t1561/HEADCHECK.txt",
               "/home/smarton/fasth3/tt-metal/tt-project/worktrees/t1561/tt-project/t1561/vb-rows.txt",
               "/home/smarton/fasth3/tt-metal/tt-project/worktrees/t1561/NOTES.md"],
 "metrics": {"landed_sha": sha, "tested_head": tested, "flash_15s_first_last_steady_call_s_on": "27.70-27.81",
             "flash_15s_first_last_steady_call_s_off": "28.54-28.57", "author_table_15s_s": 27.77,
             "flash_10s_first_last_warm_call_s": 15.433, "author_table_10s_s": 15.22},
 "tried": [{"title": "two extra worker cores for the dense ring SDPA at rung 14208 (112 at Q 256)", "outcome": "kept",
            "result": "27.70-27.81 s a call against 28.54-28.57 s; the author's table 27.77 s"}],
 "self_check": "The landing ran from land1561.sh without a model run: it required LAND CHECK PASS in HEADCHECK.txt, the "
   "land worktree clean at the tested head and ltx-rt unchanged before ttp push, and read the landed commit back from "
   "origin/ltx-rt. Not checked by a model: the wording of the notes it posted, and LTX-RT-SERVE.txt beyond its one added line.",
 "context_gaps": ["fasth3-gap-row has no row for a Flash 15 s cut (its table counts seconds on the 10 s clip); none was recorded."],
 "followups": [],
}
print(json.dumps(d, indent=1))
E
