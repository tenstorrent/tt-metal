#!/bin/bash
# t1007: once the default-path chain (god1007.sh, chain name <name>) has ended 0 and its clip on <sha> ran the Sol
# schedule with H3_SOL_ATTN unset, land the task worktree's head (the one code commit: Mystic 0.25 start-frame jobs
# at 4 steps run Sol by default up to 15 s on a t2va pipeline) on ltx-rt, and the minute it is there (user msg #1423)
# post the landing, the reply to sulphur and the o93 and o225 records. land1007e.sh for the start-frame cell: the
# clip is read from the tested sha, the worktree and the review verdict are checked against the landing head (the
# two are the same commit unless the head was rebased over another cell's ltx-rt commit: carry rule, coordinator
# 14:55 PST 11-29).
#   land1007e.sh <full sha the chain tested> <task run dir> <chain name> <full sha of the landing head>
# Run detached from the task run (the review lane's verdict of that head is in that run's folder):
#   ttp detach land1007e --idle-ok "waits on the blx04 chain, then the push queue and its checks" -- bash land1007e.sh <sha> <run dir> <chain> <head>
# Exit 0: landed and posted, land1007e.sha written. 3: the default-path clip is missing or did not run Sol, or the
# worktree is not the tested head (nothing pushed). 4: the push ended without landing. 6: ltx-rt has a new commit in
# the H3 pipeline folder or the two test files (nothing pushed: rebase, host tests, checks and the lane again).
# 5: the 1344x768 VBench means are not within 0.01 of dense, or a row is missing (nothing pushed: a look decides).
set -o pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; W=$P/worktrees/t1007; T=$P/harness/bin/ttp
D=$P/t1007; R=/home/smarton/fasth3/data/t1007; SHA=${1:?full sha}; RUN=${2:?run dir}; N=${3:?chain name}; HEAD=${4:?landing head}; S12=${SHA:0:12}; H12=${HEAD:0:12}
CELL=t2va-mystic025-i2v-15s-4-portrait
SUBJ='Mystic 0.25 start-frame jobs at 4 steps run Sol-Attn by default up to 15 s on a t2va pipeline'
fail() { echo "$2"; echo "$1 $2" > $D/land1007e.fail; $T progress report failure --key t1007-landi4 "$2" || true; exit "$1"; }
rm -f $D/land1007e.fail
until [ -e "$D/chain1007$N.done" ] || [ -s "$RUN/chain1007$N.rc" ]; do sleep 30; done
n=0; until [ -s "$RUN/chain1007$N.rc" ] || [ $n -ge 6 ]; do n=$((n + 1)); sleep 10; done
cat "$D/chain1007$N.results" 2> /dev/null
[ "$(cat "$D/chain1007$N.done" 2> /dev/null)" = 0 ] || fail 3 "chain1007$N (default-path clip of $S12) did not end 0: nothing pushed"
row=$(python3 -I - "$R/out025-$S12/$CELL/results.jsonl" << 'PY'
import json, sys
ok = []
for line in open(sys.argv[1]):
    r = json.loads(line)
    if r.get("arm") != "default" or "H3_SOL_ATTN" in (r.get("env") or {}):
        continue
    if int(r.get("frames", 0)) == 362 and str(r.get("sol", "")).startswith("SolSchedule(tau=1.13, dense_steps=3") \
            and int(r.get("sparse_forwards", 0)) == 1 and r.get("sol_flags") == "ddds":
        ok.append(r)
if not ok:
    sys.exit(1)
r = ([x for x in ok if x.get("kind") != "warm"] or ok)[-1]
print(f"job {r.get('job')}, {r.get('kind')} clip, {float(r['wall_s']):.2f} s")
PY
) || fail 3 "no clip of arm default on $S12 ran the Sol schedule (362 frames, 3 dense steps, 1 sparse forward) with H3_SOL_ATTN unset: nothing pushed"
echo "default-path clip: $row"
# The landscape VBench rows (post/qi4l, written by fastq1007.sh) gate the landing: the three means within 0.01 of dense.
until [ -s "$R/post/qi4l.fast.done" ]; do sleep 60; done
VB=$(python3 -I - $R/post/vb << 'PY'
import glob, json, sys
rows = {}
for f in glob.glob(sys.argv[1] + "/qi4l.*.fast.log"):
    for line in open(f, errors="replace"):
        if line.startswith("VB "):
            r = json.loads(line[3:])
            rows[r["tag"].split(".")[-1]] = r
dims = ("subject_consistency", "background_consistency", "imaging_quality")
need = [f"{a}_s{s}" for a in ("dense", "sol") for s in (0, 1, 2)]
miss = [t for t in need if t not in rows or any(d not in rows[t] for d in dims)]
if miss:
    print("no VBench row for " + ", ".join(miss))
    sys.exit(2)
m = {a: [sum(rows[f"{a}_s{s}"][d] for s in (0, 1, 2)) / 3 for d in dims] for a in ("dense", "sol")}
print("landscape means " + ", ".join(f"{x:.3f} -> {y:.3f}" for x, y in zip(m["dense"], m["sol"])))
sys.exit(0 if min(y - x for x, y in zip(m["dense"], m["sol"])) >= -0.01 else 1)
PY
) || fail 5 "the 1344x768 VBench rows do not clear the landing (subject, background, imaging, dense -> Sol: $VB): nothing pushed, a look at post/qi4l.vb.txt decides"
echo "VBench: $VB"
cd $W || exit 3
[ -z "$(git status --porcelain)" ] && [ "$(git rev-parse HEAD)" = "$HEAD" ] ||
  fail 3 "the worktree is not clean at the landing head $H12: $(git log -1 --format='%h %s')"
git fetch -q origin ltx-rt
moved=$(git diff --name-only HEAD~1 origin/ltx-rt -- models/tt_dit/pipelines/minimax_h3 \
  models/tt_dit/tests/models/minimax_h3/test_sol_schedule_minimax_h3.py \
  models/tt_dit/tests/models/minimax_h3/test_policy_minimax_h3.py | head -3 | paste -sd' ')
[ -z "$moved" ] || fail 6 "ltx-rt changed $moved since the tested base: nothing pushed, the head needs its rebase, host tests, checks and review lane again"
python3 -I -c "import json, sys; d = json.load(open(sys.argv[1])); sys.exit(0 if d.get('verdict') == 'pass' and d.get('head_sha') == sys.argv[2] else 1)" \
  "$RUN/ponytail.json" "$HEAD" || fail 3 "the review lane's verdict in $RUN/ponytail.json is not a pass of $H12: nothing pushed"
out=$($T push --detach 2>&1); rc=$?; echo "$out"
marker=$(echo "$out" | sed -n 's/^marker: *//p' | head -1)
[ -n "$marker" ] || fail 4 "ttp push gave no marker (rc=$rc)"
echo "$marker" > $D/land1007e.marker
while :; do $T push --result "$marker" --pushed; r=$?; [ $r = 1 ] || break; sleep 20; done
[ $r = 0 ] || { $T push --result "$marker" 2>&1 | tail -12; fail 4 "the push of $H12 ended without landing (rc=$r)"; }
git fetch -q origin ltx-rt
sha=$(python3 -I -c "import json, sys; print(json.load(open(sys.argv[1])).get('sha') or '')" "$marker" 2> /dev/null)
{ [ -n "$sha" ] && git merge-base --is-ancestor "$sha" origin/ltx-rt 2> /dev/null; } ||
  sha=$(git log origin/ltx-rt -40 --format='%H %s' | grep -F "$SUBJ" | head -1 | cut -d' ' -f1)
[ -n "$sha" ] || fail 4 "pushed, but no commit with this subject on origin/ltx-rt"
s=${sha:0:12}; now=$(TZ=America/Los_Angeles date '+%H:%M PST %m-%d')
echo "$sha $now" > $D/land1007e.sha; : > $D/land1007e.posted
nums='15 s, one start frame, 3 seeds, dense -> Sol: portrait 768x1344 17.61 -> 16.40 s, landscape 1344x768 16.30 -> 15.27 s'
CHK="on $S12, the landing head as tested"; [ "$SHA" = "$HEAD" ] || CHK="on $S12, this commit before its rebase onto the ltx-rt tip"
VBT="VBench subject, background and imaging stay level with dense in both orientations (portrait means 0.885 -> 0.884, 0.908 -> 0.909, 0.713 -> 0.713; $VB)."
$T note "landed: $s Mystic 0.25 start-frame jobs at 4 steps run Sol by default up to 15 s on a t2va pipeline (task 1007, off switch H3_SOL_ATTN=0); $nums; default-path check with H3_SOL_ATTN unset $CHK: $row, Sol schedule, 1 sparse forward" &&
  echo "landed note posted" >> $D/land1007e.posted
text="From ltx-rt $s (landed $now) a t2va worker on the 0.25 Mystic file (v1tm025) can leave H3_SOL_ATTN unset for start-frame jobs at 4 steps up to 15 s too: the tree turns Sol on by itself for that kind, with the settings you serve (tau 1.13, 3 dense steps). This covers jobs with one start frame on a t2va pipeline. Text jobs at 4 steps are covered since 0d808657ad15, reference jobs at 4 and 8 steps since 85abbe68477 and f3310443cce. Not covered, keep your switch there: text and start-frame jobs at 8 steps, last-frame jobs (a last frame alone or first and last), text and start-frame jobs on a reference (ref2va) pipeline past 10 s, the steps a low-res first stage leaves, and the 0.75 file. Measured on blx04, $nums. $VBT Background-stability ratio Sol over dense: portrait 1.14 and 1.14 (the second seed has no textured static background to measure), landscape 1.16, 1.10, 1.09; the 1.16 seed is over the sheet's 1.15 line and passed on a look at its crop frames, where the background moves as in dense. Audio after your export: level on 3 of 3 seeds in both, no clipping. Side-by-side frames look the same. Default-path check with H3_SOL_ATTN unset $CHK: $row, Sol schedule with 1 sparse forward. Off switch: H3_SOL_ATTN=0. Sheet: /home/smarton/fasth3/private/sol-mystic-15s-sheet/ [Authored by AI]"
[ ${#text} -lt 3900 ] && $T note --reply 77fab95792b0a9ad "$text" && echo "reply to sulphur sent (${#text} characters)" >> $D/land1007e.posted
ev="$s on origin/ltx-rt at $now (task 1007): Mystic 0.25 start-frame jobs at 4 steps run Sol by default up to 15 s on a t2va pipeline; $nums; VBench $VB, background ratios 1.14/-/1.14 and 1.16/1.10/1.09; default-path check $CHK: $row. Open: the 8-step text and start-frame rows"
for o in o93 o225; do
  { $T obligation progress $o "$ev" || $T obligation progress --task 1007 $o "$ev"; } && echo "$o progress recorded" >> $D/land1007e.posted
done
$T progress report result --key t1007-landi4 "landed $s at $now" || true
echo "landed $sha at $now"; cat $D/land1007e.posted
