#!/bin/bash
# finish778.sh <run>: model-free end of task #778 once its exabox run ended (the on_pass_cmd of the task's wait).
# Reads the run's logs from exabox, checks them strictly (RUN_RC=0, pytest "1 passed", two timed gens with sane
# numbers, the clip's md5, none of the run's jobs left in squeue), fills tt-project/exabox/EXABOX.md (results row,
# hand-over state, the recipe's status at the top), commits, says so in a `ttp note` and leaves the done hand-off
# in tt-project/t778/result-clip.json. Its last step is `repair778.sh submit` (the repair attempt on
# bh-glx-110-a06u08, coordinator update 00:38 PST 11-27): repair778.sh finish then writes the hand-off to
# $TTP_RESULT with the repair result added. On anything else it exits 1 and prints what a worker needs to judge
# (run.rc, the driver log's tail, the last job log's first error line and last 20 lines). Safe to run twice.
set -o pipefail
ROOT=/home/smarton/fasth3/tt-metal; X=$ROOT/tt-project/exabox; T=$ROOT/tt-project/t778; RUN=${1:?run name}
H=exabox-login; F=/data/smarton/fasth3; D=/home/smarton/fasth3/data/exabox/$RUN; TTP=$ROOT/tt-project/harness/bin/ttp
# every ssh and rsync below goes over FastH3's one shared connection (user msg #1120, #818): rc 255 while it is down, never a retry loop
RES=$T/result-clip.json; CONN=$ROOT/tt-project/harness/bin/fasth3-exabox-conn; SSH="$CONN ssh"
pst() { TZ=America/Los_Angeles date ${1:+-d "$1"} '+%H:%M %Z %m-%d'; }
locked() { local rc; timeout "$1" "${@:2}"; rc=$?; [ $rc = 75 ] || return $rc; sleep 10; timeout "$1" "${@:2}"; }
fail() {
  echo "[finish778] NOT DONE: $*"; echo "--- run.rc: $(cat $D/run.rc 2>/dev/null)"; echo "--- run.log tail:"; tail -12 $D/run.log 2>/dev/null | cut -c1-300
  local l; l=$(ls $D/h3-*.log 2>/dev/null | sort -V | tail -1); [ -n "$l" ] || l=$(ls $D/build-*.log $D/slurm-*.out 2>/dev/null | tail -1)
  if [ -n "$l" ]; then echo "--- $l first error line:"; grep -m1 -nE 'error|Error|FAILED|Traceback|refus' "$l" | cut -c1-300
    echo "--- $l last 20 lines:"; tail -20 "$l" | cut -c1-300; fi
  exit 1
}
mkdir -p $D
out=$(timeout 40 $X/submit.sh status $RUN 2>&1); rc=$?; [ $rc = 0 ] || { echo "$out" | tail -3; echo "[finish778] run not ended (status rc=$rc)"; exit 1; }
# the small files first (the alias is slow): logs and results, not the clips
timeout 120 rsync -a --max-size=40m --exclude '*.bundle' --exclude home --exclude tmp --exclude mp4 --exclude masks \
  -e "ssh $($CONN opts)" $H:$F/runs/$RUN/ $D/ || { echo "[finish778] could not read the run folder from exabox"; exit 1; }
grep -q '^RUN_RC=0 ' $D/run.rc 2>/dev/null || fail "the run did not pass"
LOG=; for l in $(ls $D/h3-*.log 2>/dev/null | sort -rV); do grep -qE '^=+ 1 passed' $l && ! grep -qE '^=+ .*(failed|error|skipped)' $l && { LOG=$l; break; }; done
[ -n "$LOG" ] || fail "no h3 job log with '1 passed'"
JOB=$(basename $LOG .log); JOB=${JOB#h3-}; NJOBS=$(ls $D/h3-*.log | wc -l)
NODE=$(grep -hoE "start node=[^ ]+ job=$JOB" $D/slurm-*.out 2>/dev/null | head -1 | sed 's/start node=//; s/ job=.*//')
[ -n "$NODE" ] || NODE=$(sed -n '1s/.* host=\([^ ]*\) .*/\1/p' $LOG)
[ -n "$NODE" ] || fail "no node name for job $JOB"
ROWS=$(python3 - $LOG <<'EOF'
import re, sys
ms = vae = None; rows = []
for line in open(sys.argv[1], errors="replace"):
    m = re.search(r"denoise breakdown:.*\((\d+) ms/step\)", line)
    if m: ms = int(m.group(1)); vae = None
    m = re.search(r"VAE decode profile: ([\d.]+) s", line)
    if m: vae = float(m.group(1))
    m = re.search(r"t764 gen wall arm=dense rep=(\d+) ([\d.]+) s", line)
    if m and ms is not None: rows.append((int(m.group(1)), ms, float(m.group(2)), vae)); ms = None
ok = len(rows) >= 2 and all(300 <= r[1] <= 4000 and 3 <= r[2] <= 60 for r in rows)
print("OK" if ok else "BAD", " ".join(f"{r[1]}:{r[2]:.2f}:{r[3] if r[3] is not None else 'na'}" for r in rows))
EOF
)
case $ROWS in OK\ *) ;; *) fail "timed gens missing or out of range in $LOG: $ROWS";; esac
set -- ${ROWS#OK }; MS1=${1%%:*}; W1=$(cut -d: -f2 <<<"$1"); V1=$(cut -d: -f3 <<<"$1"); MS2=${2%%:*}; W2=$(cut -d: -f2 <<<"$2")
MD5=$(grep -oE '^[0-9a-f]{32}  mp4/dense_f158_s0\.mp4' $LOG | tail -1 | cut -d' ' -f1); [ -n "$MD5" ] || fail "no md5 of mp4/dense_f158_s0.mp4 in $LOG"
BMD5=a38d0b828c08289b1323836d82cedb4c; [ "$MD5" = $BMD5 ] && SAME="equal to blx04's" || SAME="differs from blx04's $BMD5 (another node and build: expected, not checked further)"
CLK=$(sed -n 's/.*aiclk_as_found=//p' $D/node-$NODE.txt 2>/dev/null | head -1 | sed 's/ *$//'); CLK=${CLK:-not read}
CLKRUN=$(awk '{print $2}' $D/aiclk-$JOB.txt 2>/dev/null | sort | uniq -c | sort -rn | awk 'NR == 1 {print $2}'); CLK="$CLK MHz before the job, ${CLKRUN:-not read} MHz while it ran"
MEM=$(awk '/^Mem:/ {print $2 " G total, " $7 " G available"}' $D/node-$NODE.txt 2>/dev/null | head -1)
ENDUTC=$(sed -n 's/^JOB_RC=0 \([^ ]*\).*/\1/p' $D/job-$JOB.rc 2>/dev/null | head -1); WHEN=$(pst "${ENDUTC:-now}")
EL=$(timeout 30 $SSH "sacct -n -X -P -j $JOB -o ElapsedRaw 2>/dev/null | grep -vi topology | head -1" 2>/dev/null < /dev/null | tr -dc 0-9); EL=${EL:-not read}
C0=$(sed -n '1s/.*caches \([0-9]*\) M.*/\1/p' $LOG); C0=${C0:+$((C0 / 1024)) G}; C0=${C0:-not read}
PCT=$(python3 -c "print(f'{(($MS1 + $MS2) / 2 / 1045.5 - 1) * 100:+.1f}')")
# none of this run's jobs may be left in Slurm; other FastH3 tasks may hold their own jobs by now
Q=$(timeout 30 $SSH "squeue -h -u \$USER -o '%i %j %T %N' 2>/dev/null | grep -vi topology" 2>/dev/null); qrc=$?
[ $qrc -le 1 ] || { echo "[finish778] could not read squeue on exabox"; exit 1; }
for j in $(ls $D/job-*.rc 2>/dev/null | sed 's/.*job-//; s/\.rc//'); do grep -q "^$j " <<<"$Q" && fail "job $j of this run is still in squeue"; done
QN=$(grep -c . <<<"$Q"); [ "$QN" = 0 ] && QTXT="squeue shows no FastH3 job" || QTXT="squeue shows $QN job(s) of other FastH3 tasks, none of this run"
NODES=$(timeout 60 $X/submit.sh nodes 2>&1 | grep -E '^bh-glx|usable|our jobs' | cut -c1-200)
locked 90 $X/submit.sh jobs > /dev/null 2>&1; grep -q "| $JOB |" $X/JOBS.md || fail "JOBS.md has no row for job $JOB (exabox lock busy or alias down)"
PART=$(awk -F'|' -v j="$JOB" '{gsub(/ /, "", $2)} $2 == j {gsub(/ /, "", $4); print $4; exit}' $X/JOBS.md); PART=${PART:-partition not read}
timeout 100 $X/submit.sh fetch $RUN > /dev/null 2>&1 && CLIP="clip and logs: $D" || CLIP="logs: $D (the clip stays on exabox: $F/runs/$RUN/mp4)"

ROW="| 6 s (158 frames) | 1042 and 1049 ms/step; gen wall 9.66 and 9.70 s; clip md5 $BMD5 | $MS1 and $MS2 ms/step ($PCT% against blx04); gen wall $W1 and $W2 s; clip md5 $MD5; node $NODE ($PART), Slurm job $JOB, $WHEN; chip clocks as found: $CLK |"
HAND="**State at hand-over ($(pst)).** $NODE ($PART) ran the 6 s dense 10Eros-Max clip (Slurm job $JOB, run \`$RUN\`, device job $NJOBS of the run; host memory $MEM; chip clocks as found: $CLK). The other candidates have not run H3 for us yet. \`submit.sh nodes\` said:"
STATUS="**First clip in at $WHEN:** $NODE ($PART), Slurm job $JOB, run \`$RUN\`: $MS1 and $MS2 ms/step, whole clip $W1 and $W2 s (blx04: 1042 and 1049 ms/step, 9.66 and 9.70 s). The cold fill took the first $((NJOBS - 1)) device job(s) of 10 min each; the job that made the clip started with $C0 of caches and ran $EL s from start to end."
python3 - "$X/EXABOX.md" "$ROW" "$HAND" "$NODES" "$STATUS" <<'EOF'
import sys
p, row, hand, nodes, status = sys.argv[1:6]; out = []; skip = False
for line in open(p).read().split("\n"):
    if line.startswith("<!-- t778-recipe-status-start"): out += [line, status]; skip = True; continue
    if line.startswith("<!-- t778-recipe-status-end"): skip = False
    if line.startswith("<!-- t778-handover-start"): skip = True; continue
    if line.startswith("<!-- t778-handover-end"): skip = False; continue
    if skip: continue
    if line.startswith("| 6 s (158 frames) |"): line = row
    if line.startswith("The four candidates pass every check"):
        out += ["<!-- t778-handover-start -->", hand, "", "```", nodes, "```", "", "<!-- t778-handover-end -->"]
    out.append(line)
open(p + ".new", "w").write("\n".join(out))
EOF
mv $X/EXABOX.md.new $X/EXABOX.md; grep -q "Slurm job $JOB" $X/EXABOX.md || fail "EXABOX.md was not filled"
if ! grep -q "^## Result ($RUN)" $T/NOTES.md; then cat >> $T/NOTES.md <<EOF

## Result ($RUN)

Written by \`finish778.sh\` at $(pst). Node $NODE, Slurm job $JOB (device job $NJOBS of the run), ended $WHEN.
Exabox $MS1 and $MS2 ms/step, gen wall $W1 and $W2 s, VAE decode $V1 s; blx04 (job 688) 1042 and 1049 ms/step,
9.66 and 9.70 s. Clip md5 $MD5 ($SAME). Chip clocks as found: $CLK. $QTXT. ${CLIP^}.
EOF
fi
(cd $ROOT && tt-project/harness/bin/tp-commit "tt-project: t778 exabox 6 s dense smoke rows ($NODE, job $JOB), node state at hand-over" \
  tt-project/exabox/EXABOX.md tt-project/exabox/JOBS.md tt-project/t778/NOTES.md) > /dev/null 2>&1
left=$(cd $ROOT && tt-project/harness/bin/tp-commit --check 2>&1 | grep -E 'tt-project/(exabox|t778)/' | head -3)
[ -z "$left" ] || { echo "[finish778] not committed: $left"; exit 1; }
HEADC=$(git -C $ROOT rev-parse --short=12 HEAD)
$TTP note "t778: the first exabox clip is in: 10Eros-Max 6 s dense on $NODE ($PART), Slurm job $JOB: $MS1 and $MS2 ms/step, $W1 and $W2 s (blx04 1042/1049, 9.66/9.70). The working recipe (node choice, cold and warm job sizes, cache, how another task submits one unit) is at the top of tt-project/exabox/EXABOX.md, commit $HEADC. The 2-node limit holds across all FastH3 tasks." > /dev/null 2>&1
$TTP obligation progress o93 "exabox is usable for H3: 6 s dense 10Eros-Max clip on $NODE, Slurm job $JOB: $MS1 and $MS2 ms/step, $W1 and $W2 s (blx04 1042/1049, 9.66/9.70); EXABOX.md at $HEADC" --task 778 > /dev/null 2>&1

python3 - "$RES" <<EOF
import json, sys
node, job, run, part = "$NODE", "$JOB", "$RUN", "$PART"
rows = "$MS1 and $MS2 ms/step, whole clip $W1 and $W2 s"
msg = f"""Exabox can run H3 speed measurements now, through tt-project/exabox/submit.sh.

First clip: 10Eros-Max, 6 s (158 frames), 1344x768, 9 steps (8 forwards), seed 0, dense, LoFi, on {node} (partition {part}, Slurm job {job}, ended $WHEN):
- exabox: {rows} ($PCT% per step against blx04); chip clocks as found: $CLK
- blx04 (broker job 688): 1042 and 1049 ms/step, whole clip 9.66 and 9.70 s
- clip md5 $MD5: $SAME

Nodes: {node} ran the clip. The wrapper's other bh_wan_machines candidates (it tries bh-glx-120-a07u08, -a07u02, -a06u08, -a09u02 in this order: health check passed, 32/32 chips) have not run H3 for us yet. After them come fallback nodes in bh_110a_quad9 and bh_110a_sc16 (never bh_sc36_2). Every job is queued at once with plain sbatch: an idle candidate is taken first, otherwise the job waits in Slurm's queue behind the node's current job. @@A06@@ Kept off, all in bh_wan_machines: bh-glx-120-a08u02, -b02u02, -b02u08, -b03u02 (tray power faults, the data centre repairs them) and bh-glx-120-a09u08 (too little free host memory). Held for others and refused by the wrapper: bh-glx-120-a06u02 and -a08u08. The rest of the partition is drained, down or in use by others.

Wrapper: tt-project/exabox/submit.sh, guide and node table in tt-project/exabox/EXABOX.md, every job in tt-project/exabox/JOBS.md. Example:
tt-project/exabox/submit.sh tt-project/worktrees/t764tip tt-project/exabox/jobs/h3-764.sh --with tt-project/t764/test_t764_drive.py --env T764_FRAMES=158 --env T764_ARMS=dense --repeat 6 --purpose "<task and what>"
It prints the run's name; "submit.sh status <run>", "submit.sh fetch <run>" and "submit.sh cancel <run>" work whenever the alias is up.

Staged on exabox under /data/smarton/fasth3/: weights (111 G, every sha256 equal to blx04's), the tree t764-sol-10eros-tip at f5a3c0431f34 with its build, the python env, and the converted-weight and kernel caches for 10Eros-Max.

Open problems:
1. The exabox-login alias can stop answering (on 11-27 the login node refused new ssh connections, Exceeded MaxStartups; the tunnel was fine: user msg #1120). Runs end by themselves on the cluster; results are fetched when the shared connection (fasth3-exabox-conn) is up again.
2. @@REPAIR@@
3. A device job is capped at 10 min, so a new tree or clip length needs several jobs to fill its caches (this clip came from device job $NJOBS of the run; that job ran $EL s). The 10 s clip is not measured yet.
6. Chip clocks: an idle node shows 800 MHz and a running job 1350 MHz. That is the idle clock after any device close, not a fault; we set no clock.
4. FastH3 uses at most 2 exabox nodes at a time, and only numbers from the same node compare: exabox against blx04 places a node, it is not an A/B.
5. The first build job (239880) failed: Slurm carried the login node's limit of 512 processes into the job. Every job now raises its own limits; a job script that sets limits itself should not lower them."""
res = {
 "status": "done",
 "summary": f"Exabox runs H3: 10Eros-Max 6 s dense on {node} (Slurm job {job}, run {run}): {rows}; blx04 job 688: 1042 and 1049 ms/step, 9.66 and 9.70 s. Clip md5 $MD5 ($SAME). Weights (111 G, sha256 checked), tree f5a3c0431f34 with build, env and caches are staged under /data/smarton/fasth3/. submit.sh ran end to end (sync, build job, device jobs, status, fetch); EXABOX.md has the node table and the example call, JOBS.md every job; committed at $HEADC. $QTXT. This hand-off was written model-free by tt-project/t778/finish778.sh after its checks passed.",
 "message": msg,
 "conclusion": f"Exabox can run H3 speed measurements now on {node} ({part}; the other candidates are untried); its dense 6 s step is $MS1 and $MS2 ms against blx04's 1042 and 1049 ($PCT%).",
 "artifacts": ["tt-project/exabox/submit.sh", "tt-project/exabox/EXABOX.md", "tt-project/exabox/JOBS.md", "tt-project/t778/NOTES.md", "$D", "exabox-login:$F/runs/$RUN"],
 "metrics": {"clip_job_elapsed_s": "$EL", "exabox_6s_dense_ms_per_step": "$MS1, $MS2", "exabox_6s_gen_wall_s": "$W1, $W2", "blx04_6s_dense_ms_per_step": "1042, 1049", "blx04_6s_gen_wall_s": "9.66, 9.70", "node": node, "slurm_job": job, "chip_clock_as_found": "$CLK", "device_jobs_in_run": "$NJOBS"},
 "outcome": "kept",
 "no_push": "measurement setup and notes only; nothing lands from this task",
 "cells": {"nodes-table": "tt-project/exabox/EXABOX.md, section Nodes", "weights-staged": "/data/smarton/fasth3/models, 46 files, sha256 equal to blx04's", "build-staged": "/data/smarton/fasth3/trees/t764tip built by the run's build job", "smoke-6s-dense": f"{node} ({part}) job {job}: {rows}", "submit-wrapper": "tt-project/exabox/submit.sh, run end to end as " + run},
 "tried": [{"title": "bh-glx-120-a08u02 (bh_wan_machines), build job 239740", "outcome": "rejected", "result": "the cluster's prolog health check drained it before the job started: tray 4 without power (DIIM-909)"},
           {"title": "bh-glx-110-a06u08 (bh_sc36_6), device jobs 239948 and 239960", "outcome": "rejected", "result": "weight upload hung after tensor 1 of 530; chip 18 then failed firmware init; needs a board reset (change #6381)"},
           {"title": f"{node} ({part}), device job {job}", "outcome": "kept", "result": rows}],
 "context_gaps": ["whether user smarton may reset a board (sudo ipmitool) on an exabox node: the repair job found out by trying"],
 "followups": [],
}
json.dump(res, open(sys.argv[1], "w"), indent=1)
EOF
echo "[finish778] clip part done: $NODE job $JOB $MS1/$MS2 ms/step, $W1/$W2 s; clip hand-off in $RES"
exec $T/repair778.sh submit
