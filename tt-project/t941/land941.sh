#!/bin/bash
# t941: the device proof of the two LightX2V Sol default commits (chain941.sh, plan c, on the worktree's own build),
# then, only when the proof passes gate941.py, their landing on ltx-rt with `ttp push` and the notes. Model-free:
# whatever the gate does not cover stops here, its reason in $L for the next run to judge.
# Launch: ttp detach chain941k --idle-ok "waits on the blx04 broker" -- bash tt-project/t941/land941.sh <head>
set -o pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; D=$P/t941; W=$P/worktrees/t941; R=/home/smarton/fasth3/data/t941
O=$R/out/c; L=$R/land941.out; ttp=$P/harness/bin/ttp; H=${1:?head}
say() { echo "[land941] $(date '+%F %T %Z') $*" | tee -a $L; }
stop() { say "STOP: $*"; exit 4; }
say "head $H"
[ "$(git -C $W rev-parse HEAD)" = $H ] || stop "the worktree is not at $H"
touch $R/land941.start
T941_BUILD=$W bash $D/chain941.sh k c:$H; say "chain rc=$?"
[ $O/done -nt $R/land941.start ] || stop "the proof did not pass (no new done file): $(tail -1 $D/chain941k.results 2>/dev/null)"
python3 -I $D/gate941.py $O/results.jsonl >> $L 2>&1 || stop "the gate refused the proof"
S=$(grep -h '^SUMMARY' $L | tail -1)
$ttp note "t941 device proof passed on ${H:0:11} (both LightX2V Sol defaults, no margin commit): ${S#SUMMARY }" || true
cd $W || stop "no worktree"
git fetch -q origin ltx-rt || stop "fetch failed"
[ "$(git merge-base HEAD origin/ltx-rt)" = "$(git rev-parse HEAD~2)" ] || stop "the branch is not two commits on ltx-rt's history"
[ -z "$(git diff --name-only HEAD~2 origin/ltx-rt -- $(git diff --name-only HEAD~2 HEAD))" ] \
  || stop "ltx-rt changed a file of these commits since the proof's base: rebase and judge in a run"
$ttp push --land >> $L 2>&1; say "ttp push rc=$?"
git fetch -q origin ltx-rt
on() { git log -60 --format=%H --fixed-strings --grep="$1" origin/ltx-rt | head -1; }
A=$(on "Sol-Attn on by default for the LightX2V 4-step adapter, clips up to 6 s")
B=$(on "the LightX2V Sol-Attn default covers clips up to 10 s")
[ -n "$A" ] && [ -n "$B" ] || stop "not landed: the two commits are not on origin/ltx-rt"
say "landed A=$A B=$B"
$ttp note "landed: ${A:0:11} LightX2V Sol attention on by default, 6 s cell (text and image jobs up to 158 frames); off switch H3_SOL_ATTN=0; live once sulphur deploys it" || say "note A failed"
$ttp note "landed: ${B:0:11} LightX2V Sol attention on by default, 10 s cell (text and image jobs up to 243 frames); off switch H3_SOL_ATTN=0; live once sulphur deploys it" || say "note B failed"
$ttp note --reply f47e6425cc89b203 "LightX2V (the 4-step adapter, LoRA minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16) now runs Sol attention by default on ltx-rt for text and image jobs up to 10 s (243 frames). Preset: 2 dense + 2 sparse steps, 2 dense blocks, sinks on, tau 1.0. Commits: ${A:0:11} (6 s cell) and ${B:0:11} (10 s cell). Off switch: H3_SOL_ATTN=0. Longer clips and reference (h3-fast-r2v) jobs still run dense. It is live only once you deploy a tip that holds ${B:0:11}. [Authored by AI]" || say "reply to sulphur failed"
say "notes sent"
