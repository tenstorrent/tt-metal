#!/bin/bash
# t941: once `ttp push` has put the two LightX2V Sol default commits on ltx-rt, the two `landed:` notes and the reply
# to sulphur's note f47e6425cc89b203. Model-free; each note goes out once (marks under $R). Exit 0 only when the
# commits are on origin/ltx-rt and all three notes went out.
set -o pipefail
P=/home/smarton/fasth3/tt-metal/tt-project; W=$P/worktrees/t941; R=/home/smarton/fasth3/data/t941
L=$R/land941.out; ttp=$P/harness/bin/ttp
say() { echo "[notes941] $(date '+%F %T %Z') $*" | tee -a $L; }
cd $W || exit 1
git fetch -q origin ltx-rt || { say "fetch failed"; exit 1; }
on() { git log -80 --format=%H --fixed-strings --grep="$1" origin/ltx-rt | head -1; }
A=$(on "Sol-Attn on by default for the LightX2V 4-step adapter, clips up to 6 s")
B=$(on "the LightX2V Sol-Attn default covers clips up to 10 s")
[ -n "$A" ] && [ -n "$B" ] || { say "STOP: not landed: the two commits are not on origin/ltx-rt"; exit 1; }
send() {
  local mark=$R/notes941.$1
  shift
  [ -e $mark ] && return 0
  "$@" && touch $mark || say "note failed: $mark"
}
OFF="off switch H3_SOL_ATTN=0; live once sulphur deploys it"
send a $ttp note "landed: ${A:0:11} LightX2V Sol attention on by default, 6 s cell (text and image jobs up to 158 frames; blx04 job 074: text 5.20 s, image 6.21 s); $OFF"
send b $ttp note "landed: ${B:0:11} LightX2V Sol attention on by default, 10 s cell (text and image jobs up to 243 frames; blx04 job 074: text 9.30 s, image 10.92 s); $OFF"
send s $ttp note --reply f47e6425cc89b203 "LightX2V (h3-fast: the 4-step adapter, LoRA minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16) now runs Sol attention by default on ltx-rt for text and image jobs up to 10 s (243 frames). ${A:0:11} turns on the 6 s cell (up to 158 frames) and ${B:0:11} lifts the limit to 10 s. Preset: the SolSchedule() defaults (2 dense + 2 sparse steps, 2 dense blocks, sinks on, tau 1.0). Off switch: H3_SOL_ATTN=0. Longer clips and reference jobs (h3-fast-r2v) stay dense. It is live only once you deploy: blx04's served tree was at 372c0cd84cd at about 05:00 PST. Clip times at 1344x768 on blx04, warm, no Sol variable set (job 074): 6 s text 5.20 s, 6 s image 6.21 s, 10 s text 9.30 s, 10 s image 10.92 s; the same 6 s text clip with H3_SOL_ATTN=0 took 5.98 s. [Authored by AI]"
[ -e $R/notes941.a ] && [ -e $R/notes941.b ] && [ -e $R/notes941.s ] || exit 1
say "notes sent A=$A B=$B"
