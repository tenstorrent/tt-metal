#!/bin/bash
# t1003: the notes owed the minute the image default is on ltx-rt. Run as the on_pass_cmd once
# `ttp push --result <marker> --pushed` passes (or by hand): finds the commit on origin/ltx-rt by its subject, then
# sends, each once, the landed note, the reply to sulphur's note 73deac0f30f196c6 and the o93 progress line.
# Exit 1: the commit is not on ltx-rt. 75: GitHub fetch fails. 7: landed, but a note failed (rerun sends what is left).
set -o pipefail
P=/home/smarton/fasth3/tt-metal; D=/home/smarton/fasth3/data/t1003; TTP=$P/tt-project/harness/bin/ttp
SUBJ="minimax_h3: LightX2V image jobs run the ring attention matmuls at LoFi by default at 6 s and 10 s"
cd $P/tt-project/worktrees/t1003 || exit 2
timeout 120 git fetch -q origin ltx-rt || { echo "fetch failed: GitHub ssh"; exit 75; }
SHA=$(git log origin/ltx-rt -80 --format='%H %s' | grep -F "$SUBJ" | head -1 | cut -c1-12)
[ -n "$SHA" ] || { echo "not landed: no commit with this subject in the last 80 of origin/ltx-rt"; exit 1; }
[ -s $D/landed.sha ] || { echo "$SHA $(TZ=America/Los_Angeles date +'%H:%M PST %m-%d')" > $D/landed.sha; }
WHEN=$(cut -d' ' -f2- $D/landed.sha)
echo "landed: $SHA on origin/ltx-rt (first seen $WHEN)"
soft=""
[ -e $D/landed-note.sent ] || { $TTP note "landed: $SHA $SUBJ ($WHEN)" && date > $D/landed-note.sent; } || soft="$soft landed-note"
if [ ! -e $D/sulphur-reply.sent ]; then
  $TTP note --reply 73deac0f30f196c6 "FastH3 #1003 landed on ltx-rt: $SHA \"$SUBJ\". What it turns on: with the LightX2V LoRA and Sol on (h3-fast), a job with a keyframe (start frame, or first and last frame) at 6 s or 10 s runs the ring attention matmuls at LoFi. The tree picks this per job, so no worker setting is needed and yours can stay dropped. Text and reference jobs are unchanged (HiFi2), and so are other models and other lengths. Seconds a clip on blx04, 1344x768, warm, HiFi2 -> LoFi: 10 s first-and-last-frame 10.14 -> 8.98; 10 s start-frame 9.15 -> 8.07; 6 s first-and-last-frame 5.97 -> 5.52; 6 s start-frame 5.68 -> 5.18. Text stays at 9.3 s (10 s) and 5.24 s (6 s). Off switch: MINIMAX_H3_SDPA_MM_FIDELITY=hifi2 on the worker; any value set there still wins for every job. Mixing job kinds in one worker: the first image job at a length compiles its 2-3 LoFi programs once (1.5 to 3.5 s on that one clip); after that nothing compiles when text and image jobs alternate. To take that off the first user job, run the requests from pipeline.ring_lofi_image_requests(aspect_ratio) at warm-up (the tree's own warmup() does so with warmup=full). Device memory at 10 s with the programs of both fidelities: 1008 MB a bank free. The 10 s text 5-seed result follows in this thread. [Authored by AI]" \
    && date > $D/sulphur-reply.sent || soft="$soft sulphur-reply"
fi
[ -e $D/o93-landed.sent ] || { $TTP obligation progress o93 "image default landed on ltx-rt: $SHA ($WHEN); landed note and sulphur reply sent; next the 10 s text 5-seed verdict" && date > $D/o93-landed.sent; } || soft="$soft o93-progress"
[ -z "$soft" ] || { echo "landed, but these notes failed and are left:$soft"; exit 7; }
echo "after-push: notes sent"
