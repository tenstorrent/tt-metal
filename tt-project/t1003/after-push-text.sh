#!/bin/bash
# t1003: the notes owed the minute the 10 s text default is on ltx-rt (after-push.sh did the image commit's). Run as the
# on_pass_cmd once `ttp push --result <marker> --pushed` passes (or by hand): finds the commit on origin/ltx-rt by its
# subject, then sends, each once, the landed note, the reply to sulphur's note 73deac0f30f196c6 and the o93 progress
# line. $D/text-device.txt (one line, written by the run that judged the device job) goes into the reply.
# Exit 1: the commit is not on ltx-rt. 75: GitHub fetch fails. 7: landed, but a note failed (rerun sends what is left).
set -o pipefail
P=/home/smarton/fasth3/tt-metal; D=/home/smarton/fasth3/data/t1003; TTP=$P/tt-project/harness/bin/ttp
SUBJ="minimax_h3: LightX2V text jobs run the ring attention matmuls at LoFi by default at 10 s"
cd $P/tt-project/worktrees/t1003 || exit 2
timeout 120 git fetch -q origin ltx-rt || { echo "fetch failed: GitHub ssh"; exit 75; }
SHA=$(git log origin/ltx-rt -80 --format='%H %s' | grep -F "$SUBJ" | head -1 | cut -c1-12)
[ -n "$SHA" ] || { echo "not landed: no commit with this subject in the last 80 of origin/ltx-rt"; exit 1; }
[ -s $D/text-landed.sha ] || { echo "$SHA $(TZ=America/Los_Angeles date +'%H:%M PST %m-%d')" > $D/text-landed.sha; }
WHEN=$(cut -d' ' -f2- $D/text-landed.sha)
DEV=$(cat $D/text-device.txt 2>/dev/null)
echo "landed: $SHA on origin/ltx-rt (first seen $WHEN)"
soft=""
[ -e $D/text-landed-note.sent ] || { $TTP note "landed: $SHA $SUBJ ($WHEN)" && date > $D/text-landed-note.sent; } || soft="$soft landed-note"
if [ ! -e $D/text-sulphur-reply.sent ]; then
  $TTP note --reply 73deac0f30f196c6 "FastH3 #1003, second commit landed on ltx-rt: $SHA \"$SUBJ\" ($WHEN). What it turns on: with the LightX2V LoRA and Sol on (h3-fast), a 10 s text job now also runs the ring attention matmuls at LoFi; the tree picks it per job, no worker setting needed. Seconds a clip on blx04, 1344x768, warm: 9.34 -> 8.36 (HiFi2 -> LoFi, 5 clips each). ${DEV} Unchanged: 6 s text jobs and reference jobs keep HiFi2; image jobs as landed in d80644b84b67. Off switch as before: MINIMAX_H3_SDPA_MM_FIDELITY=hifi2 on the worker; any value set there wins for every job. Warm-up: nothing new to call. pipeline.ring_lofi_image_requests(aspect_ratio) keeps its name and its requests; a 10 s text job is on the start-frame job's sequence rung and runs the programs that request compiles. The 5-seed check behind it (10 s text, LoFi against HiFi2, seeds 0-4): VBench subject 0.9211 -> 0.9170, background 0.9456 -> 0.9415, imaging 0.6779 -> 0.6875, all within HiFi2's seed spread; background-stability measure level on 5 of 5 pairs; the 5 strip pairs look clean. Motion smoothness on the 5 seeds is still being scored (2 seeds from #916: 0.9922 -> 0.9919). [Authored by AI]" \
    && date > $D/text-sulphur-reply.sent || soft="$soft sulphur-reply"
fi
[ -e $D/text-o93-landed.sent ] || { $TTP obligation progress o93 "10 s text default landed on ltx-rt: $SHA ($WHEN); landed note and sulphur reply sent" && date > $D/text-o93-landed.sent; } || soft="$soft o93-progress"
[ -z "$soft" ] || { echo "landed, but these notes failed and are left:$soft"; exit 7; }
echo "after-push-text: notes sent"
