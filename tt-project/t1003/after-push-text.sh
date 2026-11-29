#!/bin/bash
# t1003: what is owed the minute the 10 s text default is on ltx-rt (after-push.sh did the image commit's). Run as the
# on_pass_cmd once `ttp push --result <marker>` passes (or by hand): finds the commit on origin/ltx-rt by its subject,
# then sends, each once, the landed note, the reply to sulphur's note 73deac0f30f196c6, the o93 progress line and this
# task's o93 receipt, and writes the final hand-off to $TTP_RESULT from final-result.tmpl.json.
# $D/text-device.txt (one line, written by the run that judged the device job) goes into the reply; $D/text-push.marker
# names the push's marker file, whose time is the landing time.
# Exit 1: the commit is not on ltx-rt. 75: GitHub fetch fails. 7: landed, but a note failed (rerun sends what is left).
# 8: the hand-off could not be written.
set -o pipefail
P=/home/smarton/fasth3/tt-metal; D=/home/smarton/fasth3/data/t1003; TTP=$P/tt-project/harness/bin/ttp
SUBJ="minimax_h3: LightX2V text jobs run the ring attention matmuls at LoFi by default at 10 s"
cd $P/tt-project/worktrees/t1003 || exit 2
timeout 120 git fetch -q origin ltx-rt || { echo "fetch failed: GitHub ssh"; exit 75; }
SHA=$(git log origin/ltx-rt -80 --format='%H %s' | grep -F "$SUBJ" | head -1 | cut -c1-12)
[ -n "$SHA" ] || { echo "not landed: no commit with this subject in the last 80 of origin/ltx-rt"; exit 1; }
M=$(cat $D/text-push.marker 2>/dev/null)
if [ ! -s $D/text-landed.sha ]; then
  if [ -n "$M" ] && [ -e "$M" ]; then T=$(TZ=America/Los_Angeles date -r "$M" +'%H:%M PST %m-%d'); else T=$(TZ=America/Los_Angeles date +'%H:%M PST %m-%d'); fi
  echo "$SHA $T" > $D/text-landed.sha
fi
WHEN=$(cut -d' ' -f2- $D/text-landed.sha)
DEV=$(cat $D/text-device.txt 2>/dev/null)
echo "landed: $SHA on origin/ltx-rt ($WHEN)"
soft=""
[ -e $D/text-landed-note.sent ] || { $TTP note "landed: $SHA $SUBJ ($WHEN)" && date > $D/text-landed-note.sent; } || soft="$soft landed-note"
if [ ! -e $D/text-sulphur-reply.sent ]; then
  $TTP note --reply 73deac0f30f196c6 "FastH3 #1003, second commit landed on ltx-rt: $SHA \"$SUBJ\" ($WHEN). What it turns on: with the LightX2V LoRA and Sol on (h3-fast), a 10 s text job now also runs the ring attention matmuls at LoFi; the tree picks it per job, no worker setting needed. Seconds a clip on blx04, 1344x768, warm: 9.34 -> 8.36 (HiFi2 -> LoFi, 5 clips each). ${DEV} Unchanged: 6 s text jobs and reference jobs keep HiFi2; image jobs as landed in d80644b84b67. Off switch as before: MINIMAX_H3_SDPA_MM_FIDELITY=hifi2 on the worker; any value set there wins for every job. Warm-up: nothing new to call. pipeline.ring_lofi_image_requests(aspect_ratio) keeps its name and its requests; a 10 s text job is on the start-frame job's sequence rung and shares its DiT programs but one: in job 272 the first 10 s text job after the two image warm requests compiled 1 DiT program and 21 text-encoder programs (8.88 s against 8.31 s, once), and no job after it compiled anything, whatever its kind. The 5-seed check behind it (10 s text, LoFi against HiFi2, seeds 0-4): VBench subject 0.9211 -> 0.9170, background 0.9456 -> 0.9415, imaging 0.6779 -> 0.6875, all within HiFi2's seed spread; background-stability measure level on 5 of 5 pairs; the 5 strip pairs look clean. Motion smoothness on the 5 seeds is still being scored (2 seeds from #916: 0.9922 -> 0.9919). [Authored by AI]" \
    && date > $D/text-sulphur-reply.sent || soft="$soft sulphur-reply"
fi
[ -e $D/text-o93-landed.sent ] || { $TTP obligation progress o93 "10 s text default landed on ltx-rt: $SHA ($WHEN); landed note and sulphur reply sent" && date > $D/text-o93-landed.sent; } || soft="$soft o93-progress"
[ -z "$soft" ] || { echo "landed, but these notes failed and are left:$soft"; exit 7; }
echo "after-push-text: notes sent"
if [ ! -e $D/text-o93-receipt.sent ]; then
  $TTP obligation --task 1003 receipt o93 "task 1003: LightX2V LoFi ring attention matmul defaults on ltx-rt: d80644b84b67 (image jobs, 6 s and 10 s, 19:57 PST 11-28) and $SHA (10 s text jobs, $WHEN); verdict /home/smarton/fasth3/data/t1003/verdict.txt" > $D/text-o93-receipt.out 2>&1 \
    && date > $D/text-o93-receipt.sent
fi
if [ -e $D/text-o93-receipt.sent ]; then O93="o93: this task's receipt is recorded."
else O93="o93: progress recorded; the receipt was refused: $(tail -1 $D/text-o93-receipt.out | cut -c1-160)"; fi
[ -n "$TTP_RESULT" ] || { echo "no TTP_RESULT: hand-off not written ($O93)"; exit 0; }
SHA="$SHA" WHEN="$WHEN" O93="$O93" $P/python_env/bin/python -I - <<'EOF' || exit 8
import json, os

def fill(v):
    if isinstance(v, str):
        for k in ("SHA", "WHEN", "O93"):
            v = v.replace("{" + k + "}", os.environ[k])
        return v
    if isinstance(v, list):
        return [fill(x) for x in v]
    if isinstance(v, dict):
        return {k: fill(x) for k, x in v.items()}
    return v

r = fill(json.load(open("/home/smarton/fasth3/tt-metal/tt-project/t1003/final-result.tmpl.json")))
tmp = os.environ["TTP_RESULT"] + ".tmp"
with open(tmp, "w") as f:
    json.dump(r, f, indent=1)
os.replace(tmp, os.environ["TTP_RESULT"])
EOF
echo "after-push-text: hand-off written ($O93)"
