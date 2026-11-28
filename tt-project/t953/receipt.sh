#!/bin/bash
# Task 953: files the o166 receipt once task 884's two commits are on origin/ltx-rt and tells sulphur the
# landed commits in one line, so no model run is needed for it.
#   receipt.sh --probe   part of the wait's retry_when: read-only, exit 0 once both commits are on the local
#                        origin/ltx-rt ref (found by subject: the review rebases them, so their ids change)
#   receipt.sh           the wait's on_pass_cmd: fetch, find the two commits, file the receipt, send sulphur
#                        the line, write the final hand-off (done) to $TTP_RESULT
# Safe to run twice: each step that sent leaves a marker in $STATE and is skipped the next time.
# A model run is needed (exit 3, nothing sent) when the two commits are not both found, or one was reverted;
# exit 4 when a send failed. T953_DRY=1 prints the two sends instead of running them and writes no marker.
ROOT=/home/smarton/fasth3/tt-metal
TTP=$ROOT/tt-project/harness/bin/ttp
STATE=$ROOT/tt-project/state/runs/3398   # task 953's first run folder: the markers stay here across runs
BASE=006e48b30d3                         # the ltx-rt commit task 884 was built on
SUBJ1="minimax_h3: low-res first steps on by default for 10Eros-Max 6 s at 4 forwards"
SUBJ2="minimax_h3: low-res first steps on by default for HyperFlow at 8 forwards"
PRESET_NOTE=bcaaa6b32093f111             # task 884's preset note to sulphur

subjects() { git -C $ROOT log --no-merges --abbrev=11 --format='%h%x09%s' $BASE..origin/ltx-rt 2>/dev/null; }
find_sha() { subjects | awk -F'\t' -v s="$1" '$2 == s { print $1; exit }'; }
reverted() { subjects | awk -F'\t' -v s="Revert \"$1\"" '$2 == s { print $1; exit }'; }

s1=$(find_sha "$SUBJ1"); s2=$(find_sha "$SUBJ2")
if [ "$1" = --probe ]; then
  if [ -n "$s1" ] && [ -n "$s2" ]; then echo "t953: both commits are on origin/ltx-rt ($s1, $s2)"; exit 0; fi
  echo "t953: waits on review 955 landing task 884's two commits on origin/ltx-rt (10Eros-Max: ${s1:-not yet}, HyperFlow: ${s2:-not yet})"
  exit 1
fi

[ -n "$TTP_RESULT" ] || [ -n "$T953_DRY" ] || { echo "receipt.sh: TTP_RESULT is not set" >&2; exit 2; }
timeout 60 git -C $ROOT fetch -q origin ltx-rt || echo "receipt.sh: fetch failed; reading the local origin/ltx-rt" >&2
s1=$(find_sha "$SUBJ1"); s2=$(find_sha "$SUBJ2")
tip=$(git -C $ROOT rev-parse --short=11 origin/ltx-rt 2>/dev/null)
if [ -z "$s1" ] || [ -z "$s2" ]; then
  echo "receipt.sh: not both commits on origin/ltx-rt $tip by subject (10Eros-Max: ${s1:-none}, HyperFlow: ${s2:-none}): a model run reads what review 955 landed" >&2
  exit 3
fi
for s in "$SUBJ1" "$SUBJ2"; do
  r=$(reverted "$s"); [ -z "$r" ] || { echo "receipt.sh: $r reverts '$s': a model run decides" >&2; exit 3; }
done
head=$tip
if git -C $ROOT merge-base --is-ancestor $s1 $s2; then head=$s2; elif git -C $ROOT merge-base --is-ancestor $s2 $s1; then head=$s1; fi

RECEIPT="low-res first steps on by default on origin/ltx-rt $s1 and $s2 for 10Eros-Max 6 s at 4 forwards and HyperFlow at 8 forwards; preset note to sulphur $PRESET_NOTE"
LINE="Please deploy origin/ltx-rt at or after $head to serve low-res first steps by default (FastH3 task 884): $s1 turns them on for 10Eros-Max 6 s at 4 forwards and $s2 for HyperFlow at 8 forwards; every other cell stays off, MINIMAX_H3_LOWRES_STEPS=0 turns them off, and the preset is in our note $PRESET_NOTE. [Authored by AI]"

if [ -n "$T953_DRY" ]; then
  echo "DRY: $TTP obligation receipt o166 \"$RECEIPT\""
  echo "DRY: $TTP note --to sulphur \"$LINE\""
  note_out="dry run"
else
  if [ ! -e $STATE/t953-receipt.sent ]; then
    $TTP obligation receipt o166 "$RECEIPT" || { echo "receipt.sh: the o166 receipt failed" >&2; exit 4; }
    printf '%s\n' "$RECEIPT" > $STATE/t953-receipt.sent
  fi
  if [ ! -e $STATE/t953-note.sent ]; then
    note_out=$($TTP note --to sulphur "$LINE" 2>&1) || { echo "receipt.sh: the note to sulphur failed: $note_out" >&2; exit 4; }
    printf '%s\n' "$note_out" > $STATE/t953-note.sent
  fi
  note_out=$(cat $STATE/t953-note.sent)
  $TTP note "t953: o166 receipt filed for $s1 (10Eros-Max 6 s) and $s2 (HyperFlow) on origin/ltx-rt; sulphur told" > /dev/null 2>&1
fi

[ -n "$TTP_RESULT" ] || exit 0
json=$(/usr/bin/python3 -I - "$s1" "$s2" "$head" "$tip" "$RECEIPT" "$note_out" <<'EOF'
import json, sys
s1, s2, head, tip, receipt, note_out = sys.argv[1:7]
note = " ".join(note_out.split())[:300]
print(json.dumps({
    "status": "done",
    "outcome": "landed",
    "summary": (f"Task 884's two commits are on origin/ltx-rt (tip {tip}): {s1} turns low-res first steps on by "
                f"default for 10Eros-Max 6 s at 4 forwards and {s2} for HyperFlow at 8 forwards; review 955 landed "
                f"them. Filed the o166 receipt: '{receipt}'. Sent sulphur one line asking it to deploy ltx-rt at or "
                f"after {head} (ttp note --to sulphur printed: {note}). This task pushed nothing and changed no code."),
    "self_check": ("spec: wait for the landing (done by the probe), file the o166 receipt with the landed commits "
                   "(done), send sulphur one line with the landed sha (done). The script found both commits by exact "
                   "subject after a fetch and checked that neither is reverted. No diff after 4449c4257af4, so there "
                   "was nothing to review or to run checks on."),
    "no_push": "no change of its own: review 955 landed task 884's commits; this task only filed the o166 receipt",
    "artifacts": ["tt-project/t953/receipt.sh", f"origin/ltx-rt {s1}", f"origin/ltx-rt {s2}"],
    "metrics": {"landed_10eros_max_6s": s1, "landed_hyperflow": s2, "ltx_rt_tip": tip},
    "tried": [],
    "followups": [],
}))
EOF
) && [ -n "$json" ] || { echo "receipt.sh: could not write the hand-off" >&2; exit 2; }
printf '%s\n' "$json" > "$TTP_RESULT"
