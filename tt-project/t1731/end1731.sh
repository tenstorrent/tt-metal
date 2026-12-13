#!/bin/bash
# FastH3 task 1731, blx04 side: the model-free ending of the wait on the detached lane (lane1731.sh all), named as the
# on_pass_cmd of run 6804's waiting hand-off. The daemon runs it once the lane ended with exit 0 (rows written).
# It writes a done hand-off to $TTP_RESULT only when everything the task promised is checked:
#   the rows say BYTES_EQUAL_TIP and REPEAT_EQUAL; finish1731.sh's markers READY_PUT, LANES_DONE and ROWS_SENT exist
#   (it runs finish1731.sh once more if one is missing: that script is safe to run twice); the box's row is in
#   harness/bin/fasth3-lanes.txt and committed; USABLE and READY are on the box (one ssh, read-only).
# Then it gives the receipt of order o674 and writes the hand-off. Anything else: it writes nothing and exits 1, so
# a model run wakes and judges (rows that differ, a failed step). It opens no device and changes nothing on the box.
set -u
R=/home/smarton/fasth3/tt-metal; P=$R/tt-project; D=/home/smarton/fasth3/data/t1731; BOX=yyz2-d35u02
T=/mnt/raid/smarton/fasth3-d35u02; H=$P/harness; TTP=$H/bin/ttp; LF=$H/bin/fasth3-lanes.txt
OUT=${TTP_RESULT:-}
no() { echo "END_NO: $*"; exit 1; }
[ -n "$OUT" ] || no "TTP_RESULT is not set"
cd $R || no "no project root"
{ grep -q '^BYTES_EQUAL_TIP' $D/PROOF.txt 2> /dev/null && grep -q '^REPEAT_EQUAL' $D/PROOF.txt; } ||
  no "$D/PROOF.txt lacks BYTES_EQUAL_TIP or REPEAT_EQUAL: $(grep -aE '^(BYTES|REPEAT)_' $D/PROOF.txt 2> /dev/null | tr '\n' ' ' | cut -c1-200)"
if ! { [ -e $D/READY_PUT ] && [ -e $D/LANES_DONE ] && [ -e $D/ROWS_SENT ] && [ -e $D/QUAD_TOLD ]; }; then
  timeout 420 $P/t1731/finish1731.sh > $D/finish-again.out 2>&1
fi
for m in READY_PUT LANES_DONE ROWS_SENT; do
  [ -e $D/$m ] || no "marker $m is missing after finish1731.sh: $(tail -n 1 $D/finish-again.out 2> /dev/null | cut -c1-200)"
done
grep -q "^$BOX $BOX $T\$" $LF || no "no row of the box in $LF"
[ -z "$(git -C $H status --porcelain -- bin/fasth3-lanes.txt)" ] || no "bin/fasth3-lanes.txt is not committed in the harness repo"
timeout 40 ssh -o BatchMode=yes -o ConnectTimeout=12 $BOX "test -s $T/USABLE && test -e $T/READY" ||
  no "USABLE or READY is not on the box (or it did not answer)"
QUAD="Quad was told by the reply to its note f2de711c1d41031e ($(cat $D/QUAD_TOLD 2> /dev/null))"
[ -e $D/QUAD_TOLD ] || QUAD="the one-line reply to Quad's note f2de711c1d41031e was not taken ($D/quad-reply.out) and is still owed"
EV="yyz2-d35u02 is a FastH3 device lane since $(cat $D/READY_PUT): proof clip rendered twice there, the two equal to each other and by noise, latent, frames and sound hashes to the same clip from the lanes yyz2-d30u08 and yyz2-c21u08; it differs from blx04 job 343 of the older tree 14036f3c9c2f ($D/PROOF.txt); row with rules in tt-project/harness/bin/fasth3-lanes.txt (harness commit $(cat $D/LANES_DONE)); ROWS note sent $(cat $D/ROWS_SENT); health schedule fasth3-health-yyz2-d35u02"
$TTP obligation receipt o674 "$EV" > $D/receipt.out 2>&1 || no "the receipt of o674 was not taken: $(tail -n 1 $D/receipt.out | cut -c1-200)"
T1731_QUAD="$QUAD" T1731_SINCE="$(cat $D/READY_PUT)" T1731_LC="$(cat $D/LANES_DONE)" T1731_REF="$(cat $D/REF_LINE 2> /dev/null)" \
  python3 -I - $D/PROOF.txt "$OUT" <<'PY' || no "the hand-off could not be written"
import json, os, sys
rows = []
for l in open(sys.argv[1], errors="replace"):
    if l.startswith("{"):
        try:
            rows.append(json.loads(l))
        except ValueError:
            pass
secs = ["%.1f s" % float(r.get("call_s") or 0) for r in rows[1:3]]
e = os.environ
summary = (
    "Conclusion: yyz2-d35u02 is usable for FastH3 device jobs. The proof clip (Flash 10 s 1344x768 first+last, seed 44, "
    "6 forwards) was rendered twice on the box (%s for the render call): the two equal to each other and, by noise, latent, "
    "frames and sound hashes, to the same clip from the lanes yyz2-d30u08 and yyz2-c21u08 at trees with ltx-rt commit "
    "a3bcb6465a02; it differs from blx04 job 343, whose tree 14036f3c9c2f is from before that commit. On the box, in /mnt/raid/smarton/fasth3-d35u02: tree ltx-rt a03c58046a92 "
    "with build 7521c0d87053 and its venv; weights with sha256 equal to blx04's (base H3 with its transformer, HyperFlow Flash "
    "first+last, LightX2V 4-step v1.3, HyperFlow 8-step, ErosMax v1t with its upscaler, Mystic); warm caches for Flash 10 s "
    "1344x768. The LightX2V ref2va adapter is %s; not on the box: the card's ErosMax ref2va file (public, fetchable there), "
    "the merged ErosMax+Mystic file (built, not fetchable) and Flash's reference weights. The box is a lane since %s: row "
    "with its rules in tt-project/harness/bin/fasth3-lanes.txt (harness commit %s), lock name yyz2-d35u02, ROWS note sent, "
    "USABLE and READY on the box; %s. Health: schedule fasth3-health-yyz2-d35u02 (harness commits f06611a2 and fa7ab65c: "
    "ssh reach and 32 chips every 10 min, no fix, tells the coordinator). The task's scripts and notes are committed "
    "(aef0e2416256 and this folder's later commits). Open: column 6 of the box's row in Quad's box-status file still "
    "carries the old SysEng-loan text. This hand-off was written model-free by tt-project/t1731/end1731.sh after its checks."
    % (" and ".join(secs) or "seconds in PROOF.txt", e["T1731_REF"] or "not fetched", e["T1731_SINCE"], e["T1731_LC"], e["T1731_QUAD"]))
out = {
    "status": "done",
    "summary": summary,
    "outcome": "kept",
    "no_push": "box set-up and harness notes only; nothing for ltx-rt",
    "cells": {
        "d35u02-reach": "ssh from blx04 answers, 32 chips listed, 64 CPUs, 566 G RAM; lock yyz2-d35u02 shared with Quad",
        "d35u02-tree": "ltx-rt a03c58046a92 with build 7521c0d87053 and venv in /mnt/raid/smarton/fasth3-d35u02",
        "d35u02-weights": "base H3, Flash fl2va, LightX2V v1.3, HyperFlow 8-step, ErosMax v1t with upscaler, Mystic: sha256 equal to blx04's",
        "d35u02-proof": "rendered twice (%s), REPEAT_EQUAL, BYTES_EQUAL_TIP to the lanes' records; differs from blx04 job 343 of tree 14036f3c9c2f" % (" and ".join(secs) or "see PROOF.txt"),
    },
    "metrics": {"proof_call_s": secs, "chips": 32},
    "artifacts": ["/home/smarton/fasth3/data/t1731/PROOF.txt", "/home/smarton/fasth3/tt-metal/tt-project/harness/bin/fasth3-lanes.txt",
                  "/home/smarton/fasth3/tt-metal/tt-project/harness/bin/fasth3-lane-health",
                  "/home/smarton/fasth3/tt-metal/tt-project/t1731/NOTES.md", "/home/smarton/fasth3/tt-metal/tt-project/state/runs/6802/lane1731.log"],
    "context_gaps": ["The build tree went to the box as a 2-3 G rsync from blx04, over rule 6's 200 MB for blx04's copy queue: the spec named no other source for a build of the tip.",
                     "Quad's box-status row for the box still read busy (stale) with old SysEng-loan text in column 6 while Quad's notes had opened the box."],
    "followups": [],
}
tmp = sys.argv[2] + ".tmp1731"
json.dump(out, open(tmp, "w"), indent=1)
os.rename(tmp, sys.argv[2])
PY
echo "END_OK: done hand-off written to $OUT; $QUAD"
