#!/bin/bash
# on_pass_cmd of task 1854: write the done hand-off once the chain drive1854 ended 0. Anything else: exit 1 with the
# log tail, so a model run reads it. Safe to run twice.
ROOT=/home/smarton/fasth3/tt-metal; H=$ROOT/tt-project/t1854; D=$ROOT/tt-project/state/runs/7259
if [ "$(cat $D/drive1854.rc 2>/dev/null)" != 0 ] || ! grep -q 'CHAIN DONE' $D/drive1854.log || [ ! -s $H/drive-result.txt ]; then
  echo "t1854 chain did not end 0 (rc $(cat $D/drive1854.rc 2>/dev/null)):"; grep -E 'FAIL|STOP' $D/drive1854.log | tail -3 | cut -c1-500; tail -3 $D/drive1854.log | cut -c1-500; exit 1
fi
cd $ROOT && tt-project/harness/bin/tp-commit --check 2>&1 | grep -q 'tt-project/t1854/' && { echo "t1854: tracked files not committed"; exit 1; }
[ -n "${TTP_RESULT:-}" ] || { echo "t1854: TTP_RESULT is not set"; exit 1; }
python3 - "$H/drive-result.txt" "$TTP_RESULT" <<'PY' || exit 1
import json, sys
kv = {}
for l in open(sys.argv[1]):
    if '=' in l:
        k, v = l.rstrip('\n').split('=', 1); kv[k] = v
g = lambda k: round(int(kv[k]) / 1024, 1)
s = ("The results of done task #1735, task #1736, task #1747 and task #1812 that blx04 lacked are now on blx04 in "
     "/home/smarton/fasth3/data/d35u02-out, and their folders are removed from yyz2-d35u02. Before the removal a check found "
     "the box files unchanged since the manifest and every copy with the same sha256 as its file on the box (its lines are "
     "in metrics). Removed with the checking helper of task #1849 (own files only, no links or mounts to other places, no "
     f"process using the folder): t1736 {g('t1736_mib')} GiB, t1812 {g('t1812_mib')} GiB and the 18 result folders under out/ "
     f"{g('out_mib')} GiB, {g('freed_mib')} GiB together; /mnt/raid on the box has {g('avail_after_mib')} GiB free "
     f"({kv.get('ended','')}). 57 of the 60 raw .yuv frame files were not copied, by the decision in "
     "tt-project/t1854/NOTES.md (step 2); the 3 of arm lofi3456 were copied. Ledger: entry 9826 closed, 9810 edited to name "
     "the removed folders, 9868 edited earlier, the lane entry 9791 stays open. No code change.")
res = {"status": "done", "summary": s, "outcome": "kept",
       "artifacts": ["tt-project/t1854/NOTES.md", "tt-project/t1854/drive-result.txt",
                     "tt-project/state/runs/7259/drive1854.log", "/home/smarton/fasth3/data/d35u02-out"],
       "metrics": {"freed_gib": g('freed_mib'), "t1736_gib": g('t1736_mib'), "t1812_gib": g('t1812_mib'),
                   "out_gib": g('out_mib'), "free_after_gib": g('avail_after_mib'), "sha256_check": kv.get('precheck', '')},
       "tried": [], "context_gaps": [], "followups": [], "no_push": "box clean-up only, no code change"}
json.dump(res, open(sys.argv[2], 'w'), indent=1)
PY
echo "t1854: done hand-off written"
