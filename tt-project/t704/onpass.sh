#!/bin/bash
# t704 on_pass: chain701 has ended, or the 08:00 PST cap passed. Writes the done hand-off once chain701 wrote
# its compare line; any other state exits 1 with the evidence, which wakes the task. Safe to run twice.
P=/home/smarton/fasth3/tt-metal/tt-project
R1=$P/t701/chain701.results; R2=$P/t702/chain702.results
echo "chain701.done: $(cat $P/t701/chain701.done 2>/dev/null || echo none)"
tail -5 $R1; tail -3 $P/t701/chain701.log; tail -3 $R2
pgrep -f 'bash .*t701/chain701[.]sh' >/dev/null && { echo "t704: chain701 still runs"; exit 1; }
grep -q 'compare rc=' $R1 || { echo "t704: chain701 ended without a compare line"; exit 1; }
[ -n "$TTP_RESULT" ] || { echo "t704: TTP_RESULT is not set"; exit 1; }
python3 -I - "$TTP_RESULT" $R1 $R2 <<'EOF'
import json, os, sys
out, r1, r2 = sys.argv[1:4]
rows1 = [l.strip() for l in open(r1) if l.strip()]
rows2 = [l.strip() for l in open(r2) if l.strip()]
done = {
    "status": "done",
    "summary": (
        "Cause: a fault in both A/B drivers, not an ltx-rt regression. They built the pipeline with warmup=False "
        "as sulphur does but skipped the audio trace guard sulphur installs on every build it serves "
        "(ltx_server/worker.py:742), so the first clip's audio trace was replayed over buffers a later clip of "
        "another mode or length allocated: job 760 '618 of 2016 video conditioning rows changed' "
        "(pipeline_minimax_h3.py:3528), job 757 'audio CCL is not prepared for this decoder/shape' "
        "(vocoder_ltx.py:497). Fix: commit e68c64a6641, both drivers install sulphur's guard unchanged (blx06 "
        "ledger #5617). Proven on device: chain702's hifi2 arm, blx06 job 764, passed with the guard (14 clips, "
        "complete=yes, 32 chips). Neither chain driver ever ended, so none was relaunched: each ran its failed arm "
        "again with the fixed driver. chain701 has now ended with its compare line: " + rows1[-1] + " chain702's "
        "last row: " + (rows2[-1] if rows2 else "none") + " sulphur was not told: its serving always has the "
        "guard and cannot hit this error. The gate marker fasth3-hold-ab-chains is deleted."
    ),
    "cells": ["cause", "fix", "chain701-restart", "chain702-restart"],
    "no_push": "drivers, notes and chain restarts only; no code lands from this task",
    "artifacts": ["tt-project/t704/NOTES.md", "tt-project/t701/chain701.results", "tt-project/t702/chain702.results",
                  "tt-project/t701/compare.txt", "commit e68c64a6641 on fasth3-opt", "blx06 change ledger #5617"],
    "metrics": {"chain701_rows": rows1, "chain702_rows": rows2[-6:]},
    "followups": [],
}
tmp = out + ".tmp"
json.dump(done, open(tmp, "w"), indent=1)
os.replace(tmp, out)
EOF
