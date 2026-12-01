#!/bin/bash
# task #1071's wait: the prompt-encode reuse (MINIMAX_H3_PROMPT_REUSE) that task #1070 carries is on ltx-rt, or
# task #1070 ended without it. Read-only. Exit 0 once the wait is over, 1 while it is not.
root=/home/smarton/fasth3/tt-metal
file=models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3.py
tip=$(timeout 30 git -C "$root" ls-remote origin refs/heads/ltx-rt 2>/dev/null | cut -f1)
if [ -n "$tip" ] && git -C "$root" cat-file -e "$tip^{commit}" 2>/dev/null &&
    git -C "$root" grep -q MINIMAX_H3_PROMPT_REUSE "$tip" -- "$file"; then
    echo "over: the reuse is on ltx-rt at ${tip:0:12}"
    exit 0
fi
status=$(ttp task FastH3 show 1070 2>/dev/null | sed -n 's/^kind:.*status: \([a-z_]*\).*/\1/p' | head -1)
pending=$(python3 - "$root/tt-project/state/pushes" <<'PY'
import glob, json, sys
n = 0
for path in glob.glob(sys.argv[1] + "/t1070-*.json"):
    try:
        n += "ended" not in json.load(open(path))
    except (OSError, ValueError):
        n += 1
print(n)
PY
)
case "$status" in
done | failed | blocked | needs_review)
    if [ "$pending" = 0 ]; then
        echo "over: task #1070 is $status and the reuse is not on ltx-rt"
        exit 0
    fi
    ;;
esac
echo "not yet: the reuse is not on ltx-rt (tip ${tip:0:12}), task #1070 is ${status:-unknown}, $pending push of it pending"
exit 1
