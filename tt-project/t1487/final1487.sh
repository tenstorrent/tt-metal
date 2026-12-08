#!/bin/bash
# final1487.sh: end steps of task 1487 once step1487.sh printed LANDED (both commits on ltx-rt, both note sets sent).
# Safe to run twice. It commits the sent records, records obligation o599's receipt (the claim "neither trim is on
# ltx-rt yet"), removes the two land worktrees (never forced) and prints tp-commit --check.
# Then: python3 -I tt-project/t1487/done1487.py writes the done hand-off (read its message once before ending).
# The data folder /home/smarton/fasth3/data/t1487 and ledger entries 8154 and 8155 were closed in run 5601.
D=$(cd "$(dirname "$0")" && pwd); W=$(cd "$D/../.." && pwd); ROOT=/home/smarton/fasth3/tt-metal
TTP=$ROOT/tt-project/harness/bin/ttp
[ -n "$TTP_RUN_DIR" ] || { echo "no \$TTP_RUN_DIR: run this from a worker run"; exit 6; }
grep -q '^obligation ' $D/notes2.sent 2>/dev/null || { echo "the second commit's notes are not sent: run step1487.sh first"; exit 4; }
cd "$W" || exit 6
if ! grep -q '^o599 ' $D/notes2.sent; then
  out=$($TTP obligation --task 1487 receipt o599 "task 1487: both trims are on ltx-rt (subjects of 15bb9b9ec960 and e1004b93bcb6 on origin/ltx-rt); the chat answer is this task's done hand-off" 2>&1) \
    && echo "o599 $out" | tr '\n' ' ' | sed 's/$/\n/' >> $D/notes2.sent || echo "o599 receipt not recorded: $out"
fi
git add tt-project/t1487/notes2.sent tt-project/t1487/push2.marker tt-project/t1487/vbench.line 2>/dev/null
git diff --cached --quiet || git commit -q -m "t1487 notes: push 2 landed, its notes are sent

Co-Authored-By: Claude <noreply@anthropic.com>" 2>&1 | grep -v 'Skipped\|Passed\|hook id' | tail -3
git status --short | grep -q . && { git add tt-project/t1487 NOTES.md; git commit -q -m "t1487 notes: sent records (after the hook's whitespace fix)

Co-Authored-By: Claude <noreply@anthropic.com>" 2>&1 | grep -v 'Skipped\|Passed\|hook id' | tail -3; }
for w in t1487-land t1487-p0c; do
  [ -d $ROOT/tt-project/worktrees/$w ] || continue
  git worktree remove $ROOT/tt-project/worktrees/$w && echo "worktree $w removed" || echo "worktree $w kept (see the line above)"
done
echo "tp-commit --check:"; $ROOT/tt-project/harness/bin/tp-commit --check 2>&1 | tail -5
echo "task branch head: $(git log -1 --format=%h); status: $(git status --short | wc -l) changed files"
