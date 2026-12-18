#!/bin/bash
# commit.sh "<msg>" <paths...>: commit exactly <paths>, safely while other agents edit the same checkout.
#
# The git pre-commit hook (pre-commit framework) stashes *all* unstaged changes of the checkout while the hooks run
# and restores them afterwards; with several agents editing at once, edits made during that window (or a failed
# restore) were lost. So: run the same hooks ourselves with `pre-commit run --files <paths>` (no stash in that mode),
# re-run until they stop rewriting files, then commit only <paths> with the hook already applied (--no-verify skips
# only the second, stashing invocation of the same hooks). Commits are serialized with flock.
msg="$1"; shift
cd "$(git rev-parse --show-toplevel)"
exec 9>.git/qwen4-commit.lock
flock 9
PC=python_env/bin/pre-commit
ok=0
for i in 1 2 3 4; do
  while [ -e .git/index.lock ]; do sleep 1; done
  git add -- "$@" >/dev/null 2>&1
  [ -x "$PC" ] || { ok=1; break; }
  "$PC" run --files "$@" >/tmp/qwen4-precommit.$$.log 2>&1 && { ok=1; break; }   # hooks may rewrite: re-add, rerun
done
if [ $ok = 0 ]; then
  echo "pre-commit hooks fail on these files:"; grep -B2 -A12 "Failed" /tmp/qwen4-precommit.$$.log | head -40
  rm -f /tmp/qwen4-precommit.$$.log; exit 1
fi
rm -f /tmp/qwen4-precommit.$$.log
for i in $(seq 1 30); do
  while [ -e .git/index.lock ]; do sleep 1; done
  git add -- "$@" >/dev/null 2>&1
  if git diff --cached --quiet -- "$@"; then echo "nothing to commit"; exit 0; fi
  git commit -q --no-verify -m "$msg" -- "$@" >/dev/null 2>&1 && { git log --oneline -1; exit 0; }
  sleep 1
done
echo "commit failed"; exit 1
