#!/usr/bin/env bash
# t1913: starts the landing of 866e64f2e43c once `ttp checks` passed on it (the wait's on_pass_cmd; also fine by hand).
# The worktree sits on the land branch since the checks started; this starts `ttp push --detach` there and stays on it
# (switch back to the task branch only after the push ended). Log: $LOG (the push marker and its --result probe are in it). Starts nothing when the checks
# did not pass, the head is not the landing head, the tree is not clean or a push was started already.
set -u
TTP=/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp
RUN=/home/smarton/fasth3/tt-metal/tt-project/state/runs/7509
W=/home/smarton/fasth3/tt-metal/tt-project/worktrees/t1913
HEAD_WANT=866e64f2e43c12883bf2a009c649199ad32d643f
LAND=ttp/t1913-land-the-voice-encoder-s-one-matmul-prog-land
TASK=ttp/t1913-land-the-voice-encoder-s-one-matmul-prog
LOG=$RUN/t1913-push.log
exec >> "$LOG" 2>&1
echo "== push.sh $(date -u +%FT%TZ)"
[ -e "$RUN/t1913-push.started" ] && { echo "a push was started already"; exit 0; }
"$TTP" checks --result "$RUN" --passed | tail -n 2 | cut -c1-300
[ "${PIPESTATUS[0]}" = 0 ] || { echo "checks did not pass: no push"; exit 3; }
cd "$W" || exit 2
[ "$(git branch --show-current)" = "$LAND" ] || git switch -q "$LAND" || exit 2
[ "$(git rev-parse HEAD)" = "$HEAD_WANT" ] || { echo "HEAD is not $HEAD_WANT"; exit 3; }
[ -z "$(git status --porcelain)" ] || { echo "worktree not clean"; git status --short | head -5; exit 3; }
git fetch -q origin ltx-rt; echo "ltx-rt tip $(git rev-parse --short=12 origin/ltx-rt)"
timeout 240 "$TTP" push --detach; rc=$?
echo "push --detach rc $rc"
[ $rc = 0 ] && : > "$RUN/t1913-push.started"
# stay on the land branch: the detached push reads the worktree head until it ends (the first try switched back and was refused)
exit $rc
