#!/bin/bash
# sub847.sh: submit task #847's one profile job (exa-small.sh) once tree t847 exists on exabox. The first sync of
# a new tree (git worktree add on the login node's /data) took over 10 min on 11-27 and outlived the first submit
# call, so this waits for that sync to end (one read-only check a minute, at most 25) and then submits.
# Run detached from the project root: ttp detach <name> --idle-ok "waits on the exabox login node" -- bash tt-project/t847/sub847.sh
ROOT=/home/smarton/fasth3/tt-metal; cd $ROOT || exit 5
ready='test -s /data/smarton/fasth3/trees/.t847.want && flock -n /data/smarton/fasth3/trees/.t847.lock true'  # the sync holds that lock while it runs
ok=0
for i in $(seq 25); do
  if ttp lock exabox -- tt-project/harness/bin/fasth3-exabox-conn ssh "$ready"; then ok=1; break; fi
  echo "[sub847] $(TZ=America/Los_Angeles date '+%H:%M PST') tree t847 not synced yet (check $i)"; sleep 60
done
[ $ok = 1 ] || { echo "[sub847] tree t847 still not synced after 25 checks: nothing submitted"; exit 4; }
exec timeout 420 tt-project/exabox/submit.sh $ROOT/tt-project/worktrees/t847 tt-project/t847/exa-small.sh \
  --with tt-project/t847/test_t847_small.py --with tt-project/t847/sum847.py --env FH_SHARE_KERNELS=auto \
  --node auto --share-build --time 12 --name exa-small-t847 \
  --purpose "t847: device profile of the small H3 step kernels at 9216 rows (item 2 of #806)"
