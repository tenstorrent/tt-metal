#!/bin/bash
# sub792.sh: submit the t792 exabox run (fh792.sh on the built tree t764tip), retried every 2 min while the wrapper
# refuses only because another job of ours uses that tree (fh-sync) or nothing can be queued now. Any other refusal
# stops it. After OWN_AFTER tries (about 95 min) it submits on this task's own tree name instead (t792: the wrapper
# then queues a build job first). The run's name goes to t792/exabox.run; with that file present it submits nothing.
# Launch: ttp detach sub792d --idle-ok "waits on the exabox submit lock" -- bash tt-project/t792/sub792.sh
D=/home/smarton/fasth3/tt-metal/tt-project/t792; cd /home/smarton/fasth3/tt-metal || exit 3
[ -s $D/exabox.run ] && { echo "[sub792] already submitted: $(cat $D/exabox.run)"; exit 0; }
for t in $(seq ${TRIES:-90}); do
  tree=t764tip; [ $t -le ${OWN_AFTER:-40} ] || tree=t792
  out=$(ttp lock exabox -- tt-project/exabox/submit.sh tt-project/worktrees/$tree tt-project/t792/fh792.sh --time 10 --repeat 3 \
    --with /home/smarton/fasth3/data/t792/snap/t792-snap.tar --with tt-project/t792/test_t792_host.py \
    --env T792_SHA=7fe27fb96a31 --name t792-vae \
    --purpose "t792 VAE-only decode, one model load: clip assembly after vs beside the decode, idle and loaded host, tile overlap 64 vs 32, 10 s and 6 s" 2>&1 < /dev/null); rc=$?
  echo "[sub792] try $t tree=$tree rc=$rc $(TZ=America/Los_Angeles date '+%m-%d %H:%M PST'): $(echo "$out" | tail -3 | tr '\n' ' ' | cut -c1-400)"
  run=$(echo "$out" | sed -n 's/^run=//p' | head -1)
  if [ -n "$run" ]; then
    echo "$run" > $D/exabox.run; echo "$out" | tail -6
    ttp progress report result --key t792-exabox-submit "exabox run $run submitted on tree $tree" || true; exit 0
  fi
  echo "$out" | grep -qE 'a job of ours uses tree|nothing could be queued now|tree [^ ]* is locked' || [ $rc = 75 ] || { echo "[sub792] refused for another reason: stopped"; echo "$out" | tail -15; exit 2; }
  sleep 120
done
echo "[sub792] gave up after ${TRIES:-90} tries"; exit 1
