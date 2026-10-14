# t512 notes
- 2026-10-14 14:09 PDT: g15blx02 rebooted, chain (run 1914) lost before any job was submitted (state: e2e.1 refused).
- blx01 setup done: /var/tmp/fasth3/t512/pr at 73feec17564, setup.rc=0 (chain skips setup on rerun).
- blx01 broker recovered (reboot 526, startup 528, fabric-check 529 ok, ltx-host 530-532 ran), but fasth3-box-health
  still says mid-recovery (failed bridge-reset 524, 13:35 PDT): it only clears on a later good health-gate.
  Upstream note b8e3b6edbbfb92fc.
- Relaunched as run 1917 t512-chain3 (resumable); chainlib retries a refused submit every 300 s, 40 times.
- Next: when chain512.done exists, read logs/e2e_job<ID>.log timing section; if ok, step 2 (cherry-pick
  84538e83ee6 + 73feec17564 onto origin/ttp/ltx23-main-pr if still 2981ef5d2a9, ttp push --own --detach), step 3 PR body.
- 2026-10-14 16:29 PDT: g15blx02 rebooted again (third time), chain5 lost while waiting on e2e.2 (never submitted).
  Relaunched as run 1924 t512-chain6 (resumable). blx01 at 16:29 PDT: broker holds device, chip 22 off PCIe (not our job).
