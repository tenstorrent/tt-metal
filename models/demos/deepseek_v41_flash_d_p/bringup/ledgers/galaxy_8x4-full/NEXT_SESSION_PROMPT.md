# Next session (written 2026-12-22 ~17:50 UTC on bh-glx-120-b09u08, hand-off to another machine)

/bringup report on deepseek_v41_flash_d_p galaxy_8x4: you are the OVERSEER on a new node. Check out
dnijemcevic/model_bringup_work1 (origin). Read the last section of
models/demos/deepseek_v41_flash_d_p/bringup/ledgers/galaxy_8x4-full/supervision.md ("hand-off: work moves to another
machine") first: it has the state, the node setup list and the three queued tasks.

Do: box check + node setup (as listed there), then `orchestrator resume --spec <spec> --until HT.1` with
BRINGUP_WEIGHT_CACHE_PUSH=off. Order: TW.1 (model-level top-k determinism, then its gate) -> HR.1 (the accuracy
units HEAD has not run; the owner wants these first) -> HT.1. Arm the watch and a 15-minute heartbeat.

Rules: plain names; measured facts only; no full gate for small changes; test-reviewer before any new or changed
test's gate and any gate list you write; never compare perf across nodes; never re-measure what is measured on the
same code and hardware; do not touch the MoE; no tt-smi -r, no scancel, /data read only; push only to
dnijemcevic/model_bringup_work1 and only on the owner's word. Report every non-model change the same hour.
