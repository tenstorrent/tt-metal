# task 2033 notes (PST)
- Code commit 7ad6e17b4574 on this branch: per-forward LoFi key MINIMAX_H3_MM_LOFI_FORWARDS (HyperFlow 8 only). 51 CPU tests pass. Not landed (lands only with a passing arm).
- Job 1 (broker job 362, tag j1, 373 s, RC 0): arms A and P (balanced pins alone), 6 clips each, on yyz2-c21u08 at /mnt/raid/smarton/fasth3-c21u08/t2033/out/j1.
  P is NOT bit-identical to A: mp4, raw sound and ykeys hashes differ on 6 of 6 clips. So P is judged by the full rule (task 2019 RULE.md), not landed as no-risk.
- Clips pulled to /home/smarton/fasth3/data/t2033/out/j1 (detach t2033-pull1); remove from the box after a compare.
- Next: judge P with the t2019 readers kit (paths hard-coded to t2019 dirs; adapt), post 'ROWS hyperflow pins-only' with six hashes.
- Next: build tree-S on box (cp -al tree-4f60c90b109a to $Q/tree-S, replace block/transformer/turbo pipeline files), re-stage run2033-box.sh with stage2033-box.sh (only when no job runs), run S (+S8, SP) via send.sh BROKER_BOX_QUIET=1, post 'ROWS hyperflow schedule' + VERDICT lines.
