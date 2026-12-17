# task 2033 notes (PST)
- Code commit 7ad6e17b4574 on this branch: per-forward LoFi key MINIMAX_H3_MM_LOFI_FORWARDS (HyperFlow 8 only). 51 CPU tests pass. Not landed (lands only with a passing arm).
- Job 1 (broker job 362, tag j1, 373 s, RC 0): arms A and P (balanced pins alone), 6 clips each, on yyz2-c21u08 at /mnt/raid/smarton/fasth3-c21u08/t2033/out/j1.
  P is NOT bit-identical to A: mp4, raw sound and ykeys hashes differ on 6 of 6 clips. So P is judged by the full rule (task 2019 RULE.md), not landed as no-risk.
- Clips pulled to /home/smarton/fasth3/data/t2033/out/j1 (detach t2033-pull1); remove from the box after a compare.
- Next: judge P with the t2019 readers kit (paths hard-coded to t2019 dirs; adapt), post 'ROWS hyperflow pins-only' with six hashes.
- Next: build tree-S on box (cp -al tree-4f60c90b109a to $Q/tree-S, replace block/transformer/turbo pipeline files), re-stage run2033-box.sh with stage2033-box.sh (only when no job runs), run S (+S8, SP) via send.sh BROKER_BOX_QUIET=1, post 'ROWS hyperflow schedule' + VERDICT lines.
- 18:45 PST: job 1 pulled to /home/smarton/fasth3/data/t2033/out/j1 and removed from the box. Frame and sound sha256 differ on 6/6 clips (P vs A). A reproduces task 2019's A (sound hash 4c530731149a equal).
- Reading P: detach t2033-chainP (tt-project/t2033/chain2033.sh j1 P): first stage HOLDS both scenes; then VBench device (A logs reused from t2019), then full read (data/t2033/read/TABLE-P.txt).
- tree-S built on box ($Q/tree-S, COMMIT = 7ad6e17b4574), run2033-box.sh re-staged. Next after chainP ends: send job 2 = BROKER_BOX_QUIET=1 send.sh run yyz2-c21u08 2033 j2 570 ... bash $Q/job/run2033-box.sh 570 j2 A:ex4,home:42,43,44:3:noexport S:ex4,home:42,43,44 S8:ex4,home:42,43,44 ; then chain2033.sh j2 S / S8.
