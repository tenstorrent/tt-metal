# t1513 notes
- Rule: /home/smarton/fasth3/private/mystic-ref/RULE-1513.txt sha256 d6d56efc8e9b3a0ac3c15499367b2860d7e1e957f179c332b4c8a95a7c570b37 (written 06:06 PST 12-08, before any new clip).
- Jobs: loop1513.sh runs chain1513.sh per arm O,S,SS,SA,SF on the blx04 broker (not before 14:26 UTC); logs loop1513.log, c<arm>.log/.results; out data/t1513/out/<arm>/ (yuv, latent.npy, renders.jsonl).
- Arm O job also decodes the reference latent through our device decode (reflat-decoded-ours.yuv).
- Next: after jobs: CPU decoder swap (authors' fp32 VAE on O latent; Beanfield host if >10 min), post step like t1437/post1437.sh, table, stage split per RULE, ROWS mystic residue note (<1100 chars), result.json.
- 12-08 06:50 PST (run 5646): arm O done (job 125). S, SS, SA, SF still queued behind the users-first hold (ends 07:10 PST at the latest); loop1513.sh (pid 2361741) retries on its own, writes "loop done" in loop1513.log. Beanfield hosts yyz2-d26u02 and d35u08 do not answer (tunnel down); direction A (authors' fp32 VAE on the O latent, ~31 min, 139 GB) needs one of them: check `fasth3-score-bean up` when the arms are done; if still down, say "cannot be told" for the stage split's decoder part. Direction B input: data/t1513/out/O/reflat-decoded-ours.yuv.
- Next: when "loop done": post step (crops 4x at frames 8/24/96 and x8 diffs for every arm, look first), L1/L2 measures, table, note ROWS mystic residue (<1100 chars), result.json.

## 2026-12-08 ~15:05 UTC: direction A set-up
- Arm S = broker job 136 (submitted 14:53 UTC by loop1513.sh); loop continues SS, SA, SF unattended; "loop done" in loop1513.log.
- Direction A on yyz2-d35u08 (idle, own folder /mnt/raid/smarton/fasth3-t1513; do not touch fasth3-dev1452 etc.):
  bf1513fetch.sh (venv, ComfyUI 89f6f3d, video VAE sha 7c1f1314) -> job/fetch.log, fetch.done.
  Input s44.latent5d.npy = unpatchify of arm O seed 44 latent rows[1008:] (scratch/mklat.py; corr 0.9965 with ref p2-latent-video).
  Next: run bf1513decode.py (detached) -> out/A-s44/frames/*.png + decode.done; fetch frames, encode like the reference clip (task 1437 bfenc1437.sh / post1437.sh), measure L1/L2.
