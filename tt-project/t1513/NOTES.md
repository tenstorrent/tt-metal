# t1513 notes
- Rule: /home/smarton/fasth3/private/mystic-ref/RULE-1513.txt sha256 d6d56efc8e9b3a0ac3c15499367b2860d7e1e957f179c332b4c8a95a7c570b37 (written 06:06 PST 12-08, before any new clip).
- Jobs: loop1513.sh runs chain1513.sh per arm O,S,SS,SA,SF on the blx04 broker (not before 14:26 UTC); logs loop1513.log, c<arm>.log/.results; out data/t1513/out/<arm>/ (yuv, latent.npy, renders.jsonl).
- Arm O job also decodes the reference latent through our device decode (reflat-decoded-ours.yuv).
- Next: after jobs: CPU decoder swap (authors' fp32 VAE on O latent; Beanfield host if >10 min), post step like t1437/post1437.sh, table, stage split per RULE, ROWS mystic residue note (<1100 chars), result.json.
