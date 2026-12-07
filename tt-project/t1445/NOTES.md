# Task #1445 notes (HyperFlow Flash quality)

Times in PST (host clock is UTC). Data: /home/smarton/fasth3/data/t1445 (ledger #7878). Rule: /home/smarton/fasth3/private/flash/RULE.txt.

## State at 11:30 PST 12-07
- Arm A rig committed (b436b97f7430): drive_flash1445.py, runa1445.sh, chain1445.sh, blx04-submit.sh.
- Chain `flashA1` (label flasha1) launched with ttp detach; blx04 job 623 accepted 11:15:12 PST, not started at 11:30 PST
  (in line behind other tenants). Plan: warm-up + hedgehog stream request seeds 44, 42, 43 at 6 forwards, warm-up +
  tracking shot seed 44. A cold job most likely ends with exit 7 and no clip (the Flash leaf is converted and written
  first); the chain then submits the next job itself (up to 3).
- Chain files: tt-project/t1445/flashA1.results (one line per job), tt-project/state/runs/<run>/flashA1.log and .rc.
  Job log: /home/smarton/fasth3/data/t1445/out/flasha1/batch/run.last.log (tail -c only). Clip records:
  /home/smarton/fasth3/data/t1445/out/flasha1/flashA-<token>.json (call_s, step_t, marks, noise and latent hashes).
- Post step written, not yet run on a clip: `tt-project/t1445/post1445.sh flasha1` (CPU only; exports, diff videos,
  pages, measures, sheets, CRISP-*.txt, BG-*.txt, ROWS.txt through rows1445.py) into /home/smarton/fasth3/data/t1445/post.
  Served rows are read from /home/smarton/fasth3/data/t1429/post (read only).

## Next steps, in order
1. When flashA1 has clips: run `ttp detach post-a1 -- tt-project/t1445/post1445.sh flasha1`, look at the pages and
   sheets first, then post `ROWS flash as-is` with device seconds (call_s of the non-first clips), the gap to 8.0 s and
   `du -sh` of the data folder. Note the time the first clip was read. Delete the .yuv of clips whose rows are written
   (keep the 4 s ones until task #1446 has read them).
2. Chain flashA2: `tt-project/t1445/chain1445.sh flashA2 flasha2 "wmos-n243-f6-t-s42,mos-n243-f6-t-s42,mos-n243-f6-t-s43,wex4s-n243-f6-a-s44,ex4s-n243-f6-a-s44,wex4s-n107-f6-a-s44,ex4s-n107-f6-a-s44,ex4s-n107-f6-a-s42,ex4s-n107-f6-a-s43" - 3`
   (ttp detach flashA2 --idle-ok "waits on the blx04 broker"). The minute the 4 s clips are exported: note
   `flash twins: <clips and start-noise records>` for task #1446 (noise under out/<label>/noise/).
3. Chain flashA3: grids f4 and f8 on seed 44, stream request and tracking shot, each kind after its `w` clip.
4. Port arms S and O once task #1444 names its head (`ttp task FastH3 show 1444`): own detached worktree, own run
   script and label case in chain1445.sh (temp file + mv). Then fourway-4s, vbench-audio (fasth3-score --list), verdict.
5. Model card of VideoRebirthAI/hyperflow-h3-flash: settings beside what we run (not read yet).

## Known traps
- steps1429.py reads sound from `<name>.aud.npy`; the driver writes `<name>.audio.npy`: post1445.sh links one to the other.
- Served tracking shot exists on seed 44 only: seeds 42, 43 are set beside that one (measures, not pixels).
- The weights folder holds the authors' python file: never imported here (safetensors only, through the branch's loader).
