# Task 1642 notes (Flash 15 s first keyframe: 1c against the author's own clip)

State on 2026-12-09 07:45 EST. Run folder of the first run: tt-project/state/runs/6241.

## Done
- RULE-1c-vs-author.txt (commit e529d1388b6a, sha256 in the .sha256 file beside it). Never rewrite it.
- RULE-camera.txt (commit 758992d8b884): camera read, sign shift in px per seed, author / 1a / 1c, reading only
  (coordinator update of 07:16 EST; measure = task 1623's sign-shift script, copied unchanged into this folder).
- stage1642.sh ran clean (rc 0): a built tt-metal main 87a83b29395d is back on the project host at
  /home/smarton/fasth3/data/t1642/main-87a83b29395d (git worktree of the root repo + task 1452's bundle + sfpi 8.4.0;
  nothing compiled). The tree of tasks 1419/1445/1473 (tt-project/worktrees/t1419-main) had been swept.
- Inputs of the author's rig on the project host, all present: /home/smarton/fasth3/data/t1445/tree-4bf18ea1f153
  (python tree of pshah/hyperflow-flash at 4bf18ea1f153), t1445/jit-a (kernel cache, 3.7 G), t1445/dit_cache-a
  (his converted transformer leaf), t1445/cases.json and frames/, /home/smarton/fasth3/data/flash/fl2va_bf16.
- Same request: the ex4 scene's prompt, chars and sha256 are equal in tt-project/t1526/cases1526.json (task 1573)
  and t1445/cases.json; the start picture has the same sha256.

## Box
The project host (blx04) through its broker. True reason (the spec's "built only on the project host" is outdated,
the build was swept): the author's tree copy, his converted transformer leaf and kernel cache exist only there; the
main build was restaged there in minutes; a lane would need several 570 s jobs only to convert the transformer.

## Arms and data
- 1c = flashon-f1c-r2, 1a = flashoff-f1a-r2: /home/smarton/fasth3/data/t1573/lane-yyz2-c21u08/out/<label>/
- author = label flasha-r1: /home/smarton/fasth3/data/t1642/out/flasha-r1/ (to be rendered)
- cell ex4s-n362-f6-a, seeds 44 42 43. 1c seed 44 noise sha256 video 90d32643..., audio f8dff8c3...

## Next step (exact)
1. Edit runa1642.sh (copy of t1445/runa1445.sh) and drive_flash1642.py (copy of t1445/drive_flash1445.py):
   n362 in the clip regex, own data root /home/smarton/fasth3/data/t1642 for out/tmp/jit-a/dit_cache-a,
   B = the restaged main, MODEL=$LABEL, driver name drive_flash1642.py.
2. spec-a1.txt, blx04-submit.sh (template copy), chain1642.sh (chain_job; up to 4 jobs of 600 s, exit 7 = resume).
3. CPU check (`runa1642.sh ... check`) and collect-only through fasth3-cpu, ttp killscan, device-lint.sh.
4. Change-ledger entry for /home/smarton/fasth3/data/t1642 and the worktree entry; launch the chain with
   `FASTH3_BLX04_REASON=... ttp detach --idle-ok "waits on the blx04 broker" chain1642 -- bash tt-project/t1642/chain1642.sh`.
5. After the clips: valid base (noise sha256 per seed), same take (stills 0/120/240/last + frames PCC >= 0.70) before
   any row, qual1573.sh twice (author base / 1c arm; author base / 1a arm) on yyz2-c31u02 as task 1624 did
   (tt-project/t1624/cpu1624.sh), VBench of the author clips through fasth3-score, pairs + TABLE.txt in
   /home/smarton/fasth3/private/flash/kf15-1c-vs-author/, camera rows, `ttp note "FIRST: ..."`, `ttp note "ROWS camera: ..."`.
