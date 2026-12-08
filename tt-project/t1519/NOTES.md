# Task 1519: ErosMax picture-referenced colour gain on pan clips

Question: does the picture-referenced colour gain (ltx-rt e1004b93bcb6, key
`MINIMAX_H3_CHROMA_PICTURE_REF`, on by default for ErosMax v1t two-pass start-picture
clips at 10 s 1344x768) make the background of clips with a moving camera read or look
worse than the same clip without it?

## Pass lines (written 2026-12-08 10:50 EST, before any clip of this task was opened; never rewritten)

1. Background-stability measure (tool: /home/smarton/fasth3/private/background-stability/TOOL):
   the key-on clip is not worse than its key-off twin by more than two key-off renders of
   one seed (seed 44) differ from each other. Read on swim_mean and on static_frac of the
   clip's own rows (`--one` per clip, and the pair row's ratio_own with the key-off clip in
   the dense place): |key on - key off| <= |key-off render 1 - key-off render 2| of seed 44
   for a miss to be called; "worse" means swim_mean higher or static_frac lower.
2. VBench background consistency: key on within 0.005 of the key-off twin (on - off >= -0.005).
3. By eye on the playable pair (key off left, key on right) and its frame-difference videos:
   no swim, no pulse and no colour step in the key-on clip that the key-off clip does not have.

Verdict: `PAN: holds` only if all three hold on all three seeds (42, 43, 44); otherwise
`PAN: misses <which line>` with the rows. A first-pass miss is reported, never dropped.
A number is quoted only after the difference videos and crops show the same thing.

## Plan (written before the first submit)

- Clips: ErosMax v1t (`/home/sulphur/models/v1/v1t.safetensors`), two passes as served
  (arm 2p: 8 small + 3 full forwards, LCM, learned upscaler), start picture of task 1487's
  pan request (case ex2, `ex2-first.png`, the beach-bar clip), 10 s 1344x768.
  Seeds 42, 43, 44: one clip with the key on (arm 2p) and one with
  `MINIMAX_H3_CHROMA_PICTURE_REF=0` (arm po) from the same noise; a second key-off
  render of seed 44 (the floor). 7 clips.
- Job count: 2 device jobs planned, 3 at most (the third only as the resume of a job that
  was preempted or ran out of its 570 s), each 600 s at most, preemptable, one model load
  per job. About 20 box-minutes planned, 30 at most.
- Box: blx04, through its broker, all clips there (both clips of every pair on the same box).
- Tree: ltx-rt e1004b93bcb6 (the commit that added the gain), on the t1140-land build.
- Driver: task 1482's driver at 4091f610860c with task 1487's two edits (arms 2o and po).

Erratum to line 1 (10:53 EST, still before any clip of this task exists): its last
sentence has the words the wrong way round. Meant, and used: line 1 holds when the key-on
clip is worse than its twin (swim_mean higher, or static_frac lower) by no more than the two
key-off renders of seed 44 differ from each other on the same number; it misses when the
gap in the worse direction is larger than that floor.

## Staging and jobs (about 10:54 EST 12-08, before any clip exists)

- Data folder on blx04: `/home/smarton/fasth3/data/t1519` (ledger entry #8213; `rm -rf` it and close the entry when
  the reads are done). Staged by `prep1519.sh` (through fasth3-cpu): the tree of e1004b93bcb6 (P0C.sha), reflink
  copies of task 1482's caches, the ex2 start picture, `job/drive_t1519p.py` (task 1482's driver at 4091f610860c with
  task 1487's two edits: arms 2o and po) and `job/run1519p.sh`.
- Checks passed on CPU: `armenv1519.py` on both plans (arm po = arm 2p + MINIMAX_H3_CHROMA_PICTURE_REF=0, same seed,
  same start picture, 9 clips, seeds 42, 43, 44); `run1519p.sh v1tp check <plan> -` on both plans ("T1519 check ok",
  build e73131f2687c, file /home/sulphur/models/v1/v1t.safetensors, the as-served load switches); device-lint rc 0.
- Jobs (2 planned, 3 at most, each 600 s at most, preemptable, one model load each):
  - j1 (`spec-j1.txt`), seed 44: key off (first clip after the load, token -w), key on, key off, key off again (-w2).
    Floor = the key-off clip against the key-off clip rendered again (`po-s44` against `po-s44-w2`); the first clip
    after the load is a third key-off render, read beside them and named as the first clip after a load.
  - j2 (`spec-j2.txt`), seeds 42 and 43: key on (first clip after the load, -w), then key on and key off of 42, key
    on and key off of 43. The pairs use the clips without -w.
  - a third job only as the resume of the one that ended with exit 7 (same spec: kept clips are skipped).
- Box: blx04. At about 10:52 EST its broker held sulphur's serving job and two FastH3 jobs queued (154, 155);
  yyz2-d35u08's line was empty, but what is staged there (task 1452) is another driver on another tree commit with
  cold caches for this recipe, so the first job there would be a set-up job, and this task has 3 jobs in all.
  Everything this job needs is warm on blx04, and both clips of every pair come from the same box.
- Chain: `ttp detach chain1519 --idle-ok "waits on the blx04 broker" -- bash tt-project/t1519/chain1519.sh`;
  it writes `chain1519.results` (one line per job), `chain1519.state` and, at its end, `chain1519.done`.
- Clips land in `/home/smarton/fasth3/data/t1519/out/v1tp/` (`<name>.json` record with chroma_log, lossless frames).

## Launch (10:55 EST 12-08) and state at 10:58 EST

- Correction of times: this section's header and the box line first said 11:10 and 11:05 EST; both were
  mis-read clocks. The commits are the record: pass lines ff1f652230ae at 10:47 EST (15:47 UTC), erratum,
  staging and specs b697999916ec at 10:55 EST. The pass-lines header says 10:50 EST; its commit is 10:47 EST.
  No clip of this task existed at either commit (the first job was submitted after both).
- Chain launched 10:55 EST: `ttp detach chain1519 --idle-ok "waits on the blx04 broker" -- bash tt-project/t1519/chain1519.sh`
  (run 5680). Its own log: tt-project/t1519/chain1519.log; one line per finished job in
  tt-project/t1519/chain1519.results; job ids in chain1519.state; chain1519.done holds the worst rc at its end.
- Job 1 of at most 3: blx04 broker job 156 (spec-j1.txt), submitted 10:55:33 EST, queued behind FastH3's
  own 154 (t1510, running) and 155 (t1489). Job 2 (spec-j2.txt) is submitted by the chain after job 156 ends.
- Wait check: `tt-project/harness/bin/ttp detach --check tt-project/state/runs/5680/chain1519.rc`.
- Next step after the chain ends: read chain1519.results (a job exit other than 0 or 7: quote the last 20
  lines and the first error line of /home/smarton/fasth3/data/t1519/out/v1tp/run.last.log), check each
  record's chroma_log (gain used or not, g_0), then `bash tt-project/t1519/read1519.sh` (measures), then the
  eye pass on the pairs and difference videos, then the verdict line here.

## Job 1 done (11:10 EST 12-08)

- blx04 broker job 156 (spec-j1.txt): completed, exit 0, 10:55:33 to 11:10 EST with the queue wait. Four clips of
  seed 44 in /home/smarton/fasth3/data/t1519/out/v1tp/: 2p-s44 (key on), po-s44 (key off), po-s44-w (key off,
  first after load), po-s44-w2 (key off again: the floor render).
- All four records carry 'chroma ramp trim: gain 0.9954 at frame 8 is outside 0.93 to 0.99; ramp kept': the first
  trim (15bb9b9ec960) does nothing on this clip, so the pair differs only by the picture-referenced gain.
- Job 2 of at most 3: broker job 161 (spec-j2.txt), submitted 11:10:32 EST, behind 158 (t1488), 159 (sulphur) and 160 (t1489).
- Measures script: tt-project/t1519/read1519.sh (+ read1519.py), commit 845da3075b3c; outputs under
  /home/smarton/fasth3/private/erosmax-colour/t1519/ (clips/, records.txt, bgstab-one.jsonl, bgstab-pairs.jsonl,
  pairs/, crops/, score.list, ROWS.md, rows.json). Dry-run folders /home/smarton/fasth3/data/t1519/dryrun-in and
  dryrun-out hold no result (made from task 1494's ErosMax v1t mp4s to test the script).
- 11:16 EST: `bash tt-project/t1519/read1519.sh all` started detached on the four seed-44 clips (run 5680,
  read1519a). After job 2: run it again (it skips what exists), then score.list through fasth3-score, then `table`.
