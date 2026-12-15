# task 1937: yyz2-c21u08 data disk, FastH3's stale data out until /mnt/raid has 200 G free

Order: message id 6345 (owner's agent, 13:31 PST 12-15). Run 7696 started 13:50 PST. no_push.
Box paths: T=/mnt/raid/smarton/fasth3-c21u08 (FastH3's lane folder). Times here are PST.

## State at 14:10 PST
- Free on /mnt/raid: 33 G at 13:31, 62 G at 13:51, 83 G at 13:54-14:05 (others freed that, not this task). Need 117 G more.
- Sizing done 13:52 PST: `sizing/du-*.txt` (MiB, depth 3), `du-box.sh` made them.
- Keep list on the box: only /mnt/raid/smarton/fasth3-t1936/KEEP.txt (copy `sizing/keep-lists-1405.txt`): it keeps
  build-f1d42f712847 and tree-ba296b215de6, so those are NOT class A. Read KEEP.txt again before each class (rm1937.sh does it per path).
- /mnt/raid is noatime: atime proves nothing; proofs come from records (ledger, task state, job scripts).
- Nothing removed yet.

## Scripts (run from the project root)
- `chk1937.sh`: read-only check of message id 5106: `ssh yyz2-c21u08 bash -s -- <path>... < tt-project/t1937/chk1937.sh`
- `rm1937.sh`: the removal with its guards (keep list, KEEP.txt, foreign files, mount points, open files), nice 19 idle io.
- `run-rm.sh <tag> <path>...`: wrapper: refuses when a process command line names a path, logs to `removed-<tag>.log`.

## Class A (checked `CHK ok`, sizing/chk-classA.txt), about 12 G
T/build-ee42344e8464 2,065 MiB (task 1686 done, ledger 8828) | T/t1686/cache/jit-ee42344e8464 2,463 | T/cache/jit_prof1637 3,026 (task 1637 done)
| T/t1758/cache 3,012 | T/t1758/build 1,380 (hard links: frees less) (task 1758 done) | T/tmp/stagebuild-ee42344e8464 1.

## Class B candidates (need size + sha256 equal on blx04, from hash lists on record)
T/t1686/out 13 G, T/out 9.6 G, T/t1757/out 5 G, fasth3-t1792/dev-out 4.6 G, T/t1700/out 4.4 G, T/cpu1917 ref output 3.8 G, T/t1712/out 3 G, T/t1693/out 2.8 G.

## Class C candidates
- T/models/minimax-h3/transformer_ref 62 G: the ref2va transformer (not a duplicate of transformer: other sha256). No open task loads it
  (1936's KEEP names transformer/config.json only; 1895's ref1517.py skips it; 1841 done). T/t1707/fetch-ref.log: SHA_OK against blx04's list,
  fetched from public Hugging Face MiniMaxAI/MiniMax-H3 in 65 s + 3 min check. Remake about 5 min, no device job. Ledger 9660.
- turbo v1.2 adapter 1.38 G, T/t924/weights 6.2 G, T/cpu1917/dl-lx 1.3 G, fasth3-t1735/dl-whisper 1.5 G, T/t1712/pack 7.5 G, T/uv-cache 3.3 G, fasth3-t1792/uv-cache 1.1 G: each needs its proof.

## Arithmetic
83 + A 12 + C about 80 = about 175 G: B must add 25 G proven, else class D / a ROWS note with the table for the coordinator.

## Exact next step
1. `tt-project/t1937/run-rm.sh A <the six class A paths>`; read df; ROWS note; ledger 8828 closed without its undo (8827: edit text if part gone).
2. Class C transformer_ref (largest, proof on record), then B by hash lists, then the small C items; stop at 200 G.
3. TABLE.md, final ROWS note, tp-commit, result.json in the run folder (cells: sizing, class-a, class-b, class-c, class-d, free-200).

## State of 14:21 PST (after the 4th compaction)

- Class A done 14:10 PST: 11.4 G freed (removed-A.log), free 96,448 MiB (94.2 G). Ledger 8828 closed, undo not run. ROWS note sent.
- Class B: 756 name+size pairs box/blx04 = 27.9 G (sizing/B/pairs.tsv, match1937.py). sha256 of both sides done
  (sizing/B/sha-box.txt 756 lines, sha-host.txt 755 lines). Next: join through pairs.tsv, remove only box files whose
  sha256 equals the blx04 copy (run-rm.sh B <paths>), ROWS note.
- Class C: models/minimax-h3/transformer_ref (61.7 G, the ref2va transformer, not a duplicate of transformer):
  14 LFS files equal in sha256 (box list in/SHA256SUMS.minimax-h3) and size (files on disk) to public
  MiniMaxAI/MiniMax-H3 at 12253298adb8 (sizing/C/ref-hf.txt, ref-box.txt), 2 json files equal in size;
  blx04 also has /home/smarton/models/minimax-h3/transformer_ref. No open task loads it on the box, no KEEP.txt names it.
  Next: chk1937.sh on it, run-rm.sh C, edit ledger 9660 (t1707 folder stays), ROWS note.
- Then, until df shows 204,800 MiB: uv-caches, fasth3-t1735 (venv, dl-whisper), t1758/vbcache, turbo v1.2 adapter,
  t924/weights, cpu1917/dl-lx, each with its proof; else class D list with remake cost.
- Then TABLE.md, final ROWS note, obligation o950 receipt, result.json (no_push).

## State of 14:32 PST (after the 5th compaction): classes A, B and C done, goal met
- Free on /mnt/raid (MiB, df): 84,823 before my first removal (14:10 PST; 33 G at the order of 13:31 PST) ->
  96,448 after class A -> 193,009 after class B (14:24:50 PST) -> 248,577 (242.8 G) after class C (14:27:11 PST).
  Others freed about 71-73 G between 14:10 and 14:22 PST (not mine, who is not established); a writer takes about
  3 G a minute since 14:25 PST (probably task 1936's 40 G download, not verified).
- Class A: 11,625 MiB, removed-A.log. Class B: 754 files, 26,278 MiB, removed-B.log, proof sizing/B/proven.tsv
  (size and sha256 equal on blx04). Class C: models/minimax-h3/transformer_ref, 62,687 MiB by df, removed-C.log,
  proof sizing/C/ref-box.txt against ref-hf.txt (public MiniMaxAI/MiniMax-H3 at 12253298adb8), copy on blx04 too.
  Class D: not needed.
- Ledger: 8828 closed (undo not run). Texts of 9660, 8515, 8827, 8987, 9086, 9699, 9777 rewritten in full
  (ledger-edit2.py; the ledger keeps 300 characters of a text, so ledger-edit.py's appended text was cut).
  The texts before the edits: sizing/ledger-list-1355.txt.
- Notes sent: class A, class B. Left: class C note, final df, TABLE.md, commit, `tp-commit --check`,
  `ttp obligation receipt o950`, result.json (status done, no_push, cells sizing class-a class-b class-c free-200,
  cells_unrunnable class-d).

## State of 14:45 PST (run 7696)
- Mistake found and repaired: class A had removed L/t1758/build and L/t1758/cache, which harness bin/fasth3-score-device
  (task 1855's device route of the scorer) reads through t1758/drv/box1758.sh. restore1758.sh (detached job t1937-asm2)
  ran box1758.sh asm: `ASM_OK build files=28352 ... sha256 all equal`, `RESTORE_END rc=0 build=yes marker=yes` at
  14:41:42 PST (restore1758.log). The kernel cache t1758/cache/jit is made again by the next device scoring job.
- Coordinator's update of 14:36 PST: target is 200 G free with task 1936's files on the disk; no class D; if under
  200 G after the leaf, send the class D list and wait. Sent as a ROWS note at 14:41 PST (options in TABLE.md, last
  section). df 14:42 PST: 241,819 MiB free; less the 41 G leaf: 195-198 G.
- Ledger: 8507, 9949, 10678, 10727 edited (ledger-edit3.py); with 9660, 8515, 8827, 8987, 9086, 9699, 9777 and the
  ended 8828 that is all of them.
- Order o948 (ErosMax fast teeth and lips) is task 1936's: nothing in this task changes for it.
- Left: the coordinator's word on the options; end note; `ttp obligation receipt o950`; result.json.

## State of 14:48 PST (run 7696): handed off `waiting`
- End notes sent 14:45 PST (two ROWS notes). df 14:44 PST: 240,509 MiB free (234.9 G) with task 1936's raw file
  (37.5 GiB) on the disk; its leaf of about 41 G is not written yet (3 transformer leaves in cache/dit). With it:
  194-198 G, so 2-6 G under the 200 G of the coordinator's reading (update of 14:36 PST).
- Options sent to the coordinator 14:41 PST (TABLE.md, last section); none taken; no answer by 14:49 PST.
- Wait: probe1937.sh (a fourth leaf on the disk and quiet for 5 min, or 16:30 PST).
- Exact next step on the wake: `ssh yyz2-c21u08 'df -BM --output=avail /mnt/raid | tail -1'`.
  204,800 MiB or more with the leaf there: add the row to TABLE.md, note, hand off done.
  Less: do only what a coordinator update names (option 1 is `fasth3-t1936/v1t.safetensors`, which task 1936's
  KEEP.txt protects until that task or the coordinator says it may go; removal through rm1937.sh / rmfiles1937.sh
  with the checks of message id 5106, path printed first, nice 19, ledger text after). No word: hand off done with
  the row and the open options; remove nothing.
- Nothing of this task runs on the box (pgrep count 0 at 14:44 PST); detached jobs all ended (t1937-asm2 rc 0).
- Times corrected at 14:49 PST: this section was first headed 14:52 PST by mistake (the clock read 14:48 PST); the
  end notes went out at 14:45 PST. The o950 receipt text says 14:47 PST for them: 14:45 PST is right.
- df 14:48 PST: 240,235 MiB free (234.6 G), 74 % used; probe rc 1 (3 leaves).

## Run 7708, 15:02-15:35 PST: step E (the coordinator's decision of 15:00 PST), DONE
Decision: take options 3 and 4 (fasth3-t1735; inside the lane folder cpu1917/dl-lx and the turbo v1.2 adapter), not
option 2 (t924/weights), not option 1 (task 1936's raw file: that task removes it itself); then the end note and
hand off done, without waiting for the leaf.
- Proofs: sizing/E/box-check.txt (mounts, open files, kit scripts, sha256 of the v1.2 adapter, link counts of the
  uv-caches), sizing/E/chk.txt (chk1937.sh: all 8 paths ok, notours=0 mounts=0 open=0).
- fasth3-t1735: its 59 small files (set, proof-t1806, scripts; 26 MB) copied to blx04
  /home/smarton/fasth3/data/t1937/t1735-small first, sha256 equal (sizing/E/small-host.sha = small-box.sha).
  The link ran at about 33 KB/s: two rsync calls timed out, the third finished the one missing file.
  yyz2-c31u02 (the measure's original) was not contacted: Quad had it 15:00-15:45 PST.
- Batch E 15:17:51-15:17:58 PST (removed-E.log): venv 1,568 MiB, dl-whisper 1,458, dl-ecapa 85, set 21, proof-t1806 2,
  scripts, hf-home; v1.2 adapter 1,319 MiB. Then rmdir of the empty fasth3-t1735. 4,449 MiB by df.
- cpu1917/dl-lx gave nothing: its one large file went in class B at 14:24 PST (proven.tsv line 613). The 14:41 PST
  options table counted it twice; said in the end note, TABLE.md and the hand-off. cpu1917/weights-lxr.safetensors is
  a dangling link since class B (ledger 10678 says so now).
- df: 196,342 MiB before E (task 1936's leaf, 39,543 MiB, written 15:03-15:17), 200,718 MiB at 15:18:13 PST,
  200,171 MiB at 15:20 PST. 200 G = 204,800 MiB: 4.5 G short until task 1936 removes its raw file (37.5 G).
- End note filed 15:20:05 PST (end-note-1518.txt). Ledger (ledger-edit4.py): 10112 ended, undo not run; 9936 and 10678
  rewritten; 10727 unchanged. Note to sulphur 2ad99eebd9eb4a8f: the copy of the voice-likeness measure on
  yyz2-c21u08 is gone, the original is on yyz2-c31u02.
- Measured for a follow-up, nothing removed: 15 old trees on the lane hold 3,962 MiB, 2,892 MiB of it in files with
  link count 1; uv-caches would free only 0.3 G.
- Updates of 15:14 and 15:22 PST (order o948, messages 6367 and 6373) are for task 1936: nothing changed here.
Next step: none for this task. The coordinator reads the disk after task 1936 removes its raw file.
