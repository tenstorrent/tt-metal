# Task 1854: yyz2-d35u02, copy the results of done tasks 1735/1736/1747/1812 to blx04, then remove them

Continues task 1849 (`tt-project/t1849/NOTES.md`). Lane folder on the box: `/mnt/raid/smarton/fasth3-d35u02`.
Copies on blx04: `/home/smarton/fasth3/data/d35u02-out/` (same relative paths). Times are PST.

## State at 22:50 PST 12-13 (run 7232)

- **t1735: removed** at 22:47 (404 MiB; all 152 files on blx04 with equal sha256). Free on /mnt/raid after: 215246 MiB.
  Ledger 9868 edited (folder gone, `bin/job1735d.sh` stays).
- **Copies running detached** (run folder `tt-project/state/runs/7232`):
  - `copy-mid` (`copy-mid.rc`): the 405 files of `tt-project/t1849/list-mid.txt`, 5.3 GB.
  - `copy-extra` (`copy-extra.rc`): `list-extra.txt`, 28 files: 25 small files task 1849 did not list and the 3
    lofi3456 .yuv (1.08 GB).
  - `copy-extra2`: done rc 0 (`list-extra2.txt`, 22 small files whose same-name twin on blx04 had another hash:
    times.json of 13 arms, inspector yaml, three `done` markers).
  - Both open copies are `ttp copy rsync -a --partial --timeout=180 --files-from=...` with 8 retries 300 s apart, so
    Quad's soft reboot of the box (about 01:00 PST 12-14) only delays them. The copy lane is shared (2000 KB/s, one
    bulk copy at a time across projects): another project's 7 GB copy held it until about 23:20.
  - Wait probe: `tt-project/t1854/wait1854.sh` (exit 0 once both have ended).
- **Hashes of the box files**: `box.sha256` (2269 files = every regular file of out, t1736, t1735, t1812 but the two
  code trees, `t1736/ffmpeg` and 57 .yuv), made by `shabox.sh sha-list.txt box.sha256` at nice 19, idle io.

## Finding: the folders hold more than task 1849's lists

Task 1849 listed 788 files (323 copied + 405 + 60 .yuv). `box-manifest.tsv` (find over the four folders, the two
code trees left out; columns: type, links, size, path, link target) has 2528 regular files. Beyond the lists:
- 1538 other result files (2.3 GiB), most of them `t1736/data` tool outputs. 1513 had a same-name same-size file in
  blx04's result folders (`blx04-cand-map.tsv`: box path, blx04 path; `blx04-cand.sha256`); 1491 of those have the
  same sha256, 22 did not (copied, `list-extra2.txt`); 25 had no twin (copied with `list-extra.txt`).
- `t1736/ffmpeg`: 202 files, 193 MiB, a staged tool (from yyz2-c31u02 through blx04's `rows1700/ffmpeg`,
  `tt-project/t1736/rows1736.sh` line 27), not a result: no copy.
- `t1812/tree-232250cdd29c` and `t1812/tree-7e3cde4ae487`: 2 x 14915 files. Checked by sha256 against
  `git archive` of those commits on blx04: all 29828 files equal; only each tree's `COMMIT` marker is not in git
  (`trees-check.txt`). tree-7e3cde4ae487 has 14893 files hard-linked (count 3) to lane trees that stay: remove
  t1812 with `ALLOW_HL=1`. 18 symlinks, none pointing outside.
- `t1736/data` has 405 symlinks, all into `/mnt/raid/smarton/fasth3-d35u02` (366 into `out/<arm>/frames`, the rest
  inside t1736): remove t1736 with `ALLOW_LINKS=1` (rm removes the links only).

## Step 2, the 60 .yuv frame files (21.5 GB): 57 need no copy, 3 are copied

- No open task reads raw frames of these arms (`ttp task FastH3 list`; only task 1841 names t1735, on another box).
- 54 .yuv of arms stock, sol36, sol36t10, sol46, sol46t10, sol56, sol56t10, sol5d1, sol6, sol6t10, flashon-d35c/p/q
  and t1747-tip: their rows and picture tables are on blx04 (`/home/smarton/fasth3/data/flash-sol`,
  `console-lines`, `private/flash-sol`, `private/console-lines-1213`), their mp4 and json (with `frames_sha256`)
  come with copy-mid. No copy.
- sol6lofi (3 .yuv): each clip json has the same `frames_sha256`, `latent_sha256` and `audio_sha256` as sol6's clip
  of the same seed (task 1736: the LoFi switch changes nothing under Sol's kernels). Duplicates: no copy.
- lofi3456 (3 .yuv, 1.08 GB): frames of its own and only seconds rows on blx04, no picture table. In doubt, keep:
  copied (`list-yuv-lofi.txt`, inside `list-extra.txt`).
So no `out/<arm>/frames` folder is kept on the box.

## Next steps (the wake after both copies end)

1. `cat tt-project/state/runs/7232/copy-mid.rc tt-project/state/runs/7232/copy-extra.rc`: both 0. A copy that ended
   non-zero is started again with the same line (see `detached.json` there; rsync --partial resumes).
2. `tt-project/t1854/precheck1854.sh` (about 1 min; one read-only find on the box, then sha256 on blx04): it must
   end `PRECHECK: pass`: box files unchanged since the manifest, not hashed only ffmpeg and the 57 .yuv, and every
   hashed file on blx04 with equal sha256 (`covered.tsv`, `uncovered.txt` empty). A file in `uncovered.txt`: copy
   it (same rsync line with a new list) and run it again. New files on the box since the manifest (another task
   wrote to `out/`): hash, copy and check them first, or leave their folder.
3. Removals, each `ttp lock --cpu yyz2-d35u02 -- tt-project/t1849/run1849.sh remove <path> [flags]`, with
   L=/mnt/raid/smarton/fasth3-d35u02, then `ttp note "FREED d35u02: <what> <GB>, free now <GB>"`:
   - `$L/t1736 ALLOW_LINKS=1` (3601 MiB)
   - `$L/t1812 ALLOW_HL=1` (624 MiB)
   - `$L/out/<arm>` for each of the 18 folders of the manifest (fl1736-stock, -sol36, -sol36t10, -sol46, -sol46t10,
     -sol56, -sol56t10, -sol5d1, -sol6, -sol6t10, -sol6lofi, -lofi3456, flashon-d35c, flashon-d35p, flashon-d35q,
     t1747-tip, generated, .benchmarks): 25294 MiB together. The empty `out` folder itself stays for the lane's jobs.
     The helper says IN USE while one of our rsync senders still runs: only after both copies ended.
4. Ledger: close 9826 (t1736 folder removed); edit 9810 (results folders out/fl1736-* removed, copies in
   d35u02-out; its job files stay); 9791 stays open; 9867, 9806, 9809, 9827 untouched.
5. `tp-commit` the updated notes; hand off done with the freed GiB and `no_push`.

## State at 00:00 PST 12-14 (run 7259)

- copy-extra ended rc 0 at 23:13 PST. copy-mid (pid 126903, run 7232) was alive at 23:53 PST: 358 of 405 files,
  4.86 of 5.55 GB on blx04, about 1.1-1.5 MB/s, behind no other copy. Nothing was resent.
- Early precheck at 23:55 PST (`precheck-early.out`): box files unchanged since the manifest (2376); 739 copies
  checked, 0 failed; 39 files not yet on blx04 (27 in t1736, 12 in t1812), all 39 in list-mid.txt: copy-mid had not
  brought them yet.
- The rest runs detached as `drive1854` of run 7259 (`drive1854.sh`; log and rc in
  `tt-project/state/runs/7259/drive1854.log` and `.rc`): it waits for copy-mid to end 0, runs the precheck into
  `precheck.out`, removes t1736, t1812 and the 18 out folders with `remove1854.sh` (one helper call per folder,
  output in `remove-<name>.out`), sends the FREED notes, closes ledger entry 9826, edits 9810, writes and commits
  `drive-result.txt`. Its last log line is then `CHAIN DONE: ...`.
- Hand-off of run 7259: waiting on `waitdrive1854.sh`; `finish1854.sh` (on_pass_cmd) writes the done hand-off when
  the chain ended 0.
- If the chain ended non-zero, its log has one `FAIL step <name> (exit N)` line. 20/21: copy-mid did not end 0
  (start it again with its line from runs/7232/detached.json, then the chain). 22: the precheck did not pass (read
  `precheck.out`, `uncovered.txt`, `relist.diff`; never remove a folder with a file that is not on blx04). 23/25: a
  removal stopped (read `rm-<group>.try<N>.log` and `remove-<name>.out`; a folder the helper calls IN USE or KEEP
  stays, say so). 24: a ledger command failed (its text is in `drive1854.sh`; run it by hand). 26: tp-commit failed.
  The chain can be started again (removed folders and finished ledger steps are skipped):
  `ttp detach drive1854b --step none --idle-ok "waits on the box" -- <abs path>/tt-project/t1854/drive1854.sh`.
- When `drive-result.txt` is committed and the log ends with CHAIN DONE, nothing is left for this task.
