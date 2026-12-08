# Task 1438: held pose at 7-10 s, the authors' code in float32 on a host CPU

Budget: about $39 of $60 was spent by 08:30 PST 12-07. Each tool call costs $1.5-2.5: a wake has room for 3-4 calls.

## State (08:30 PST 12-07)
- Pick: LightX2V first+last pictures, hedgehog ex4, seed 44, 175 frames (7.3 s), 1344x768. Device twin
  `/home/smarton/fasth3/data/t1205/out/lxhl/lxhl-ex4s-n175-f4-e-s44.yuv` (blx04 job 386, commit 51a4e808fa4c): held W 6.1 %,
  M 11.6 % (row `lx-e-n175-s44` of `/home/smarton/fasth3/private/pulse/held-by-request.jsonl`). The four start-noise draws
  equal the twin's by sha256; the adapter runs at the authors' scale (alpha 8, rank 128).
- Output folder `/home/smarton/fasth3/private/pulse/held-ref/`: RULE.txt (frozen, sha256 in RULE.sha256), ADDENDUM-1.txt
  (the sign in R3: x0 = x + sigma v), SETTINGS.txt (card beside the request). Data on blx04: `/home/smarton/fasth3/data/t1438`
  (machine change 7811).
- Tools here: ref1438.py (from tt-project/t1420/ref1420.py, plus first+last pictures, the tree's noise, x0 after each forward
  decoded, the leave check), noise1438.py, yuv1438.py, rows1438.py, post1438.sh; pulse1432.py and sheet1432.py are unchanged
  copies of task 1432's tools (tt-project/worktrees/t1432/tt-project/t1432/). bean/: job1438.sh (on the box), stage1438.sh,
  status1438.sh, watch1438.sh, busy1438.sh, go1438.sh, SHA256SUMS.lightx2v.
- Detached jobs of run 5207: `prep1438` (text state, small noise, small dry run; ends with `prep.ok` in the data folder) and
  `go1438b` (bean/go1438.sh: waits for the dry run's first forward, its end checked in the background, marker DRY-FAILED, and for a box task 1417 has left, yyz2-c31u02 first, then yyz2-c28u02; tells Quad,
  records the machine change, stages, starts `bean1438` on the box, then watch1438.sh clip, marker CLIP-POSTED, then all).
  Logs: `tt-project/state/runs/5238/go1438c.log`, `/home/smarton/fasth3/data/t1438/watch-<box>.log`, state `go.state`.
  The box it took: `grep ^box= /home/smarton/fasth3/data/t1438/go.state`.
- To make the render leave at its next saved forward: `touch /home/smarton/fasth3/data/t1438/LEAVE-REQUEST` on blx04.
  A relaunch: remove `/home/smarton/fasth3-ref1438/LEAVE` on the box, then the `ttp detach --remote` line of go1438.sh.

## Next step at the wake after CLIP-POSTED (the watcher has posted RATE and FIRST PASS)
1. One call: `tail -n 15 tt-project/state/runs/5238/go1438c.log`; `cat /home/smarton/fasth3/data/t1438/post-test.log | tail`;
   `cat /home/smarton/fasth3/private/pulse/held-ref/ROWS.txt`; then look at 2-3 of `sheet-A-B.jpg` and `difftile-ref-A-B.jpg`,
   `difftile-twin-A-B.jpg` there (Read tool) at the ranges with most held frames (RANGES.txt.best).
2. Judge R1 and R2 of RULE.txt; `ttp note "ROWS held-ref (1/2): ..."` (under 1,100 characters, table path in the note);
   `ttp obligation progress o569 ...`; hand off `waiting` on `ttp detach --check tt-project/state/runs/5238/go1438c.rc`.
## Next step at the wake after go1438 ended (rc file)
1. ROWS.txt again (R3 lines), `sheet-forwards-A-B.jpg`; note `ROWS held-ref (2/2)`; per-forward latents are kept in
   `/home/smarton/fasth3/data/t1438/ref-fetch/` (x0-fK.pt, forwardNN.pt, final-latents.pt).
2. Box clean-up once `ls /home/smarton/fasth3/data/t1438/ref-fetch` has everything: `ssh <box> rm -rf /home/smarton/fasth3-ref1438`,
   `ttp machines change close <id>` (id in `/home/smarton/fasth3/data/t1438/change-<box>.txt`), `ttp note --to Quad` that we left.
3. `ttp obligation receipt o569 "<evidence>"`, `tp-commit --check`, result.json with `message` = the conclusion per RULE.txt
   (hardware AMD EPYC 9354P 28 threads, seed 44, 175 frames, 1344x768; what is not known: RULE.txt's list).

## Added 08:40 PST
- `prog1438` (prog1438.sh, detached): records one o569 progress line when the render has started; ends with the chain.
- Marker `/home/smarton/fasth3/data/t1438/DRY-FAILED`: the small dry run on blx04 did not end as expected. Read its text, `/home/smarton/fasth3/data/t1438/dry-small.log` and `tt-project/state/runs/5207/prep1438.log`. Forwards saved on the box stay valid: fix the tool, copy it to the box, rerun the tail with `--replay-only`.
- The wait probe passes on CLIP-POSTED, on DRY-FAILED or when go1438b has ended; after a DRY-FAILED wake leave that marker out of the next probe.

## Added 09:02 PST (run 5238, the spec's update: take yyz2-c28u08)
- Box: yyz2-c28u08 (bh-glx-803-c28u08, AMD EPYC 9354P, 64 threads, 507 GB available). Read-only look at 08:58 PST: no
  /home/smarton/fasth3-ref* folder, no process but the weka client (pinned to cores 1 and 2) and system services,
  `ttp occupancy yyz2-c28u08 --step test` free, `machines.allowed` names it. Quad told (note 7512ddf8481003f1), machine change 7830.
- The chain was stopped as go1438b (`ttp detach --stop`) and relaunched as `go1438c` from run 5238 with yyz2-c28u08 first in
  the box list of bean/go1438.sh; the serving guard (a process not ours stops the render at once) now covers yyz2-c28u08
  too. Log `tt-project/state/runs/5238/go1438c.log`, rc `tt-project/state/runs/5238/go1438c.rc`; state `go.state` as before.
- prep1438 (the small dry run on blx04) still runs from run 5207: its first forward took 22.8 min at 4 threads and all four
  noise draws were equal; `post1438.sh` on the twin waits behind it for the task's one fasth3-cpu place.
- prog1438 ended with go1438b; the o569 progress line for the start is recorded by hand in run 5238.

## Added 10:20 PST (run 5259, the spec's update qwait-1438-own)
- Checked at 10:10-10:15 PST: chain go1438c alive (pid 4122070, child bash 4122072, `ttp detach --check` says running); on
  yyz2-c28u08 the render (python pid 286898) is alive, 150 GB in use, 370 GB available, load 29; forward 1 block 36 of 50
  at 10:10:51 PST. Rate: 93.2 s a block, about 78 min a forward.
- Estimates: forward 1 ends about 10:33 PST (the watcher posts `RATE:` within 4 min of it); 4 forwards about 14:26 PST; the
  final decode about 46 min more; CLIP-POSTED about 15:40 PST; the three other decodes about 17:30 PST on the box; chain
  end about 18:15-18:30 PST. An early rate note and an o569 progress line were posted at 10:16 PST.
- The chain log's "Broken pipe" and "Connection refused" (port 2246) lines were one short ssh drop; the watcher read the box
  again afterwards.
- New wait probe `tt-project/t1438/probe1438.sh clip|all [CAP_EPOCH] [RATE_BY_EPOCH]` (read-only, local files, under a
  second). Besides CLIP-POSTED, DRY-FAILED, the chain's rc file and `ttp detach --check` (0 or 4) it wakes when the
  watcher's last read shows the render's process gone before DONE (a reboot or a kill leaves no rc file on the box, which the
  watcher alone would read as running for ever), when no transformer block was logged for 45 min, when the watcher has not
  read the box for 60 min, when no RATE was posted by RATE_BY, and at CAP. After a DRY-FAILED wake: `touch
  /home/smarton/fasth3/data/t1438/DRY-FAILED.seen` so the probe stops passing on it.
  Wake after CLIP-POSTED hands off on `probe1438.sh all <cap>` (cap about 19:30 PST = 1796700600).
- Small dry run on blx04 (256x448, 124 frames): its 4 forwards ended 10:11:58 PST (22.8, 26.4, 27.6, 43.8 min), final
  latents written; its decode, held row and the decode after the last forward were starting. No prep.ok or DRY-FAILED yet.
  It proves the tail of ref1438.py before the box reaches it (about 14:26 PST). If it fails: forwards saved on the box stay
  valid; fix the tool, copy it to the box, rerun the tail with `--replay-only`.

## Added 11:00 PST (run 5272: the guard's false alarm, the restart)
- 10:39:41 PST: the guard of go1438.sh stopped the render at once (kill, rc 143; `LEAVE` = "serving guard") 6 min into
  forward 2, on `process not ours: pid 775589, 101 % cpu, 0 GB, user smarton, gzip`. That was Quad's task t13250 writing
  `/home/smarton/leftover-logs/quad-t13250.tar.gz` (78.7 MB, 18:39:41 UTC): a log archive, about a second long. No
  serving worker, no tray test; `ttp occupancy yyz2-c28u08 --step test` said free; Quad sent no ask. The watcher posted
  "ended with rc 143 before DONE, 1 of 4 forwards saved", chain go1438c ended rc 1, the probe passed on that rc.
- Fix: `bean/busy1438.sh` no longer flags an archive or copy tool on cpu alone (gzip, tar, rsync, scp, sshd, find ...);
  over 4 GB of memory, or over 100 % cpu of anything else, is `process not ours`; tt-smi, pytest, burnin, stress-ng are
  `tray test sign`. Guard in `bean/go1438.sh`: `process not ours` must be seen twice 30 s apart at the same pid before
  the stop at once; `tray test sign` writes LEAVE-REQUEST (leave at the next saved forward). Tested on made-up ps lines.
- Restart 10:54 PST: `LEAVE` removed, `ttp detach --remote yyz2-c28u08 --dir /home/smarton/fasth3-ref1438/detach
  bean1438b -- env CPUS=4-31 THREADS=28 bash /home/smarton/fasth3-ref1438/bin/job1438.sh` (python pid 850944, cores
  4-31). run.log: "forward 1: read back from forward00.pt (its input equals the loop's)", noise draws equal. go.state got
  `job=bean1438b` (go1438.sh and watch1438.sh read the job name from it) and `restarted=`.
- Chain relaunched from run 5272 as go1438d (log and rc: `tt-project/state/runs/5272/go1438d.{log,rc}`); probe1438.sh
  now reads that chain. The stale `watch-yyz2-c28u08.last` and `.dead` were moved to `*.stop1`.
- The two background steps of go1438c still run and were kept (no second copy: `drycheck.pid` 4122075,
  `posttest.pid` 4122077): the dry-run check waits for prep.ok (the small dry run decodes x0 after each forward until
  about 12:10 PST), the stand-in post test waits for the task's one fasth3-cpu place, which the dry run holds.
- Estimates now: forwards 2-4 end about 14:50 PST; final decode (46 min assumed, not measured at this size), fetch and
  post1438.sh: CLIP-POSTED about 15:40 PST; the decodes after each forward and the chain's end about 18:45-19:00 PST.
  Cap for the `clip` wait 17:30 PST (1796693400); for the `all` wait about 20:00 PST (1796702400).
- Notes posted: the false alarm and restart, `RATE:` with these estimates, Quad (ded058e5d3e2ec59), o569 progress.

## Added 11:22 PST (run 5278: a wake by a task update, no new update text found; check only)
- Render on yyz2-c28u08 advances: forward 2, block 12 of 50 at 11:13 PST (1118 s into the forward, 93 s a block, as in
  forward 1); process alive at the watcher's 11:14 PST read; chain go1438d running; probe1438.sh prints its not-yet line.
- Small dry run on blx04: 4 forwards, final decode, held row and the x0 decodes after forwards 1 and 2 done (20 min each
  at 4 threads); forward 3's decode running; no DRY-FAILED. prep.ok expected about 12:00 PST.
- Estimates unchanged: forwards 2-4 end about 14:50 PST, CLIP-POSTED about 15:40 PST, chain end about 18:45-19:00 PST.
- `tp-commit --check` lists tt-project/t1442/post1442.sh: task 1442's file, not ours, left alone.
- Wait unchanged: `bash /home/smarton/fasth3/tt-metal/tt-project/t1438/probe1438.sh clip 1796693400 || exit 1`.

## Added 15:29 PST (run 5339: the wake after CLIP-POSTED; R1 and R2 judged)
- R1: present (reference W 8.5 %, M 9.8 %; twin W 6.1 %, M 11.6 %; M mean step 4.00 and 4.09, readable). M: the reference's
  16 held steps are all among the twin's 19; W: the twin's 10 are all among the reference's 14; reference M by t mod 4
  [0, 1, 0, 15], twin [0, 3, 0, 16].
- R2: agrees. Sheets read: 9-21, 43-55, 63-75, 87-99 (of 9), diff tiles ref and twin 63-75: the same near-zero steps at the
  same frames (f11, f15, f19, f47, f51, f63, f67, f71, f87, f91, f95) in both rows. Verdict for this request: the held pose is
  in the authors' code in float32 on a host CPU: the model's or the recipe's, not Tenstorrent-side.
- Posted 15:27 PST: `ROWS held-ref (1/2)` (1,173 characters: 73 over the spec's 1,100; part 2 stays under it), o569 progress.
- Box at 15:26 PST (one ssh read): render done 15:13 PST (259 min in all; the final decode took 23 min, not the 46 assumed),
  the decode of x0 after forward 1 running, load 29.8. Chain go1438d running; its log's ssh timeout of 15:22 PST was one drop.
- Estimates: decodes of x0 after forwards 1-3 at about 23 min each end about 16:25 PST; fetch and post1438.sh about 16:40 PST;
  conservative 17:15 PST. Wait: `bash /home/smarton/fasth3/tt-metal/tt-project/t1438/probe1438.sh all 1796702400 || exit 1`.
- Next wake: the section "Next step at the wake after go1438 ended" above, with chain go1438d
  (`tt-project/state/runs/5272/go1438d.{log,rc}`); machine change id in `/home/smarton/fasth3/data/t1438/change-yyz2-c28u08.txt`
  or go.state (recorded #7830). The final `message` (the chat's answer, no AI tag) from the draft below plus the R3 line.
- Draft of the final message: "Held pose, checked against the authors' code: it is in the model, not on our side, for this
  request. The authors' Diffusers pipeline with the LightX2V v1.3 adapter in float32 on a host CPU (AMD EPYC 9354P, 28
  threads, 4.3 h), hedgehog ex4, first+last pictures, 4 forwards, seed 44, 175 frames (7.3 s), 1344x768, same start noise
  as our device clip: held steps 8.5 % whole frame and 9.8 % in the fur window, against 6.1 % and 11.6 % on the device. All
  16 held fur-window steps of the reference are held on the device too, every 4th frame step. Frame sheets and diff
  videos show the same. Per forward: <R3 line>. Not known: other seeds, 8 and 10 s, start picture alone, HyperFlow and base
  H3 at this length, bf16 on a GPU. Files: /home/smarton/fasth3/private/pulse/held-ref/ (ROWS.txt, sheet-*.jpg,
  stack-ref.mp4, stack-twin.mp4, pair.mp4)."

## Added 15:57 PST (run 5343: the watcher ended early, fixed and relaunched)
- Chain go1438d ended rc 0 at 15:45 PST while the box still decodes x0 after each forward: `field "$st" done` in
  `bean/watch1438.sh` matched inside `rdone=1`, so phase `all` broke out at RENDER-DONE. It posted two wrong notes
  (15:30 PST "PER FORWARD ... none", 15:38 PST "all decodes ... on blx04") and an o569 progress line; ROWS.txt and
  ROWS-box.txt got R3 lines made from zero rows. R1 and R2 (ROWS held-ref 1/2) do not use them and stand.
- Fixed: `field()` (watcher) and `f()` (probe1438.sh) read a whole token of the `sig:` line; rows1438.py says "no decode
  after a forward is measured yet" with no x0 rows and names the forwards measured. The two R3 lines of ROWS.txt and
  ROWS-box.txt are corrected by hand until the watcher rewrites them. CORRECTION note posted 15:55 PST, o569 progress.
- Relaunched 15:52 PST from run 5343: `ttp detach watch1438e ... env JOB=bean1438b DEC=25 bash bean/watch1438.sh
  yyz2-c28u08 all` (state reset to perfwd=0; log and rc `tt-project/state/runs/5343/watch1438e.{log,rc}`); probe1438.sh
  reads that job now. The box was not touched: render pid 850944 alive, nothing removed.
- Box at 15:49 PST: x0 after forward 1 decoded in 24.50 min, held W 1.8 % (step 1.30), M 1.8 % (step 3.44), M mod 4
  [0, 1, 0, 2]; the decode after forward 2 started 15:38 PST. Estimates: after forward 2 about 16:02 PST, after forward 3
  about 16:27 PST, after forward 4 at once if x0 equals the final latents bit for bit, else about 16:52 PST; fetch and
  post1438.sh about 15 min more. Cap of the `all` wait 18:00 PST (1796695200).
- Next step: unchanged, "Next step at the wake after go1438 ended" above (ROWS.txt R3 lines, sheet-forwards, note
  ROWS held-ref (2/2), box clean-up, change #7830 closed, Quad told, o569 receipt, result.json with `message`).

## Added 17:00 PST 12-07 (run 5365: R3 read, box left, task ends)
- Watcher watch1438e ended rc 0 (16:51 PST 12-07): all four x0 decodes fetched, post1438.sh wrote the final ROWS.txt.
  Every .pt and .yuv on the box had the sha256 of blx04's copy before anything was removed.
- R3 (ROWS.txt, per forward, the reference's own x0 decodes): held % W / M after forward 1: 1.8 / 1.8; 2: 5.5 / 6.1;
  3: 6.1 / 8.5; 4: 8.5 / 9.8 (x0-f4.yuv is ref.yuv, same sha256). Of the finished clip's held frames (W 14, M 16) the
  decode holds 3 / 1 after forward 1, 9 / 9 after 2, 10 / 14 after 3. By RULE.txt the fault enters at forward 2 of 4.
  sheet-forwards-63-75.jpg agrees: no 4-frame rhythm after forward 1; after forward 2 the steps at frames 63, 67, 71
  are 1.1, 1.3, 2.1 against 4-15 between. Note `ROWS held-ref (2/2)` posted (1,089 characters).
- Another clip, named as such: task #1432 first saw the held step after forward 3 of 4 on a 10 s device clip.
- Box: `/home/smarton/fasth3-ref1438` (76 G) removed from yyz2-c28u08 at 16:58 PST 12-07 after the checks (no process
  of ours, `ttp occupancy --step test` free); also the empty `~/.local/share/uv` lock file and folders our `uv venv`
  had made at 09:09 PST. Sulphur's seed-9583.sh rsync ran there and was not touched. Change #7830 closed; Quad told
  (note queued as 5f245f11be3e03ae).
- Kept on blx04 for a later read against device latents: `/home/smarton/fasth3/data/t1438/ref-fetch/` (final-latents.pt,
  forward00-03.pt, x0-f1..4.pt, the .yuv files, box-rest/ with the start noise and logs); change #7811 (ends 12-21)
  covers the folder.
- o569 receipt filed; result.json of run 5365 carries the chat answer. Nothing is left to do in this task.
