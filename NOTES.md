# Task 1709 notes

## STATE 23:50 PST 12-12 (run 6831): DONE, hand-off written

- post1709c finished rc=0: `/home/smarton/fasth3/data/t1709/post1709.result` reads landed a23a4f6660ac, tip job 723 PASS
  (rows `/home/smarton/fasth3/data/tipjobs/a23a4f6660acccb972006c2694f8af853f1eab36.md`: 2 clips equal by bytes with job
  621's cut arm, 1 encoder load line, second clip 13.073 s, clean close), serve line moved 23:44 PST (backup
  `.bak-1212e`), reply to sulphur sent and read (note 234d6ca06782bb1d). origin/ltx-rt tip = a23a4f6660ac.
- New test on base a03c58046a92 (the test file of a23a4f6660ac over the base tree, CPU, build 7521c0d87053):
  `pytest models/tt_dit/tests/models/minimax_h3/test_transformer_switch_minimax_h3.py -k test_audio_encoder_beside_a_kept_vae_loads_once`
  = 1 failed (`[None-False]`), 2 passed; on head 3 passed. Log `tt-project/state/runs/6831/out/clip-1.log`.
- Receipts filed for o671 and o674 (task 1709's part). No `fasth3-gap-row` (row `ref2va-setup` holds task 966's entry).
- Ledger: 9701 (blx04 folder `/home/smarton/fasth3/data/t1709`, ends 12-19) and 9769 (yyz2-d30u08 lane folder) stay open
  until they expire; 9720 (f201) closed.
- Not done, said in the hand-off: no ErosMax audio-ref pair; kept encoder off on the quad (follow-up); the video
  reference encoder is still evicted; no memory fallback (the memory row shows room).
- Follow-ups in result.json of run 6831: the quad, the upstream worktree-removal fault, the ErosMax pair.
- Nothing left for this task.

## STATE 23:45 PST 12-12 (run 6828): a23a4f6660ac is on ltx-rt since 23:39 PST; the tip job runs

- The 23:32 PST push (marker `tt-project/state/pushes/t1709-20261213-073258-1440313`, started by `land1709.sh`) failed
  its checks with exit 4: 111 `FileNotFoundError` in `ltx-unit-tests.sh`, because the daemon's workspace set-up for the
  23:35 PST wake ran `git worktree remove --force --force` on this worktree under it (daemon log 2026-12-13T07:34:20).
  No code fault. `post1709b` then ended "no landing" (it also probed the push with a bare marker name, rc 2).
- Run 6828 pushed again at 23:37 PST (`ttp push --detach` from the land branch, tip unchanged a03c58046a92):
  marker `tt-project/state/pushes/t1709-20261213-073746-2142013.json`, "pushed a23a4f6660ac... to origin/ltx-rt".
- `$D/post1709c.sh <marker>` (a copy of post1709.sh that reads git from the project root and stops when the push ends
  without landing) runs detached as `post1709c` in run 6828: landed note sent 23:39 PST (`$Q/post1709.noted`), tip job
  723 on blx04 submitted 23:39:45 PST (`$Q/chain-tip.state`, `$Q/chain-tip.log`); then the serve line and the answer to
  sulphur as in the section below; one line in `$Q/post1709.result`.
- Left for the hand-off: read `$Q/post1709.result`; obligation receipts o671 and o674; close ledger 9720; the chat message.
- Upstream fault to file: a wake's workspace set-up removes a task's worktree while a detached `ttp push` of that task
  still runs its checks in it.

## STATE 23:40 PST 12-12 (hand-off of run 6820): everything after the switch tests runs model-free

`Q=/home/smarton/fasth3/data/t1709`, `D=$Q/job`, `R0=tt-project/state/runs/6784`, `R=tt-project/state/runs/6820`.

- Updates of 22:48, 23:05 and 23:22 PST acked. Switch tests stay on blx04: task switch passed (job 710, 426.5 s);
  the weights switch is job 714, first in blx04's queue at 23:29 PST. yyz2-d35u02 only if a switch job is still owed
  after 00:30 PST with no turn (23:05 PST update: untimed warm-up first, `ttp lock yyz2-d35u02`, body 570 s at most).
- Chain: `chain1709q` (run 6784) ends -> `land1709w` runs `$D/land1709.sh` (pushes a23a4f6660ac with
  `ttp push --detach` only when every gate passed and origin/ltx-rt is still a03c58046a92) and writes
  `$Q/land1709.result` -> `post1709b` (this run, `$D/post1709.sh`, log and rc in `$R`) does the rest once each:
  1. finds the landed commit on origin/ltx-rt (by sha, else by subject), `ttp note "landed: ..."` (`$Q/post1709.noted`);
  2. tip job on blx04 through its broker: `$D/job-b-tip.spec` with `$D/blx04-submit-tip.sh` under `chain_job`
     (state `$Q/chain-tip.state`, log `$Q/chain-tip.log`), `runtip1709.sh 570 <sha> <build 7521c0d87053> default`
     (4th argument `default`: the box's default kernel cache, as task 1717's tip job 678 did); sent again while exit 7;
     rows by `$D/tiprows1709.py` to `/home/smarton/fasth3/data/tipjobs/<sha>.md` (last line `VERDICT_TIP PASS|FAIL`);
  3. only on PASS: `$D/serve1709.py` moves line 1 of `/home/smarton/fasth3/private/serve/LTX-RT-SERVE.txt` (only from
     the commit's parent; backup `.bak-<mmdd><letter>`), then the answer to the serving project
     (`ttp note --reply 8cad54f528db130b`, marker `$Q/post1709.replied`);
  4. one line in `$Q/post1709.result`: `landed <sha>; tip job <id> PASS, rows ...; <serve line>; answer to sulphur ...`,
     or `no landing: <why>`, or `landed <sha>; tip job <id> exit <e>: NOT passed, the serve line stays; ...`.
- Wake probe: `$D/probe1709b.sh` (0 when post1709b ended, or past 00:35 PST with chain1709q still running).
- The wake:
  - `landed ...; tip job ... PASS`: check `$Q/post1709.result`, the tipjobs rows file, line 1 of the serve file and
    `$Q/post1709.replied`; switch the worktree to the task branch if it is still on the land branch; then
    `ttp obligation receipt o671 "<commit, rows>"` and `o674`, the chat `message`, `no_push` naming the landed commit,
    status done. A step the job did not finish (serve line not moved, answer not sent) is done by hand from the
    script's own lines.
  - `no landing: ...`: standard tier. Read `$Q/land1709.out`, `$Q/land1709.result`, `$Q/switch-1709.md`; quote the
    failed job's last 20 log lines and its first error line. ltx-rt moved: rebase a23a4f6660ac on the tip, CPU tests,
    a fresh review on that exact head, then `ttp push` from the land branch, and relaunch `$D/post1709.sh`.
  - tip job not passed: the serve line stays; hand the rows back (`$Q/out/tip-<sha12>/tip/tip.json`, `run.log`).
- No `fasth3-gap-row` for this task: row `ref2va-setup` holds task 966's entry (0.508 s, 2ce21e3fcac8) and a
  re-record would overwrite it; say so in the hand-off.
- Follow-up to name: the kept encoder on the quad (traced denoise, T-sharded audio encoder) stays off.

## STATE 21:58 PST 12-12 (hand-off of run 6801): nothing moved to yyz2-c21u08; the section below still holds

- The 21:47 PST update (switch tests to yyz2-c21u08, the memory row to whichever box gives a turn first) was read
  and answered by `ttp note "update: ..."`. Not done, because it cannot be:
  - Both device switch tests of a23a4f6660ac render ErosMax (`_erosmax_pipeline`; skipped unless
    `MINIMAX_H3_SWITCH_FILES` names the two comfy_pruned files). `v1t.safetensors` (40222982712 bytes) and
    `v1tm025.safetensors` (40222982784 bytes) and their two resident cache leaves are on blx04 only
    (`/home/sulphur/models/v1`, `$Q/dit_cache_sw`). The lane folder `/mnt/raid/smarton/fasth3-c21u08` has base H3,
    Flash, the HyperFlow adapter and the fl2v LightX2V adapter; copies are limited to about 200 MB; 123 G free.
  - Memory part a stays on blx04 (one job left: kernels warm since job 691, the ref transformer's leaf on disk).
    On yyz2-c21u08 it would need that leaf built, the kernels compiled and a twin clip first. Never on two boxes.
- Memory part a so far (blx04 job 691, head a23a4f6660ac, encoder loaded and kept; the job was cut on time after 4
  of 8 forwards because the pipeline build took 296.7 s of kernel compiles; pytest passed, clean close): after the
  bind 2531.8 MiB a bank free (largest block 2525.7 of 4074.4); steps 1-4 at rung 326656: 1875.8 MiB a bank free,
  largest block 1716.1 MiB, the same at each step. Steps 5-8 and the decode are job mem.a.2's.
- 21:36-21:55 PST: mem.a.2 refused 9 times by blx04's one-FastH3-job gate (chains of t1712, t1722, t1707 and this
  one take turns). `chain1709q` and `land1709w` of run 6784 are alive; no `land1709.result` yet; origin/ltx-rt is
  still a03c58046a92. No device job ran in run 6801.
- Next wake: as "Next wake, in order" below.

## STATE 21:20 PST 12-12 (hand-off of run 6784): the push is folded into a detached wait; read this, then the section below

`Q=/home/smarton/fasth3/data/t1709`, `R=/home/smarton/fasth3/tt-metal/tt-project/state/runs/6784`.

- Two detached jobs of run 6784 are running:
  - `chain1709q` (`$Q/job/chain1709n.sh`, log `$R/chain1709q.log`, rc `$R/chain1709q.rc`): on blx04's broker, one job at
    a time: memory part b (job 686: done, exit 0, 10 s 8 forwards with the encoder kept: free 2355 MiB a bank at the
    tightest step, largest free block 2322 MiB of 4074 MiB), then memory part a, then the switch tests `st` (task
    switch) and `sx` (weights switch). Exit 0 only when the memory summary says fits and both tests exit 0.
  - `land1709w` (`$Q/job/landwait1709.sh`, log `$R/land1709w.log`, rc `$R/land1709w.rc`): waits for `chain1709q.rc`
    (at most 3.5 h), runs `$Q/job/land1709.sh`, then waits for the push to end (at most 90 min) and writes
    `$Q/land1709.result` (`push <marker> ended, probe rc N` with the tail of `ttp push --result`, or `no push: <why>`).
- `land1709.sh` pushes (`ttp push --detach` from the land branch) only when all of these hold, and writes each
  decision as one line to `$Q/land1709.out`: `chain1709q.rc` is 0; `$Q/mem-1709-731.md` starts with a header ending
  in `: fits (...)`; `$Q/lane/JUDGE-A.txt` has `VERDICT cuta: PASS`; origin/ltx-rt is still
  a03c58046a9251c7cee886445dae86053f7c009f; this worktree is clean; the land branch is at
  a23a4f6660acccb972006c2694f8af853f1eab36. Hold it with `touch $Q/NO-PUSH`. It leaves the worktree on the land
  branch after a push: `git switch ttp/t1709-audio-ref-cut-1-keep-the-h3-audio-encode-land` before any notes commit.
- The review of the exact head is done: `$R/ponytail.json` (verdict pass, head a23a4f6660ac, 4 notes).

### Update 21:17 PST (coordinator), acted on

- The miss of the 0.5 s line (+0.771 s, 0.271 s over) does not hold the landing (rule of message id 3135; the 0.74 s
  left is the sound encode, cut 4's part). Land once the memory row and the switch tests pass on this exact head.
- yyz2-d30u08 stays closed to this task. Nothing of mine waits there: at 21:20 PST my only live processes were
  chain1709q and land1709w (blx04 only); the `lock_waits.json` entry of pid 3133346 is a stale record of a wait that
  began 20:37 PST (the pid is gone, no end was written); the 1 waiter `ttp lock --probe yyz2-d30u08` shows is another project's
  job (run 26613, gsbf14).
- Head a23a4f6660ac against head 731af3ffe2de, which review task #1728 passed: not a rebase only. The base moved from
  b59f548ea540 to a03c58046a92, and the commit's own diff differs in three places:
  1. `_register_residency`: with `keep_audio_encoder` unset the encoder is not kept where the denoise is traced and
     the encoder T-sharded (`keep = kept_vae and not (self.trace_denoise and self.audio_t_shard)`); 731af3ffe2de kept
     it beside every kept VAE. Comments on the field and in the table say so.
  2. `_prepare_audio_encoder`: one `self._release_denoise_traces()` call; the env choice
     (`_RECAPTURE_KEEPS_AUDIO_ENV`, `release_traces()` on "0") is gone.
  3. The test `test_audio_encoder_beside_a_kept_vae_loads_once` has a third case (unset, T-sharded: reloads each job).
  The fresh review of this run covers the whole of a23a4f6660ac (`$R/ponytail.json`: pass, 4 notes), these three
  places among them. Review task #1728's lean cuts (follow-up 18977) are task #1721's, after the landing: no new head.

### Next wake, in order

1. Read `$Q/land1709.result`, `$Q/land1709.out`, `$Q/mem-1709-731.md`, `$Q/switch-1709.md`, tail of
   `$R/chain1709q.log`. Send the memory row and the switch rows to sulphur (box blx04, 1-minute host load named):
   `ttp note --to sulphur '<rows> [Authored by AI]'`.
2. No push, because:
   - a chain job failed: quote its last 20 log lines and first error line (`$Q/out/mem/<part>/run.<job>-*.log`,
     `$Q/out/sw-a23a4f6660ac/`). Memory does not fit: evict the encoder for that preset and length with one log
     line, never an error; that is a new head (CPU tests, pair, review again).
   - ltx-rt moved: rebase the land branch, CPU tests (focused files, `ttp checks --target origin/ltx-rt`), a fresh
     review; the pair again only if the pipeline file changed under it; then `ttp push`.
3. Pushed and landed (`ttp push --result <marker>` says landed; `git ls-remote origin refs/heads/ltx-rt`):
   - `ttp note "landed: [<sha12>](https://github.com/tenstorrent/tt-metal/commit/<sha>) minimax_h3 ref2va: the audio encoder stays loaded beside a kept VAE"`.
   - Tip job on blx04, through `blx04-submit-b.sh` (as `job-b-swtask.spec`): spec lines
     `# blx04 reason: the tip job's reference clips and model files are on blx04 only`, `ID=t1709tip`, `TASK=t1709`,
     `CONFIG=tip`, `TIMEOUT=600`, `WORKDIR=/home/smarton/fasth3/data/t1709`,
     `ENV=/home/smarton/fasth3/tt-metal/tt-project/t636/env636.yaml`,
     `CMD=bash /home/smarton/fasth3/data/t1709/job/runtip1709.sh 570 <landed sha> /home/smarton/fasth3/data/builds/7521c0d87053`.
     Exit 0: clips equal by bytes and a clean end. Run `device-lint.sh` on it first; log the seconds with
     `tt-project/harness/bin/fasth3-box-hours add blx04 1709 <s> "tip job"`.
   - Only after the tip job passes: serve line. `cp LTX-RT-SERVE.txt LTX-RT-SERVE.txt.bak-1212d` in
     `/home/smarton/fasth3/private/serve/` (check the name is free), then line 1 becomes
     `serve: <landed full sha>  # set <date time PST> (task 1709: audio ref cut 1: the audio encoder stays loaded)`,
     the earlier line kept as a comment below it.
   - Landing note to sulphur as a reply on its thread 8cad54f528db130b (update 21:17 PST; it serves ours and drops
     its own switch if ours measures better on the same pair), `ttp note --reply 8cad54f528db130b`, with the rows: the commit, 2.07-2.10 s of encoder reload removed on each
     clip with a new soundtrack (task 1707's table), no request key changes, the served case h3-10eros-max-r2v (fused
     v1t file, 6 forwards, 10 s 1344x768, quality high only), `keep_audio_encoder` hosts: nothing to change.
   - `bin/fasth3-gap-row ref2va-setup 2.3 <sha> 1709`; `ttp obligation receipt o671`, `ttp obligation receipt o674`.
4. Hand-off `message` (under 3000 characters): the commit on ltx-rt, the rows (pair, memory, switch tests, tip job),
   what is left: +0.77 s for a new 8 s soundtrack (the encoder's forward, 0.74 s: cut 4's part), a repeated
   soundtrack at or under its twin, on served ErosMax an estimated +0.8 s after cuts 1 and 2 (task 1707's table).
5. Follow-up to name: the kept encoder on traced, T-sharded configs (the quad) stays off; needs the tail masks freed
   after each kept encode or uploaded before the capture, a device test on the quad, then default on.


## STATE 21:15 PST 12-12 (run 6784): read this first; it replaces every state section below

- Code head: **a23a4f6660ac** (a23a4f6660acccb972006c2694f8af853f1eab36), one commit on ltx-rt tip a03c58046a92, on the
  land branch `ttp/t1709-audio-ref-cut-1-keep-the-h3-audio-encode-land-land`. This task branch = that commit + notes.
  61 added lines (pipeline 28, test 33). Not landed.
- What it does: `keep_audio_encoder` (the serving project's switch of b59f548ea540) is `bool | None`; None = on beside
  a kept VAE unless the denoise is traced and the encoder T-sharded (the quad: tail masks are uploaded per soundtrack
  length after the capture); a kept encoder loaded after a capture releases the denoise traces first.
- CPU: focused files 187 passed, 2 skipped; `ttp checks --target origin/ltx-rt` 4 checks passed
  (`runs/6784/checks-a23.out`). Fresh opus review of a23a4f6660ac: PASS, 4 notes (`runs/6784/ponytail.json`).
  An earlier review failed head 91916877c967 (kept encoder on the quad): fixed by the None rule above.
- Pair on the exact head: DONE, PASS. yyz2-d30u08 lane, job t1709cuta1, 21:02:43-21:04:47 PST, host load 10-15,
  `/home/smarton/fasth3/data/t1709/lane/JUDGE-A.txt`: a5 first 39.293 s (encoder load 0.425 s, sound encode 1.968 s),
  a5 again 12.863 s, new 8 s soundtrack 13.802 s (encoder load 0.0 s, sound encode 0.743 s), twin 13.031 s;
  new minus twin 0.771 s (0.5 s line missed by 0.271 s = the encoder forward, cut 4), repeated minus twin -0.168 s,
  new length minus warm 0.94 s (1.0 s line met); 4 of 4 clips equal by bytes with blx04 job 621's cut arm.
  The job started from a lock wait begun 20:57 PST, before the 21:02 PST update closed that box (Quad's note
  6a0462d8dc34e582); told the coordinator and Quad. **Nothing more goes to yyz2-d30u08.** The pair is not repeated on
  blx04 (never the same job on two boxes). Rows sent to sulphur (outbox note 30096e2497b2828d).
- blx04 chain **chain1709q** (run 6784, detached; `runs/6784/chain1709q.{log,rc}`; driver `job/chain1709n.sh` =
  `chain1709m.sh` then `chain1709t.sh`): memory row part b (job 686, adopted), part a, then the two device switch
  tests. State `$Q/chain-m3.state`, `$Q/chain-s2.state`; results `$Q/mem-1709-731.md` (floor 300 MiB largest free
  block a bank), `$Q/switch-1709.md`, outputs `$Q/out/mem/<part>`, `$Q/out/sw-a23a4f6660ac`.
  Job 680 (part a) failed exit 6 on my driver only: `mem1709.py`'s hook had `_warm_denoise_buckets`' signature of
  before cut 3 (TypeError, 4 arguments against 5); fixed (`named=None`).
- Wrong box-hours line: 20:26:23 PST yyz2-d30u08 1709 302 s was lock wait (rc 2 from my label check, no device).

### Left, in order
1. Wake when `bash /home/smarton/fasth3/data/t1709/job/probe1709n.sh` exits 0. Read `$Q/mem-1709-731.md` and
   `$Q/switch-1709.md`. Memory row fails (largest free block under 300 MiB, or an allocator error): evict the encoder
   for that preset or length with one log line, never an error: new head, pair and review again.
2. Send the memory row and the switch-test rows to sulphur (`ttp note --to sulphur`, box and host load named).
3. All pass: `git switch ttp/t1709-audio-ref-cut-1-keep-the-h3-audio-encode-land-land`; origin/ltx-rt still
   a03c58046a92? (moved: rebase, CPU tests, a new review, and the pair again only if the pipeline file changed under
   it); `ttp push --detach`; `ttp note "landed: <link> ..."`.
4. Tip job on blx04: `job/runtip1709.sh 570 <landed sha> /home/smarton/fasth3/data/builds/7521c0d87053`
   (through `blx04-submit-b.sh`, with the `blx04 reason:` line).
5. Serve line in `/home/smarton/fasth3/private/serve/LTX-RT-SERVE.txt` (copy to `.bak-1212d` first); note to sulphur
   (reply aee3a631c6fac52f): commit, seconds removed, no request key changes, served case h3-10eros-max-r2v.
6. `bin/fasth3-gap-row ref2va-setup 2.3 <sha> 1709`; `ttp obligation receipt o671` and `o674`.
7. Follow-up to name: kept audio encoder on traced, T-sharded configs (the quad): free the tail masks after each kept
   encode or upload them before the capture, device-test on the quad, then default on.

## (old) state 20:15 PST 12-12 (run 6773, later part)

Done: `ttp checks --target origin/ltx-rt` passed on 731af3ffe2de (4 checks; log in run folder 6773). 19:58 PST
update acked (b59f548ea540 is the serving project's and stays; our device proof is the first device evidence for
`keep_audio_encoder`; rows go to sulphur as each is in; jobs 611/621 already sent, note 05623da49122b3dc).

Running, detached from run 6773 (`Q=/home/smarton/fasth3/data/t1709`, run folder
`/home/smarton/fasth3/tt-metal/tt-project/state/runs/6773`):
- `lane1709a` = `$Q/job/lane1709.sh A` on yyz2-d30u08 (lock `yyz2-d30u08`, lane folder
  `/mnt/raid/smarton/fasth3-d30u08/t1709`: tree-731af3ffe2de hard-linked from t1700's tree + 8 changed files,
  manifest hash 141ccda5ec367e92 on both sides; `job1709.sh`; the lane's build a29b7b89691c with its warm kernel
  cache: host code equals the head's, only the dispatch kernel source differs). Plan a5-s42,a5-s42,a8-s42,anc-s42,
  label cutA, up to 5 jobs of 570 s. Ends with `$Q/lane/JUDGE-A.txt` (judge1709n.py against job 621's cut arm;
  last line `VERDICT cutA: ...`), rows in `$Q/lane/out/cutA/results.jsonl`, log `$Q/lane/chain.log`, and a
  `ttp note "ROWS t1709 ..."`. Ledger entry #9769 covers the lane files.
- `chain1709n` = `$Q/job/chain1709n.sh` on blx04's broker: chain1709m.sh (memory row parts a and b,
  `$Q/out/mem/<part>/mem-<part>.jsonl`, summary `$Q/mem-1709-731.md`, state `chain-m2.*`), then chain1709t.sh (the
  two device switch tests, `$Q/out/sw-731af3ffe2de`, summary `$Q/switch-1709.md`, state `chain-s2.*`). Tree
  `$Q/stage/tree-731af3ffe2de` over build a29b7b89691c. mem1709.py now reads `_audio_encoder_kept`.
  blx04 reason: the memory row's and the switch tests' inputs are on blx04 only.

Decided: no phase T on the lane and no copy of build 7521c0d87053 to the box (2816 runtime files, 708 MB differ
by bytes from the lane's a29 copy: over the 200 MB copy limit). The tip job runs on blx04 after the landing with
`$Q/job/runtip1709.sh <budget> <landed sha> /home/smarton/fasth3/data/builds/7521c0d87053` (that build is done:
`.fh-build-ok`), through the broker, blx04 reason: the tip's build with the changed dispatch kernel is on blx04 only.

Next, in order:
1. Both chains ended (`lane1709a.rc`, `chain1709n.rc` in the run folder): read JUDGE-A.txt, mem-1709-731.md,
   switch-1709.md. Lines: new soundtrack a8 encoder load 0.0 s; bytes equal with job 621's cut arm (if not: is
   it the box or the head? twin = a base-tree clip, t1707's rows of tree d9649bb06011 on the box against job 611);
   a8 minus anc against the 0.5 s line reported as it is (job 621: 0.713 s, 0.213 s over = the encoder's forward,
   cut 4); memory: largest free block a bank against the headroom figure of tt-project/t1689/NOTES.md line 86;
   both switch tests pass. A failed device open, hang or unreadable chip on the lane: stop, `ttp note --to Quad`,
   no reset, go to blx04.
2. Rows to sulphur: `ttp note --to sulphur '<rows; box and 1-minute host load> [Authored by AI]'` with the line:
   a host that sets keep_audio_encoder True gets the same table rows as on the tip, plus the release of the
   denoise traces before a late load of the encoder; beside a kept VAE its own setting is no longer needed (None
   resolves to True), False turns it off.
3. Review of 731af3ffe2de passed and step 1 passed: `git checkout ttp/t1709-...-land`, `ttp push --detach`,
   `ttp note "landed: <link> ..."`, tip job on blx04 (rows to `/home/smarton/fasth3/data/tipjobs/<sha>.md`), then
   the serve line (`.bak-1212d` first), the note to sulphur (reply to aee3a631c6fac52f), the ROWS note,
   `fasth3-gap-row ref2va-setup 2.3 <sha> 1709`, receipts o671 and o674.

## STATE after run 6773 (19:26-19:53 PST 12-12)

New head: **731af3ffe2de** (land branch `ttp/t1709-...-land`, one commit over origin/ltx-rt b59f548ea540).
Why a new head: b59f548ea540 (not ours, 19:22 PST) landed `keep_audio_encoder` on cut 1's lines. The coordinator's
19:42 PST order: one switch (the tip's), the smallest rest, new device proof and a new review on the exact new head.
The old head 941156b2a75e (tag `fasth3-t1709-old-ec32d07039bc` keeps the old task branch) stays the proof of the
idea: jobs 611 (base) and 621 (cut) in `/home/smarton/fasth3/data/t1709/out/s1`, rows in rows-1709.md.

What 731af3ffe2de holds (22+/6- pipeline, 31+/1- test; 2 of the changed lines are black's reformat of the tip's):
- `keep_audio_encoder: bool | None = None`: None = on beside a kept VAE (co-resident, vae_residency_mode "keep"),
  True = always, False = off. `_register_residency` stores the decision in `_audio_encoder_kept`.
- `_prepare_audio_encoder`: before a late load of the kept encoder the denoise traces are released (the same
  MINIMAX_H3_RECAPTURE_KEEPS_AUDIO choice as `_set_decode_tile_overlap` and `_denoise`). The tip lacks this. Reason:
  tt-metal's trace rule and the tree's precedent; no device row shows an overwrite without it.
- Dropped from 941156b2a75e: the evict split, the "evicted for memory" log line, the on_evict tuple.
- Test: `test_audio_encoder_beside_a_kept_vae_loads_once[None|False]`; the tip's test unchanged.
CPU: `models/tt_dit/tests/models/minimax_h3/test_transformer_switch_minimax_h3.py` 10 passed, 2 skipped (device).
`ttp checks --target origin/ltx-rt --detach` started 19:53 PST: result with
`ttp checks --result /home/smarton/fasth3/tt-metal/tt-project/state/runs/6773`.

Build for the tip job and the new head (key 7521c0d87053, changes only cq_dispatch_subordinate.cpp over
a29b7b89691c): detached `build1709`, done when `/home/smarton/fasth3/data/builds/7521c0d87053/.fh-build-ok` exists.

Old-head chains chain1709m and chain1709u are stopped; no memory or switch job of the old head ever ran.
Old-head scripts in `/home/smarton/fasth3/data/t1709/job` (run1709b.sh, runmem1709.sh, runsw1709.sh, judge1709.sh,
land1709.sh) are pinned to 941156b2a75e: they need the new tree as a parameter before reuse. `runtip1709.sh
<budget> <sha> <build dir>` is new (tip job; also fits the proof arm with a plan parameter).

### Left, in order (19:42 PST order)
1. Checks pass on 731af3ffe2de.
2. Device proof on 731af3ffe2de, yyz2-d30u08 first (`ttp lock yyz2-d30u08`, body <= 570 s, lane folder
   `/mnt/raid/smarton/fasth3-d30u08`, read its README and bin first; ledger entry for a t1709 folder there),
   blx04 second (reason line: the ref2va files and trees of this task are staged only on blx04 and yyz2-d30u08):
   (a) plan a5-s42,a5-s42,a8-s42,anc-s42: a8 within 0.5 s of anc, encoder load 0.0 s, bytes equal with job 621's
       cut arm (`out/s1/cut/results.jsonl`); first clip there must equal job 621's by bytes;
   (b) memory row parts a and b (headroom figure: tt-project/t1689/NOTES.md line 86);
   (c) the two device switch tests (they also exercise the trace release before a late load).
   Tree: `git archive 731af3ffe2de conftest.py pytest.ini models tests tt_py_test_utils_common | tar -x`, + COMMIT.
3. The daemon's review of the new head passes; then `ttp push --detach` from the land branch,
   `ttp note "landed: ..."`, the tip job (rows to `/home/smarton/fasth3/data/tipjobs/<sha>.md`), the serve line
   (`.bak-1212d` first), the note to sulphur (reply to aee3a631c6fac52f), `fasth3-gap-row ref2va-setup 2.3 <sha>
   1709`, receipts o671 and o674.

## History (old head 941156b2a75e; settled, do not redo)


State 12-12 14:32 PST
- Code: land branch `ttp/t1709-audio-ref-cut-1-keep-the-h3-audio-encode-land`, head 0264ffbcf37d, one commit on the
  ltx-rt tip d9649bb06011. Review (ponytail) pass, `ttp checks --target origin/ltx-rt` pass, slop none; all in run 6679's
  folder (ponytail.json, checks.log, land.diff). NOT pushed: the push waits on a device run that shows equal bytes.
- Device: every other box route is down since 14:16 PST, so the job runs on blx04's broker (coordinator update 14:25 PST).
  Chain `chain1709` (detached from run 6679; state /home/smarton/fasth3/data/t1709/chain.state, log chain.log, marker
  chain.done) submitted job 583 at 14:31 PST: job/run1709.sh 570 runs arm base (tree-d9649bb06011) then arm cut
  (tree-0264ffbcf37d) over build a29b7b89691c with task 1707's driver in ref mode, plan wa5-s42,a5-s42,a5-s42,anc-s42.
  Output: out/<run>/{base,cut}/{results.jsonl,run.log,done}, out/last -> newest run, out/<run>/rows.md (job/rows1709.py),
  copied by the chain to rows-1709.md with a ROWS note. Exit 7 = ran out of time (cold caches): the chain sends it once more.
  The job itself appends its line to /home/smarton/fasth3/data/box-hours/2026-12-12.tsv.

Next steps, in order
1. Read rows-1709.md (or run `python job/rows1709.py out/last`). Wanted: on arm cut the 2nd and 3rd a5 clip show no
   audio encoder load (`_prepare_audio_encoder` near 0 against about 2 s on base), frames and audio sha of each clip
   equal between the arms, a5 against anc (the first+last twin) in seconds. `ttp note` the file's path (17:00 PST report).
2. Bytes equal: `ttp push --detach` from the land branch (64 added lines), then `ttp note "landed: <sha> ..."`, the note
   to sulphur ([Authored by AI]), `ttp obligation receipt o671` / `o674`.
3. Still open: weights switch and task switch each way on the head (the driver has no switch plan: use
   test_transformer_switch_minimax_h3.py -k renders_each_way on a device), one ErosMax pair.

Facts for the final hand-off (message under 3000 characters; cells premise, note-sent, cpu-tests, device-rows, switch-tests, landed)
- The cut removes the audio encoder reload of each audio-ref job: 1.9-2.6 s by serving's blx04 rows (measure ours in the rows file).
- Left of the audio-ref overhead after it (serving's rows): transformer switch 12.4-22.4 s where weights change, conditioning
  inline 1.7-4.3 s, first step 4.6-5.4 s, 421 ms a step at 4.46 s of audio against 714 ms at 7.29 s. Cuts 2 and 3 are on other tasks.
- Occupies 345.5 MB a device (about 41 MiB a DRAM bank), host none. Under memory pressure: evicted, one log line
  ("audio encoder evicted for memory: the next reference soundtrack loads it again"), reload, no error. No request key, no env key.
- Not kept: the video VAE encoder. Untouched: requests without references on base H3, ErosMax, LightX2V, HyperFlow, Flash.
- One-time cost: a pipeline whose denoise traces were captured without the encoder pays one trace re-capture at its first soundtrack job.
- No note to sulphur was owed for a serving-box job: the job ran on blx04 (dev box) through its broker.
Follow-ups to file at the end
- video VAE encoder residency for reference jobs (same pattern), if rows show its reload.
- DRAM room on Blackhole 4x32 with the encoder kept at the biggest ref2va request: not shown.
- reviewer's remarks: test line 202 compares the log text with itself; pipeline_minimax_h3.py:2581 is the third copy of the
  trace-release block (:4602, :4882), its MINIMAX_H3_RECAPTURE_KEEPS_AUDIO=0 branch has no test.
- pre-existing failing hook check-models-do-not-import-tests on models/tt_dit/tools/diffvae_bench.py:756.
- upstream: tp-commit refuses a code task whose worktree is on its land branch.
- f201 route: tt-project/t1597/stage1597.sh tree refuses commits off its fixed TIP ba296b215de6; an own staging step is needed there.

14:36 PST: job 583 is the cold one, as feared: arm base loaded the model in 98.8 s (JIT kernels compiled for build
a29b7b89691c) and its first clip built the audio encoder's cache leaf (about 95 s, written to
/home/smarton/fasth3/data/t1444/dit_cache/minimax-h3/audio_encoder_...), leaving 59 s of its 275 s. Expect exit 7 and the
chain's one resend (job 2 about 14:42-14:53 PST, warm). Only a job where BOTH arms wrote `done` gives rows; if job 2 also
ends 7, look at how far each arm got (out/last/*/run.log, lines "T1707 clip ... starts", "s left") before sending again.
Never edit job/run1709.sh in place while a job runs: write a new file and rename it over.

## State 14:56 PST (run 6699, after the 3rd compaction)
- Job 583 on blx04 (14:32-14:41 PST, base d9649bb06011 against cut 0264ffbcf37d) gave NO clip rows: both arms hit
  the pytest time limit inside the cold first clip `wa5-s42` (kernel compiles; run1709.sh set no TT_METAL_CACHE; the
  base arm also built the audio encoder leaf, 36.89 s). out: /home/smarton/fasth3/data/t1709/out/j1212-143201.
  Load lines it does give: base audio_encoder 36.89 s (leaf built), cut audio_encoder 2.13 s (cache hit).
- Update 14:50 PST: ltx-rt tip is 2714361fe8e8 (task 1710, 4 new test files); job 583 was to stand for the rebased
  head and the landing to follow "if the rows hold". They do not exist, so one more two-arm job is needed.
  No new job on blx04; yyz2-d30u08 off; yyz2-c21u08 and yyz2-d26u08 held by Quad task 15765; f202 held by task 1713.
  f201 is free and has build a29b7b89691c: the job goes there through its broker (gate opens about 15:16 PST: the
  serving worker, broker job 880, restarted 14:49:31 PST).
- f201 plan: folder /home/smarton/fasth3-f201/t1709 (trees, job, in, adapters, dit = symlink trees into the lane's
  cache and into sulphur's cache for the ref2v transformer_ref and audio_encoder leaves). Scripts in
  /home/smarton/fasth3/data/t1709/job: job1709f.sh (box side), stage1709f.sh, chain1709f.sh.
  Jobs: warm-up (one arm, kernels) then the A/B job, about 26 min apart (the gate's spacing).
- Next step: write and stage those, note sulphur, start `ttp detach chain1709f`, hand off waiting; on rows with
  equal bytes: `ttp push --detach` from the land branch, landed note, sulphur note, serve line
  (/home/smarton/fasth3/private/serve/LTX-RT-SERVE.txt, .bak-1212<letter> first).

## State at 15:20 PST 12-12 (run 6699, after the 14:59 PST update)
- Rebased: head 941156b2a75e on ltx-rt tip 2e1ce1686eb7 (cut 2 of task 1716). Diff: pipeline_minimax_h3.py + test_transformer_switch_minimax_h3.py, 64 added lines.
- CPU tests on the rebased head: 198 passed (`/home/smarton/fasth3/data/t1709/cpu/cpu-941156b2a75e.log`; build a29b7b89691c).
- 14:59 PST update: before arm = tip 2e1ce1686eb7, after arm = 941156b2a75e; show a NEW soundtrack (a8 after a5 = miss) beside a repeated one (a5 twice) per arm;
  box om-f3-gbh02 or f202 (f201 only if first free); land only after the device pair passes; serve line and sulphur note only after that.
- Box chosen: om-f3-gbh02, lane /mnt/sulphur/fasth3 (build-f1d42f712847, one build commit older than a29b7b89691c, judged fine; both arms use it).
  Task folder there: /mnt/sulphur/fasth3/t1709 (trees, job/, in/, adapters/, models/ and dit/ as symlink folders). Lane has no transformer_ref:
  symlink sulphur's /mnt/sulphur/models/minimax-h3/transformer_ref and its cache leaves under /home/sulphur/tt_dit_cache/minimax-h3/minimax-h3/.
- Scripts (in /home/smarton/fasth3/data/t1709/job/): job1709g.sh (box job body, modelled on the lane's bin/job1599.sh), stage1709g.sh, chain1709g.sh;
  submit through a copy of the lane's bin/submit1599.sh (submit1709.sh in the task folder on the box).
- Next step: stage, note to sulphur, ledger entry, box-log WAIT line, `ttp detach chain1709g ...` (warm-up job, then the two-arm job), hand off waiting.
- After rows pass: note rows path, `ttp push --detach`, `landed:` note, sulphur note, serve-line edit (LTX-RT-SERVE.txt, .bak-1212<letter> first).

## State at 15:20 PST 12-12 (run 6699, after the 6th compaction): route is f201
- om-f3-gbh02 is NOT usable for this driver: the ref2v turbo leaf of the ref transformer is empty there
  (0 files); building it would be a box set-up. f202: held by task 1713, no ref2va job body. gbh01: in set-up (1714).
- f201 is the first usable box: lane /home/smarton/fasth3-f201 (READY, build a29b7b89691c, the ref2v leaf, the
  adapter). Tasks 1707 and 1716 take turns at the same gate (tt-project/t1597/gate1597.sh check).
- Scripts (copies of task 1716's, trees swapped: before = 2e1ce1686eb7, after = 941156b2a75e), all under
  /home/smarton/fasth3/data/t1709/: stage1709f.sh (copies to f201:/home/smarton/fasth3-f201/t1709),
  chain1709f.sh (gate, lock, chain_job; one broker job with both arms, 280 s an arm; falls back to one arm a job),
  stage/job1709.sh, stage/job1709f.sh, stage/tree-2e1ce1686eb7, stage/tree-941156b2a75e, job/rows1709.py.
- Plan per arm: a5-s42 (miss), a5-s42 (repeat), a8-s42 (NEW soundtrack: base reloads the encoder, cut must not),
  anc-s42 (the first+last twin with no sound).
- Chain end: /home/smarton/fasth3/data/t1709/f201/CHAIN-END; rows: /home/smarton/fasth3/data/t1709/rows-1709.md
  (out/<label>/results.jsonl and run.log per arm).
- Next step when rows exist: check (a) no 'load-cache MiniMaxH3AudioEncoder' on the a8 clip in the cut arm,
  one in the base arm; (b) frames/audio sha equal cut vs base per clip. Then `ttp note "ROWS <path> ..."`,
  `ttp checks --target origin/ltx-rt` on 941156b2a75e, `ttp push --detach`, `ttp note "landed: ..."`, the note
  to sulphur, the serve line (/home/smarton/fasth3/private/serve/LTX-RT-SERVE.txt, .bak-1212<letter> first).
  Nothing of these before the device pair passes (update of 14:59 PST).
- Not run on a device: the weights/task switch tests and the ErosMax pair (no job body for them on f201 yet).

## Run 6710 (15:40 PST 12-12): the pair moved to blx04 (updates 15:25 and 15:35 PST)
- New job files in /home/smarton/fasth3/data/t1709/job/: run1709b.sh (arms: base stage/tree-2e1ce1686eb7, cut
  stage/tree-941156b2a75e; plan a5-s42,a5-s42,a8-s42,anc-s42 an arm; mode `warm` = arm cut alone, whole budget),
  rows1709b.py (box as argument, clips keyed by index), blx04-submit-b.sh (new reason string), job-b-warm.spec,
  job-b-ab.spec, chain1709b.sh (state $Q/chain-b.state, log $Q/chain-b.log, done marker $Q/chain-b.done with the exit code).
- chain1709b detached from run 6710 (pid 677870): rc file tt-project/state/runs/6710/chain1709b.rc. It sends the
  warm-up job (again while exit 7, up to 3), then the A/B job (again once on exit 7), copies out/last/rows.md to
  $Q/rows-1709.md and writes the ROWS note. A refused submit is tried again every 2 minutes (up to 60 tries).
- Next step: once chain-b.log says "submitted job", `ttp detach --stop chain1709f`. When the chain ends: read
  $Q/rows-1709.md; pass = cut arm has no `load-cache MiniMaxH3AudioEncoder` line on clip 3 (a8) where base has one,
  and frames/audio sha equal per clip between arms. Pass: `ttp push --detach` from the land branch (941156b2a75e),
  landed note, sulphur note, serve line. Miss: report the rows, no push.
- If an arm does not fit in half the job (warm load about 50 s + 4 clips): one arm a job, back to back
  (T1709 plan via job spec; add a `base`/`cut` single-arm mode to run1709b.sh).

## Run 6710, state 15:55 PST 12-12 (this section replaces what the lines above say of chain1709b)
- chain1709b was stopped before it sent a job. The pair's chain is **chain1709c** ($Q/job/chain1709c.sh; rc file
  tt-project/state/runs/6710/chain1709c.rc; log $Q/chain-b.log; done marker $Q/chain-b.done holds its exit code):
  warm-up job (arm cut alone; sent again up to 3 times while it ends with exit 7), then the two-arm job
  (run1709b.sh 570: base 2e1ce1686eb7, cut 941156b2a75e, plan a5,a5,a8,anc seed 42); if the two arms do not fit in one
  job (exit 7), one arm a job into the shared folder $Q/out/s1 (base, then cut). It then copies rows.md to
  $Q/rows-1709.md and posts the ROWS note itself (rows.short).
- 15:49 PST: warm-up accepted as blx04 job 599 (run folder $Q/out/j1212-155221). chain1709f (the f201 copy) was ended
  at 15:50 PST by the watcher stop1709g (coordinator update 15:50 PST asked for it too).
- **chain1709s** ($Q/job/chain1709s.sh; rc file tt-project/state/runs/6710/chain1709s.rc; log $Q/chain-s.log) waits
  for chain-b.done = 0, then runs the repo's two device switch tests on head 941156b2a75e, one a job
  (runsw1709.sh 570 task|weights; out $Q/out/sw-941156b2a75e/<part>.done; model cache $Q/dit_cache_sw = links to
  t1444's modules and t1297's two comfy_pruned leaves; a cache miss on the transformer fails the test rather than
  converting). It writes $Q/switch-1709.md and posts a SWITCH note. The kernel cache is cold for these shapes on build
  a29b7b89691c, so the first job of each part may end with exit 7 and be sent again.
- Pass line for the pair: arm cut has fewer 'load-cache MiniMaxH3AudioEncoder' lines than arm base (none on the a8
  clip), and picture and sound bytes are equal on all four clips. Only then: `ttp push --detach` from the land
  branch (head 941156b2a75e on ltx-rt 2e1ce1686eb7; if ltx-rt moved, rebase and the pair must run again on that head),
  `ttp note "landed: ..."`, the note to sulphur, the serve line (.bak-1212<letter> first), obligations o671 and o674.
- Not done, with no route yet: one ErosMax audio-ref pair (the driver drive1707.py has no ErosMax mode).

- 15:58 PST: run 6710 handed off waiting on chain1709c (retry_when: ttp detach --check state/runs/6710/chain1709c.rc). Next: read rows-1709.md, judge, push, notes, serve line; then switch-1709.md.

## Run 6716, state 16:26 PST 12-12 (3rd compaction)
Done in this run:
- ROWS note for warm-up job 599 posted (blx04, tree 941156b2a75e: a5 cold 55.1 s with the encoder load 2.10 s once, repeat
  13.44 s, new soundtrack a8 14.05 s with no encoder load, first+last twin 13.16 s). Rows: data/t1709/out/j1212-155221/warm.
- 16:02 PST update: blx04 two-arm job ab.1 is refused since 15:56 PST (serving project's test hold file, ends by 23:54 PST);
  chain1709c (run 6710, detached) keeps retrying every 2 min. The update sends the two-arm job to f201.
- f201 route (loopback forward port 2223) is down since about 16:12 PST: tests at 16:13, 16:14, 16:18, 16:25 PST all refused.
  Nothing staged on f201 yet. No tunnel or login of my own: the new chain waits with one slow test every 3 min.
- 16:20 PST update (order o675, msg 5048): changes nothing here (owners are tasks 1712, 1713, 1717); acked with a note.
- New script written: /home/smarton/fasth3/data/t1709/stage1709g.sh (--link-dest staging against t1707/tree-d9649bb06011,
  checksum mode, exit 255 while the route is down).
Still to write (design in the summary; all under /home/smarton/fasth3/data/t1709):
- chain1709g.sh = chain1709f.sh with: state f201/chain1709g.state, log f201/chainlib-g.log; in _job an explicit
  fasth3-warm-cover f201 right before chain_job; yields (f201/CHAIN-YIELD) when chain-b.state shows ab.1 as job or end;
  staging loop that waits for the route (max 7200 s); one-time WAIT line 15:56 PST to the first submit in
  data/box-hours/<PST date>.tsv; rows through job/rows1709b.py "f201 (160 W limit)" + job/twin1709.py against job 599;
  ROWS note; on a same-job pair stops chain1709c (rc: state/runs/6710/chain1709c.rc) and writes chain-b.stopped.
- job/twin1709.py: first clip of f201's cut arm against job 599's a5-s42 by bytes.
- job/chain1709t.sh = chain1709s.sh waiting on chain-b.done == 0 or f201/CHAIN-END with DONE; then stop chain1709s
  (rc: state/runs/6710/chain1709s.rc) and start chain1709t detached.
Exact next step: write those three, bash -n + ttp killscan, `ttp detach chain1709g --idle-ok "waits on the f201 broker" --
bash /home/smarton/fasth3/data/t1709/chain1709g.sh`, swap chain1709s for chain1709t, ttp note + obligation progress o671
and o674, hand off waiting on f201/CHAIN-END or chain-b.done. Next wake: read rows, judge the pass line, switch tests on
941156b2a75e (blx04), land from a -land branch with ttp push --detach, landed note, serving note, serve line.

## Run 6716, hand-off state 16:36 PST 12-12
- Written and running (all under /home/smarton/fasth3/data/t1709): stage1709g.sh, chain1709g.sh, job/twin1709.py,
  job/chain1709t.sh. Detached from run 6716: chain1709g2 (f201 pair chain; log state/runs/6716/chain1709g2.log, rc
  .../chain1709g2.rc) and chain1709t (blx04 switch tests; waits for a pair on either box). chain1709s was stopped.
  chain1709c (run 6710) still retries blx04 every 2 min (rc: state/runs/6710/chain1709c.rc).
- No device route is open: blx04 held by the serving project's test; f201, f202, om-f3-gbh02, om-f3-gbh01 all refuse ssh
  (shared loopback forward) since about 16:12 PST; fasth3-exabox-conn up exits 1. High notify sent to the coordinator.
- origin/ltx-rt is still 2e1ce1686eb7 (16:35 PST), so the staged trees are the right pair.
- chain1709g ends with f201/CHAIN-END: DONE (same-job pair; it then stops chain1709c and writes chain-b.stopped),
  DONE-SPLIT (an arm a job: say so, blx04 chain left up), HELD, FAILED, ROUTE-DOWN (after 2 h: relaunch it), or
  f201/CHAIN-YIELD (blx04 took ab.1). Rows: rows-1709-f201.md, f201/ROWS-NOTE.txt (post it if f201/ROWS-NOTE.sent is absent).
  The one-time WAIT line (15:56 PST to the first f201 submit) is written by the chain; f201/WAIT-LINE marks it.
Next wake: read f201/CHAIN-END or chain-b.done and the rows; judge the pass line (cut has fewer 'load-cache
MiniMaxH3AudioEncoder' lines, none on a8; picture and sound bytes equal on all four clips between arms); if both chains
ran a pair, stop nothing. Switch tests: chain1709t on blx04 (needs the hold gone); when the f201 route is up, check
whether f201 has the ErosMax and Mystic weights so the switch tests could run there instead. Then: -land branch off
origin/ltx-rt (re-check it is still 2e1ce1686eb7; if moved, rebase and run the pair again), cherry-pick 941156b2a75e,
size check (64 lines), ttp push --detach, ttp note "landed: ...", note to the serving project, serve line
(.bak-1212<letter> first), obligation receipts. Hand-off must say: nothing changed for o675; ErosMax audio-ref pair not
done (driver has no ErosMax mode); the other reference encoders are still unloaded by the same lines.
- 16:34 PST: chain1709g2 stopped and relaunched as chain1709g3 with T1709_ROUTE_MAX=25200 (route wait to about 23:30 PST,
  not 2 h). Wake probe: a pair chain ended (f201/CHAIN-END, chain-b.done, chain1709g3.rc without CHAIN-YIELD, or
  runs/6710/chain1709c.rc) or 18:20 PST passed (obligation progress o671 and o674 is due every 2 h; last 16:33 PST).
  The wake is light: a chain ended -> hand off waiting, wake_tier standard, retry_after_s 0; only the time passed ->
  obligation progress with the state, same probe with a time 1 h 50 min later.
- Landing: make the -land branch AT 941156b2a75e (git branch <branch>-land 941156b2a75e; its parent is the ltx-rt tip
  2e1ce1686eb7), not a cherry-pick, so the pushed commit is the exact head the pair ran on. Only if ltx-rt moved: rebase,
  and the pair runs again on the new head.

## Run 6727 (17:03-17:45 PST 12-12): the memory-row job is staged and its chain runs

Cause of the wake: the 17:03 PST update. Review task 1719 passed head 941156b2a75e; folded follow-up 18723 asks for a
memory row before the push (beside a kept VAE nothing unloads the audio encoder, 346 MB a device).

Done in this run
- The record behind the 1794 MiB figure: task 1689, tt-project/t1689/NOTES.md line 86 (job TOP-1 on yyz2-d30u08, ltx-rt
  54bc1bd94258, 362 frames 1344x768, three video+sound references of 123/174/242 frames, 283,646 rows, 8 forwards):
  1953.1 free / 1793.8 largest free block a bank after each step, of 4074.4 MiB. Read with the encoder unloaded before
  the denoise (the old behaviour); the peak inside a forward is not read.
- Serving's request limits (read only, /home/smarton/sulphur/ltx-server/ltx_server/h3.py lines 26-40): 15 s, 1344x768,
  references at most 9 pictures, 3 videos, 3 soundtracks, 12 in all. Serving builds the reference worker with no
  residency arguments (worker.py:1053-1055): defaults are co-resident ref2va with VAE "keep", the cut's condition
  (pipeline_minimax_h3.py:543-544, 995-996, 2573-2587). Serving's task switch: hotswap.h3_task_swap (hotswap.py:781,
  called at worker.py:1549/1553).
- New files in /home/smarton/fasth3/data/t1709/job/: mem1709.py (driver, MEM1709_PART=a|b, rows in
  out/mem/<part>/mem-<part>.jsonl, .done at a part's end), runmem1709.sh <budget> <a|b|check>, job-m-a.spec,
  job-m-b.spec (TIMEOUT=600), chain1709m.sh. Both parts: transformer_ref + minimax_h3_hyperflow_8step_v1.0, 8 forwards,
  the env keys of tt-project/t1689/job1689.sh.
  a = task 1689's top request (362 frames 1344x768, seed 44, video+sound references of 123/174/242 frames).
  b = a 243-frame reference clip with a soundtrack (loads the encoder), the test's _switch_task(pipeline, "t2va"),
      then a 362-frame first+last clip.
  Each read: free / largest free block a bank, and whether the audio encoder is loaded, after the bind, each step and
  the clip; an allocator error is written to the rows, then the job ends with exit 6.
- CPU checks of the new files: bash -n rc 0, ttp killscan no kills, collect-only 1 test a part, part a's request packs
  to 283,646 rows on rung 326,656 (host check). No device run yet.
- chain1709m launched 17:37 PST (detached from run 6727; rc tt-project/state/runs/6727/chain1709m.rc; log
  Q/chain-m.log; state Q/chain-m.state). It waits for Q/chain-b.done == 0 or Q/f201/CHAIN-END DONE, then sends mem.a
  and mem.b on blx04 (each sent again up to 3 times while it ends with exit 7), writes Q/mem-1709.md and
  Q/chain-m.done (0 = both parts without an allocator error and the tightest largest free block above 300 MiB a bank;
  6 otherwise) and posts a "ROWS memory 1709" note.
- The hold on blx04 lifted: the pair job ab.1 was submitted 17:28 PST as broker job 603 (run folder
  Q/out/j1212-173214).

Risks of the memory job's first device run (from the CPU read)
1. The HyperFlow transformer_ref weights cache on blx04 is task 1524's of 11-14 (link cache Q/dit_cache_mem); a miss
   ends with exit 6 (MEM1709_BUILD=1 converts on the host).
2. _switch_task has not run on this tree with a HyperFlow sharded pipeline.
3. Part a may need more than 3 sends with cold kernels (warm: about 435 s on yyz2-d30u08).
4. The video-reference encoder has no cached weights on blx04: the first run converts them.

Next steps
1. Pair: Q/chain-b.done (0 = pass line met), rows Q/rows-1709.md; judge by the pass line above.
2. Switch tests: Q/switch-1709.md (chain1709t). Memory: Q/mem-1709.md, Q/chain-m.done.
3. All pass: -land branch AT 941156b2a75e, `ttp push --detach`, landed note, note to the serving project (reply to
   aee3a631c6fac52f; say the reload is by preset, VAE mode not keep or a task that is not coresident, not on demand),
   serve line, receipts for o671 and o674.
4. Memory row fails: new head that unloads the encoder for that preset or length with one log line, plus the two lean
   cuts of follow-up 18722 ((a) one method for the release_traces/_release_denoise_traces choice at
   pipeline_minimax_h3.py 2582-2585, 4607-4610, 4887-4890; (b) test_transformer_switch_minimax_h3.py line 202: assert
   the last event is a log line or compare its text); the pair and the review run again on it.
   If the head stays: (a) and (b) are listed in the hand-off as open for the next audio-ref commit on those lines.

## Run 6746 (18:10-18:30 PST 12-12): gate (1) met, the memory chain goes first, switch tests behind it

Gate (1), the pair, is met (cross-job, same box blx04, as the 17:58 PST update allows). Rows: Q/rows-1709.md; ROWS
note posted 18:25 PST.
- base job 611 (17:46-17:51 PST, ltx-rt 2e1ce1686eb7, 1-minute load 40-43): first 44.39 s, repeat 13.122 s, NEW
  soundtrack 16.213 s (encoder load 2.225 s), first+last twin 13.171 s; 2 encoder load lines.
- cut job 621 (18:14-18:20 PST, head 941156b2a75e, load 27-28): first 44.987 s, repeat 13.165 s, NEW soundtrack
  13.978 s (encoder load 0.0 s), twin 13.25 s; 1 encoder load line.
- against the twin of the same job: base repeat -0.05 s, new +3.04 s; cut repeat -0.09 s, new +0.73 s. Saved: about
  2.3 s a request with a new soundtrack. Frames and audio bytes equal, cut against base, on 4 of 4 clips.
- the two-arm job 603 failed (exit 7, out of time at 354 s: another owner's job took the device).

origin/ltx-rt moved to 7521c0d87053 (one commit, cq_dispatch_subordinate.cpp only, +15/-1). The Python tree of a
rebased head equals 941156b2a75e's: the pair and the reviews stand. `ttp push` rebases, so the landed sha differs.

Chains now (blx04 only; routes to f201, yyz2-d30u08 and yyz2-c21u08 are down, one test each):
- chain1709m (run 6727, rc runs/6727/chain1709m.rc): memory rows, gate (2). At 18:28 PST mem.a.1 still refused
  ("a broker update is pending there ... FastH3 submits wait N s more"). End: Q/chain-m.done, rows Q/mem-1709.md.
- chain1709t (run 6716) stopped at 18:27 PST between submits (rc 137, no job was out), so the memory row takes the
  next turn. chain1709u (run 6746, rc runs/6746/chain1709u.rc; Q/job/chain1709u.sh) waits for the memory chain's
  end, then runs chain1709t.sh: Q/chain-s.done, Q/switch-1709.md.
- probe: `bash Q/job/probe1709.sh` passes once the memory chain ended (bound 20:18 PST).

Next step (the wake reads the memory rows, standard tier)
1. Read Q/mem-1709.md and out/mem/<part>/mem-<part>.jsonl. Gate (2) passes only if part a shows "audio encoder
   loaded" yes at each step (the chain's own verdict does not check this cell), no error, and the tightest largest
   free block is over 300 MiB a bank; part b the same after the task switch.
2. Pass: `git branch ttp/t1709-audio-ref-cut-1-keep-the-h3-audio-encode-land-land 941156b2a75e` (only the code
   commit), switch to it, `ttp push --detach` (64 added lines), hand off waiting on its retry_when; then the landed
   note, the note to serving (reply to aee3a631c6fac52f), the serve line, `bin/fasth3-gap-row`, the receipts.
3. Fail: step 4 of the list above (new head that unloads the encoder for that preset or length with one log line).
4. Switch tests: report Q/switch-1709.md when chain1709u ends; they do not hold the push (18:06 PST update).

## Run 6760 (18:58-19:30 PST 12-12): both gates stay on blx04, the wake is mechanical

Updates taken: 18:56 PST (review 1723 passed head 3e5d39a263af, `ttp checks --target origin/ltx-rt` passed 18:44 PST;
land once the memory row AND the device switch tests hold) and 19:08 PST, which replaces the move to f201: the memory
row and both switch tests stay on blx04 (no switch test of ours on a serving box). Sulphur's test hold on blx04 was
lifted about 19:05 PST. Nothing of this run was written, copied or run on f201; left there from the 15:00 PST pair
attempt (ledger #9720, undo `ssh f201 rm -rf /home/smarton/fasth3-f201/t1709`): drive1707.py, in/, job1709.sh,
job1709f.sh, empty res/. The f201 job files designed in this run (job1709x.sh and so on) were never written.

Chains (both alive at 19:15 PST, blx04, one FastH3 job at a time, users' jobs first):
- chain1709m (run 6727, pid 2312136): mem.a.1 refused 27 times so far (hold, then another owner's job waiting, then
  the broker's own post-job gate); it has 120 tries of 120 s (to about 22:20 PST). End: Q/chain-m.done, Q/mem-1709.md.
- chain1709u (run 6746, pid 1069437): waits for the memory chain's end, then runs chain1709t.sh (switch tests: task
  switch each way, weights switch each way). End: runs/6746/chain1709u.rc, Q/chain-s.done, Q/switch-1709.md,
  Q/out/sw-941156b2a75e/{task,weights}.done.

New files (Q/job, killscan clean):
- judge1709.sh: one line `JUDGE1709 mem=<pass|fail|norun|pending> switch=<pass|fail|pending> | why`; exit 0 both
  pass, 6 one failed, 5 memory chain ended with no rows, 1 pending. mem pass = mem-1709.md header "fits" and in both
  parts the cell "audio encoder loaded at each step" starts with yes (b: not unloaded at the switch), error none.
  A chain sent again: write its new rc path to Q/judge-m.rcpath or Q/judge-u.rcpath, or the old rc file ends the wait.
- probe1709b.sh: the wait probe (exit 0 once the judge has a verdict, or at 23:20 PST).
- land1709.sh: runs the judge; on pass makes `ttp/t1709-audio-ref-cut-1-keep-the-h3-audio-encode-land-land` at
  941156b2a75e, switches this worktree to it and runs `ttp push --detach` (prints the marker).

Next step (light wake), by the judge's exit:
- 0: `bash Q/job/land1709.sh`; hand off waiting, light, `retry_when` `ttp push --result <marker>`. When it landed
  (`ttp push --result <marker> --pushed` exit 0): `git switch ttp/t1709-audio-ref-cut-1-keep-the-h3-audio-encode-land`;
  `ttp note "landed: <sha> minimax_h3 ref2va: the audio encoder stays loaded from job to job beside a kept VAE"`;
  serve line: `cp LTX-RT-SERVE.txt LTX-RT-SERVE.txt.bak-1212d` in /home/smarton/fasth3/private/serve, then the landed
  full hash on the `serve:` line with `# set <time> PST (task 1709: the audio encoder stays loaded beside a kept VAE;
  blx04 jobs 611 base and 621 cut: a NEW reference soundtrack costs +0.73 s over its first+last twin, was +3.04 s;
  frames and audio bytes equal 4 of 4 clips; memory row and both switch tests on blx04, Q/mem-1709.md,
  Q/switch-1709.md); before: <the old line's hash and comment>`;
  `ttp note --to sulphur` (reply to aee3a631c6fac52f; ends `[Authored by AI]`): the commit; helps the served case
  h3-10eros-max-r2v (same fused v1t file as its t2va mode, 6 forwards, 10 s 1344x768, quality high only) and any ref2va
  job with a reference soundtrack on a VAE-keep preset; about 2.2-2.3 s less on each job with a NEW soundtrack (encoder
  load 2.23 s -> 0); no request key changes; the encoder is unloaded only by preset (VAE mode not keep, or a
  non-coresident task) or under memory pressure with the log line "audio encoder evicted for memory: the next reference
  soundtrack loads it again", never on demand; the tightest memory row from mem-1709.md;
  `tt-project/harness/bin/fasth3-gap-row ref2va-setup 2.3 <sha> 1709` (check the row name in fasth3-rows-owners.json
  lines 75-82 first); `ttp obligation receipt o671 ...` and `o674 ...`; final result.json: `message` (commit, rows,
  what is left: 0.73 s over the twin, of it 0.23 s over the 0.5 s line = the encoder's forward, cut 4, task 1722),
  `no_push` naming the landed commit, cells premise, note-sent, cpu-tests, device-rows, switch-tests, landed.
- 5 (no job could go): send the chain again, `ttp detach chain1709m2 --idle-ok "waits on the blx04 broker" -- bash
  Q/job/chain1709m.sh`, write the printed rc path to Q/judge-m.rcpath, hand off waiting on probe1709b.sh.
- 6 with mem=fail: ask a standard wake (retry_after_s 0). It reads Q/out/mem/<part>/mem-<part>.jsonl and the job
  log, stops chain1709u (`ttp detach --stop chain1709u`, its switch tests would run on a head that changes), and makes
  the new head: unload the encoder for that preset or length with one log line, never an error; plus the lean cuts of
  follow-up 18722 ((a) one method for the release_traces/_release_denoise_traces choice at pipeline_minimax_h3.py
  2582-2585, 4607-4610, 4887-4890; (b) test_transformer_switch_minimax_h3.py line 202: assert the last event is a log
  line or compare its text); then its pair and review again.
- 6 with switch=fail: standard wake; quote the last 20 lines and the first error line of the job log
  (Q/out/sw-941156b2a75e/*.log) before naming a cause; a job that only ran out of time (exit 7) is sent again.
- 1 at the time bound: `ttp obligation progress o671 "<state>"`, hand off waiting again on `probe1709b.sh <later epoch>`.

## Hand-off of run 6773 (20:16 PST 12-12)

Waiting on both chains: `bash /home/smarton/fasth3/data/t1709/job/probe1709n.sh 1797140100` (0 once both rc files
of run folder 6773 exist, or at 21:35 PST). At 20:14 PST the lane job cutA1 waited on the lock (held by another
project's task since 20:08 PST) and the blx04 submit was refused (another owner's job waits in the broker); both
chains retry by themselves (lane: 12 lock waits of 600 s; blx04: 120 tries 120 s apart).
Still open: ledger #9720 (f201 folder of the old head; undo `ssh f201 rm -rf /home/smarton/fasth3-f201/t1709`,
then `ttp machines change close 9720`), to do in the last run.
