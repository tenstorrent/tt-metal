# t1007 notes (Sol on 15 s Mystic clips). This commit stays off the push branch: land code commits without it.

State at 03:05 PST 2026-11-29 (run 3628). Nothing landed. Deadline for a landing: 20:08 PST 11-29.
**From run 3628 on the current notes are `/home/smarton/fasth3/tt-metal/tt-project/t1007/NOTES.md`** (tracked in the
project root): this worktree sits on the `-land` branch (cut from origin/ltx-rt, code commits only), where this file
is absent. What follows is the 00:45 PST state.

## Orders in force
- Spec, plus the update for user msg 1613 (21:31 PST 11-28; "just re-render, including with chili"): Mystic is served
  fused at 0.25, so every 15 s row is rendered again on `/home/sulphur/models/v1/v1tm025.safetensors` (read only), in
  both orientations (768x1344, 1344x768): reference (5 image references, ref2va), text and start-frame (t2va) at 4 and
  8 steps; Sol (H3_SOL_ATTN=1, tau 1.13, 3 dense steps) against dense, seeds 0-2. No more rows on the 0.75 file.
- Jobs: blx04 broker only, preemptable, 600 s, one at a time. Never a 1200 s or 20-minute job.
- A kind's bound goes to 15 s for a step count only when its portrait and landscape rows both hold; one commit each.
  Task 997 adds the 0.25 file's stem and header hash: rebase on its commit, do not add them here.
- Mystic Full (h3-10eros-max-mystic-nt): no cell; sulphur's Full-steps workers get no Sol env (h3.py SOL_MODES).

## Done
- 0.75 file: chains stopped, blx04 job 281 cancelled, exabox copy stopped and its pieces removed, ledger closed.
  Two cells were rendered before the update (code d80644b84b6, out-d80644b84b67/):
  p4 = mystic-r2v5-15s-4-portrait, job 275: dense 21.39 s a clip, Sol 20.42 s (4018 ms a dense forward, 1 sparse forward).
  p8 = mystic-r2v5-15s-8-portrait, job 279: dense 37.5-37.7 s, Sol 32.3-32.6 s (5 sparse forwards).
  Their clips and rows are in the sheet under `fuse075/`, labelled '0.75 fuse, not served'. Run 3585's post1007 job
  still scores them (post/p4.*, post/p8.*); detached `stop075` (run 3603) stops it after p8.done.
- 0.25 tooling, in tt-project/t1007/ (root commits 7c9cdf410b1, 3d566b5fca0):
  `q{r,t,i}{4,8}{p,l}.plan` (12 cells), `prepq1007.sh` (file whole? fixtures, tree snapshot, link to sulphur's converted
  weights or a link into data/shared/v1tm025 for our own conversion; exit 4 = file not whole), `goq1007.sh` (starter: waits on prep, then
  `chain1007.sh q`), `postq1007.sh` (per label: table, background measure, VBench; keeps rows.json current and notes
  each orientation's Sol clips), `rowsq1007.py` (sheet + rows.json), `wakeq1007.sh [r|all]` (wake probe).
- Driver: stem `v1tm025` has no Sol preset on today's tree, so `drive_t1007.py` adds it to EROS_MAX_TURBO_STEMS for the
  rows (recorded as `stem_patch`) and asserts the Sol arm ran tau 1.13 / 3 dense steps / 0 dense layers.
  Portrait start-frame cells use frame 0 of the portrait 0.75 reference clips (fixtures/cases025.json).

## Running (detached)
- `goq1007` (run 3618, relaunched 00:40 PST 11-29; rc file tt-project/state/runs/3618/goq1007.rc; the run 3612 one
  was stopped): the file is whole since 00:30 PST in `/home/sulphur/models/v1/staging-m025/` and may move to
  `/home/sulphur/models/v1/`; `file025.sh` resolves it (v1/ first, a folder with a `.part` skipped) at each poll
  (`prepq1007.sh`: 40222982784 bytes, sha256 947beb86...a421, sulphur's .sha256 beside it, header hash f0e1d2f0...)
  and at each job start (`run1007.sh`: size and header hash). Then:
  1. if sulphur's converted folder is complete it links it; else the chain's first job is `qconv`: one 900 s
     preemptable blx04 job (budget 860 s; the only job over 600 s, never 1200) that builds the pipeline and writes the
     converted weights into `/home/smarton/fasth3/data/shared/v1tm025/comfy_pruned_v1tm025_<bytes>_resident_adaln/
     TP4_0_SP8_1_mesh4x8_bf16` under `flock /home/smarton/fasth3/data/shared/v1tm025.lock`, then `CONVERTED.ok`
     (source sha256, file count, PST time) and a `ttp note` for task 997. No CPU route exists (cache.py converts on
     the device); sulphur's write alone took 501-527 s. No conversion unless `fasth3-blx04-disk` passes and the data
     folder is under 720 G (673 G at 23:31 PST); else a note and exit 6. Ledger entry #6641 (expires 12-05).
  2. the 12 labels, one 600 s job each: qr4p qr4l qr8p qr8l qt4p qt4l qi4p qi4l qt8p qt8l qi8p qi8l, on
     origin/ltx-rt's tip when the wait ends (bc83f80b9d3 has the v1tm025 preset; kept in tt-project/t1007/goq.commit).
  qconv failing (3 tries on a preempt or exit 7) stops the chain. Gives up after 14 h (exit 5, about 13:30 PST).
  State: tt-project/t1007/goq1007.status, chain1007q.results, chain1007q.<label>.end.
  Clips: /home/smarton/fasth3/data/t1007/out025-<sha12>/<cell>/.
- `postq1007` (run 3603, still running): post steps per label into
  /home/smarton/fasth3/data/t1007/post/<label>.{table.txt,bg.jsonl,vb.txt,done}.
- Sheet: /home/smarton/fasth3/private/sol-mystic-15s-sheet/ (rows.json; 0.25 clips in the folder, 0.75 in fuse075/).

## Open dependency
- None on sulphur's copy any more. Never open a `.part` file, never copy from om-f3-gbh01, never write under /home/sulphur.
- A qconv job that cannot end in 860 s (unmeasured on our side) would need another route: wake, then decide.

## Next
1. Wake on `bash tt-project/t1007/wakeq1007.sh r` (its default run folder is 3618) (the four reference labels' post steps
   done, a failed label or qconv, the starter ended other than 0, the post job ended), then `wakeq1007.sh all`.
2. Per cell: table (clip seconds dense and Sol, reconcile), background measure against dense, VBench, audio, a
   side-by-side look. A kind that swims: numbers and sheet path to the coordinator and sulphur at once, land nothing.
3. Per kind and step count that holds in both orientations: rebase on task 997's stem/hash commit, raise that digest's
   bound to get_num_frames(15) in its own commit with a host test that fails on the base, `ttp checks --target
   origin/ltx-rt`, ponytail lane, one default-path device run (H3_SOL_ATTN unset), size check, `ttp push --detach`
   from a -land branch, `ttp note "landed: ..."`, reply to sulphur, `bin/fasth3-gap-row`.
4. Second box (exabox copy of the 0.25 file) only if, after the first two blx04 jobs, the rows left need over 3 box-hours.
