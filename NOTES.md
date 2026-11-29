# t1007 notes (Sol on 15 s Mystic clips). This commit stays off the push branch: land code commits without it.

State at 22:40 PST 2026-11-28 (run 3603). Nothing landed. Deadline for a landing: 20:08 PST 11-29.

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
  weights; exit 4 = file not whole, 5 = no converted weights), `goq1007.sh` (starter: waits on prep, then
  `chain1007.sh q`), `postq1007.sh` (per label: table, background measure, VBench; keeps rows.json current and notes
  each orientation's Sol clips), `rowsq1007.py` (sheet + rows.json), `wakeq1007.sh [r|all]` (wake probe).
- Driver: stem `v1tm025` has no Sol preset on today's tree, so `drive_t1007.py` adds it to EROS_MAX_TURBO_STEMS for the
  rows (recorded as `stem_patch`) and asserts the Sol arm ran tau 1.13 / 3 dense steps / 0 dense layers.
  Portrait start-frame cells use frame 0 of the portrait 0.75 reference clips (fixtures/cases025.json).

## Running (detached, run 3603)
- `goq1007`: waits for the whole file and sulphur's converted weights, then the chain in this order:
  qr4p qr4l qr8p qr8l qt4p qt4l qi4p qi4l qt8p qt8l qi8p qi8l. State: tt-project/t1007/goq1007.status,
  chain1007q.results, chain1007q.<label>.end. Clips: /home/smarton/fasth3/data/t1007/out025-<sha12>/<cell>/.
  It asks sulphur (reply to 77fab95792b0a9ad) at 00:30 PST if the file is not whole, and if the weights are missing
  90 min after it is. The chain goes on after one failed label and stops after two in a row.
- `postq1007`: post steps per label into /home/smarton/fasth3/data/t1007/post/<label>.{table.txt,bg.jsonl,vb.txt,done}.
- Sheet: /home/smarton/fasth3/private/sol-mystic-15s-sheet/ (rows.json; 0.25 clips in the folder, 0.75 in fuse075/).

## Open dependency
- Sulphur's converted weights of the 0.25 file (/home/sulphur/tt_dit_cache/minimax-h3-v1/minimax-h3/): none at 22:30 PST.
  Our data folder is at 796 of 800 G, so a 41.5 GB conversion of our own has no room (and its 510 s of writes do not
  fit a 600 s job beside clips). Note b7213f505bf0eb07 to sulphur (file name served, first load on blx04): no answer yet.
- The file copy: 33.4 of 40.2 GB at 22:29 PST, slowing (about 0.04 GB/min).

## Next
1. Wake on `bash tt-project/t1007/wakeq1007.sh r` (the four reference labels' post steps done, or something broke),
   then `wakeq1007.sh all`.
2. Per cell: table (clip seconds dense and Sol, reconcile), background measure against dense, VBench, audio, a
   side-by-side look. A kind that swims: numbers and sheet path to the coordinator and sulphur at once, land nothing.
3. Per kind and step count that holds in both orientations: rebase on task 997's stem/hash commit, raise that digest's
   bound to get_num_frames(15) in its own commit with a host test that fails on the base, `ttp checks --target
   origin/ltx-rt`, ponytail lane, one default-path device run (H3_SOL_ATTN unset), size check, `ttp push --detach`
   from a -land branch, `ttp note "landed: ..."`, reply to sulphur, `bin/fasth3-gap-row`.
4. Second box (exabox copy of the 0.25 file) only if, after the first two blx04 jobs, the rows left need over 3 box-hours.
