# Task #1150 notes (order 2483: the four speed defaults off, pairs, split, cost, switches for sulphur)

Times are PST, 2026-12-02. Outputs: `/home/smarton/fasth3/private/four-defaults/` (RULE.txt, TABLE.txt,
pages/index.html, pairs/, crops/, clips/index.jsonl). Data: `/home/smarton/fasth3/data/t1150/`.

## State (08:45, end of run 4183)

- RULE.txt written 07:33, addendum 08:04, both before the clips they judge were opened. Never rewrite it.
- The four off switches (tree ltx-rt 9cf21b09f31b): `MINIMAX_H3_AGMM_MODE=accurate`,
  `MINIMAX_H3_QKV_MM_FIDELITY=hifi2`, `MINIMAX_H3_FF_UP_MM_FIDELITY=hifi2`, `MINIMAX_H3_SDPA_MM_FIDELITY=hifi2`.
  In serving they are `BASE_MATMUL_ENV` (sulphur `ltx_server/h3.py`), part of the DiT build env: worker start or
  model swap, never per request; switched per box by `BASE_MATMUL_BOXES` (f302 has them since c75421de8).
- Coordinator update of 07:40: no v1t arm and no Mystic 8 arm is rendered here; the front-door clips
  (`/home/smarton/chat-run/hf/{row44,alley,canary}`) and #1125's blx04 pair (jobs 155, 165) are on the page by path.
  Chains `mb`/`ma` (Mystic arms) were stopped before any submit.
- Reconcile (done, notified 08:15): the four-on arms differ (job 155 static 0.50 / 0.36, f301 0.33 / 0.23) because
  f301 alone runs a temporal denoise on its streamed encode (`TEMPORAL_VF`, `TEMPORAL_FILTER_BOXES`). The same
  filter on job 155 gives 0.303 / 0.218. No load or call switch differs. Files: `pairs/reconcile/`.
- Nine pairs built, with numbers, stills, face crops and reads: own-v1t8-ex4, fd-v1t8-ex4, fd-v1t8-alley,
  fd-v1t4-ex4, fd-v1t4-alley, fd-m8-ex4, fd-m8-alley, s3-49-ex4, s3-49-alley. All notified with paths.
- own-v1t8-ex4 (jobs 155 against 165) shows the gain by RULE.txt: detail +11% / +10%, static -28% / -26%,
  brightness no difference. Note to sulphur ccc4c2117fec789b (08:31): the switches, worker start, the pair, the
  cost; it promises the single switch once the split has run.
- Cost from logs: front door +2.8 to +3.7 s on 8 forwards (+15 to +21%), +1.4 to +1.7 s on 4; blx04 1.81 against
  2.29 s a forward. Per-switch cost: on no record; it comes from the split arms' forward times.

## The split (waiting in blx04's line)

Six one-clip jobs on the served tree 9cf21b09f31b, hedgehog start frame seed 44, 8 forwards, token
`ex4s-10-f8-a-s44`. Own ends, because jobs 155 and 165 ran on tree 3159993419c8 with #1125's driver.

| sequence | chain | label | arm |
| --- | --- | --- | --- |
| q1 | e0 | v1t | the four on |
| q1 | og | v1t.og | matmul mode accurate only |
| q2 | e1 | v1t.b | the four off |
| q2 | of | v1t.of | FF-up hifi2 only |
| q3 | ox | v1t.ox | ring SDPA hifi2 only |
| q3 | oq | v1t.oq | to_qkv hifi2 only |

- Launched 08:17 as detached jobs q1, q2, q3 of run 4183. Submits were refused while 8 FastH3 jobs waited;
  e0's job 201 got in at 08:41. Each chain writes `<name>.{log,state,results,ran,done,post.log,exported}` here.
- `pgs2` (detached, `after1150.sh`): waits for q1, q2, q3, reports each exported clip, then runs
  `page1150.sh pairs method index table`. Its end marker: `tt-project/state/runs/4183/pgs2.rc`.

## Run 4207 (09:28 to about 10:05): the own pairs ordered at 09:15, proof by script, the watcher

- Coordinator updates of 09:15 and 09:45: pairs with both clips ours for ErosMax + Mystic 8 and for v1t at 4
  forwards, both scenes, each arm proved from its job log's `load_switches=` line; each pair in the chat the minute
  it exists; the sulphur note if the Mystic 8 pair shows the gain by RULE.txt (never rewritten); milestone
  `own-pairs` of o439 due 13:00.
- Real job count: 2 new jobs. The 4-forward clips of both scenes (and the 8-forward alley clip, optional) ride the
  split's end jobs 201 (v1t) and 203 (v1t.b) through `extra-<label>.plan` / `extra-<label>.opt`, which run1150.sh
  reads when the job starts. The Mystic arms are chains `ma` (v1tm025) and `mb` (v1tm025.b), detached from run
  4207, plan `ex4s-10-f8-a-s44,alley-10-f8-a-s6`. They are refused while three t1150 jobs are in the line and
  submit by ticket order as places free (before og, of, oq, which were refused later).
- run1150.sh sets `MINIMAX_H3_LOWRES_STEPS=0` at load too; chain1150.sh CAP is 12. Committed 76ab55a9a8da.
- post1150.py steps added: `proof` (each own pair's arms from the broker log header of the record's job:
  `pairs/proof.json`; TABLE.txt carries the line), `tell <pair>...` (`pairs/tell-<pair>.txt`, the chat text by
  script: paths, proof, device seconds, PSNR, method.py numbers), `tellsplit` (`pairs/tell-split.txt`).
- `own1150.sh` (detached as `own2` of run 4207; `own` was its first start, stopped by me to add a line): every
  minute, for each pair of TELL whose two clips are exported it runs `page1150.sh "pairs <new>" method proof index
  table "tell <new>"`, posts the text with `ttp notify --severity normal`, writes
  `/home/smarton/fasth3/data/t1150/own/told/<pair>`; the four one-off split pairs are built quietly
  (`own/built/<pair>`); with all six split arms in it posts `tell-split.txt` (`told/split`). It files the own-pairs
  receipt (`own/receipt-own-pairs`) once the four pairs are notified and their proofs are ok. Log: `own/own.log`.
- `probe1150.sh` (the `retry_when`): wakes a run when a told pair has no `own/read/<pair>` (4 minutes after the
  newest told marker), a detached job is lost, a chain's `.done` holds a failure code, own2 ended, or 12:15 passed
  without the receipt. The run that handles a wake writes `own/read/<pair>` or `own/seen/<what>`.
- Frame 0 (the reconcile lead): serving's `pin_first_frame` (sulphur `ltx_server/h3.py`) replaces the decoded frame
  0 with the start picture and fades the difference out over frames 1 to 7; our driver exports the model's own
  frame 0. RULE.txt's measures start at frame 24 on both, so the pin touches none of them. In sections1150.json.
- 09:47: after task 1143's job 200 the broker isolated chip 18 (AER burst) and held the device for its own recovery
  (`fasth3-box-health blx04`: "broker mid-recovery ... held for self-heal"). Jobs 201, 203, 205 keep their places.

## Run 4216 (from 09:58): after the host reboot

- 09:51 to 09:56: the broker power-cycled blx04 for chip 18 (its job 218), the host rebooted. Jobs 201, 203, 205
  expired in the line ("the host rebooted since it was queued"), every detached job of runs 4183 and 4207 died
  (q1, q2, q3, pgs2, ma, mb, own2). No clip had been rendered: `out/` was empty.
- 09:59 relaunched, detached from run 4216, the own pairs first (three places a task):
  s1 = ma (v1tm025) then e1 (v1t.b) then og; s2 = mb (v1tm025.b) then ox then of; s3 = e0 (v1t) then oq.
  ma is job 223 (started 10:01), mb job 224. e0 and e1 carry the 4-forward clips of both scenes through
  `extra-<label>.plan` (and the 8-forward alley clip as optional), as before.
- The watcher is `own3` of run 4216 (same own1150.sh); `after1150.sh` (pgs2) is not relaunched: the watcher builds
  the pairs, the last run rebuilds the whole page with `./page1150.sh pairs method proof index table`.
- probe1150.sh now looks at run 4216's s1, s2, s3, own3.
- ErosMax + Mystic 8, both clips ours: job 223 (v1tm025, the four on, 10:00:47, 126 s) and job 224 (v1tm025.b, the
  four off, 115 s), two clips each, proofs ok (`pairs/proof.json`), same start noise in A and B on both scenes.
  own3 built and told both pairs at 10:07; I read the stills and marked `own/read/own-m8-ex4`, `own-m8-alley`.
  - own-m8-ex4: does NOT show the gain by RULE.txt. Detail -2% at frame 24, +24% at frame 120 (0.792 / 0.696
    against 0.78 / 0.865); static text +14% in B (a leaf moves into the window), leaves -1%; brightness B 1.9
    levels further at frame 24, equal at frame 120. By eye B is crisper at frame 120 (eyes, sign letters). The arms
    part (20 dB at frame 24, 17 dB at frame 120): the backdrop changes by frame 60 in B, by frame 121 in A.
  - own-m8-alley: different pictures from frame 0 (17 dB): no verdict. Face: glasses in 5 of 5 frames in both.
  - No note to sulphur for it (the rule's trigger is not met). The v1tm025 tree default stays as it is.
  - Cost from the two records: 1.81 against 2.29 s a forward (hedgehog), 1.78 against 2.25 s (alley); the alley
    clip 16.8 against 20.3 s.
- A `ttp notify` made while a run of this task is alive (the watcher's too) is queued and sent when that run
  ends: a run that has posted a pair ends soon after with `waiting`.
- 10:10: job 227 (e0, v1t, the four on: hedgehog 8 forwards, both scenes at 4 forwards, alley 8 optional) started;
  job 232 (e1, v1t.b) fifth in the line; job 235 is the next one-off arm (ox). og, of, oq submit as places free.

## Run 4230 (10:22 to about 10:35): woken by the coordinator's 10:10 update, nothing new from the line yet

- The update asked for the commit of mkreads1150.py: already in ee6364bf14f2; `tp-commit --check` listed none.
- Job 227 (e0, v1t, the four on) ended 10:12 with 4 clips: hedgehog 8 and 4 forwards, alley 4 and 8 forwards.
- check-tree built: job 227's hedgehog 8-forward clip is byte-identical to task 1125's job 155 clip (`cmp` of the two
  mp4 files; PSNR inf at every frame; a forward 1.808 against 1.809 s). The tree (3159993419c8 against the served
  9cf21b09f31b) and the driver do not move the four-on arm, so jobs 155 and 165 stand as split ends too if job 232
  is late. check-route (f301 front door against job 227): 25 dB again, static 0.326 / 0.225 against 0.498 / 0.358.
  Both are in mkreads1150.py (reconcile and split sections) and on the page.
- 10:30: job 232 (e1, v1t.b: the four off, with the 4-forward clips) third in blx04's line behind task 1143's jobs
  230 and 231; 235 (ox) sixth, 237 (oq) eighth; og and of submit as places free. own3, s1, s2, s3 alive.
- No pair was posted in this run. The wait and its probe are unchanged (probe1150.sh).

## Run 4235 (11:08 to about 11:30): the reads of the four pairs told at 11:02

- Woken by probe1150.sh: own-v1t4-ex4, own-v1t4-alley, own-v1t8-alley and split-ends told by script, stills unread.
- All their stills read (an AI's read; nobody watched motion), posted with three `ttp notify --severity normal`
  (split-ends; own-v1t4-ex4; the two alley pairs in one), added to `reads` in mkreads1150.py, `own/read/<pair>`
  touched for all four. Texts kept in state/runs/4235/reads/.
  - split-ends (jobs 227 and 232, served tree): shows the gain by RULE.txt (detail +11% / +10%, static -28% / -26%,
    brightness no difference, the 4x crop agrees). Second pair of jobs after 155 and 165.
  - own-v1t4-ex4: does not (detail +8% / +9%, static -28% / -19%: small; B's backdrop turns into plants from about
    frame 121).
  - own-v1t4-alley, own-v1t8-alley: no verdict (different pictures from frame 0, addendum 3); face crops read: the
    same count in both arms of each.
- Cost lines of jobs 227 and 232 and of the ring SDPA arm are in the cost section; "Not checked" and the split's
  state rewritten.
- Split: ox (job 235, ring SDPA alone) ended 11:10: shares 101% / 34% (detail f24 / f120) and 51% / 48% (static
  text / leaves) at +0.35 s a forward: alone it does not carry the gain. oq (job 237) ended 11:17, its pair not built
  yet at 11:18; og (job 243) and of (job 246) wait in blx04's line. The watcher (own3 of run 4216, pid 1103189) builds
  the one-off pairs quietly and posts `tell-split.txt` when all four are built.
- Note 0a2eb137385c9a72 to sulphur (11:18, no request): gain shown at 8 forwards on the hedgehog twice, not at
  4 forwards, not on Mystic 8, no verdict on the alley, cost, ring SDPA alone not enough, the switch note follows.
- The clip index's "3 record errors" are the three split arms whose clips do not exist yet (4 before ox ended).
- No device job was submitted in this run.

## Run 4245 (12-02, 11:55 to 12:10 PST; woken by the coordinator's 11:45 update)

- The update said all six chains had ended and nothing of ours was left in blx04's line. Not so: `tt-device-mcp
  status` at 12:00 showed job 243 (og, matmul mode alone) at place 2 and job 246 (of, FF-up alone) at place 5, chains
  s1/s2 and the watcher own3 alive. Acked by `ttp note`. No job submitted.
- Read split-ox (ring SDPA alone, job 235) and split-oq (to_qkv alone, job 237): numbers from `pairs/tell-split-o?.txt`
  and TABLE.txt, stills `crops/split-o?-detail.png` and `-framediff-text.png`.
  - to_qkv alone: static -26% / -23% (92% / 90% of the four-off gain): carries the static-region gain by the two-thirds
    test, +0.02 s a forward (1.829 s). Detail +0% / -3%: none. Crop like as served.
  - ring SDPA alone: detail +11% / +3% (101% / 34%), static -14% / -12% (51% / 48%), +0.35 s a forward (2.154 s). The
    crop shows the eyelashes of the four-off clip. Carries neither measure alone.
- Reads, split section, per-switch cost line and "Not checked" rewritten in mkreads1150.py; table and page rebuilt
  (commit 2cb1989a2169). Posted by `ttp notify` (queued to the run's end). Progress on o439 and o423.
- Note 81bd1f2ca4e83fa9 to sulphur (12:02, no request): the two arms' numbers, to_qkv alone brings most of the
  static-region gain at almost no cost, the last note follows when og and of end.
- `own/read/split` is not touched: the split is not complete.

## Next run, as planned at the end of run 4245 (woken by probe1150.sh; done in run 4253, below)

1. `bash probe1150.sh` says why. `/home/smarton/fasth3/data/t1150/own/own.log`, `told/`, `built/`, each chain's
   `.results`. A failed job: its last 20 log lines and first error line before any cause is named.
2. The split (`told/split`, `pairs/tell-split.txt`, TABLE.txt "The split by the numbers"): which switch carries the
   gain by the two-thirds test (at both points of detail and of static), or the shares if it is shared; the cost a
   forward of each one-off arm; whether the low-step file splits like task 1143's 50-step Mystic build (there the
   ring-attention matmul alone brings the face back, +0.34 s a forward; matmul mode +0.05 s and FF-up +0.045 s alone
   do not; here ring SDPA alone gives 101% / 34% of detail and about half of static). Read the 4x detail crops of
   the one-off pairs (`crops/split-o?-detail.png`) for the by-eye half. Post the read with `ttp notify --severity
   normal` (the ox and oq halves were posted in run 4245: only og, of and the final answer on detail are new);
   send the last note to sulphur naming the switch or the shares (`ttp note --to sulphur`, under 4,000
   characters, ends `[Authored by AI]`; it follows notes ccc4c2117fec789b, 0a2eb137385c9a72 and 81bd1f2ca4e83fa9). Rewrite the split
   and cost sections in mkreads1150.py, then `python3 -B mkreads1150.py && python3 -B mkpairs1150.py &&
   ./page1150.sh table`. `touch own/read/split`.
3. Mystic 8 (own-m8-ex4, own-m8-alley) does not show the gain by RULE.txt (read in run 4216): no tree default
   change for v1tm025 is supported; say so in the hand-off.
4. Receipts: o423 and o439 final receipts when the table is checked (`ttp obligation receipt <id> "<evidence>"`);
   the own-pairs milestone receipt was filed at 11:02 (`own/receipt-own-pairs`). Progress on both every 2 h.
5. Final hand-off `no_push`; ledger entries 6964 and 6967 of blx04 are closed when the task ends
   (`ttp machines change close <id>`); remove the mktemp scratch.

## Run 4253 (12:38-12:50 PST 12-02): the split read to its end; the task is finished

- Jobs 243 (og, matmul mode alone, ended 12:14 PST) and 246 (of, FF-up alone, ended 12:35 PST) completed; the
  watcher own3 ended rc 0 at 12:37 PST. All eight jobs are used (223, 224, 227, 232, 235, 237, 243, 246). No job
  was submitted in this run.
- The answer (TABLE.txt "The split by the numbers" and "The split"): no single switch carries the whole gain.
  Static regions: to_qkv at hifi2 alone, 92% / 90% of the four-off gain, +0.02 s a forward. Detail: shared; ring
  SDPA alone 101% / 34% (frames 24 / 120, +0.35 s a forward), FF-up 22% / 40% (+0.04 s), matmul mode 1% / 7%
  (+0.05 s), to_qkv 1% / -33%. The shares at frame 120 add up to 48%. All four off: +0.49 s a forward, about
  +3.9 s a clip at 8 forwards.
- Reads `split-og` and `split-of`, the cost line per switch, the split section, "Not checked" and "Told to sulphur"
  were written in mkreads1150.py; TABLE.txt and pages/index.html were rebuilt (19 reads, 6 sections, 42 clips,
  21 pairs, every proof ok). `own/read/split` is set.
- Told: note 74accf8e2605a87e to sulphur at 12:40 PST (no request, the last); `ttp notify` to the user at 12:42 PST
  (queued to the run's end). That alert names 12:55 PST for the note: wrong, 12:40 PST is right; the table has 12:40.
- Mystic 8 (v1tm025) does not show the gain by RULE.txt: no tree default change for it is supported by this task.
- Disk: /home/smarton/fasth3/data/t1150 trimmed from 4.5 G to 175 M (jit copy, tree snapshot and weight links
  removed; out/, tmp/, frames/, own/ kept because page1150.sh reads them). Ledger entry 6967 closed; entry 6964
  edited to the 175 M that is left, it ends 2026-12-09 07:47 PST (undo: `rm -rf /home/smarton/fasth3/data/t1150`).
- Not done, named in the hand-off: no arm with two of the four off (to_qkv + ring SDPA), no VBench or
  background-stability row, nobody watched motion.

Nothing is left for a next run.
