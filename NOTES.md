# task #1205 notes (LightX2V first+last-frame job: uneven cadence / held frames)

Times PST. Output folder: /home/smarton/fasth3/private/lx-fl-pops/repro/ (RULE.txt, pops.py, holds.py, hostdec.py, read1205.sh,
REPORT-0030.txt, meas/, clips/, look/). Device data: /home/smarton/fasth3/data/t1205/out/<label>/ (blx04 ledger entry 7126).
Drivers (tracked, branch fasth3-opt): tt-project/t1205/{drive_t1205.py,run1205.sh,chain1205.sh,runm1205.sh,drive_main1205.py,blx04-submit.sh}.
Main's tree built by this task: tt-project/worktrees/t1205-main (ef845e9eb28a).

## State at 02:10 PST 12-03 (run 4439)
Verdict on the exact job (hedgehog ex4 first+last, seed 44, 243 frames, noise sha 66c38c4a09d805db): blx04 reproduces the chat's
fault, and tt-metal main and the served commit show the same on the same noise. So: no fix to land for this job; the answer is
a remedy proposal with a pair. Table: repro/TABLE.txt (made by `python -I table.py` from meas/*.txt and meas/*.holds.txt).

| arm | job | R lossless / export | held |
|---|---|---|---|
| ltx-rt head 51a4e808fa4c as served (lxh-e) | 366 | 0.29 / 0.18 | 12 |
| tt-metal main ef845e9eb28a (mlx-e) | 370 | 0.33 / 0.18 | 12, same frames |
| served commit 9cf21b09f31b (lxhs-e) | 379 | 0.34 / 0.20 | 12, same frames |
| 8 forwards (lxhv-f8-e) | 378 | 0.39 / 0.24 | 13, more static flicker |
| LCM sampler | 378 | 0.27 / 0.21 | 20 |
| video shift 3.0 / 9.0 | 378 | 0.40 / 0.28 and 0.35 / 0.21 | 29 / 11 |
| seed 45 | 378 | 0.31 / 0.21 | 16 |
| 5 s (124 frames) | 378 | 0.63 / 0.59 | 0: clean |
| CPU repair after decode, dejudder.py mid, on job 366's frames | none | 0.60 / 0.55 | 0 |

- The f202 clip's index is 2 ahead of ours (ffmpeg repeats its first frame twice): same pattern, lowest at render n mod 8 = 3, 7.
- The holds are in the DiT's latents on both trees (hostdec.py, latd.py), 10 s clips only.
- Start-frame-only clip (not the order's job), same noise 3cf73970d8b8d41b: main 10 holds, R 0.69 / 0.58 (job 370); head 20 holds,
  R 0.41 / 0.27 (job 366); served commit 21 holds, R 0.32 / 0.21 (job 379). Same places, shallower on main (look/*-a-s44.crops-8-23.png).
  Bisect arms: job 387 (lxb: head + MINIMAX_H3_AGMM_MODE=balanced) and job 388 (lxq: head + the four matmul settings serving sets for
  10Eros-Max V1: QKV hifi2, AGMM balanced, FF up lofi, SDPA lofi), each the a clip then the e clip.
- Lengths 8, 6, 9, 7 s on the exact pictures: job 386 (lxhl).
- Pair: repro/clips/pair4-lxh-e-s44-vs-mid.mp4 (as served left, repaired right, difference x8 under each).
- chainm and chainb ended 143: stopped by me by pid (their jobs were no longer needed); job 376 was cancelled by id before it ran.

## Device jobs (blx04 broker; 12 jobs / 120 box-minutes allowed)
366 (277 s), 370 (~600 s, exit 7 OutOfTime, clips kept), 373 (99 s, exit 6: my driver's guard), 378 (229 s), 379 (153 s),
386, 387, 388 queued at 02:10 behind another project's job 380. 376 never ran.
Readers (detached, run 4439): reads2 (386 and 387's clips), reads3 (388's); markers /home/smarton/fasth3/data/t1205/tmp/reads{2.l,2.b,3.q}.done.

## Next
1. When the markers exist: `python -I table.py` in the repro folder; look.py stills of lxb-a, lxq-a at 8-23 beside mlx-a's.
2. Finish repro/PROPOSAL.txt (PENDING lines), `ttp note --reply 66fba9e8d523c0ac` to sulphur, one `ttp notify`, then
   `touch /home/smarton/fasth3/private/urgent-2698-answered`. result.json with `no_push`.

## Reading a clip
fasth3-cpu bash /home/smarton/fasth3/data/t1205/tmp/read-one.sh IN.yuv NAME  -> clips/NAME.mp4, .diff.mp4, meas/NAME.txt, meas/NAME.holds.txt

## State 02:52 PST 12-03 (run 4439, handed off waiting) - MAIN TARGET IS NOW THE CHAIN (user msg 2747, order o469)

Cadence work is finished as findings: `/home/smarton/fasth3/private/lx-fl-pops/repro/PROPOSAL-CADENCE.txt` (final).
Cadence-only jobs 387, 388 (and resubmits 394, 395) were withdrawn unrun. Job 386 (lengths 6-9 s) ran: figures in
PROPOSAL-CADENCE.txt, stills not looked at.

Chain target: smallest change that keeps a chained LightX2V stream's detail level over 8 clips with no visibly soft clip.
- Rule, written before any chain clip, never rewritten: `repro/RULE-CHAIN.txt`.
- Driver: `tt-project/t1205/drive_t1205.py` (arms a, b06, b09, bf06, c95, c85, d, e9, e3; tokens `<arm>-k<1..8>`, label
  `lxhc`, outputs `/home/smarton/fasth3/data/t1205/out/lxhc/`).
- Chain `c` (detached as `chainc`, run 4439): the 4-clip rows of all nine arms, at most 5 jobs, `T1205_CAP=20`.
  State: `tt-project/t1205/c.{state,log,ran,results,done}`. First job 397, handed in 02:40:09 PST, behind quad's 391 and
  task #1216's 396 at 02:51 PST.
- Watcher `chainw` (detached, run 4439): `repro/chainwatch.sh c` runs `chainmeas.py` (through fasth3-cpu) when a clip is
  kept and `chaininterim.py` every minute -> `repro/CHAIN-INTERIM.txt` (job states, the line, rows). Ends with `c.done`
  or after 3 h. Static parts: `repro/chain-known.txt`, `repro/chain-expected.txt`; the look column: `repro/chain-looks.json`
  ({arm: words}), written by hand after the look.
- Stills for the look: `fasth3-cpu python -I repro/chainlook.py ARM [K ...]` -> `repro/look/chain-ARM-kK.png` (NOT yet
  run on real clips).
- Count for this target: 1 of 14 blx04 jobs (397), 0 of 100 box-minutes.

Next steps on the wake (job 397 ended):
1. Read `repro/meas/chain.txt` and CHAIN-INTERIM.txt; check each clip's record (seed, forwards, chain source).
2. Stills of a, b06, b09 (clip 1 and last) with chainlook.py; LOOK; write `chain-looks.json`; no number quoted before.
3. When c95 exists: its record's `keyframe_noise_aug_ran` must read 0.95 (chainmeas prints `aug ran`).
4. After the 4-clip rows: clips 5-8 of the baseline and of each arm level at 4 (new chain `c2`, plan
   `a-k5,<arm>-k5,...`; add `c2` is already in chaininterim.py's CHAINS; start a watcher for it).
5. Pair video (baseline chain beside the arm, difference video under each, recipe of read1205.sh), then the chain
   PROPOSAL.txt (the old cadence draft in PROPOSAL.txt is superseded by PROPOSAL-CADENCE.txt), the reply to sulphur
   (`ttp note --reply 66fba9e8d523c0ac`), the marker `/home/smarton/fasth3/private/urgent-2698-answered` only after the
   remedy (or 'no arm holds') went to the chat and to sulphur.
6. HyperFlow 8 chain is task #1216's (its job 396); cite its rows, render none.
One `ttp notify` for the 03:00 PST deadline was queued at 02:46:48 PST (sent when the run ends; cut at 2000 characters).

## State 04:18 PST 12-03 (run 4453, handed off waiting on blx04 job 411)

Chain target (user msg 2747): every chain arm has ended (blx04 jobs 397, 405, 406, 409; label lxhc, 68 clips kept).
- Final table and verdict: `/home/smarton/fasth3/private/lx-fl-pops/repro/PROPOSAL.txt` (proposal, not landed). Rows and
  tone columns: `repro/CHAIN-INTERIM.txt` (first-piece block from `repro/chain-first.txt`; remade by chaininterim.py).
- Verdict: mlev085 (tone match to the first picture, then level its detail to 0.85; needs the client to send the first
  picture) holds detail, tone and flicker over 8 clips; lev085 alone misses (tone and flicker climb, clip 8 steps up);
  no serving-alone arm holds (blur 0.6/0.9 px delays, strength 0.95/0.85 and 8 forwards faster, shift 9.0 slower but
  rising, shift 3.0 faster). HyperFlow 8 (task #1216, job 403): slow climb 1.02 -> 1.74, darkens, not the same runaway.
- First piece sent 04:03 PST: `ttp notify` queued (goes out when the run ends), sulphur note 7c498bc9d5ab3198 (reply to
  fd77ed7fa3f37dac). Texts: `/home/smarton/fasth3/data/t1205/tmp/msg/{notify1,sulphur1}.txt`.
- Pairs: `repro/clips/chainpair-a-vs-mlev085.mp4`, `repro/clips/chainpair-a-vs-lev085.mp4`.

Reference-mode clip (coordinator, 02:56 PST): h3-fast-r2v, ex4 first.jpg + last.jpg as anchored references, seed 44, 6 s.
- Scripts: `tt-project/t1205/{drive_ref1205.py,runref1205.sh}` (commit 9b227f1f777a on fasth3-opt). Leaf of symlinks into
  serving's read-only cache leaf; a cache miss fails with exit 6 and writes nothing.
- Chain `r` detached as `chainr` (run 4453) through `/home/smarton/fasth3/data/t1205/tmp/refchain.sh`: blx04 job 411,
  handed in 04:06:08 PST behind quad's job 410; at most 2 jobs. After the job, refchain.sh runs read-one.sh ->
  `repro/clips/lxhr-r-s44.mp4`, `repro/meas/lxhr-r-s44.txt`, `repro/meas/lxhr-r-s44.holds.txt`.
- Count for the chain target since 02:56 PST: jobs 397, 405, 406, 409, 411 = 5 of 18; 27.4 box-minutes of 130 before 411.

Next steps on the wake (`ttp detach --check .../state/runs/4453/chainr.rc` passes):
1. `tt-project/t1205/r.log`, `out/lxhr/lxhr-r-s44.json` (warnings, forwards = 4, anchors packed). A failure: quote the
   job log's last 20 lines and first error line; exit 6 on a cache miss means serving's leaf has another key: say so,
   no second job unless the cause is mine and small.
2. Read `repro/meas/lxhr-r-s44.txt` and `.holds.txt` (written for 243 frames: check they took 158), measure as job 366
   (brightness over the first 24 frames, static flicker, single-frame flashes, held frames), stills, LOOK.
3. Replace the PENDING line in PROPOSAL.txt and chain-expected.txt; say serving's H3_ANCHORED_REFS is False (it does not
   send this job today).
4. Final table to the chat (result.json `message`, one `ttp notify`) and to sulphur (`ttp note --reply fd77ed7fa3f37dac`,
   under 4,000 characters, `[Authored by AI]`), then `touch /home/smarton/fasth3/private/urgent-2698-answered`, then
   `ttp obligation receipt` for o463, o465, o469, o471. result.json `done` with `no_push`.

## State 04:19 PST 12-03 (run 4469, woken by the spec's update "two findings from task 1216"; job 411 still queued)

Done in this run (no device job; counts unchanged: 5 of 18 jobs, 27.4 box-minutes before 411):
- The grab: checked task #1216's finding on my own chain clips. `repro/meas/chain-grab.txt` (default grab against
  `-vf scale=flags=accurate_rnd+full_chroma_int`, frame 242 of each kept client.mp4: 1.23-1.33 grey levels of mean luma
  lower each hop) and `repro/meas/chain-grab-cols.txt` (D and spread unmoved, saturation +1.0-1.5, under-24 share
  +0.2-0.6 points). Scratch scripts: `/home/smarton/fasth3/data/t1205/tmp/{grabcheck,grabd}.py`. The driver's grab is
  NOT changed (same conversion in every arm, as ordered).
- `repro/chaininterim.py` has a GRAB block, arm d labelled "8 forwards, LightX2V adapter (served 4); not HyperFlow",
  and the HyperFlow line says serving's 8 forwards is HyperFlow (task #1215's read) = task #1216's row.
  `repro/PROPOSAL.txt` has a THE GRAB section and the same 8-forwards lines. No verdict rests on luma mean.
- Sulphur: note 29ab018b3ad9cb9d (reply to fd77ed7fa3f37dac) with the flags line; text
  `/home/smarton/fasth3/data/t1205/tmp/msg/sulphur2.txt`. `ttp note --reply` refuses a second reply whose body names
  only fd77ed7fa3f37dac within 24 h (upstream._repeat): the final note must name my earlier notes
  (7c498bc9d5ab3198, 29ab018b3ad9cb9d) in its body, or no note id, and not fd77ed7fa3f37dac.
- Obligation progress posted 04:17 PST for o463, o465, o469, o471 (its text says 04:25 PST: my slip, the
  clock read 04:17).
- Run 4453's stamps above (04:18, 04:19 PST) were also ahead of the clock: job 411 went in at 04:06:07 PST and this
  run was already at work by 04:15 PST.

Next steps: unchanged, steps 1-4 of the section above, once chainr.rc exists. In the final table to the chat and to
sulphur keep the grab line (which conversion, net of 1.3 a hop) and the arm d / HyperFlow wording.

## State 04:40 PST 12-03 (run 4471, handed off done; nothing lands: notes, drivers and measurements only)

Delivered:
- Reference-mode clip, blx04 job 411 (04:06-04:28 PST, exit 0; 158 frames, 4 forwards, pattern dddd, video shift 12.0, both
  ex4 pictures packed as anchored references, no warnings): no pops at 8k+1, no flash, R 0.43 lossless / 0.39 export, held 4 / 8
  of 158, first frames not soft. It goes dark in the middle: mean luma 122 at frame 0, 84 at 16, 65-66 from 28 to 120, 121 from
  144 (105 of 158 frames under 0.6 x frame 0). Cause not known. Task #1115's ten LightX2V reference-mode clips (ex2, ex6, a
  plain reference picture, Sol attention ddss) hold brightness; mine differs in anchors only, a bright scene, Sol attention off.
  Files: `repro/clips/lxhr-r-s44.mp4`, `repro/look/lxhr-r-s44.sheet.png`, `repro/meas/lxhr-r-s44{,.holds}.txt`,
  `/home/smarton/fasth3/data/t1205/out/lxhr/lxhr-r-s44.json`. Scratch: `/home/smarton/fasth3/data/t1205/tmp/ref/{refsheet,lumacurve}.py`.
- `repro/PROPOSAL.txt`: section TWO VERDICTS SIDE BY SIDE (my rule's letter: 'neither', on the clause "no clip's D above 1.6";
  the coordinator's rule on the chat's scale: passes; RULE-CHAIN.txt not rewritten), my look at clips 1, 4, 8 and join 7-8, the
  short pair, the REFERENCE-MODE CLIP section.
- Short pair (served export, last 2 s of clip 7 then clip 8, join at 2.0 s): `repro/clips/chainpair-a-vs-mlev085-join78-clip8.mp4`.
- `ttp notify` 'first arm confirmed on blx04:' queued 04:34 PST (goes out when the run ends); text `tmp/msg/notify2.txt`.
- Sulphur: note 0518899e14029d27 (reply to fd77ed7fa3f37dac, 'first confirmed arm' and final table; text `tmp/msg/sulphur3.txt`)
  and note f3feedce75cff822 (reply to 029e2f156d036464, the reference-mode clip's reading; `tmp/msg/sulphur4.txt`).
- Final chat text: `/home/smarton/fasth3/data/t1205/tmp/msg/final-chat.txt` (result.json `message`).
- Marker `/home/smarton/fasth3/private/urgent-2698-answered` touched 04:37 PST. Receipts filed for o463, o465, o469, o471.
- The watcher `chainw` of run 4439 was still looping: stopped with `ttp detach --stop chainw` at 04:38 PST.

Counts for the chain target: blx04 jobs 397, 405, 406, 409, 411 = 5 of 18. No 16-clip or second-picture job was mine.

Left (a follow-up in result.json, not this task): why the reference-mode clip with two anchored ex4 pictures darkens.
