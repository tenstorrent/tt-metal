# t1030: dense path exactness, 10Eros-Max v1.0 Turbo (diagnosis only, no push)

Times are PST. Deliverables: `/home/smarton/fasth3/private/dense-parity-v1t/` (mine: `approximations.md`, `shift/`,
`exact/`, `ladder/`, `SHIFT.txt` inside `shift/`, `EXACT.txt`, `LADDER.txt`). Data: `/home/smarton/fasth3/data/t1030/`
(ledger #6715; my copy of the 4dd5215c522c snapshot, kernel cache, weight-cache leaves: two of them are links to
sulphur's identical read-only leaves, so the folder stays under the 800 G disk rule).

## Face rule (written 21:34 PST 11-29, before any crop of the shift, exact or ladder clips was opened)

The look is an AI's, on 2x crops of frames 150-155 (six frames side by side), not a person's.

- `face holds: yes` only when all of these are true in every one of the six frames:
  1. the face reads as one face: two eyes, a nose and a mouth can each be found, in their usual places;
  2. these features stay in the same place and keep the same shape from frame to frame (a blink or a turn of the head
     is fine; a feature that moves, splits, doubles or disappears is not);
  3. the skin is not broken up into dots, grain or patches that change from frame to frame.
- `face holds: no` when any frame fails any point. A face that is soft or low in detail but stable is `yes (soft)`.
  A face too small or turned away to judge is `cannot judge`, never yes.
- Old case 4 (animals): the same rule on the animals' faces (eyes, nose or snout, mouth); where several animals are in
  the crop the worst one decides.
- The shimmer number (my copy of the relayer's `shimmer.py`; arm D's old clip reproduces 0.163) is reported beside it
  and never changes the yes/no. A setting is `best 4-forward setting` only if its face holds on seed 6, case 4 is not
  worse than at shift 12, and its shimmer on both prompts is below shift 12's; else `none`.

## State

- Step 1 done 21:10: `approximations.md` (the list, the card's settings beside arm D's).
- Coordinator update 21:20 (orders o282, o283): the shift table goes first, no waiting on task 1026.
- `chain1030.sh 4dd5215c522c` runs detached since 21:27 (run 3733: `chain1030.log`, `chain1030.rc`): labels `shift`,
  then `exact`, then `served`, each one or more 600 s preemptable broker jobs that resume (`run1030.sh` exit 7).
  Per job: host input check first; results in `chain1030.results`; a label's end is a line in `chain1030.labels`.
  blx04 job 544 = shift.1, submitted 21:29 behind another project's job 541.
- `post1030.sh` runs detached (run 3733: `post1030.rc`): waits for label shift's end, then `post_shift.py numbers`
  (copies into `shift/`, shimmer.jsonl, stills).
- Label `shift`: 16 clips (seed 6 and case 4; 4 forwards at video shift 12, 8, 6, 4, 3 and the sigma list
  1, 0.95, 0.85, 0.6, 0; 8 forwards at shift 6 and 12). The list is set in the driver by wrapping
  `pipeline._build_schedulers` (`scheduler.set_timesteps(sigmas=...)`), the shifts through `pipeline.video_shift`;
  no pipeline edit is active (`_t1030_sampler` stays None). Each request's sigmas and noise hash go to results.jsonl.
  Export is the default (crf 20), so shimmer compares with arm D's clip.
- Label `exact`: seed 6 at 4 forwards with every switchable item exact (AGMM accurate, HiFi4 matmuls for QKV, FF,
  SDPA and the VAE decoder, lossless export), plus host-state Euler and LCM arms, and the ladder cells that share
  the model load. Label `served`: the same cells with the served settings (12-forward cell included).
- The exact settings change compute configs only: no new weight-cache leaf is built.

## Next steps

1. When `post1030.rc` exists (label shift ended, `post_shift.py numbers` ran; if its rc is not 0, read `post1030.log`
   and rerun the stage through `fasth3-cpu`): pick case 4's face box from `shift/stills/ex4_4f_sh12_frame152.jpg`,
   run `post_shift.py crops ex4=W:H:X:Y`, look at `shift/crops/look_*.jpg` (4 arms a sheet), write
   `shift_verdict.json` (keys: best, summary, rule, faces {<clip stem, e.g. s6_4f_sh12>: yes/no...}, notes [..],
   card = the text of `card.txt`), run `post_shift.py page` (writes SHIFT.txt last), then at once
   `ttp note "result: shift table ..."`. Card and workflow answer: `card.txt` (done 21:40).
2. Step 2 once `chain1030.labels` has the `exact` and `served` lines: `post_exact.py clips`, then `exact`
   (side by side, 2x face crop of frames 140-160, PSNR per frame), look, write `exact_verdict.json`
   (keys: face_holds, lines [..]); EXACT.txt comes from `post_exact.py page`. If the face holds with exact settings
   only: halve the list a job at a time (new label in the driver).
3. Step 3: `post_exact.py sheets ex4=W:H:X:Y`, look, write `ladder_verdict.json` (keys: first_line, summary, rule,
   faces {<stem, e.g. exact_s6_8f>: yes/no}, notes [..]), `post_exact.py page` (index.html, LADDER.txt). Record: the
   4-forward verdict of this model at 10 s was never finished (tasks 893 and 948 are held on the user's study pause).
4. Final hand-off: remove `"1030"` from `harness/bin/fasth3-blx04-ranks.json` (commit in the harness repository),
   `ttp obligation receipt o278`, ledger entries #6715 and #6716 stay as recorded.
