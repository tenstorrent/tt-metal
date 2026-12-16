<<<<<<< HEAD
# t1983 notes (ErosMax web default fl10: LCM device step on by default)

- Code head: 02613b632b51 (policy.py table entry (8,8,3) + unit test). Parent = origin/ltx-rt tip 2203c5c939ed at 09:40 PST 12-16.
- Unit tests: `ttp checks` passed 4/4. Ponytail review (own): Ship, one note.
- Device check: blx04 broker chain `c1` (job j1: fl10 seed 42, three sides unset / =1 / =0 in one process).
  Driver + scripts: tt-project/t1983/ (copies); live dir /home/smarton/fasth3/data/t1983/ (out/j1/rows.jsonl, chain.log).
  Waiting on blx04 queue (another owner's job waits), submit retries by itself. Due 10:40 PST.
- Next: read out/j1/rows.jsonl (3 clip seconds, unset sha == on sha, device_step_lines unset/on > 0, off == 0),
  box-hours add, land via a -land branch with `ttp push --detach`, `ttp note "landed: ..."`, fasth3-gap-row (0.77 s),
  `ttp note --to sulphur` (needs 3681ba9b426b; check served tree c43101b15110 with merge-base --is-ancestor),
  `ttp obligation receipt o1045`.

## 09:55 PST 12-16 update
- Job 107 (chain c1) failed: driver asserted a nonexistent `pme._LCM_DEVICE_STEP_ENV` (the name lives in policy.py). Not a code fault. Driver fixed (policy.LCM_DEVICE_STEP_ENV), chain c2 resubmitted (ttp detach t1983-chain2, log run 7981/t1983-chain2.log).
- Next: when c2 finishes, read out/j1/rows.jsonl; then as above.
=======

## 10:08 PST 12-16 update
- Job 112 (chain c2) ok. Timed clips: unset 13.626 s, =1 13.608 s, =0 14.635 s (seed 42, one process). unset sha == =1 sha (ce732bc9912bd48c, video and audio); device_step_lines 2/2/0. Box-hours booked (270 s).
- Land branch ttp/t1983-land (cherry-pick 92747ceb1666 of 02613b632b51), `ttp checks --detach` running (run 7986). Next: ttp push --detach from ttp/t1983-land, ttp note "landed:", fasth3-gap-row (0.77 s), ttp note --to sulphur (served c43101b15110 does NOT contain 3681ba9b426b or this commit), ttp obligation receipt o1045.
>>>>>>> 2b4bdfee934d (t1983: notes)

## 10:10 PST 12-16 landed
- Landed: 92747ceb1666792c0388abb43ccb88cc3de13c34 on origin/ltx-rt (ttp push).
- blx04 job 112 (fl10 seed 42, one process, timed clips): unset 13.626 s, =1 13.608 s, =0 14.635 s; unset and =1 byte-identical (sha ce732bc9912bd48c, audio 684e5c651eaf0405); device step lines 2 / 2 / 0.
- Gap row beyond-list 0.77 s recorded (gap left 5.87 s). Box hours booked (163 s). Sulphur note a1bdc40ea793a6bf: served tree c43101b15110 contains neither 3681ba9b426b nor 92747ceb1666.
