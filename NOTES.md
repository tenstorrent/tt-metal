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
