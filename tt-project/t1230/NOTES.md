# task #1230 notes (LCM against Euler on blx04, user msg 2779, obligation o474)

Read this first on a wake. Do not redo finished work.

## State (06:25 PST 12-03)

- Rule written first: `RULE.txt` (commit 7bc37c10ea9b). Never rewrite it.
- Scripts committed in e586a764cefb: `prep1230.sh drive_t1230.py run1230.sh blx04-submit.sh chain1230.sh
  all1230.sh post1230.sh safe1230.py sheet1230.py rows1230.py`. `pairs1230.py` (text pairs, update point 3) after it.
- The chain runs detached: `ttp detach all1230` from run 4487
  (`tt-project/state/runs/4487/all1230.log`, `.rc`); it also logs to `tt-project/t1230/all1230.log`.
  It submits three blx04 jobs one after another, each with `chain_job` (state in `c1230<leg>.state`), so a
  relaunch of `all1230.sh` adopts a job that is still there:
  - leg a `c1230a` label `v1t`: ErosMax start picture 8 Euler, 8 LCM, 4 Euler, 4 LCM, 6 Euler, 6 LCM, then the
    first+last 4-forward pair. Job 430, submitted 06:13 PST, waited behind quad's job 428.
  - leg r `c1230r` label `v1tref`: the reference job (ref2va, one plain reference picture, 4 forwards), Euler, LCM.
  - leg m `c1230m` label `v1tm025`: Mystic 8 forwards, Euler, LCM.
- After each leg `post1230.sh <label>` runs by itself: exports, rows, pairs, stills, a `ttp note`, a
  `ttp notify` starting 'LCM rows:' and a progress report. At the end the chain touches
  `/home/smarton/fasth3/private/urgent-2779-rows-out`.

## Where things are

- Records and lossless frames: `/home/smarton/fasth3/data/t1230/out/<label>/` (`<name>.json`, `.yuv`, `.error`,
  `renders.jsonl`, `run.log`).
- For people: `/home/smarton/fasth3/private/lcm-erosmax/` (`clips/`, `pairs/`, `stills/`, `rows/`, `step0/`).
  `rows/rows-<label>.txt` is the full table with the checks (equal start noise, times, trace captures).
- Text pairs of task #1039 measured again for the coordinator's point 3: `rows/textpairs.jsonl`.

## Next step on a wake

1. `tail tt-project/t1230/all1230.log`; `tt-device-mcp status`.
2. For each ended leg read `rows/rows-<label>.txt` and LOOK at `stills/*.png` and `*.crop.png` before any
   verdict word (RULE.txt). A `.error` file or a stopped job: quote the last 20 log lines and the first error line.
3. Notes to sulphur (`ttp note --to sulphur`): one with the safe-or-not answer the moment it exists, one with
   the start-picture rows.
4. `ttp obligation progress o474 "<evidence>"` every 2 h; `receipt` once the rows are out and checked.
5. tp-commit the new files of this folder from the project root; write result.json.
