# Task 1525: Flash speed defaults on text requests, swim leg on a still, textured background

Continues task 1509 (verdict there: not decided; its scene had no still, textured background).
Rule: `RULE-1509.txt` (copied unchanged, sha256 begins 71986e74). Scene readings fixed first: `SCENE-1525.txt`.
Both were committed before any clip of this task existed (commits f71e2b6574e8, 8700d47c211f).

## Set-up (run 5704, 2026-12-08, done before the first submit)

- Scene `sc1` in `cases1525.json`: a slow sideways tracking shot along an old red brick wall with posters
  (the wall fills the frame; still, textured background). A changed prompt goes in as `sc2`, then `sc3`.
- Tree: ltx-rt land head 297e7379abb5 (the same as task 1509), staged by `prepp1525.sh` (ok).
- Arms by job label (`runp1525.sh`): S = `flashsb<K>` (speed defaults on), O = `flashob<K>` (dense, the off
  keys), O2 = `flasho2b<K>` (dense + `T1509_DROP_RUNG=76800`). Clips 10 s, 1344x768, 243 frames, 6 forwards,
  text request, seeds 43, 44, 45, same noise per seed.
- Box: blx04 for every job (all arms of a seed on the same box). yyz2-d35u08 was busy with task 1486's
  chain and would have needed a new tree and cold caches.
- Checks passed without the device: `runp1525.sh <sha> <label> check ...` ("T1205 check ok") for the three
  labels; `device-lint.sh g15blx04` rc 0 for the three job commands; `ttp killscan` clean on every script.

## Job count and box-minutes (written before the first submit)

- Pilot: 1 job (O at seed 43, seeds 44 and 45 as its optional clips), about 6.5 box-minutes. At most 3 pilot
  jobs in all (a new prompt each).
- Beyond the pilots: O2 (about 7 box-minutes), S (about 6), and only if the pilot job did not keep seeds 44
  and 45, an O top-up (about 6). One spare for a preempt or a resume. At most 4 jobs beyond the pilots
  (`chain1525.sh` enforces 3 pilot jobs and 4 others).
- Expected: 3 jobs, about 20 box-minutes. Hard bound: 7 jobs x 10 min = 70 box-minutes.
- Every job: blx04 broker, preemptable, 600 s at most (the driver's own budget 570 s).

## How it runs

`ttp detach seq1525 --idle-ok "waits on the blx04 broker" -- bash tt-project/t1525/seq1525.sh 1`

`seq1525.sh <K>`: pilot chain (`pilot<K>`) -> pilot check (`post1525.sh pilot <K>`, writes `pilot<K>.valid`
or `pilot<K>.invalid`) -> chains `o2b<K>`, `sb<K>`, `ob<K>` (top-up, only if needed) -> `post1525.sh all <K>`
-> `fasth3-score --list`. It ends by writing `seq<K>.end` here. A rerun resumes (done chains are skipped).

State files here (untracked): `seq1525.log`, `seq<K>.end`, `<chain>.{state,log,results,ran,done}`,
`spec-<chain>.txt`, `score<K>.log`. Broker job ids: `<chain>.results` and `<chain>.state`.

Outputs: `/home/smarton/fasth3/data/t1525/out/<label>/` (`<clip>.mp4`, `<clip>.json` with `call_s`,
`frames/<clip>.yuv`), `/home/smarton/fasth3/data/t1525/post-sc<K>/` (`pilot.json`, `clips/`, `pairs/`,
`stills/`, `BG.txt`, `vb/`).

## Next step for the wake

1. Read `seq1.end`.
   - "pilot invalid": add `sc2` to `cases1525.json` (a different still, textured background), commit, launch
     `seq1525.sh 2` (at most 3 pilots).
   - "all done" or "renders and post done; scoring rc=...": go on with 2. (scoring rc 75: rerun
     `fasth3-score --list /home/smarton/fasth3/data/t1525/post-sc1/vb/list` detached).
   - anything else: read `seq1525.log` and the chain's `.results`; quote the job log's last 20 lines and
     first error line before naming a cause.
2. Look first: `post-sc1/stills/*-f{40,120,200}.jpg` and the pair videos, before `BG.txt` and the VBench rows.
3. Table per seed (seed, arm, subject, background, imaging, dS / d2, swim ratio against O, counts, `call_s`
   of S and O), pairs and table to `/home/smarton/fasth3/private/flash/background-text/`.
4. Verdict by RULE-1509 with SCENE-1525's readings. Pass on all legs: note to sulphur. Miss or not decided:
   sulphur keeps the off keys; proposal for the user with the pairs.

## Log

- 11:39 EST: set-up done and committed (abe024639363); no clip rendered or opened before that.
- 11:40 EST: `seq1525.sh 1` launched detached from run 5704 (pid 1206729; its rc file is
  `tt-project/state/runs/5704/seq1525.rc`). Pilot job submitted: blx04 broker job 169 (chain `pilot1`,
  label `flashob1`). Later job ids: `<chain>.results`.
- 11:44 EST: the coordinator cancelled queued blx04 job 169 (the pilot) for sulphur's users-first hold of blx04
  (hold file `blx04-chat.test-hold`, set 11:43 EST, gone 12:44 EST at the latest). No failed arm, no stop check.
- 11:49 EST (run 5718, read only): `seq1525.sh 1` is alive (pid 1206732, chain `pilot1` pid 1206750, process
  group 1206729). The chain wrote "pilot1.1 job=169 cancelled in the queue (no try)": no `pilot1.ran`, so the
  cancel counts against no cap and the pilot is neither failed nor skipped. It retries the submit every 60 s
  (up to 1000 tries); `blx04-submit.sh` refuses each one through `fasth3-box-health blx04` while the hold is
  open ("users first: sulphur holds the box"), so nothing reaches the broker before the hold lifts. Nothing
  was restarted or submitted by this run.
- Wait now: first `fasth3-blx04-users-first` (the hold), then `ttp detach --check .../runs/5704/seq1525.rc`
  as before. If the sequence is gone at the wake: relaunch the same command (`How it runs` above); the
  chain's state file adopts or skips what is done. yyz2-d35u08 takes no job until task 1486's note
  'FIRST: wrapper on yyz2-d35u08' says the wrapper is fixed; this task stays on blx04 for every arm.
