# Task 1191: ErosMax 8 (v1t), second seed (42): does to_qkv at hifi2 alone keep its static-region gain?

Times are PST (America/Los_Angeles). No code change; `no_push`.

## Rule first (before any seed-42 v1t clip existed)

- `/home/smarton/fasth3/private/four-defaults/RULE.txt` sha256
  `2fe56872e609da220f453be3ff96ecd0076193234879bd00a6f1f66aded4f37c` (as it stands; not rewritten).
- RULE.txt has no pass line for "to_qkv alone keeps its static-region gain at a second seed", so the line is in a new
  file beside it: `/home/smarton/fasth3/private/four-defaults/RULE-SEED42.txt` sha256
  `d61686451a2ae627a72bc7910ec9718936a4b63d214f0a2fa4b6477d8652fb9d`.
  The file's own text says "written 20:27 PST": that is wrong, it was written at 20:16:58 PST 2026-12-02 (its mtime).
  The file is not rewritten for that (the spec forbids it); this note is the correction.
- At that time `clips/` held no seed-42 v1t clip (only task 1168's three ErosMax + Mystic seed-42 clips).

## Step 0 (stop condition)

No seed-42 hedgehog v1t 8-forward clip of any of the three arms existed (clips/, t1150/out, t1168/out): all three are rendered.

## Data

- Inputs read in place: `LEAVES.txt` (task 1168's data folder, blx04 ledger entry 7007; nothing moved or deleted).
- Own outputs: `/home/smarton/fasth3/data/t1191/{out,tmp,own}`, blx04 change ledger entry #7095
  (undo `rm -rf /home/smarton/fasth3/data/t1191`, ends 2026-12-16 20:16 PST).
- Exports, pairs, crops, table, page: `/home/smarton/fasth3/private/four-defaults/` (shared with tasks 1150 and 1168;
  the table and page are regenerated whole from `pairs1191.json` = task 1168's list plus this task's).

## Arms (plan token ex4s-10-f8-a-s42, served tree 9cf21b09f31b, H3_SOL_ATTN=0, no low-res stage)

| chain | label   | arm                         | cell         |
| ----- | ------- | --------------------------- | ------------ |
| a     | v1t     | the four on (nothing set)   | v1t8-on-s42  |
| b     | v1t.oq  | to_qkv at hifi2 alone       | v1t8-qkv-s42 |
| c     | v1t.b   | the four off                | v1t8-off-s42 |

Pairs: `v1t-qkv-s42` (four on vs to_qkv alone: the deciding pair, RULE-SEED42.txt), `v1t-s42` (four on vs four off,
RULE.txt), `v1t-qkv-off-s42` (to_qkv alone vs four off, for information).

## Scripts (all in this folder; made from task 1168's, names changed)

- `run1191.sh` (the job), `chain1191.sh` (one chain = one job, task cap 3), `blx04-submit.sh` (device-lint, timeout
  600 s, preemptable), `seq1191.sh` (chains a, b, c one after another).
- `patch_post1191.py` makes `post1191.py` from `../t1168/post1168.py` (adds the "Second seed (task 1191)" block of
  TABLE.txt and the page, the RULE-SEED42.txt line by script `seed42_rule`, and `POST1191_DRY=<folder>` for a dry run
  that writes nothing shared). `page1191.sh <steps>` runs it through fasth3-cpu.
- `mkpairs1191.py` -> `pairs1191.json` (task 1168's list + clips on42, oq42, off42 and the three pairs);
  `mkreads1191.py` -> `reads1191.json`, `sections1191.json` (my reads of the stills go into its `mine`, my sections
  into `sections`; then mkreads1191.py, mkpairs1191.py, `page1191.sh table`).
- `own1191.sh` (the watcher: builds each pair when both clips exist, posts its text with `ttp notify`, markers under
  `/home/smarton/fasth3/data/t1191/own/told/`), `probe1191.sh` (the `retry_when`).
- `try_seeds1191.py`: scratch dry test of the seeds block and the rule function.

Dry check 20:33 PST (`POST1191_DRY=/home/smarton/fasth3/data/t1191/tmp/dry`): the regenerated TABLE.txt differs from
the shared one only by the header, three "not made yet" pair blocks and the new second-seed block; tasks 1150's and
1168's content unchanged; the four shared files' sha256 unchanged. The rule function gives the expected word on ten
made-up cases; a pair's chat text is 1,868 characters (limit 1,950).

Seed 44 as the second-seed block prints it (task 1150's jobs 227, 237, 232): static text / leaves 0.498, 0.358 (four
on), 0.369, 0.275 (to_qkv alone), 0.358, 0.266 (four off); to_qkv alone vs four on -26% / -23%, +0.021 s a forward;
four off vs four on -28% / -26%, detail +11% / +10%, +0.490 s a forward; to_qkv alone reaches 92% / 90%. By
RULE-SEED42.txt's line seed 44 is HOLDS.

## Jobs

| chain | blx04 job | submitted (PST) | state | load_switches line |
| ----- | --------- | --------------- | ----- | ------------------ |
| a     | 344       | 12-02 20:37     | in line (6th) | (from the job log when it ran) |
| b     | -         | after a ends    |       |                    |
| c     | -         | after b ends    |       |                    |

Detached from run 4366: `seq` (pid 3208079, log `tt-project/state/runs/4366/seq.log`) and `own` (pid 3208480, log
`/home/smarton/fasth3/data/t1191/own/own.log` and `tt-project/state/runs/4366/own.log`).

## Next step

Wait on `bash tt-project/t1191/probe1191.sh` (exit 0 = a run is needed). On a wake with nothing to read: hand the wait
back in one step with the same probe. When it passes:
1. Read `tt-project/state/runs/4366/seq.log`, `a.done b.done c.done`, `*.ran` (job ids), `own/told/*`.
2. Proof of each arm: `pairs/proof.json` and the `load_switches=` line in `/var/log/tt-device-broker/*_<job>.log`.
3. Read the stills and crops of each pair (`/home/smarton/fasth3/private/four-defaults/pairs/`), write one line a pair
   into `mkreads1191.py` (`mine`), the cost/reconcile and not-checked sections into its `sections`; run
   mkreads1191.py, mkpairs1191.py, `page1191.sh table`; touch `own/read/<pair>` and `own/seen/<what>`.
4. Cost from the job records only: per-forward median x 8 + stages = clip seconds, residue named.
5. One note to sulphur as a reply: `ttp note --reply 41577993ce1d0c36 "<text>"` (under 4,000 characters, ends
   `[Authored by AI]`, seed 42 beside seed 44, no change asked during the demo freeze).
6. `ttp obligation receipt o423 "<evidence>"`, then the hand-off with `message` and `cells`.
A failed chain (code in `<chain>.done`): quote the job log's last 20 lines and first error line; a fourth job only for
a weight-cache leaf rebuild, said in a `ttp note` first.

## Log

- 20:12 task dispatched (run 4366). 20:16 LEAVES.txt committed (9e6520d32fcd), data folder + ledger entry #7095,
  RULE-SEED42.txt written.
- 20:33 scripts written and dry-checked (see Scripts). 20:37 box checks read-only: blx04 broker up, device not held,
  no live stream, 563 G free on /home, five jobs of other tasks in line; no ledger entry of blx04 is undone by this
  task. 20:37 `seq` and `own` detached; chain a submitted blx04 job 344 (timeout 600 s, preemptable), 6th in line.
