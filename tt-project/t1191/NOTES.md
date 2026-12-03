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

## Jobs (all three ended clean, exit 0; nothing was stopped or withdrawn)

| chain | blx04 job | submitted (PST) | ended (PST) | load_switches line (job log, line 29) |
| ----- | --------- | --------------- | ----------- | ------------------------------------- |
| a     | 344       | 12-02 20:37     | 21:32       | `H3_SOL_ATTN=0 MINIMAX_H3_LOWRES_STEPS=0` |
| b     | 353       | 12-02 21:33     | 22:02       | `H3_SOL_ATTN=0 MINIMAX_H3_AGMM_MODE=balanced MINIMAX_H3_FF_UP_MM_FIDELITY=lofi MINIMAX_H3_LOWRES_STEPS=0 MINIMAX_H3_QKV_MM_FIDELITY=hifi2 MINIMAX_H3_SDPA_MM_FIDELITY=lofi` |
| c     | 358       | 12-02 22:02     | 23:02       | `H3_SOL_ATTN=0 MINIMAX_H3_AGMM_MODE=accurate MINIMAX_H3_FF_UP_MM_FIDELITY=hifi2 MINIMAX_H3_LOWRES_STEPS=0 MINIMAX_H3_QKV_MM_FIDELITY=hifi2 MINIMAX_H3_SDPA_MM_FIDELITY=hifi2` |

Job logs: `/var/log/tt-device-broker/2026-12-03_043754_344.log`, `2026-12-03_053328_353.log`,
`2026-12-03_060240_358.log` (job ids repeat over weeks: the newest log whose LABEL= matches). The clip record's
`load_env` holds only part of the switches; the proof is the job log's line (`pairs/proof.json`, all three pairs ok).
All three: tree 9cf21b09f31b, build 637749d9365e, plan ex4s-10-f8-a-s42, weights sha256 3b00e4c4ffc1..., the same
start noise (video 8373e3a61427c5c3, audio 349daab088c9b032), pattern dddddddd, no low-res forward.

Clips: `/home/smarton/fasth3/private/four-defaults/clips/{v1t,v1t.oq,v1t.b}-ex4s-10-f8-a-s42.mp4`; job records
`/home/smarton/fasth3/data/t1191/out/{v1t,v1t.oq,v1t.b}/v1t-ex4s-10-f8-a-s42.json`; pairs
`/home/smarton/fasth3/private/four-defaults/pairs/{v1t-qkv-s42,v1t-s42,v1t-qkv-off-s42}.mp4`, told in the chat by
`ttp notify` (normal) at 22:04 (v1t-qkv-s42) and 23:06 PST (the other two).

Detached from run 4366: `seq` (pid 3208079) and `own` (pid 3208480), both ended (0).

## Result (run 4405)

to_qkv at hifi2 alone does NOT hold its static-region gain on ErosMax 8 at seed 42: NO GAIN by RULE-SEED42.txt. No
harm. The two seeds do not agree. No further seed, switch or model was started.

| seed | arm | static text, leaves | detail f24, f120 | a forward (median s) | job |
| ---- | --- | ------------------- | ---------------- | -------------------- | --- |
| 44 | the four on | 0.498, 0.358 | 0.844, 0.910 | 1.808 | 227 |
| 44 | to_qkv alone | 0.369, 0.275 (-26%, -23%) | 0.845, 0.880 | 1.829 | 237 |
| 44 | the four off | 0.358, 0.266 (-28%, -26%) | 0.938, 1.002 | 2.298 | 232 |
| 42 | the four on | 2.687, 0.801 | 0.881, 0.774 | 1.806 | 344 |
| 42 | to_qkv alone | 2.550, 0.736 (-5%, -8%) | 0.899, 0.779 | 1.825 | 353 |
| 42 | the four off | 1.949, 0.615 (-28%, -23%) | 1.015, 0.875 | 2.287 | 358 |

- Crops (an AI read stills; nobody watched motion): to_qkv alone looks the same as the four on; the four off draws the
  hedgehog a little more crisply; no frame-to-frame shimmer seen in any arm. The lines are in `mkreads1191.py`.
- Camera caveat: seed 44's camera stands still, seed 42's pushes in, so at seed 42 the two windows hold camera motion
  (2.687 against 0.498 in the four-on arm) and the four off pushes in a little less than the other two arms (PSNR four
  on against four off 14.4 dB at frame 240). Seed 42 is a weaker test of shimmer than seed 44.
- Cost from the job records (no timing run): to_qkv alone +0.019 s a forward (seed 44: +0.021), the four off +0.481
  (+0.490). Reconcile per job (8 x median + first forward over the median + stages = whole clip, residue about 0.10 s
  outside the section timers) is in TABLE.txt's block "Second seed (task 1191): cost from the job records". Whole-clip
  seconds (38.8 / 33.6 / 43.3) are single first clips on a loaded host and are not comparable between arms.
- Not checked: motion by a person, VBench (numbers and crops agree on the deciding pair), other cases or step counts,
  a still-camera seed besides 44, the measure under camera motion.
- Note to sulphur: reply in thread 41577993ce1d0c36, filed as `8fc98a2049226003` (text in
  `/home/smarton/fasth3/data/t1191/tmp/note-sulphur.txt`): both seeds' numbers, no change asked during the freeze.
- Proposal only (nothing started): after the demo freeze, a third seed whose camera stands still (check the four-on
  strip first), the same three arms; and the four off as the tree default of v1t, which read a gain on both seeds for
  +0.48 s a forward.

## Next step

None in this task. Its hand-off is `tt-project/state/runs/4405/result.json`.

## Log

- 20:12 task dispatched (run 4366). 20:16 LEAVES.txt committed (9e6520d32fcd), data folder + ledger entry #7095,
  RULE-SEED42.txt written.
- 20:33 scripts written and dry-checked (see Scripts). 20:37 box checks read-only: blx04 broker up, device not held,
  no live stream, 563 G free on /home, five jobs of other tasks in line; no ledger entry of blx04 is undone by this
  task. 20:37 `seq` and `own` detached; chain a submitted blx04 job 344 (timeout 600 s, preemptable), 6th in line.
- 21:32 job 344 ended, 22:02 job 353, 23:02 job 358 (chain done 23:03). Pairs told 22:04 and 23:06.
- Run 4405: all 18 crops and seed 44's strip read; reads and two sections written (`mkreads1191.py`), dry run showed
  additions only (no line of tasks 1150 or 1168 removed), table and page regenerated; `own/read/<pair>` written.
- 23:14 coordinator update for user order 2698 (pause research device jobs): nothing of this task was left to stop or
  withdraw (job 358 had ended at 23:02); no new blx04 job; the rest was CPU-only. Acked with a `ttp note`.
- Note to sulphur 8fc98a2049226003 sent; receipt on o423, progress on o408 and o379 recorded.
