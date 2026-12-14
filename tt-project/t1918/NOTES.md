# Task 1918: Flash start frame + voice only, the scene-cut job (state at launch, 12-14 22:05 UTC)

Nothing in the tt-metal tree changes. Reading rule: `RULE.txt` (commit 96e047be2a42, before anything was sent).

## Tree used on the box (yyz2-d30u08)

- Python tree `/mnt/raid/smarton/fasth3-d30u08/tree-c1386094baad` (commit c1386094baad) over the built
  `/mnt/raid/smarton/fasth3-d30u08/build-a29b7b89691c` (the pair tasks 1901 and 1906 ran). Nothing was built.
- A built `build-91b739f8f40b` is on the box, but no Python tree folder at 91b739f8f40b, so the tip was not used.
- Weights: `/mnt/raid/smarton/fasth3-d30u08/models/minimax-h3`, Flash `/mnt/raid/smarton/fasth3-t1793/flash`.

## Staged (by `stage1918.sh`; run it again after any change to `drive1918.py` or `box/job1918.sh`)

Our folder on the box: `/mnt/raid/smarton/fasth3-d30u08/t1918` (machine ledger entry #10658):
`bin/` (drive1918.py, job1918.sh, cut6.py), `in/`, `out/<tag>/`, `job.env`
(`TT_METAL_HOME=/mnt/raid/smarton/fasth3-d30u08/build-a29b7b89691c`), `job1918.sha256` (the job checks it first).

Input files and sha256 (also in `job1918.sha256`):

| file | sha256 |
|---|---|
| `t1918/in/ex1-first.png` (ex1 start picture, 1344x768) | 6b25d566dfb606bb57253282015c1f5a2a4c0d4e61b4b1269b323d0f143eaa74 |
| `t1918/in/ex1-prompt.txt` (ex1 i2v prompt, 1337 bytes) | 94c26bb68e6de3dc7de3e33c0fb880e028d9a9741588b60ca1a4f2c2c6214c4d |
| `t1918/in/voice6.wav` (the 6 s cut: first 192000 of 204000 frames, 2 ch 16 bit 32 kHz) | cd418b1375d222e322faa557cb0ebc35b80176059c240a807c7bbef416688722 |
| `/mnt/raid/smarton/fasth3-t1793/in/voice/voice.wav` (task 1808's voice, the source of the cut) | e5c8efda351bf96d154e3ef7dff513881b8185b7f60feb370e7ab3ff3bded888 |
| `/mnt/raid/smarton/fasth3-t1793/in/voice/first.png` (task 1808 arm b) | 12f72f2657463a25a900cd55dc4194bb9ab6a07801cad703b2d08d07c6cec520 |
| `/mnt/raid/smarton/fasth3-t1793/in/voice/prompt.txt` (task 1808 arm b) | 4644c0728519d50a9a2c90a4d674ffc1ccc63c2414eecf68cf16f69f08c8756b |

The ex1 picture and prompt were made on blx04 by `tt-project/t1895/prep1895.py` from serving's mode-matrix fixture
(read only), sent with `ttp copy rsync -c`. The voice was cut on the box by `box/cut6.py` (stdlib `wave`).
On blx04: `/home/smarton/fasth3/data/t1918/in/` (ex1-first.png, ex1-prompt.txt, t1808-first.png for the grids).

## The job plan

One broker job (`-t 600 --preemptable`, budget 570 s, tag `sc-f6-4`), one model load, six clips: the three clips
at 6 forwards first, then the three at 4. Estimate: load 20-80 s, first clip ~35 s, later clips ~11-16 s plus a few
seconds of mp4 writing each: about 200 s, at worst about 440 s, under 555 s. So one job, not two. If it does stop on
time (exit 7) the chain sends the same tag again and the job goes on with the clips not yet written.

- 10 s (243 frames), 1344x768, seed 42, same start noise for all clips (driver's hook on the tree's draw; a row says
  `hooked: false` and why if a clip took the tree's own draw instead).
- Switches: task 1808's ref2va set (`MINIMAX_H3_DYNAMIC_LENGTH=0 MINIMAX_H3_AUDIO_T_SHARD=0 MINIMAX_H3_LOWRES_STEPS=0
  H3_SOL_ATTN=0 LTX_TRACED=1`), which are also the keys serving gives its Flash reference worker; else tree defaults.
- `arms.env`: `FWDS="6 4"`, `EXTRA=""` (read by the chain at send time; a change gives a new tag and clip folder).
- Clips: `served-job` = [voice6, ex1 start anchored first] (serving's order), ex1 prompt, no first-frame pin;
  `start-as-reference` = [ex1 start plain, voice6, ex1 start anchored first]; `t1808-inputs` = task 1808 arm b
  [first.png anchored first, voice.wav] with its prompt.
- Per clip the row holds the packed and padded sequence length and the pipeline's own bucket lines; the mp4 is the
  pipeline's own writer's file.

## The chain

- Detach name `t1918-chain` (pid 1049070 at launch), log and rc in `tt-project/state/runs/7516/`
  (`t1918-chain.log`, `t1918-chain.rc`).
- retry_when (chain launched again 14:11 PST as detach `t1918-chain2`): `/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp detach --check /home/smarton/fasth3/tt-metal/tt-project/state/runs/7516/t1918-chain2.rc`; its log is `t1918-chain2.log` beside it.
- It waits until two reads of the broker's list 40 s apart show no job of task 1916 (at launch: jobs 336 and 340 of
  task 1916 waited), then lints, sends, waits, collects (send.sh books the box-hours row), fetches, runs the reader.
- Broker job id, once sent: `tt-project/t1918/broker/sc-f6-4.job` (after the end: `.job.last`, `.rec`).
- Last log line: `CHAIN DONE rc=<n>` (0 all clips read; 75 nothing sent or not ended; 6 a clip or the load failed).
- It may be launched again at any time (adopts a sent job; no second send after rc 0, 6 or 137). To send again
  after such an end: remove `broker/sc-f6-4.rec` (a failed clip is done again, written clips are kept). For another
  arm: change `arms.env` and launch again.
- Note to ltx-rt-mac before the send: 1faf4c263421a597 (reply to e507442db34a726d).

## Where the results appear

`/home/smarton/fasth3/data/t1918/rows.md`, `rows.json`, `grid-sc-f6-4-<clip>-f<n>.png`; clips, rows and logs as
fetched in `/home/smarton/fasth3/data/t1918/out/sc-f6-4/`. Reader test: `/home/smarton/fasth3/data/t1918/reader-test/`.

## Next step for the wake

1. Run the retry_when line; read the end of `t1918-chain.log`.
2. Read `rows.md` and look at each grid (an UNCLEAR clip is settled by its grid, per RULE.txt).
3. Write the FIRST and ROWS notes; send the rows to ltx-rt-mac (reply in thread e507442db34a726d) and to the
   serving project. No quality verdict of ours.

## Not as the order said, and why

- The chain does not call `fasth3-box-hours add` itself: `send.sh collect` already books the row
  ("flash start+voice scene-cut job, <tag> (broker job <id>, rc <code>)") with the real seconds; twice would count double.
- `chainlib.sh`'s `chain_job` is not used: send.sh's own `.job` / `.rec` files do the adoption.
- The driver was not run on the box before the send (no device-free dry run); imports were checked against the
  tree at c1386094baad with `git grep` only.

## State at 14:12 PST 12-14 (this section wins over the plan above where they differ)

- The serving project answered (its note a2459e60c403ebbc, passed by the coordinator at 13:58 PST): 6 dense forwards, no
  low-res first stage, worker keys H3_SOL_ATTN=0 MINIMAX_H3_LOWRES_STEPS=0 MINIMAX_H3_AUDIO_T_SHARD=0
  MINIMAX_H3_DYNAMIC_LENGTH=0 (the job script's own set already), per-job key MINIMAX_H3_PROMPT_KEYFRAMES=1 (also the
  tree's default, policy.py:227,312). Its packed lines: start + 6 s voice 76168 -> 76800, 9600 rows a device, 1008
  condition rows (cuts, seeds 42 and 43); start + picture reference, no voice 78053 -> 79872, 9984, 2016 (clean).
- So `arms.env` is now `FWDS="6"`, `EXTRA="MINIMAX_H3_PROMPT_KEYFRAMES=1"`: one job, three clips, tag `sc-f6-x483329`
  (clips in `out/sc-f6-x483329/`, job id in `broker/sc-f6-x483329.job`, grids `grid-sc-f6-x483329-<clip>-f6.png`). No 4-forward clips.
- The first chain (tag sc-f6-4) was stopped by me at 14:09 PST before it sent anything (it was still waiting on task
  1916's jobs 336 and 340); the chain was launched again with the new arms under the same detach name.
- 14:07-14:12 PST: the ssh route to yyz2-d30u08 was down (loopback forward refused, rc 255). The chain treats rc 255 as
  "not yet" and keeps reading once a minute, up to 6 h. Not ours to repair.
- Device set: the tree's test mesh row (GALAXY_MESHES[0], 4x8 ring), as task 1808 ran it; not serving's worker set.
  Say so in the rows.
- Rows go to three threads: ltx-rt-mac (`ttp note --reply e507442db34a726d`), the serving project
  (`--reply 3c9a6a880bf53886` and `--reply a2459e60c403ebbc`), each under 900 characters, ending `[Authored by AI]`.
  Put each clip's packed line beside serving's: clip 1 expected 76800 / 1008 condition rows; clip 2 shows whether the
  plain picture reference gives 2016 condition rows and bucket 79872.

## Result, 14:40 PST 12-14 (this section wins)

- Broker job 353 on yyz2-d30u08, 14:14-14:16 PST, rc 0, 121 s, three clips, tag `sc-f6-x483329`. Rows:
  `/home/smarton/fasth3/data/t1918/rows.md`, `rows.json`; grids `grid-sc-f6-x483329-*.png`; clips
  `out/sc-f6-x483329/{served-job,start-as-reference,t1808-inputs}-f6.mp4`.
- By RULE.txt (not rewritten) all three read CUTS: (1) 16.08 at 39, d22 25.05, d40 45.87; (2) 16.44 at 40, d22 4.31,
  d40 38.75; (3) 10.99 at 10, d22 25.23, d40 24.80.
- Second look (`dense1918.py` -> `dense.json`, `dense-*.png`; steps to frame 120 and strips of frames 16..80):
  (1) is a continuous camera push-in from the wide start shot to a close shot of the owl and car, steps >= 4 on
  frames 17-87, peak 16.8 at 58, d0-120 66.4; no hard cut, same place and characters, the car is redrawn from a
  front view to a side view on the way; the prompt asks for a static wide shot. (2) holds frames 0-24, then the same
  push-in on frames 30-80, peak 22.5 at 49, d0-120 65.5. (3) the man straightens from his lean in the first 20
  frames (steps >= 4 on frames 1-38), still after frame 48, d0-120 24.5.
- The setting question of the rule's "(3) cuts too" is answered from records, no second job: task 1808 arm b seed 42
  (tree b5fe2096ada7) has the same noise hashes and packed line as clip 3, and its raw frames on the box read the
  same on the Y plane (`yuvsteps1918.py`, run over ssh with the box's venv python, CPU only, nothing written there):
  max step 9.38 at 10, d22 21.68, d40 21.47, against clip 3's 9.46 at 10, 21.81, 21.46 (seeds 43 / 44 of task 1808:
  6.44 / 4.55, d22 17.23 / 14.64). So no key or tree change moved clip 3; the rule's 25.0 line is tripped by that
  scene's own motion (my rule's weakness: it does not tell motion in one shot from a cut).
- Reading sent: the change follows the ex1 scene, prompt and voice, not a setting; the plain picture reference delays
  it (frames 0-24 hold) and does not remove it. Not separated by this job: the voice against the scene and prompt
  alone (no plain twin of clip 1 in the job) -> follow-up in the hand-off.
- Notes sent 14:50 PST 12-14: FIRST and ROWS (`ttp note`); ltx-rt-mac 5a6ae24267c0e2af (reply to e507442db34a726d);
  the serving project e517b2fd40648901 (reply to 3c9a6a880bf53886, with the question whether its clip ends in the
  same close shot at frames 40 / 80 / 120) and 194c31c49b45fa68 (reply to a2459e60c403ebbc, the plain picture
  reference row). Hand-off written; nothing left running.
