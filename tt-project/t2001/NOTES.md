# Task 2001: the mallow clip on seven arms, sound kept (user message id 6753)

State at 12:50 PST 12-16 (run 8054).

## Done
- Scene (12:28 PST, FIRST note posted): Momo is not this catgirl. Inputs rebuilt from `relayer-momo/mallow/src/sand-slack.mp4`:
  `/home/smarton/fasth3/data/t2001/in/{first.png,last.png,prompt.txt}` (same picture at both ends, 1344x768, frame 0 of
  the source cropped and scaled; benign beat only). Seed 42, 243 frames, 24 fps.
  Spoken line: "Here is something I've never admitted on stream: I can't function without strawberry milk!"
- Trees: `/home/smarton/fasth3/data/t2001/trees/d9b4f57fe8db` (fix head; arms fixed, bad) and `trees/c3aa12b56948`
  (serve line; arms q4, lx4, hf8, full50). Both use build `/home/smarton/fasth3/data/builds/91b739f8f40b`.
- Weight cache `/home/smarton/fasth3/data/t2001/dit_cache/minimax-h3`: 12 symlinks to t1981's entries and to t1372's two
  folded adapter entries (LightX2V fl2v 4-step, HyperFlow 8-step). New entries land in my folder.
- Kit here: drive2001.py, run2001.sh, chain2001.sh, blx04-submit.sh (template copy), env2001.yaml, unset.inc.
  Staged copy: `/home/smarton/fasth3/data/t2001/job/`.

## Arms
| arm | model | selector:arm | keys |
| bad | ErosMax fast (v1t), 3 small + 1 full | v1t:bad | recipe + MINIMAX_H3_REFINE_SOUND=off, tree d9b4f57fe8db |
| fixed | same | v1t:fixed | recipe default, tree d9b4f57fe8db |
| first-render-model | old 10Eros (q7a), assumed | q7a:q4 | 4 forwards one pass, tree c3aa12b56948 |
| lightx2v4 | base + fl2v adapter | lx:lx4 | Turbo pipeline, shift 6 |
| hyperflow8 | base + HyperFlow adapter | hf:hf8 | Turbo pipeline, shifts 12 / 3 |
| h3-full-50 | base | base:full50 | 50 steps, STEP_CACHE=0 |
| console | TT Console | (one request) | route still to read |

## Next step
1. `ttp detach t2001-chain --idle-ok "waits on the blx04 broker" -- bash /home/smarton/fasth3/data/t2001/job/chain2001.sh`
   (jobs J1, J2, J3; outputs in `/home/smarton/fasth3/data/t2001/out/<model>/`; `chain.done` at the end).
2. read2001.py + stage-read2001.sh (task 1981's reader with this scene's line), pic2001.py (L, R, mid, side: waveform
   and spectrogram, same scales), the Console request.
3. Deliver to `/home/smarton/relayer-momo/mallow/` (ledger #11198): mp4, wav, png, ROWS.txt, INDEX.txt;
   notes `ROWS mallow a/b`, `ROWS mallow all`; `ttp obligation progress/receipt o1078`.

## State 13:02 PST 12-16 (run 8054, after the 6th compaction)
- Chain `t2001-chain` (job/chain2001.sh, pid 333405; rc file state/runs/8054/t2001-chain.rc) started about 12:43 PST.
  J1 = blx04 broker job 180, exit 0 at 12:49 PST: out/v1t/{clip,audio,done}-{fixed,bad}-s42 and out/q7a/...-q4-s42
  are there. J2 (lx4, hf8) and J3 (full50) are refused on blx04 since 12:50 PST: sulphur's jobs 181-183 hold and
  wait in its queue (25 min each). The c21u08 lane is READY and has build-91b739f8f40b, the adapters, base and
  Flash (DONE-* markers): J2, J3 and the Flash job go there through its broker (broker-box kit); the blx04 chain is
  stopped by its pid once those are submitted.
- Flash arm (order o1079, user msg 6766): arm `fl6` (num_inference_steps=7 = 6 Euler forwards, one pass, full size,
  only MINIMAX_H3_PROMPT_KEYFRAMES=1; serving's mode h3-hyperflow-flash at the web's default quality "high") and
  model `fl` (T2001_KIND=flash, T2001_FLASH=/home/sulphur/models/hyperflow-flash) are in drive2001.py and
  run2001.sh; cache entry linked from t1444's copy. Serving's post steps (hqdn3d, sound to -18 dB, frame 0 pin) are
  not applied to my clips: say so in the INDEX.
- Console arm: one POST to https://console.tenstorrent.com/v1/video/jobs (model
  tenstorrent/minimax-h3-fl2va-lightx2v, prompt, duration 10, seed 42, image + last_image as JPEG data URLs), poll
  GET /v1/video/jobs/<id>, fetch video_url without the key; run as
  `ttp secret env tt-cloud -- python_env/bin/python tt-project/t2001/console2001.py <out.mp4>`. Not yet written.
- Reader: sed 1981->2001 copies of tt-project/t1981/read1981.py and stage-read1981.sh with my line ("here is
  something i've never admitted on stream i can't function without strawberry milk") and a 300-3400 Hz band; runs
  on yyz2-c31u02 at nice 19. Pictures: pic2001.py (waveform + spectrogram of L, R, mid, side, same scales), under
  fasth3-cpu. Not yet written.
- Next: deliver arms fixed/bad/q4 to /home/smarton/relayer-momo/mallow/ (clips, wavs, pictures, ROWS.txt,
  INDEX.txt), note "ROWS mallow a/b ..."; then Console, the c21u08 arms, "ROWS mallow all", the receipt for
  obligation o1078, result.json. Order o1080 (step times, sparse attention) is not this task's.

## State 13:30 PST 12-16 (run 8054, after 8 compactions: hand-off)
- Delivered to /home/smarton/relayer-momo/mallow/ (mp4, wav, png each; ROWS.txt, INDEX.txt): a bad, b fixed, c old 10Eros 4
  (blx04 job 180), d LightX2V 4, e HyperFlow 8 (blx04 job 188), f full H3 50 (blx04 job 193). Note "ROWS mallow a/b" posted 13:29 PST.
- Flash (h): yyz2-c21u08 broker job 309 (tag c21-fl-1), queued 13:22 PST, sent by the detached chain t2001-chainc
  (tt-project/t2001/chainc2001.sh, lane script run2001c.sh; rc file tt-project/state/runs/8054/t2001-chainc.rc; state in
  /home/smarton/fasth3/data/t2001/c21/). It fetches out/fl/ back and touches /home/smarton/fasth3/data/t2001/chainc.done.
  Box folder /mnt/raid/smarton/fasth3-c21u08/t2001/ is ours (remove it when the task ends).
- Console (g): see below; one POST only. Clip goes to /home/smarton/fasth3/data/t2001/out/console/clip-console-s42.mp4.
- Next step after a new clip lands: `python3 -I tt-project/t2001/deliver2001.py` (about 30 s an arm; skips done arms; rewrites
  ROWS.txt and INDEX.txt), then `ttp note "ROWS mallow all ..."` and `ttp obligation receipt o1078 "<evidence>"`.
- arms.tsv: box and job columns set by hand for f (blx04, 193) and h (yyz2-c21u08, 309): fix h's job id if the chain resubmits.
- Orders: o1079 = Flash arm added (fl6). o1080 and o1077 are other tasks' work: nothing changed here.

## State of 13:48 PST 12-16 (run 8054, hand-off `waiting`)

- Delivered in `/home/smarton/relayer-momo/mallow/`: arms a to f (mp4, wav, png each), ROWS.txt, INDEX.txt.
- Console (arm g): the one allowed request is sent and the clip is fetched:
  `/home/smarton/fasth3/data/t2001/out/console/clip-console-s42.mp4`, Console job
  `c35cbaef-ea9a-439a-8655-9b02708a62a5`. **No second request to Console.** Not read yet: the reader host
  yyz2-c31u02 has had no route since about 13:32 PST (the loopback forward refuses).
- Flash (arm h): broker job 309 on yyz2-c21u08 failed after 181 s in the audio decode:
  `Kernel file models/tt_dit/layers/kernels/aa_snake_reader.cpp doesn't exist in any of the searched paths!`
  The fault is in `run2001c.sh` (the lane job's working directory has no `models/`; `run2001.sh` on blx04 runs from
  `$Q/cwd`, where it resolves). The lane chain had sent a second job, 311, with the same script before the route
  went down: it fails the same way; its files stay in the lane folder. I stopped the lane chain (my pid 4099722).
  The failed job's files are in `/home/smarton/fasth3/data/t2001/out/fl/c21-309/`.
- Flash resent to blx04 (the route to the lane box is down): detached chain `t2001-chain4`
  (`chain4-2001.sh`, label J4, one job, `fl:fl6:42`); at 13:46 PST it waited at the occupancy check (a live
  realtime stream of sulphur on blx04). rc file: `tt-project/state/runs/8054/t2001-chain4.rc`;
  steps in `/home/smarton/fasth3/data/t2001/chain-steps.log`; done marker `out/fl/done-fl6-s42.json`.
- Next step: when the chain has ended and yyz2-c31u02 answers: put J4's broker job id into line h of `arms.tsv`,
  `python3 -I tt-project/t2001/deliver2001.py` (delivers g and h, rewrites ROWS.txt and INDEX.txt), check both
  lines and the INDEX wording for Flash (form, `H3_SOL_ATTN=0`, box, job), then
  `ttp note "ROWS mallow all ..."`, `ttp obligation receipt o1078 "<evidence>"`,
  `bin/fasth3-box-hours add` for jobs 309/311 (yyz2-c21u08) and J4 (blx04) if the chains did not add them,
  and name or remove the lane folder `/mnt/raid/smarton/fasth3-c21u08/t2001/`.
- If run2001c.sh is used again: give the lane job a working directory where `models/` resolves to
  `/mnt/raid/smarton/fasth3-c21u08/t2001/trees/c3aa12b56948/models`.

## State of 14:08 PST (run 8104)

Coordinator's update of 13:55 PST acted on: do not wait for yyz2-c31u02 (no route since 13:37 PST; Quad's 13:55-22:30 PST),
the wake probe waits on the Flash chain's rc alone, the four /tmp/t2001-*.txt files are now in the run folder 8104.

- Console (g) delivered 13:59 PST, read on the project host: `local-read2001.sh` (the same read2001.py with `--asr none`
  through fasth3-cpu), switched on in deliver2001.py by `READ2001_LOCAL=1`. Its row: side against mid -14.71 / -12.58 /
  -12.41 / -15.51 dB (whole / 1-2 kHz / 2-4 kHz / voice band), -10.15 LUFS, peak -0.18 dBFS, 0 clipped, above 12 kHz
  -31.82 dB; word error 'not read'. ROWS.txt says which clips were read where.
- Check of the local reader: arm a's raw sound read here gives the numbers of the yyz2-c31u02 read (-16.67 LUFS, peak
  -0.37, correlation 0.8481, above 12 kHz -36.66) and the same wav (sha256 9880239a39ab...). Test folder removed.
- Seven of eight arms are in /home/smarton/relayer-momo/mallow/ (a-g). Flash (h): chain t2001-chain4 (pid 2016932, log
  tt-project/state/runs/8054/t2001-chain4.log) is still refused at the submit, try 18 at 14:05 PST: "blx04 held by a
  live stream" or "1 other FastH3 job(s) already run or wait there". yyz2-c21u08 has no route (checked 14:02 PST).
- The steps after the chain are scripted: `finish2001.py`, the wait's on_pass_cmd. It needs the Flash clip
  (out/fl/done-fl6-s42.json), runs deliver2001.py with READ2001_LOCAL=1, checks line h of ROWS.txt and the h block of
  INDEX.txt (box blx04, commit c3aa12b56948, a broker job, keys), posts "ROWS mallow all" and the receipts of o1078 and
  o1079 once (marker files finish.noted, finish.o1078, finish.o1079 in the data folder) and writes the `done` hand-off
  with the chat message built from ROWS.txt. Anything not as expected: exit 1, a model run reads the tail.
  `python3 -I -B tt-project/t2001/finish2001.py --dry` prints the message from the files as they are.

Next step if a model run wakes: read the tail finish2001.py printed (no clip: see chain-steps.log and the job's log in
out/fl/; a row or INDEX line off: fix arms.tsv or the file it names), then run finish2001.py again by hand with
`TTP_RESULT=$TTP_RUN_DIR/result.json`.
Left for the follow-up the hand-off names: word error of g and h (deliver2001.py without READ2001_LOCAL once
yyz2-c31u02 answers, after 22:30 PST), and removing /mnt/raid/smarton/fasth3-c21u08/t2001/ and
/mnt/raid/smarton/fasth3-t1735/t2001/ on the far boxes.

## State of 15:06 PST 12-16 (run 8127): the set is complete, task done

- Flash (arm h): blx04 gave chain4 its turn at 14:56 PST, broker job 213 (completed, 100 s on the device, clip written 15:00 PST).
  The route to yyz2-c21u08 came back about 14:58 PST and its broker was free and not held, but nothing was sent there (the
  update's rule: a turn on blx04 is kept, nothing is sent twice).
- Words of Console (g) and Flash (h) read on yyz2-c31u02 at 15:02 PST by `deliver2001.py` without READ2001_LOCAL:
  g word error 0.071 (15 words heard, "something" twice), h 0.000 (14 words, mean word probability 0.882).
- ROWS.txt and INDEX.txt in /home/smarton/relayer-momo/mallow/ rewritten 15:05 PST with all eight arms; rows note and the
  receipts of o1078 and o1079 posted by finish2001.py.
- Lane job fix kept for a later use of the lane: run2001c.sh links `models` into the job's cwd (jobs 309 and 311 failed on
  `Kernel file models/tt_dit/layers/kernels/aa_snake_reader.cpp doesn't exist`: kernel sources are looked up from the cwd first).
  Not run on the device.
- Far-box folders removed 15:05 PST: /mnt/raid/smarton/fasth3-c21u08/t2001/ (yyz2-c21u08) and /mnt/raid/smarton/fasth3-t1735/t2001/
  (yyz2-c31u02); their small logs are in /home/smarton/fasth3/data/t2001/c21/far/. Box-hours booked for jobs 213, 309 and 311.
- Next step: none.
