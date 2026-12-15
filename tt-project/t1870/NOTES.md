# Task 1870 notes (Flash first + last + pinned voice, hedgehog case, packet for ltx-rt-mac)

Run 7286 started 01:11 PST 12-14. Hand-off of this run by about 02:40 PST.

## Done
- 01:20 PST: reply to ltx-rt-mac note 95813a398c618a3c sent (note d8e8345e4a4e547c); DUE line in progress.md
  (native packet 04:30 PST 12-14; constructed reference forwards 1 and 2 later, see CPU-REF-PLAN.md).
- Update o926 acked: my part is (3), the CPU render starts on yyz2-d26u08, none on yyz2-d30u08.
- Fixture (records only, no answer from sulphur needed):
  - prompt: cases.json key ex4 field video_prompt (/home/smarton/fasth3/data/t1122/cases.json), 1215 chars,
    sha256 f5588a0c87f713f742cd9410839738e18497f71f04b85a602cc29cbedc48c085. It is what serving sends for its
    hedgehog first+last Flash case after its cut #10779 (sulphur handoff11279/p2-repros.txt). Two spoken lines.
  - pictures: /home/smarton/fasth3/data/t1543/lxr-rfl/anchor-first.png (sha ddf36130...) and anchor-last.png
    (sha 049fa3e5...), 1344x768; first is bit-equal to the centre-crop resize of serving's
    mode_matrix_inputs/ex4/first.jpg (PSNR 99). On yyz2-d30u08: /mnt/raid/smarton/fasth3-t1793/in/pics/.
    The lane's ex4-first.png (fa775f75) is another resize of the same picture (37.6 dB), not used here.
  - voice: /home/smarton/fasth3/data/flash-voice-authors/in/voice/voice.wav sha e5c8efda351b... (FastH3's pinned
    voice; serving has no hedgehog voice file: "NO Flash voice/picture job has run on our side").
  - keys: voice arm = task ref2va, ref2va_bf16, MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0; twin = task t2va with
    image + last_image, fl2va_bf16; 6 and 4 forwards; MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1.
- Box yyz2-d30u08 at 01:25 PST: occupancy free; no HOLD; build-a29b7b89691c is what trees of build key 7521c0d87053
  run on there (tasks 1841, 1842); tip bd5ff4ccf50e has that key; tree-dc803793a692 staged (tip minus 1 commit).
- CPU reference kit written by a subagent (not run): CPU-REF-PLAN.md, ref1870.py, noise1870.py, cmp1870.py,
  prep1870.sh, text1870.sh, stage1870.sh, cpujob1870.sh, guard1870.sh, upd26-1870.sh. Syntax-checked only.
  Cost: about 2.3-2.7 h a forward on 24 cores, 72 GB; task 1841's render holds CPUs 8-31 of yyz2-d26u08 until
  about 19:00-20:30 PST 12-14.

## Next
1. Device kit: drive1870.py (drive1841.py hooks over drive1842.py as base), devjob1870.sh, send1870.sh; stage tip
   tree on the box with --link-dest; ledger entry; device-lint; send through the broker (4 arms: v6 t6 v4 t4).
2. FIRST note, copy dumps and clips to /home/smarton/fasth3/data/flash-fl-voice-packet/, reads, ROWS note.
3. CPU reference: commands in CPU-REF-PLAN.md.

## 01:50 PST 12-14 (run 7286, after compaction 5)
- Updates taken at 01:46 PST: prompt-form arm (base guide's tagged prompt form for a voice job, task 1841's note of 01:25 PST) is a fifth arm
  after v6 t6 v4 t4 if the form differs, seed 42 at 6 forwards; else a line `NOT RUN prompt-form arm:` with the cost of one more job.
  Order o927 (block 0 read) is task 1843's.
- Tip bd5ff4ccf50e against dc803793a692: no file under ttnn tt_metal runtime differs, so the tip stages with --link-dest on tree-dc803793a692
  and runs on build-a29b7b89691c. Sender pattern: tt-project/t1841/send1841.sh (ttp copy rsync, occupancy, run-bg -t 600 --preemptable).
- Not yet done at 01:50: device kit (drive1870.py, devjob1870.sh, send1870.sh), tree and cell on the box, sulphur note, CPU reference start.

## 02:06 PST 12-14 (run 7286, after compaction 7)

Done since 01:50 PST:
- Device kit written (nothing sent to the broker yet): `drive1870.py` (loads `tt-project/t1842/drive1842.py` as its
  base; one untimed clip of seed 41, then seed 42 with the dump), `arm1870.sh <arm> [collect]` (the command the broker
  kit's job.sh runs; arms v6 t6 v4 t4 p6), `devstage1870.sh` (stages kit, cells and the tip's tree on yyz2-d30u08,
  checks sums there, imports the driver with no device; ends `STAGED-OK`), `chain1870.sh` (one broker job an arm by
  `tt-project/harness/templates/broker-box/send.sh run`, budget 570 s, once more with tag `<arm>b` after a 7, stops at
  75 or a failure; state and `chain.log` in `tt-project/t1870/broker/`, which git ignores).
- Prompts: `prompt-served.txt` (the as-served test prompt), `prompt-tagged.txt` (the base card's tagged form, arm p6,
  a prompt-form arm of FastH3's own; coordinator addition of 01:46 PST).
- Coordinator addition of 02:02 PST (decode split, ltx-rt-mac note 3c373ad3c8779f4c): every arm saves
  `dump/vae-latent.npy` (the latents as they enter vae.decode); arms v6 and t6 (`T1870_RGB=1`) decode the same latents
  once more on the device with float output after the clip and its DONE (`dump/vae-rgb-raw.npy`, before de-normalize
  and clamp; `dump/decode-split.json` has shapes, sha256 of the latent, min/max/mean, pixel mean and std). Raw YUV is
  `out/<arm>/s42/frames.yuv`; the MP4 is made from it after the job. Reply on the thread: note a12a9194938a79ba
  (02:03 PST). DUE note in progress.md: sums about 03:30 PST, authors' fp32 VAE decode on yyz2-d26u08 and the rows at
  frames 0, 8, 24, 120 by 08:00 PST 12-14.
- Ledger on yyz2-d30u08: entries 10304 (`/mnt/raid/smarton/fasth3-d30u08/t1870`) and 10305
  (`/mnt/raid/smarton/fasth3-d30u08/tree-bd5ff4ccf50e`), both end 2026-12-21.
- 02:04 PST: `devstage1870.sh` started detached (log and rc: `tt-project/state/runs/7286/devstage1870.{log,rc}`).

Exact next step:
1. `tail -n 5 tt-project/state/runs/7286/devstage1870.log` must end `STAGED-OK` (a relaunch of the script is safe).
2. `ttp detach chain1870 --idle-ok "waits on the yyz2-d30u08 broker" --results "tt-project/t1870/broker/*.rcseen" -- bash tt-project/t1870/chain1870.sh`
3. Per arm on the box: `/mnt/raid/smarton/fasth3-d30u08/t1870/out/<arm>/{dump/, s42/, run-<epoch>.log, results.jsonl}`;
   `tt-project/t1870/broker/chain.log` has a line an arm; `out/SHA256SUMS` on the box at the chain's end.
4. Then: FIRST note, clips (exp1842.sh pattern on the box), copy back meta, sums, logs, clips; packet README; reads
   (ROWS note); decode split (authors' VAE on yyz2-d26u08, at most 16 threads, nice 19); CPU reference (five commands
   above); notes to ltx-rt-mac; the one sulphur note if not sent.

## 02:10 PST 12-14 (run 7286, after compaction 8: hand-off state)

- Staging ended `STAGED-OK` at 02:08 PST (kit and tree bd5ff4ccf50e on yyz2-d30u08, sums ok, `collect` of v6 and t6 rc 0).
- Chain started detached at 02:09 PST: `ttp detach chain1870 ... -- bash tt-project/t1870/chain1870.sh` (pid 2851821),
  arms v6 t6 v4 t4 p6, one broker job each (try a, then b on code 7). Check:
  `tt-project/harness/bin/ttp detach --check tt-project/state/runs/7286/chain1870.rc`. Log: `tt-project/t1870/broker/chain.log`,
  per try `broker/<arm><try>.run.log` and `.rcseen`. A relaunch of chain1870.sh skips finished arms.
- The one question to sulphur went at 02:05 PST (note adcd94c29b43fe61; an earlier progress line says 02:08, wrong).
- Decode-split reply on ltx-rt-mac's thread: note a12a9194938a79ba (02:03 PST). Promised: sums about 03:30 PST, rows by 08:00 PST.
- Order o927 (msg 5751) is for task 1843: nothing changed here for it.

### Next wake, in order
1. Read `broker/chain.log`; for a failed arm the first error and last 20 lines of `broker/<tag>.run.log` and on the box
   `$Q/out/<arm>/run-<epoch>.log` (Q=/mnt/raid/smarton/fasth3-d30u08/t1870). rc 6 = driver failed (hooks never ran before).
2. `ttp note "FIRST flash fl voice: ..."`; send ltx-rt-mac (reply on 3c373ad3c8779f4c) the sha256 of v6 and t6:
   `dump/vae-latent.npy`, `dump/vae-rgb-raw.npy`, `s42/frames.yuv`, the MP4 (from `$Q/out/SHA256SUMS` and `dump/decode-split.json`).
3. Export clips on the box (exp1842.sh pattern), copy back meta, sums, logs, clips; build the packet folder
   `/home/smarton/fasth3/data/flash-fl-voice-packet/` (README, both prompts, dump index, gaps, SHA256SUMS).
4. Fill dump gaps on CPU (token-id sha256, resized picture and voice shapes, checkpoint sums).
5. Step 3 reads, `ttp note "ROWS flash fl voice: ..."`; prompt-form arm p6 beside v6 (label: FastH3's own arm).
6. Decode split (3): CPU decode of v6's `vae-latent.npy` with the authors' fp32 VAE on yyz2-d26u08 (<= 16 threads, nice 19,
   under the home folder); (4) luma rows at frames 0, 8, 24, 120 at the four borders, reading rule first,
   `ttp note "ROWS flash fl decode split: ..."` headed "luma lines are read on raw clips; the serving host corrects them for users".
7. CPU reference forwards 1 and 2 (the five commands above); tell ltx-rt-mac the corrected time (about 00:00-02:00 PST 12-15).
8. `ttp obligation receipt o926` once the part is checked. Seeds 43, 44: not run (no room).

## 03:46 PST 12-14 (run 7330, after its 3rd compaction): state

Read this section first; it replaces "Next" above.

Rules that win over the spec (restart of run 7330): CPU steps only on yyz2-d26u08, no box lock, nice 19,
at most 16 threads, detached; no lock, ssh or job on yyz2-c31u02 or yyz2-c21u08; never wait on the
yyz2-d30u08 cpu lock; no further device job of this task on yyz2-d30u08 or yyz2-c21u08 (order o930, acked).
Order o931 (task 1883's flicker figure): acked; my flicker figures name mask (each clip's own still pixels)
and source (raw frames.yuv, no encode); no ratio between clips with different pictures is passed on bare.

Done in runs 7312 and 7330:
- five arms rendered (v6 job 109, t6 110, v4 116, t4 122, p6 128), seed 42 only; dumps in the packet.
- reads: `reads/rows-video.json` (judge1870.py, raw frames), `reads/snd/voice.jsonl`, `measures.jsonl`.
  Pictures held at 6 and 4 forwards: frame 0 PSNR RGB 32.5-34.2 dB, last frame PSNR Y 33.5-34.1 dB.
  Raw-clip luma against the first picture: -1.3 to -1.8 levels at frame 0, -5.5 to -7.0 at frame 120;
  last frame -2.7 to -3.5 against the last picture.
  Voice not held: ECAPA cosine v6 0.018, v4 0.082, p6 0.041, twins t6 -0.057, t4 -0.008 (line 0.68).
  Voice arms are louder (rms -11.9 / -11.2 dB against -19.8 / -23.2) with peak 1.0, 0.02-0.05 % clipped.
  Still flicker, own still pixels, raw frames, stored Y levels: v6 1.382, t6 1.186, v4 1.909, t4 1.194,
  p6 1.359; v4 has a camera push-in (still pixels 47.7 %), so v4/t4 is not like for like.
  Look (helper, sheets + crops): first and last pictures held in all arms; no cut, flash or seam; eyes
  pop open at frame 2 in v6/v4/p6; one-frame pose jumps in t6 (214->215) and t4 (122->123); t4's rabbit
  face smeared at 212-218; lips move in the speech spans in every arm.
  No Console LightX2V flicker figure on record for this case. VBench: route none (not scored).
- label correction (restart item 3): `LABEL-CORRECTION.md` here and in the packet's `decode-split/in/`;
  drive1870.py and gen1870.py text fixed; note a9959e51b0a4655e sent (reply to 754ad82f77b7df73).
- decode split rows so far: `ROWS-decode-split.md` (frames 0 and 8 of the authors' decode only).

Running on yyz2-d26u08 (load about 80 on 64 CPUs at 03:45 PST):
- authors' decode `dsplit1870.py` pid 3577752: out `/home/smarton/fasth3-t1870/dsplit/out/v6/`; has
  auth-f000-*, auth-f008-*; about 107 s a tile; frame 120 about 04:42 PST, frame 24 about 05:32 PST.
  When `auth-f120-rgb.npy` and `auth-f024-rgb.npy` exist: `timeout 230 bash tt-project/t1870/mkrows1870.sh`,
  judge, send `ROWS flash fl decode split:` (promised by 08:00 PST), then stop pid 3577752 (check its
  command line names dsplit1870.py first).
- constructed reference render pid 3966564 (see CPU-REF-RUN.md): forward 1 since 03:13:42 PST; good end
  is `/home/smarton/fasth3-t1870/ref-flv-s42/FORWARDS-DONE`. Not before 15:00-17:00 PST (an estimate).
- pull `pull1870c` (run 7312) still running: `ttp detach --check tt-project/state/runs/7312/pull1870c.rc`;
  then `python3 -I tt-project/t1870/gen1870.py --all` rebuilds README and SHA256SUMS.

Notes still owed to ltx-rt-mac (<= 1000 chars, time from date, end with the AI tag):
1. `ROWS flash fl voice:` (the read rows above) 2. packet path 3. expected time of the constructed
reference 4. `ROWS flash fl decode split:` (after frames 120 and 24).
Then: box seconds (`bin/fasth3-box-hours add yyz2-d30u08 1870 ...`), `ttp obligation receipt o926`,
`tp-commit --check`, result.json (waiting on the decode frames, wake_tier standard).

## 03:52 PST 12-14 (run 7330): hand-off state, waiting on the authors' decode

Sent to ltx-rt-mac this run (all as `ttp note --reply <id>`; `--to ltx-rt-mac` is refused, the project is on
another machine): label correction a9959e51b0a4655e (reply to 754ad82f77b7df73, thread 3c373ad3c8779f4c);
`ROWS flash fl voice` 1/2 2a54f46cc73c14e7 and 2/2 6f76184cd3b8c7c1, packet path f23e6e41a4687126, constructed
reference timing 902b9b5519b45f6f (replies to 95813a398c618a3c). Texts: note-*.txt here and in the packet's reads/.
Packet: README.md, reads/READS.md (the read rows and the look), SHA256SUMS rebuilt 03:52 PST (17 arm files of later
forwards still on their way through pull1870c, a detached copy of run 7312).
Box seconds of the five device jobs are booked (fasth3-box-hours report shows them). Obligation o926 reads
`received` already; my part holds (render on yyz2-d26u08; nothing of this task runs on yyz2-d30u08).

Still owed: `ROWS flash fl decode split:` (by 08:00 PST) and, much later, the constructed reference's rows.

Exact next step (the wake, probe `bash tt-project/t1870/probe-dsplit.sh`):
1. `timeout 230 bash tt-project/t1870/mkrows1870.sh` (pulls from yyz2-d26u08 by `ttp copy`, no lock), read
   `ROWS-decode-split.md`, judge by the reading rule (tt-project/t1883/RULE.txt), fix `note-decode-split.txt` to
   <= 960 characters, send it with `ttp note --reply 754ad82f77b7df73 "<text>"`.
   Decode pace at 03:49 PST: 28 units (one chunk) in 2570 s; frame 120 about 04:32 PST, frame 24 about 05:15 PST.
2. Stop the decode: on yyz2-d26u08 `ps -o args -p 3577752` must name dsplit1870.py, then `kill 3577752`.
3. `ttp detach --check tt-project/state/runs/7312/pull1870c.rc`; when it ended, `python3 -I
   tt-project/t1870/gen1870.py --all`; a failed pull: `ttp detach pull1870d -- bash tt-project/t1870/pull1870.sh`.
4. Then wait on the constructed reference: good end is `/home/smarton/fasth3-t1870/ref-flv-s42/FORWARDS-DONE`
   on yyz2-d26u08 and `upd.rc` holding 0; bring-back and compare commands are in CPU-REF-RUN.md; rows go out as
   `ROWS flash fl voice cpu ref:` labelled "constructed reference".

## 04:45 PST 12-14 (run 7361): seeds 43 and 44 job sent, decode rows with frame 120

Updates acted on: 04:00 PST (follow-up 21466) and 04:28 PST (qwait-1870-own): the seeds job on yyz2-d30u08 through
tt-buddy's broker. This supersedes the 03:46 PST line "no further device job of this task on yyz2-d30u08".
- Kit change: `drive1870.py` takes `T1870_SEED` (42, 43, 44), `arm1870.sh` takes arms `<arm>s43` / `<arm>s44`
  (v6 t6 v4 t4; no RGB second decode). Restaged with `restage1870s.sh` (sums on the box ok, collect 1 test).
- Chain: `ttp detach chain1870s --idle-ok ... -- bash tt-project/t1870/chain1870s.sh` (04:37 PST; state in
  `broker/`, log `broker/chain.log`; rc file `tt-project/state/runs/7361/chain1870s.rc`). Order: v6s43 t6s43 v6s44
  t6s44 v4s43 t4s43 v4s44 t4s44, one broker job per arm (570 s body), send.sh books the box seconds.
  A rerun of the chain skips arms with `broker/<arm>.done`.
- Reads made seed-aware: `T1870_SEED=43 T1870_ARMS=v6s43,t6s43,v4s43,t4s43 bash tt-project/t1870/judge1870.sh rows`
  (writes `reads/rows-video-s43.json` on the box) and `T1870_SEED=43 bash tt-project/t1870/exp1870.sh t6s43:v6s43
  t4s43:v4s43` (mp4s in `clips/` on the box). No box lock for either (nice 19 on the box).
- Likeness (ECAPA) of seeds 43 / 44: the only host with the route is yyz2-c31u02 (Quad's until about 06:30 PST): no
  ssh, lock or job there before Quad's free word. Until then the seeds rows carry loudness, clipping, pictures and
  fair flicker, and say that the likeness is not read yet.
- Fair flicker for the seeds: `tt-project/t1883/flickfair1883.py` on the exported mp4 pairs (blx04, fasth3-cpu),
  encode named: x264 ultrafast crf 20 (our export).
- Decode split at 04:40 PST (frames 0, 8, 120 in; frame 24 to come about 05:15-05:32 PST): device minus authors on
  still pixels -0.22 / -0.19 / -0.18 (PSNR 51 dB): the same small offset at every frame; frame 120 minus frame 0
  -6.45 authors' against -6.41 device: the loss is in the latent or common to the VAE, not in our decode. Note not
  sent yet (waits for frame 24; promised by 08:00 PST).
- pull1870c (run 7312) ended rc 0 at 04:05 PST: rebuild the index with `python3 -I tt-project/t1870/gen1870.py --all`
  after the seeds files are in.

## 04:52 PST 12-14 (run 7361, after its 3rd compaction): seeds chain near its end, reads kit, likeness on blx04

- Chain `chain1870s`: 6 of 8 arms rc 0 at 04:49 PST (v6s43 t6s43 v6s44 t6s44 v4s43 t4s43); v4s44 and t4s44 to come.
  End line in `broker/chain.log`: "seeds chain ended: done N of 8 arms".
- `reads1870s.sh` (new): `box [seeds]` (mp4 export + rows on the box's CPUs under `ttp lock --cpu yyz2-d30u08`),
  `pull` (small files into the packet: `reads/rows-video-s4x.json`, `clips/*-s4x.mp4|jpg`, `<arm>/s4x/audio.npy`),
  `flick [seeds]` (fair flicker, `tt-project/t1883/flickfair1883.py`, fasth3-cpu), `voice` (ECAPA whole-track cosine
  on blx04, all seeds; seed 42 again as the proof of this host against the yyz2-c31u02 rows), `all` (box, pull, flick).
- Likeness on blx04 instead of waiting for yyz2-c31u02: `ecapa-env.sh` builds `/home/smarton/fasth3/data/ecapa/
  {venv,dl-ecapa}` (torch CPU, speechbrain; the public speechbrain/spkrec-ecapa-voxceleb with no token); detached as
  `ecapaenv` (rc file `tt-project/state/runs/7361/ecapaenv.rc`). `voice1870b.py` = snd1870.py's `cos_voice_whole`
  with 4 threads, plus a control row (the two halves of the voice file). Seed-42 values to match: v6 0.0181,
  v4 0.0818, p6 0.0406, t6 -0.0565, t4 -0.0083. Output: `reads/snd/voice-blx04.jsonl` in the packet.
- Seed-42 fair flicker (x264 ultrafast crf 20, our export, frames 24-242, 16x16 blocks, 754 = 20 % stillest; grey
  levels of 255, twin / voice): 6 forwards still in both 0.060 / 0.128 (2.15), strict 0.049 / 0.127 (2.60, 555
  blocks), own stillest 0.050 / 0.128 (2.54), pick turned 0.067 / 0.128 (1.91); 4 forwards both 0.101 / 0.207 (2.05),
  strict 0.070 / 0.158 (2.26, 487), own 0.073 / 0.208 (2.86), turned 0.133 / 0.208 (1.57). Files
  `reads/flickfair-f{6,4}-s42.{json,txt}` in the packet. Never post judge1870's own-mask ratio bare.
- Next, in order: (1) chain end; (2) `bash tt-project/t1870/reads1870s.sh box` then `pull` then `flick "43 44"` then
  `voice` (after `ecapaenv.rc` reads 0); (3) `ttp note "ROWS flash fl voice seeds: ..."` and the same with
  `ttp note --reply 95813a398c618a3c` (at most 1000 characters, `[Authored by AI]`); (4) `python3 -I
  tt-project/t1870/gen1870.py --all`; (5) the decode split: `bash tt-project/t1870/probe-dsplit.sh`, then
  `mkrows1870.sh`, the note with `--reply 754ad82f77b7df73`, stop pid 3577752 on yyz2-d26u08 after checking its args;
  (6) the constructed reference (not before 15:00 PST).

## 05:03 PST 12-14 (run 7361): seeds rows in and sent; decode split frame 24 in

- Seeds chain `chain1870s` ended 04:53 PST: 8 of 8 arms rc 0 (v6 t6 v4 t4 at seeds 43 and 44; broker jobs on
  yyz2-d30u08, 80-101 s each). Reads: `reads43` rc 0, `reads44.sh` rc 0 at 05:01 PST (rows on the box, pull, fair
  flicker of seeds 43 and 44, likeness of all 13 clips on blx04, table).
- Table: `/home/smarton/fasth3/data/flash-fl-voice-packet/reads/rows-seeds.txt` (and `.json`), printed by
  `python3 -I tt-project/t1870/rows1870s.py <packet>`.
- Result on three seeds: both pictures held at 6 and 4 forwards (frame 0 32.5-32.9 dB voice arm, 33.4-34.2 twin; last
  frame 33.5-33.8 dB Y voice arm, 33.6-34.1 twin). Voice not held on any seed: likeness 0.02 / 0.02 / 0.06 at 6
  forwards, 0.08 / 0.07 / 0.08 at 4 (line 0.68; the voice file's halves 0.78; twins -0.09 to 0.02). Voice arm rms
  -10.7 to -11.9 dB, peak 1.000, clipped 0.02-0.11 %.
- Fair flicker (x264 ultrafast crf 20, our export of both clips; twin / voice, grey levels): blocks still in both, 6
  forwards 0.060 / 0.128, 0.059 / 0.126, 0.059 / 0.128; 4 forwards 0.101 / 0.207, 0.247 / 0.771, 0.191 / 0.419. The
  turned pick (voice : twin) at 6 forwards 1.91, 1.37, 0.68: seed 44 does not confirm on the voice clip's own blocks.
- Likeness on blx04 (`/home/smarton/fasth3/data/ecapa`, built by `ecapa-env.sh`): the five seed-42 clips match the
  yyz2-c31u02 values to 4 decimals. `bash tt-project/t1870/reads1870s.sh voice` reads all clips again.
- Sent: `ROWS flash fl voice seeds:` to ltx-rt-mac at 05:02 PST (reply on 95813a398c618a3c, its inbox id
  b45f91bd9c4c958c; text in `note-seeds.txt`).
- Decode split: `probe-dsplit.sh` passed at 05:01 PST (frame 24 on yyz2-d26u08, FRAMES-DONE there); `mkrows1870.sh`
  runs detached as `mkrows` (run 7361). Next: read `ROWS-decode-split.md`, send the note (reply on 754ad82f77b7df73),
  `ttp note "ROWS flash fl decode split: ..."`, stop pid 3577752 on yyz2-d26u08 only if `ps -o args -p 3577752` names
  dsplit1870.py and the whole-clip decode is not wanted (it is not: four frames answer the question).
- Then only the constructed reference is open (forwards 1 and 2; FORWARDS-DONE on yyz2-d26u08, not before 15:00 PST).

## 05:12 PST 12-14 (run 7361): decode split sent, the reference's CPU list changed, packet index rebuilt

- Decode split: all four frames in. Note sent to ltx-rt-mac with `ttp note --reply 754ad82f77b7df73` at about 05:05 PST,
  filed as 3fe892338406bc58 (text: `note-decode-split.txt`). Our decode job on yyz2-d26u08 (pid 3577752) stopped by pid.
- Packet: `gen1870.py --all` ran at 05:07 PST (README 258 lines with a "Seeds 43 and 44" section and the decode split's
  four frames; SHA256SUMS 367 files).
- Constructed reference (render pid 3966564 on yyz2-d26u08): at 04:26 PST forward 1 was at block 4 of 50 after 4342 s,
  1085 s a block against the plan's 430-490 s (about 15 h a forward). Cause: its CPU list 0-7,32-39 held CPUs 1 and 2,
  which root `wekanode` processes fill at 100 % at nice 0, so two of its 16 threads got almost nothing and the other 14
  waited on them (601 % CPU on average). At 05:06 PST: `taskset -a -cp 0,3-7,32,35-39,40-55 3966564` (40-55 were our
  own decode job's; undo `taskset -a -cp 0-7,32-39 3966564`; change ledger #10386). At 05:10 PST the render took
  1390 % CPU over 20 s. If seconds per block fall by the same factor (about 470 s a block): forward 1 at about 11:00 PST,
  forward 2 at about 17:30 PST 12-14. Not measured yet: block 8's line gives the rate.
- Wait: `tt-project/t1870/probe-ref.sh` (exit 0: forward 1's file there and `$D/F1-READ` not yet, both forwards DONE,
  the pid gone, or 12:30 PST with no forward 1). Next step on a wake: `CPU-REF-RUN.md` section 6 steps 2 and 3 (with only
  forward00.pt: pull it with layout.json, run.log, progress.jsonl, compare forward 1, `touch $D/F1-READ`, send the rows
  as `ROWS flash fl voice cpu ref:` labelled constructed reference, hand off waiting on the same probe).
- Open: only the constructed reference (cells cpu-ref-f1, cpu-ref-f2).
- 05:15 PST: `progress.jsonl` grows by a line per 4 blocks (it is not rewritten). Block 8 came at 05:12:00 PST (7097 s):
  blocks 4 to 8 took 2755 s, 2424 s of them before the change. If the old rate held until the change, the 1.77 blocks
  after it took 331 s, about 187 s a block (rough; task 1841 has 212 s a block on 24 cores). Range until block 12's
  line: 187 to 470 s a block, forward 1 between about 07:30 and 10:45 PST, forward 2 between about 10:00 and 17:15 PST.
  `rate1870.sh` (detached as rate1870b; the first start parsed the whole file and was stopped by its pid 3873181)
  writes the clean rate over blocks 8 to 12 into `/home/smarton/fasth3/data/flash-fl-voice-cpu-ref/ref-rate.txt` and
  as a note.
- 05:20 PST: user order o932 (message 5857, the device hang of ltx-rt 33060df8d39f with LightX2V reference weights) came
  to this run because it answers the chat. Nothing changed for it and nothing started: it is not a cell of this task.
  Fact handed on: tree bd5ff4ccf50e contains 33060df8d39f and 54bc1bd94258, and the seven Flash jobs with a voice of this
  task (v6, v4, p6 at seed 42; v6, v4 at seeds 43 and 44) all finished on yyz2-d30u08 through the broker.
- State at the hand-off (05:20 PST): `waiting`, probe `bash tt-project/t1870/probe-ref.sh`. Next step on a wake: section
  "05:12 PST" above (forward 1: pull, compare, touch F1-READ, rows by note; FORWARDS-DONE: both, packet, hand off done).

## 06:50 PST 12-14 (run 7392): task 1886's finding in the packet; the reference render is alive

- Updates of 06:00 and 06:35 PST acted on.
- Reference render on yyz2-d26u08: pid 3966564 alive (state RNl/SNl, nice 19, about 910 % CPU, host load 50-61 while
  Quad runs device tests there until about 07:15 PST). Forward 1 at block 24 of 50 at 06:37 PST; blocks 20-24 took
  339 s a block (256 s on blocks 8-12). Estimate: forward 1 about 09:05 PST (08:40 if the rate goes back to 256 s),
  forward 2 about 12:15-13:45 PST. No restart, no move.
- Finding of task 1886 (follow-up 21657) is in the packet: `tt-project/t1870/finding1886.py` copies
  `/home/smarton/fasth3/data/t1886/rows-ref.json`, `rows-fl.json` and `par/accept.txt` to `findings/t1886/` and writes
  `findings/FINDING-1886.md`; `gen1870.py` appends it to the README (line 259). `ecapa.json` named in the update is
  not in task 1886's folder: the likeness values are in the two rows files.
  README.md sha256 fcb6d0fb10f0..., SHA256SUMS 372 files (sha256 7984434d6c1a...), `sha256sum -c` clean.
- Correction to the update's wording: task 1886's 0.562 -> 0.578 row is not "voice alone". Its cell `ref` is task
  1842's arm c on task 1793's speaker case, with first + last pictures and the voice (drive1842.py lines 245-248).
  So both cases carry both pictures: the pictures alone do not explain the lost voice on the hedgehog case.
- Note to ltx-rt-mac: c974ac9fae215ade (06:49 PST, text in `note-finding-1886.txt`), a reply to 754ad82f77b7df73.
- Next: unchanged. `bash tt-project/t1870/probe-ref.sh` exits 0 when forward 1's file is there; then CPU-REF-RUN.md
  section 6 step 2 (pull forward00.pt, compare, `touch F1-READ`, rows to ltx-rt-mac as constructed reference), then
  wait on the same probe for forward 2 (step 3), then the receipt for obligation o926 and the final hand-off.

## 09:40 PST 12-14 (run 7444): forward 1 read, start digests, tree labels

- Update 07:25 PST acted on. (1) `TREES.md` (copied to the packet's `findings/TREES.md`, appended to the README by
  `gen1870.py`): the tree of each hedgehog render (this task's 13 clips and the device dump: ltx-rt bd5ff4ccf50e,
  build key 7521c0d87053, zero-pad voice encode; task 1886 before cfce12888e58, after 759b1ee379de, source
  `tt-project/t1886/flash1886.sh` lines 6, 28-29). (2) `startdig1870.py` writes sha256 digests of each part of
  forward 1's start state on both sides (`$D/startdig1870.json`, `.md`): video and audio noise and the layout equal;
  first / last picture rows and voice rows not equal (rel L2 1.32 %, 1.27 %, 6.91 %); prompt embeddings: reference
  0317dddc502859f4, device not dumped. So the non-voice start is matched only in noise and layout.
- Forward 1 of the constructed reference: done on yyz2-d26u08 at 09:27 PST (22399 s). Pulled `forward00.pt`
  (sha256 74beb190aa3f... equal on both ends), `layout.json`, `run.log`, `progress.jsonl`. `cmp1870.py` rows
  (`$D/cmp1870.json`, log `$D/cmp1870.log`): velocity video cos 0.998103 rel L2 6.22 %, audio cos 0.964435 rel L2
  26.46 %; after the step video 0.28 %, audio 2.05 %; time levels equal. `$D/F1-READ` is set.
- Packet: `refmd1870.py` writes `cpu-ref/REF.md` (rows + digest table, every row "constructed reference") and
  copies `cmp1870.json`, `startdig1870.json`, `.md` to `cpu-ref/`; `gen1870.py --all` appends TREES.md and REF.md.
  README 328 lines, sha256 72a4d42429b8..., SHA256SUMS 377 files (794e48358327...), `sha256sum -c` clean.
- Note to ltx-rt-mac: 1b438caa94edfa37 (09:37 PST, reply to 14e2619b8e43ece6, text in `note-ref-f1.txt`).
- Obligation o926 already reads "received" (task 1869 passed the three-clip table, note af3c7a064766d667): no
  receipt of mine is owed.
- Forward 2: running (pid 3966564, state R, nice 19) since 09:27 PST; forward 1's last blocks took 395 s each, so
  about 15:00 PST (14:30-15:30; conservative 17:00). The route to yyz2-d26u08 dropped twice at 09:31 PST and came
  back by 09:32.
- Next (on the probe passing, `bash tt-project/t1870/probe-ref.sh`): CPU-REF-RUN.md section 6 with `forward01.pt`
  and `FORWARDS.sha256` (`sha256sum -c` there), `cmp1870.py` again, `python3 -I tt-project/t1870/refmd1870.py`,
  `gen1870.py --all`, `sha256sum -c SHA256SUMS`, rows to ltx-rt-mac (`ROWS flash fl voice cpu ref:` forward 2,
  constructed reference), then the final `done` hand-off with the conclusion. If the render pid is gone without
  FORWARDS-DONE: read the last 20 lines of `$T/ref-flv-s42/run.log` and its first error line before naming a cause.

## 10:50 PST 12-14 (run 7462): the update of 10:27 PST (a matched forward-0 reference bound to job 259)

- Read what job 259 (task 1903's job a1; a3 = job 265) saved. Copy of its dump on blx04:
  `/home/smarton/fasth3/data/flash-fl-voice-cpu-ref/job259/{a1,a3}/` (the 27.9 MB video files stayed on
  yyz2-d30u08: `/mnt/raid/smarton/fasth3-d30u08/t1896/out/a1/dump/`). Item by item with hashes:
  `tt-project/t1870/MATCHED-REF-DUMP.md` section 1.
- Result: all of the non-voice state at forward 0 is saved bit-exactly or by a hash-equal copy in `dev-v6/`
  (request video rows 2a5edcbe = `dev-v6/start-video.npy`; cast of rows [0:2016] = 50c3ddae, the endpoint rows 32 of
  32 devices consumed; target video eb6f20a7, target audio 89be6bc6; `D-voice-fed.npy` + v6 target audio = request
  audio rows aab2366d), **except the prompt embeddings as the device consumed them** (`prompt_embeds`, recorded as
  "<Tensor>"; no array, no hash). Jobs 259 and 265 agree on every shared hash (forward bit-reproducible).
- So step 4 of the update: no matched CPU reference built, no D / R score claimed, **no device job sent by me**.
  The dump job is written in MATCHED-REF-DUMP.md section 2 (D and R, one forward each, prompt embeddings saved,
  link to job 259 by hashes; rig ledger at 6 of 6, needs 2 more forwards allowed). The coordinator queues it; by
  order 6005 (10:47 PST update) it goes behind the clip set-up fault's jobs (task 1908).
- Reply to ltx-rt-mac: note b993c775377a0e02 (10:46 PST, reply to 842fbd535c14f4ab, text `note-matched-ref.txt`).
  Notes posted: `update:` (step 2), `TIME voice matched ref:`, `update:` (order 6005).
- The v6 arm, in ltx-rt-mac's wording (its note f0237005567ad9d4): the saved driver builds the pipeline with
  warmup=False, the wrapper sets MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 and LTX_TRACED=1, and the outer driver runs
  one complete untimed seed-41 clip before the measured seed 42. So the measured clip is not wholly cold and is no
  controlled early / lazy pair. The delivered packet is not resent for this.
- The old constructed reference: forward 2 left running (pid 3966564 on yyz2-d26u08), its last forward: after it,
  no forward 3 (`cpujob1870.sh` leaves by itself with exit 75 once STOP_AFTER=2 forwards are saved; no decode).
  If the dump arrives while forward 2 still
  runs, the matched forward goes first and forward 2 is ended.
- Boxes at 10:42 PST (64 cores each): yyz2-d26u08 load 49, 354 G memory available; yyz2-c31u02 42; yyz2-c21u08 37;
  yyz2-d30u08 35 (no render there).
- Next (on the probe passing, `bash tt-project/t1870/probe-ref.sh`): the "09:40 PST" next step above, but: the
  forward-2 row goes to ltx-rt-mac as a row only (label: constructed reference, not matched to job 259's state);
  the packet is not resent; then the final `done` hand-off. The matched reference and its `ROWS voice matched ref:`
  are a follow-up that waits on the dump job.

## 14:55 PST 12-14 (run 7529)

Done in this run:
- Cell cpu-ref-f2 is done. Forward 2 of the old constructed reference took 18674 s (311.23 min); the render left by
  itself after it (no forward 3). Rows (constructed reference, NOT matched to job 259's state; seed 42; device =
  arm v6 on tree bd5ff4ccf50e; each side fed with its own forward-1 step): forward 2 input video cos 0.999996,
  rel L2 0.28 %, audio 0.999790 / 2.05 %; velocity video cos 0.984095, rel L2 17.88 %, audio 0.954260 / 29.90 %;
  after the step video 0.999822 / 1.89 %, audio 0.994581 / 10.40 %; time levels equal. Forward 1 was: velocity
  video 6.22 %, audio 26.46 %; after the step 0.28 % / 2.05 %. Packet `cpu-ref/REF.md` and README regenerated,
  SHA256SUMS (377 files) verified. The packet is not resent. Row sent to ltx-rt-mac: note de2d19753e096b29 (reply
  to e507442db34a726d), text in `note-ref-f2.txt`. Progress note `ROWS flash fl voice cpu ref:` posted.
- Box for the contract job: stays yyz2-d30u08 (same box, tree 0ef5cfaa8ead, build a29b7b89691c as job 259). The
  one progress line is posted (14:45 PST).
- Queue gate read at 14:43 PST: yyz2-d30u08's broker ran job 358 (t1917 j1), queued 359 (t1891 f4), 360 (t1916
  lxvt). Nothing is sent while a job of task 1908 or 1916 runs or waits there (gate pattern `t1908|t1916` on
  `tt-device-mcp status`, lines before RECENT).

The contract job (ltx-rt-mac's note 9309bb51d2fda920; the coordinator: "build exactly this"), state:
- `drive1870p.py` is a copy of `t1896/drive1896.py` with names changed (T1896 -> T1870P, 1896 -> 1870p). The
  contract edits (below) are NOT applied yet at this commit.
- Design (each a mandatory read: a failure raises before the ledger line, so no forward runs):
  1. CAP 2; arms exactly D,R; MINIMAX_H3_PROMPT_REUSE must be unset; new ledger; old `t1896/forwards.log` kept.
  2. `d.SWITCHES` = an explicit tuple of names (the wrapper's list), no walk over the environment.
  3. `_encode_request_prompt` wrapped on MiniMaxH3FlashPipeline: records the returned prompt object and the text
     token tags (clone, shape, sha) and whether the reuse key was seen, so cache reuse cannot bypass the capture.
  4. In `_denoise1870p` before the arm loop: the captured ref2va encode must be the object passed as
     `prompt_embeds`; read all 32 device copies (ttnn.get_device_tensors + to_torch): logical and padded shape,
     dtype, layout, storage type, memory config, mesh device ids beside per-device digests (bf16 bits and the
     float32 widening); save each distinct copy as float32 (`prompt-embeds.npy`), check float32 -> bf16 gives the
     original bits; save request host rows (`video-rows.npy`, `audio-rows.npy`), layout fields and digest, tags.
  5. Per arm: rows outside the voice slot must equal the request's (raise if not).
  6. In `_forward1870p` after `_before` and before `_ledger`: raise if `rec["errors"]` is non-empty (job a3 had
     none); re-read the 32 prompt copies and require the sealed digests; save every distinct per-device variant
     of timestep, rope_cos, rope_sin, adaln_indices, timestep_indices, adaln_tile_map, adaln_expanded_indices,
     adaln_step_selector, assembly_indices, video_out_indices, audio_out_indices, logical_n with the
     device -> variant map; save consumed endpoint rows; arm R must equal arm D in all non-voice inputs
     (job a3: prefix segments 0 and 1, endpoint rows, target rows in were equal; its forward-argument digests
     were NOT all equal between D and R, so first find which argument differed (likely the timestep table or
     adaln selector after D's forward) and record, not refuse, where that is a production fact);
     write `<arm>-inputs-seal.json` (fsync), then the ledger line, then the forward.
  7. Identities: sha256 of this driver, the parent driver, the base driver, the pipeline, flash pipeline,
     transformer and packing sources, and each loaded module file under the tree and the build.
  8. Self-test with stand-ins (prompt tensor, encode, layout), plus a failed mandatory read leaving the ledger empty.
- Still to write: `arm1870p.sh` (from `t1896/arm1896.sh`: job folder `$T/t1870/p`, ledger `forwards-p.log`,
  `-le 2`, arms `^D,R$`, T1870P_* names), a stage script (kit: driver, parent, drive1842.py, wrapper, in/ R.npy
  D.npy D32.npy from `/home/smarton/fasth3/data/t1896/prep/`; the box's `t1870/job.env` exists), a gated send
  (`BROKER_BOX_QUIET=1 send.sh run yyz2-d30u08 1870 <tag> 570 ...` under `ttp detach --step none --idle-ok`).
- Facts for the job: job a3 (D,R) ran 47.8 s in pytest, reads before / forward / reads after 4.25 / 3.73 / 0.64 s
  an arm; `started` is in `out/<tag>/dump/`; a3's switches list is in its meta.json.

Exact next step: apply the edits to `drive1870p.py`, self-test, write wrapper + stage + send, stage, lint, send
ONE job when the gate is clear, hand off `waiting` on `send.sh probe yyz2-d30u08 1870 <tag>`. After the job: `TIME
voice matched ref:` note, pull the dump, cross-check against job 259 (regression only, list every mismatch; a
velocity or saved hash that differs: no second job), then the matched CPU forward 0 on the CPU box with the cores
(detached, nice 19, at most 24 threads), E_D / E_R, `ROWS voice matched ref:` and the rows to ltx-rt-mac.
Also open: correct MATCHED-REF-DUMP.md section 2.3 (a hash match is a cross-check, never proof of prompt bytes).

## 15:00 PST 12-14 (run 7529, after the 4th compaction)

State: `drive1870p.py` is still the renamed copy of the parent (commit 68df2c969385); the contract edits are designed, not applied.
Nothing is staged on yyz2-d30u08, no job sent, the two-forward ledger is unused (0 of 2).

Checked on the box build (CPU only, devices hidden), so the mandatory reads use real names:
- tensor: `.shape`, `.padded_shape`, `.dtype`, `.layout`, `.storage_type()`, `.is_allocated()`, `.memory_config()`
  (its `memory_layout`, `buffer_type`, `shard_spec`); `ttnn.to_torch` of a bf16 tensor returns torch.bfloat16;
  `x.view(torch.int16)` gives the original bits; mesh: `get_device_ids()`, `get_num_devices()`.
- job a3's `meta.json`: identities have no `error`, `loaded_libraries` is a dict of 5 files, so both can be mandatory.
- tree 0ef5: `pm.prompt_reuse_key` is module level, `self._prompt_reuse` exists, the ref2va path hands the encode's
  `prompt_embeds` object to `_denoise` unchanged; the base driver `drive1842.py` enumerates no environment.
- a3: D and R had equal non-voice inputs (only the read mode of `video_1BVC` differed), so the equality checks can refuse.

Edits to apply (one patch script, asserted exact-string replacements): cap 2 and arms exactly D,R; explicit switch names;
encode wrapper on `_encode_request_prompt` (tags + object identity); prompt read from every device before `_denoise0`
(facts, 32 ids/digests, each distinct copy as float32, bit round trip required); request rows, layout arrays, sources,
libraries and identities before any forward; both arms read every device; no `<read failed>` placeholder;
`_seal` between the reads and the ledger line (R equal to D outside the voice slot, seal file + sha in the ledger line);
self-test with a break mode (prompt changed before the forward: refusal, empty ledger).

Exact next step: apply the edits, self-test (normal + break), write `arm1870p.sh` (new ledger `forwards-p.log`, cap 2,
arms `^D,R$`), a stage script and the gated send script (`t1908|t1916` before RECENT in `tt-device-mcp status`), stage,
`ttp machines change add` for the new folder, send ONE job with `BROKER_BOX_QUIET=1` through
`tt-project/harness/templates/broker-box/send.sh run yyz2-d30u08 1870 <tag> 570 ...`, hand off `waiting` on its probe.

## 15:09 PST 12-14 (run 7529, after the 5th compaction)

- `tt-project/t1870/patch1870p.py` holds every contract edit as exact-string replacements on `drive1870p.py`
  (cap 2, arms exactly D,R, named switches, `_must` / `_copies` / `_bind` / `_seal` / `_sources`, the encode
  capture, both arms read every device, no placeholder, seal sha in the ledger line, self-test with break
  modes `T1870P_SELFBREAK=1|2|3`). Not applied yet at the time of this note: run it once (it asserts each
  anchor), then the self-test.
- Still to write: `arm1870p.sh` (from `t1896/arm1896.sh`; new ledger `forwards-p.log`, `-le 2`, arms `^D,R$`,
  `T1870P_*` names incl. `T1870P_TREE_PARENT` and `T1870P_OLD_LEDGER`, parent driver staged beside the driver),
  the stage script, the gated send script (`t1908|t1916` before RECENT in `tt-device-mcp status`).
- Exact next step: `python tt-project/t1870/patch1870p.py`; self-test; wrapper; stage; `ttp machines change add`;
  send ONE job (`BROKER_BOX_QUIET=1`, `send.sh run yyz2-d30u08 1870 <tag> 570`); hand off `waiting` on its probe.

## 15:22 PST 12-14 (run 7529, after the 6th compaction)

Done in this segment (step B, the bound D and R pair job for ltx-rt-mac's contract, note 9309bb51d2fda920):
- `patch1870p.py` was applied ONCE to `drive1870p.py` (1322 lines now; never run the patch again: its anchors are
  gone; the unpatched driver is commit 68df2c969385).
- `arm1870p.sh` (the wrapper: new ledger `p/forwards-p.log`, cap 2, arms exactly `D,R`, the old ledger
  `t1896/forwards.log` named and never opened; the quiet gate before the forward and the end mark after it),
  `stage1870p.sh` (the kit: driver, wrapper, `drive1896.py`, `drive1842.py`, `in/{R,D,D32}.npy`, `DEV.sha256`),
  `send-p1.sh` (the ONE send: waits up to 90 min while a job of task 1908 or 1916 runs or waits in the broker,
  refuses when p1 was sent before, then `BROKER_BOX_QUIET=1 send.sh run yyz2-d30u08 1870 p1 570`).
- Staged on yyz2-d30u08: `/mnt/raid/smarton/fasth3-d30u08/t1870/p/` (`STAGED 3be8e54924189aa5`), change ledger
  entry #10680 (expires 2026-12-28). A later edit of the driver or the wrapper needs `bash stage1870p.sh` again.
- On the box, devices hidden: `arm1870p.sh x collect` 1 test collected, rc 0; `x selftest` complete, ledger 2,
  errors none, 2 seals, rc 0; `x selfbreak1` (prompt changed before the forward: refused, ledger 0), `selfbreak2`
  (a mandatory read fails: refused, ledger 0), `selfbreak3` (arm R's shared inputs differ: refused, ledger 1): rc 0
  each. The real ledger is unused (0 of 2); tag p1 is unused.
- Queue at 15:20 PST: task 1916 runs job 363 and has 364 and 365 waiting; task 1891 has 366 and 367 waiting.
  Host load there 29 while 1916's job ran (the quiet gate waits at most 150 s for a load under 8, then the row
  says clean: no).

Exact next step:
1. `ttp detach --step none t1870-p1 --idle-ok "waits on the yyz2-d30u08 broker" -- bash tt-project/t1870/send-p1.sh`;
   hand off `waiting` on `ttp detach --check <run dir>/t1870-p1.rc`, wake tier standard.
2. On the wake: the detach log's last lines (`RC <code> SECONDS <s>`, the `QUIET` row), then on the box
   `p/out/p1/` (`run-*.log`, `dump/meta.json`, `dump/SHA256SUMS`, `forwards-p.log`). rc 75 with "nothing sent":
   launch the same detach again (nothing was opened). A refusal before the forward (ledger 0 of 2): read the first
   error lines and the last 20 lines; no automatic second job.
3. `TIME voice matched ref:` note (seconds, AICLK, 1-minute host load, the QUIET row); pull the dump with
   `ttp copy -- rsync` to `/home/smarton/fasth3/data/flash-fl-voice-cpu-ref/job-dump/`; cross-check against job 259
   (regression only, never proof of the old prompt bytes; list each mismatch; a velocity or saved hash that
   differs: no second job, write what differs and each set-up).
4. One matched CPU forward 0 (authors' code, fp32, this episode's shared inputs, production-cast R rows widened),
   `ttp detach` on the CPU box with the cores (not blx04, not yyz2-d30u08), nice 19, at most 24 threads;
   E_D / E_R rows; `ROWS voice matched ref:` note; rows to ltx-rt-mac (`ttp note --reply e507442db34a726d`).
5. Correct MATCHED-REF-DUMP.md section 2.3 (a hash match is a cross-check, never proof of the historical bytes).

## 15:33 PST 12-14 (run 7529, after the 8th compaction: hand-off `waiting`)

State:
- Kit on yyz2-d30u08 is `STAGED bb219f4866548a74` (not 3be8e54924189aa5: the driver's `_sources` was hardened after
  that, commit ffd897bcee65, then restaged; self-test, selfbreak 1-3 and collect pass on it).
- The one contract job is launched detached: `ttp detach --step none t1870-p1 --idle-ok "waits on the yyz2-d30u08
  broker" -- bash tt-project/t1870/send-p1.sh`, started about 15:28 PST, pid 2244529, log
  `tt-project/state/runs/7529/t1870-p1.log` (empty until the gate opens or gives up), rc file
  `tt-project/state/runs/7529/t1870-p1.rc`. Its gate waits up to 90 min (to about 16:58 PST) while a job of task 1908
  or 1916 runs or waits in the broker's queue. At 15:32 PST: job 366 (task 1891) running, queued 367 (1891), 368
  (1918), 369 / 374 / 375 (task 1916), 370-372 (another owner's). Host load on the box 16. No `rc/p1`, no
  `p/forwards-p.log` on the box: nothing sent yet.
- A read-only review of the real-device path of `drive1870p.py` (subagent, tree 0ef5cfaa8ead) found no blocker.
- `MATCHED-REF-DUMP.md` corrected (commit 857664137f55): a hash equal to job 259's is a regression cross-check, never
  proof; only the new bound pair is scored.
- The constructed CPU reference is rendered by `tt-project/t1870/ref1870.py` (not `gen1870.py`, which writes the
  packet's README). Its hooks: `before_forward` (line 758, keeps `start-rows.pt`), `after_forward` (780, writes
  `forward<NN>.pt` with x, xa, timestep, r, v, va), `forward_or_replay` (813). The matched forward 0 is NOT written yet.

Exact next step (the wake):
1. `tail -n 30 tt-project/state/runs/7529/t1870-p1.log` and the rc file.
   - rc 75 and "nothing sent": the gate gave up (1916 still in the queue). Launch the same detach again (a new name
     in the new run folder), hand off `waiting` on its check.
   - The job ran: `RC <code> SECONDS <s>` and the `QUIET` row are in the log; on the box read
     `/mnt/raid/smarton/fasth3-d30u08/t1870/p/out/p1/` (`run-*.log`, `dump/meta.json`, `dump/SHA256SUMS`) and
     `p/forwards-p.log` (2 lines expected). A refusal before the forward (ledger 0 of 2): quote the first error line
     and the last 20 lines; NO automatic second job.
2. `ttp note "TIME voice matched ref: ..."` (seconds, AICLK, 1-minute host load, the QUIET row's clean flag).
3. Pull the dump (`ttp copy -- rsync`) to `/home/smarton/fasth3/data/flash-fl-voice-cpu-ref/job-dump/`; cross-check
   against job 259's hashes (list in the section of 15:22 PST; regression only; list each mismatch; a velocity or
   saved hash that differs: no second job, write what differs and the set-up of each).
4. One matched CPU forward 0: a variant of `ref1870.py` fed from the dump (`prompt-embeds-v0.npy`,
   `text-token-tags.npy`, request rows, endpoint rows as consumed, `D-/R-in-v.npy`, `-in-a.npy`, the R voice rows
   widened to fp32, t and r, the index arrays; no text / endpoint re-encoding, no noise redraw), on the CPU box with
   the cores (read load / memory / disk of yyz2-d26u08, yyz2-c31u02, yyz2-c21u08; never blx04, no new render on
   yyz2-d30u08), nice 19, at most 24 threads, `ttp detach --remote`; about 4 to 5.5 h: hand off `waiting` on its check.
5. E_D = RMS(v_D - A), E_R = RMS(v_R - A) in float64; the two inequalities of the contract; `ROWS voice matched ref:`
   note and the same to ltx-rt-mac (`ttp note --reply e507442db34a726d`, at most 1000 characters, the box, tree
   commit, device set, AICLK, `[Authored by AI]`).

## 16:55 PST 12-14 (run 7556, after the 3rd compaction)

Done in this run (steps 2 and 3 of the list above):
- Job 383 on yyz2-d30u08 (through its broker): ran 16:31:44-16:33:25 PST 12-14, 102 s, rc 0, AICLK 800 MHz on 32
  chips at start and end, host load 6.78 -> 4.89, QUIET clean: yes. TIME note posted (twice by mistake; not again).
  Box hours booked.
- Dump pulled to `/home/smarton/fasth3/data/flash-fl-voice-cpu-ref/job-dump/p1/dump/` (71 of 71 sha256 OK;
  `meta.json` `complete: true`; tree 0ef5cfaa8ead29bf1e51078c78cf12f53c338ca8, build `build-a29b7b89691c`).
  The flag `"loaded modules at the end equal the bound sources": false`: 0 of 56 identity fields differ and all 206
  bound source files re-hash equal on the box, so no bound file changed; the whole-dictionary comparison most likely
  flipped because modules were imported after the bind (not proven which).
- Cross-check against job 259 (`xcheck1870p.py`, result `job-dump/p1/xcheck-259.json`): no mismatch among the shared
  items (6 arrays and 8 index files bit-equal; 8 velocity hashes, 8 prefix hashes, both request hashes). Job 259's
  sham / Z-only hashes have no partner (none run: cap 2). Regression cross-check only, never proof of job 259's
  prompt bytes.
- Relations of the dump, verified on blx04 (fp32 files):
  `D-in-v == R-in-v == bf16(request-video-rows[2016:])`, `D-in-a == R-in-a == bf16(request-audio-rows[510:])`,
  `cond-video-short[:2016] == bf16(request-video-rows[:2016])` (rest zero), `{D,R}-voice-consumed == bf16(voice-fed)`,
  `D-voice-fed == request-audio-rows[:510]`; R-voice-fed against the request's head: rel RMS 0.02834, cos 0.999608.
  Old CPU forward (`ref-flv-s42/forward00.pt`): `x` head (endpoint rows) against the request: rel RMS 0.01305
  (CPU picture encode against the device's), tail equal (same noise); `xa` tail equal; R-voice-consumed against old
  `xa` head: rel RMS 0.001656 (the bf16 cast).
- Row order of the authors' forward: `hidden_states` [1, 74592, 96] = endpoint rows (2016) then target video rows
  (72576); `audio_hidden_states` [1, 1320, 32] = voice rows (510) then target audio rows (810). Time levels of the
  dump (`meta.arms.<arm>.levels[0]`) equal the pipeline's own `timestep` / `r` to float32.

Design of the matched forward 0 (step 4; being written now):
- `ref1870.py --match-dump DIR --match-arm R`: at the first call of the transformer the kwargs are replaced by the
  dump's state (`hidden_states` = cat(cond-video-short[:2016], R-in-v), `audio_hidden_states` =
  cat(R-voice-consumed, R-in-a), `encoder_hidden_states` = prompt-embeds-v0[:, :2293], the five layout arrays, the
  device's time levels), with guards (cos against the pipeline's own tensors; the bf16 relations) and
  `matched-start.json` before the forward; then one forward, `matched-forward00.pt` + `matched.json`, exit. No
  forward 2-6, no decode.
- Job script mode `MATCH=R` (`OUT=$T/ref-match-R-s42`, dump staged to `$T/dump-p1`).
- Box read at 17:00 PST: yyz2-d26u08 load 61, 301 GB available, tasks 1841 (CPUs 8-31) and 1917 (0,3-7 + siblings)
  render there, another project's pytest on 0-63; free thread ids 40-63 (siblings of task 1841's cores). It alone has
  the rig. yyz2-c31u02: tasks 1895 / 1917 hold the cores, "nothing new there before Quad's free note".
  yyz2-c21u08: no room. Pick: yyz2-d26u08 CPUs 40-63, 24 threads, nice 19 (shares physical cores with task 1841's
  render; say so in the note).

Next, in order: write the option and the job mode; stage; start detached; confirm the guards passed; note with box
and CPUs; obligation progress; commit; hand off `waiting` on the detach check. After the forward: step 5.

## 17:00 PST 12-14 (run 7556, after the 4th compaction): the matched-forward option is written and stub-tested

- `ref1870.py --match-dump DIR --match-arm R|D`: `matched_forward(kwargs)` replaces forward 1's inputs with the device
  job's saved state (endpoint rows + arm's target video rows, arm's consumed voice rows + target audio rows, the first
  2293 rows of `prompt-embeds-v0.npy`, the dump's layout arrays and time levels), guards them against the loop's own
  (stops with `matched-abort.json`, exit 3), writes `matched-start.json`, runs ONE forward, saves `matched-forward00.pt`,
  scores device D and R velocities against it (`matched.json`), exits 0. No forward 2-6, no decode.
- `cpujob1870.sh`: `MATCH=R` (or D) mode: needs `$T/dump-p1/meta.json` and `$T/dump-p1/SHA256SUMS.staged`
  (`sha256sum -c`), output folder `$T/ref-match-$MATCH-s42`, `STOP_AFTER=1`.
- Stub test on blx04 (fake forward, old CPU rows as the loop's own): guards pass, 13 kwargs, files written, exit 0; a
  flipped `hidden_states` is stopped (exit 3). 19 of 19 files hash as the dump's SHA256SUMS.
- Box: yyz2-d26u08, CPUs 40-63 (siblings of task 1841's 8-31), 24 threads, nice 19. Expected 4-6 h for the forward.
- Next: stage the 20 dump files + SHA256SUMS + SHA256SUMS.staged to `/home/smarton/fasth3-t1870/dump-p1/` and the two
  scripts to `bin/`; `ttp machines change add`; start
  `ttp detach --remote yyz2-d26u08 --dir /home/smarton/fasth3-t1870/detach match1870 -- env MATCH=R CPUS=40-63 THREADS=24 bash /home/smarton/fasth3-t1870/bin/cpujob1870.sh`;
  note with box and CPUs; obligation progress; hand off `waiting` on the detach check. After the forward: pull
  `ref-match-R-s42/matched*.json` + `matched-forward00.pt`, re-verify the scores, ROWS note, rows to ltx-rt-mac
  (`ttp note --reply e507442db34a726d`), `ttp obligation receipt o926`.

## 17:15 PST 12-14 (run 7556, after the 5th compaction): the matched forward runs on yyz2-d26u08; hand-off `waiting`

Done since the last section:
- Staged with `stagematch1870.sh` (rc 0, "STAGED ok: 21 files, 194 MB", hashes checked on the box): the 19 arrays of job 383's
  dump + `meta.json` + `SHA256SUMS` in `yyz2-d26u08:/home/smarton/fasth3-t1870/dump-p1/`, the three scripts in `bin/`.
  Change ledger entry #10697 (4 d; undo `ssh yyz2-d26u08 rm -rf /home/smarton/fasth3-t1870/dump-p1 /home/smarton/fasth3-t1870/ref-match-R-s42`).
- Box choice: yyz2-d26u08 (message 5737: new CPU renders there). At the start: load 40-54 on 64 CPUs, 329 GB memory free,
  365 GB disk free; task 1841's render on CPUs 8-31, task 1917's on 0,3-7,32,35-39; mine on 40-63 (SMT siblings of 8-31).
- Started 17:07:45 PST 12-14: `ttp detach --remote yyz2-d26u08 --dir /home/smarton/fasth3-t1870/detach match1870 -- env MATCH=R
  CPUS=40-63 THREADS=24 bash /home/smarton/fasth3-t1870/bin/cpujob1870.sh`; detach driver pid 2991722, render pid 2991730
  (nice 19, 24 threads); log `detach/match1870.log`, rc `detach/match1870.rc`; output `ref-match-R-s42/`.
- Guards passed 17:09:08 PST (`ref-match-R-s42/matched-start.json`): every dump file hashes as `meta.json` and `SHA256SUMS` say.
  Fed rows (arm R's saved device state) against this rig's own CPU encodes: endpoint rows rel 0.01305 cos 0.999941; target
  video rel 0.00166 cos 0.999999; voice rows rel 0.00166 cos 0.999999; target audio rel 0.00168 cos 0.999999; prompt rows rel
  0.47319 cos 0.905872. Token tags and text indices equal the loop's. Fed prompt rows sha256 (float32) cb8de4f89e8e57c1...
- 17:13 PST: render alive (346 s, RSS 72 GB), no block line yet. Expected 4-6 h (old forwards 18674 s and 22398 s on 16 threads).

Prompt rows, device against this rig's CPU text state (`promptrows1870.py`, 2 threads nice 19 on CPUs 40-63, about 20 s;
result `/home/smarton/fasth3/data/flash-fl-voice-cpu-ref/prompt-rows/prompt-rows-p1.json`, sha256 774d85d7eccd995b...;
inputs `seed/text-state.pt` key `prompt_embeds` and the first 2293 rows of `prompt-embeds-v0.npy`, file sha256 c720e934acef...):
- One row carries it: row 63 (tag 0) holds 97.6 % of the squared difference. The CPU row has norm 201, the difference has
  norm 17,222 (rel 85.7, cos 0.736): the device row is about as large as the rig's own large rows (row 0: 16,757; rows 67, 69
  and 87: 14,894-20,177, which agree with the device at cos 0.99998-0.999996 and rel 0.024-0.053).
- Without row 63 the rel is about 0.073. By tag: tag 1 (273 rows) rel 0.0160 cos 0.99993; tag 0 (2020 rows, rows 11-2036)
  rel 0.537 with row 63, per-row cos median 0.99835, 499 rows under 0.99, 136 rows under 0.9 (spread over rows 63-2022,
  lowest 0.515 at row 1122). Rows 2048-2292: rel 0.029.
- Cause not read (a large-norm row the device has and the rig has not; which token row 63 is, is not read). The matched forward
  is fed the device's rows, so it is matched; the OLD unmatched reference ran on the rig's rows, so part of its old
  difference (6.2 % video, 26.5 % audio at forward 1) can be this. Not a new campaign: named as a follow-up only.

Exact next step (a later wake, once `retry_when` passes):
1. `bash tt-project/t1870/pullmatch1870.sh` (pulls `matched*.json`, `run.log`, `progress.jsonl`, `node`, `matched-forward00.pt`
   into `/home/smarton/fasth3/data/flash-fl-voice-cpu-ref/match-R/`, checks hashes against the box, recomputes the rows with
   `vermatch1870.py` into `rows-local.txt` / `rows-local.json`; exit 3 = the job aborted at a guard, 75 = box or copy not ready).
2. Read E_D and E_R (target audio and target video: rms, relative rms, cos) and `1 - E_R / E_D`. Judge by ltx-rt-mac's rule:
   an encoder repair is selected only for a reduction of at least 50 % of the matched target-audio velocity error, above the
   sham floor of the old record; the D-Q / Q-R gate stays as it is; old mismatches are reported, nothing is put into the old record.
   Every row is labelled constructed reference, never authors' run.
3. `ttp note "ROWS voice matched ref: ..."`; rows to ltx-rt-mac with `ttp note --reply e507442db34a726d` (at most 1000
   characters; box yyz2-d30u08 job 383, tree 0ef5cfaa8ead, 32 devices, AICLK 800 MHz; CPU forward on yyz2-d26u08; the prompt-row
   finding in one line; ends `[Authored by AI]`); `ttp obligation receipt o926 "<evidence>"`.
4. Remove `dump-p1/` and `ref-match-R-s42/` on the box once the forward file is local and verified, then
   `ttp machines change close 10697`.
retry_when: `/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp detach --check --host yyz2-d26u08 --mirror
/home/smarton/fasth3/tt-metal/tt-project/state/runs/7556 /home/smarton/fasth3-t1870/detach/match1870`

## 17:42 PST 12-14 (run 7568, after the 1st compaction): Quad's kill test on yyz2-d26u08 from 17:45 PST

Why this run: the coordinator's update of 17:25 PST. Quad's kill repro on yyz2-d26u08 starts 17:45 PST and may take the
host down; the matched forward (match1870, render pid 2991730, CPUs 40-63) runs there and saves nothing inside the forward.

Done in this run:
- The run's saved start files (10 files: `matched-start.json`, `layout.json`, `start-rows.pt`, `noise-*.pt`, `text-state.*`,
  `progress.jsonl`, `run.log`, `node`) are in `/home/smarton/fasth3/data/flash-fl-voice-cpu-ref/match-R/`; sha256 equal the
  box (`box-saved.sha256`, 17:39 PST). Script: `tt-project/t1870/savematch1870.sh` (a rerun is safe). Its inputs (the job
  dump, seed, pictures, voice) all came from blx04; nothing exists only on that box except the forward's own output.
- /tmp: 14 files of earlier runs moved to `/home/smarton/fasth3/data/flash-fl-voice-cpu-ref/scratch-from-tmp/`; nothing of
  this task is left in /tmp.
- Change ledger #10703 on blx04 for `/home/smarton/fasth3/data/flash-fl-voice-cpu-ref` (undo removes only that folder; ends
  2026-12-28). #10697 (yyz2-d26u08: `dump-p1/`, `ref-match-R-s42/`) stays open until the forward file is local.
- `tt-project/t1870/probe1870.sh`: the wait probe. Exit 0 when `detach/match1870.rc` exists, when pid 2991730 no longer runs
  ref1870.py, or when the box has not answered for 20 min; exit 1 while it runs.
- Notes sent 17:37 PST: `update:` and `ROWS voice matched ref, times:` (block 4 of 50 at 1307 s, about 327 s a block, end
  about 21:45 PST, conservative 23:15 PST).

If the probe says ended: steps 1-4 of the 17:15 PST section (`bash tt-project/t1870/pullmatch1870.sh` first).

If the probe says gone or no answer (the host restarted): start the forward again from block 0 on another box and send a
new `ROWS voice matched ref, times:` note at once. What each box has (read 17:36-17:40 PST):
- yyz2-c31u02: load 34 of 64, 375 GB free memory, /mnt/raid 248 GB free. All 32 cores carry a FastH3 render (CPUs 0, 3-32,
  35); thread ids 33-34 and 36-63 are the second threads of busy cores. No reference-twin weights there (26 GB; they cannot
  be copied at 250 KiB/s). Task 1895's environment `/mnt/raid/smarton/fasth3-t1895` (venv, model, src-flash) is there.
- yyz2-c21u08: load 50 of 64; CPUs 0, 3-31 and 40-63 busy (tasks 1895, 1917). `/mnt/raid/smarton/fasth3-t1841` has venv,
  model link, src-flash, seed; its `q/flash` is EMPTY (weights removed), only `wchk/ref2va_bf16` (check sums). 52 GB free.
- yyz2-d30u08: load 37 of 64, /mnt/raid 18 T free. Has the weights the device job itself read:
  `/mnt/raid/smarton/fasth3-t1793/flash/ref2va_bf16` (check against `/mnt/raid/smarton/fasth3-d30u08/t1870/sums/ref2va_bf16.check`).
  So d30u08 is the one box where a restart needs no 26 GB fetch; timing jobs there pause FastH3's CPU runs.
- `cpujob1870.sh` refuses any `$T` but `/home/smarton/fasth3-t1870` and takes `E1841=<environment folder>`, `MATCH=R`,
  `CPUS`, `THREADS` (at most 24). A restart stages bin/, `dump-p1/` (from `job-dump/p1/dump` here, with
  `SHA256SUMS.staged`), seed/ and in/ as `stagematch1870.sh` does, plus a ledger entry with an end date.

### 17:42 PST: the restart box, if one is needed, is yyz2-d30u08 (read 17:44 PST)

- It holds everything but our small files: task 1841's whole environment `/mnt/raid/smarton/fasth3-t1841` (venv, model,
  src-flash, seed, weights, `setup.ok`; no `lane/`, no `q/`, check for `weights.ok`), the weights the device job read
  (`/mnt/raid/smarton/fasth3-t1793/flash/ref2va_bf16`, list `/mnt/raid/smarton/fasth3-d30u08/t1870/sums/ref2va_bf16.check`)
  and the job's own dump under `/mnt/raid/smarton/fasth3-d30u08/t1870/p` (check it against `job-dump/p1/dump/SHA256SUMS`
  here; then no dump copy is needed).
- CPUs there at 17:44 PST: two task 1895 renders on 4-17 and 18-31 (about 6 CPUs' worth each); 1-2 carry weka. Free thread
  ids: 0, 3, 32-63 (36-63 are the second threads of 4-31). A FastH3 CPU run there is paused by timing jobs.
- `cpujob1870.sh` needs two changes for it: the model and weight folders as variables (it reads `$E/lane/models/minimax-h3`
  and `$E/q/flash`, which d30u08 does not have) and the `weights.ok` test; `stagematch1870.sh` needs `BOX` as a variable
  and the whole `$T` (MANIFEST.sha256, in/, seed/, bin/) as the first staging on yyz2-d26u08 had it. New folder
  `/home/smarton/fasth3-t1870` there: a ledger entry with an end date.

### 17:44 PST: rows note to ltx-rt-mac sent (id 1939035e6b6e0ed6, a reply to e507442db34a726d)

Guard rows and the prompt-row figures as rows, no verdict, 897 characters. The end note (step 3 of the 17:15 PST section)
then needs only E_D, E_R and `1 - E_R / E_D`, not these again. Hand-off of run 7568: `waiting`, `retry_when`
`bash tt-project/t1870/probe1870.sh` (0: ended, gone or no answer for 20 min), `next_step` `bash tt-project/t1870/pullmatch1870.sh`.
- Before a CPU run on yyz2-d30u08: read the lane's `README` and `t1870/quiet.sh` there for how timing jobs pause FastH3's
  CPU runs, and keep to it (the weight hash of the set-up step is CPU work too).
- Hand-off wording: the daemon marks a claim like "nothing outside X was touched" as false when the run wrote elsewhere
  (run 7556). List the paths written outside the task folder instead, in each hand-off.

## 21:37 PST 12-14 (run 7601): the matched forward ended; rows read, sent, packet file added, box cleaned

The task is finished: nothing of it runs anywhere. Hand-off of run 7601: `done`.

- `pullmatch1870.sh` rc 0: `/home/smarton/fasth3/data/flash-fl-voice-cpu-ref/match-R/` holds `matched-forward00.pt`
  (57.6 MB, sha256 41ff64b786b2... equal on the box), `matched.json`, `rows-local.txt` / `.json` (recomputed here from the
  pulled forward: equal to the job's own rows within 8.6e-13, saved forward hashes as the job recorded), `run.log`.
  The forward: 15463 s (257.72 min), 24 threads, CPUs 40-63 of yyz2-d26u08, 17:07:45-21:26 PST, VmHWM 76.6 GB.
- Rows (constructed reference, never authors' run; reference fed arm R's voice rows and the device's prompt, endpoint,
  noise rows, layout, time levels of device job 383):
  target audio velocity, rms(device - ref) / rms(ref): D 0.1731 (cos 0.98498), R 0.1605 (cos 0.98710),
  1 - E_R / E_D = 0.0725; target video: D 0.0612 (cos 0.99816), R 0.0665 (cos 0.99781), -0.0865.
  D against R on the device: audio rel 0.1401, video 0.0391. Sham = D's own bytes (floor about zero).
- Reading by ltx-rt-mac's rule (>= 50 % reduction of the matched target-audio error, above the sham floor): 7.25 % is
  far under it, so the encoder repair is not selected on this row. The D-Q / Q-R gate is not touched.
  Beside the old unmatched rows (D: audio 26.46 %, video 6.22 %): audio is 17.31 % here, video stays (6.12 %). The
  drop is not assigned to one cause: the old device side was arm v6 on tree bd5ff4ccf50e (voice rows 6.91 % from the
  rig's, before 0ef5cfaa8ead) and the old reference ran on the rig's own prompt, picture and voice rows. 16-17 % audio and 6-7 % video remain between the device forward and the fp32 CPU forward from the
  same state; cause not read (not this task's part; ltx-rt-mac owns the diagnosis).
- Sent: rows to ltx-rt-mac as note 933ca807211ae355 (reply to e507442db34a726d, text `note-matched-rows.txt`, 881
  characters); the clock reply as note aafa99dcd61663eb (reply to 584063c11dbf8b5f, text `note-clock-383.txt`, 869
  characters): job 383's saved log shows reads only, `aiclk (count value) 32 800` at start (16:31:44 PST) and end
  (16:33:24 PST), quiet row `aiclk=800-800MHz/x32 aiclk_end=800-800MHz/x32`, broker record `pre-job: none`; wrapper
  `arm1870p.sh` under the kit's `job.sh` and `quiet.sh`, env file `job.env`; both scripts only `cat`
  `/sys/class/tenstorrent/*/tt_aiclk`. Broker log sha256 917d0608e8be9b3b... Progress note `ROWS voice matched ref`
  posted. Obligation o926 already reads `received`; one progress line filed (about 21:36 PST; its text says 21:40).
- Packet: `cpu-ref/MATCHED-REF.md` (rows, what was fed, reading) and `cpu-ref/matched-R/{matched.json,
  matched-start.json, rows-local.json, rows-local.txt}`; `gen1870.py` appends MATCHED-REF.md to the README (381 lines);
  `gen1870.py --all` at 21:35 PST, SHA256SUMS 382 files, `sha256sum -c` all OK. The packet is not resent.
- yyz2-d26u08: `/home/smarton/fasth3-t1870/dump-p1` and `ref-match-R-s42` removed at about 21:36 PST after the forward's hash
  read equal on both ends (no process of ours there: 0 `ref1870.py`); ledger 10697 closed. The folder
  `/home/smarton/fasth3-t1870` itself stays under ledger 10312 (ends 2026-12-21).
- Paths written outside the task folder in this run: `/home/smarton/fasth3/data/flash-fl-voice-cpu-ref/match-R/`
  (the pulled forward and its records), `/home/smarton/fasth3/data/flash-fl-voice-packet/` (cpu-ref/MATCHED-REF.md,
  cpu-ref/matched-R/ 4 files, README.md, index/, SHA256SUMS rewritten). Nothing in /tmp.
- Box seconds: job 383 was booked twice on 12-14 (16:33:36 PST by the send kit, 16:42:48 PST by hand in an earlier
  run); a line of -102 s (21:37 PST) takes the second booking back.
