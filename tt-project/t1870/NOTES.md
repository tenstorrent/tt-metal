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
