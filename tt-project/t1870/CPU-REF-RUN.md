# Task 1870: the constructed CPU reference, what was launched (run 7312, helper C)

Written 2026-12-14, times PST. This is a **constructed reference** (official ref2va pipeline + the authors' Flash
transformer, position ids of the two pictures rewritten as our port places anchored pictures), never "the authors'
run". How it is constructed: `CPU-REF-PLAN.md` sections 1 and 2.

`D=/home/smarton/fasth3/data/flash-fl-voice-cpu-ref` (project host), `T=/home/smarton/fasth3-t1870` (yyz2-d26u08).

## 1. What runs

- Launched 03:06:44 PST from the project root:
  `tt-project/harness/bin/ttp detach --remote yyz2-d26u08 --dir /home/smarton/fasth3-t1870/detach upd1870 -- env
  CPUS=0-7,32-39 THREADS=16 WAIT_LANE=0 bash /home/smarton/fasth3-t1870/bin/upd26-1870.sh`
- Box yyz2-d26u08, CPUs 0-7,32-39 (8 cores, both threads of each: the log says CPU 0 shares its core with 0,32),
  16 threads, nice 19, float32, dense attention, forwards 1 and 2 only, no decode. Task 1841's render (pid 2620952,
  CPUs 8-31) is not touched.
- Pids on the box: detach wrapper 3966542; the render (python `ref1870.py`) 3966564 (`$T/ref-flv-s42/pid`).
  Render line of the job log: 11:06:53 UTC = 03:06:53 PST, 446 GB memory available.
- Check (no load on the box):
  `/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp detach --check --host yyz2-d26u08 --mirror
  /home/smarton/fasth3/tt-metal/tt-project/state/runs/7312 /home/smarton/fasth3-t1870/detach/upd1870`
  Heartbeat: `$T/ref-flv-s42/run.log` and `progress.jsonl` (a line every 4 blocks), log `$T/detach/upd1870.log`.
- Good end: `$T/ref-flv-s42/FORWARDS-DONE` exists and `$T/upd.rc` holds 0 (the render itself leaves with 75 after
  two saved forwards: that is the good end). A pause: `touch $T/stop` (it leaves between two forwards); the same
  launch line goes on after the last saved forward.
- Command line of the render (from `cpujob1870.sh`): `ref1870.py flash --steps 6 --out $T/ref-flv-s42 --prompt-file
  $T/in/prompt.txt --reference $T/in/voice.wav --anchor-first $T/in/first.png --anchor-last $T/in/last.png
  --reference-image-short-edge 768 --seed 42 --height 768 --width 1344 --num-frames 243 --lift-min-duration
  --hyperflow-src $T/src-flash/repo/src --model $T/model --weights $T/weights --threads 16 --noise-dir $T/noise-s42
  --transformer-dtype float32 --block-progress 4 --device-meta $T/dev/meta.json --yield-cmd "<stop file or 2 forwards>"`
  under `nice -n 19 taskset -c 0-7,32-39 env -i ...` with task 1841's venv (`/home/smarton/fasth3-t1841/venv`).

## 2. Inputs (sha256)

| What | File on the project host | sha256 |
| --- | --- | --- |
| Prompt (stripped text) | `$D/in/prompt.txt` (from `tt-project/t1870/prompt-served.txt`) | f5588a0c87f713f742cd9410839738e18497f71f04b85a602cc29cbedc48c085 |
| First picture | `/home/smarton/fasth3/data/t1543/lxr-rfl/anchor-first.png` | ddf36130f52ada1779dc04408f4f3afb0e76dda7626cdb587046048c8f528b09 |
| Last picture | `/home/smarton/fasth3/data/t1543/lxr-rfl/anchor-last.png` | 049fa3e5ff86617d4e222b9ed82dcef0bd5e95f528959837b2709008ee8ff101 |
| Voice | `/home/smarton/fasth3/data/flash-voice-authors/in/voice/voice.wav` | e5c8efda351bf96d154e3ef7dff513881b8185b7f60feb370e7ab3ff3bded888 |
| Text state (made here, 03:00 PST, 764 s) | `$D/text-s42/text-state.pt` | starts 1e30de7f389ec181c88b839b |
| Noise files | `$D/noise-s42/` condition.pt, condition2.pt, video.pt, audio.pt | start 0376575007d1a064, d59ec2ea035fad19, c73f84e64bb3bb95, eadd3481d78b738c |
| Device dump (arm v6), copy | `$D/dev-v6/` meta.json, start-video.npy, start-audio.npy | start 516909f665dda85d, 502f8e8932ba6c94, 3e3c127f74f38e03 |
| Authors' Flash code | `$T/src-flash` | commit dc67ea77de7795a570a41f98dc97e48f66a5828b |
| ltx-rt tree of the noise call | `$D/tree-bd5ff4ccf50e/` | commit bd5ff4ccf50e (the device job's tree, per its meta.json) |

The render's own log repeats the three reference hashes (voice e5c8efda351bf96d, first ddf36130f52ada17, last
049fa3e5ff86617d). Weights: task 1841's copies on the box, hashed against our lists by the set-up (rc 0).
The pictures the first plan named (fa775f75..., b7ceefb8...) were task 1792's, not the device job's; the plan and
the default of `prep1870.sh` are corrected.

The text state is new: no embedding of this prompt with these three references was on record. Made on the project
host through `tt-project/harness/bin/fasth3-cpu` (nice 19, CPUs 16-23, 8 threads), one process.

## 3. What was proved before the launch (device job arm v6: `$D/dev-v6/meta.json`)

Device dump: yyz2-d30u08 `/mnt/raid/smarton/fasth3-d30u08/t1870/out/v6/dump/`, copied to `$D/dev-v6/` (meta.json,
start-*.npy, f00-*, f01-* and f02-x.npy / f02-xa.npy, complete at 03:14).

- **Noise: equal, bit for bit.** The target rows of the device's start-video.npy (72576 x 96) and start-audio.npy
  (810 x 32) equal `noise1870.py`'s rows array against array; sha20 86f4a49fd5b0211e64e8 (video) and
  0373310fab9b8f55dd36 (audio) on both sides. The two picture noise draws: sha20 d53b5df415da332cd106 on both sides
  (noise.json against the meta's cond_anchor).
- **Layout: equal by sha256.** Position ids (float64, 78205 x 3, sha256
  9098b1070620fa1cc1f2c6ae7617a5fdb87a1901e4d0302d984b2b71433fdc0d), token tags and the video / audio / text row
  indices of the constructed layout hash as the device's meta.json records them. Order on both sides:
  text 2293 | voice 510 | first picture 1008 | last picture 1008 | target audio 810 | target video 72576 = 78,205
  rows (the device pads to 79,872). Shown by `ref1870.py --layout-only` on this host and on the box (03:06 PST,
  `$T/smoke/layout-only.json`) with the real text state and empty latents of the expected sizes; the 510 voice
  rows were taken from the device there. The real render repeats the check with its own encoded latents
  (`--device-meta`) and stops before any forward if a hash differs: see `layout.json`, field `equals_device_layout`.
- **Steps: equal.** The authors' time plan (grid 1.0, 0.825217, 0.471725, 0.147401, 0.049626, 0.015517, 0; shift 12
  video, 3 audio) gives the device's sigmas and (t, r) levels for all 6 forwards with gap 0.0 in float32.
  Forward 1: video (0.0, 0.01734405755996704), audio (0.0, 0.06594502925872803), pictures (0.999, 0.999), voice
  (1.0, 1.0). Forward 2: video (0.01734405755996704, 0.0853574275970459), audio (0.06594502925872803,
  0.27182328701019287).
- Device job facts from its meta: tree bd5ff4ccf50e, mode ref, one pass (no low-res first stage), references
  [audio, anchored-image, anchored-image], 2016 + 72576 video rows, 510 + 810 audio rows, 2293 prompt rows.

## 4. What differs or is not proved yet

- By design, as in task 1841: the device runs bf16 weights and its own text encode; the reference is float32 with
  the official text encoder's state. The device's check of its start rows against host rows shows max abs about
  0.0155 (bf16 rounding).
- The reference rows (pictures, voice) are close to the device's but not equal: see the START lines in section 8
  (pictures rel L2 1.3 %, voice rel L2 6.9 %). The render writes forward 1's whole input to
  `$T/ref-flv-s42/start-rows.pt`; `startcmp1870.py` compares it with the device's start rows. The two sides
  therefore do not get the same voice rows: part of any gap of forward 1 comes from that, not from the
  transformer. Which side's voice encode is off was not looked into.
- The reference feeds forward 2 with its own forward 1 (the authors' Euler step), the device with its own: forward 2
  compares two chains, so it carries forward 1's gap.
- Speed on these 16 threads is not measured, and the same CPUs are shared (section 8).

## 5. Expected end

Basis: task 1841 on 24 cores of this box, 88,300 tokens: 212 s a block, 50 blocks (`tt-project/t1841/NOTES.md`
lines 287-289). Here 78,205 tokens (0.78 to 0.89 of the work) on 8 cores with both threads: about 430 to 490 s a
block if the cores are not shared, 6.0 to 6.8 h a forward, two forwards in 12 to 14 h: **about 15:00 to 17:00 PST
12-14 at the earliest**. At 03:17 the render got only about 4 of its 16 CPU threads (section 8); if that share
stays, the end is several times later (a day or more). No block line had come by hand-over, so no measured figure:
take seconds per block from the first lines of `progress.jsonl`, times 50 blocks, times 2 forwards.

## 6. Afterwards: bring back and compare

On the project host, from the project root.

1. START check, as soon as `start-rows.pt` exists (29 MB; done once at 03:14, see section 8):
   `tt-project/harness/bin/ttp detach --step none --idle-ok "a file copy over the shared queue" back1870s --
   tt-project/harness/bin/ttp copy -- rsync -a --partial yyz2-d26u08:/home/smarton/fasth3-t1870/ref-flv-s42/start-rows.pt
   yyz2-d26u08:/home/smarton/fasth3-t1870/ref-flv-s42/layout.json $D/ref-flv-s42/`
   then
   `tt-project/harness/bin/fasth3-cpu /home/smarton/fasth3/data/t1124/venv-ref/bin/python -I
   tt-project/t1870/startcmp1870.py --dev $D/dev-v6 --ref $D/ref-flv-s42 --out $D/startcmp1870.json`
   (target rows must be bit-equal; picture and voice rows: cos, rel L2, max abs; forward 1 levels).
2. After the good end (plan step 6):
   `tt-project/harness/bin/ttp detach --step none --idle-ok "a file copy over the shared queue" back1870 --
   tt-project/harness/bin/ttp copy -- rsync -a --partial
   yyz2-d26u08:/home/smarton/fasth3-t1870/ref-flv-s42/forward00.pt
   yyz2-d26u08:/home/smarton/fasth3-t1870/ref-flv-s42/forward01.pt
   yyz2-d26u08:/home/smarton/fasth3-t1870/ref-flv-s42/layout.json
   yyz2-d26u08:/home/smarton/fasth3-t1870/ref-flv-s42/run.log
   yyz2-d26u08:/home/smarton/fasth3-t1870/ref-flv-s42/progress.jsonl
   yyz2-d26u08:/home/smarton/fasth3-t1870/ref-flv-s42/FORWARDS.sha256 $D/ref-flv-s42/`
   then `cd $D/ref-flv-s42 && sha256sum -c FORWARDS.sha256`.
3. Compare (plan step 7). The device dump must be on this host: it is, in `$D/dev-v6/` (copied from yyz2-d30u08
   `/mnt/raid/smarton/fasth3-d30u08/t1870/out/v6/dump/`: meta.json, start-*.npy, f00-*, f01-*, and f02-x.npy /
   f02-xa.npy for the "state after forward 2" line):
   `tt-project/harness/bin/fasth3-cpu /home/smarton/fasth3/data/t1124/venv-ref/bin/python -I
   tt-project/t1870/cmp1870.py --dev /home/smarton/fasth3/data/flash-fl-voice-cpu-ref/dev-v6 --ref $D/ref-flv-s42
   --out $D/cmp1870.json`
   Label every row "constructed reference".

## 7. Kit changes made in this run

- `prep1870.sh`, `CPU-REF-PLAN.md`: the pictures are the device job's (the defaults were task 1792's).
- `ref1870.py`: the layout block now runs before the model load; `--layout-only` (layout and time plan without
  the transformer or the VAEs, a few seconds), `--device-meta` (hash check against the device's meta.json, stop on
  a difference), tensor hashes in `layout.json`, forward 1's input saved as `start-rows.pt`.
- `startcmp1870.py` (new): the START compare above.
- `stage1870.sh`: `PRE=1` stages before the text state exists; stages the device's meta.json as `dev/meta.json`.
- `cpujob1870.sh`: passes `--device-meta` when `dev/meta.json` is staged.
- `text1870.sh`, `guard1870.sh`, `upd26-1870.sh`, `noise1870.py`, `cmp1870.py`: read, unchanged. No crash was
  found in the kit: prep, text, stage, set-up, `--dry` and the launch ran at the first try.

## 8. State at hand-over (03:18 PST)

- Running. From `run.log`: components loaded in 25 s; the VAE encodes of the two pictures and the voice took until
  +402 s; forward 1 began 11:13:42 UTC = 03:13:42 PST. RSS 73.7 GB at 03:17. No block line yet.
- Layout in the real run, with the encoded latents (510 voice rows, 1008 + 1008 picture rows): "layout against
  the device's meta.json ... ALL EQUAL", position ids sha256 9098b107...fdc0d on both sides.
- Noise in the real run: the four files took the place of the pipeline's own draws and were equal to them
  (condition a447b82385f26b6c, condition2 885cce5d1cb0665c, video 28d3fbc08b1b72c6, audio 0373310fab9b8f55).
- START compare (`$D/startcmp1870.json`, from `$D/ref-flv-s42/start-rows.pt`, sha256 starts e499500eaaf96f70,
  against `$D/dev-v6/start-*.npy`), rc 0:

  | Rows | Count | Bit-equal | cos | rel L2 | max abs |
  | --- | --- | --- | --- | --- | --- |
  | Video target (start noise) | 72576 | yes | 1.000000 | 0 | 0 |
  | Audio target (start noise) | 810 | yes | 1.000000 | 0 | 0 |
  | First picture | 1008 | no | 0.999938 | 0.013219 | 0.580179 |
  | Last picture | 1008 | no | 0.999948 | 0.012671 | 0.563537 |
  | Voice | 510 | no | 0.997609 | 0.069123 | 0.927712 |

  Forward 1 (timestep, r) pairs: equal on both sides (video 0.0 / 0.01734405755996704, audio 0.0 /
  0.06594502925872803, pictures 0.999 / 0.999, voice 1.0 / 1.0).
- Sharing of CPUs 0-7,32-39 at 03:17 (1-min load of the box 79): the render got about 3.9 CPU threads of 16.
  Also pinned on exactly these CPUs, all nice 19: pid 3577752 `dsplit1870.py` (the other helper's VAE decode,
  about 860 % CPU) and pid 3856855 `blk1876.py r3` of task 1876 (started 03:02:41 PST, about 130 % CPU). Two root
  `wekanode` processes hold CPUs 1 and 2 at 100 %. The job's lane check at 03:06:53 found no other render pinned
  on these CPUs; at 03:17 the same rule does name pid 3856855, so its pin was set after that or the check missed
  it (not found out). None of these was touched. Whether two FastH3 renders should share these CPUs is for the
  coordinator: `touch /home/smarton/fasth3-t1870/stop` only stops this render between two forwards.

## 9. 05:06 PST 12-14: the render's CPU list changed (run 7361)

- Measured before: forward 1 at block 4 of 50 after 4342 s (04:26 PST): 1085 s a block, about 15 h a forward.
- Cause: CPUs 1 and 2 of its list 0-7,32-39 are filled by root `wekanode` processes at nice 0 (100 % each; their
  hyperthreads 33 and 34 idle). The render at nice 19 got almost nothing there and its other threads waited.
- Change (our own pid only): `taskset -a -cp 0,3-7,32,35-39,40-55 3966564`. CPUs 40-55 were our own decode job's
  (dsplit, ended). Task 1841's render (CPUs 8-31) and task 1876's job (56-63) are not touched. Undo:
  `taskset -a -cp 0-7,32-39 3966564`. Change ledger #10386.
- After: 1390 % CPU over 20 s at 05:10 PST (601 % on average before). Estimate if the block time falls by the same
  factor (about 470 s a block): forward 1 at about 11:00 PST, forward 2 at about 17:30 PST 12-14. Section 5's
  15:00-17:00 PST no longer holds. Read the true rate from the next `progress.jsonl` line (block 8).
- Wait probe: `tt-project/t1870/probe-ref.sh`.
- 05:15 PST: block 8's line came at 05:12:00 PST (7097 s). Blocks 4 to 8: 2755 s, 2424 s of them before the change;
  with the old rate up to the change the 1.77 blocks after it took 331 s, about 187 s a block (rough). Range until
  block 12's line: forward 1 between about 07:30 and 10:45 PST, forward 2 between about 10:00 and 17:15 PST. The clean
  rate: `/home/smarton/fasth3/data/flash-fl-voice-cpu-ref/ref-rate.txt` (written by `rate1870.sh`).
