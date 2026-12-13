# Task 1740: luma against the start picture on a CPU reference made with the authors' code

Run 6843, 2026-12-13 (times PST). No device job, no speed measurement, no CPU render started.

## What changed the plan

Coordinator update of 00:21 PST (message id 5154, the owner's word via the owner's agent): TT Console LightX2V is
scored with our rule lines first (another task, rows by 03:00 PST). So: step 1 (records) now, **no CPU render yet**,
hand back `waiting` at light tier on `test -e /home/smarton/fasth3/data/console-lines/DONE || exit 1`. When that file
exists: read the Console columns in the as-served table; a model whose luma line is level with or better than
Console's needs no reference render; render only for a model still worse than Console on luma.
Also from the update: ssh from the project host to yyz2-c31u02 failed at 00:18 PST.

## Cell "records": done

CPU references made with the authors' code from the hedgehog ex4 start picture, 1344x768, fp32:

| model | frames | seeds | where | twin of the same noise |
|---|---|---|---|---|
| HyperFlow 8 | 107 (4.4 s) | 44, 42, 43 | `/home/smarton/fasth3/data/t1420/post-yyz2-d30u08-s44/`, `post2-yyz2-d30u08-s42/`, `post-yyz2-d35u02-s43/` (ref-sNN.mp4, dark.txt, first.txt, FILES.txt) | `/home/smarton/fasth3/data/t1419/post/clips/{hfs,hfo,hfm,hfv}-ex4s-n107-f8-a-sNN-raw.mp4` (12-07 tree; hfs as served, hfo optimizations off) |
| Flash 6 | 107 | 44, 42, 43 | `/home/smarton/fasth3/data/t1446/post-yyz2-d30u08-s44/`, `post-yyz2-c28u02-s42/`, `post-yyz2-b20u20-s43/` | `/home/smarton/fasth3/data/t1446/twins/hfa-ex4s-n107-f6-a-sNN-raw.mp4` |
| LightX2V 4, start picture | 39 (1.6 s) | 44 | `/home/smarton/fasth3/data/t1185/cpu-lx/` (frames/, r3.mp4, record.json; blx04, 4 threads, 276.5 min) | the twin's video is gone (`/home/smarton/fasth3/data/t1194/out/lx/` holds only json, rows.npy, start.png) |
| LightX2V 4, first+last | 39 | 44 | `/home/smarton/fasth3/data/t1267/cpu1344/` | `/home/smarton/fasth3/data/t1267/post/A/{cpu,twin}.exact.mp4` (not read) |

Hardware of the references: CPUs of Beanfield hosts yyz2-d30u08, yyz2-d35u02, yyz2-c28u02, yyz2-b20u20 (HyperFlow,
Flash) and blx04 (LightX2V 39 frames). One encode for reference and twins (x264 veryfast crf 17, post1420.sh /
post1446.sh). No 10 s reference exists for any model: about 125 min a forward at 24 threads for 243 frames, so the
spec's 4 s size applies. No 107-frame LightX2V reference and no 107-frame LightX2V device clip exist. Our served
LightX2V 243-frame clips of 12-07: `/home/smarton/fasth3/data/t1419/post/clips/lxs-ex4s-n243-f4-a-sNN-raw.mp4`.

`dark.py` reads frames 0, 8, 24, 120 and fails on shorter clips; tasks 1420 and 1446 used the copy
`tt-project/t1420/dark1420.py` (frame 96 in place of 120). `tt-project/t1740/b1any.py` reads line B1 from such rows
as `tt-project/t1712/tmp/lines2dp.py` does, for whatever frames they hold:
`python_env/bin/python tt-project/t1740/b1any.py <dark.txt>...`.

## Cells "hf8-ref" and "flash-ref": B1 read from the existing references (107 frames; frames 0 / 8 / 24 / 96)

Full-range grey levels against the start picture, bar 2.0 in size. Ends = dark end / bright end of the still-pixel fit.

HyperFlow 8:

| seed | authors' code on CPU | ours as served (hfs, 12-07 tree, same noise) |
|---|---|---|
| 44 | -1.66 -2.11 -2.28 -2.10; ends to +0.82/-1.86; worst 2.28 MISSED | -2.24 -2.18 -2.35 -2.14; ends within 0.58; worst 2.35 MISSED |
| 42 | -1.54 -1.93 -1.99 -1.99; ends to +0.93/-1.98; worst 1.99 holds | -2.24 -2.37 -2.31 -2.28; worst 2.37 MISSED |
| 43 | -1.43 -1.62 -1.67 -1.58; ends to +0.93/-1.40; holds | -1.77 -1.91 -1.96 -1.82; holds |

Other arms of ours at seed 44: hfo (optimizations off) -2.36 -2.41 -2.58 -2.46; hfm -2.12 -2.06 -2.23 -2.26;
hfv -2.36 -2.41 -2.44 -2.37. Raw rows seed 44: reference mean Y f0 123.3, f8 123.0, f24 121.8, f96 120.9; ours
122.8 / 123.1 / 122.3 / 120.9; f0 fit reference 0.858*pic +14.3, ours 0.864*pic +13.1 (faithful: 0.859*pic +16).

Read: the authors' code itself sits at the bar (-1.7 to -2.3 at its worst frame), one seed of three misses. Frame 0
is already -1.4 to -1.7 on the authors' code, and the clip loses 0.2 to 0.6 more by frame 24. Ours is 0.35 to 0.7
darker than the reference at frame 0, on every arm (so not a speed switch), and 0.04 to 0.45 darker at frames 8 to
96. Most of the miss is the model's; our own part is at most about 0.7 at frame 0 (stage to look at if anything:
how frame 0 comes out, start-frame encode or VAE decode of the first chunk; the export step is the same for both).

Flash 6:

| seed | authors' code on CPU | ours as served (hfa twin, same noise) |
|---|---|---|
| 44 | -0.96 -4.17 -4.34 -4.31; ends to -1.16/-5.59; MISSED | -1.89 -4.18 -4.49 -4.28; ends to -1.28/-3.73; MISSED |
| 42 | -0.96 -3.45 -3.71 -3.85; ends to -1.16/-4.66; MISSED | -1.08 -4.61 -4.84 -4.71; ends to -2.10/-5.94; MISSED |
| 43 | -1.08 -2.84 -3.04 -3.07; ends to -0.58/-3.49; MISSED | -1.66 -3.42 -3.47 -3.61; ends to -0.82/-3.26; MISSED |

Read: the darkening after frame 0 (-2.8 to -4.3) is on the authors' code at all three seeds: the model's. Ours is
level at seed 44 and 0.4 to 1.2 darker at seeds 43 and 42 after frame 0.

Not known from these: frame 120 and anything past 4.4 s on a reference; first+last on a reference at this size for
HyperFlow and Flash; a same-noise twin on today's tree 2714361fe8e8 (the twins are of the 12-07 tree); lines A and B2
in the current form of first.py on the reference clips (their first.txt is of the older copy, without "vs pic").

## Cell "lx-ref": open

Task 1712's miss is the bright-end gain at frames 8, 24 and 120 on start-picture clips (seed 44 +2.0 +2.0 +2.3,
seed 42 up to +4.9; mean offset holds). No reference of 4 s exists. A 4 s render (about 30 min a forward at 24
threads, 4 forwards) waits on the Console rows, per message id 5154.

## Exact next step

1. Wait check: `test -e /home/smarton/fasth3/data/console-lines/DONE || exit 1`.
2. Then read the Console columns of the as-served table (under `/home/smarton/fasth3/data/console-lines/`). LightX2V
   luma level with or better than Console's: say so, no render. Worse: render LightX2V start picture, seed 44, 107
   frames, 1344x768, authors' code, on yyz2-c31u02 (`ttp lock --cpu yyz2-c31u02 --`, `ttp detach --remote`, nice 19,
   state after each forward, done by 08:00 PST 12-14; base H3 and the LightX2V adapter are not staged there yet;
   driver to start from: `tt-project/t1678/ref1678.py`), plus a 107-frame device clip of the same request is NOT
   allowed here (no device job): read the served 243-frame clip at the same frames beside it and say so.
3. Optional cheap reads, no render: current first.py on the t1420/t1446 reference clips and twins for lines A and B2.
4. Final verdict per model in result.json `message`.
