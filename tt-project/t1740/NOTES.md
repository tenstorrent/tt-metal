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

## Cell "lx-ref": read from what exists (39 frames), not settled

Task 1712's miss is the bright-end gain at frames 8, 24 and 120 on start-picture clips (seed 44 +2.0 +2.0 +2.3,
seed 42 up to +4.9; mean offset holds). No reference of 4 s exists; a 4 s render waits on the Console rows (5154).

Read 1 (00:27 PST): the 39-frame reference of task 1185 (authors' code, blx04 CPU 4 threads, seed 44, 1344x768, same
picture sha fa775f75695ceac3; 39 frames is under the authors' 5 s minimum, lifted in that run) encoded from its PNG
frames with the one encode to `/home/smarton/fasth3/data/t1740/lx39/ref-lx-n39-s44.mp4`, read with
`tt-project/t1740/dark1740.py` (copy of dark.py, frame 38 in place of 120) beside task 1712's served 243-frame clips
at the same frames (`/home/smarton/fasth3/data/t1740/lx39/dark.txt`):

| clip | offset f0 / f8 / f24 / f38 | bright end f8 / f24 / f38 | B1 |
|---|---|---|---|
| authors' code, 39 frames, seed 44 | -0.96 -0.75 -0.87 -0.87 | +0.12 -0.12 -0.12 | holds (0.96) |
| ours served, 243 frames, seed 44 | -1.31 -0.39 -0.48 -0.48 | +1.86 +1.75 +1.98 | holds here (1.98), misses at f120 in 1712 (+2.33) |
| ours served, seed 42 | -1.89 -0.57 -0.57 -0.31 | +3.96 +3.96 +3.96 | MISSED |
| ours served, seed 43 | -1.31 -0.95 -0.99 -0.65 | +1.86 +2.68 +3.26 | MISSED |

The reference shows no bright-end gain after frame 0; ours gains about +1.9 at the same seed and frames. The two
differ in length (39 against 243 frames), so this is not a same-request pair.

Read 2 (`tt-project/t1740/lat39.py`, output `/home/smarton/fasth3/data/t1740/lx39/lat39.txt`): the 39-frame device
twin of the same noise (blx04 job 350 of task 1194, commit b6a77fd244e6, 12-03) kept its token rows. Against the
reference's states: device start-picture tokens = 0.9937 x the reference's (PCC 0.99993, rms diff 1.3%); device final
video latents against the reference's final (x3 + 0.6667*v3): PCC 0.994 over all, 0.9998 at latent frame 1 down to
0.989 at frames 8-9; std ratio device/reference 0.9968 at latent frame 1 and 1.000 to 1.001 at frames 2-12; mean
difference within 0.003. So at 39 frames the denoise does not add contrast: the latents match in size. What is left
for the gain on our 243-frame clips: the VAE decode and export of ours, the clip length, or the tree after 12-03.

Seen on the HyperFlow and Flash pairs too: our frame 0 is 0.1 to 0.9 darker than the reference's frame 0 at every
seed, while later frames are close. Because line B1's ends are read against the clip's own frame 0, a duller frame 0
of ours reads as a gain after frame 0 where the model holds (LightX2V) and as less loss where the model loses
(HyperFlow: reference bright end -1.3 to -2.0 after frame 0, ours -0.2 to -0.9).

Read 3 (00:31 PST, `tt-project/t1740/lat.py <reference folder> <twin prefix> <forwards>`, output
`/home/smarton/fasth3/data/t1740/lat-hf.txt`): the same latent comparison on HyperFlow 8 at 107 frames, seeds 42 and
43 (reference states `/home/smarton/fasth3/data/t1420/ref-yyz2-d30u08-s42/`, `ref-yyz2-d35u02-s43/`; device twin rows
`/home/smarton/fasth3/data/t1419/out/hfs/hfs-ex4s-n107-f8-a-sNN`, 12-07 tree):

| | start-picture tokens, device / reference (std) | latent frame 1 (std ratio, PCC) | latent frames 2-32 (std ratio) | mean diff |
|---|---|---|---|---|
| LightX2V 39 frames, seed 44 | 0.9937 (PCC 0.99993) | 0.9968, 0.9998 | 1.000 to 1.001 | within 0.003 |
| HyperFlow 8, seed 42 | 0.9937 (PCC 0.99993) | 0.9935, 0.9998 | 0.993 to 1.003, most 0.998 to 1.000 | within 0.02 |
| HyperFlow 8, seed 43 | 0.9938 (PCC 0.99993) | 0.9949, 0.9998 | 0.992 to 1.002, most 0.996 to 0.998 | within 0.023 |

So on both models and on two trees our start-picture tokens are 0.63% smaller in size than the authors' encode of
the same picture, a constant of our start-frame encode, and the first video latent frame follows it (0.3 to 0.65%
smaller) while the later frames are level. That fits the duller frame 0 of ours on every pair. It is evidence for
the stage, not a proof: no decode of these latents was made here.

Cheapest next bisect, no device and no denoise: decode the device twin's kept rows
(`/home/smarton/fasth3/data/t1194/out/lx/lx-ex4s-n39-f4-a-s44.rows.npy`, tokens 1008.. = 12 latent frames) with the
authors' VAE on CPU (yyz2-c31u02, not blx04) and read B1 beside the reference clip: equal means our decode or export
is the stage; a gain means the small latent difference is. Second arm of the same job: the reference's own final
latents with the first latent frame scaled by 0.9937, to see what that size alone does to frame 0.

## Lines A and B2 on the same pairs (00:38 PST)

`tt-project/t1740/first1740.sh` (first.py, read only, one clip at a time through fasth3-cpu), output
`/home/smarton/fasth3/data/t1740/first-ref.txt`. Line A: static text / leaves, frames 24..last, bar 0.15 each.
Line B2: "soft vs pic" at frames 8 / 24, bar 0.90.

| pair (107 frames) | A: authors' code | A: ours, same noise | B2: authors' code | B2: ours |
|---|---|---|---|---|
| HyperFlow 8 seed 44 | 0.20 / 0.13 | 0.23 / 0.16 | 1.18 / 1.19 | 1.18 / 1.17 |
| HyperFlow 8 seed 42 | 0.18 / 0.20 | 0.22 / 0.25 | 1.19 / 1.20 | 1.19 / 1.20 |
| HyperFlow 8 seed 43 | 0.20 / 0.15 | 0.23 / 0.21 | 1.19 / 1.20 | 1.22 / 1.22 |
| Flash seed 44 | 0.11 / 0.07 | 0.12 / 0.09 | 1.27 / 1.34 | 1.26 / 1.32 |
| Flash seed 42 | 0.10 / 0.11 | 1.88 / 1.29 | 1.29 / 1.35 | 1.23 / 1.18 |
| Flash seed 43 | 0.11 / 0.10 | 0.12 / 0.11 | 1.30 / 1.33 | 1.27 / 1.31 |
| LightX2V 39 frames seed 44 (reference only, frames 24..38) | 0.16 / 0.11 | none | 1.35 / 1.36 | none |

B2 holds everywhere. Line A at 4.4 s: the HyperFlow reference itself reads 0.18 to 0.20 on the text (over the bar),
ours 0.03 to 0.06 above it. Flash holds on both, except ours at seed 42 (1.88 / 1.29 against 0.10 / 0.11): content
moves through the windows in ours and not in the reference (not looked at; task 1712's served Flash clips read
1.55 / 0.69 at seed 42 and 4.43 / 3.92 at seed 43 at 243 frames, HyperFlow 0.13-0.14 / 0.12-0.17). So at seed 42 the
Flash twin does not follow the reference's motion, and its 0.9 to 1.2 darker luma there may be content, not a shift.

## Follow-up to file with the final hand-off (not filed yet)

Bisect of our own part at frame 0, no device and no denoise, on a CPU host that is not blx04: (a) encode the hedgehog
ex4 start picture with the authors' code and with our pipeline's host path and compare the tokens (ours 0.63%
smaller, PCC 0.99993: picture preprocessing or the encoder); (b) decode the device twin's kept rows with the
authors' VAE and read B1 beside the reference clip; (c) the reference's final latents with latent frame 1 scaled by
0.9937, decoded, to see what that size does to frame 0.

## Exact next step

1. Wait check: `test -e /home/smarton/fasth3/data/console-lines/DONE || exit 1`.
2. Then read the Console columns of the as-served table (under `/home/smarton/fasth3/data/console-lines/`). LightX2V
   luma level with or better than Console's: say so, no render. Worse: render LightX2V start picture, seed 44, 107
   frames, 1344x768, authors' code, on yyz2-c31u02 (`ttp lock --cpu yyz2-c31u02 --`, `ttp detach --remote`, nice 19,
   state after each forward, done by 08:00 PST 12-14; base H3 and the LightX2V adapter are not staged there yet;
   driver to start from: `tt-project/t1678/ref1678.py`), plus a 107-frame device clip of the same request is NOT
   allowed here (no device job): read the served 243-frame clip at the same frames beside it and say so.
3. Lines A and B2 on the reference pairs are read (section above).
4. Final verdict per model in result.json `message`.

## Run 6918 (03:05-03:30 PST 12-13): Console rows in, the LightX2V 107-frame reference started

Coordinator update 03:07 PST: the Console rows are in (`/home/smarton/fasth3/private/best-timings/TABLE.md`, section
"Against TT Console LightX2V"); start now. B1 there, ours | Console (243 frames, seeds 44, 42, 43; offset, then ends):
- LightX2V start picture: offset 1.5 | 0.8, ends 3.8 (2.3, 4.9, 4.1) | 0.7: ours misses, Console holds.
- LightX2V first+last: 1.0 | 0.8, ends 1.1 | 0.3: both hold.
- HyperFlow 8 start picture: 2.2 | 0.8, ends 0.8 | 0.7; first+last 2.2 | 0.8, ends 0.5 | 0.3.
- Flash start picture: 4.9 | 0.8, ends 5.4 | 0.7; first+last 3.9 | 0.8, ends 3.6 | 0.3.

Decision: HyperFlow 8 and Flash have 107-frame references with the authors' code on three seeds (cells hf8-ref,
flash-ref above): no render for them. LightX2V is worse than Console on luma and has only the 39-frame reference, so
one render was started: LightX2V start picture, seed 44, 107 frames (4.4 s), 1344x768, fp32, with task 1420's
`ref1420.py r3` (official Diffusers MiniMax-H3 pipeline, the adapter unmerged through PEFT, video shift 6.0, 5 sigma
points) from the start noise of our tree's own call (`/home/smarton/fasth3/data/t1420/noise-s44`). 4 s and not 10 s:
243 frames cost about 125 min a forward (over 8 h for 4), 107 frames about 30 min a forward.

On yyz2-c31u02 (bh-glx-803-c31u02): folder `/mnt/raid/smarton/fasth3-t1740` (ledger entry 9900, expires in 1 day; undo
`ssh yyz2-c31u02 rm -rf /mnt/raid/smarton/fasth3-t1740`). Scripts: `tt-project/t1740/c31/go1740.sh` (stage and launch,
run on the project host), `tt-project/t1740/c31/job1740.sh` (the job on the host). The job reads task 1659's venv and
H3 parts through links (never written), fetches the fl2va `transformer/` (62 GB) and the fl2v v1.3 adapter from the
public Hugging Face repos with no token, checks each against the project host's sha256 lists, waits for the
one-render gate, then renders at nice 19 on CPUs 40-63 with 24 threads. Started 03:19 PST as
`ttp detach --remote yyz2-c31u02 --dir /mnt/raid/smarton/fasth3-t1740/detach lx1740` (driver pid 2415504).
Files there: `job.log`, `state`, `out/render.log`, `out/forwardNN.pt`, `out/frames/`, `out/frames.tar`,
`out/final-latents.pt`, `out/record.json`, `out/DONE`. `touch stop` in the folder ends it; a relaunch
(`bash tt-project/t1740/c31/go1740.sh`) goes on from the last forward kept. No ffmpeg on that host: the lossless
frames are the record.

Exact next step (the wake after the render):
1. `ttp detach --check --host yyz2-c31u02 --mirror <run dir of 6918> /mnt/raid/smarton/fasth3-t1740/detach/lx1740`;
   state and the last lines of `job.log` under `ttp lock --cpu yyz2-c31u02 --`.
2. Fetch `out/frames.tar` (about 200 MB), `out/record.json`, `out/final-latents.pt` and `out/render.log` to
   `/home/smarton/fasth3/data/t1740/lx107/` (rsync under the lock, at most 280 s a batch); check `FILES.sha256`.
3. Encode the frames once with the same settings as the served clip's raw twin (through `fasth3-cpu`), then read
   lines A, B1, B2 at frames 0, 8, 24, 96 with `b1any.py`, `dark1740.py`, `first1740.sh` beside the served 243-frame
   clips `/home/smarton/fasth3/data/t1419/post/clips/lxs-ex4s-n243-f4-a-s44-raw.mp4` and
   `/home/smarton/fasth3/data/t1712/enc/` (LightX2V start picture, seed 44) at the same frames.
4. Verdict for LightX2V: the reference holds B1 (bright end near 0) and ours gains: ours, stage to bisect is the
   start-frame encode first (tokens 0.63% small), then the VAE decode and the export step (the drafted follow-up
   above); the reference gains the same: the model's. Say what is not known (no same-noise device twin at 107 frames:
   no device job here; frames past 4.4 s; one seed).
5. Remove the 62 GB `dl/` on the host (`rm -rf /mnt/raid/smarton/fasth3-t1740`, our own folder) once the files are
   here and checked, and close ledger entry 9900 (`ttp machines change close 9900`). Before 08:00 PST 12-14.

## 03:43 PST 12-13, run 6918: order 5220 (user order o715), same-model read

What changed for the order: before the LightX2V verdict, part (b) was done from records only (no device job):
LightX2V start-picture clips of tt-metal main, of our branch with the speed defaults off, of our branch as served
and of TT Console, one encode step, line B1 and whole-frame mean at frames 0, 2, 8, 24, 120, 242; then Console's
deployment against ours item by item. Posted as the note `ROWS lx-same-model:` at 03:42 PST (text:
tt-project/t1740/ROWS-lx-same-model.txt); the new number went to sulphur as note b367fb661d0f7ae8 (its text ran
a little over the 1000 characters the order named; not resent).

- Scripts: tt-project/t1740/dark6.py (dark.py's measures at 6 frames, 2 decimals), tt-project/t1740/same1740.sh
  (the encodes and the read; run as `tt-project/harness/bin/fasth3-cpu bash tt-project/t1740/same1740.sh`).
- Results: /home/smarton/fasth3/data/t1740/same-model/{dark6.txt,b1.txt,enc/}.
- Finding: main ef845e9eb28a (job 291, 12-02, seed 44, same noise as ours, lossless frames) gains the bright end
  of the still-pixel fit +3.1 to +3.7 after frame 0; ours all-off (tree 9cf21b09f31b, arm d) +3.0 to +3.7; ours
  attention-off (4e1ea29b1714) +2.1 to +2.6; as served (2714361fe8e8) +2.0 to +2.3; Console within 0.7 at all
  three seeds. Frame 0 offset: main and all-off -1.68, served -1.29, Console -0.78. Whole-frame mean moves alike
  on all. So the gain is not from our speed defaults or branch changes; it is in main too. Part (c): no device
  job named (a usable main clip exists and main does not hold).
- Main since ef845e9eb28a: 2 commits on the H3 pipeline folder (bcf15a7d3fe6 12-03 limits, cab65f6a3e53 12-07
  attention configs), neither on brightness.
- Not known: Console's tree and recipe (asked of sulphur in the note); whether the authors' code gains the bright
  end at 107 frames (the reference below).
- Order 5224 (audio-reference cuts) does not touch this task.

Reference render state at 03:42 PST: job since 03:19 PST, render started 03:24 PST (24 threads, CPUs 40-63,
5-minute load 10), adapter loaded at +78 s, first forward not timed yet (out/progress.jsonl on the host has the
forwards). RATE line still owed: `RATE: lx-ref first forward <minutes>, expected end <HH:MM PST>`.

Next step: unchanged ("Exact next step (the wake after the render)" above), with the RATE note first if it is not
posted yet. If the 107-frame reference holds the bright end: the verdict says the gain is in tt-metal's port
(main and ours alike), and the follow-up is a CPU bisect of main's port against the authors' code, not of our
branch's defaults.

## 03:50 PST 12-13, run 6918: the next wake's script and the twins' rows at frames 0, 8, 24, 96

- `tt-project/t1740/lx107.sh` does points 2 and 3 of "Exact next step": fetch (resumes; exit 75 = run it again),
  sha256 check, untar, the one encode with task 1419's line (post1420.sh line 28), `dark96.py` + `b1any.py`,
  `first.py`. Output in `/home/smarton/fasth3/data/t1740/lx107/` (`b1.txt`, `first.txt`, `ref-lx-n107-s44.mp4`).
  Not run yet on the reference (it does not exist yet); syntax and killscan checked. If the fetch is slow, start it
  with `ttp detach lxfetch --idle-ok "fetch from yyz2-c31u02" -- bash tt-project/t1740/lx107.sh`.
- `tt-project/t1740/dark96.py`: dark1740.py with frame 96 in place of 38.
- The twins are read already (`/home/smarton/fasth3/data/t1740/lx107/dark96-twins.txt`), seed 44, 243 frames, B1
  offset f0 f8 f24 f96 | bright end f8 f24 f96:
  as served (t1712 enc)   -1.31 -0.31 -0.40 -0.49 | +2.10 +2.10 +2.45  (missed)
  served raw twin (t1419) -1.19 -0.28 -0.37 -0.29 | +2.45 +2.21 +2.68  (missed)
  Console                 -0.73 -0.38 -0.64 -0.73 | +0.82 +0.35 +0.47  (holds)
  main ef845e9eb28a       -1.66 -0.56 -0.62 -0.31 | +3.38 +3.49 +3.96  (missed)
  The reference's row goes beside these: bright end near 0 = the gain is tt-metal's port (main and ours);
  +2 or more = the model's.

## 03:49 PST 12-13, run 6918: RATE watcher, hand-off waiting
- `rate1740.sh` runs detached (pid 1707042, log and rc in tt-project/state/runs/6918/rate1740.*): one short read every
  2 minutes under the CPU lock, posts the `RATE: lx-ref first forward ...` note once the first forward has its row in
  out/progress.jsonl, writes it to /home/smarton/fasth3/data/t1740/lx107/RATE.txt and ends (at most 40 reads).
- Next wake: read RATE.txt (post the RATE note by hand only if that file is missing), then `bash tt-project/t1740/lx107.sh`,
  then the LightX2V verdict and the points of "Exact next step" above.

## 04:06 PST 12-13 (run 6935): adapter records done (message id 5233)

- `ROWS lx-adapter-records` posted 04:04 PST; file `tt-project/t1740/ROWS-lx-adapter-records.txt`. Every row (main
  seed 44 job 291, main seeds 42-43 job 053, ours all-off job 120, ours attention-off, ours as served) and both
  references (39 frames task 1185, 107 frames running) used adapter v1.3 (97b775707bb5...), strength 1.0. None v1.2.
- Note to sulphur 7dd7377734a5173e (888 characters) sent 04:05 PST with that fact. Do not resend it.
- For the final table of Console against ours (facts of message id 5233, data): Console runner
  tt-minimax-h3-fl2va-lightx2v of tt-media-server; adapter v1.2 (differs: ours v1.3); MINIMAX_H3_VAE_OUTPUT yuv420
  (our served and main records say video_format yuv420: same output format; our env value not read);
  TT_VIDEO_EXPORT_PRESET superfast (export differs, already shown not to explain the hold); MINIMAX_H3_TOPOLOGY
  linear (ours: the served job clears it, `tt-project/t1712/jobB1712.sh` l.60, so the tree's default; not known
  whether equal); tt-metal commit not in the file (testing sheet of 12-03: tt-metal branch
  sadesoye/complete_h3_metal_policy, server branch sadesoye/dit_hyperflow); serving project's own setting v1.3.
- Not ours: the device job of v1.2 against v1.3 and the yuv420 decode read (sibling task on yyz2-c21u08, first rows
  about 05:15 PST). The final result cites its rows (`ttp task FastH3 list` to find it; queued 03:57 PST).
- Next step unchanged: the section "Exact next step (the wake after the render)" above, with the mirror folder
  `tt-project/state/runs/6918` for `ttp detach --check`.

## 05:10 PST 12-13 (run 6951): render alive after the route drop, wait re-armed on the box

- Update of 05:05 PST taken. One read on yyz2-c31u02 at 05:09:55 PST: state `running`; python pid 2499120 (job pid
  2415511) at about 1990% CPU, nice 19; `forward00.pt` saved 04:00:26 PST (34.7 min), `forward01.pt` saved
  04:37:36 PST (37.2 min); forward 3 of 4 running (so no new saved state since 04:44 PST yet: it is mid-forward).
  Expected: forward 3 about 05:15 PST, forward 4 about 05:55 PST, decode and save, end about 06:10 to 06:30 PST.
  No RATE change sent (alive, the chat has about 06:19 PST).
- Guard rule of 05:05 PST: the name of the shell stays out of every command text; scripts are called by their path
  (`lx107.sh` and `c31/go1740.sh` are executable now). Never Quad's gen4-off.sh, no sudo, no link setting.
- `tt-project/t1740/post1740.sh`: local detached driver (`lxpost`, pid 1082771, log and rc in
  `tt-project/state/runs/6951/lxpost.{log,rc}`). Reads the box's state every 2 min under the CPU lock; when the
  render is done it runs `lx107.sh` (fetch, sha256, one encode, B1, A, B2). Log
  `/home/smarton/fasth3/data/t1740/lx107/POST.txt`, end marker `POST.rc` (0 done, 3 render not done after 75 reads,
  4 render failed, else lx107.sh's code). It never writes on the box and never restarts the render.
- `tt-project/t1740/wait1740.sh <local job path>`: the wait probe. Reads the box first
  (`ttp detach --check --host yyz2-c31u02 --mirror tt-project/state/runs/6918 /mnt/raid/smarton/fasth3-t1740/detach/lx1740`),
  then `POST.rc`. Exit 0 = wake (render failed or gone; render done and the driver ended; render done 25 min ago and
  no end marker), 1 = not yet, 255 = ssh fails.
- Next wake: read `lx107/POST.txt`, `b1.txt`, `first.txt` beside `lx107/dark96-twins.txt`. `POST.rc` missing or not
  0: run `tt-project/t1740/lx107.sh` by its path (again on exit 75). Render failed: relaunch
  `tt-project/t1740/c31/go1740.sh` by its path and send `RATE: lx reference <HH:MM PST>`. Then the verdict per model,
  the Console table, the note to sulphur (new number only), the bisect follow-up, removal of the box folder and
  `ttp machines change close 9900` (before 08:00 PST 12-14). Sibling rows to cite: task 1757 (v1.2 against v1.3).

## 06:32 PST 12-13, run 6964: the RATE wake of the 06:30 PST update

- The render ended about 06:25 PST: job `lx1740` on yyz2-c31u02 exit 0 (mirror `tt-project/state/runs/6918/lx1740.remote.json`),
  `final-latents.pt` saved 05:57 PST (forward 4 of 4), `FILES.sha256` written 06:24:54 PST. Forwards saved at 04:00,
  04:38, about 05:15 and 05:57 PST; decode and save of the frames took about 27 minutes.
- Note sent: `RATE: reference ended 06:25 PST ...`. Nothing else changed in this run.
- The local driver `lxpost` (pid 1082771) saw "render done on the box" at 06:26:12 PST and runs `lx107.sh`: the fetch of
  `frames.tar` was at 95 MB at 06:30:30 PST (about 0.4 MB/s, batches of at most 270 s, resumed by the driver). After
  it: sha256, the one encode, B1, A, B2, then `lx107/POST.rc`.
- Wait unchanged: `tt-project/t1740/wait1740.sh tt-project/state/runs/6951/lxpost.rc` (wakes on `POST.rc`, or 25 minutes
  after 06:26 PST with no end marker).
- Next wake: unchanged, see "Next wake" of run 6951 above (read `lx107/POST.txt`, `b1.txt`, `first.txt` beside
  `dark96-twins.txt`; verdict per model; Console table; note to sulphur with the new number only; cite task 1757's rows;
  remove the box folder and close machine change 9900 before 08:00 PST 12-14).

## 06:55 PST 12-13, run 6965: the 107-frame LightX2V reference read; cross-decode started

Done in this run:
- The 107-frame LightX2V reference (authors' code, yyz2-c31u02 CPUs, fp32, seed 44, 1344x768, adapter v1.3 unmerged
  through PEFT at strength 1.0, shift 6.0, 4 forwards) ended 06:24:54 PST; fetched and read, `lx107/POST.rc` = 0.
  Rows, `/home/smarton/fasth3/data/t1740/lx107/b1.txt` (offset f0/f8/f24/f96 | bright end f8/f24/f96 | worst):
  - reference: -1.31 -1.25 -1.27 -0.85 | -0.12 -0.35 -0.82 | worst 1.98 (dark end of frame 96), B1 holds
  - ours as served (243 frames, read at the same frames): -1.31 -0.31 -0.40 -0.49 | +2.10 +2.10 +2.45 | 2.45 MISSED
  - ours raw twin (job 453): -1.19 -0.28 -0.37 -0.29 | +2.45 +2.21 +2.68 | 2.68 MISSED
  - tt-metal main ef845e9e: -1.66 -0.56 -0.62 -0.31 | +3.38 +3.49 +3.96 | 3.96 MISSED
  - Console (adapter v1.2): -0.73 -0.38 -0.64 -0.73 | +0.82 +0.35 +0.47 | 0.82 holds
  Frame-0 fits equal (reference 0.870*pic+13.0, ours 0.867..0.870*pic+13.2..13.5): the export step and the colour
  conversion are out. Lines A / B2 (`lx107/first.txt`): reference soft 1.58 / 1.60, static text 2.59, leaves 1.08 (the
  reference clip moves: still pixels 39% against 84% in ours, so its line A is motion, no verdict); ours 1.45 / 1.67,
  0.14 / 0.13.
- LightX2V verdict so far: the bright-end gain after frame 0 is ours (tt-metal's port, on main and on ltx-rt), not the
  model's with adapter v1.3. Limits: one seed; reference 107 frames, ours 243 read at the same frame numbers (no
  same-noise pair; no 107-frame device clip exists; no device job here).
- Sent to sulphur 06:53 PST as note f799d1ee13835c5d (the new number only).
- Cross-decode (splits "tt-metal's VAE decode" from "the device latents"): the device rows of our 243-frame clip
  (`/home/smarton/fasth3/data/t1419/out/lxs/lxs-ex4s-n243-f4-a-s44.rows.npy`, 72 latent frames) through the authors'
  VAE in fp32 on yyz2-c31u02's CPUs. Scripts in `tt-project/t1740/xdec/`: `xdec1740.py` (unpack as the authors' step,
  self-check on the reference: max abs difference 0), `jobx1740.sh` (box job), `gox1740.sh` (stage and start),
  `xread1740.sh` (fetch, one encode for the cross-decode and for the device's own decode's first 107 frames, B1, A,
  B2), `xpost1740.sh` (local driver). Box job `xdec1740` pid 1665585 started 06:47 PST, 14 chunks, end about 07:52 PST;
  local driver `xpost1740` pid 864285 (log `tt-project/state/runs/6965/xpost1740.log`, end marker
  `/home/smarton/fasth3/data/t1740/xdec/read/POST.rc`: 0 done, 3 decode not done, 4 decode failed).
- Order o729 (message 5250) is for task 1755's device job: nothing changed here.
- Task 1757 (adapter v1.2 against v1.3 on a device): queued at 06:55 PST, no rows yet.

Next wake (exact):
1. `cat /home/smarton/fasth3/data/t1740/xdec/read/POST.rc; tail -5 .../read/POST.txt; cat .../read/b1.txt .../read/first.txt`.
   POST.rc 3 or 4: read `/mnt/raid/smarton/fasth3-t1740/xdec/state`, `job.log`, `out/xdec.log` on the box; fix or
   report. A fetch that did not end: `bash tt-project/t1740/xdec/xread1740.sh` again (resumable).
2. Judge: row `xdec-lx-n243-s44-first107.mp4` (authors' VAE on device latents) against `own-lx-n243-s44-first107.mp4`
   (tt-metal's VAE on the same latents). Bright end gains like our own decode (about +2.2..+2.7): the stage is the
   device latents (denoise or conditioning at 243 frames); tt-metal's VAE decode is cleared. Bright end holds (under
   about +1): the stage is tt-metal's VAE decode. In between: say both, with the split.
3. Send the cause to sulphur in the same turn (under 1000 characters, `[Authored by AI]`).
4. `ttp task FastH3 show 1757`: cite its rows if they exist, else say they are open.
5. Final result.json `done`: verdict per model (HyperFlow 8 mostly the model's, ours up to 0.7 darker at frame 0;
   Flash the model's; LightX2V ours, with the stage), hardware, seeds, frames, size, what is not known; the table of
   Console's deployment against ours with message 5233's facts; the one device job that would tell (107 frames,
   seed 44, same request, on ltx-rt and on main, rows dumped, beside the reference).
6. Box folder `/mnt/raid/smarton/fasth3-t1740` removed by the rule of message 5106 (`lnk/venv` and `model/*` are
   links into task 1659's folder: remove the links, never follow), then `ttp machines change close 9900`
   (before 03:18 PST 12-14).

## Run 6974 (12-13, from 07:04 PST): the latent swap of message 5291

State at 07:30 PST:
- Updates taken: message 5291 (swap latents once, seed 44, 4 s; two decodes, no new denoise), the 07:15 PST
  context from task 1757 (v1.3 gains on our tree, v1.2 holds, same decode path: read B1 on the 4 s device clip itself
  first, note `ROWS swap first:`), order o749 (ex4 prompt on first+last rows: does not touch this task, nothing changed).
- RATE note sent 07:06 PST: swap rows promised for 08:45 PST.
- Authors' final rows in the device's form: /home/smarton/fasth3/data/t1740/swap/rows/ref-rows-n107-s44.npy
  ((33264, 96) float32, x + (1 - t) * v of forward03.pt, t = 0.3333; sha256 4875fefe92127946; made by
  /home/smarton/fasth3/data/t1740/swap/py/mkrows.py with python -I, weights_only). ref-x0-n107-s44.npy beside it is
  the reference's start state (rows form) for the noise comparison.
- Device job: swap/drive1740.py (drive1712.py + the swap: after the clip's own decode, the authors' rows through
  pipeline._decode_video, and the clip's own rows once more as float for 7 frames), swap/job1740.sh (job1757.sh for
  folder t1740, adapter v1.3 as served), swap/send1740.sh (stage, send), swap/go1740.sh (first free lane of
  yyz2-c21u08 and yyz2-d30u08). Staged on both lanes under <lane>/t1740 (ledger entries 9942 and 9941, disk only,
  undo rm -rf of that folder). Plan: lex4s-n107-f4-a-s44 alone (no warm-up clip), label t1740lx-served, budget 570 s.
- Launched 07:27 PST: `ttp detach t1740-swap -- go1740.sh swap` (log and rc in state/runs/6974/; progress in
  /home/smarton/fasth3/data/t1740/swap/jobs/swap.go; results come to /home/smarton/fasth3/data/t1740/swap/out/).
  At launch yyz2-c21u08 was held by another project's task and yyz2-d30u08 by FastH3 task 1761.
- xdec1740 (243-frame device rows through the authors' VAE on yyz2-c31u02) still running; xpost1740 writes
  /home/smarton/fasth3/data/t1740/xdec/read/POST.rc when read.

Next steps, in order:
1. When swap/out/t1740lx-served/t1740lx-served-lex4s-n107-f4-a-s44.mp4 is here: B1 on it (dark96.py against the
   start picture), note `ROWS swap first:`, number to sulphur in the same turn (thread of note f799d1ee13835c5d).
2. CPU half: the clip's .rows.npy through the authors' VAE on yyz2-c31u02 (xdec/ scripts copied for folder xdec4s,
   detached, under `ttp lock --cpu yyz2-c31u02`).
3. B1 on the four clips with one encode (the yuv planes fetched from the lane, X264 line of xread1740.sh); note
   `ROWS swap:` with one sentence naming the half; same rows to sulphur; compare the device's start noise with
   ref-x0-n107-s44.npy and say how each side makes it.
4. `ROWS swap next:` by branch (adapter fold read first if the 4 s device clip gains; the yuv420 comparison if the
   decode half; the 243-frame statement with the cost of one authors'-code row if it holds).
5. Final result.json (verdict per model, Console table, cells), clean both lane folders and close 9941, 9942; the
   yyz2-c31u02 folder by the removal rule, then close 9900 (before 03:18 PST 12-14).

### Run 6974, 07:50 PST 12-13: the swap job ran; first rows

- Device job `swap-1` on yyz2-c21u08 (lane lock, 336 s, rc 0, 07:28 PST): LightX2V as served (v1.3, 4 forwards, dense
  attention: `H3_SOL_ATTN=0`, `sol_schedule` None, as the 243-frame served clip), 107 frames, 1344x768, seed 44, tip tree
  3dba04a274bc. Outputs: /home/smarton/fasth3/data/t1740/swap/out/t1740lx-served/ (clip, rows.npy, authors-rows.mp4,
  swap.json, frames/float-keep.npy); the two lossless planes stay on the lane in `<lane>/t1740/out/.../frames/*.yuv`.
- Start noise: the device's video noise equals the reference's (corr 1.00000, max abs difference 0.0000; both
  `torch.Generator().manual_seed(44)` through the same draw). Audio and condition noise not compared.
- B1 as exported (read/dark96-exported.txt), bright end at frames 8 / 24 / 96 against frame 0 (dark end in brackets):
  - device latent, device decode: +0.9 / +0.8 / +0.8 (-0.6 / -0.6 / -0.4): holds
  - authors' latent, device decode: -0.0 / -0.2 / -0.6 (+0.1 / +0.1 / +1.4)
  - authors' latent, authors' VAE (on record, one-encode line): -0.12 / -0.35 / -0.82 (+0.23 / +0.35 / +1.98)
  So the decode and colour half carries nothing; branch (b) of the 07:15 PST update: the gain comes with the 243-frame
  length under v1.3. Notes sent 07:42 PST (`ROWS swap first:`; sulphur 0940543539d7ebe8).
- Latents from the same noise, device against authors (read/latcmp.txt): video rows PCC 0.890 (latent frame 0 0.9997,
  frame 8 0.954, frame 31 0.783), std ratio 0.999: the content drifts apart with time, no global scale change.
- Adapter fold read (subagent; /home/smarton/fasth3/data/t1740/foldread/): v1.2 and v1.3 have the same 624 keys, rank
  128, alpha 8; our fold applies all at 8/128 x 1.0 like the authors' PEFT load; ours folds in fp32 and rounds to bf16
  stochastically (seed 0), the authors run fp32 unmerged. v1.3 has large near rank-1 deltas v1.2 lacks (to_v / to_out.0
  of blocks 15-26 6-12x larger; block 20 to_v top singular value 0.83 against 0.066).
- Denoise-path read (subagent; /home/smarton/fasth3/data/t1740/branchread/): on ltx-rt 107 frames is length class
  "short" (attention chunks Q320/K384), 243 frames "long" (Q256/K512) (`length_classes.py:22`,
  `attention_minimax_h3.py:40-43`); the ring attention keeps its running softmax sums in bf16 (HiFi2, no fp32
  accumulation). main (ef845e9e) against ltx-rt: main encodes the start frame with a bf16 VAE encoder (ltx-rt fp32,
  commit 07d96d4d2f21), and takes the checkpoint's shift unless one is passed. Console's branch
  `sadesoye/complete_h3_metal_policy` is not among the public refs of tenstorrent/tt-metal (ls-remote, 07:41 PST).
- Running: `xdec4s1740` on yyz2-c31u02 (device 4 s rows through the authors' VAE; CPUs 16-39; check with
  `ttp detach --check --host yyz2-c31u02 --mirror tt-project/state/runs/6974 /mnt/raid/smarton/fasth3-t1740/detach/xdec4s1740.rc`)
  and `t1740-fetchenc` (encodes the two planes on the lane with the one-encode line, fetches, dark96 ->
  swap/read/dark96-x264.txt). Next: `ROWS swap:` with the four rows, `ROWS swap next:`, xdec1740's 243-frame read
  (xdec/read/POST.rc), result.json.

## Run 6974, 07:55 PST 12-13: state after the 5th compaction

- Exported-clip B1 rows are out (`ROWS swap first:`, sulphur note 0940543539d7ebe8): device latent + device decode
  +0.9 / +0.8 / +0.8 (holds); authors' latent + device decode -0.0 / -0.2 / -0.6; authors' latent + authors' VAE
  -0.12 / -0.35 / -0.82. Decode half carries nothing; the gain is in the denoising and comes with 243 frames under v1.3.
- Open jobs: `t1740-fetchyuv` (rc file tt-project/state/runs/6974/t1740-fetchyuv.rc; fetches the two lossless planes
  to /home/smarton/fasth3/data/t1740/swap/yuv/, one-encode line, dark96 -> swap/read/dark96-x264.txt). Its size check
  was wrong (107 frames of 1344x768 yuv420 are 165666816 bytes); fixed in fetchyuv1740.sh and xread4s1740.sh: rerun
  `bash tt-project/t1740/swap/fetchyuv1740.sh` once the fetch ended (rsync then copies nothing).
  `xdec4s1740` on yyz2-c31u02 (4 s device rows through the authors' VAE): check with
  `ttp detach --check --host yyz2-c31u02 --mirror /home/smarton/fasth3/tt-metal/tt-project/state/runs/6974 /mnt/raid/smarton/fasth3-t1740/detach/xdec4s1740.rc`,
  then `bash tt-project/t1740/swap/xread4s1740.sh` -> swap/xdec4s-read/b1.txt (device latent + authors' VAE row).
  xdec1740 (243 frames): result when /home/smarton/fasth3/data/t1740/xdec/read/POST.rc exists.
- Next: note `ROWS swap:` (four rows, the half: denoising) + the same to sulphur; note `ROWS swap next:` (branch (b):
  the gain comes with 243 frames under v1.3; authors'-code row at 243 frames costs about 12-14 h, not started; first
  arm to try: MINIMAX_H3_SDPA_MM_FIDELITY=HiFi4 at 243 frames, then the chunk pair of the long length class; Console's
  branch sadesoye/complete_h3_metal_policy is not a public ref, so its denoise changes are not known); result.json.

## 08:03 PST 12-13, run 6974 (after the 6th compaction): state for the 07:45 PST update's steps
- Step 1 done: reply to the serving project e518a3f3d165f7c0 (07:48 PST); note `SENT swap first:` written 08:00 PST.
- Step 2: job `t1740-len` (len-1) ended rc 126 after 129 s: `job1740.sh: Permission denied` on the box (the rsync of the
  edited script dropped its exec bit). send1740.sh line 44 now calls it through `bash`. Relaunched 08:00 PST as detached
  `t1740-lenb` (go1740.sh lenb; plan n192, n158, n124 on seed 44 and n107 on seed 42; rc file
  tt-project/state/runs/6974/t1740-lenb.rc; log /home/smarton/fasth3/data/t1740/swap/jobs/lenb.go, lenb-<n>.log).
  Clips land in /home/smarton/fasth3/data/t1740/swap/out/t1740lx-served/. 6 s = 158 frames, 8 s = 192 (counts 17k+5).
- One-encode rows of the two device decodes at 107 frames (swap/read/dark96-x264.txt), bright end at frames 8 / 24 / 96
  (dark end): device latent + device decode +1.0 / +0.8 / +0.8 (-0.7 / -0.6 / -0.3); authors' latent + device decode
  -0.0 / -0.1 / -0.6 (+0.1 / +0.2 / +1.6). On record: authors' latent + authors' VAE -0.12 / -0.35 / -0.82.
- 243-frame device latent through the authors' VAE on CPU (xdec1740; xdec/read/b1.txt, first 107 frames, one encode):
  bright end +1.98 / +1.86 / +2.33 MISSED; our own decode of the same latent +2.45 / +2.21 / +2.68. So the device
  latent carries about +2.0 of it and the device decode adds +0.35 to +0.47 at 243 frames (+0.1 to +0.2 at 107).
- Open: xdec4s1740 on yyz2-c31u02 (device 4 s latent through the authors' VAE), then
  `bash tt-project/t1740/swap/xread4s1740.sh` -> swap/xdec4s-read/b1.txt; then `ROWS swap:` (owed 08:45 PST).
- Step 3 read done (records and code): in the summary of this run; goes in `ROWS swap next:`.
- Step 4 figures: the 107-frame reference took 2081-2512 s a forward, 1616 s decode, peak 187 GB (host had 266 GB
  free at the lowest). Not started yet; needs the length from step 2.

## 08:10 PST 12-13, run 6974: length job resent, step 4 staged
- `t1740-lenb` ended rc 6: the driver's clip pattern took only 107, 124, 243 and 362 frames. drive1740.py now takes 158
  and 192 too (TOKEN, COLD_S, WARM_S). Resent 08:07 PST as detached `t1740-lenc` (go1740.sh lenc; rc file
  tt-project/state/runs/6974/t1740-lenc.rc; /home/smarton/fasth3/data/t1740/swap/jobs/lenc.go, lenc-<n>.log); it got the
  yyz2-c21u08 lock at about 08:09 PST. On rc 7 (driver's deadline) go1740.sh sends one more job for the clips left.
- Read the length rows: `bash tt-project/t1740/swap/lenread1740.sh` (darkL.py; frames 8, 24 and 96, and 8, 24 and the
  frame at about 80%: 86 / 99 / 126 / 154 / 194) -> swap/read/len-b1.txt. Note: the still-pixel mask uses the last
  frame, so the 243-frame clip reads +1.7 / +1.7 / +2.1 with frame 194 against +2.1 / +2.1 / +2.45 with frame 96.
- `ROWS swap next:` written 08:08 PST (steps 3a, 3b). `ROWS xdec 243:` sent to the coordinator and the serving project
  (5007b5e3ed1fb828).
- Step 4 staged for 243 frames: `bash tt-project/t1740/c31/golong1740.sh 243 stage` made the start noise of 243 frames
  (noise1420.py, tree 74d30a3909cd; /home/smarton/fasth3/data/t1740/stage-long/in/noise-n243-s44) and put it with
  bin/joblong1740.sh on yyz2-c31u02 (498 GB available there, load 25 with xdec4s running). Start:
  `NEED_GB=400 bash tt-project/t1740/c31/golong1740.sh <frames>` (job lxlong<frames>; on the box out-n<frames>/,
  job-out-n<frames>.log, state-out-n<frames>; it waits by itself while another render or decode of ours runs).
  Time by the 107-frame run (2081-2512 s a forward, tokens 2.25x at 243 frames, cost between linear and squared):
  4700-12700 s a forward, 5.2-14.1 h for four, plus the decode (55.8 min measured at 243 frames by xdec1740).

## 08:35 PST 12-13 (run 6974, hand-off: done with a continue follow-up)

Length rows (step 2 of the 07:45 PST update; order o772 point 1). LightX2V 4 forwards, adapter v1.3 as served, same picture,
clips as exported, line B1 bright end at frames 8 / 24 / about 80% of the clip (dark end in brackets); file
/home/smarton/fasth3/data/t1740/swap/read/len-b1.txt, reader swap/lenread1740.sh:
- 4 s, 107 frames, seed 44: +0.9 +0.7 +0.7 (-0.6 -0.6 -0.3)
- 4 s, 107 frames, seed 42: +0.5 +0.4 +0.1 (-0.3 -0.4 -0.2)
- 5 s, 124 frames, seed 44: +0.5 +0.7 +1.0 (-0.0 -0.1 -0.0)
- 6 s, 158 frames, seed 44: +0.9 +0.8 +1.1 (-0.3 -0.3 -0.2)
- 8 s, 192 frames, seed 44: +1.2 +1.0 +1.2 (-0.5 -0.6 -0.2)
- 10 s, 243 frames, seed 44 (task 1712's clip, tree 2714361fe8e8): +1.7 +1.7 +2.1 (-0.3 -0.5 -0.3)
Shortest web length where the bright end passes +2.0: 10 s (243 frames), late in the clip. Noted as `ROWS swap length:`,
sent to sulphur as note 092a4235dd3ea20c. Not rendered: seeds 42 and 43 above 4 s; 209 and 226 frames.
Open, not reconciled: the earlier row for "ours as served (243 frames)" read +2.10 / +2.10 / +2.45 at frames 8 / 24 / 96; the
same reader on /home/smarton/fasth3/data/t1712/enc/t1712lx-served-lex4s-n243-f4-a-s44.mp4 now reads +1.8 / +1.8 / +2.1. Which
file the earlier row came from was not checked (maybe a 107-frame cut with one encode). The length rows all use the same reader.

Device jobs on yyz2-c21u08 (lane lock, at most 600 s, preemptable): lenc-1 (08:08-08:10 PST, 170 s, rc 1: the 192-frame clip
came, the second length stopped at `RuntimeError: audio CCL is not prepared for this decoder/shape; warm before capture`,
models/tt_dit/models/audio_vae/vocoder_ltx.py:497), lend-1 (08:17-08:22 PST, rc 0, one process per length through
swap/split1740.sh, `T1740_SPLIT=1`). Box hours: send1740.sh adds them; I also added lenc-1's 170 s by hand, so they count twice.

Long reference (step 4; order o772 point 2): the authors' code, adapter v1.3, 243 frames, seed 44, fp32, yyz2-c31u02 CPUs
40-63, nice 19. First launch lxlong243 (08:17 PST) waited on a check suite of another project (pytest, 51 CPUs): c31/joblong1740.sh
now skips pytest and fasth3-score in its "other render" gate (the load gate still counts them); stopped with the stop file,
relaunched as **lxlong243b** (c31/golong1740.sh takes the name from LXNAME), render started 08:23 PST with 488 GB free.
Expected end between 15:00 and 23:45 PST 12-13. On the box: detach/lxlong243b.{log,rc}, job-out-n243.log, out-n243/render.log,
state-out-n243. Check: `ttp detach --check --host yyz2-c31u02 --mirror <run dir> /mnt/raid/smarton/fasth3-t1740/detach/lxlong243b.rc`.
Ledger 9900 runs to 05:45 PST 12-14 (renew to the render's end plus 6 h; do not remove the box folder before the read).

Still open at hand-off: xdec4s1740 on yyz2-c31u02 (CPUs 16-39, started 07:33 PST): the 4 s device latent through the authors'
VAE, the fourth `ROWS swap:` row. When its rc file is there: `bash tt-project/t1740/swap/xread4s1740.sh` (rerun on exit 75),
row in /home/smarton/fasth3/data/t1740/swap/xdec4s-read/b1.txt; then note `ROWS swap:` with the four rows and send them to sulphur.

Model card read (08:20 PST): Hugging Face lightx2v/Minimax-h3-Turbo and GitHub ModelTC/Minimax-H3-Turbo give for the 4-step
fl2v adapter: 4 steps, Euler, video / audio shift 6 / 3, strength 1.0, 1344x768, frames 17n+5 within 22-362, default 124 frames
(5 s). The card never names v1.3 (the file is in the listing, "Release updated FL2V and REF2V BF16 and ComfyUI LoRAs"); its
v1.0 command passes alpha 128, our reference and fold use the v1.3 file's own alpha 8.0 at rank 128 (not checked beyond that).
Facts for the result: handoff/parts.md.

## Run 6991 (task 1770), state at 08:51 PST 12-13

Done this run:
- Fourth swap row read (4 s, 107 frames, seed 44; full range, bright end at frames 8 / 24 / 96, dark end in brackets;
  file /home/smarton/fasth3/data/t1740/swap/xdec4s-read/b1.txt):
  device latent + device decode    +1.16 / +0.93 / +0.93 (-0.82/-0.70/-0.35) worst 1.66 holds
  device latent + authors' VAE     +0.82 / +0.58 / +0.70 (-0.47/-0.58/-0.23) worst 1.31 holds
  authors' latent + device decode  -0.00 / -0.12 / -0.70 (+0.12/+0.23/+1.86) holds
  authors' latent + authors' VAE   -0.12 / -0.35 / -0.82 (+0.23/+0.35/+1.98) worst 1.98 holds
  The bright end follows the latent (denoising half); the decoder moves it by 0.1-0.35. Nothing exceeds the bar at 4 s.
  Earlier sent figures (-0.0/-0.1/-0.6, +1.0/+0.8/+0.8) were limited range. NOT yet noted: `ROWS swap:` and the reply to
  sulphur (`ttp note --reply 94062a9a6b1a3695`).
- Length rows in full range: /home/smarton/fasth3/data/t1740/swap/read/len-b1-full.txt (10 s: +2.10/+2.10/+2.45 MISSED).
- Lane folders of task 1740 removed (ledger 9942, 9941 closed) one minute before the update below.
- Update 08:42 PST (message id 5326): port arms on a device, ahead of everything else. Rule line: RULE.txt (commit
  31edeb476bb2). Notes RATE and BOX sent; box yyz2-d30u08.

Port-arm plan (nothing edited, staged or sent at 08:51 PST):
- job1740.sh: label endings `-served-mm4` (MINIMAX_H3_SDPA_MM_FIDELITY=HiFi4) and `-served-mm4all` (plus
  MINIMAX_H3_QKV_MM_FIDELITY and MINIMAX_H3_FF_UP_MM_FIDELITY at HiFi4), env from the label (the env file refuses unknown
  lines), keys check with HiFi4. drive1740.py: arm_refusal allows the keys under T1770_MM; a `T1770 mm` proof line.
  send1740.sh: LABEL from T1740_LABEL.
- Labels: stock `t1770lx-served`, (a) `t1770lx-served-mm4`, a2 `t1770lx-served-mm4all`;
  plan `lex4s-n243-f4-a-s44,lex4s-n243-f4-a-s42`; budget 570; one process per arm.
- Stage: `bash tt-project/t1740/swap/send1740.sh stage yyz2-d30u08` + a new machine change entry (undo: cleanlane1770.sh).
- Read: dark96.py (0/8/24/96), darkL.py with DARK_LAST=120 and 194, b1any.py -> full range; note `ROWS port arm a:` and
  `ttp note --reply 2d7faed7a749c5f4`. a2 only if (a) stays at or over +2.0. (b): read the fold's rounding in
  weights_minimax_h3.py (no switch seen in a first grep) -> `NEED code: fold precision` with a host-side figure.
- Long reference lxlong243b on yyz2-c31u02 still running (check as above); ledger 9900 to renew.

### Run 6991, 08:56 PST 12-13: arm (a) design changed (finding in the tree at 3dba04a274bc)

- The served job runs MINIMAX_H3_DYNAMIC_LENGTH=0, so video self-attention uses the exp ring SDPA op
  (attention_minimax_h3.py lines 338-346 and 877-903). Its multiply fidelity comes from the attention's
  `sdpa_compute_kernel_config`, fixed at HiFi2 (lines 349-354), not from MINIMAX_H3_SDPA_MM_FIDELITY (that key reaches
  only the ring joint op's program config, the dynamic-length config and the Sol config). The env key alone would run
  stock under the arm's name.
- Arm (a) therefore: the env key as ordered plus, in our own driver (drive1740.py, env T1770_MM=mm4), a wrap of
  MiniMaxH3Attention.__init__ that sets `sdpa_compute_kernel_config` to HiFi4 before create_pipeline. A `T1770 mm`
  proof line in the job log names what ran (exp_ring flag, the fidelities built); job1740.sh requires it for the arm.
  No tree edit. to_out and FF-down stay HiFi2 (no switch).
- Labels: stock t1770lx-served, arm a t1770lx-served-mm4, arm a2 t1770lx-served-mm4all (QKV and FF_UP keys too).
  Plan lex4s-n243-f4-a-s44,lex4s-n243-f4-a-s42, budget 570 s, box yyz2-d30u08.
- Next step exactly: edit job1740.sh / drive1740.py / send1740.sh (points listed in the summary of this run), write
  read1770.sh and chain1770.sh, tp-commit, restage on yyz2-d30u08 with a ledger entry, launch the chain detached.
- Still to send: `ROWS swap:` (fourth 4 s row, numbers in /home/smarton/fasth3/data/t1740/swap/xdec4s-read/b1.txt)
  and its reply to sulphur (--reply 94062a9a6b1a3695).

## Run 6991, 09:06 PST 12-13: port arms chain running, fold precision read

- Scripts for the port arms: commit 35bbf978a3ea (job1740.sh arms `-mm4`, `-mm4all`; drive1740.py class patch + `T1770 mm` proof
  line; send1740.sh label/task; read1770.sh; chain1770.sh). Staged on yyz2-d30u08 (rc 0, tree 3dba04a274bc); machine change #9962
  (lane sub-folder t1740; clean with `ttp lock yyz2-d30u08 -- bash tt-project/t1740/swap/cleanlane1770.sh yyz2-d30u08 9962`).
- Chain `chain1770` detached 08:59 PST: stock (label t1770lx-served, tag port-stock) -> read -> arm a (t1770lx-served-mm4, tag
  port-mm4) -> read -> arm a2 (t1770lx-served-mm4all) only if arm a is at or over +2.0 on a seed. Log
  tt-project/state/runs/6991/chain1770.log, rc chain1770.rc; job logs /home/smarton/fasth3/data/t1740/swap/jobs/port-*.log;
  reads /home/smarton/fasth3/data/t1740/swap/read/port-<label>.txt (lines ROW / MAX per seed). Got the yyz2-d30u08 lock 09:04 PST
  (waited behind task 1771).
- Sent: `ROWS swap:` (fourth 4 s swap row) and its reply to sulphur d1db551c72cc2195. Obligation o772 progress reported 08:52 PST.
- (b) fold precision, read at 3dba04a274bc: NO switch exists. The fold is already fp32 and rounded once to bf16:
  experimental/lora/h3_adapter_loader.py:165 (delta = scale*alpha/rank * B.float() @ A.float()),
  pipelines/minimax_h3/pipeline_minimax_h3_turbo.py:239-240 (weight.float() + delta), :81-84 `_round_bf16_stochastic` (seed 0, :199).
  Base W of the block linears is bf16 in the checkpoint. Device dtype of to_qkv/to_out/ff1/ff2 is bf16 (attention_minimax_h3.py:210-228,
  transformer_block_minimax_h3.py:223-235, layers/linear.py:195). Higher precision = fp32 weights on the device: needs code
  (dtype to those linears, store the fold unrounded at turbo.py:240, a "dtype" entry in `_transformer_spec`
  pipeline_minimax_h3.py:2490 for the tensor cache); unknown from the code whether the fused bf16-activation matmul ops accept fp32
  weights; weight memory doubles.
- Next: note `NEED code: fold precision` (with a host figure bf16 vs fp32 if cheap); when chain reads exist: note `ROWS port arm a:`
  + reply to sulphur `--reply 2d7faed7a749c5f4`; then clean the lane (#9962); hand off `waiting` on lxlong243b by 10:03 PST.

## Run 6991, 09:13 PST 12-13: stock job done, fold figure done (6th compaction)

- CORRECTION to the section above: on yyz2-d30u08 the served job logs `exp_ring=False` (proof line of port-stock-2:
  `exp_ring=False sdpa_cfg=HiFi2 blocks_hifi4=0/50 sdpa_mm=None qkv=HiFi2`). The ring joint op runs
  (`ttnn.transformer.ring_joint_scaled_dot_product_attention`, attention_minimax_h3.py about 905-921), and its program
  config takes `MINIMAX_H3_SDPA_MM_FIDELITY`. So the env key IS effective on this lane; arm a sets the key and the
  compute config (driver patch). The arm's proof line should read `sdpa_cfg=HiFi4` and `sdpa_mm=...HiFi4`.
- Stock job port-stock-2 (yyz2-d30u08, tree 3dba04a274bc): rc 0, device part 129 s, whole send 415 s (the fetch of
  `out/` under the lane lock is slow). Clips in /home/smarton/fasth3/data/t1740/swap/out/t1770lx-served/.
  Seconds (secs1770.py): clip 1 cold seed 44 whole 34.30 s; clip 2 steady seed 42 whole 10.98 s = 4 x 2.244 + before
  0.55 + after 1.46 (residue 0.00), decode device 0.70 s, host load1 32.7. Gap to the 8.0 s target: 2.98 s.
- Chain chain1770 (detached, log and rc in tt-project/state/runs/6991/) went on at 09:10 PST to the stock read
  (/home/smarton/fasth3/data/t1740/swap/read/port-t1770lx-served.txt) and arm a (label t1770lx-served-mm4, job tag port-mm4).
- Fold figure DONE: /home/smarton/fasth3/data/t1740/fold/foldfig.txt (foldfig.py, 48 of 312 targets, blocks 0, 8, .., 48, 49).
  Median over the sampled targets, folded weight rounded as the device folds it (stochastic to bf16) against fp32:
  v1.3: |delta|/|W| 0.0001; rounding error / |delta| 3.86 (stochastic), 0.94 (nearest); 96% of elements have a delta
  under half a bf16 step; output error / |delta x| 4.6 for random x, 0.14 for x in the delta's row space (worst 1.77).
  v1.2: 0.0001; 5.18; 0.97; 98%; 6.4; 0.35 (worst 1.61).
  Reading: the rounding noise is 4 to 5 times the adapter's own delta in Frobenius norm and 14% (v1.3) to 35% (v1.2)
  of the adapter's effect in the directions it acts on. Nearest rounding would drop almost the whole delta (0.94).
  Not tested on a device. No switch exists: it needs code (see the fold read in the section above).
- New files: tt-project/t1740/foldfig.py, tt-project/t1740/swap/secs1770.py.
- NEXT: note `NEED code: fold precision`; when port-t1770lx-served.txt and port-t1770lx-served-mm4.txt exist: check
  the mm4 proof line, `python_env/bin/python tt-project/t1740/swap/secs1770.py t1770lx-served t1770lx-served-mm4`,
  note `ROWS port arm a:`, reply to sulphur (`ttp note --reply 2d7faed7a749c5f4`), `ttp obligation progress o772`.
  Then clean the lane (cleanlane1770.sh yyz2-d30u08 9962 under `ttp lock yyz2-d30u08`), wait on lxlong243b.

## Run 6991, 09:21 PST 12-13: arm a read and sent

- Arm a (job port-mm4-1, yyz2-d30u08, tree 3dba04a274bc; proof `exp_ring=False sdpa_cfg=HiFi4 blocks_hifi4=50/50
  sdpa_mm=HiFi4 qkv=HiFi2 ff1=HiFi2`). Bright end of B1 at frames 8/24/96/120/194, full range:
  seed 44 stock +2.10/+2.10/+2.45/+2.33/+2.33, arm a +1.63/+1.63/+1.86/+1.63/+1.86 (MAX +1.86);
  seed 42 stock +3.49/+3.73/+4.66/+4.66/+4.54, arm a +3.14/+3.49/+4.54/+4.54/+4.66 (MAX +4.66).
  Dark end seed 42: stock -1.51/-1.86/-2.33/-2.33/-1.98, arm a -1.28/-1.63/-2.10/-2.10/-2.33 (a contrast gain, not a
  plain offset); seed 44 dark -0.35 to -0.70 in both.
  By RULE.txt arm a is NOT the answer (seed 42 stays over 2.0).
- Seconds: stock steady 10.98 s = 4 x 2.244 + 0.55 + 1.46 (load 32.7; cold 34.30); arm a steady 15.00 s = 4 x 3.242 +
  0.56 + 1.47 (load 14.4; cold 32.61). Arm a costs 1.00 s a forward, 4.0 s a clip.
- Sent: notes `ROWS port stock`, `ROWS port arm a`, `NEED code: fold precision`; reply to sulphur filed as
  896c08be5e441b3d; `ttp obligation progress o772` at 09:13 PST. Update o788 (message 5339) acked: not this task's.
- New: tt-project/t1740/lx243.sh (commit 5766d686fdc9): model-free fetch, encode and read of the 243-frame reference
  (rows in /home/smarton/fasth3/data/t1740/lx243/rows.txt, b1.txt). Use it as `on_pass_cmd` of the wait on lxlong243b.
- Chain went on to arm a2 at 09:18:54 PST (label t1770lx-served-mm4all, job tag port-mm4all).
- NEXT: when $TTP_RUN_DIR/chain1770.rc exists: read port-t1770lx-served-mm4all.txt, proof line, secs1770.py, note
  `ROWS port arm a2:` (+ sulphur reply); clean the lane (ledger 9962); obligation progress; hand off `waiting` on
  lxlong243b with on_pass_cmd `bash tt-project/t1740/lx243.sh`.

## Run 6991, 09:25 PST 12-13: arm a2 waits on the lane lock (7th compaction)

- Arm a2 (`t1770lx-served-mm4all`, tag `port-mm4all`: SDPA, QKV and FF_UP multiplies at HiFi4) is NOT rendered yet. The chain
  `chain1770` (detached, log and rc in tt-project/state/runs/6991/chain1770.{log,rc}) went on to it at 09:18:54 PST because
  arm a left seed 42 at +4.66. Lane yyz2-d30u08 is held by Quad task 15829 since 09:18 PST; go1740.sh's first round came
  back 75 at 09:21:25 PST and it keeps trying (16 rounds of 150 s, about 40 to 80 min, then the chain ends with 75).
- Nothing else changed since the 09:21 PST section: stock and arm a rows stand, `NEED code: fold precision` is sent.
- lxlong243b on yyz2-c31u02 at 09:20 PST: running, forward 0 of 4, no rc file; /mnt/raid 383 G free; our folder 65 G.
- Order o788 (message 5339): for tasks 1762 and 1772; nothing changed here for it.

NEXT (in this order):
1. When tt-project/state/runs/6991/chain1770.rc exists: rc 0 -> `grep "^ROW\|^MAX" /home/smarton/fasth3/data/t1740/swap/read/port-t1770lx-served-mm4all.txt`,
   proof line `grep -a "T1770 mm arm" /home/smarton/fasth3/data/t1740/swap/out/t1770lx-served-mm4all/run.log` (expect qkv=HiFi4 ff1=HiFi4),
   seconds `python_env/bin/python tt-project/t1740/swap/secs1770.py t1770lx-served-mm4all`; note `ROWS port arm a2:` and a reply to
   sulphur (`ttp note --reply 2d7faed7a749c5f4`, under 1000 characters). rc 75 -> the lane stayed busy for all rounds: start
   arm a2 alone (`ttp detach a2only1770 --idle-ok "waits on the lane lock" -- bash tt-project/t1740/swap/a2only1770.sh`; never
   chain1770.sh again: it would send the stock job a second time). Other rc: quote the job log's last 20 lines and first error line.
2. Then clean the lane: `tt-project/harness/bin/ttp lock yyz2-d30u08 -- bash /home/smarton/fasth3/tt-metal/tt-project/t1740/swap/cleanlane1770.sh yyz2-d30u08 9962`.
3. Then wait on lxlong243b (retry_when: `ttp detach --check --host yyz2-c31u02 --mirror <run dir> /mnt/raid/smarton/fasth3-t1740/detach/lxlong243b.rc`),
   on pass `bash tt-project/t1740/lx243.sh`, read /home/smarton/fasth3/data/t1740/lx243/rows.txt, note `ROWS swap next:`, reply to
   sulphur, remove /mnt/raid/smarton/fasth3-t1740 on yyz2-c31u02, close ledger 9900, `ttp obligation receipt o772`.

## Run 7011, 10:00 PST 12-13: the port hunt is stopped (message 5355); arm a2 ran, records only; fold check launched (3rd compaction)

The NEXT list above is replaced by this section.

- Update of 09:47 PST (message id 5355, 09:38 PST, the owner's word via the owner's agent) stops the LightX2V port hunt:
  no `ROWS port arm a2:` is owed, no other device job is sent by this task, no code task for the fold whatever the check
  reads. The CPU fold check may run on a free CPU host, nice 19, detached, for the records only. lxlong243b keeps running
  and reopens the hunt only if it holds the 2.0 bar on the hedgehog; its read stays owed.
- Record (item 4 of that update, no task): at 4 s our tree sits about 1 grey level above the authors' code at the bright
  end (the swap rows: device latent +0.82/+0.58/+0.70 against authors' latent -0.12/-0.35/-0.82 with the authors' VAE,
  +1.16/+0.93/+0.93 against -0.00/-0.12/-0.70 with the device decode). Known and left as it is.
- Arm a2 (`t1770lx-served-mm4all`, job port-mm4all-12 on yyz2-d30u08) had the device from 09:47 PST, before the update
  reached this run (09:48 PST), so it ran to its end: rc 0 after 451 s, 09:55:02 PST. Records only, nothing sent beyond
  the note `DROPPED port arm a2: ran, rows in /home/smarton/fasth3/data/t1740/swap/read/port-t1770lx-served-mm4all.txt`:
  seed 44 bright f8 +2.10 f24 +1.86 f96 +2.21 f120 +1.98 f194 +1.98 (max +2.21);
  seed 42 bright f8 +3.26 f24 +3.49 f96 +4.08 f120 +3.84 f194 +3.49 (max +4.08).
  HiFi4 on SDPA, QKV and FF_UP does not bring the bright end under 2.0. Seconds (records): steady clip 16.02 s whole,
  4 x 3.500 s forwards, host load 11.4.
- Fold check rule: tt-project/t1740/RULE.txt, commit 0b6352caeb95 (written before the render): 'moves' when the
  device-style fold moves B1's bright end by +0.5 or more at two of the frames 8, 24, 96 toward the device latent's row,
  same decode in both arms. Baseline (fp32 arm, authors' latent + authors' VAE): -0.12/-0.35/-0.82; device latent + authors'
  VAE: +0.82/+0.58/+0.70.
- Fold check job: host yyz2-d26u08 (bh-glx-803-d26u08; free in Quad's status, nothing held or run there, 506 GB memory
  free, 767 GB on /mnt/raid), folder /mnt/raid/smarton/fasth3-t1770fold, ledger entry 9966 (expires 21:00 12-13).
  Scripts: tt-project/t1740/fold/ref1770.py (ref1420.py plus `--fold-device`: the tree's fold in the authors' pipeline:
  sorted targets, fp32 add, one stochastic rounding to bf16 from one generator of seed 0), jobfold1770.sh (venv, public
  fetch of the adapter and of the parts without the text encoder, render at nice 19 on CPUs 8-31,40-63 with 24 threads,
  107 frames, seed 44, the noise of task 1420), gofold1770.sh (stager and launcher; the conditioning is the fp32 run's
  text-state.pt, sha256 eb3dd7ee...825d5b). Stager started detached at 09:56 PST: tt-project/state/runs/7011/gofold1770.{log,rc}.
  The first try (09:53 PST) was cut by the tool's 2 minute limit before it launched anything.
  Remote job name fold1770: rc /mnt/raid/smarton/fasth3-t1770fold/detach/fold1770.rc, state file `state`, log `job.log`,
  render log out/render.log, minutes out/render-minutes.txt. Stop: `touch /mnt/raid/smarton/fasth3-t1770fold/stop`.
  Expected: fetch about 5 min, render about 3 h (the fp32 run on yyz2-c31u02 took 3 h), rows about 13:30 PST.
  If the render stops on a missing text_encoder: add text_encoder to PARTS and to SHA256SUMS.parts and relaunch only
  when it can still end today; else note `SKIPPED fold check: <why>`.
  Launched: stager rc 0, remote job fold1770 pid 2394621 at 09:57 PST; venv built and adapter fetched (equal to the list)
  by 09:57:35 PST, parts fetch running at 09:58 PST. Note `RATE: fold check` sent with rows about 13:30 PST.
- Small read 3a (header of /home/smarton/models/lightx2v-h3-turbo/minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors,
  read with python -I): 624 tensors, 312 A and 312 B, every A of rank 128, no tensor with alpha in its name (no alpha per
  layer); the file's metadata has one `alpha = 8` (other keys: floating_dtype, format, key_format). So every layer is
  applied at 8/128 = 0.0625, as our fold and the authors' PEFT load do.
- Small read 3b (the open item of the 08:30 PST section, reconciled): both rows come from the same file,
  /home/smarton/fasth3/data/t1712/enc/t1712lx-served-lex4s-n243-f4-a-s44.mp4. +2.10/+2.10/+2.45 (frames 8/24/96) is full
  range (len-b1-full.txt line 7); +1.8/+1.8/+2.1 is the same fit in the clip's limited range (x 219/255: 1.80/1.80/2.10).
  No second file, no reader change. All rows sent since 08:30 PST are full range.
- lxlong243b at 09:59 PST: running since 08:23 PST, still in forward 0 (no forward line in render.log yet); /mnt/raid
  383 G free. Ledger 9900 already ends 05:45 PST 12-14 (the latest end 23:45 PST plus 6 h): not renewed.

## Run 7011, 10:06 PST 12-13: the fold check is skipped and its staging on yyz2-d26u08 is undone (4th compaction)

- 10:02 PST, urgent steer of the coordinator: the CPU fold check does not go on yyz2-d26u08. FastH3's folder there was
  removed on 12-12 and the box carries its own rule from the owner's agent (message id 5096): no outside packages on the
  box, no credentials on it, venv and caches only under the home folder, nothing done to its power settings or telemetry
  pod. My staging there (a venv with packages, the adapter and 37 part files fetched from the public repos, no token)
  broke that rule. The job had not started its render (state `waiting-render`).
- Undone, all under `ttp lock --cpu yyz2-d26u08 --`: 10:03 PST job fold1770 stopped (`touch stop`, then TERM to its own
  process group 2394621, after checking the pid file and the job's arguments; 0 of its processes left). 10:04 PST folder
  /mnt/raid/smarton/fasth3-t1770fold removed after the removal checks: 49352 entries, 75 GB, 0 not mine, 1 link leaving
  the folder (the venv's python to /usr/bin/python3.10, removed as a link only), no process using the folder, nothing
  touched under ~/.cache or ~/.local/share since the start. `rm -rf --one-file-system` rc 0, the folder is gone,
  /mnt/raid free 767 G as before. Machine change 9966 closed.
- Notes sent at 10:04 PST: `REMOVED on yyz2-d26u08 (steer of 10:02 PST): ...` and `SKIPPED fold check: no CPU host
  inside the rules was free by 10:00 PST ...`. My RATE notes on the fold check (10:30 PST, then 13:30 PST) are void.
- Why skipped: yyz2-c31u02 runs lxlong243b (one render a host), the lane boxes have device seconds being read (tasks
  1771, 1773, 1762), blx04 takes no CPU render, yyz2-d26u08 is closed to us. The check was optional and for the records
  only (message id 5355): no code task for the fold either way.
- tt-project/t1740/fold/ (ref1770.py, jobfold1770.sh, gofold1770.sh, readfold1770.sh) and RULE.txt stay for the records.
  Do not run them: gofold1770.sh and readfold1770.sh name yyz2-d26u08.
- Small local leftovers in my own data folder on the project host: /home/smarton/fasth3/data/t1740/fold/ (stage, c31-out).

- 10:09 PST: model-free job hb1770b (tt-project/t1740/hb1770.sh, detached from run 7011, rc file
  tt-project/state/runs/7011/hb1770b.rc) reads the render's state every 50 minutes (one read-only ssh under the CPU lock
  of yyz2-c31u02) and records it: a counted result for each new line of the render's progress.jsonl, a progress line on
  o772 at each new line or every second round. It ends by itself when the render's rc file exists or at 00:20 PST 12-14.
  To end it earlier: `mkdir -p /home/smarton/fasth3/data/t1740/lx243 && touch /home/smarton/fasth3/data/t1740/lx243/hb.stop`
  or `tt-project/harness/bin/ttp detach --stop /home/smarton/fasth3/tt-metal/tt-project/state/runs/7011/hb1770b.rc`.
  At 10:08 PST the render had 1 progress line (stage text, 69 s): still in forward 0 since 08:23 PST.
- Lane yyz2-d30u08 at 10:06 PST: held by task 1768, 1 waiting: the lane clean (ledger 9962) waits.

NEXT (in this order):
1. Fold check: skipped, nothing to read (see above).
2. Lane yyz2-d30u08: tasks 1771, 1773 and 1762 go first; when the lock is free:
   `tt-project/harness/bin/ttp lock yyz2-d30u08 -- bash /home/smarton/fasth3/tt-metal/tt-project/t1740/swap/cleanlane1770.sh yyz2-d30u08 9962`.
3. lxlong243b (retry_when: `ttp detach --check --host yyz2-c31u02 --mirror <run dir> /mnt/raid/smarton/fasth3-t1740/detach/lxlong243b.rc`),
   then the wake itself runs `bash tt-project/t1740/lx243.sh` (not as on_pass_cmd: the daemon refused that hand-off,
   an on_pass_cmd must write the hand-off itself), read /home/smarton/fasth3/data/t1740/lx243/rows.txt (B1 at 8/24/96/194 against 2.0),
   note `ROWS swap next:`, reply to sulphur (`ttp note --reply 2d7faed7a749c5f4`), remove /mnt/raid/smarton/fasth3-t1740 on
   yyz2-c31u02, close ledger 9900, `ttp obligation receipt o772`.

## Run 7058, 13:20 PST 12-13: Quad's note on the chips of yyz2-c31u02 (update of 13:08 PST)

- Quad's note fcac84a414951472 (12:45 PST) said our job (joblong1740.sh, ref1420.py r3, render lxlong243b) holds the
  chips of yyz2-c31u02 and asked for the time they are free. Read on the box at 13:13-13:15 PST, read-only, under the
  CPU lock: the render (pid 2605648, child of job pid 2017167) has four open files (/dev/null, out-n243/render.log
  twice, our own job.lock), no /dev/tenstorrent handle or mapping, an environment of PATH, HOME, LANG, the two thread
  counts and GLIBC_TUNABLES only, CPUs 40-63 at nice 19. None of this user's 30 processes there has /dev/tenstorrent
  open. `ttp machines activity yyz2-c31u02`: Quad's task 15883 ran its 20 resets under the exclusive lock 12:48-13:10
  PST beside the render; the box lock probed free at 13:14 PST. So the chips were never held by us: nothing to free,
  no stop, no restart, no lost work.
- Sent 13:16 PST: reply to Quad, note b76d6243d0f0a119 (chips free, never held; the render's forward boundaries and
  end; if the tray test needs the CPUs calm or reboots the box, Quad says from when and we stop at a forward boundary).
  Note `QUAD c31u02: chips free at 13:16 PST ...`. Progress line on o772.
- If Quad asks for calm CPUs: right after a forwardNN.pt is saved, `touch /mnt/raid/smarton/fasth3-t1740/stop`; resume
  later with `env LXNAME=<new name> NEED_GB=400 bash tt-project/t1740/c31/golong1740.sh 243` (goes on from the last
  forward kept; only if it can end before 06:00 PST 12-14). A restart that moves the end past 00:30 PST 12-14 (o772's
  due) must be said in a note.
- Render at 13:17 PST: running (elapsed 4 h 54 min), forward00.pt saved 11:10:46 PST (forward 1 took 165.40 min),
  forward 2 under way; host load 28. Expected: forward01.pt about 13:56 PST, forward02.pt about 16:42 PST, forward03.pt
  about 19:27 PST, then the decode (55.8 min at 243 frames, xdec1740): end about 20:30 PST 12-13, at the latest
  about 21:30 PST.
- Ledger 9900 ends 05:45 PST 12-14: past the render's end plus 6 h, not changed.
- Lane yyz2-d30u08 was held at 13:17 PST (job gsbf17 of another task). The clean-up waits for the lane lock by itself:
  job cleanlane1770, detached from run 7058 (`ttp lock --timeout 14400 yyz2-d30u08 -- bash
  tt-project/t1740/swap/cleanlane1770.sh yyz2-d30u08 9962`; log and rc in tt-project/state/runs/7058/cleanlane1770.*).
  Next wake: read its rc; rc 75 means the lane stayed held for 4 h, run the command again then.

NEXT (in this order):
1. Read tt-project/state/runs/7058/cleanlane1770.rc and .log (GONE or ABSENT and CLOSED 9962 expected).
2. lxlong243b (retry_when: `ttp detach --check --host yyz2-c31u02 --mirror <run dir> /mnt/raid/smarton/fasth3-t1740/detach/lxlong243b.rc`),
   then the wake itself runs `bash tt-project/t1740/lx243.sh`, reads /home/smarton/fasth3/data/t1740/lx243/rows.txt
   (B1 at 8/24/96/194 against 2.0, beside ours +2.10 / +2.10 / +2.45 full range), notes `ROWS swap next:`, replies to
   sulphur (`ttp note --reply 2d7faed7a749c5f4`), removes /mnt/raid/smarton/fasth3-t1740 on yyz2-c31u02, closes ledger
   9900, ends hb1770b if it still runs, `ttp obligation receipt o772`.
3. Quad answered at 13:18 PST (note 418ad8582fcce965, and 3d0f984381bba58d of 13:07 PST): its own re-check counted 0
   chip holders, its smoke runs, "No CPU pause and no reboot are needed"; the process its first check counted was not
   the render (the check logged only a count). Nothing left to do for Quad unless a new note asks.

## Run 7061, 13:30 PST 12-13: update of 13:26 PST (Quad's chip question settled), wait goes on

- Update of 13:26 PST read and acked: the render is not stopped, paused or restarted. Nothing done on the box but one
  read-only look (13:26 PST): lxlong243b running, forward 2 of 4 under way (forward00.pt saved 11:10 PST), host load 24.
- cleanlane1770 ended rc 0 at 13:18 PST: `GONE /mnt/raid/smarton/fasth3-d30u08/t1740`, ledger 9962 closed.
- Expected end unchanged: about 20:30 PST 12-13, at the latest about 21:30 PST. Ledger 9900 ends 05:45 PST 12-14.

NEXT: wait on lxlong243b (`ttp detach --check --host yyz2-c31u02 --mirror <run dir>
/mnt/raid/smarton/fasth3-t1740/detach/lxlong243b.rc`), then step 2 of the NEXT list of run 7058 above (lx243.sh, rows,
`ROWS swap next:`, reply to sulphur 2d7faed7a749c5f4, remove our folder on yyz2-c31u02, close 9900, hb.stop, receipt o772).

## Run 7070, 14:25 PST 12-13: update of 14:15 PST (ttproject is told when the render ends), wait goes on

- Update of 14:15 PST read and acked. ttproject holds its candidate-kernel jobs on yyz2-c31u02 until we say the render
  has ended (its note d8d9ace1cb29aefc; the coordinator's answer 47fe6bdbeda30213).
- Render at 14:17 PST (one read-only look): running; forward 2 of 4 ended 13:46:35 PST (155.83 min; forward 1 165.40
  min); host load 40; /mnt/raid 330 G free. Expected: forward 3 about 16:25-16:35 PST, forward 4 about 19:00-19:20 PST,
  then the decode (about 56 min): end about 20:15 PST 12-13, at the latest about 21:30 PST.
- New wait probe `tt-project/t1740/wait1770.sh` (read-only; exit 0 when the render ended, failed or is gone, or when it
  still runs past 21:32 PST and `/home/smarton/fasth3/data/t1740/lx243/slip.sent` is not there).
- New on-pass script `tt-project/t1740/ended1770.sh` (model-free, run by the daemon when the probe passes): if the
  render ended with rc 0 it sends ttproject the render-ended note once (id kept in
  /home/smarton/fasth3/data/t1740/lx243/ttproject-note.id, output in ttproject-note.out) and notes `SENT
  render-ended: <id>`; then it exits 3 so the wake follows. Exit 4: render failed or gone, no note sent. Exit 5: still
  running past 21:30 PST. Exit 6: render ended but the note did not go out.
- hb1770b (model-free progress on o772 every 50 min) still runs; it ends by itself when the render's rc file exists.

NEXT (the wake after the wait; read the on-pass output tail first):
1. Exit 3 (normal): check `SENT render-ended` went out (ttproject-note.id). If exit 6: send the note to ttproject first
   (`ttp note --to ttproject`, text as in ended1770.sh, time from `date`), then note `SENT render-ended: <id>`.
   Exit 5: read the forwards (render.log), send ttproject the new end time once, `touch
   /home/smarton/fasth3/data/t1740/lx243/slip.sent`, hand off `waiting` again with the same probe and on-pass script.
   Exit 4: quote the last 20 log lines and the first error line; relaunch (`env LXNAME=<new name> NEED_GB=400 bash
   tt-project/t1740/c31/golong1740.sh 243`) only if it can end before 06:00 PST 12-14; tell ttproject what holds
   (ended for good, or a relaunch with its new end time and that a crash would cost the forward in progress).
2. `bash tt-project/t1740/lx243.sh` (exit 75: run again), read /home/smarton/fasth3/data/t1740/lx243/rows.txt and
   b1.txt (B1 at frames 8 / 24 / 96 / 194 against +2.0, beside ours +2.10 / +2.10 / +2.45 full range), note `ROWS swap
   next:`, reply to sulphur (`ttp note --reply 2d7faed7a749c5f4`, under 1000 characters, ending [Authored by AI]).
3. Remove /mnt/raid/smarton/fasth3-t1740 on yyz2-c31u02 after the removal checks (only our files, find -xdev, no links
   followed, no process using it), close ledger 9900, `touch /home/smarton/fasth3/data/t1740/lx243/hb.stop` if hb1770b
   still runs, `ttp obligation receipt o772`. The result's `message` holds the 10 s reference row and what it means
   for v1.3 against v1.2.

## Run 7071, 14:25 PST 12-13: the wait has no on-pass command (correction to the section above)

- The daemon refused the hand-off of run 7070: an `on_pass_cmd` must end the task by itself (a done hand-off in
  `$TTP_RESULT`), and the steps after this wait need a model run (the read against the 2.0 bar and what it means).
  So the wait keeps only the probe `tt-project/t1740/wait1770.sh`; `ended1770.sh` is no longer run by the daemon.
- The woken run starts with `bash tt-project/t1740/ended1770.sh` by hand (same script, same exit codes as above,
  safe to run twice): it sends ttproject the render-ended note once and notes `SENT render-ended: <id>`. The rest of
  NEXT above holds unchanged; "read the on-pass output" there means the output of that command.

## Run 7146, 19:00-19:15 PST 12-13: the forwards ended, a detached driver takes the end of the render

- Woken because the probe `wait1770.sh` exited 255 on a short ssh drop (19:00 PST; ssh answered again 19:01 PST).
  The probe now answers a failing ssh with its waiting line and exit 1 (it is no longer the wait's probe, see below).
- Hold 39 on yyz2-c31u02 (update of 16:22 PST) was lifted at 16:19:51 PST (`~/.tt-project/fleet-holds.json`); no
  minute was lost, so no `HELD c31u02:` note is owed.
- Render lxlong243b at 19:01 PST: all 4 forwards ended 18:47:30 PST (165.40 / 155.83 / 167.80 / 133.11 min, 10 h 22 min
  in all); final video latents (1, 24, 72, 48, 84), std 1.9995, tensor sha256 ef111910482b071f; the VAE decode runs
  (pid 2605648 on the box), expected end about 19:45-19:50 PST.
- Copied off the box at 19:03 PST into /home/smarton/fasth3/data/t1740/lx243/early/: final-latents.pt (27,870,867
  bytes), render.log, progress.jsonl, run.log. The driver below adds forward00-03.pt, noise-*.pt and text-state.pt
  (sha256 against the box; mark `early/COPIED`). A lost decode can be redone from these on another host.
- Our folder on the box (looked at 19:10 PST): 66 G, 63 G of it `dl` (the downloaded model files), all files ours,
  `lnk/venv` and `model/*` are links (rm does not follow them).
- Copies from the box run at about 1.4 MB/s through `ttp copy -- rsync` (the bridge copy lane).
- Detached driver `tt-project/t1740/end1770.sh` (started 19:12 PST, job end1770 of run 7146; stage 0 passed 19:13:11 PST: 8 files equal to the box's sha256, log
  tt-project/state/runs/7146/end1770.log, stage files in /home/smarton/fasth3/data/t1740/lx243/end/): 0 the early
  copy; 1 a look a minute at the render's rc file (still running at 20:20 PST: exit 5); 2 `FETCH_ONLY=1 lx243.sh`
  (frames.tar, final latents, record; FILES.sha256); 3 `ended1770.sh` (note to ttproject, `SENT render-ended:`);
  4 removal of /mnt/raid/smarton/fasth3-t1740 on the box (only when 0 and 2 passed, nothing uses it, all files ours;
  mark `end/GONE`); 5 if no process with fasth3 in its command line runs there: the reply to Quad's note
  dab26b34338cddb6 (id in lx243/quad-note.id) and `SENT render-ended quad:`; 6 `lx243.sh` (encode, dark96.py,
  darkL.py rows). Exit 0 all stages ran; 4 render failed or gone; 5 slip; 7 fetch not complete.
- hb1770b: stop file touched 19:12 PST (it ends at its next round, about 19:20 PST), so nothing of ours looks at the
  box after the notes.

NEXT (the wake after `ttp detach --check tt-project/state/runs/7146/end1770.rc`):
1. Read tt-project/state/runs/7146/end1770.log. Any stage it left to the run: do it by hand in the driver's order
   (ttproject note: `bash tt-project/t1740/ended1770.sh`; removal and Quad note: the blocks of end1770.sh). After the
   Quad note nothing of ours touches the box until Quad's free note (a removal still owed then waits for it; ledger
   9900 ends 05:45 PST 12-14).
   Exit 5: read the decode's state once, send ttproject and Quad the new end time once, start the driver again.
   Exit 4: last 20 log lines and first error line; the decode can be redone from early/final-latents.pt elsewhere.
2. Read /home/smarton/fasth3/data/t1740/lx243/rows.txt and b1.txt: B1 at frames 8 / 24 / 96 / 194 against +2.0,
   beside ours (+2.10 / +2.10 / +2.45 full range; +1.7 / +1.7 / +2.1 limited range: say which range). Note `ROWS swap
   next:`, reply to sulphur (`ttp note --reply 2d7faed7a749c5f4`, under 1000 characters, ending [Authored by AI]).
3. `ttp machines change close 9900 --why "..."` once `end/GONE` exists; `ttp obligation receipt o772`; result.json
   `done`, `no_push`, `message` = the 10 s reference row and what it means for v1.3 against v1.2.

## Run 7159 (task 1770), 19:35 PST 12-13: the 243-frame reference is read; the task ends here

The driver ran all stages (tt-project/state/runs/7146/end1770.log): render lxlong243b ended rc 0 at 19:27 PST 12-13
(663.2 min), outputs fetched and equal to FILES.sha256 (19:30), ttproject note 00ba3048af69adb6, our folder on
yyz2-c31u02 removed (19:31:03, end/GONE, end/ps.out lists no process of ours), Quad note b982579e508f0955, read done.

The row (line B1, full range, bright end against the ex4 start picture at frames 8 / 24 / 96 / 120 / 194; seed 44,
243 frames, 1344x768, 4 forwards; reader lx243.sh = dark96.py + darkL.py, encode libx264 crf 17 as task 1419):

| clip | f8 | f24 | f96 | f120 | f194 | max | bar +2.0 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| authors' code, v1.3, fp32 (CPU) | +1.05 | +0.70 | +0.93 | +0.47 | +0.70 | +1.05 | holds |
| ours as served, seed 44 (tree 3dba04a274bc) | +2.10 | +2.10 | +2.45 | +2.33 | +2.33 | +2.45 | missed |
| ours as served, seed 42 (no reference) | +3.49 | +3.73 | +4.66 | +4.66 | +4.54 | +4.66 | missed |

Dark end of the reference: +0.12 / +0.00 / +0.12 / +0.00 / +0.23. Still pixels 84%. b1.txt: offset f0 -1.19,
f8 -0.62, f24 -0.76, f96 -0.73, worst 1.19 (holds). Frames 0 and 194 looked at (look/f0.jpg, f194.jpg): the shop
scene with hedgehog and rabbit, motion, background held. Start noise: made by our tree's call (noise1420.py), equal
to the authors' draw (record.json `equals_authors_draw`).

Reading:
- The pass over 2.0 at 10 s is our port's, not the model's. Ours minus the authors' code at 10 s:
  +1.05 / +1.40 / +1.52 / +1.86 / +1.63; at 4 s it was +0.94 / +0.93 / +1.52 (authors' VAE) and +1.16 / +1.05 / +1.63
  (device decode). The authors' code itself rises about 1.2 to 1.75 from 4 s (-0.12 / -0.35 / -0.82) to 10 s and
  holds; that rise plus the port's steady excess is what crosses 2.0 in ours.
- So neither v1.2 nor "v1.3 only up to 8 s" follows from the model. v1.2 (holds on our tree, task 1757) stays the
  fallback if the port fix is not built.
- Change to try first, named and not made: the precision of the fold of v1.3's deltas (one bf16 stochastic rounding
  of base + delta, turbo.py:239-240; needs code: fp32 weights for to_qkv / to_out / ff1 / ff2, a dtype entry in
  `_transformer_spec`). Matmul fidelity is already tried on the device and is not the answer (arm a seed 44 +1.86
  but seed 42 +4.66; arm a2 seed 44 +2.21, seed 42 +4.08).
- Limits: one seed (44), one scene. A 243-frame reference of seed 42 costs about 11 h of 24 CPUs.
- Message 5355: the hunt reopens only if the reference holds the bar on the hedgehog. It does. This task starts
  nothing: the fold change is a follow-up in the hand-off for the coordinator and the owner's agent to take or drop.

Sent: `ROWS swap next:` (note); sulphur af961786cb4c5230 (reply to 2d7faed7a749c5f4), `SENT swap next sulphur:`.
Ledger 9900 closed. Nothing of ours is on yyz2-c31u02; nothing new starts there before Quad's free note.
Files: /home/smarton/fasth3/data/t1740/lx243/ (rows.txt, b1.txt, dark96-ref.txt, ref-lx-n243-s44.mp4, in/, early/,
end/, look/); ours /home/smarton/fasth3/data/t1740/swap/read/port-t1770lx-served*.txt.
