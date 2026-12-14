# Task 1870: constructed CPU reference for Flash first + last pictures with a voice

Prepared 2026-12-14 about 01:50 PST. Nothing here has been run: no render, no text encode, no copy to a box.
Always call the result a **constructed reference**, never "the authors' run".

## 1. Why it has to be constructed

The authors' release (github Video-Rebirth/hyperflow-h3-flash at dc67ea77, local copy
`/home/smarton/fasth3/data/t1446/src-gh-flash/repo`) has no first + last picture with a voice.

- Their command line refuses it: `src/hyperflow_h3_flash/cli.py:208-209`
  (`if args.references and args.image is not None: parser.error("--reference (ref2va) and --image (fl2va) select
  different workflows; pass one of them")`).
- Lifting that check alone gives nothing: the official Diffusers pipeline (0.40.0) picks the workflow by its inputs
  (`modular_blocks_minimax_h3.py:107-112, 162-167, 216-221, 593-598`): with `references` present it runs ref2va and
  never reads `image` / `last_image`.
- No path of their code puts a reference picture on a frame of the clip. fl2va
  (`before_denoise.py`, `build_packed_sequence`, from line 268) puts keyframes at the first / last frame but takes
  no references. ref2va (`before_denoise.py:560`, `build_ref2va_packed_sequence`) gives every picture reference its
  own slot on the clock ahead of the clip (`rotary_time += 1.0`), and the clip starts after those slots.

Our port (ltx-rt bd5ff4ccf50e, `packing_ref2va.py:311-322, 371-377`, field `anchor`) does something the authors'
code does not: an anchored picture takes no slot, its rows sit at the time of the clip's first frame ("first") or
at origin + span - 5/3 ("last"), with the clip's own frame grid. The time of "last" is the same formula the official
fl2va code uses.

## 2. What is run instead (the construction)

`ref1870.py` (copy of `tt-project/t1841/ref1841.py`) never calls the authors' `main()`, so the check at
cli.py:208-209 is not reached; their `reference_problem()` limits are still applied. It calls the official ref2va
pipeline with the authors' Flash transformer and blocks, as ref1841.py does, with

    references = [voice.wav, first.png, last.png]      (--reference voice.wav --anchor-first --anchor-last)
    reference_image_short_edge = 768                    (a 1344x768 picture stays as it is: 1008 rows)

Packed order `[text | voice 510 rows | first 1008 | last 1008 | target audio 810 | target video 72576]`, text
`"<Audio 1>: <Picture 1>: [picture] <Picture 2>: [picture] prompt"`: both are what our port makes for
`[picture anchor=first, picture anchor=last, audio]` (references.py sorts anchored pictures behind the others).

One thing is changed: the position ids the official layout function returns. The wrapper

1. calls the official function for all three references (row order, tags, counts stay theirs);
2. calls it again without the two pictures and copies the target rows' positions from that (the clip's clock no
   longer counts two picture slots);
3. sets the two pictures' rows to the first / last frame time above, with the clip's frame grid.

Everything else is the official ref2va code unchanged: text encoder, VAE encode of the pictures and the voice,
noise augment of the pictures, the Flash time plan, the transformer, the Euler step. The wrapper writes
`layout.json` and stops if a picture is not 1344x768 or not among the last references.

Checked here (in memory, nothing written): the constructed position ids are bit-equal to the port's own
`build_ref2va_packed_sequence` at bd5ff4ccf50e for `[voice, first, last]` in three sizes, among them 72 latent
frames at 48x84; the plain official layout is not equal. `noise1870.py` reproduces the three hashes task 1808's
device job recorded for this noise stream (video 86f4a49f..., audio 0373310f..., the two pictures d53b5df4...).

## 3. The case

- Prompt: key `ex4`, field `video_prompt` of `/home/smarton/fasth3/data/t1122/cases.json` (1215 chars, sha256
  f5588a0c...c085). Voice: `/home/smarton/fasth3/data/flash-voice-authors/in/voice/voice.wav` (e5c8efda...).
- Pictures (corrected 02:50 PST 12-14: the device job's, arm v6; they are now the defaults of `prep1870.sh`, FIRST= /
  LAST= name others, they must be 1344x768):
  `/home/smarton/fasth3/data/t1543/lxr-rfl/anchor-first.png` (sha256 ddf36130...) and
  `/home/smarton/fasth3/data/t1543/lxr-rfl/anchor-last.png` (049fa3e5...). The first version of this plan named
  `/home/smarton/fasth3/data/flash-authors-ref/in/first.png` (fa775f75...) and `.../in/last.png` (b7ceefb8...): those
  are task 1792's pictures, NOT the device job's, and were not used. What was run: `CPU-REF-RUN.md`.
- 243 frames at 1344x768 = 72 latent frames of 48x84; 6-forward grid (sigma 1.0, 0.825217, 0.471725, ...), seed 42,
  float32, dense attention. Sequence about 78,000 tokens (the port counts 78,025).
- Start noise: one generator of seed 42, the two picture draws, then video, then sound (the port's
  `draw_request_latents`), written as condition.pt, condition2.pt, video.pt, audio.pt.
- Only forwards 1 and 2: `forward00.pt` (x, xa = start rows; v, va = forward 1), `forward01.pt` (x, xa = state after
  step 1 by the authors' own Euler step; v, va = forward 2). The render then leaves with exit 75; no decode.

## 4. Cost

| Part | Number | Source |
| --- | --- | --- |
| One forward, 24 cores, authors' size (88,300 tokens) | 212 s a block, 50 blocks, about 3.0 h; 72 GB RSS | `tt-project/t1841/NOTES.md` lines 287-289 (yyz2-d26u08, CPUs 8-31, nice 19) |
| One forward here (about 78,000 tokens) | about 2.3 to 2.7 h (scaled from the line above, between linear and square in tokens; not measured) | same; arm B (76,001 tokens, line 118) was only timed on a shared box: 312-350 s a block (lines 140, 209, 267, 293) |
| Two forwards on 24 free cores | about 5 to 5.5 h, start-up about 3 min | scaled |
| 107-frame clip, for comparison | 33 s a block, 26 min a forward | `tt-project/t1792/NOTES.md` line 125 |
| Text state, project host, 8 threads | about 5 to 15 min (estimate) | 846 s for the same two pictures and prompt as first+last (`flash-authors-ref/text-fl-s42/run.log`); 225 s for one 768 picture + voice (`flash-voice-authors/text-voice-s42-e768/run.log`) |
| Memory of the render | about 72 GB RSS; the job wants 200 GB available | t1841 NOTES line 287; `cpujob1870.sh` |
| Stage to copy | about 90 MB; back: 2 files of about 58 MB | sizes of noise and text state |

A text state for this request does not exist. Task 1792's (`/home/smarton/fasth3/data/flash-authors-ref/text-fl-s42`,
56 MB) has the same prompt and pictures but is a first+last (fl2va) state for 107 frames: no voice label, no
reference list. It cannot serve; `text1870.sh` makes a new one the way `text1841b.sh` did.

## 5. The box (one read-only look, 09:33 UTC = 01:33 PST 12-14)

yyz2-d26u08: `/home/smarton/fasth3-t1841` exists (38 GB) with venv, `q/flash/ref2va_bf16` (Flash reference
weights), `lane/models/minimax-h3` (vae, audio_vae, tokenizer, processor, both schedulers) and no text encoder.
Task 1841's render runs (pid 2620952, `ref1841.py`), expected to end 19:00-20:30 PST 12-14. 32 cores / 64 threads,
1-minute load 26.5, 470 GB memory available of 594, 505 GB disk free.

The render of 1841 holds CPUs 8-31, so only 8 cores are free now. Two ways:

- **Wait** (default: `CPUS=8-31 THREADS=24 WAIT_LANE=1320`): starts when 1841's render ends, result about
  00:00-02:00 PST 12-15.
- **Start at once on the free cores** (`CPUS=0-7,32-39 THREADS=16 WAIT_LANE=0`, if 32-39 are the second threads of
  cores 0-7; the log prints it): speed not measured, perhaps 7 to 8 h a forward, so about 15 h; it may slow 1841's
  render a little. Once 1841 ends, `touch /home/smarton/fasth3-t1870/stop` and a restart with the default moves it
  to 8-31 after the forward in progress.

## 6. Steps in order

All on the project host unless said. `D=/home/smarton/fasth3/data/flash-fl-voice-cpu-ref` (D1870= changes it).

1. `bash tt-project/t1870/prep1870.sh` (inputs, tree files by `git show`, noise; under a minute). Set `SHA=` to the
   commit the device job runs if it is not bd5ff4ccf50e.
2. `ttp detach --step none --cores 8 --mem-gb 200 text1870 -- bash tt-project/t1870/text1870.sh` (form of
   prep1792.sh's launch line). Check `$D/text-s42/TEXT-DONE` and the log's prompt sha256 f5588a0c87f713f7.
3. `bash tt-project/t1870/stage1870.sh` (stage in `$D/stage/fasth3-t1870`).
4. Copy (form of t1841 NOTES line 26; box ledger entry first):
   `ttp detach --step none --idle-ok "a file copy over the shared queue" copy1870 -- ttp copy -- rsync -a --partial
   $D/stage/fasth3-t1870/ yyz2-d26u08:/home/smarton/fasth3-t1870/`
5. Start on the box (form of t1841 NOTES line 95):
   `ttp detach --remote yyz2-d26u08 --dir /home/smarton/fasth3-t1870/detach upd1870 -- bash
   /home/smarton/fasth3-t1870/bin/upd26-1870.sh` (CPUS / THREADS / WAIT_LANE as in section 5).
   Heartbeat: `ref-flv-s42/run.log` and `progress.jsonl` every 4 blocks, `rows-flv.txt` per saved forward.
   Good end: `ref-flv-s42/FORWARDS-DONE`, `upd.rc` 0.
6. Bring back `forward00.pt forward01.pt layout.json run.log progress.jsonl FORWARDS.sha256` to `$D/ref-flv-s42/`.
7. Compare: `tt-project/harness/bin/fasth3-cpu /home/smarton/fasth3/data/t1124/venv-ref/bin/python -I
   tt-project/t1870/cmp1870.py --dev <device dump folder> --ref $D/ref-flv-s42 --out $D/cmp1870.json`.
   It prints the START rows line (noise and encoded pictures equal?), the time levels, and per forward
   `COS/L2` for video and audio target rows.

## 7. Open or risky

- `ref1870.py` has not run end to end (by order). Its option handling first runs in step 2; the layout change
  first runs on the box about 3 min after the render starts (it stops with a clear line if a check fails).
- The device job must be one pass at 1344x768 on the 6-forward grid, references
  `[picture anchor=first, picture anchor=last, audio]`, with no low-res first stage; else its forwards 1 and 2 are
  not these. Expected in its meta.json: 2016 picture rows, 510 voice rows, 72576 and 810 target rows.
- The device side differs by design as in task 1841: bf16 weights there, float32 here; its own text encode.
- Whether the port prepares an anchored picture exactly as the official code prepares a picture reference of the
  same size (resize, pixel scaling, noise augment at 0.999) is not proven by reading; the START line of
  `cmp1870.py` (the two pictures apart) shows it.
- Speed numbers for this size and for 16 threads on 8 cores are scaled, not measured.
- The job reads task 1841's venv and weights in place. If that folder is cleaned before the render starts, the
  set-up stops (exit 4 or 5).
