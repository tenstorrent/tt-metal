# Task 2011: Flash sparse schedule test (ltx-rt-mac note 301cc257529f9b3f, chat c3897f6, obligation o1081)

## CURRENT STATE, 16:28 PST 12-16 (run 8175): pilot read, held stage in line, VBench running. READ THIS FIRST
- Pilot: blx04 broker job 228 (16:07-16:10 PST), D, M234, N, NE on seed 42 all accepted. Box hours added (202 s).
- Read by the frozen rule (masks frozen 16:16:50 PST from the dense clip only; analyze2011.py constants unchanged):
  M234 FAIL (static background F 1.10-1.107 x dense in 5 of 12 cells, a different scene, PSNR-Y 22.7 dB, PCC 0.814,
  left lamp -18.8 grey steady); N pass (static at most 1.084 x, PSNR-Y 27.8, PCC 0.943, left lamp -4.5 grey steady);
  NE pass (at most 1.057 x, 27.9 dB, 0.944, -4.0 grey). Blind look: no swimming in any pair; M234 a different picture.
- Seconds: dense forward 2.245 s; sparse 1.515 s with blocks 0, 1, 47, 48 dense, 1.457 s all 49 sparse. NE clean warm
  clip 13.816 s (1.46 s saved, measured); N 2.9 s, M234 2.4 s (estimates; their pilot clips were instrumented).
- Sound (snd/t2011-pilot/measures.jsonl, lufs.jsonl): loudness per second within 1 dB of dense in all arms; the line
  is recognised in the second half in all four; words wrong 0 of 11 in the arms, dense also gives non-words in its
  first 5 s (WER 2.18); likeness sA 0.517 D, 0.563 M234, 0.561 N, 0.559 NE; LUFS -12.9, -12.5, -13.0, -13.0. Lips unknown.
- D equals task 2003's twin byte for byte (frames df3c3c7e..., audio.npy ee59ca4a...).
- Posted: obligation progress o1081, progress result pilot-rows, the 'ROWS flash schedule pilot' note (16:26 PST).
- Running detached (run folder state/runs/8175): `vb2011` = fasth3-score --list /home/smarton/fasth3/data/t2011/vb/list.txt
  (moved by the scorer from yyz2-d26u08 to yyz2-c31u02 at 16:24 PST; rows as `VB {json}` in vb/<arm>-s42.{fast,ms}.log);
  `t2011-held` = chain2011.sh held D:51 N:51 NE:51 D:52 N:52 NE:52 (T2011_DUE=18:00; waits for blx04's FastH3 slot;
  no mask reads on these seeds, so their seconds are clean; D:52, N:52, NE:52 are warm clips).
  N and NE were picked for the held stage before the VBench rows were in (the device was free, due 18:00 PST).
- 16:31 PST: report2011.py (no arguments) writes sound.txt and vbench.txt in the private folder; sound.txt is written,
  vbench.txt waits for the rows (the vb/*.log files stay empty until the scorer copies them back; its VB json shape
  is not yet checked against the parser). The held chain is refused while another owner's job waits on blx04
  (it retries every 30 s by itself). ab-check: no earlier A/B of a sparse forward on the Flash voice form found
  (tasks 1882 and 1890 are on first + last forms: look at 1882's seconds per sparse forward before the hand-off).
- New scripts: tables2011.py <seeds> (tables-s<seed>.txt), index2011.py [head file] (INDEX.txt).
- Left: read VBench rows; per held seed: sheet -> boxes (dense only) -> masks -> rows, side, stills, blind for N and NE,
  snd2011.sh t2011-held D:51 N:51 NE:51 D:52 N:52 NE:52, encodes + fasth3-score; box hours for the held job; a later
  ROWS note; tables2011.py 42 51 52; index2011.py; terminal reply on thread 301cc257529f9b3f (under 4,000 characters,
  [Authored by AI]); ttp obligation receipt o1081; result.json (message for chat c3897f6, cells, cells_unrunnable S6,
  no_push); order 6883 (update of 16:17 PST) changed nothing here.

## State at 15:37 PST 12-16 (run 8145): driver fixed, pilot chain waits for blx04's FastH3 slot
This section replaces what the older sections below say about the driver (dropped first pass, repeat, dref, table_ok,
masks.npz, sha256 3852cf8299f9, pid 1639410). The reads' order (section 'State at 15:08 PST') still holds.
- Why: ltx-rt-mac's audit note a2bee89b2f220e1c (relayed as an urgent update): the old driver only rejected an entirely
  dense sparse arm, and counted renders loosely. No job ever ran on the old driver; out/ was empty.
- Commit ce78336ff538 (fasth3-opt): drive2011.py sha256 c04127dfbd39557b49031a6e695949e35fd425120caf9af0ac5a5e8003dc33ae,
  chain2011.sh de8c60dda8bad2fb17a6f4828aa97d83d21ab2983d99827afda3956631fd6345, probe2011.sh rewritten;
  job2011.sh unchanged (5a780d46823f...).
- Accept rule (drive2011.py `_reject`): 49 blocks at load (else 'prerequisite missing', no render); the whole actual 6x49
  table equals `_expected(arm, 49)` (D all 'D'; M234 forwards 2-4 49 'S'; N forwards 3-6 and NE forwards 3-4: 45 'S' with
  blocks 0, 1, 47, 48 'D'; '.' = not called, 'm' = mixed); noise is the hooked draw and its four full sha256 equal the
  accepted D row of the seed; frame shape. A reject writes row["rejected"] = "prerequisite missing: <why>", keeps frames
  and sound, writes out/<arm>/failed and out/failed; the job exits 6 and the chain ends. Trace guard kept.
- Render count: one full render per cell (no warm-up, dense reference or repeat). out/renders.jsonl has a row per call
  (stage, arm, seed, full, outcome, wall_s); caps 5 (stage pilot) and 11 (all). Pilot = D, M234, N, NE on seed 42 = 4.
  Held-out (a stage name other than pilot, e.g. `held`): D + at most 2 survivors on seeds 51, 52 = at most 6.
- Rows: out/<arm>/results.jsonl kind "clip": accepted / rejected, expected, table, calls, n_blocks, sol_schedule,
  sol_preset, attention, noise (full sha256), frames_sha, audio_sha, cold {first_call_of_process,
  first_sparse_forward_of_process}, instrumented, mask_read_s_by_forward, clean_sparse_forward, masks (density_real,
  share_padding, sink shares; file out/<arm>/masks-s42.npz), load1, aiclk, wall_s, steps. Forward indices are 0-based
  in rows. out/setup.jsonl has the load row (n_blocks_at_load) and a kind "bindings" row (argv, file hashes, named env
  values, tree head and diff hash, mapped libraries: hash those offline, plus the cache and weight manifests and the
  broker receipts from `tt-device-mcp status` RECENT and chain-steps.log; what cannot be had reads 'missing').
- Mask reads: inside the one render of M234 and N on seed 42, every sparse forward but the last (left clean for timing).
- Chain: relaunched 15:32 PST, `ttp detach t2011-pilot --idle-ok ... -- bash tt-project/t2011/chain2011.sh pilot D:42
  M234:42 N:42 NE:42`; rc /home/smarton/fasth3/tt-metal/tt-project/state/runs/8145/t2011-pilot.rc, pid in
  /home/smarton/fasth3/data/t2011/chain-pilot.pid (2019238), log /home/smarton/fasth3/data/t2011/chain.log (UTC times).
  At 15:35 PST: refused, task 2010's job runs on blx04 and a sulphur job waits. It retries every 30 s, 600 tries (5 h).
- Wait probe: `bash tt-project/t2011/probe2011.sh` passes on out/done-pilot, out/failed, chain-pilot.done, the chain's
  process gone, or 17:30 PST.
- Sent: thread reply 01a356dfed730441 (new hash, accept rule, render count, the two departures: own D is the matched
  dense because task 2003's D is from tree bde2c13000cc; S6 unrunnable), RATE note 15:36 PST (rows likely 16:40 PST,
  conservative 17:30 PST), obligation o1081 progress 15:36 PST.
- If M234 is rejected as all dense (the request keys do not engage on a pipeline loaded dense): the job stops with 2 of 5
  pilot renders used. Then `touch /home/smarton/fasth3/data/t2011/load-sol` (T2011_LOAD_SOL=1), `rm out/M234/failed`,
  and run `chain2011.sh pilot M234:42 N:42 NE:42` (5 pilot renders in all = the cap; D's row stays). An arm's `failed`
  file must be removed by hand before a rerun. A second reject is the result: report 'prerequisite missing', no more renders.
- Next: when the probe passes, read out/renders.jsonl and each row's accepted / rejected first, then the reads of the
  15:08 PST section (sheet D 42 -> boxes -> masks freeze BEFORE any sparse output is opened -> rows, side, blind,
  stills -> tables, seconds with cold / instrumented marks and the reconcile -> snd2011.sh -> fasth3-score), D's bytes
  against task 2003's twin (other tree: a repeat read only), `bin/fasth3-box-hours add blx04 2011 <s> <what>` per job,
  the ROWS note, held-out seeds, INDEX.txt, the terminal reply on thread 301cc257529f9b3f, `ttp obligation receipt o1081`.

State of 13:46 PST 12-16 (run 8087). Nothing rendered yet.

## Decided
- Box: blx04 through its broker (f201, f202, yyz2-c21u08 routes refused at 13:37-13:41 PST). Seconds: 'not TYO2: relative only'.
- Tree: worktree tt-project/worktrees/t2011 at ltx-rt c24324150f4f, build /home/smarton/fasth3/data/builds/91b739f8f40b.
- Clip: task 1808 form a2 (Flash ref2va, voice + one picture reference), seed 42, 6 forwards, 243 frames 1344x768.
  Task 2003's dense twin: /home/smarton/fasth3/data/t2003/out/voice/a2/ (15.81 s warm wall, noise video 86f4a49fd5b0211e64e8,
  audio 0373310fab9b8f55dd36). Leaf cache (read only): /home/smarton/fasth3/data/t2003/dit_cache_ref.
- Arms: D dense (H3_SOL_ATTN=0). C = D: Flash derives from MiniMaxH3Pipeline (not the turbo class), base _sol_preset() is None
  for Flash, the tree runs this form dense unless H3_SOL_ATTN=1; it cannot pick up the 'hyperflow' preset by name.
  Sparse arms share H3_SOL_ATTN=1 H3_SOL_TAU=1.25 H3_SOL_DENSE_STEPS=1 H3_SOL_DENSE_LAYERS=0 and differ in
  H3_SOL_SPARSE_STEPS_JOB: M234 2-4, N 3-6, NE 3-4. N and NE: driver override keeps compact blocks 0, 1, n-2, n-1 dense
  (block.attn._sol["dense_step"] = True after _before_step). 4 unique renders.
- Indexing checked in policy.py:350-380 and pipeline _is_sol_dense_step: window 2-4 with dense_steps 1 gives sparse 2, 3, 4;
  dense_steps 2 gives 3, 4; dense_steps 3 gives 4 only. Flash 4-forward form stays all dense (flash.py:425-446).
- Proof of dispatch: wrap attention _sol_attention, record (forward, block) per call; mask maps on sampled layers in an
  untimed first pass per sparse arm (SolPrepass._run_route wrapped).

## Next step
Write drive2011.py, job2011.sh, blx04-submit.sh, env2011.yaml, chain2011.sh here; tp-commit; scale note; identity reply on
the thread (ttp note --reply 301cc257529f9b3f); ttp detach the chain; hand off waiting on it.

## State of 13:52 PST (run 8087, after compaction 4)

Done: code read (below), FIRST note, update acks, input and weight hashes. Not yet: driver set, scale note,
identity reply (`ttp note --reply 301cc257529f9b3f`), obligation progress o1081, any job.

Design (driver-only, no tree change, no_push):
- Box: blx04 broker (routes to f201, f202, yyz2-c21u08 refused at 13:37-13:41 PST). Seconds: 'not TYO2: relative only'.
- Flash pipeline derives from the base pipeline: `_sol_preset()` is None, so C = D (dense unless H3_SOL_ATTN=1);
  it cannot take the hyperflow preset by name (that override is only in the turbo pipeline). 4-forward guard: flash.py:425-446.
- Unique pilot renders on seed 42: D, M234, N, NE. Env per request (pipe reads os.environ per request):
  D: H3_SOL_ATTN=0. Sparse arms: H3_SOL_ATTN=1 H3_SOL_TAU=1.25 H3_SOL_DENSE_STEPS=1 H3_SOL_DENSE_LAYERS=0 and
  H3_SOL_SPARSE_STEPS_JOB = 2-4 (M234), 3-6 (N), 3-4 (NE).
- N, NE tail: wrap `pf.MiniMaxH3FlashPipeline._before_step`; on a sparse forward set
  `transformer.transformer_blocks[i].attn._sol["dense_step"] = True` for i in {0, 1, n-2, n-1} (the step loop calls
  set_sol_dense_step, then _before_step, then forward: pipe.py:5606-5609). Denoise on the galaxy is eager (trace_denoise quad-only).
- Dispatch proof: wrap `MiniMaxH3Attention._sol_attention` and `.forward`, count per forward and block; 6 x n table per clip.
- Masks: wrap `SolPrepass._run_route` on sampled layers in an untimed pass (M234, N), density without padding with the
  tree's own composer code (sol_prepass.py forward, report_density branch); head-summed map saved for the sink / video split.
- Stage seconds from pipeline events (SectionStart/End, DenoiseStep) as in tt-project/t2010/drive2010.py.
- Job pattern: task 2003's job2003.sh / chain2003.sh / blx04-submit.sh (in its worktree, read only); leaf cache
  /home/smarton/fasth3/data/t2003/dit_cache_ref (read only); dense twin there: s42 wall 15.81 s, noise video 86f4a49fd5b0211e64e8,
  audio 0373310fab9b8f55dd36.
- Hashes: inputs first.png 12f72f26..., prompt.txt 4644c072..., voice.wav e5c8efda... (sha256sum of
  /home/smarton/fasth3/data/flash-voice-authors/in/voice/*); weights /home/smarton/fasth3/data/flash/SHA256SUMS.ref2va_bf16.

Next step: write drive2011.py, job2011.sh, blx04-submit.sh, env2011.yaml, unset.inc, chain2011.sh here; tp-commit;
`ttp obligation progress o1081`; scale note; identity reply; `ttp detach` the chain; hand off waiting on it (by about 14:55 PST).

## State after compaction 5 (13:59 PST)

Done: reads of the code (design above). Nothing rendered or sent yet except the FIRST note and the update acks.
Decided: box blx04 through its broker (routes to f202, f201 and yyz2-c21u08 refused at 13:37-13:41 PST); C = D (Flash has no Sol preset: dense unless H3_SOL_ATTN=1), so 4 pilot renders on seed 42: D, M234, N, NE.
Driver plan (drive2011.py wraps tt-project/t1808/drive1808.py, arm a2): per arm the Sol keys go into os.environ before each request
(sparse arms: H3_SOL_ATTN=1 H3_SOL_TAU=1.25 H3_SOL_DENSE_STEPS=1 H3_SOL_DENSE_LAYERS=0, H3_SOL_SPARSE_STEPS_JOB 2-4 / 3-6 / 3-4);
N and NE keep blocks 0, 1, n-2, n-1 dense through a wrapper of the pipeline's _before_step (attn._sol["dense_step"] = True; valid only
while pipeline.trace_denoise is False); the dispatch table per forward and block is recorded from wrappers of the attention's forward
and _sol_attention; masks are read on the first (dropped) pass of M234 and N on a few layers with a time cap.
Risk: pipe.py _is_sol_dense_step returns dense for a ref2va job with no _sol_ref_jobs entry when the schedule has max_frames; with
H3_SOL_ATTN=1 max_frames should be None. The dispatch table of the job answers it; all dense there = a finding to report.
Next step: write drive2011.py, job2011.sh, blx04-submit.sh, env2011.yaml, chain2011.sh here and unset.inc in /home/smarton/fasth3/data/t2011;
tp-commit; ttp obligation progress o1081; scale note; identity reply on thread 301cc257529f9b3f; ttp detach the chain; hand off waiting (by 14:55 PST).

## State after compaction 7 (14:13 PST)
Done: drive2011.py (sha256 3852cf8299f9...), job2011.sh, chain2011.sh, env2011.yaml, blx04-submit.sh written here; killscan clean;
device-lint dry run rc 0; /home/smarton/fasth3/data/t2011/{job,tmp,unset.inc} made. Nothing rendered yet.
Pilot cells: D:42 M234:42 N:42 NE:42 (C = D: Flash's 6-forward form has no Sol preset, dense unless H3_SOL_ATTN=1).
Held stage later: chain2011.sh held D:51,52 <at most 2 passing arms>:51,52.
Output layout: /home/smarton/fasth3/data/t2011/out/<arm>/results.jsonl, <arm>/s<seed>/{frames.yuv,done}, <arm>/masks.npz,
out/setup.jsonl, out/dref/results.jsonl, out/done-<stage>, out/run-<stage>-*.log; chain: /home/smarton/fasth3/data/t2011/chain-<stage>.done,
chain-steps.log, chain.log.
Fallback if a request cannot switch Sol on (sparse arm table shows no 'S'): touch /home/smarton/fasth3/data/t2011/load-sol,
rm out/<arm>/failed, send the chain again.
Next step: tp-commit; ttp obligation progress o1081; scale note; identity reply on thread 301cc257529f9b3f;
ttp detach t2011-pilot --idle-ok "waits on the blx04 broker" -- bash tt-project/t2011/chain2011.sh pilot D:42 M234:42 N:42 NE:42;
hand off waiting on chain-pilot.done. Then read rows, freeze masks, F rows, lamp traces, scoring, ROWS note (promised 16:00 PST).

## State at the hand-off of run 8087 (14:27 PST): waiting on the pilot
Sent: scale note; identity reply on thread 301cc257529f9b3f = note 449322f2ed0775fc (3,780 characters, 14:22 PST);
obligation o1081 progress recorded with commit c9602bc375d5.
Review of drive2011.py by a subagent against the tree: no bug; patched methods exist (_before_step flash.py:459, called
pipeline_minimax_h3.py:5607; attention forward :760, _sol_attention :410, flag read :866, reset per block each forward
transformer_minimax_h3.py:999-1001; _run_route sol_prepass.py:655); a request-time H3_SOL_ATTN=1 does run sparse on ref2va.
Launched 14:23 PST: `ttp detach t2011-pilot` (pid 1639410) = chain2011.sh pilot D:42 M234:42 N:42 NE:42.
Log tt-project/state/runs/8087/t2011-pilot.log, rc file t2011-pilot.rc beside it. At 14:23 PST it waited at the occupancy
gate: a live realtime stream of sulphur held blx04. It starts by itself when the stream ends; up to 4 jobs of 600 s.
Wait probe: tt-project/t2011/probe2011.sh (D and M234 rendered, or chain ended, or 15:45 PST passed).
Next wake, in this order:
1. Read /home/smarton/fasth3/data/t2011/chain-steps.log, out/setup.jsonl, out/<arm>/results.jsonl (rows: table, table_ok,
   wall_s, steps, sections, first_pass, y, masks). A job's log: out/run-pilot-*.log. Failed job: quote its last 20 lines.
   If the chain is still running, leave it; if it ended with cells left (4 tries used), send it again with the same cells.
2. Before reading any sparse arm's frames: freeze the region masks from first.png and D's clip (static background, left
   lamp, right lamp, hands, face, detail) and the absolute floor for a zero baseline; save masks + overlay PNG to
   /home/smarton/fasth3/private/flash-sparse-schedule/. Write the analysis script here (analyze2011.py), run it through
   tt-project/harness/bin/fasth3-cpu: F = mean |Y[t]-Y[t-1]| per mask (BT.709 Y/255 from frames.yuv) for pairs 1-242,
   24-242, 1-23, last 48, absolute and ratio to D (fail over 1.10 x D on a static region); lamp windows: mean-luma trace,
   arm minus D as bias with sign and duration, on/off; PSNR/PCC against D; audio cosine; side-by-side mp4 (D left, arm
   right, about 1280 px); VBench only through fasth3-score.
3. `ttp note "ROWS flash sparse schedule pilot: ..."` as soon as D, C (= D) and M234 are read (promised about 16:00 PST);
   N and NE follow. `ttp obligation progress o1081` with the rows file.
4. Held-out seeds only for at most 2 passing arms: chain2011.sh held D:51,52 <arm>:51,52. Then the second ROWS note, INDEX.txt,
   the terminal reply on thread 301cc257529f9b3f, `ttp obligation receipt o1081`, result.json with message, cells, no_push.

## State at 15:08 PST, run 8129: still in line on blx04, analysis written
- 14:50 PST update (move the pilot to yyz2-c21u08 if feasible): route refused at 14:54 and 14:55 PST, answered at 14:58 PST.
  Read only there: broker idle, READY, no HOLD, device recovered 13:45 PST. NOT feasible for this clip: the lane's
  models/flash holds only fl2va_bf16, the cache only transformer_resident_adaln_flash_fl2va_bf16_914cbb9c38f9, no voice
  inputs; ref2va_bf16 is 27.9 GB (6 shards) plus a leaf cache of about 62 GiB; /mnt/raid had 216 G free against the 200 G
  floor (205 GiB stop line). Nothing sent or written there. The pilot stays on blx04; the thread reply must say so.
- blx04 at 15:05 PST: chain t2011-pilot (pid 1639410, run 8087's log) alive, try 33, rank 2 behind task 2003's chain
  (job2003.sh lofi6 / voice); out/ empty. The 16:00 PST rows depend on that line.
- New files: analyze2011.py (self-tested on synthetic clips: refusal before the freeze, sheet, masks, rows, side, stills,
  blind) and snd2011.sh (speech words and ECAPA likeness on yyz2-c31u02, CPU only; not run yet).
- Fixed BEFORE any sparse arm is read (in analyze2011.py, copied into masks-s<seed>.json at the freeze): floor 0.25/255
  for a zero baseline (ratio = F_arm / max(F_dense, floor)); static fail over 1.10 x dense; lamp 'off dense' over
  2 grey levels; a lamp 'switches in dense' when its window's luma spans 8 grey levels or more.
- Reads, in this order (PY=python_env/bin/python, A=tt-project/t2011/analyze2011.py, each through harness/bin/fasth3-cpu):
  1. `$PY $A sheet D 42` -> look at /home/smarton/fasth3/private/flash-sparse-schedule/sheet-D-s42.png ONLY; write
     boxes-s42.json there: {"left_lamp": [x0,y0,x1,y1], "right_lamp": [...], "face": [...], "hands": null or box,
     "detail": [...], "subject": [[...], ...], optional "blind_crops": [[x,y],[x,y]]}. From first.png (a reference, not
     frame 0): left window light near x 150, y 215; right framed window x 940-1170, y 90-430, lights near x 1090, y 320;
     face x 430-720, y 0-380; chain x 500-680, y 390-570; no hands. Draw the boxes from D's frames.
  2. `$PY $A masks 42 <boxes-s42.json>` (refuses a second run), look at masks-s42-overlay.png.
  3. `$PY $A rows 42 M234 [N NE]`, `$PY $A side 42 <arm> "<label>"`, `$PY $A blind 42 <arm>` (judge A/B before opening
     blind/key/<token>.json), `$PY $A stills 42 <arm> <frame>...`.
  4. Dispatch table, sigmas, mask density, seconds: out/<arm>/results.jsonl (table, table_ok, steps, sections, masks,
     load1, aiclk) and out/setup.jsonl.
  5. Speech and voice: `ttp occupancy yyz2-c31u02 --step test`, then `bash tt-project/t2011/snd2011.sh t2011-pilot D:42
     M234:42 N:42 NE:42`; if the route is down: 'unknown'.
  6. VBench only through harness/bin/fasth3-score (list file, detached).
  Held-out seeds: masks are frozen per seed from that seed's dense clip (`masks 51 ...`, `masks 52 ...`) before its arms.
- Wait probe changed at 15:09 PST: passes on D and M234 rendered, the chain ended, the chain's process (pid 1639413,
  child of the detach wrapper 1639410) gone, or 16:30 PST (re-estimate; `ttp eta 2003` said 16:08 PST for the task ahead).
  At 15:06 PST the refusal read "1 job(s) of another owner wait in its queue".

16:37 PST (run 8175, after the 4th compaction): held job 236 returned all six renders (D, N, NE on seeds 51 and 52).
Whole-call seconds from out/renders.jsonl: D:51 43.91 (cold), N:51 13.19, NE:51 13.87, D:52 15.42, N:52 12.44, NE:52 13.94.
Seed 51: boxes, masks, rows, side, stills, blind made (tmp/held-51.log). Seed 52: boxes-s52.json written from the dense
clip, masks frozen, `held2011.sh 52 N NE` started (tmp/held-52.log). Rows of 51 and 52 not yet read; blind looks not done.
Next: read rows-{N,NE}-s5{1,2}.json, blind judgement files, snd2011.sh t2011-held ..., vb2011 check + report2011.py,
tables2011.py 42 51 52, box hours of job 236, ROWS note, INDEX, reply on thread 301cc257529f9b3f, receipt o1081, result.json.

16:46 PST (run 8175): held seeds read. Seed 51: N and NE pass (static bg x0.99 / x0.98). Seed 52: N x1.13 and NE x1.11
in frames 1-23 = FAIL by the frozen 1.10 line (0.298 / 0.293 against 0.264 grey a frame pair), pass in the other windows.
Blind look by a subagent (judgement-s51.txt, -s52.txt; keys opened after): no one-sided swimming, arm not told from dense.
Seconds seed 52 warm: D 15.423, N 12.441, NE 13.940; forward 2.257 dense, 1.517 sparse with the 4 blocks dense.
Filed: ROWS held-out note, progress result held-rows, obligation progress o1081, box hours job 236 (197 s).
Sound of held seeds done (snd/t2011-held), encodes of held seeds done, tables-s{42,51,52}.txt written.
Running detached: vb2011held = fasth3-score --list /home/smarton/fasth3/data/t2011/vb/list-held.txt (12 rows).
Next: when vb2011held ends: report2011.py, index2011.py tmp/index-head.txt, reply on thread 301cc257529f9b3f
(tmp/reply-head.txt + results), `ttp obligation receipt o1081`, tp-commit, result.json in runs/8175.

16:48 PST (run 8175; the 16:46 label above was 16:41 by the clock): everything is ready but the held VBench rows.
Running detached since 16:42 PST: vb2011held (12 rows on yyz2-c31u02; logs fill at the end). Order 6901 (task 2003's)
and order 6883 changed nothing here. EXACT NEXT STEPS once tt-project/state/runs/8175/vb2011held.rc exists:
 1. tt-project/t2011/finish2011.sh   -> vbench.txt, tmp/vbheld.txt (the held sentence), INDEX.txt (0 files without a
    description), tmp/reply.txt; it prints the reply's length (must be under 4000) and the 16 held deltas. Read the
    deltas: if an arm is clearly under dense on a held seed (more than about 0.01), say so in the Reading line of
    tmp/reply-body.txt and in the message of tmp/result2011.py, then run finish2011.sh again.
 2. ttp note --reply 301cc257529f9b3f "$(cat tt-project/t2011/tmp/reply.txt)"   -> keep the id it prints.
 3. ttp obligation receipt o1081 "terminal reply <id> on thread 301cc257529f9b3f; files and INDEX.txt (sha256 ...) in
    /home/smarton/fasth3/private/flash-sparse-schedule/"
 4. tp-commit this folder's changed files (trailer Co-Authored-By), tp-commit --check lists none of ours.
 5. python_env/bin/python tt-project/t2011/tmp/result2011.py <reply id> <commit>   -> result.json (status done) in
    $TTP_RUN_DIR. No device job is left; 10 of 11 renders used; box hours filed for jobs 228 and 236.

17:08 PST (run 8194): FINISHED. Held VBench rows in (vbench.txt): imaging_quality under dense in every arm on every
seed (0.002-0.010); seed 52 background_consistency -0.008 N, -0.010 NE; the rest within 0.002. Terminal reply sent on
thread 301cc257529f9b3f as ab87cec6d0231702 (3989 characters; the VBench and Reading lines edited by hand in
tmp/reply.txt after finish2011.sh; tmp/vbheld.txt holds the sentence the hand-off uses). Receipt on o1081 filed.
Nothing is running; no device job left.
