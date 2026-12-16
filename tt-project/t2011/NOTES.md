# Task 2011: Flash sparse schedule test (ltx-rt-mac note 301cc257529f9b3f, chat c3897f6, obligation o1081)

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
