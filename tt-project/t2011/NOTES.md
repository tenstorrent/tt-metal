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
