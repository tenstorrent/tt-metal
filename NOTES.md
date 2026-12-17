# t2052 notes (run 8302)
Done: PASSLINE-2052 (70760ac6cd8d); code 71c1d1345173 (key MINIMAX_H3_FLASH_VOICE_PINS, rung ("ref2va",4,8):(79872,), floor guard, CPU tests, ttp checks passed); kit db9dcd577fe6 (tt-project/t2052: drive2052.py, job2052.sh, chain2052.sh, blx04-submit.sh, env2052.yaml).
Running: `ttp detach t2052-voice` -> chain2052.sh voice served,pins (waits for task 2049's blx04 job 302 first; log /home/smarton/fasth3/data/t2052/chain.log). Out: /home/smarton/fasth3/data/t2052/out-pair/<cell>-<arm>/ (rows jsonl, audio.wav, frames.yuv on box).
Next: when voice chain done, `ttp detach t2052-pics -- bash tt-project/worktrees/t2052/tt-project/t2052/chain2052.sh pics pins,served`. Then fasth3-box-hours add blx04 2052 <s> <what>; read rows vs PASSLINE (sound on yyz2-c31u02, picture measures, VBench via fasth3-score, pairs to /home/smarton/fasth3/private/flash-pins-voice/). Job 2 (10 at once) only if all lines hold. Miss on any bg seed = nothing lands (coordinator 21:25: prior is a miss, task 1755 rows).
Coordinator 21:25 notes fold (a)-(c) on t2050/EXACT-CUTS.md and t2046/FLASH-GAP.md in the project root: do before hand-off, commit with tp-commit "tt-project: t2050 <what>" <path>.

## 2026-12-16 22:30 PST, run 8309: voice cell read, MISS, nothing lands
- Job 305 (voice served vs pins, seeds 42/43/44/52): pins save 0.48 s a clip (15.99 -> 15.51 s). Background ratio_mean 1.027/1.073/1.123/0.990: seed 44 is over 1.10 -> task ends, nothing lands (the owner's agent: "A background miss does not ship").
- Also: s44 detail at frame 24 is 79% of served; words worse on s43 and s52. Table: tt-project/t2052/TABLE-voice-2052.md, pairs in /home/smarton/fasth3/private/flash-pins-voice/.
- Pics job 307 cancelled while queued (never ran); 10-at-once and the sheet cell not run. VBench of the voice cell not read (stopped).
- Code 71c1d1345173 stays on the branch only (no_push).
