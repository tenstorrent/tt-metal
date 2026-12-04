# Task 1305 notes (LightX2V reference clip at 158 frames: place the difference in the picture rows of the text conditioning)

Written by an AI worker. Times in PST. No time figures of clips, forwards or stages are kept here (optimization pause).

## State at 08:20 PST 12-04
- Rule: `/home/smarton/fasth3/private/lx-ref-dark/cond/RULE-COND.txt`, written 07:30 PST before any output of the job (read only now; never rewritten).
- CPU inputs for the arms: `/home/smarton/fasth3/data/t1305/cpu/` (`cpu-prompt.npy` 2288 x 5120, `cpu-tags.npy`, `cpu-enc.npy` 2016 x 96,
  `conv.json`), made by `conv1305.py` from task 1296's folder (read only) at 08:06 PST.
- blx04 job **643**, submitted 08:17 PST by `chain1305.sh` (detached as `chain1305`, pid 1906694; state `chain1305.state`, log
  `chain1305.log`, results `chain1305.results`, done marker `chain1305.done`). 600 s, preemptable. One command:
  `run1305.sh 51a4e808fa4c... pin 570 twin,cpu-text,cpu-both` (job 574's tree, build and switches; one model load).
  A second job (same line, the driver skips clips it has kept) is submitted by the chain only if the first kept fewer than three clips
  and left no device fault. Never more than two.
- Outputs: `/home/smarton/fasth3/data/t1305/out/pin/pin-<arm>-s44.{json,yuv,st-*.npy}`, `run.log`, `renders.jsonl`.

## What the job means
- `twin`: job 574 again, with the picture-conditioning stages saved (st-pixels, st-grid-thw, st-pres-*, st-pad-patches, st-tower-*,
  st-merge-*, st-pos-ids, st-runs, st-prompt, st-tags). Its st-fwd1-video/audio must equal job 574's
  (`/home/smarton/fasth3/data/t1292/out/pin/pin-fp-d-s44.st-fwd1-*.npy`); if not, say so first.
- `cpu-text`: the CPU's 2288 rows in place of the device's (st-prompt-own is the device's own, st-prompt what went in; `stages.swap` in the json).
- `cpu-both`: those rows and the CPU's clean picture latents (st-enc-video is the device's own encode; st-in-video[:2016] must match the CPU's x[:2016]).

## Exact next step
1. `test -e tt-project/t1305/chain1305.done` (content 0 = three clips kept).
2. `tt-project/harness/bin/fasth3-cpu bash tt-project/t1305/post1305.sh` (the chain runs it itself if it exists when the chain ends):
   exports, level rows, stage compares, forward 1 and 2 compares; writes `/home/smarton/fasth3/data/t1305/post/`.
3. Write `TABLE-COND.txt` in the cond/ folder by RULE-COND.txt; look at the five stills of each arm; result.json.

## State at 08:43 PST 2026-12-04: finished, nothing in flight
- Job 643 (blx04, the one job of this task) ended with exit 0; arms twin, cpu-text, cpu-both all kept. No further device job.
- Host reads done: post1305 (forward 1, final rows, level, stills), tower1305 (forward 2; pixels and ids; the authors' tower in fp32),
  bf1305 (the authors' tower in bf16 on the host; position ids by the authors' get_rope_index). All rc 0.
- Result, by RULE-COND.txt (table: /home/smarton/fasth3/private/lx-ref-dark/cond/TABLE-COND.txt):
  - pixels, token ids, type ids, position ids, tags: equal on both sides.
  - tower output 0.0745 / 0.99729 (close, not equal; the authors' tower in bf16 on the host is 0.0739 from its fp32);
    deepstack 0.018, 0.041 (agree), 0.063 (close, not equal); final picture rows 0.778 / 0.703 (OFF); text rows 0.0147 (agree).
  - stage: not placed by the rule (tower not AGREES); side: device. The figures point at the bf16 decoder on the picture rows.
  - forward 1 with the CPU's inputs in: still different (cpu-text 0.682 / 0.762, cpu-both 0.696 / 0.751; twin 0.664 / 0.775).
  - level: still dark, unchanged (80.5, 80.6 beside twin 79.8; line 103).
- Next step (not started, another task): per-block outputs of forward 1 on both sides. It needs one more CPU forward 1 that keeps
  block outputs, after the CPU run of task #1296 (auto1296) ends, and one blx04 job saving the same blocks with the CPU's inputs in.
- Data: /home/smarton/fasth3/data/t1305/ (machine change 7270 on blx04 stays open: the data is the artifact).
