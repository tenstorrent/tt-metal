# t1079 notes (render sweep of the model-call inputs never varied)

All times PST. Rule: /home/smarton/fasth3/private/fine-noise/settings-marks/RULE.txt as written (never changed here);
amendment 2 (method only: check sheets at full size, a clip marked until one window passes or two markings found none)
was appended to settings-marks/AMENDMENTS.txt at 22:17 PST 11-30, before any new clip was opened.

## Plan (posted as a note before the first submit)
Tree: origin/ltx-rt tip ad0eadcc6592 (copy in /home/smarton/fasth3/data/t1079/tree-ad0eadcc6592; test-only driver
drive_t1079.py wraps the pipeline, the tree copy is not edited and nothing is pushed).
Control: 10Eros-Max v1.0 Turbo (v1t), 8 forwards all dense, five exactness switches on, text job, hedgehog slow-camera
prompt (s4, case 4), seeds 42 and 43, 10 s, 1344x768. Each arm changes one input.

| input | arm | what changes | check in the driver |
| --- | --- | --- | --- |
| control | ctl | nothing | packed rows 73656, sigmas of shift 12, default noise sha |
| text handling | txtchat | the prompt inside the Qwen chat turn (278 tokens, not 270) | packed rows 73664 |
| text handling | txtpad | the prompt padded to 512 tokens with the pad token (pad rows reach the DiT) | packed rows 73898 |
| shift | shift6 | video shift 6 (audio stays 3) | sigma list = shifted(6) |
| shift | shift24 | video shift 24 | sigma list = shifted(24) |
| frame spacing | fs2 | video time positions x2 about the origin | every grid call scaled by 2 |
| frame spacing | fs05 | video time positions x0.5 | every grid call scaled by 0.5 |
| start noise | nzphilox | CUDA-style Philox 4x32-10 draw (assumption: equals torch cuda randn; no CUDA box checked it) | noise sha differs from default, std ~1 |
| start noise | nzaudio1st | same CPU generator, audio drawn before video | noise sha differs from default |
| base H3 | base | /home/smarton/models/minimax-h3 weights, 49 forwards (our pipeline's default: the card gives no count, an assumption), step cache off | no Sol schedule, 49 steps |

Not rendered for text handling (at most 2 values an input): attention mask, another hidden layer or layer mix, final
norm on, fp32 or quantised text encoder.

Jobs: turbo-sw 18 clips at about 31.5 s + 60 s load + 44 s warm-up a job: 2 jobs, about 16 box-minutes. base-sw 2 clips
at about 190 s (49 forwards x 3.6 s + decode): 1 or 2 jobs, about 9 box-minutes. Total 3-4 jobs, about 25 box-minutes
(limit 8 jobs, 100 box-minutes). 600 s jobs, preemptable, behind other tenants.

Risks: the base H3 converted cache (sulphur's, read only, dated 10-21) may not load at this commit; on-device AdaLN at
49 forwards and the text encoder at 512 tokens are untested. A failure is reported as 'not rendered' with its log lines.

## How to run
- `ttp detach chain1079 --idle-ok "waits on the blx04 broker" -- bash tt-project/t1079/chain1079.sh ad0eadcc6592 chain1079`
- results: tt-project/t1079/chain1079.results; end: chain1079.done (exit code); clips: render-sweep/clips
  (<clip>.mp4 = x264 veryfast crf 17, <clip>.lossless.mp4 = qp 0); driver records:
  /home/smarton/fasth3/data/t1079/out/ad0eadcc6592-{turbo-sw,base-sw}/results.jsonl
