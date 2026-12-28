# Hy4.1-flash on QB2: history of the bring-up

Moved unchanged out of REPORT.md at 2026-12-26 16:15Z; in the order it was written. Later sections correct earlier ones. The results that
stand are in REPORT.md.


## Whole model, one user, first complete run (2026-12-26 02:24Z, commit 804b516337d)

`tests/test_model.py reason,code,agentic,mixed4k`: every token of a text forced through the traced decode step, logits
against the fp32 reference at the assistant's positions, then 200 free-running steps from the end of the text.

| Text | Scored | KL mean | KL p95 | Top-1 % | ms per step after it |
|---|---|---|---|---|---|
| reason | 1840 | 0.0110 | 0.053 | 95.65 | 6.49 |
| code | 1810 | 0.0096 | 0.052 | 98.34 | 6.77 |
| agentic | 739 | 0.0128 | 0.061 | 97.29 | 6.79 |
| mixed4k (repo files, few assistant tokens) | 186 | 0.0395 | 0.137 | 93.55 | 6.45 |

**The reference texts are written by hand, not samples of the model** (ref/README.md); the fp32 model's own argmax agrees with only
part of their tokens. The comparison with fp32 holds position by position, but the bounds should rest on text this model wrote: that set
is still to be made from the served model's replies.

Same formats simulated on the CPU (weights only, rest fp32), all texts: KL mean 0.0106, p95 0.057, top-1 97.0. So the error is
that of the bfp4 experts; the kernels add nothing that shows.

## First server (2026-12-26 02:30Z, commit 809ee44a8da)

vLLM on the device backend, pool of 1.5M tokens, 16 slots, prompts still read by decode steps. `serve/checks/speed.py`, 128 in /
128 out, one user, thinking on: 152 tokens/s (136.9 in the first of five requests, then 151.7-154.8), first token 860-884 ms.
Chat replies are coherent and correct at 147 tokens/s. FUNCTIONAL (>= 9.9 tokens/s) is met; COMPLETE (>= 49.5 tokens/s and first
token <= 278 ms) needs prefill. A step takes 6.5 ms = 154 tokens/s, so the served path adds nothing that shows.

## Decode, one user, by context (2026-12-26 02:45Z, commit 1400bec6376)

`tests/test_model.py long32k contexts`: 33152 tokens forced through decode, then 200 traced steps at each context. At 128K and 1M
the page table repeats the blocks of the 32K text, so every index key is read and scored and the selection works on real
scores; the state is not that of a real long text, so this gives times, not accuracy.

| Context | ms per step | Floor, ms | DRAM utilization | tokens/s |
|---|---|---|---|---|
| 4096 | 6.49 | 4.79 | 0.74 | 154 |
| 32768 | 6.55 | 4.80 | 0.73 | 153 |
| 131072 | 6.91 | 4.84 | 0.70 | 145 |
| 1048576 | 8.29 | 5.18 | 0.62 | 121 |

Accuracy at 32K against fp32 (the assistant's tokens):

| Positions | Scored | KL mean | KL p95 | Top-1 % |
|---|---|---|---|---|
| 4096-8191 | 56 | 0.018 | 0.084 | 92.9 |
| 8192-16383 | 57 | 0.046 | 0.156 | 94.7 |
| 16384-32767 | 489 | 0.022 | 0.087 | 94.5 |
| 32768-33151 | 383 | 0.019 | 0.072 | 95.6 |

Measured again at 04:03Z after the fix of the sparse layers' choice (465650a4980). The fault had been active in the first run: every
bucket past 2,048 tokens changed, none before. The effect was small: all 1009 positions KL mean 0.0219 / top-1 94.65 before, 0.0228 /
94.85 after.

## API parameter tests, first server build (2026-12-26 03:00Z, server started from commit 41ae96b7858)

22 of 22 passed in 533 s, none waived (suite commit b823d3c0b83b, thinking off in the test requests only; 16-user steps run row by
row, prompts through decode). To be repeated on the final build. Log: work/serve/8000/api_first_build.log.

## Served 128 in / 128 out, one user, with prefill at 128 tokens (2026-12-26 03:40Z, commit f50a6c64a34)

157.3 tokens/s, first token 97.6 ms (means of five requests): tier COMPLETE (>= 49.5 tokens/s and first token <= about 278 ms).
The determinism probe passes on the same server: 7 requests alone and together, and two sessions continued from the prefix cache
against a cold prefill, no differing token. Longer prompts still go mostly through decode until 512 and 2048 tokens are in.

## 16-user program, whole model (2026-12-26 04:10Z, tests/test_step16.py, commit 3931465b735)

4105 forced steps, 15 rows in use, copies of four texts in other rows and slots started at other steps: 12559 of 12559 compared
rows bit for bit equal. Against fp32, KL mean / top-1: reason 0.0107 / 96.2, code 0.0097 / 98.1, agentic 0.0134 / 97.2, mixed4k
0.0389 / 93.0: as the one-user program. Free run 26.4 ms per step, with rows that are copies of four texts (fewer distinct experts
than 16 different users read): not yet a figure for the table of batch 16.
Correction 08:45Z: the rows past position 2048 (mixed4k 2048-3209) do not count: version 1 runs the list code whose race was fixed in
88d229b476c. To be measured again. Below 2048 nothing is selected; the times stay valid (the race changed list entries, not the work).
Not covered by this run: 16 long texts at once (past position 2048 only the four copies of mixed4k were left, 123 scored positions)
and sampling with temperature.

## Decode, 16 users, by context (2026-12-26 04:25Z, tests/test_step16.py, commit 3931465b735, first sparse version)

16 different texts, 3840 forced tokens each, then 100 traced steps per context, one run per point. From 32K on each user's page table
repeats its own blocks, as for one user: times, not accuracy. The number of distinct experts per layer decides the floor: 181-194 on
real routes of four texts (layers 1, 2, 5, 11), 140-154 in the last layer of these runs; the floor is given for 150 to 188.

| Context | ms per step | tokens/s, all users | per user | Floor, ms | DRAM utilization |
|---|---|---|---|---|---|
| 4096 | 30.46 | 525 | 32.8 | 16.2-19.2 | 0.53-0.63 |
| 32768 | 29.63 | 540 | 33.7 | 16.4-19.4 | 0.55-0.66 |
| 131072 | 32.88 | 487 | 30.4 | 17.0-20.0 | 0.52-0.61 |
| 1048576 | 117.5 | 136 | 8.5 | 22.5-25.5 | 0.19-0.22 |

At 1M the first sparse version selects for one user after the other; 16 users at 1M do not fit in the KV pool anyway (1.5M tokens).

## Defect: prefill can stop a chip (first seen 2026-12-26 04:15Z, cause found 04:54Z, fix in work)

Seen twice: in the whole-model test with chunks of 128 and 512 tokens, and at 04:47Z on the server (build 2daf31a9dd6, 128 tokens) when
17 requests arrived together. HY41_PREFILL is off by default since then: prompts go through decode. (On again by default since
2026-12-26 14:10Z, chunks of 128, 512 and 2048, after 9ce1b20a885 passed its server session with it.)

Cause: a hardware bug of Blackhole (tt-isa-documentation, WormholeB0/NoC/Atomics.md, "a response can carry the wrong Result"): the add
of an atomic is always right and its response is counted, but the value it returns can be another word if the target core has an atomic
of its own in flight on the same NoC. The workers of the experts stage draw task numbers from a counter on worker 0, which draws too.
Evidence from the stopped chip, read over tt-exalens: 126 draws served (48 tasks + 78 workers), 77 of 78 workers hold distinct answers
48-125, only 119 is missing; worker (4,0) holds the mark 0xffffffff that worker 0's own answer word held at that time. Files:
work/logs/1226_045105_serve_hang.triage and _l1.npz. Two earlier explanations (a late answer; a lost or misdirected one) were wrong.
No other kernel of the port uses a returned value except p_x_out, whose counters sit on cores that issue no atomics.

Probe (task counter on a core that draws / on one that does not, 37.4 million draws each): 383 wrong answers / 0; the row counters of
p_x_out, which sit on reader cores: 0 of 99.8 million in each case. Longer run (05:33Z): 1103 wrong of 112 million with the old place, 0 of 112 million with
the new one, 0 of 300 million row numbers in each case.

Fix (e2eadc23fea, not yet run in the chain): the task counter sits on reader 0, which issues no atomics in the stage; the stage checks the
sum of the tickets and of their squares and does not end if they differ. The server turns a stopped chip into an error after 30 s without
progress (TT_METAL_OPERATION_TIMEOUT_SECONDS; not yet tried on a real stop). Passed: 1e8 draws. To pass before prefill is on again: the chain at 128
and 512 tokens, 600 mixed chunks, a run with a wrong sum on purpose.

Wrong tokens before the fix were possible but unlikely: the lost and the doubled task must have the same reader and the same number of
rows for every adder, 4.6e-4 of the pairs at 128 tokens, so about one silent error in 2,000 stops (assuming the wrong answer is worker
0's older ticket; answers OR-ed from two numbers not covered). Figures measured at 128 tokens before the fix are repeated on the fixed build.

## First server with 16 users (2026-12-26 05:05-05:22Z, build 2daf31a9dd6, HY41_SIXTEEN=1, prefill off: prompts through decode)

| Check | Result |
|---|---|
| 128 in, 128 out, 1 user | 156.7 tokens/s, first token 851 ms |
| Session continued from the prefix cache against a cold start | equal, both kinds |
| 17 requests alone against together (serve/checks/determinism) | **4 differ** (2048, 2049 and 3000 token prompts within 1-5 tokens, 300 tokens at token 37); 13 equal, 5000 tokens among them |
| GPQA-10 (run gpqa10_a), about 7.5 min | 10/10, 95 % Wilson interval 72-100; 92,658 tokens, no request error, 0 % of the decode steps sampled on the host |
| Scan of the replies | three Chinese words in English reasoning, each with the right meaning: the model's own mixing of languages, not corrupted output |

Requests alone run in the one-user program, together in the 16-user program. serve/checks/pair.py (05:39Z, build 98a63377b1b) compares
their probabilities on 13 prompts, 64 tokens each or up to the first difference:

- The same request twice in a full batch: equal in all 13 cases, tokens and 20 best log probabilities.
- KL between the two programs 0.000-0.049 mean per case, the size of each program's own distance to fp32.
- 5 cases take another token at some point. In 4 the two best tokens were 0.07-0.19 nats apart, about as much as the programs differ there.
- In one (mixed4k cut at 2500, token 20) the leading token was ahead by 1.84 and moved by 2.01, KL 1.0. Such single positions exist in the
  host's simulation of the number formats alone too (KL above 0.5 at 0.05-0.5 % of the positions of code and reason, up to 3.5); here it was
  1 of about 640. That fits rounding that tips the choice of an expert or group, but is not shown for this position: fp32 on the same
  context is still to be made.

Positions 0-7, where single layers of the two programs differ by 3-10 %: over all 42 layers both are equally far from fp32 there and closer to
each other (commit 3de1564990d), so rounding, not a fault of one of them.

Known limit until then, and the check stays as it is and FAILS: a greedy reply can differ with whether other requests run at the same time.

## Defect: prefill's choice of experts could be wrong for some tokens (found by reading 2026-12-26 05:50Z, fix 7d3d05222f9)

At 128 and 512 tokens (not 2048) one program cleared the experts' inbox flags in memory from which the same program still read router keys
and scores. At 128 tokens experts 192-207 could drop out of the choice for tokens 0-7 and 32-39 of a chunk; at 512 a chosen expert could get
weight 0 in 6 of 16 tile rows. It gives no stop and no error, and repeated runs can agree bit for bit. Measured on the build before the fix, layers 2, 5
and 11, four texts, one run each: at 128 tokens 2 to 11 of 128 tokens per layer got wrong experts, in all 12 cases, only tokens 0-7 and 32-39;
at 512 the experts were right but some weights wrong in all 12 cases (error up to 0.66 against 5e-4; the worst token's MLP output off by 0.62,
0.18 with the fix; one case counted: 21 of 512 tokens). No error was shown. With the fix (cac6276886c) every token's experts are right in all 24
cases. The build under qualification is 73fad0f51f3: the same, plus all four chips finish loading before the first exchange of a chunk.

Results with prefill on before the fix, to be repeated: KL 0.0039 of prefilled against forced prompts, the chains at 128 and 512 tokens, first
token 97.6 ms and 157.3 tokens/s (times, hardly affected), the determinism probe of build f50a6c64a34, the hung session of 04:41Z.
Not affected, because prompts went through decode: all accuracy figures of decode against fp32, the 22 API tests of build 41ae96b7858, GPQA-10
(gpqa10_a), the comparison of both decode programs.

Audit of all prefill programs (tests/p_l1.py, host only, f12dc4f98d2): overlaps without an order, leftovers, clears and multicasts, circular
buffers, for all 42 layers at 128, 512 and 2048 tokens: no finding in the present tree; on old commits it finds the fault above. Which addresses
a kernel touches and which waits order them was modelled by reading, so an access missed there is not found.
Open from the audit: a chip can receive a neighbour's first message of a chunk before its own memory for the chunk is loaded, if the host starts
the chips far apart. Not seen; would mostly be a hang. In prefill the host now waits for all chips (73fad0f51f3); a handshake for prefill, and for decode if it needs one, is being designed.

## Defect: rows written by the host after a change of program (found by reading 2026-12-26 06:20Z, fixed in ee330d86fab)

Proof on the boards (09:24Z, p_fswi3): after a change of program 0 words of the L1 image differ from DRAM in all 4 transitions tested, with late rows
provoked; an order that waits only behind the write leaves 12,304 wrong words. A change takes 0.12 ms (one user to prefill), 0.41 (prefill to one), 0.51
(one to 16) and 0.40 (16 to one), medians of 50, largest 2.0 ms (the 5.4 to 5.8 ms reported here before was with rows held back on purpose). Final check on
the code of 6ccbcdf5d03 (p_fswi4, 11:32Z, three layers): 0 words differ in all four changes; rows held back 0.5 to 4 ms: 20 of 20 runs bit-equal; chip 2 held
back 5 ms: 6 of 6. With the oldest order, tried on purpose behind that, 2 of 4 chunks of 2048 tokens were wrong, exactly the two whose rows were still open,
so that part of the old defect is shown; the stop that followed is still not explained.

After every decode step the host's engram thread writes the rows for a possible next step into the L1 of one core. A change to another program
(one user, 16 users, prefill) waited for the chips, not for this thread, so rows could land in the data the next program had just loaded: at
2048 tokens in the residual, at 512 and 128 in shuffle tables and counters. Can be silent. Fix: loading a program's L1 image also waits until the
thread has answered the last step, before the image is copied (first version 6cf56eb5ccf waited behind the copy; being corrected).
Not affected, by reading: switches between the one-user and the 16-user program (servers of 05:05Z and 05:37Z, GPQA-10). The host writes only to
core (5,5), where these programs keep nothing but such rows in that range, and the thread answers steps in order. Only prefill is exposed.

## References on the served model's own replies (2026-12-26 06:28Z, commit a07eb952bbd)

Four texts from GPQA-10 (gpqa10_a), 12,050 tokens, 11,188 of them written by the served model, 4,424 behind position 2048. Host simulation of the
device's weight formats against fp32, everything else fp32 (KL mean / p95 / top-1): own_chem 0.0143 / 0.056 / 95.8, own_quantum 0.0181 / 0.074 /
95.2, own_phys 0.0121 / 0.056 / 96.7, own_bio 0.0296 / 0.142 / 94.6; all 0.0169 / 0.069 / 95.6, before 2048 0.0178, behind it 0.0155.
The hand-written texts above gave 0.0106 / 0.057 / 97.0: they understate what the formats cost. Accuracy is judged on own_* from here on.

On the boards, one-user program, all 42 layers (0e1ebf65a21, log 1226_062929_model), KL mean / p95 / top-1:

| Text | Boards | Host simulation of the formats |
|---|---|---|
| own_chem | 0.0143 / 0.056 / 95.8 | 0.0143 / 0.056 / 95.8 |
| own_quantum | 0.0178 / 0.073 / 95.3 | 0.0181 / 0.074 / 95.2 |
| own_phys | 0.0121 / 0.057 / 96.6 | 0.0121 / 0.056 / 96.7 |
| own_bio | 0.0298 / 0.141 / 94.6 | 0.0296 / 0.142 / 94.6 |
| all 11,188 tokens | 0.0168 / - / 95.6 | 0.0169 / 0.069 / 95.6 |

Behind position 2048 (4,424 tokens): KL 0.0155, top-1 95.4. The program adds no measurable error to that of the weight formats.
Bounds from here on, over the four texts together: KL mean at most 0.020, top-1 at least 95.0, and behind 2048 no worse than before it by more than
1 point of top-1. They hold for every program (one user, 16 users, prefill) and every change of precision.

Open: the served tokens are 0.032 +- 0.008 nats more surprising than fp32 sampling at 0.9 gives. Of this the weight formats explain 0.015 (device
logits), the sampler nothing: -0.0003 +- 0.0005 with its arithmetic on the host (2.9 million draws), +0.003 +- 0.003 on the boards (tests/test_sampler.py,
148,480 draws, both decode programs, temperatures 0.6 to 1.2: every draw is the token the host computes; draws made 3 % too warm on purpose are
rejected). By reading, a request's temperature reaches both programs unchanged. Unassigned:
0.017 +- 0.008 (2.1 standard errors): retokenised ids, the 16-user program that served most of these tokens, or chance. To be repeated on replies
logged with their ids.

### Which positions count (10:00Z)

fp32 itself predicts text it did not write almost arbitrarily: in mixed4k NLL 7.3 nats on tool output (35 % of tokens above 10), 1.6 on the assistant's
tokens (median 0.00); own_chem 0.72; the reference is proven against HF's classes (ref/check_hf.py). Likely the model was never trained on those roles.
There small errors flip a confident prediction (position 2083: ' engine' at 0.996 before a line number; both our decode programs are 12 nats off). So KL
and top-1 are judged only where the next token is model-written. The two outliers 2041 and 2083, open since 08:00Z, are such positions.

## Stack of every kernel (2026-12-26 06:41Z, tools/stack_check.py, commit 6499be7ae6f)

Worst-case stack depth over the linked code, firmware frames included, against each RISC's local memory: 413 variants of 95 kernels of 73fad0f51f3
(same kernels as ee330d86fab), one user, 16 users, prefill at 128, 512 and 2048, verify pass. No overflow; least left 1220 B (u_w_c, trisc0).
Overflows existed only in the second 16-user sparse version (HY41_SPARSE=2, never the default, never served) before 3de1564990d, by up to 1104 B,
silently into the selection's notes; results of those builds are not used. Since then its u_k_b has 180 B left. Validated on the known fault of
8c582356650 (1076 B). Not covered: an array written past its end; for 130 compute variants the buffer formats come from a build with other defines.

## Prefill at 128 and 512 tokens, qualified (2026-12-26 07:06Z, build ee330d86fab; kernel jobs on 73fad0f51f3, same kernels)

| Prompt | Prefill ms | With first token ms | KL to forced decode | KL to fp32: prefilled / forced |
|---|---|---|---|---|
| code 129 | 87.1 | 95.1 | 0.0043 | 0.0317 / 0.0299 |
| reason 300 | 136.9 | 147.2 | 0.0010 | 0.0072 / 0.0085 |
| code 513 | 138.9 | 146.7 | 0.0002 | 0.0068 / 0.0058 |
| code 641 | 224.1 | 232.7 | 0.0008 | 0.0040 / 0.0052 |
| agentic 1500 | 417.7 | 425.5 | 0.0021 | 0.0132 / 0.0119 |

KL over the 101 or 151 assistant tokens behind each prompt. Experts and weights right for every token in 24 cases (layers 2, 5, 11; 4 texts); six-layer
chains 13.09 ms (128) and 19.96 ms (512), 53,952 expert tasks without a wrong sum, same bits on used memory. Soak: 600 mixed chunks in 76 s with
1-user and 16-user steps between them, no stop; a fixed prompt directly behind a 16-user step has the same bits all 13 times. A sum falsified on
purpose ends in an exception after 31.9 s. Memory per chip 684 MB with traces.
Not shown by this: the same soak was not run on the old counter, so its rate of hangs is unknown; 76 s is short against hours of serving; the 16
users sat at position 50, long contexts in all slots are the next soak.

## Prefill at 128, 512 and 2048 tokens, qualified (2026-12-26 09:05Z, jobs p_q_* on 8c3ef958bc6)

| Check | Result |
|---|---|
| Decode from one restored state, 21 times 52 steps, prompts of 2049 and 2460 tokens | logits and all state equal (before 88d229b476c: 8 of 8 different at 2049) |
| Six-layer chains at 128 / 512 / 2048 | 13.1 / 19.9 / 51.7 ms; residual error 4.06e-2 / 4.08e-2 / 3.85e-2; repeats bit-equal; no wrong expert sum |
| Choice of experts and their weights, 36 cases (layers 2, 5, 11, four texts, three sizes) | 0 wrong; at 128 two of the texts are the same |
| A sum falsified on purpose | exception after 30.2 s |
| Soak: 600 chunks (195 / 205 / 200 of the sizes) in 348 s, 1- and 16-user steps between | no stop; 32 checks of logits, the slot's state, the 16 users' tokens and all other state equal |
| KL of prefilled against forced decode, six prompts | 0.0006 to 0.0041; against fp32 at most 0.0023 above forced decode |

Memory per chip 816 MB with traces. Splitting: the chunks of a prompt are chosen by measured time (87 / 138 / 350 ms), so 641 tokens are 512 + 128
and not one chunk of 2048 (346 ms against 224); 1025 to 2048 tokens are one chunk (350 ms against 414 to 552 before).
Chunks behind a cached prefix (p_edge, 6589ac86be5): seven prompts whose chunks start at 256, 768, 2304, 2816, 3072 or 4864, whole model: KL to the
golden 0.0798-0.0881 (mixed4k 3150; forced 0.0826), 0.0145 (agentic; 0.0119), 0.0052 (code; 0.0056), 0.0171 (long32k 7019; 0.0186), repeats equal.
Known gap: in the soak each prompt met the same kind of garbage every time; 2049 and 2460 are covered with both kinds by the first check, 129 and 2048
not yet (corrected test queued).

## Next build 6ccbcdf5d03: prefill with the multicast rule and the faster shuffles (10:31Z, jobs p_n1_*)

| Prompt | Prefill before (8c3ef958bc6) ms | Now ms | With first token ms | KL to fp32: prefilled / forced |
|---|---|---|---|---|
| code 129 | 87.2 | 62.4 | 70.4 | 0.0343 / 0.0323 |
| reason 300 | 136.6 | 100.8 | 111.2 | 0.0092 / 0.0111 |
| code 641 (one 2048 chunk) | 345.6 | 255.6 | 266.0 | 0.0062 / 0.0056 |
| agentic 1500 | 348.6 | 256.2 | 272.5 | 0.0142 / 0.0119 |
| mixed4k 2460 | 494.6 | 366.0 | 389.2 | 0.0075 / 0.0087 |
| mixed4k 3150 | 708.7 | 521.6 | 545.9 | 0.0843 / 0.0826 |

Six-layer chains 9.41 / 14.42 / 37.85 ms at 128 / 512 / 2048 (13.06 / 19.91 / 51.73 before), every accuracy line as before. All seven jobs passed: experts
right in 36 cases, seven prompts behind a cached prefix with the same KL as before, a wrong sum ends in an exception after 31.0 s, soak of 600 chunks in
490 s with both kinds of garbage, 40 of 40 repeats of logits and state equal. Traces 24.5 MB per chip.

### Server session on 6ccbcdf5d03 (10:58-11:17Z, log 1226_105738_serve8000): stopped, build not released

128 in / 128 out at one user: first token 75.2 ms, 159.7 tokens/s (5 requests; 100 requests: 76.0 ms, 159.6). First token by prompt length, two requests
each: 128 0.075 s, 512 0.118, 2048 0.282, 4096 0.586, 8192 1.231, 32768 5.601. API parameter tests 22 of 22. The 131,072-token prompt with 640 tokens of
the model's own was answered; 82 of the calibration requests too.
**Defect, open: at 11:16:50Z, about 30,000 16-user steps into the session, a step gave no tokens** (feed 61909, 10 s; two rows in use at about 38,162 and
27,278; the younger request had 86 tokens out, so about 85 steady steps after the last forced one, and before those a short prefill chunk behind a cached prefix) and the server ended. The process left no dump, so it is not known whether the chips or the host's loop stopped. The qualification had
run 7,200 steps of 16 users: too few for a fault this rare. SWE-bench short was cut off by it and has no result. From now on: the backend prints the host
loop's state and its last 48 operations before it ends (HY41_TRIAGE: also a triage dump), and tests/test_soak.py mixes all served programs for as long as asked.

**Cause (shown, 11:44Z).** On the 16-user program's user cores the lists sent by the K cores share L1 with the same cores' histograms. List r counted as arrived
when a word equals seq<<6 | r, and before it arrives that word holds two histogram counts. seq counts sparse layers since the program was loaded, so at seq 1024
(layer 9 of the 86th step) the counts (0, 1) are the flag. The user core then goes on without the list: groups missing in one selection, or a garbage length
and a copy over its own L1, which stops the chips. Evidence:
- Reproduced without a server (test_soak on this build, 11:40Z, log 1226_113118_soak): no tokens for feed 5610; the host loop had answered all 5,609 feeds.
- L1 read while it hung (soak1.triage.1.npz): step 86 since the load, layer 9, seq 1024; one user core (row 0 at 17,085, chip 1) with its area overwritten 570 KB
  behind the list's start; every other core waits for it.
- tests/test_v_sel.py at seq 1024 stops on this build's kernels in the same way (log 1226_113655_v_sel).
The qualification passed step 86 only with rows below 2048, where nothing is selected. This hole is in HY41_SPARSE=2, the default since 36c5173fa85. The older mode HY41_SPARSE=1 has one of the same kind in
another place (tiles' flags under window data, tt/kernels/flags.md), never seen to act; it is not served any more and will be removed. Fix: a flag
no count can equal, and the histograms' own flags cleared before the query goes out; it goes in together with a second hole found on the way (a K core without
work did not wait for its compute threads): 9ce1b20a885. test_v_sel: the three cases that stop the old kernels pass on the fixed ones.
Search for the same in all programs (tt/kernels/flags.md, tests/test_flags.py, test_flags16.py): one-user decode and prefill have none, by reading; the verify
pass (not served yet) had one, fixed; the served 16-user program's 169 waits are listed by the test, none left. A wait without an entry fails the test.

**Qualification of 9ce1b20a885 so far.** Soak (tests/test_soak.py 25 min, wait limits, log 1226_115203_soak): 76,339 steps of 16 users and 5,883 of one in 794
stretches of changing sets of rows, 1,602 prompts read again from snapshots between them: 0 tokens or first tokens differ, no wait gave up, longest wait for a
step 31 ms. The same test (its first version) on 6ccbcdf5d03 stopped after about 5,500 steps. Repeat, 16 users (log 1226_115157_step16): 172,800 of 172,800 rows
bit-equal at 1000, 2060 and 3700.

Two long rows alone (log 1226_120919_step16): long32k behind 32,768 beside a row at 24,000: KL 0.0183, top-1 95.56 over 383 positions (as beside 15 others
before the fix); all 384 steps of both rows bit-equal when the program was loaded at another step, so sparse layers 1024 and 2048 fall elsewhere.

Twelve pairs of long rows (log 1226_120923_step16): 3,840 of 3,840 rows bit-equal through sparse layers 1024 and 2048 after a load (two rows held infinities that
the test itself had made by reading a block nobody had written; corrected). Texts (1226_120927): KL 0.0169, top-1 95.69 over 11,188 positions, 95.43 from 2048 on,
every digit as on 6ccbcdf5d03. Speed (1226_120931): 23.33 / 21.64 / 22.39 / 32.89 ms per step at 4K / 32K / 128K / 1M, as before. Open: the speed test's checksums
beyond 4K differ from the old build's; suspected is the test (its rows write blocks that they also read at older places), corrected and queued on both builds.

**Server session on 9ce1b20a885 (13:01-13:49Z).** 100 requests of 128/128 in a row: 161.5 tok/s, TTFT 80.4 ms; the 128/128 point: 161.6 tok/s, TTFT 81.4 ms.
TTFT by prompt length: 128 0.082 s, 512 0.121, 2048 0.302, 4096 0.615, 8192 1.275, 32768 5.701 (1-9% above the session on 6ccbcdf5d03; the fp32 reference ran on
the host's CPUs at the same time, effect not separated). 22 API tests: 22 passed. Determinism: rc 1, the seven known differences between a request alone and beside
others (two programs), token by token those of the last session. Pair test: every figure as in the last session.

SWE-bench Pro short (swe-short-2, 13:12-13:43Z): 2 of 2 solved (ansible, teleport), 113 requests, 0 errors, 4.24M prompt tokens of which the adapter took 4.12M from
its snapshots (figure of the whole session), 49,515 tokens written, 1,798 s of wall time beside the calibration load (14 more requests) and, until 13:26Z, the check
that forced host sampling. Too few tasks for a statement on the gate. Calibration text: 87 sequences, 624,805 tokens, 525,940 the model's own, none from an eval.
Steps sampled on the host in the session up to 13:43Z: 19,959 of 88,378 = 22.6%, 18,025 of them by 13:25Z from the checks that ask for log probabilities (API tests,
pair, repeat); from 13:26Z on almost none.

GPQA-10 (gpqa10_c, 13:43-13:49Z, 10 at once): 10 of 10, 87,532 tokens, none cut off, 358 s of wall time; 0 of 37,564 steps sampled on the host. The session ended at
13:49Z without a stop: 9ce1b20a885 is the first build with prefill and 16 users that passed all of it, and the one to go back to. Not run in it: the repeat check
beside 15 others, the 16-user speed sweep and the mixed load (next session).

Known limit, seen in this session: one running request with `logprobs` has the whole batch sampled on the host. 16 running requests then get 150-190 tok/s in total
(93 ms per step) instead of 580-660. The repeat check beside 15 others did that to the SWE tasks and the calibration text from about 13:13 to 13:26Z; I stopped it
without a result and it runs alone in the next session, on both ways (token chosen by the device, and with log probabilities).

Verify pass of the drafter (not served yet), all four own_* texts, passes of 4 and 5 consecutive rows in turn (log 1226_132957_spec, 4d95dc01f84): KL 0.0169, top-1
95.69 over 11,188 positions; below 2048 0.0177 / 95.77, from 2048 on 0.0158 / 95.57: inside the bounds, and as the two served programs (0.0167 / 95.64 and 0.0169 / 95.69).
Paired by position with the one-user program: together KL +0.00023 (95% interval +0.00001 to +0.00045), top-1 +0.05 points; from 2048 on +0.00052 (+0.00016 to
+0.00089), which comes from own_quantum (+0.00116, +0.00042 to +0.00190; the other texts contain 0): cause open. Changes between one user, pass, 16 users and prefill:
12 of 12 bit for bit (log 1226_140008). The drafter's own program hung in its first run (1226_135945); a fault found in the code is fixed (dd73cdf633f), and the rerun is right (1226_140937):
the token streams of rounds with 2 and 4 drafts are those of single rows, greedy and at temperature 0.9 (160 tokens each, one text, past 2048). Measured there: greedy
183 (4 drafts) and 186 tok/s (2 drafts), at 0.9 133 and 166, against about 160 without drafts; the 222-244 tok/s calculated before were too high. The pass takes 8.96 /
10.42 / 13.54 / 20.31 ms for 1 / 2 / 4 / 8 rows at 2520 (4 rows were 11.88 before the K cores' multicasts became single writes); all 80 positions bit for bit the same
for any number of rows (1226_140943). It is served only if it brings at least 10% at temperature 0.9.
Those 160 tokens accepted less than the four texts do (host, 11,156 positions, at 0.9: 1.78 / 2.32 / 2.67 / 2.88 tokens a round with 1 / 2 / 3 / 4 drafts, the same past
2048). Measured rounds with the engram tables in RAM, as the server has them (1226_141631, from
2315): 10.71 / 11.82 / 12.91 / 14.14 ms with 1 / 2 / 3 / 4 drafts, the pass alone 9.49 / 10.63 / 11.63 / 12.77 ms. With the four texts' acceptance that computes to 196 / 205
/ 204 tok/s with 2 / 3 / 4 drafts at 0.9, about 28% over 160; the 160 tokens on the boards gave 168-171 at 0.9 and 189-196 greedy. The slower rounds above (12.27, 23.5 ms
and 13.54 ms for 4 rows) had read those tables from disk. The K cores' single writes cost nothing: 10.94 ms for 4 rows at position 80 with and without them (1226_141923,
1226_141932).

Measured on the boards (1226_142924, own_chem, 400 tokens a run, not yet through the server), tokens/s, mean over the runs (lowest to highest); all 30 streams are those
of single rows:

| From position | Temperature | Runs | 2 drafts | 3 drafts | 4 drafts |
|---|---|---|---|---|---|
| 700 | 0.9 | 4 seeds | 197 (194-200) | 207 (201-212) | 212 (207-219) |
| 700 | greedy | 1 | 195 | 207 | 207 |
| 2300 | 0.9 | 4 seeds | 196 (190-209) | 206 (196-223) | 205 (195-219) |
| 2300 | greedy | 1 | 195 | 205 | 203 |

Changes between all five programs (one user, 16 users, prefill, pass, drafter): 40 of 40 without a differing logit (1226_145306). A stop of the boards in a test of
single stages (14:39Z and again 14:59Z, dump dfly_1226_150003) came from the test: it cut the one-user program inside a layer, whose readers then wait for an item that
is not there; complete programs end with a layer. 20 of 20 repeated starts gave the same logits (1226_150406). In the
server's code since 6fa4716d2b4, HY41_SPEC=0 by default until a build with it has passed soak and server session. Soak passed (1226_151445, 30 min, HY41_SPEC=3): 63,787
steps of 16 users, 75,581 tokens of one user in 26,696 rounds (2.85 a round, 13.26 ms), 1,809 prompts, 0 wrong. In 15 of its 16 slots the one-user program without drafts
chooses another token somewhere in 400; whether precision alone explains how early is being counted. The 16-user sweep and the mixed load are measured on
that build, not on 9ce1b20a885.

One text only; the acceptance here (2.62 and 2.70 tokens a round with 3 drafts) is that of the four texts (2.67 and 2.65). Planned setting: 3 drafts.

(The table of item checks that fail at their first limit is in REPORT.md.)

The bounds that decide what is served, KL and top-1 on own_* against fp32, were not changed by any of this.

**What the 32K accuracy stands on:** long32k's assistant turns are written by hand (ref/texts.py), not by the model. Behind about 4,200 tokens there is no figure
on the model's own text yet. Coming: 640 own tokens behind 130,432 (own_131k, fp32 reference running) and own_swe32k, 36,864 tokens of one agent run of
swe-short-2 with 17,509 own tokens, 15,820 of them between 16K and 36K (reference running since 13:46Z; for measuring only, not for the weights' fit).

"batch_repeats: false" in the pair test of this session: the second run beside others started at a cached prefix (seats 300/0, then 300/256; the cache cannot
be reset while requests run), so its chunks differ. Expected to explain the difference; to be checked with a cache key per run.

### One user on 6ccbcdf5d03 (10:58Z, logs 1226_100101_repeat, 1226_105042_model)

Repeat: 0 of 30,000 positions differ (20 rounds at 1000-1499, 2060-2559, 3000-3499). Accuracy on the four own texts, 11,188 positions: KL 0.0167, top-1
95.64; below 2048 0.0177 / 95.77 (6,764), from 2048 on 0.0153 / 95.43 (4,424). Free run 6.24-6.31 ms per step at 2200-4200 tokens (6.49 before at 4096):
the owners' parts are sent while the matmul makes them (a2318207b98; 0.17 ms expected). own_bio (all below 2048) has the same digits as before.

### 16 users on 6ccbcdf5d03, second sparse version (10:46Z, logs 1226_100028 / 100033 / 100037_step16)

| Context | Free run: ms per step | tokens/s, all | per user | One counted step: ms | experts per layer | Floor ms | DRAM utilization |
|---|---|---|---|---|---|---|---|
| 4096 | 23.34 | 686 | 42.9 | 23.53 | 161.8 | 17.16 | 0.73 |
| 32768 | 21.72 | 737 | 46.1 | 21.64 | 134.9 | 15.19 | 0.70 |
| 131072 | 22.53 | 710 | 44.4 | 22.32 | 132.4 | 15.58 | 0.70 |
| 1048576 | 32.85 | 487 | 30.4 | 33.68 | 136.5 | 21.41 | 0.64 |

16 different texts of 3840 real tokens; longer contexts repeat each user's blocks in the page table (times, not accuracy). Utilization is that of a fixed
step whose experts are counted. Gap at 32K: experts 2.65 ms, sparse layers 1.76, window layers 1.42, engram 0.29; at 1M the sparse layers 7.4.
Repeat: 115,200 of 115,200 rows equal (16 / 16 / 4 rounds at 2060-2259, 3700-3899, 1000-1199). Accuracy, 11,188 positions of the four own texts: KL
0.0169, top-1 95.69; below 2048 95.86, from 2048 on 95.43 (difference -0.43, 95 % interval -1.20 to +0.35); at 32K (8dac547f319, same kernels but for
the links and top-k) 0.0183 / 95.56.

## Second 16-user sparse version, 42 layers to 4096 positions (6cf56eb5ccf, log 1226_062535_step16)

PASS, 12559 of 12559 rows bit for bit. KL mean / top-1: reason 0.0106 / 96.4, code 0.0095 / 98.2, agentic 0.0136 / 96.9, mixed4k 0.0352 / 94.1
(version 1: 0.0107 / 96.2, 0.0097 / 98.1, 0.0134 / 97.2, 0.0389 / 93.0). Not the default yet: times with 16 different texts, more text beyond
position 2048 and 32K come first.

## Speculative decoding, step 1: verify pass (07:20Z, a9ac30ca213, off, not served)

One pass over 42 layers for several rows of one user: 4 rows 11.0 ms at position 80 and 12.3 ms at 2520 (one-user step 6.5 ms), 8 rows 14.4 / 17.1 ms.
At temperature 0.9 with 3 drafts that would be about 1.41x at 11 ms, 1.27x at 12.3 ms, 1.21x at 13 ms (stop). Rows equal one row per pass bit for bit.
KL on model-written tokens as the one-user program's (0.0091 / 0.0184 / 0.0074 against 0.0091 / 0.0177 / 0.0080).
Open defect: at positions 2040-2150 of one text (tokens not written by the model) the pass differed from the one-user program by KL 0.41 mean, 20 at
one position; cause unknown, no further step before it is explained. Open check: positions 0-79 KL 0.0212 against a limit of 0.02 FAILS; the
agent had narrowed that check to model-written tokens; the original is put back beside the new one.

### Its speed with 16 different texts (ec9c1931a0c, log 1226_065558_step16, PASS)

| Context | Version 1 ms | Version 2 ms | tokens/s, 16 users | Experts per layer, mean (min-max) | Floor ms | DRAM utilization |
|---|---|---|---|---|---|---|
| 4K | 30.5 | 23.36 | 685 | 159.3 (124-189) | 16.96 | 0.73 |
| 32K | 29.6 | 21.75 | 736 | 132.8 (98-175) | 15.02 | 0.69 |
| 128K | 32.9 | 22.53 | 710 | 126.6 (95-170) | 15.11 | 0.67 |
| 1M | 117.5 | 33.07 | 484 | 130.3 (98-169) | 20.91 | 0.63 |

Experts are counted in the last of 100 steps, ms are the mean of the 100. 32K is faster than 4K because its text happens to need fewer experts.
Above 4K each user's own 3840 tokens are repeated through the page table: all keys are read and scored, but it is not real long text.
Gap at 32K, 6.7 ms, first split: fixed part of the experts 2.7, sparse attention 1.8, window attention 1.5, head and start 0.4, engram 0.3.

## Defect: decode past position 2048 did not repeat bit for bit (07:38Z to 08:39Z, fixed in 88d229b476c)

Seen as prefill of 2460 tokens that gave other logits in 2 of 3 repeats. Prefill is not at fault: its whole state in DRAM is equal in 30 of 30 fills
(2460, 3150, 2049, 1500 tokens, garbage written first). The one-user decode program was: from position 2048 on, all 20 of 20 rounds of the same 500
steps differed (tests/test_repeat.py, 42 layers), logits by up to 20, up to 12 % of the top tokens; positions 1000-1499 were equal.
Cause (found by the agent that wrote these kernels, by reading): the hub core multicasts the list of chosen token groups to all cores, itself included,
rounded up to 16 bytes. If its own copy lands after it has added the token's own group, up to 3 old words overwrite that entry, and the new token
attends to another group instead of the tokens just before it. Needs: no candidates left at the cut, a list length not a multiple of 4, a token that is
not the first of its group. Direct proof (tests/test_choice.py): scores, histograms, cut and chosen groups right, only that entry wrong.
Fix: the hub waits for its own copy. Also fixed on the way: 10 counts sent behind their data without a flush (c465b7f06c0; real, not the cause), and a
send buffer for the histogram that a second round could overwrite (now two).
After the fix: 0 of 30,000 positions differ (20 rounds at 1000-1499, 2060-2559, 3000-3499).
Affected: everything measured with decode past position 2048 before 88d229b476c, one user and 16 users version 1: GPQA-10 of 05:22Z, the pair probe, the
determinism check, accuracy past 2048 (own_* there: KL 0.0155, close to the simulation, but to be measured again). Version 2 of the 16 users sends its
list another way. Why it was missed: rows and programs were compared within a step, repeats only up to 1500 tokens.
Standing checks from here on: repeats of the same steps past 2048 (test_repeat.py), the soak with prompts of 2048, 2049 and 2460 tokens and the state.
2048-token chunks, first numbers of the whole model: 8193 tokens 1514.8 ms, 7019 tokens 1483.9 ms, 3150 tokens 716.6 ms, 1500 tokens 352.1 ms (417.7
with 512); 816 MB per chip with traces.

## Risk: overlapping multicasts (found by reading 2026-12-26 09:20Z, no hang traced to it; fixes for the next build)

Blackhole's NoC can lose a flit and hang if a multicast with path reservation (tt-metal's default) is refused two or more hops from its sender because
another multicast holds the virtual channel there (tt-isa-documentation, BlackholeA0/NoC/MemoryMap.md; tt-metal's cq_dispatch.cpp:762 works around it).
Our prefill matmuls do overlap ('I have room', 11 cores of a row at once); in decode there are candidates. 1,200 soaked chunks ran without a hang. A
hang would end in the 30 s timeout and a reset, not in wrong output. Decision: test sessions run; the release build keeps the rule everywhere (one
multicast at a time on the same routers, acknowledged before the next). All kernels are audited (table beside the kernels and in PREFILL.md).
Probe (09:27Z, commit 9b3ced467ee, all four chips, 20 s per pattern, no model): 0 lost in 4.1e9 successive multicasts of one sender, 1.4e10 overlaps of
11 senders in a row (prefill's matmuls), 6.6e8 of 8 senders into one box, 1.0e8 of the two lanes. It never provoked the fault, so it bounds the rate for
these patterns and refutes nothing; overlaps with other senders are expected numbers, not counted. Prefill breaks the rule in three stages (matmuls,
sliding and sparse attention), each with a fix of about no cost; in decode the same sender's pairs get linked and two sends get an order (under 10 us per
step); the two lanes stay as they are, their trees join at the first router.
Prefill's matmuls with the rule (p_rule1, one measurement each, five matmuls of a layer alone): 839 -> 370 us at 128 tokens, 850 -> 424 at 512, 1061 ->
866 at 2048, same bits: faster than before. A stop at
09:34Z (p_fmm2, an experimental variant in no build) was a bug of that variant: counts written to addresses not aligned like their source modulo 16.

## Better rounding of the bfp4 experts: bound (08:00Z, host simulation)

Of the KL of 0.0169 the bfp4 experts cause nearly all: on own_phys + own_bio 0.0186 as on the boards, 0.0183 with only the experts in bfp4, 0.0019 with
everything in bfp8. Calibrated rounding (same format and size, no cost in speed) leaves 0.37 to 0.49 of the experts' output error on layers 2, 5
and 11, 0.71 in the worst case (own_bio, layer 5), so an expected KL of about 0.008. Estimate calibrated on GPQA-10 replies; weights that ship are
calibrated only on text we generate ourselves from prompts of no benchmark, since GPQA Diamond, SWE-bench Pro and Terminal-Bench are reported.

## 16 users: the decode table on a synthetic state (REPORT.md until 2026-12-27 17:40Z)

**The older table below is too good above 4K: its state is synthetic (found 2026-12-27 16:22Z).** That test repeats each user's 3,840 tokens through the page table and sets the position forward, so the window rows stand at wrong distances, greedy text loops
(at 32K 11 of 16 users have fewer than 20 different tokens in 256) and fewer experts are read: 135 per layer at 32K instead of 172, 738 tok/s instead of 677 (greedy). The state itself is handled correctly (1227_162224_step16: the one-user program
gives the same 256 greedy tokens for the three users that loop most, and at temperature 1 all 16 have 39 to 127 different ones), so comparisons of builds in it stand.

16 users with 16 different texts (25b8830d868, whose 16-user code is that of d5da20123ad; HY41_ROT=4, HY41_SUM=1; log 1226_204136_step16, one run). The fixed step is the same
step 96 times; its experts are counted, and floor and utilization belong to it. Tokens per second are the free run's (100 steps):

| Context | Fixed step, ms | Free run, ms | tok/s, all | per user | Experts read per layer | Floor, ms | DRAM utilization |
|---|---|---|---|---|---|---|---|
| 4096 | 23.42 | 23.12 | 692 | 43.3 | 161.7 | 17.15 | 0.73 |
| 32768 | 21.48 | 21.69 | 738 | 46.1 | 134.6 | 15.16 | 0.71 |
| 131072 | 22.30 | 22.62 | 707 | 44.2 | 133.1 | 15.63 | 0.70 |
| 1048576 | 32.74 | 32.56 | 491 | 30.7 | 132.3 | 21.07 | 0.64 |

Against the settings before (ROT=1, SUM=0; 1226_151540) the fixed step is 0.15 / 0.20 / 0.22 / 0.32 ms faster; two runs with equal bits differ by up to 0.02, four at 4K by up to 0.05. The figures that
stood here before (21.64 / 22.32 / 33.68 from 32K on) had other blocks in the page table and cannot be compared.

Place inside a page of 32 tokens, measured 2026-12-27 (same synthetic state, 1227_130223 and 1227_143248): with users spread over places and pages the fixed step at 4K / 32K / 128K / 1M is 20.8 / 20.7 / 21.8 / 31.4 ms, with all at the first place 23.4 / 21.4 / 22.3 / 32.6;
the worst place at 32K (all at 24) costs 0.2 ms more than the first. The first place, used in the table, is therefore not a favourable one. Other tokens are read at other places, so part of the difference is experts, not small reads.

Gap at 32K with 16 users (6.3 ms): experts 2.56, sparse layers 1.77, window layers 1.26, start, head and between steps 0.42, engram 0.29; at 1M the sparse layers 7.1. The pool holds 1.5M
tokens, so 16 users at 1M at once do not fit (not required). Part by part: DESIGN.md (one user), DECODE16.md (16 users).

## Open points and defects as REPORT.md listed them until 2026-12-27 18:15Z

- **Defect in 0c4763cf7d0 with drafts on (HY41_SPEC), found by reading at 19:51Z, fixed in 24d9962187c, shown on the boards (1226_202538_spec):** a reply that reaches position 1,048,573 makes the drafter read 64 bytes past the slot's page table into L1 where weights lie
  (sparse layer 0's latent norm, pooled-key matrices); from then on other requests' tokens can be wrong as well, until the program is loaded again. Not possible with `--max-model-len` below 1,048,576. No session has come
  near it (longest prompt 131,072). Fix: rounds stop at 1,048,572, the last tokens come from single rows of the pass. On the host's stand-in 60 of 60 runs at the table's end are wrong without it, 0 of 100 with it. On the boards with it the words behind the table and a second user's tokens are unchanged; without it 52 of 96 cores' words and 75 of the second user's 100 tokens change.
- **Reference at 131,072 (own_131k): one of its controls failed at its first limit and stays recorded as failed.** The first 2,048 tokens computed alone differ from the long run by KL 0.0131 at position 1,715 (limit 0.01; mean
  1.2e-5, limit 1e-4). Cause shown: in layer 27 the scores of the 16th and 17th expert are 4.5e-8 apart, below what fp32 resolves; with the other expert taken the short run gives the long run's state to 1.5e-6. A second
  control (2,304 tokens alone) agrees on all 2,048 positions, KL at most 2.7e-8. So the reference is used. No second fp32 run covers the 640 scored positions near 131,072.
- Not a defect: `tests/test_spec_far.py ties edge rounds` ended with rc 124 at its 500 s limit (1226_212811_spec, 22:58Z) and was taken for a stop. The kernel cache shows prefill kernels compiled for the first time until
  22:57:31, so the tests had about 30 s, too few for the last case. The same order again, with that case four times (1226_231535_spec): PASS; rows on both sides of 2,048 in one batch and 400 tokens by rounds across it the
  same as single rows, every list 512 groups also with more than 128 equal scores (a count "instead of 512" in the first log was the test's mistake), no wait gave up. With a page table that grows block by block, as the server
  writes it, 700 tokens by rounds from 1,792 are those of single rows too (1226_213338_spec). No soak has crossed 2,048 by rounds yet; the next one counts the crossings and fails at 0.
- Not a defect, drafter's pass: with the first search window of the scores moved (a test switch) the logits differ in 64 of 64 positions (1226_232021_spec). Both windows choose exactly: in the last sparse layer the 511 best of
  the device's own scores, 0 of 256 lists wrong in the pass and 0 of 32 in the one-user program (1226_233848_spec, 1226_233850_spec; judged on the host, one planted wrong group found in 288 of 288; the tests' own rc 1 is an
  overflow of 16-bit page numbers in the test). In the first sparse layer all 512 lists of the two runs hold the same groups, 380 in another order; the order changes last bits, and later layers then differ in about one
  group per list. 0 of 12,144 cuts on real text lay outside the usual window. Open: how far such last bits may move a single sharp position (at 8,197 one token has 0.96 in the one-user program, 0.99 and 0.13 in the pass
  with the two orders), and which value fp32 has there.
- **Defect in the drafter's pass, in every build with HY41_SPEC up to 45c2d316280, found by the same run (21:05Z), fixed in c237ce35c87, shown on the boards:** with 4 rows the sparse attention works in parts when one chip
  has more than 72 units of the rows' chosen groups; the next part was read into the memory from which the last one was still being sent, so a row's tokens depended on what the other rows contain. Now nobody reads before all
  cores have finished the part. Same tokens, logits of 4 rows against single rows, positions that differ (`tests/test_spec_far.py`):

  | Text, lengths | Batches in parts | Without the fix | With it |
  |---|---|---|---|
  | real, 8K and 32K, parts forced (limit 40) | 3,680 of 3,680 | 37 to 64 of 64 in every case | 0 of 64 in every case |
  | page table that repeats a prompt, 8K to 1M | 5,674 of 22,080 | wrong from 32K on | 0 of 64 in all 48 cases |
  | real, 8K to 1,047,808 at 8 lengths, not forced | 179 of 14,720 with the fix (1.2 %; not counted without) | 0 of 64, and 200 tokens by rounds as single rows | the same (bf654be3850, 1226_212812_spec; its rc 1 is only the wrong count of groups) |

  With both fixes a reply runs to the very end of the context by rounds: 511 tokens up to number 1,048,576 the same as single rows (`tests/test_spec_end.py` on bf654be3850, 1226_212815_spec; before, they differed from 1,048,080).
  The one-user and 16-user programs do not contain the code. The served figures of 0c4763cf7d0 with the drafter were taken with this fault in the build; not repeated, the drafter is off in this run.
- **Second fault at the end of a 1M context, in every build so far:** a cached start inside the last 2,048 tokens that is no multiple of 2048, with a long rest behind it, chose a chunk whose size reaches past 1,048,576; an
  assertion then ended the server (no wrong data). Fixed: `Prefill.take` knows the start and leaves such sizes out; `tests/test_p_take.py` (host) sees the fault without it and none with it.
- Drafter: its replies part from the one-user program's as often as the two programs' logits predict (2.7 % a step measured at 0.9, 3.5 % predicted, 95 % interval 2.7-4.3); every sampled token
  is the host's draw from the program's own logits (14,400 single steps, 1,280 rows of passes).
- 16 users, shorter partial sums (HY41_SUM=1): the layer 2 check "experts chosen as the reference" gave 14 of 16 users and FAILED (15 needed). The one more was a near tie, but the routing scores'
  error had grown in all six comparisons (rms 8.0e-5 to 1.07e-4, 186 users), so those sums are exact again (e0426d59f44): scores and choices bit for bit as before, the check passes. In the
  sparse attention they stay: the error is larger at 63 and smaller at 61 of 124 positions, the chosen groups are the same but for one. Fixed before its numbers: they stay only if the whole model's KL
  rises by at most 0.0003 (upper end of the 95 % interval at most 0.0008) against the old settings, on own_* and on own_swe32k. Measured, new (HY41_ROT=4, HY41_SUM=1) less old (1, 0), same positions, one build:

  | Texts | Positions | KL old, new | KL difference (95 % interval) | Top-1 difference, points | First token right only with new / only with old |
  |---|---|---|---|---|---|
  | four own_* | 11,188 | 0.01691, 0.01696 | +0.00005 (-0.00022 to +0.00033) | -0.18 (-0.37 to +0.01) | 54 / 74 |
  | own_swe32k | 17,509 | 0.00831, 0.00821 | -0.00010 (-0.00028 to +0.00008) | +0.05 (-0.10 to +0.19) | 87 / 79 |

  Inside the bar in both: they stay (0.3 to 0.4 ms per step). Against it, outside the bar's wording: on own_* from position 2,048 on alone (4,424 positions) KL +0.00043 (-0.00013 to +0.00099); top-1 is lower on each
  of the four own_* texts and on mixed4k (186 positions, 1 / 4). own_swe32k, nearly all of it behind 8K, shows neither. Logs 1226_181328, 1226_173654, 1226_181141, 1226_173701.
- Verify pass on own_quantum from position 2,048 on: KL +0.00116 (95 % interval +0.0004 to +0.0019) above the one-user program, cause not found. The pass misses fewer of the reference's token groups than the
  one-user program (4.0 against 4.6 of 511, layer 41), 50 of 2,048 positions make 76 % of it, all far from fp32 in both programs; it does not come back on own_swe32k (+0.00011 over 17,509). Over the four texts together +0.0002.
- Sums per head and others in the table above fail at their first limits.
- Better rounding of the bfp4 experts (same size and speed; KL 0.0169 -> 0.0125 in a test fit): fit for shipping waits for the references' CPUs; it changes accuracy only.

## One user: decode table of bc549f4121c (REPORT.md until 2026-12-27 18:20Z)

One user, fitted experts, ring 56 + 8 and the faster choice of groups (default since bc549f4121c; run 1227_111516_spec, `tests/test_one_ab.py`, 2026-12-27 12:34Z: 256 sampled free steps at each context, three turns, every
block of the longest context its own; 1M is 1,046,528). Tokens and all 120,832 logits equal the build before in all 256 steps on text and 256 free steps at every context. To be repeated on the final build:

| Context | ms per step | Floor, ms | DRAM utilization | tok/s | ms per step before, same run |
|---|---|---|---|---|---|
| 4096 | 6.14 | 4.79 | 0.78 | 163 | 6.24 |
| 32768 | 6.16 | 4.80 | 0.78 | 162 | 6.33 |
| 131072 | 6.52 | 4.84 | 0.74 | 153 | 6.75 |
| 1048576 | 6.95 | 5.18 | 0.75 | 144 | 8.54 |

Earlier tables had 7.81 and 8.34 ms at 1M for the build before: both were on blocks repeated through the page table, which is faster than real pages.

## Served speed of earlier builds (REPORT.md until 2026-12-27 20:15Z)

Server settings as shipped (thinking on, temperature 0.9). 9ce1b20a885: 2026-12-26 13:01-13:49Z, no drafter. 0c4763cf7d0: the same day from 19:48Z, drafter with 3 drafts, host CPUs busy:

| Point | 9ce1b20a885 | 0c4763cf7d0 with the drafter |
|---|---|---|
| 128 in / 128 out, 1 user, 5 requests | 161.6 tok/s, first token 81.4 ms: COMPLETE | 261.2 tok/s, 84.5 ms: COMPLETE |
| the same, 100 requests in a row | 161.5 tok/s, 80.4 ms | 254.8 tok/s, 83.1 ms |
| 1 and 16 users by prompt length (`serve/checks/sweep.py`) | not run | table below |
| 16 users while 32768-token prompts arrive (`serve/checks/mixed_load.py`) | not run | active users 23.2 tok/s on average, slowest 6.0 (0 of 97 windows of 2 s below 5), longest gap 0.49 s; the new prompts' first token after 18.6 s on average, 26.3 at most: 11.8 waiting for a slot, 6.8 reading |

One token a step has a floor of 4.79 ms = 209 tok/s; the drafter passes it because one pass of the model gives several tokens (3.19 a round of 12.96 ms over the first 13,652 rounds of the session). The 128/128
prompts are random tokens; what the drafter gains depends on the text, so the sweep on real text is the figure to go by.

By users and prompt length on real text, 256 tokens each at temperature 0.9 (`serve/checks/sweep.py`; 0c4763cf7d0, drafter on, host CPUs busy):

| Users | Prompt | Tokens/s per user | Total | First token cold, s: first / mean / last user | First token, prompt cached, s |
|---|---|---|---|---|---|
| 1 | 128 | 214.78 | 214.8 | 0.102 / 0.102 / 0.102 | 0.093 |
| 1 | 4096 | 232.28 | 232.3 | 0.572 / 0.572 / 0.572 | 0.161 |
| 1 | 32768 | 217.8 | 217.8 | 5.14 / 5.14 / 5.14 | 0.203 |
| 1 | 131072 | 230.88 | 230.9 | 23.893 / 23.893 / 23.893 | 0.433 |
| 16 | 128 | 44.1 | 705.6 | 0.094 / 0.708 / 1.333 | 1.126 |
| 16 | 4096 | 42.8 | 684.8 | 0.596 / 4.925 / 9.271 | 1.673 |
| 16 | 32768 | 43.6 | 697.7 | 5.372 / 44.039 / 82.592 | 1.93 |
| 8 | 131072 | no result: with 256 tokens the users did not all decode at one time; again with longer replies | | | |

First token at 128/128: about 60 of the 81 ms are the chunk on the boards, 7.6 the last prompt token through decode, about 11 the host.

The same build without the drafter, 21:06-21:10Z, same host load (first token cold / cached in s; drafter's figures from the table above):

| Users | Prompt | Tokens/s per user without | with the drafter | First token without | with |
|---|---|---|---|---|---|
| 1 | 128 random / 128 out | 156.5 | 254.8 | 0.089 | 0.083 |
| 1 | 128 | 155.3 | 214.8 | 0.084 / 0.083 | 0.102 / 0.093 |
| 1 | 4096 | 158.6 | 232.3 | 0.568 / 0.138 | 0.572 / 0.161 |
| 1 | 32768 | 160.0 | 217.8 | 5.07 / 0.188 | 5.14 / 0.203 |
| 1 | 131072 | 159.9 | 230.9 | 23.55 / 0.322 | 23.89 / 0.433 |
| 2 | 4096 | 87.3 | 110.3 in turns (without the server; `HY41_SPEC_USERS=2`, not served yet) | 0.86 / 0.220 | - |
| 3 / 4 / 6 | 4096 | 79.9 / 73.6 / 59.2 | not used | 1.17 / 1.45 / 2.47 | - |

**First eval round's build, 1ad471a7b39, drafter off** (session 6, 2026-12-27 01:37-02:05Z, host load 15 to 21): 128/128 with 1 user, 100 requests: **160.8 tok/s, first token 83.9 ms: COMPLETE**. First token by prompt length, random
tokens, 2 each: 128 0.082, 512 0.116, 2048 0.272, 4096 0.564, 8192 1.158, 32768 5.158 s. The same request four times beside other users: 0 of 14 cases differ. Sweep on real text, 2,048 tokens each:

| Users | Prompt | Tokens/s per user | Total | First token cold, s: first / mean / last user | First token, prompt cached, s |
|---|---|---|---|---|---|
| 1 | 4096 | 159.4 | 159.4 | 0.586 / 0.586 / 0.586 | 0.139 |
| 2 | 4096 | 87.6 | 175.2 | 0.576 / 0.854 / 1.131 | 0.238 |
| 3 | 4096 | 80.0 | 240.1 | 0.556 / 1.118 / 1.680 | 0.308 |
| 2 | 32768 | 87.9 | 175.7 | 4.986 / 7.457 / 9.928 | 0.301 |
| 8 | 131072 | no result: all eight decoded at one time for only 703 tokens, the tool wants more; again with longer replies | | | |

Facts in very long prompts (`serve/checks/needles.py`, same session): four notes of our own invention at 5, 35, 65 and 95 % of the text, and a question for one that is not there. 131,072 tokens: 4 of 4, and "no such note".
1,040,384 tokens: read in 272 s (01:58:19 to 02:02:51Z), 4 of 4 found, follow-up questions start from the cache in 1.4 s. **The check FAILED on the fifth question at 1,040,384:** no answer within its 3,000 tokens; the model went
through the files one by one while thinking. It invented nothing. The cap stays as it was set, the failure stands.

## Short evals of earlier builds (REPORT.md until 2026-12-27 21:10Z)

| Eval | Result | 95 % interval (Wilson) | Wall time | Steps sampled on the host | Build |
|---|---|---|---|---|---|
| GPQA-10 | 10 of 10 | 72-100 % | 358 s, 10 at once | 0 of 37,564 | 9ce1b20a885 |
| GPQA-10 | 10 of 10, 74,697 tokens | 72-100 % | 308 s, 10 at once | 0 of 37,985 | 0c4763cf7d0, drafter on (2.59 tokens a round) |
| SWE-bench Pro short | 2 of 2 | 34-100 % | 1,798 s, beside other load | mixed with checks, see HISTORY.md | 9ce1b20a885 |
| SWE-bench Pro short | 2 of 2, audited; 113 requests, 0 errors, 39,841 tokens | 34-100 % | 785 s, 2 at once | none from 20:05Z on (before: counters shared with the API tests) | 0c4763cf7d0, drafter on |
| GPQA-10 | 10 of 10, none cut off, 68,854 tokens | 72-100 % | 307 s, 10 at once | 0 of 30,979 | 1ad471a7b39, drafter off (first round) |
| SWE-bench Pro short | 2 of 2, audited; 138 requests, 0 errors, 84,473 tokens; 135 of 138 requests start from a cached prefix (4,965,120 tokens from the cache, 188,060 read) | 34-100 % | 1,521 s, 2 at once | 0 of 74,242 | 1ad471a7b39, drafter off (first round) |

## Soaks and prefill path tests of earlier builds (REPORT.md until 2026-12-28)

**One user's faster decode (02914c3a3f8: ring 56 + 8, faster choice of groups, page read; with prefill wave 1 and the adapter's fix): 30 minutes, printed PASS, does not count until it is shown that its tokens varied** (2026-12-27 13:01-13:35Z, log 1227_125723_spec): 71,283 steps of 16 users, 8,566 of one, 1,663
prompts, 0 wrong, longest wait 29 ms, no wait gave up. The final build is soaked again.
Why it does not count (14:52Z): the soak compares a build with itself, and neither its log nor saved data say how many different tokens the reference held. A run at 14:41Z (1227_134238_spec, test builds `eng`, `englate` and
`qx`) had a baseline that gave one single token in 256 steps on the text and in 256 free ones, and every variant was "equal" to it: that result is withdrawn. **Cause, shown at 16:41Z (1227_161552_spec):**
the test ran one step of each build without loading the L1 image in between. `qx` counts signals between cores differently from all other builds (to the root, and in the lanes' exchanges; the waits listed first are the latter, which one fails first was not looked at); the default build right behind it in the same L1 gave up 832 waits, wrote wrong rows in 29 of 30 window
layers and logits that are not finite. `qx` itself and the default build on a new image are right, every logit equal. The server runs one build per process and loads the image whenever the program changes, so it cannot get there. The test loads the image before every build now. For the default build speaks 1227_142349_spec, right after it: 2 x 3,071 steps behind 128,000 tokens, all logits finite, 674 and 677 different first choices, KL to fp32 0.011 and 0.014. It says nothing about 16 users.
From a53e9d38ccf on the soak fails below 20 different tokens in the first 256 of a slot's reference or with logits that are not finite. All earlier soaks lack this count too.

**Soak of 9c9cdc187cb with the drafter (2 users in turns) and the fitted experts, 2026-12-27 06:42-07:14Z (1227_062016_spec): PASS.** 55,360 steps of 16 users, 61,564 of one, 1,283 prompts, 126 whole streams, 51,722 rounds of the
drafter (2.81 tokens each; 407 starts with two users in turns), 0 wrong tokens, longest wait 36 ms. 0 of 211,536 cuts of the group choice lay outside the usual window. A second soak of 10 min that forces batches in parts (`HY41_SPEC_UNITS=40`, 77,318 further parts; 07:14-07:27Z): PASS, 0 wrong in 13,584 + 16,912 steps and 322
prompts; one round of the drafter took 1,268 ms (mean 13.5). Very likely the soak's own memory read: in a third soak (dd11913cc82, 6 min, seed 3, PASS, 0 wrong) the two longest rounds (2,468 and 1,674 ms) stand
right behind such reads of 2,441 and 1,645 ms and contain 0.1 ms of waiting for the boards; three of 121 to 148 ms within one second are not explained, the longest wait for a line was 19.5 ms. Started although two item checks are failed at their first limits
(formats and a near tie, see the table of failed item checks); both are about accuracy, not stability.

Soak (`tests/test_soak.py`): one and 16 users in turns, new prompts in between, whole prompts read again in calls of 2048 with steps of 16 users between the calls; every token, and the logits behind whole
prompts, compared with the first pass. One wrong token or a wait that gives up fails it. It was written after the server on 6ccbcdf5d03 stopped in a 16-user step after 18 minutes, and reproduced that stop. Every build is served only after it has passed.

| Build | Drafter | Time | 16-user steps | One-user tokens | Prompts | Wrong | Longest step, ms |
|---|---|---|---|---|---|---|---|
| 9ce1b20a885 | none in the build | 30 min | 76,339 | 5,883 | 1,602 | 0 | 31 |
| 6fa4716d2b4 | on | 30 min | 63,787 | 75,581 | 1,809 | 0 | 37 |
| 0c4763cf7d0 | on, 2.77 tokens a round of 13.2 ms | 30 min | 50,476 | 54,480 | 1,399, 116 of them whole with 1,515 steps between their calls | 0 | 37 |

Prefill's paths that no test had judged one by one (125cdc9e685, 1226_215557_p_paths; the kernels read for them, list in PREFILL.md): prompts of 6 to 135 tokens, last chunks with 6 to 64 real tokens, chunks of 128
and 512 behind 32,768, starts at 256, 6,400, 7,168 and 7,936 as behind a cached prefix. Prefilled against forced decode KL 0.0000 to 0.0035, against fp32 as close as decode (0.0006 to 0.031 on
code, 0.0031 to 0.0070 on own_swe32k), repeats bit for bit equal where a prompt ran more than once (the five own_swe32k prompts ran once). The job ended with rc 1, not complete: its last case, own_131k at 130,304 (later portions of scores, wrap of the score ring, against
fp32), found no reference logits on disk, so that path is not judged yet; it was repeated on the merged build, see below. Paired over the 3,508 positions of the own_swe32k cases, prefilled minus forced decode is -0.00007 (95% -0.00040 to +0.00027). Also open until then: a chunk
of 512 that needs a second portion of scores (from 39,936). One token repeated 120 and 2,100 times ran without a stop and with equal repeats, but its next token is certain whatever is attended to, so equal scores at the cut
are not judged by it. No kernel counts its paths yet: that a case takes its path is concluded from its lengths. Still without a test on the boards: chunks of 128 and 512 in the last 1,792 tokens of a 1M context, a few extreme inputs (PREFILL.md, 9 and 12 to 15).

On the first eval round's build (d5da20123ad, 1226_224148_p_paths_in, rc 0) all 16 cases ran, every own_* prompt twice with the same bits. Short prompts and short last chunks: prefilled against forced decode KL 0.0000 to
0.0041; own_swe32k against fp32 0.0031 to 0.0066. The two at 131,072 (later portions of scores, second portion of a 512 chunk), judged on the host against own_131k: 130,500 tokens, 501 positions: KL 0.0140, top-1 95.4;
130,660 tokens, 401 positions: KL 0.0142, top-1 94.3 (limit KL 0.020; the 95.0 of top-1 is set for the four own_* texts together). Time: 32,868 tokens 4.92 s, 130,500 tokens 22.89 s.

Prefill's sparse attention with memory filled with garbage first (d16a5624f62, 1226_203751_p_dsafresh3, one layer, chunk of 2048): 8 runs, alone and behind another chunk, all the same bits, 0 words written outside the
chunks' blocks, no value that is not finite; per token against fp64 on the device's choice median 0.0071, max 0.011. This was the first pass of this test on the present kernels.

Prefill branch pf-rel (empty lists skipped, change B, shuffled outputs in bf8), against today's build: without bf8 bit equal in all 19 prompts, 0.7 to 2.2 ms a 2048 chunk (3 asked for). With bf8: KL to fp32 paired over
11,619 positions +0.00006 (95% -0.00019 to +0.00033; allowed +0.001), top-1 -0.06 points; the whole branch 6.9 ms a chunk faster at 32K, bf8 alone 4.7 to 6.1 ms by prompt, one run each, where 5 ms measured in the chain were
asked for. The branch's garbage-first test passed (1226_*_p_dsabfr_b, chunks of 2048 and 512, 16 runs, 0 words differ; same prefill code as the prepared merge ccccd422a21). bf8 alone in the chain of layers 0 to 5, both forms alternating 150 times in one opening
(1226_223109_p_rel_ab; conversion and bar committed before the run, d8e990d87e0): 6.71 ms a chunk (95% 5.82 to 8.51), 5.00 asked for. So the branch goes into the first round's build
(d5da20123ad); the prefill paths are run again on it. Whole prompts showed less for bf8 alone, 4.7 to 6.1 ms; why the chain shows more is not known, so read it as 5 to 7. Whole branch, without the server: 32,768 tokens
5.01 -> 4.90 s, 131,072 tokens 24.46 -> 23.96 s. Uneven edges (1226_*_p_dsaedge3, 8 sequences of chunks of 2048, 512 and 128, one of them with a single token behind 2048, up to position 4,096): 0 words differ; it passed two
minutes after the merge, which should have waited for it.

**The first soak of the first eval round's build (d5da20123ad) FAILED after 11 minutes (1226_234850_soak, rc 1; 14,481 steps of 16 users, 378 prompts, 0 wrong tokens before): the host reported the tokens of feed 17,675 as gone.**
A fault in served code, in every build before 1ad471a7b39: the reader (tt/engram/engram.cpp, eng_loop_tokens) looked first at the feed's place and then whether the feed had been served. If it lost its CPU between the two and the
feed arrived meanwhile, it took it for one that is gone, raised, and the server would have ended for all users. That it was this and not another fault follows by elimination: the caller was two feeds ahead at most, not 256, and the
feed was not a reload. Fix: the two looks in the other order, the clock before both; nothing on the devices changes. tests/test_engram_gap.py (host only) puts a pause of 2 ms between the looks: old order 369 of 400 feeds reported gone,
new order 0 of 400; as shipped 0 of 20,000. The first round's build is therefore 1ad471a7b39 = d5da20123ad + this fix, and its soak starts anew. (Its first start, 1227_003734_soak, was
ended by the queue's watchdog after 200 s without output: compiling, after a job with other kernels; no test ran.) The soak of 1ad471a7b39 PASSED (1227_004957_soak, 30 minutes, drafter off, pages from the whole pool): 72039 steps of 16 users, 6795 of one, 747 stretches, 1593 prompts, 98 whole ones with 1316 steps between their calls, 0 wrong, longest wait 59 ms. The results on d5da20123ad above hold for it: same kernels, programs and weights.

Known limit of the first round's build, by review after that defect: if the whole server process stands still for longer than a wait's limit (10 s) in the middle of a step, the wait can end as a timeout although the devices answered,
and the server ends. Shown on the host by stopping the process (9 s of 10 s: 1 of 3 waits), never seen in a run. The next build counts running time only. The drafter's host code (tt/spec) was held at each of its 277 places
(tests/test_spec_gap.py, 69 s, PASS): no wrong token, no exception.

Soaks up to 0c4763cf7d0 took their pages from the first 4,096 of a pool of that size; the server's pool has 6,144, so group numbers of more than 16 bits had been used only in the server. From a3e5333907b on the soak takes
its pages from all over the server's pool.
