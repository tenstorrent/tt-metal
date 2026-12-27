# Accuracy against fp32: every measurement, in the order it was made

The short form, with the bounds and what was missed, is section 4 of REPORT.md. "Section 5" below is REPORT.md's. Results are those of the build named beside them.

Bounds, set before the comparison they decide: over the four own_* texts (12,050 tokens, 11,188 written by the served model) KL mean at most 0.020, top-1 at least 95.0, and from
position 2048 on top-1 not more than 1 point below that before it. They hold for every program and every change of precision.

| Program | KL mean | Top-1, % | From 2048 on | Log |
|---|---|---|---|---|
| host simulation, weight formats only | 0.0169 | 95.6 | KL 0.0155 | ref/ |
| one user | 0.0167 | 95.64 | 0.0153 / 95.43 | 1226_105042_model |
| 16 users | 0.0169 | 95.69 | 95.43 | 1226_120927_step16 |
| 16 users, new settings (HY41_ROT=4, HY41_SUM=1 outside the router: the default) | 0.0170 | 95.51 | 95.34 | 1226_173654_step16 |
| verify pass of the drafter | 0.0169 | 95.69 | 0.0158 / 95.57 | 1226_132957_spec |
| 16 users, behind 32,768 (long32k, hand-written turns, 383 positions) | 0.0183 | 95.56 | | 1226_120919_step16 |

The error is that of the bfp4 experts: with only the experts in bfp4 the host simulation gives nearly all of it, with everything in bfp8 it is 0.0019 (two of the texts). Prefilled against forced
prompts: at most 0.0023 above forced decode, against fp32.
**At 32K on the model's own text** (own_swe32k: one agent run of swe-short-2, 36,864 tokens, 17,509 of the model's own; one user, all tokens through decode, build fd5149841c9,
log 1226_164659_own32k_decode). Inside the bounds everywhere, and closer to fp32 than on the four replies:

| Positions | Scored | KL mean | KL p95 | Largest | Top-1, % |
|---|---|---|---|---|---|
| 2,048-8,191 | 274 | 0.0050 | | 0.29 | 98.2 |
| 8,192-16,383 | 1,415 | 0.0064 | 0.031 | 0.29 | 97.0 |
| 16,384-32,767 | 13,447 | 0.0087 | 0.040 | 0.89 | 97.2 |
| 32,768-36,863 | 2,373 | 0.0066 | 0.035 | 0.93 | 98.4 |
| all | 17,509 | 0.0082 | 0.039 | 0.93 | 97.4 |

It is one text. Free run at 36,864: 6.36 ms per step.

The same text behind a prefilled prompt, one user, paired by position with the run above (fd5149841c9, 1226_171406_own32k_prefill; three repeats of each prompt bit for bit equal):

| Prefilled tokens | Scored behind them | KL prefilled / decode | Difference (95 % interval) | Top-1, % |
|---|---|---|---|---|
| 16,384 | 1,122 | 0.0042 / 0.0046 | -0.0005 (+-0.0005) | 98.5 / 98.5 |
| 20,480 | 1,351 | 0.0093 / 0.0094 | -0.0001 (+-0.0005) | 97.7 / 97.3 |
| 24,576 | 1,201 | 0.0109 / 0.0103 | +0.0007 (+-0.0007) | 97.5 / 97.9 |
| 32,768 | 1,121 | 0.0030 / 0.0029 | +0.0001 (+-0.0003) | 98.9 / 99.0 |
| all | 4,795 | | +0.00005 (+-0.0003) | +0.0 points |

Through the drafter's verify pass (3e0a69de436, 1226_172035_spec), the same text, paired with the one-user run: from position 0 KL 0.0083, top-1 97.36, difference +0.00011 (+-0.00020) over 17,509
positions; behind 16,384 prefilled tokens 0.0085 / 97.40, +0.00006 (+-0.00021) over 15,820; one position above KL 1 in each run (1.48, 1.18), where the one-user step is far off too (0.81, 0.93).
With 16 users in use, two rows with this text 37 steps apart beside 14 rows of other texts (0c4763cf7d0, 1226_173701_step16): KL 0.0082, p95 0.040, largest 0.98, top-1 97.35 over 17,509 positions;
from 30K on 0.0058 / 98.4 (3,770). Both rows bit for bit equal at every position.
Repeats with 16 different texts in use at 1000-1199, 2060-2259 and 3700-3899, and 12 pairs of rows between 24K and 41K, each after a fresh load of the program: 19,200 and 3,840 rows, all bit for bit equal (25b8830d868, same `tt` as 0c4763cf7d0, 1226_190420_step16).
**At 131,072, one user: the check FAILED, by one position.** own_131k behind 130,304, 513 positions with a next token the model wrote, against the full fp32 pass: top-1 94.93 +-2.07 (487 of 513; the bound of 95.0 needs 488),
KL 0.0129 +-0.0029 (bound 0.020, held). It stays failed. Against fp32 on the device's own stored state the same steps have KL 0.0092 and top-1 96.69, so part of the distance comes from the state that prefill left.

All 640 tokens the model wrote in the same text, prompt of 130,431 read by prefill as served, on the first eval round's build (d5da20123ad, 1227_000603_long16, rc 0; limits set before: KL 0.020, top-1 95.0):

| | KL to fp32 | Top-1 |
|---|---|---|
| one user | 0.0135 +-0.0022 | 95.00 +-1.00 (608 of 640) |
| 16 users, 14 other rows at 0 to 36,000 tokens | 0.0134 +-0.0022 | 95.00 +-1.50 (608 of 640) |
| 16 users - one user, in pairs | -0.00019 +-0.00034 | 0.00 +-0.79 |

Both pass with exactly the 608 that the bound needs, so this is on the edge and no contradiction to the failed check, whose 513 positions are mostly the same ones. The 16-user program is as accurate as the one-user program there.
Another slot with its own read of the prompt, five steps later: 640 of 640 rows of logits bit for bit equal.

What the misses are, by fp32's margin between its first two tokens (logits): two causes, more close calls in this text and a larger distance of the device than at 32K.

| | own_131k behind 130,304 | own_swe32k behind 16K, 24K, 32K |
|---|---|---|
| positions, differing | 513, 26 | 1,465, 23 |
| margin where they differ: median, largest | 0.16, 0.70 | 0.27, 1.62 |
| the device takes fp32's second token | 26 of 26 | 22 of 23 |
| positions with a margin below 0.25; of those differing | 8.0 %; 49 % | 3.7 %; 20 % |
| differing where the margin is 0.5 or more | 2 of 439 | 7 of 1,379 |

These are two different texts; the same kind of text at 28K and 127K is compared in a run queued behind the first eval round.

A decode step on the device's stored state, against fp32 on the same state (text of 1M tokens, 640 positions each):

| Behind | KL | Top-1 |
|---|---|---|
| 32,768 | 0.0083 +-0.0041 | 96.88 +-1.71 |
| 131,072 | 0.0066 +-0.0033 | 97.97 +-1.12 |
| 262,144 | 0.0089 +-0.0033 | 96.09 +-1.72 |
| 524,288 | 0.0054 +-0.0031 | 97.03 +-2.56 |
| 1,047,808 | 0.0073 +-0.0022 | 97.66 +-1.46 |

This does not contain the error of the stored state itself. That is known only where a full fp32 pass exists: KL 0.0012, 0.0030, 0.0016 behind 16K, 24K, 32K and 0.0049 +-0.0020 behind 130K. Beyond 131K it is not measured.

**Single large misses in text the model only reads** (found 01:18Z, explained 01:58Z below). Every program agrees there with the others and not with fp32. All stored positions with fp32 beside them (own_swe32k, own_131k, a text of 1M; 8K to 1M);
"sure": fp32 has p above 0.9; "missed": the devices have that token below 0.5.

| | fp32 sure, and the text goes on that way: missed | fp32 sure of another token: missed | KL above 1 |
|---|---|---|---|
| next token written by the model (5,183 positions) | 0 of 3,504 | 0 of 31 | 1 (1.1) |
| text the model reads: prompt, tool replies (1,222) | 2 of 120 | 64 of 246 | 437 |

In read text fp32's first choice is the text's next token at only 3 to 39 % of the positions (79 to 97 % in text the model wrote), so much of this is a distance between two meaningless predictions; that explains the KL, not the
real misses (8,221 of a source file, KL 10; 130,340 of own_131k, KL 8.8; 25,030 of own_swe32k, KL 2.8). The bounds here are set for tokens the model writes, as the accuracy skill asks, and nothing in those points to a fault, so
the first eval round is not held back. What it cannot show: whether a prompt position read wrongly changes a later reply. Running: the number formats alone, simulated on fp32's arithmetic, over the same tokens; 6,912 positions of
source files at 28K and 127K on the devices.

6,912 positions of source files in own_131k's prompt against the full fp32 pass, on the first round's build (1227_011512_files_r1): large differences, in both directions alike, and no worse at the far end.

| behind | KL mean, median | same first choice | first choice is the text's token: fp32, devices | log p of the text's token, devices - fp32 |
|---|---|---|---|---|
| 28,672 | 1.00, 0.040 | 78.6 % | 43.0 %, 42.2 % | +0.05 +-0.08 |
| 126,976 | 0.79, 0.023 | 81.7 % | 49.0 %, 49.5 % | +0.07 +-0.08 |

The text's own token has p above 0.9 in fp32 and below 0.5 on the devices at 63 positions, the other way round at 62. Names copied from more than 8,192 tokens back are missed no more often (23 of 709 sure ones) than those from
at most 512 back (30 of 675). So the devices read such text as well as fp32 does, but not like fp32: an error of their size decides between two readings. 

**Cause: the number formats of the weights.** The device's weight formats alone, everything else in fp32 arithmetic (ref/quant_sim.py variant A, the 8,256 tokens of that source file, 64 positions scored): KL to fp32 mean 0.374
(one-user program 0.401), and between formats and one-user program 0.068, median 0.0000. At every layer compared both are about equally far from fp32 and in nearly the same direction (cosine 0.94 to 0.99 up to layer 23, 0.86 to
0.91 after it).

| position | KL fp32 to formats | fp32 to one-user program | formats to one-user program |
|---|---|---|---|
| 8,216 | 6.42 | 5.93 | 0.11 |
| 8,221 | 10.28 | 10.49 | 0.07 |
| 8,226 | 1.76 | 5.04 | 1.53 |

So 8,216 and 8,221 are missed by the formats alone; at 8,226 they give a part, and the rest is open. One text, one variant: enough to explain these positions, no proof that the programs have no fault elsewhere. What can reduce it is
a better fit of the 4-bit experts (GPTQ, being computed for the next round) or more bits.

fp32 continued on the devices' own state behind 8,192 (1227 near_r1, first round's build, 512 forced tokens of the source file): at 8,216 fp32 itself misses there, so the stored rows' errors are enough; at 8,221 it does not, so
the errors in the new tokens are, as with the formats alone; 8,226 goes either way between two runs of the devices with different prefill. Both have the text's token as first choice at 54.4 %; log p +0.037 +-0.097 (devices - fp32); a
sure token is lost 5 times by the devices, 4 times by fp32. No sign of a systematic fault.

**Fitted 4-bit experts (`HY41_EXPERTS=gptq2`, GPTQ on 133K to 254K tokens per layer; not on yet), in simulation** (weights in the device's formats, the rest in fp32 arithmetic; tokens the model wrote; +- one standard error):

| Texts | tokens | KL mean, plain rounding -> fitted | Gain | Top-1, % |
|---|---|---|---|---|
| own_*, all four | 11,188 | 0.0169 -> 0.0114 | 0.0055 +-0.0006 | 95.63 -> 96.30 |
| eight held-out replies, chosen by a rule before any KL was seen | 15,474 | 0.0237 -> 0.0173 | 0.0064 +-0.0006 | 94.62 -> 95.55 |
| reason, code, agentic | 4,389 | 0.0106 -> 0.0083 | 0.0024 +-0.0006 | 97.02 -> 97.22 |
| own_swe32k, first 24,576 tokens of an agent run | 8,466 | 0.0083 -> 0.0066 | 0.0017 +-0.0004 | 97.09 -> 97.45 |

All 16 texts gain; on own_swe32k by as much at 16K-24K as at 2K-8K. Same format and size, so no cost in speed is expected. One condition its author had set is **missed**: no token with a new large error (KL from below 0.5 to above 1): 4 new, 11 gone (12 before, 6 after above 1); in read text 13 new, 51 gone.
It is reported as missed; whether the weights ship is decided by the bounds of this section, measured on the devices.
**On the devices** (2026-12-27 05:24Z, 9c9cdc187cb, 16 users, four own texts, 11,188 positions): KL 0.0169 -> 0.0114 (paired -0.0055 +-0.0010), top-1 95.74 -> 96.35 % (+0.62 +-0.40), largest KL 2.11 -> 1.42; every text gains; the
simulation had said 0.0114. From 2048 on KL 0.0155 -> 0.0106, top-1 95.57 -> 95.91 %; there top-1 is 0.74 points below that of the positions before 2048 (0.28 with the present weights; bound 1), because the early ones gain more.
At 131,072 (own_131k, 640 positions, 05:32Z): 16 users KL 0.0134 -> 0.0084, top-1 95.00 -> 96.25 % (+1.25 +-1.6); one user 0.0135 -> 0.0085, 95.00 -> 96.09 %; every logit equal between two rows of the 16.
The one-user control over 513 positions of own_131k, failed with the plain experts (94.93 %, KL 0.0129; that result stands for the builds up to 1ad471a7b39), passes with the fitted ones on 4faf297e457 (06:15Z): 96.88 +-0.82 %, KL 0.0092.
Speed is the same: 16 users 23.13 / 21.71 / 22.58 / 32.47 ms per step at 4K / 32K / 128K / 1M (before 23.12 / 21.69 / 22.62 / 32.56).
**Decided 2026-12-27 05:32Z, confirmed 07:10Z ("Replies that do not end cleanly", section 5): the fitted experts are the default** of the final build (`HY41_EXPERTS=plain` gives the plain ones).
Not done: a second fit of layers 12-41 on more text (254K tokens instead of 133K). Bound from four layers fitted on 37K and 86K tokens and judged on left-out replies: about 0.0001 KL, for 7 to 9 h of the host. The 4-bit format is
the limit now, not the text. No text of any eval was used in the fit. 17 of
20,992 experts saw fewer than 32 tokens in the fit; their output error falls as much as the others' (0.58 of plain rounding's energy, at most 0.64), because their own few tokens hardly count (ref/README.md).

**Does the drafter's pass lose tokens that the one-user program keeps?** Rule committed before the first count (7bac3675704, tests/spec_sure.py): `HY41_SPEC=3` stays off if, on tokens the model wrote, the pass is further from fp32
than the one-user program by more than 0.0005 KL in pairs, or loses sure tokens (fp32 above 0.9, program below 0.5) more often (exact one-sided sign test, p below 0.05; also on read text alone). Stored runs of 2026-12-26, plain
weights: 28,697 positions, 17,828 sure tokens, 1 lost by both, 1 by the pass alone, 0 by the one-user program alone; KL +0.00015 +-0.00015 (own_quantum alone +0.00068). That is no evidence of a difference, and with so few lost
tokens the test can hardly fail: the pass alone loses at most 2.7e-4 of the sure tokens (95 %). 6,912 positions of read text, where more are lost, are queued.

**Blocks `HY41_SPEC=3`: position 8,197 of a source file.** fp32 is sure of its token (0.9998). On the old build (6262b04e5a6, plain experts) the one-user program gives it 0.96, the drafter's pass 0.13, with another order of the
groups 0.99; the weights' formats alone 0.45 to 0.74, depending on the number of CPU threads. Rules committed before each run (SPECULATIVE.md); state 2026-12-27 07:55Z:
- Random errors of the programs' size do not explain it: 0 of 12 continuations of fp32 tip over; in 0 of 120 pairs of runs does any of 46 sure positions move by the 5.0 in log odds that lie between the two programs (largest 4.61).
- Read back from the devices, the event comes back exactly (-1.90, 3.08, 4.23 in log odds). The programs choose other experts from layer 1 on, each time at the cut; every choice read is the 16 best of the program's own scores.
- Exchanging all these choices at 8,197 in the formats' arithmetic moves the token by 3.49 of the 5.0 needed. The last test exchanged those of 8,192 to 8,196 as well (09:08Z, 3236a4a0d8a): 4.37, **not met, so the drafter is off in this
  run, final.** Its four runs are in effect one number (3 and 4 threads give the same bits, 5 and 6 too), so they say nothing about scatter; it is missed by 0.63, less than the 1.2 by which single runs have moved. It shows neither that the
  choices are the whole cause nor that they are not.
- No fault was found in the choices themselves, one-user program included (old build, plain experts): routers of layers 1, 2, 8 and 14 within 2.2e-4 of the host's scores (limit 4e-4), 11 of 12 cases the host's best 16, the twelfth a tie below
  the resolution; groups of layer 1 the 511 best of the device's own scores in all three. In the layers without a limit 8 of 123 router cases are above 4e-4 (largest 5.5e-4), none with another choice.
- What it costs: 128/128 160.8 instead of 254.8 tok/s, real text 155-160 instead of 215-232 (0c4763cf7d0, before two fixes of the pass). `HY41_SPEC=3 HY41_SPEC_USERS=2` turns it on; SPECULATIVE.md says what has to be shown first.
- For it: on five model-written texts with the fitted experts KL +0.00003 +-0.00013, 0 of 17,828 sure tokens lost by either program; soaks with 0 wrong tokens.
- On the current build (9c9cdc187cb) the token is not lost: pass 0.81, one user 0.93 with the plain experts; with the fitted ones it is even in all three (0.46 to 0.56). This does not unblock it.
- On the model's own text the pass is as accurate as one user with the fitted experts: four own texts KL 0.0114, top-1 96.23 %; own_swe32k behind 16,384 tokens, 15,820 positions: KL +0.00026 +-0.00021, top-1 97.69 % for both, right
  alone 67 against 67.

**Second text at 131,072, result (2026-12-27 11:54Z, f5d825f7d0f, fitted experts, one user, log 1227_100104_spec): the check FAILED, by one position.** own_131k_b behind 127,744, 3,072 positions, all
its own tokens: top-1 94.987 +-0.97 % (2,918 of 3,072; the bound of 95.0 needs 2,919), KL mean 0.0138 +-0.0018 (bound 0.020: met), max 0.86. Not repeated, no positions chosen. Of the 154 misses 130 lie where fp32's
first two choices are less than 0.4 nats apart (422 positions), 24 at 0.4 to 1.6 (824), none beyond (1,826). The rule it was judged by is below.

**Cause (fp32 with the boards' formats on the same 3,071 positions, rows before 128,000 exact, 2026-12-27 14:17Z):** the 4-bit experts.

| Formats | KL to fp32 | top-1, % | Misses |
|---|---|---|---|
| stored rows (latents, K/V) only | 0.0013 | 98.53 | 45 |
| dense weights only | 0.0025 | 98.11 | 58 |
| fitted 4-bit experts only | 0.0101 | 96.22 | 116 |
| all as shipped | 0.0110 | 95.96 | 124 |
| all, with plain 4-bit experts | 0.0160 | 95.80 | 129 |
| the boards | 0.0138 | 94.99 | 154 |

**The remaining 0.003 are the older rows that the boards' prefill writes; decode's arithmetic adds nothing measurable** (1227_142349_spec, 57f8f17e203, 3,071 positions; rule fixed before the run: at most 0.0124 behind fp32's rows and the boards' own rows clearly worse).
Decode behind fp32's rows: KL 0.0110, 124 misses, less the simulation +0.00004 +- 0.00044. Behind the boards' own rows: 0.0142, 142 misses, +0.0032 +- 0.0010. Whether the formats or the arithmetic of prefill make the rows differ is not measured on this text
(it needs the simulation over all 128,000 tokens); on end026, 7,300 tokens, it is the weights' formats (below), which makes them likely here. The 142 misses of this run (top-1 95.38 %) do not replace the failed 154.
**Fix considered and not made in this run: 8-bit experts in some layers.** Free DRAM holds 5 layers (453 MB per chip each), worth about 0.0012 KL and 4 to 8 of
the 154 misses if layers count alike (the text's own standard error is 12), for +0.14 ms per step with one user, +1.2 ms with 16, +1.2 to 1.7 ms per layer and chunk of 2,048; 8 h, 16 h at the 90th percentile, in three programs. The check stays failed.
**The same text with 16 users (tests/test_long16.py, bounds fixed before, one run, 2026-12-27 15:33Z, 1227_143339_long16): met, by one position.** 3,072 positions, prompt behind 127,999: top-1 95.05 +-0.95 % (2,920; 2,919 needed), KL 0.0139 +-0.0018. A second user, five steps
later in another slot with its own read of the prompt, has every logit equal; all logits are numbers. One user and 16 are equally accurate here (2,918 and 2,920 of 3,072): the text lies on the bound, and which side it falls on is chance. The failed one-user check stays failed.
The cost has no single place: fitted experts in one group of layers only, first 1,600 of the positions, KL per layer: layers 1-10 0.00018, 11-20 0.00025, 21-31 0.00036, 32-41 0.00039 (all 41 together 0.0090; the groups do not add up, sum 0.0122).


**Second text at 131,072, fixed 2026-12-27 00:22Z, before the text existed:** 513 positions cannot tell 94.9 from 95.0. own_131k_b: another prompt of 128,000 tokens, up to 3,072 tokens the served model writes behind it at the
card's sampling, full fp32 pass. Bar: own_131k_b alone, all its own tokens, KL mean at most 0.020 and top-1 at least 95.0, one run, no choice of positions afterwards. Both texts are reported, own_131k as failed whatever the second one
gives. The first eval round runs at a context of 131,072 because run_spec.json asks for at least that; it does not wait for this result.

### Text that repeats a long document: the model's own sensitivity (2026-12-27 11:48-13:18Z)

A prompt that puts a 33,152-token session behind itself gives other logits when prefill cuts it into other chunks. Positions 33,153 to 33,408 (chat header and user text, read and not written by the model; the
text's own tokens have -log p 9.3 in fp32): between 2048 / 512 / 256 / 128 / decode only, KL mean 0.79 to 1.08, first choice the same in 55 to 73 %; each way is 1.35 to 1.98 from fp32. Rule fixed at 12:05Z, before any fp32
number: if fp32's own swing under noise no larger than the boards' errors is at least half of that, it is the model's; below a fifth, our defect.
- **fp32 against fp32, exact rows before the last chunk (work/logs/edge_chain.log):** noise of 7e-4 in one place, behind layer 1, moves the same stretch by KL 0.68 and 0.73, two seeds against each other 0.84, first choice the same 76 %. Noise of 1e-3 to
  1.6e-3 on every layer: 0.69 to 0.99, seeds 0.98 to 1.16. Rounding to bf16 alone: 0.98. At 1e-2 (state errors still 0.56 of the boards'): 1.34 and 1.48. On the 384 positions just before, written by the model, the same noise gives 0.0007 to 0.0027.
- **Result by the rule: the model's own sensitivity** (0.7 to 1.2 against 0.8 to 1.1). fp32 also amplifies layer by layer as the boards do. Median difference
  behind layers 5 / 16 / 20 / 25 / 40: boards 0.006 / 0.013 / 0.034 / 0.076 / 0.083; fp32 with 3e-3 on every layer 0.006 / 0.012 / 0.018-0.025 / 0.062 / 0.068-0.079 (its two seeds: KL 1.07); one kick of 7e-4 stays 4 to 13 times
  smaller up to layer 20 and reaches 0.034 / 0.054-0.059, because the boards round anew in every layer. No layer of the boards jumps; repetition is not needed for it either (read text in the first copy differs as much, 1.1 to 2.0).
- **Tokens the model wrote** (what is sampled in use): five ways differ by KL 0.0003 (own_swe32k) and 0.0011 (behind a repeated session, 66,344 on): met at 0.005. end026 0.0057 and end030 0.0054: **missed**, limit unchanged. The cause stays open by the rule fixed before (own sensitivity
  only if fp32's is at least half of ours): fp32 against itself with noise of bf16's size (1.6e-3 per layer) gives 0.0013 to 0.0022, 0.47 and 0.45 of the mean distance between our ways (0.0038 and 0.0040; the largest pair decides the check).
  The first choice changes at 1 to 5 of 128 positions there, none is above KL 0.1. Larger noise was not tried: its size would have been chosen after this result.
  Distance to fp32 on the same 128 written positions each (KL): boards 0.0214 +-0.0054 (end026) and 0.0237 +-0.0052 (end030); fp32 with all shipped formats behind fp32's own older rows 0.0148 and 0.0100, nearly all of it the 4-bit experts
  (alone 0.0137 and 0.0094; dense 0.0038 and 0.0027; stored rows 0.0013 and 0.0028). So the formats explain 69 % and 42 %; the rest, +0.0066 +-0.0036 and +0.0137 +-0.0045, are older rows, prefill's bfp8 output or arithmetic.
  **For end026 the rest is separated (2026-12-27 17:05Z): it is the weights' formats on the prompt's own rows, not the program.** fp32 arithmetic with all weight formats from position 0: KL 0.0218 +-0.0044, top-1 92.97 %; the boards' decode 0.0215, 92.97 %. The two are 0.0028 apart, as close as the closest
  two of our ways of reading (0.0029 to 0.0058). Experts alone 0.0199, dense alone 0.0047; with prefill's bfp8 output too 0.0226 (three more changed first choices of 128, no clear cost, a small one not excluded). Not in the run: the stored rows' formats, device arithmetic. end030 was not run from position 0.
  Of the boards' 9 and 5 changed first choices 7 and 4 are also changed in the formats' run, whose own changes all lie where fp32's first two choices are at most 0.21 nats apart.
- **Checked with the formats themselves (2026-12-27 16:14Z, prediction written before: about 1.8):** fp32 arithmetic with all shipped formats, older rows from fp32, is 1.88 +-0.40 from fp32 on these 256 positions (first choice the same 55 %), the boards'
  four ways that read all of them 1.79 to 1.98 (53 to 57 %). To each of the four it is 0.93 to 1.12, as far as they are from each other (0.81 to 0.99); its median 0.46 against 0.51 to 0.65; 94 of its 114 changed first choices also change on the boards.
  Fitted experts alone 1.58, plain 4-bit experts instead 2.32. The text's own tokens have -log p 9.08 with the formats, 9.28 in fp32: another reading, not a worse one. So the formats account for the distance here, nothing points to the program.
  The way in chunks of 2048 has only 64 positions there (formats 1.61 +-0.49 from it) and decides nothing.
- **Reservation, written before the line above, which answers it for the medians:** the rule holds on the mean, which large jumps carry (fp32 to boards 1.79, noise 1e-2 1.35 and 1.49: 0.79 of it). The median position of the boards is 0.51 to 0.75 from fp32, of the noise 0.24. The boards round like noise of about 3e-3 per
  layer, not like bf16 (1.6e-3): in layers 5 to 21 their two ways part 2 to 3 times as far as bf16 noise explains. All numbers: work/again/twice_cmp.txt.
- **Not shown:** fp32 behind more than one copy. At 126,976 (fourth copy) the boards' ways grow about three times further apart, and at 1M behind 141 copies one written token of p 0.999 at its first place has 0.60. Real text there is inside its bounds (long1m: KL 0.0073, top-1 97.7).

### Large single-step differences on some prompts: no fault, precision (2026-12-26 16:40-17:35Z)

16 prompts (documents cut at arbitrary places), 300 forced steps each: in 80 of 4,800 steps the verify pass or the 16-user program is more than KL 1 from the one-user program, up to 27.
- fp32 on three of them, 900 steps: our weight formats alone, computed on the CPU, are above KL 1 at 25 steps, the one-user program at 27, the pass at 30; 20 and 22 of them are the same steps (about 1 by
  chance). Top-1 94.0 / 93.7 / 93.9 %.
- Every one of the 80 steps repeats bit for bit in each program. The state counts more than the program (mean KL 2.4 between states, 0.7 between programs), no program's state is the odd one, and the
  jumps stay without any prefill. All 1,280 engram rows checked are right (1226_164920_spec).
- On real text of the model (own_swe32k, 17,509 positions) the largest single KL is 0.93.
- Not compared with fp32: such prompts past 2,048 tokens, where the jumps are six times as frequent. Details: SPECULATIVE.md.

