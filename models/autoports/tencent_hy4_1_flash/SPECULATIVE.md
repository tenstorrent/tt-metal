# Speculative decoding for one user with the checkpoint's drafter (DFly2.1)

**State, 2026-12-27: built, tested and in the backend, but off** (`HY41_SPEC` unset or 0). `HY41_SPEC=3` turns it on for one running user, `HY41_SPEC_USERS=2` for two in turns. One question is not answered, position 8197, and by a
rule written down beforehand it keeps the switch off. The last test for it was not met on 2026-12-27 at 09:08Z (4.37 of the 5.0 asked): off for this run, final.

| | Without | With 3 drafts | Where |
|---|---:|---:|---|
| 1 user, real text, prompt 128 / 4,096 / 32,768 / 131,072, tokens/s | 155 / 159 / 160 / 160 | 215 / 232 / 218 / 231 | served, 0c4763cf7d0, 0.9, 256 tokens |
| 1 user, 128 random / 128 out, tokens/s | 157 | 255 | served, 0c4763cf7d0 |
| 1 user, own_chem from 700 / 2,300, mean of 4 seeds, tokens/s | about 160 | 207 / 206 | no server, 4b63bdd2a92 |
| 2 users, 4,096, tokens/s each | 87.7 | 110.3 | no server, 45c2d316280 |
| 3 users and more | the 16-user program | the same: turns would be slower | |

**What leaving it off costs** (0c4763cf7d0, 2026-12-26, before the later fixes; not measured since): 254.8 tokens/s at 128/128 against 160.8 as served without it (1ad471a7b39; the same build without drafts gave 156.5), and 215 to 232
tokens/s on real text against 155 to 160. With three and more users it costs nothing.

**With the switch off nothing of it is there.** By reading: every use of it in `tt/backend.py` stands behind `HY41_SPEC`; `tt/spec` is not even imported, so no weights, no L1 image in DRAM, no trace, no kernels. `tests/test_spec_off.py`
(host) goes through start, prompt, steps, snapshots and end with stand-ins and checks it, with the switch on as the control. What is left: three tests of a Python value per step (about 0.05 us), and in the lookup loop's library a
mode 3 and one bool a row, which are checked only when rows are reloaded. No memory or trace region is reserved for it. The served speed agrees: 161.5 tokens/s before the drafter was in the backend (9ce1b20a885), 160.8 with it in and off.

**Shown**
- The tokens are those of the pass run row by row: 30 streams with 2 to 4 drafts, two users in 16 cases, and soaks. Last ones: 9c9cdc187cb, fitted experts, two users in turns, 30 and 10 minutes, 1,605 prompts, 0 wrong.
- On text the model wrote the pass is as close to fp32 as the one-user program (9c9cdc187cb, fitted experts). Four own texts, 11,188 positions: KL +0.00002 +-0.00024; of 5,704 tokens fp32 is sure of, neither loses one.
  own_swe32k, 17,509 positions up to 36,863: KL 0.00646 against 0.00642, top-1 97.63 against 97.66; behind a prefill of 16,384: +0.00026 +-0.00021. All five texts by the rules of `tests/spec_sure.py`: KL +0.00003 +-0.00013, 17,828 sure
  tokens, none lost by either program: does not block. Read text was not run with the fitted experts.
- API tests 22 of 22 with it on (0c4763cf7d0).

**Not the same as without it:** the pass and the one-user program are two programs with other orders of sums. A greedy reply can part between them where two tokens are nearly even, so drafts on and off do not give the same text.

**Why it is off.** At position 8197 of a source file fp32 is sure of the next token (0.9998). On an older build (6262b04e5a6, plain experts) the one-user program gives it 0.96 and the pass 0.13. It was the most extreme position looked at.
Random errors of the programs' size do not do that. No program has a fault in its routers (layers 1, 2, 8, 14) or in its choice of groups (layer 1): each chooses rightly by what it had, and near the cut they choose differently because
their inputs differ a little. Exchanging by hand all experts and groups that the two programs chose at 8192 to 8197 moves the token by 4.37 in log odds, on the boards it is 4.98, and the rule asked for 5.0. So most of the difference is
the choices, but that they are all of it is not shown. On the current build the token is not lost (0.81 against 0.93 with the plain experts; 0.51 against 0.46 with the fitted ones), but that shows no cause.

**To turn it on, someone has to show**
1. what makes the difference at 8197: the choices or numbers which, exchanged by hand, move the token by at least 5.0 in log odds. That no program has a fault in the choices there is shown. The
   four runs of the last test gave practically the same numbers, so its scatter is not known; a new test needs runs that really differ;
2. then, with the experts and the build that ship, `tests/spec_sure.py` on read text: the pass must not lose sure tokens significantly more often than the one-user program (exact sign test, p below 0.05 blocks). On the model's own
   text this is passed;
3. a soak and a server session of that build with the switch on. For two users the server session has never been run.

**Not run on 9c9cdc187cb, withdrawn on 2026-12-27; to be run first by whoever turns it on:**

| Run | What it would show |
|---|---|
| `tests/test_spec_far.py forks` | the pass on the text of 1M tokens at 32,768 to the table's end, on the same prefilled state as fp32's rows: KL and top-1 there, and how many cuts of the group choice lie outside the first window |
| `tests/test_spec.py 0-41 mixed4k groups ram` | whether the pass chooses more groups wrongly than the one-user program, against fp32 arithmetic with the boards' formats: the control for own_quantum's KL of +0.0012, whose cause was not found |
| `tests/test_spec.py 0-41 mixed4k parts ram` | time stamps of the sparse attention's way back, whether 0.4 ms a round can be had there. Speed only |
| `tests/test_spec_read.py`, then `tests/spec_sure.py own long read=..` | 6,912 positions of read text with the fitted experts: does the pass lose sure tokens there |

**Result** (4b63bdd2a92, lookup tables in RAM, one user, against 160 tokens/s of the one-user step, 6.24 ms). Round = pass + drafter, one trace, 40 rounds. Tokens/s = acceptance on the four
own_* texts at temperature 0.9 divided by the measured round.

| Drafts | Round from position 700 / 2300, ms | Pass alone, ms | Tokens a round, below / past 2048 | Tokens/s below 2048 | past 2048 |
|---|---|---|---|---|---|
| 1 | 10.41 / 10.79 | 9.15 / 9.64 | 1.78 / 1.77 | 171 (+7 %) | 164 (+2 %) |
| 2 | 11.56 / 11.92 | 10.10 / 10.82 | 2.32 / 2.32 | 200 (+25 %) | 194 (+21 %) |
| **3** | 12.39 / 12.99 | 10.89 / 11.83 | 2.67 / 2.65 | **216 (+35 %)** | **204 (+27 %)** |
| 4 | 13.17 / 14.19 | 11.55 / 13.00 | 2.88 / 2.89 | 219 (+36 %) | 204 (+27 %) |

Streams through `tt/spec/loop.py`, own_chem, 400 tokens each, 3 drafts: at 0.9 with four seeds 207 tokens/s in the mean from 700 and 206 from 2300 (196 to 223); greedy 207 and 205, one stream each.
The 30 streams with 2, 3 and 4 drafts all have the tokens of single rows. 3 drafts are the setting: 4 bring 1 % below 2048 and nothing past it, where the fifth row starts a second batch.
"Past 2048" means up to about 4200. **At 32K** (long32k, 954 anchors from position 32,000 on, drafter in bfp8) the acceptance is about the same: 1.72 / 2.20 / 2.43 / 2.63 tokens a round with 1 to 4 drafts at 0.9, greedy
1.55 / 1.83 / 1.98 / 2.07. One text; the time of a pass at 32K is not measured from a current commit yet, so there are no tokens/s for it.

The gain depends on the step it is set against: 6.24 ms is the average used so far; on mixed4k the one-user step took 6.60 ms at 80 and 6.08 at 2520 (e75c20fb1a6). Against 6.08 ms, 3 drafts past 2048 are +24 %.

The 244 / 222 tokens/s given here before were computed. Wrong in them: the drafter's time (1.0 to 1.6 ms measured as round less pass, 0.75 to 0.86 assumed), and the confidence head, which was counted
in and is not built. The acceptance holds: 2.62 and 2.70 tokens a round in the streams with 3 drafts at 0.9. Bound of the confidence head: 4 % below and 6 % past 2048 with at most 4 drafts (replay
with computed times, further down), so about 225 and 216 tokens/s; not built for now.

## How the drafter works
Read from vLLM (`vllm/models/hy_v4/nvidia/dfly.py`, `common/dfly_speculator.py`, `common/dfly_inputs.py`, `hy_v4_flash/dfly_config.py`)
and SGLang, which both ship it, and from the README's figure. The transformers PR ignores these tensors. SGLang's Flash class has the
older hidden-state correction, not this checkpoint's logit correction, so vLLM is the reference. Our version: `ref/dfly.py`.

- **Anchor**: the newest token, at position p. The target has sampled it but not processed it. The block is 7 rows at positions
  p .. p+6: the anchor's embedding, then 6 times the embedding of the mask token 120009 (the target's embedding table).
  Row i proposes the token of position p+i+1 (`sample_from_anchor`); "block size 8" counts the target's extra token.
- **Fusion** (`fuse012`): f = eh_proj([enorm(E(anchor)); hnorm(h)]), h = the target's last hidden state at p-1 (the input of its lm_head).
  Rows 0, 1, 2 get + gate * f, + gate1 * f, + gate2 * f, gates per channel.
- **5 layers**: plain pre-norm residual (no hyper-connections, no experts): x += post_proj_norm(o_proj(heads * sigmoid(linear_gate(h)))),
  x += SwiGLU MLP of 9216. MLA with 32 heads as in the target's sparse layers, sink and rope theta 1e7 included, own weights for everything.
- **What a layer attends to**: draft layer j reads the cached latents (after kv_a_layernorm) and rotated keys of target layer
  25, 29, 33, 37, 41, expands them with its **own** kv_b, and only at the positions the target layer's index **selected at p-1** (511 groups + the
  own one). Then the block's rows up to itself (causal), with latents from its own kv_a. So no cache of its own, nothing to do in prefill,
  no index search.
- **Logits**: lm_head (the target's) on final_norm(x), all rows at once. Then a chain over the rows: logits_i += out_proj(slot_scale[i] *
  down(silu(gate(z)) * up(z))), z = [hidden_norm(x_i); embed_norm(E(previous token))], previous token = the anchor, then the draft just chosen.
- **Confidence head**: sigmoid(w . [x_i; the 128 values before out_proj] + b) = chance that draft i is accepted if those before it were.

Proof (goldens `reason`, 230 positions; share of draft i equal to the target's argmax while text and drafts followed it):

| Wiring | slot 0 | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|---|
| as above | .839 | .851 | .863 | .764 | .877 | .784 | .784 |
| no logit correction | .796 | .497 | .569 | .294 | .200 | 0 | - |
| block not causal | .804 | .806 | .815 | .827 | .846 | .700 | .818 |
| latents of the five layers in reverse order | .052 | .111 | - | | | | |
| fusion on row 0 only | .839 | .857 | .856 | .787 | .866 | .788 | .789 |
| positions + 1 | .830 | .843 | .862 | .795 | .867 | .788 | .763 |

The last two do not differ measurably here: for them the source code is the only evidence. The same holds for the selected
positions: on `mixed4k` (positions 2100-4096, repository text, 166 positions) slot 0 gives .313 with the selection and .319 with all positions.

**Against the released code** (`ref/dfly_vs_vllm.py`: vLLM's own drafter files, commit 8215411643d, run on the CPU in fp32; stand-ins only for what needs CUDA). Same tokens
everywhere; largest relative difference 1.7e-5 on `reason` (4 positions). Past 2048 tokens, own_chem at 2 positions: hidden 6.3e-5, logits 5.5e-5, confidence
2.9e-5, 14 of 14 drafts. This settles the fusion's rows, the positions and the selection at p-1, which the table above cannot tell apart.

## Method
The golden texts are written by hand, not by the model (ref/README.md), and the model's argmax follows them at only 79% of the tokens. So
`ref/spec_gen.py` generates: the prompts of `reason`, `code` and `agentic` (its third assistant turn) and one plain essay question (`prose`), each
greedy and at temperature 0.9, prompts included below 2048 tokens. The target is the reference with a cache, dense
weights fp32, routed experts rounded to bfp4 in RAM (from disk a pass takes minutes); with fp32 experts it matches the goldens to KL 1e-7,
with bfp4 to KL 0.03-0.09 on the first 220 tokens of `code`, mostly prompt. The device will also run bfp4 experts.
`ref/spec_eval.py` then drafts at **every** position of these texts and replays the passes.

Temperature 0.9: the token of position q is argmax(logits / 0.9 + g(seed, q)), g Gumbel noise from seed and position only, as our device
sampler does. A draft counts when it equals that token, so the text is identical with and without speculation. "Same noise": the drafter
adds the same g(seed, q) to its own logits before its argmax.

## Acceptance on six short texts (first estimate)
P(draft i accepted | the drafts before it were), over every position; "tokens per pass" replays the passes with 7 drafts, the target's own token included.

| Text (tokens) | Mode | slot 0 | 1 | 2 | 3 | 4 | 5 | 6 | Tokens per pass, k = 7 |
|---|---|---|---|---|---|---|---|---|---|
| agentic, tool call (70) | greedy | .89 | .93 | .92 | .92 | .89 | .87 | .82 | 4.6 |
| reason, thinking (365) | greedy | .86 | .86 | .82 | .83 | .82 | .82 | .71 | 4.6 |
| code, answer (145) | greedy | .82 | .80 | .78 | .80 | .79 | .82 | .83 | 3.8 |
| code, thinking (236) | greedy | .74 | .73 | .73 | .76 | .81 | .73 | .72 | 3.0 |
| prose, answer (101) | greedy | .71 | .69 | .83 | .89 | .88 | .83 | .80 | 2.5 |
| prose, thinking (183) | greedy | .65 | .60 | .59 | .57 | .52 | .50 | .17 | 2.4 |
| agentic (87) | 0.9, same noise | .88 | .89 | .87 | .94 | .94 | .92 | .91 | 4.1 |
| reason (323) | 0.9, same noise | .88 | .86 | .84 | .80 | .80 | .78 | .76 | 4.1 |
| code, answer (138) | 0.9, same noise | .79 | .77 | .75 | .73 | .72 | .71 | .68 | 3.5 |
| code, thinking (217) | 0.9, same noise | .75 | .76 | .76 | .81 | .78 | .79 | .83 | 2.8 |
| prose, answer (92) | 0.9, same noise | .76 | .63 | .56 | .61 | .71 | .50 | .40 | 2.5 |
| prose, thinking (179) | 0.9, same noise | .65 | .62 | .72 | .86 | .79 | .82 | .82 | 2.2 |

| All texts | Share of positions with 0, 1, .. 7 of 7 drafts accepted | Tokens per pass, k = 1 .. 7 |
|---|---|---|
| greedy | .22 .17 .13 .09 .07 .06 .06 .18 | 1.75 2.28 2.68 2.88 3.11 3.23 3.35 |
| 0.9, drafts by argmax | .28 .19 .13 .08 .06 .05 .04 .17 | 1.69 2.09 2.39 2.55 2.67 2.75 2.83 |
| 0.9, drafts with the same noise | .21 .18 .13 .09 .08 .06 .05 .20 | 1.74 2.24 2.57 2.76 2.89 3.01 3.10 |

- The same noise in the drafter wins back half or more of what temperature 0.9 costs. It is free on the device: same seeds, same function.
- The confidence head is usable as it is (greedy): of the drafts it gives < .2, .2-.4, .4-.6, .6-.8, .8-.95, > .95, the shares .19, .25, .40, .56, .75, .98
  are accepted; half of all drafts are in the last class.
- Passes start where a draft failed, so tokens per pass are fewer than the average over positions + 1 (greedy: 3.35 against about 4).

## Acceptance on the served model's own texts, below and past 2048 tokens
`ref/spec_own.py`: own_chem, own_quantum, own_phys, own_bio, at every position whose next token the model wrote. Target with the device's weight formats, drafter
in bfp8, temperature 0.9. The seeds are not in the log, so the noise is drawn from its distribution given the token in the text.

| Draft i right, given those before | positions | 0 | 1 | 2 | 3 | 4 | 5 | 6 | right in a row, of 7 |
|---|---|---|---|---|---|---|---|---|---|
| below 2048, same noise | 6732 | .797 | .761 | .740 | .731 | .747 | .747 | .778 | 2.75 |
| past 2048, same noise | 4403 | .790 | .747 | .748 | .749 | .763 | .762 | .782 | 2.75 |
| past 2048 without own_phys | 4221 | .783 | .736 | .736 | .734 | .745 | .743 | .761 | 2.63 |
| below 2048, drafts by argmax | 6732 | .726 | .722 | .728 | .735 | .758 | .772 | .779 | 2.42 |
| past 2048, drafts by argmax | 4403 | .695 | .708 | .724 | .740 | .771 | .772 | .801 | 2.30 |

- **Past 2048 tokens the drafter is as good as below.** own_phys has only 182 positions there (5.51 in a row, an easy ending); it moves the speed by 1 %.
- Slot 0 is close to the best that shared noise allows: the two distributions overlap by .814.
- The confidence head is too sure by about .07-.08 (.880 said, .797 true in slot 0), and still picks well.
- bfp8 costs nothing visible: fp32 on every fourth batch gives 2.84 below (1760 positions), 2.52 past (1088).
- 1, 2, 4, 8 neighbouring tokens use 16, 26, 42, 67 experts, past 2048 16, 26, 43, 69: as in the timed passes.

(Computed before the drafter ran; the table at the top replaces it.) Tokens/s, all four texts, replayed with the measured pass times (table "Sparse rows in one job: measured", between the row counts interpolated), the drafter at 0.72 ms + 0.035 per draft
(computed), against a step of 6.24 ms. "Other time" is anything else per pass: sending kernels, host.

| | other time, ms | 3 drafts | 4 drafts | confidence, at most 3 | **at most 4** | at most 7 |
|---|---|---|---|---|---|---|
| below 2048 | 0 | 235 | 236 | 237 | **244 (1.52x)** | 249 |
| | 0.3 | 229 | 231 | 230 | 237 | 243 |
| | 0.9 | 218 | 220 | 219 | 226 (1.41x) | 232 |
| below 2048, both steps on the pass (-0.58 ms) | 0 | 247 | 248 | 250 | **257 (1.60x)** | 262 |
| past 2048 | 0 | 209 | 209 | 215 | **222 (1.39x)** | 225 |
| | 0.3 | 204 | 205 | 209 | 217 (1.35x) | 220 |
| | 0.9 | 195 | 197 | 200 | 207 (1.29x) | 210 |
| past 2048, both steps on the pass | 0 | 219 | 219 | 226 | **233 (1.46x)** | 235 |
| past 2048, drafts by argmax | 0 | 183 | 179 | 187 | 189 (1.18x) | 188 |

So: the same noise is needed, at most 4 drafts are enough (one batch of sparse rows in the drafter), and the confidence head is worth 4 % below and 6 % past 2048.

## Distinct experts of consecutive tokens
Per layer, mean over the 41 MoE layers:

| Consecutive tokens | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| generated texts | 16 | 26.5 | 35.3 | 43.2 | 50.4 | 57.0 | 63.2 | 68.9 |
| golden texts, layers 1, 2, 5, 11 | 16 | 29.2 | 41.4 | 52.8 | 63.7 | 74.0 | 83.8 | 93.1 |

By layer 44 to 102 for 8 tokens; layers 1 and 2 are among the most scattered. Neighbouring tokens share little: each further token costs 6-10 experts,
12-20 us per layer. **This, not the drafter, limits the gain.** Rows of wrong drafts are taken to cost what the right ones do.

## Expected speed, one user (first estimate, before the pass was built; the table above replaces it)
Assumptions, per chip: one-user step 130 us x 42 + 0.4 ms = 5.86 ms (171 tokens/s), of which 16 experts per layer; every further
distinct expert 1.96 us (measured in the 16-user program; DRAM 1.94). Static weights, latents and index keys are read once per pass. The drafter, bfp8:

| Part | Bytes per chip | us |
|---|---|---|
| 5 layers: q_b, kv_b, gate, o_proj, MLP split over the chips, q_a and kv_a whole; 2048 latents | 45.9 MB each | 5 x (90 + 10 latency) |
| fusion eh_proj | 5 MB | 10 |
| lm_head, 7 rows at once | 98.6 MB | 193 + 15 |
| logit correction, per slot, one after the other | 9.2 MB (the part on x_i is done for all rows ahead) | 18 + 17 for two reduces and the argmax |

Extra latency per layer for 8 rows instead of 1: today's 16-row program needs about 168 us per sliding-window layer besides the experts, the
one-user program 99, the DRAM 92. "Expected" takes +25 us per layer, "today's 16-row program" +70.

Pass time in ms (k drafts, k + 1 rows verified; k = 0 is the ordinary step):

| k | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|
| no extra latency (floor) | 5.86 | 7.45 | 8.20 | 8.87 | 9.48 | 10.05 | 10.58 | 11.08 |
| **expected**: +25 us per layer | 5.86 | 8.50 | 9.25 | 9.92 | 10.53 | 11.10 | 11.63 | 12.13 |
| today's 16-row program: +70 us per layer, and 1 ms of host per pass | 5.86 | 11.39 | 12.14 | 12.81 | 13.42 | 13.99 | 14.52 | 15.02 |

Tokens/s, all texts together (tokens / time over all passes). "Confidence": the chain goes on while the next draft still pays.

| Temperature | Case | k = 1 | 2 | 3 | 4 | 5 | 6 | 7 | Confidence |
|---|---|---|---|---|---|---|---|---|---|
| greedy | floor | 235 | 278 | 303 | 303 | 309 | 305 | 302 | 339 |
| | **expected** | 206 | 247 | 271 | 273 | 280 | 278 | 276 | **304** |
| | expected + 1 ms host | 185 | 223 | 246 | 249 | 257 | 256 | 255 | 277 |
| | 16-row program + 1 ms host | 154 | 188 | 210 | 214 | 222 | 223 | 223 | 240 |
| 0.9, same noise | floor | 233 | 273 | 290 | 291 | 288 | 285 | 280 | 326 |
| | **expected** | 204 | 242 | 259 | 262 | 260 | 259 | 256 | **292** |
| | expected + 1 ms host | 183 | 219 | 236 | 239 | 239 | 238 | 236 | 266 |
| | 16-row program + 1 ms host | 153 | 185 | 201 | 206 | 207 | 207 | 207 | 229 |
| 0.9, argmax drafts | **expected** | 198 | 226 | 241 | 242 | 240 | 236 | 233 | **264** |

By text, expected case, best fixed k: agentic 388 / 342 (greedy / 0.9 same noise), reason 382 / 338, code answer 315 / 301, code thinking 258 / 241, prose answer
227 / 232, prose thinking 219 / 209. Between k = 3 and 7 the speed hardly changes: k = 7 with the confidence head is the design point.

Without the drafter (drafts copied from the last earlier occurrence of the newest 3 tokens): 186 greedy, 180 at 0.9. Not worth a verify pass.

## Design of the speculating loop (steps 2 and 3)

### Two programs, one L1 image; a load only when the way of decoding changes
A turn of the loop is verify (rows = anchor + k drafts) -> accept -> draft -> next pass. Three ways to hold it on the boards:

| Way | Cost per pass | |
|---|---|---|
| One program does all | none | the drafter's kernels must fit beside the pass's: 4.4 KB are left on the 8 K cores with window code, 6.6 KB on the W cores. Not possible without a second round of code golf |
| Two programs, each with its own image in the arena | 0.8-0.9 ms: two loads of 0.4-0.5 ms (medians, `PREFILL.md` p_fswi4), and each waits for all chips and for the host, so the boards could not run ahead of the plugin | simplest to build |
| **Two programs, one image** | sending the other program's kernels, 64 KB a core: estimated 0.03-0.1 ms, to be measured with the first drafter kernel. No load, no wait for the host: both are commands of one trace | **chosen**. The drafter's constants and counters are part of the pass's image, its working areas lie over the pass's |

The one-user program is not used in between. Loads happen when a prompt was read, when a second user joins or the last but one leaves, and for a request that must
go the ordinary way: the events that load an image today. The first pass after a load has one row (7.8 ms) and leaves what the drafter needs, so nothing changes in
prefill and no one-user step is mixed into a speculating reply.

| Memory per chip | |
|---|---|
| Pool, 1.5M tokens | 12 layers x 75.9 KB per block of 256 = 5.34 GB of the 9.2 GB free |
| Drafter's weights, 852 M values, bfp8, split over the chips | 0.23 GB (embedding and lm_head are the target's) |
| Per pass: 8 last hidden states, 8 x 5 selections of 511 groups | under 0.1 MB, DRAM pages |
| Left | 3.6 GB |
| L1 | the pass's own image. The drafter works in the areas the pass's stages use; new constants (6 item rows, 5 q norms, 5 sinks) are a few KB |
| Kernel code | 70.7 KB buffer; pass: 64.2 KB on the 8 K cores with window code, 62.1 on the W cores, 52.6 on the owners (`tools/stack_build.py`). The drafter has the whole buffer for itself |

### Accepting: why the reply keeps the model's distribution
Token of position q: t(q) = argmax(l(q) / T + g(seed, q)), l(q) = the target's logits after the tokens before q, g = Gumbel noise from seed and position alone.

1. *One token.* g is independent of l(q), because it belongs to position q and l(q) depends on earlier positions only. So t(q) has the distribution softmax(l(q) / T).
2. *A pass gives the same tokens.* Row i reads the anchor and drafts 1..i. Row 0 has read true tokens: its result is t(p+1). If draft 1 equals it, row 1 has read
   true tokens too, and so on. The rows up to the first wrong draft are kept, each is t of its position; the rest is thrown away. By induction the text is the one
   of ordinary decoding, whatever the drafter proposes, also when it uses the same noise, and whatever number of rows a pass has.
3. *What this needs.* The logits of a row must not depend on the number of rows or on the other rows. That is the bit-for-bit check of `tests/test_spec.py`. If rows did
   differ by k, k would depend on the noise (through the confidence head) and choose between two results: a small bias. So this check stays a condition for serving.

Checked with the kernel's noise on a small model whose distribution of texts is known (`ref/spec_accept_check.py`, 1,000,000 seeds, k depends on the noise): **0 texts
differ** from ordinary decoding, for drafts with and without the same noise; chi-square of three neighbouring tokens 1355 for 1470 degrees of freedom early in the text, 1448 for
1563 late. A wrong rule put in on purpose (new noise after a rejection) gives 88,804 and 41,924. The ordinary runs' z of -2.2 and -2.1 are chance: 36 more, from 12 other
models and seed sets, have mean -0.04 and standard deviation 0.92.

### Serving: vLLM is not told
vLLM schedules one token per step as today, without `speculative_config`. The adapter keeps the tokens of a pass and gives out one per step, while the device runs the next
pass. Plugin, scheduler and every API parameter stay as they are. (Told, vLLM would refuse `logit_bias` and `min_p` for every user, and a verify could not overlap any step.)

| Step the plugin asks for | Way |
|---|---|
| bucket 1, token sampled on the device (temperature 0 or above, no top_k / top_p; with or without seed) | tokens of the passes |
| anything that needs the host: top_k, top_p, min_p, penalties, bias, logprobs, structured output, forced tools | the one-user program, as today. The plugin asks for logits then, so the adapter needs no rule of its own |
| bucket 16 | the 16-user program, as today |

**Can the engine do it?** Yes. Stand-in server on this host (random words, no boards), async decode, streaming client, one user:

| Stand-in | tokens/s |
|---|---|
| a step takes no time: the engine's limit | 1170-1350, so 0.75-0.85 ms a step |
| a step of 4.5 ms (222 at best) | 217 |
| passes of 12.9 ms with 2.895 tokens (224 at best), given out one by one, two passes ahead at most | 220-228, mean 224 |
| passes of 11.6 ms (249 at best) | 245-254, mean 250 |

The engine loses nothing measurable: it empties the buffer in 2-4 ms and waits for the pass. The stand-in does not show the real backend's own work per pass (start a trace,
read two published lines); today that is about 0.25 ms per step (154 served, 160 offline).

**Loop** (`tt/spec/loop.py`). A steady `decode` hands out a ticket for the next position, `read_end` returns its token, waiting for a round (pass + drafter) if it is not there. At every
`decode` the adapter submits rounds until two are under way, only there, so that no other thread than the plugin's calls into ttnn. A ticket is given only if the rounds under way are
certain to bring its token (one each at least); so it can also be read after the request has ended. A round needs nothing from the host but the engram rows of its tokens: accept,
drafts and the next header are made on the device. In a round the drafter publishes the one line of 16 words (`s.hpp` L_ACC): the two tokens before the anchor, the anchor, the drafts, how many
rows were right, the position. The adapter's tokens and the engram rows of the next pass follow from it: row b belongs to words b, b + 1, b + 2 (`engram.cpp`, row mode 3).

Let v = the position the plugin believes in (steps submitted), A = the last known anchor, 5 rows at most per pass. A pass that is submitted while another one runs can write up to A + 9.

| Question | Rule |
|---|---|
| Pages | The hub drops rows at or beyond `limit` = 256 x blocks in the slot's page table, which the host writes to the mailbox page and the hub reads at the start of every pass. The host submits a pass only if its anchor is below the limit in any case (A + 5 per pass under way). vLLM allocates the next block when it schedules the step at the edge; that step's page table raises the limit. So the run ahead pauses for one or two passes per 256 tokens, about 1 % |
| End of the page table | The drafter lays out 4 rows from the new anchor p, however many drafts are asked for, and looks up the pages of all of them. From p = 1,048,573 on that read went 64 B past the table's 4096 columns, onto weights in L1, unreported. Since 24d9962187c rounds have no row from 1,048,572 (`loop.END`) on; the last up to 3 tokens of a full context are single rows of the pass. `tests/test_spec_loop.py`: 60 of 60 texts wrong without the rule, 0 of 100 with it. On the boards (`tests/test_spec_end.py`, d16a5624f62, 1226_202538): words behind the table and the other slot unchanged; without the rule 52 of 96 cores' words changed and 75 of 100 tokens of the other slot differ. The full slot's own 511 tokens **failed** there from 1,048,080 on: batches in parts, see below; the run with that fix is queued. A guard in the kernels is a patch for a later build |
| Raw keys of the unfinished group | They have one place per slot and chip, which the group 4 further on overwrites. To go on at v in the ordinary way, the tokens from 4 (v / 4) on must still have theirs. So a pass is submitted only if A + 9 <= 4 (v / 4) + 15. This holds as soon as the plugin has taken all but about 3 tokens of the buffer, long before the pass that is running ends. Within a pass 4 rows at most are taken back, which the rule covers |
| Rings, snapshots | A snapshot is taken at a block's edge at or before v, from a ring of 1024. Its window ends at the edge, and all in it was accepted. Rows ahead lie at most 255 + 15 behind the edge; the ring has room for 513 |
| Latents, pooled keys | By position. All before v come from right tokens; those at v and later are written again before anything reads them (masks, and only groups before the own one are candidates) |
| Engram history | The reload takes the last three tokens from the adapter's ids up to v. Feeds of dropped passes are answered and not used, as after a forced step today |
| Seeds | t(q) depends on the logits of q, the seed and q. The logits are the same bits for any number of rows (test_spec), so the cut of the passes does not matter. A step of the one-user or 16-user program in between has other rounding, as between those two today |

| Event | Thrown away | Then |
|---|---|---|
| Reply ends, abort, preemption | the buffer and up to two passes under way | the adapter submits no more before it releases the slot. What still runs writes only into blocks that were the slot's, and the device does it before anything of a later owner of these blocks |
| Second user joins | the same | the new prompt waits for the passes under way, at most about 25 ms. All live rows then reload at v |
| Reload with tokens in the buffer (sampling moves to the host, a prompt was read in between) | the same | the plugin has read all its steps before it reloads. The ordinary step starts at v with the ids given out |
| One user left | nothing | reload: image load 0.4 ms, first pass with one row |

A pass that is dropped costs time only while something else waits. While another prompt is read in chunks, every reload starts with a one-row pass (7.8 ms instead of 6.2): accepted, rare.
The stand-in backend gets the same loop, with drafts right or wrong at will, wrong rows really written and the raw keys kept in 4 places, so that a broken rule shows on the host.

### The drafter's program
The pass's sources with `DFLY` defined, its 15 items behind the pass's in one table, all counters go on (`s.hpp` FSTART .. FCHAIN, `Program.draft`). Its plain residual is a boundary with one
stream. The five sparse layers get the target's groups from a DRAM page that the pass leaves per layer and row, add the block's own tokens, and write nothing to the pool.

| Check | Where | State |
|---|---|---|
| Both programs compile, stacks, kernel buffer (pass 4.1 KB left, drafter 20.9 KB) | `tools/stack_build.py verify drafter` | passes |
| Engram rows of a text and its drafts, what a reload refuses | `tests/test_engram_line.py`, host | passes, 1263 rows |
| The loop on a stand-in whose rejected rows are really written: random drafts, stops, late reads, two threads | `tests/test_spec_loop.py`, host | passes, 305,468 tokens; without the raw-key rule 20 of 60 runs fail, without the page rule 55 |
| Drafts and logits against `ref/dfly.py` on 48 anchors below and past 2048; time of a round; the loop's text against single rows, greedy and at 0.9 | `tests/test_dfly.py`, boards | run, see "Before it is served": the drafter's logits fail on a prompt's text, all 30 streams have the tokens of single rows |
| Changes between all programs, with engram rows still owed | `tests/test_spec_switch.py 2 drafter`, boards | passes, 40 of 40 (1226_145306) |

Not built yet: the confidence head (244 against 235 tokens/s with 3 drafts always, computed).

### State after a rejection
Everything is addressed by position, so nothing is copied back:
- **Rings and paged latents**: rows beyond the accepted count are stale; attention masks by position, the next pass overwrites them.
- **Index groups**: keep the raw token keys of the open group (at most 3 before the anchor) and pool again whenever a group is written; a group
  that contains a rejected token is never a candidate before the correct tokens have rewritten it, because only groups < own group are.
- **n-gram feeds**: the anchor's rows can be fetched early, those of the drafts only when the chain is done: 8 rows x 16 heads for 4 layers, the
  host loop's answer for half a bucket of 16. Row i needs drafts i-1 and i-2. The feed number counts passes, not tokens.
- **For the drafter**: per row the last hidden state and the selections of layers 25..41 (8 x 5 x 511 ids, 40 KB per chip) until the count is known.
- **Sampler**: no state, position and seed only.
- After a prefill the first step is an ordinary decode, which leaves the drafter's inputs; prefill does not change.

## The verify pass (step 1)
**Rows of a pass are rows of the 16-row program** (`tt/decode16`), all in one slot, at ascending positions; unused rows have position -1. `tt/spec/program.py`,
kernels `s_*`. Shared with the one-user program: rings, pool, page tables, weights, engram loop, the one feed counter. Own L1 image.

What the rows must see of each other, and why the rest needs nothing:

| | |
|---|---|
| Sliding window | K core c reads the slot's ring ahead, which lacks the tokens of this pass. User core u therefore sends its token to the K cores of rows u and later; core c puts rows 0..c into its window. Every core writes only its own row to the ring |
| Sparse attention, one job per row in row order | Row i needs the latents of the rows before it in its own group, and the pooled key of a group that the row before completed. Both are read only after all K cores have reported the job before as done (`job_before` in `s_d_dm.h`); everything else is still read ahead |
| Engram rows, boundary, experts, sampler | rows are independent; engram rows come from each row's own last 3 tokens, noise from (seed, position) |
| After a rejection | nothing to undo: positions are written again by the next pass. A stale ring row lies above the window of every accepted position |

Results do not depend on which rows share a pass: sums over the window run in the order of the window's units, experts' sums are exact.

Expected time, from stage times of the two programs (us; experts 16 / 43 / 69 for 1 / 4 / 8 rows at 1.96 us):

| Stage | one-user program | 16-row program, any row count | can become with 8-row work |
|---|---|---|---|
| window item, input to next input | 64 | 98 | 70 |
| sparse item | about 88 | 82 + 28 per row | 65 + 28 per row; all rows in one job: about 100 |
| MoE item besides the experts | 36 | 69 | 45 |
| **Pass, 1 row** | 6.3 (measured 6.5) | 8.9 | |
| **Pass, 4 rows** | | **12.1** | 10.1, one job 9.2 |
| **Pass, 8 rows** | | **15.5** | 13.5, one job 11.2 |

DRAM alone: 7.1 ms for 4 rows, 9.2 for 8.

**Stop rule, restated for the 6.5 ms step.** With 3 fixed drafts and 0.82 ms for the drafter, temperature 0.9: 10 ms gives 1.54x, 11 ms 1.41x, 12 ms 1.30x, 13 ms 1.21x
(the confidence head adds about a tenth). Go on at 11 ms or less for 4 rows (the gain that 10 ms had against 5.86). Stop at 13 ms or more. Between: only with
named latencies whose removal gets below 11.

### Measured (26 December, all 42 layers, commit f842995215e; times from layers' stamps and 24-40 passes)
Own kernels with tiles of 8 rows; the sparse attention still runs one job per row. One user's ordinary step is 6.5 ms.

| Rows | ms per pass at position 80, each row going on by itself / with given tokens | at position 2520 (the sparse layers select) |
|---|---|---|
| 1 | 7.77 / 7.89 | 7.82 / 7.96 |
| 2 | 8.97 / 9.01 | 9.33 / 9.48 |
| 4 | **11.03 / 10.81** | **12.28 / 12.37** |
| 8 | 14.43 / 14.55 | 17.09 / 17.23 |

(The first column is from the build before `job_before` was added.)

| Item, 4 rows (8 rows), us | below 2048 tokens | past 2048 |
|---|---|---|
| window | 81 (84) | the same |
| sparse | 127 (212) | 228 (398) |
| MoE | 123-162, by experts; 54 of it besides them | the same |

**Correct:** a row's logits are bit for bit those of one row per pass, for passes of 1 to 8 rows in changing order and for passes that end in wrong tokens and are
written again (80 positions from 0 and 80 from 2440 on all layers, 110 around 2048 on layers 0-5). Latents and pooled keys of slots filled with 5 and with 8 rows per
pass are the same bits. Against the fp32 reference it is as good as the one-user program (KL mean, verify / one-user): reason 0.0091 / 0.0091 (414 tokens),
code 0.0184 / 0.0177 (512), mixed4k from 2440 0.0074 / 0.0080 (59). It is not bit-equal to the one-user program: the greedy token is the same in 922 of 926 cases
of the first two texts. So a reply that mixes 1-row steps and passes can leave the text of the one-user program at near-ties. **Accepted for now as a known limit**, of the same class as one user against the
16-user program: other order of sums, same distance to fp32. A loop that uses passes only (1 row costs 7.8 ms) does not have it.

**Positions 2040-2149 of mixed4k: the difference that was a defect, of the one-user program.** The pass and the one-user program differed there by KL 0.41 in the
mean and 20 at one position. The same text twice through the one-user program gave the same bits at 10 of 110 positions, through the pass (three slots) at 110. Cause: the
hub core's own late copy of its multicast list, in `d_b.hpp`, fixed in 88d229b476c. The verify pass sends its finished list once and does not have it.

| 42 layers, KL to fp32, mean / median | verify pass (213aebb1f0c) | one-user, before the fix | one-user, 88d229b476c |
|---|---|---|---|
| mixed4k 2040-2149, output of a tool | 0.889 / 0.073 | 1.091 / 0.063 | 1.062 / 0.057 |
| own_chem 2040-2149, all written by the model | 0.0148 / 0.0025 | 0.0152 / 0.0024 | not measured |
| text twice, positions with the same bits (mixed4k; own_chem) | 110; 110 of 110 | 10; 9 | 110; not measured |

The first row says nothing about quality: fp32 itself misses these tokens by 7.3 nats in the mean (1.6 on the assistant's tokens of that file, 0.7 on own_chem), so tiny errors
turn its predictions over, as at 2041 and 2083, where both programs stay far from fp32 (6.7 and 8.0; 12.2 and 12.6) after the fix too. The span is
judged like the others all the same and fails, see the failed checks below; own_chem and own_quantum are additional.

**Stop rule:** below 2048 tokens the pass is at the limit of 11 ms, past them 1.3 ms above it, in the zone that asks for named latencies:

| What | Saves per pass of 4 rows, estimated |
|---|---|
| Sparse rows in one job (a row takes 14 us more below 2048 tokens, 33 past them, 12 layers) | 0.5 ms below, about 1.2 past 2048 |
| Window attention: a row's work on two or more K cores (o arrives 19 us after the gate is done, 30 layers) | 0.3-0.5 ms |
| Boundary: 24-26 us from the item's output to the next input, 84 items: scalars and messages | each 5 us saved is 0.4 ms |

With the first two: about 10.1 ms below 2048 tokens and 10.7 past them.

### Before it is served

- **A stop on the boards, explained: the test's own cut programs** (`tests/test_spec.py 0-41 mixed4k parts`, logs 1226_142110 and 1226_145315, dump `work/logs/dfly_1226_150003.triage`). The one-user program was
  run with its first 4 of 90 items, ending on layer 1's engram item. A layer's consecutive items have their weights read as one stretch, booked on the first of them (`tt/decode/program.py`), so the
  readers (`dec_read.cpp`, line 74) waited for room for weights that no item took; all other kernels of the program had finished. A complete program ends with a layer. Since e75c20fb1a6 the test cuts at
  layer ends. The first stop left no dump; same code, same first cut.
- **The start of a server 20 times** (`parts starts=20`, e75c20fb1a6, log 1226_150406): traces and cached programs dropped, L1 loaded anew, 80 one-user steps, 10 passes: 20 of 20 went through with the
  same logits. The weights stay loaded, so it is a server's start only from there on.
- **A program cut short** inside a layer whose weights do not fit the readers' ring is refused with a sentence since b455f520212 (`no_cut` in `tt/decode/program.py`; one user and pass, not the 16-user program).
- **Switches between the programs** (`tests/test_spec_switch.py 2 drafter`, ba6ac390bca, log 1226_145306): one user, 16 users, prefill, pass, pass with drafter, 42 layers: 40 of 40 switches, no logit different.
- **Multicasts of the sparse layers.** Four hubs, WCORE and HOME sent to the K cores for several rows with nothing that orders them, which the path-reservation fault needs
  (`tt/kernels/multicasts.md`; the probe lost none in 5.4e8 overlaps). They now write to each core by itself (`to_each`). It costs no time: mixed4k at 80, 4 rows 10.943 ms before (9af03cedda3), 10.935
  after (51f439cd1e5); 8 rows 13.798 and 13.785. Bits: 80 of 80 positions as single rows, on 42 layers, at 0-79 and at 2440-2519.
- **Times need the lookup tables in RAM.** From disk the pass of 4 rows took 13.54 ms at 2520 and a round with 4 drafts 23.5 ms. The backend's rounds use the ordinary step's host loop and its tables,
  which are in RAM; the statistics have the mean and the longest ms per round.
- **Failed checks of the item test** (`tests/test_spec_item.py`), limit 1e-2, worst of 32 heads. "Formats alone" (`format_share`) rounds the reference's own numbers as the devices hold them
  (from the layer's input on, bf16 values, bfp8 weights, to nearest) and nothing else; it is printed beside the checks and is not their limit. In brackets the largest over 21 positions around.

  | Last job's sums: layer, position | limit | devices | result | formats alone |
  |---|---|---|---|---|
  | 5 at 1030 | 1e-2 | 2.1e-2 | FAIL | 2.7e-2 (2.8e-2) |
  | 5 at 2047 | 1e-2 | 2.2e-2 | FAIL | 2.1e-2 (3.0e-2) |
  | 0 at 1030 | 1e-2 | 1.4e-2 | FAIL | 1.6e-2 (7.3e-2) |

  Cause as far as shown: the exponential (scores up to 13) turns the query's rounding into a head's error, and the formats alone are of the devices' size. An added check holds the sums to the
  position's own figure; from the numbers above it fails at 2047. Query on the latents: 7.8e-3 to 9.4e-3 in the last runs (ok), 1.3e-2 in an earlier one on layer 0 (FAIL); formats alone 0.74e-2 to 0.97e-2.
  - Layer 0's `o_proj` 1.3e-2 and streams 1.9e-2: FAIL. Bfp8 weights alone move them by 1.1e-2 and 1.7e-2; against the reference with these weights they are at 4.5e-3 and 7.8e-3.
  - Sums from the device's own query, layer 5 at 1030: 1.2e-2, FAIL. Cause: the reference took the rows that this pass writes itself from fp32; with the devices' own rows it is 2.2e-3 (layer 0: 9.7e-3 and
    5.5e-3). Added as a check of its own; the old one stays and fails. Past 2048 the choice of groups comes on top, and the FPU's sums in lanes of 8, both found on the 16-user program.
- **The experts' item, layers 7, 8, 14, 39 with the fitted experts: FAILS in all four** (9c9cdc187cb, 27 December 06:19Z, `1227_061749_spec.log`; 8 rows of reason, positions 709-1963). The run still had the
  limits 2e-2 for the latent and 3e-2 for the shared expert, raised in 9b1ae11c845 and taken over here when they had long been put back elsewhere, and 0.25 for the sum of the experts and `moe_up`, where
  `test_dec.py` has had 0.2 from its first version. All four are at the first limit since bae93b009f6; the results below are judged by it. By the limits of the run only layer 7's sum failed.

  | Worst of 8 rows | limit | layer 7 | layer 8 | layer 14 | layer 39 | formats alone, on the host (7, 8, 14, 39) |
  |---|---|---|---|---|---|---|
  | latent (moe_in) | 5e-3 | 9.8e-3 FAIL | 1.0e-2 FAIL | 8.3e-3 FAIL | 6.6e-3 FAIL | 9.9e-3, 1.0e-2, 8.4e-3, 6.6e-3 |
  | shared expert | 1e-2 | 9.8e-3 | 7.5e-3 | 1.1e-2 FAIL | 1.3e-2 FAIL | 9.8e-3, 7.5e-3, 1.1e-2, 1.3e-2 |
  | sum of the experts | 0.2 | 2.6e-1 FAIL | 9.9e-2 | 8.6e-2 | 1.7e-1 | 1.2e-1, 9.9e-2, 8.6e-2, 1.7e-1 |
  | moe_up | 0.2 | 2.4e-1 FAIL | 8.8e-2 | 7.6e-2 | 1.6e-1 | 1.2e-1, 8.7e-2, 7.6e-2, 1.6e-1 |

  Layer 7's sum: one row of 8 has another expert than fp32. The log does not say which row or which expert. On the host, with one row's 16th expert exchanged for its 17th and the other seven as in fp32, only
  position 1028 (expert 131 against 451, gap 2.4e-5 at scores of 0.117) gives the devices' figures, and it gives all five: sum 2.63e-1 with median 9.2e-2, `moe_up` 2.41e-1 with median 8.6e-2, 91 distinct
  experts. The next largest is 2.36e-1. So the failure is this one expert at a near tie, inferred and not read back. The formats' own scores do not make this exchange (gap 2.8e-5), and the devices' scores were
  not read. With fp32's experts the row is at 0.13 with the plain and 0.08 with the fitted weights; in fp32 arithmetic the exchange alone costs 0.25. The same row alone and in row 5 of 8 has the same bits.

- **First run of the drafter (1226_135945): stopped before the drafter ran.** Explanation from the code: a launch found its first entry in the item table as item number mod table length, so the second of
  two passes with no drafter between them started at the drafter's items. Since dd73cdf633f the pass starts at the table's start and the drafter behind the pass's items (`first_entry` in `s.hpp`).
  The rerun wrote 95 positions by passes without a drafter between them and went through, as did two longer runs. No dump of the stop exists.
- **The drafter against fp32** (`tests/test_dfly.py`, limit KL 0.02 + 2 x that of the bfp8 drafter, 24 anchors each, drafts 1 to 4):

  | own_chem | KL | result |
  |---|---|---|
  | the model's own text, 600-715 | 0.0015, 0.0029, 0.0010, 0.0043 | ok |
  | past 2048, 2200-2315 | 0.0013, 0.0025, 0.0056, 0.0040 | ok |
  | 96-211, 20 of 24 in the prompt | 0.031, 0.020, 0.067, 0.041 | drafts 1, 3, 4 **FAIL** |

  The test's line "below 2048" takes the first and the last row together and says ok; the last row counts as failed. No cause looked for: the pass decides every token, so it can only cost acceptance, and nothing is drafted in a prompt.
- **The drafter's noise** is the target's: 128 of 128 drafts at 0.9 are the host's choice from the devices' logits with the noise of their position; in 28 of them the noise changed the token.

- **Host path, checked without the boards** (`tests/spec_serve.sh`: real server and plugin, stand-in backend, the backend patch not committed yet): 99 replies with rounds against the plain
  server, 0 differ; 14,007 tokens from 4,132 rounds, 158 dropped, 103 rounds unread; stress with 1, 2 and 24 users without a stop. Structured output, logprobs, penalties, min_p, logit_bias,
  companions that force host sampling, conversation turns. In the first version 8 seeded replies beside such companions differed; plain against plain differed in the same 8, since the moment
  sampling moves to the host varies. That request is greedy now, so a seeded one in that situation is not compared.

### Sparse rows in one job: expected gain, written before building it
Bound: extra rows that cost nothing save 3 x 14 x 12 = 0.5 ms below 2048 tokens and 3 x 33 x 12 = 1.2 ms past them, so 10.5 and **11.1 ms at best**: this step alone
cannot bring the pass to 11 ms past 2048 tokens. A row's own work stays: the W cores send its inputs (about 3.5 us), 16-17 units are read, multiplied and passed
on (4-5 us), its histogram, cut and lists (6-8 us on one core, side by side if each row has a hub core of its own). So 5 us per extra row below 2048 and 9-10
past them are expected: **0.3 ms and 0.85 ms saved, about 10.7 and 11.4 ms**.

How: up to 4 rows form a batch (8 rows are two batches). Every stage runs over the rows of the batch before the next stage starts. Each row keeps its own list in its
own order, so its sums have the same bits as alone. The rows' units are numbered one after the other over the 24 cores; if a batch's units do not fit, it is split.
Rows of the batch that an earlier row's token or finished group concerns get the token's row from L1; the key of a group finished inside the batch is written before
its block is scored.

### Sparse rows in one job: measured (commit b82f47fe6f0, all 42 layers)
| Rows | ms per pass at position 80, going on by itself / with given tokens | at position 2520 | before, at 80; at 2520 |
|---|---|---|---|
| 1 | 7.80 / 7.88 | 7.97 / 8.05 | 7.77; 7.82 |
| 2 | 8.83 / 8.85 | 9.31 / 9.43 | 8.97; 9.33 |
| 4 | **10.55 / 10.57** | **11.88 / 12.00** | 11.03; 12.28 |
| 8 | 13.66 / 13.86 | 16.10 / 16.29 | 14.43; 17.09 |

4 rows gained 0.48 ms below 2048 tokens (0.3 expected) and only **0.40 ms past them (0.85 expected)**. A sparse item of 4 rows takes 111 us instead of 127, and 177 instead of
228. The other 0.5 ms between the two positions is the text: the last layer's experts take 146 us at 2520 and 122 at 80, for 43 and 44 experts.

Rows are bit for bit those of one row per pass in every run (0-79, 2440-2519, own_chem and own_quantum 2040-2149). KL mean to fp32, verify / one-user (88d229b476c or later):

| Text, positions | verify pass | one-user program |
|---|---|---|
| own_chem 2040-2149, 110 tokens of the model | 0.0148 | 0.0152 |
| own_quantum 2040-2149, 110 tokens of the model | 0.0245 | 0.0210 (difference 0.0036, standard error 0.0030) |
| mixed4k 2440-2519, 59 tokens of the model | 0.0074 | 0.0077 |
| reason 0-79, all positions | 0.0735 | 0.0777 (difference -0.0042, standard error 0.0123) |

**Failed checks of `tests/test_spec.py`, pass against the one-user program (limits KL 0.02, top-1 90 %):**

- mixed4k 2040-2149: KL 0.283, top-1 92.7 % (after the fix 88d229b476c; 0.43 and 91.8 % before). Output of a tool, where fp32 is wrong by 7.3 nats a token. From b82f47fe6f0 to 4b7b9495a55 the
  test did not judge this span; no run in between shows it as ok for its KL.
- mixed4k 0-79: KL 0.044 (first judged at 9af03cedda3 and 51f439cd1e5, the same in both). Text of the prompt. Against fp32 the pass is 0.021 worse, standard error 0.022: no difference shown.
- reason 0-79: KL 0.0212. Both programs are equally far from fp32 there, see the last line of the table. To be measured on the full texts.

A batch whose units do not fit runs in parts; that had never been run and was wrong: see "Batches in parts" below. The host's mailbox is now a page in DRAM that the hub reads at the start of a pass; its cost was not measured on its own (1 row: 7.80 ms, 7.77 before).

**What would bring 2520 below 11.5 ms:**

| Step | Bound | Expected |
|---|---|---|
| Window attention, a row on two K cores (with 4 rows, four of the eight are idle). The latents' o arrives 19.6 us after the gate is done; the K core takes 26 us from the query to o | 19.6 us x 30 layers = 0.59 ms | about 11 us a layer, 0.33 ms, at both positions |
| Past 2048: histograms and lists of rows 2 and 3 on the K core's other RISC, idle there. Guess: these loops are not stamped yet | 16 us per extra row x 3 x 12 = 0.58 ms | 0.25 ms, to be stamped first |
| Both | | **about 11.3 ms at 2520, 10.2 at 80** |

### Where one row costs more than the one-user step (e75c20fb1a6, mixed4k at 2520, tables in RAM)
us from an item's input to the next one's, mean; ms per step in brackets.

| Item | One-user step | Pass, 1 row | 2 rows | 4 rows |
|---|---|---|---|---|
| window, 30 | 51.3 (1.54) | 76.7 (2.30) | 82.7 (2.48) | 94.1 (2.82) |
| sparse, 12 | 76.7 (0.92) | 107.7 (1.29) | 133.1 (1.60) | 185.5 (2.23) |
| experts, 41 | 75.9 (3.11) | 85.9 (3.52) | 114.8 (4.71) | 153.7 (6.30) |
| engram, 4, and the dense MLP | (0.24) | (0.36) | (0.36) | (0.36) |
| start and head | (0.27) | (0.37) | (0.23) | (0.02) |
| **step** | **6.08 ms** | **7.85 ms** | **9.37** | **11.73** |

At 80 the step takes 6.60 and the pass with one row 7.77 ms. So one row costs 1.77 ms more at 2520: window 0.76, experts 0.41, sparse 0.37, engram and dense 0.12, start and head 0.10. Bound: a round with 3 drafts
without all of the 1.77 ms would take 11.2 ms, 236 instead of 204 tokens/s past 2048. That is a ceiling: how much of it several rows need is not measured. Start and head are what is left after subtracting items measured
in cut programs from a free run, so they carry both errors (0.02 ms with 4 rows cannot be right). By design the one-user step spreads a row's window attention over 16 K cores, the pass over two at most.

### Soak of the backend with HY41_SPEC=3 (6fa4716d2b4, `1226_151445_spec.log`)
PASS: 30 minutes, 63,787 steps of 16 users, 75,581 tokens of one user in 712 starts, 1,809 prompts, 0 wrong, no wait gave up. 26,696 rounds read, 2.85 tokens a round; from one line of a round to the next
13.26 ms mean as the host sees them, 29.9 ms the longest. 569 tokens dropped and 893 rounds unread at the ends of stretches. "Wrong" means: against the same slot's single rows of the pass.
Given + dropped is 111 more than read: tokens still under way when a stretch stops and read afterwards are not counted as read. The figures are for prompts cut at arbitrary places, not for served texts.

The one-user program chooses another token within 400 in 15 of 16 slots. What the stored results say about that (11,188 positions of the four own texts; no board time):

| | below 2048 | from 2048 on | all |
|---|---|---|---|
| exactly one of the two programs has fp32's top-1: they differ for certain | 76 (1.12 %) | 50 (1.13 %) | 126 (1.13 %) |
| the one-user step is the one that agrees with fp32 / the pass is | 38 / 38 | 22 / 28 | **60 / 66** |
| neither has it: whether they differ is not known | 248 | 174 | 422 (3.8 %) |

- 103 of the 126 are near ties: fp32's two best logits are less than 0.5 apart (15 % of all positions are).
- Greedy slots: 7 partings in 586 steps, 1.2 % a step. As expected.
- Slots at temperature 0.9: 8 in 273 steps, 2.9 % a step. Expected about 1.4-2.0 %, if the difference of the two programs has the shape of the one-user step's error against fp32, scaled to the share above. As early as
  this by chance: 4 to 13 %. The next section settles it: the sampler is right, and on these prompts the programs' logits differ more than on the own texts.
- The pass's logits were not kept (`own_pass.npz` has KL and top-1 only), so the KL between the two programs on the own texts and the 422 positions need a run (queued).

**Soak of the merged build 0c4763cf7d0** with HY41_SPEC=3 (`1226_190426_soak.log`, seed 1; the one above had seed 0): PASS. 30 minutes, 50,476 steps of 16 users, 54,480 tokens of one user in 547 starts, 1,399 prompts,
besides them 116 whole prompts in calls of 2048 with steps of 16 users between the calls, 0 wrong, no wait gave up. 19,847 rounds read, 2.77 tokens a round, 13.22 ms from one line to the next, 21.4 ms the longest. 562 tokens dropped
and 645 rounds unread at the ends of stretches. Partings from the one-user program again in 15 of 16 slots. The seed sets where a prompt's last chunk starts: in the four slots where that place is the same in both soaks
(2, 10, 11, 15) the partings are the same to the token (none in 2), in 10 of the other 12 they are elsewhere. That fits the next section: the difference goes with the state.

**Soaks of 9c9cdc187cb, fitted experts, HY41_SPEC=3, two users in turns** (2026-12-27): PASS, 0 wrong. 30 minutes: 1,283 prompts, 2.81 tokens a round, 13.29 ms mean, 20.5 ms the longest. 10 minutes with 40 units, so that batches go
in parts: 322 prompts, 77,318 further parts, 2.83 tokens a round, 13.45 ms mean, **1,268 ms the longest**.

**That round of 1.27 s: very likely the test itself.** The time from one line to the next holds everything the caller does in between, and the soak reads the devices' whole memory now and then with a line still to be fetched. Since
dd11913cc82 the loop keeps the five longest rounds with their parts: `wait` (a thread stood waiting for the line) and `else` (nobody asked for it), when, and what ran before. Prediction before the run: the slow rounds are nearly
all `else`, right behind a look at the memory. 6 minutes of dd11913cc82 with a look after every stretch (PASS, 0 wrong, 95 prompts, 3,909 rounds):
- the two longest, 2,468 and 1,674 ms, had 0.1 and 0.0 ms of waiting and stood right behind looks of 2,441 and 1,645 ms;
- the next three, 121 to 148 ms, all in one second, also without waiting and without a look before them: the host's process did something else, what is not known;
- the longest wait for a line was 19.5 ms. For users this one counts: `spec_round_ms_waited` in the statistics.

The old round itself had no such record, so for it this is inferred: 10 minutes, the same test, a look of about the same length.

### Large single-step differences behind the soak's prompts
Texts: the soak's 16 prompts (130 to 38,076 tokens of documentation cut at arbitrary places, no chat template) and the 300 tokens that the one-user program wrote behind each. The other programs get the same tokens.
The outputs drift into repetition, and KLs are about ten times those of the own texts; none of this is an acceptance figure.

**1. The sampler is not the cause** (7d5121fe705, `1226_160142_spec.log`; rounds: 55cdfded805, `1226_164407_spec.log`). All 14,400 tokens of single rows, 4 x 320 of passes of 4 and all tokens of 80 rounds a slot are the
host's draws from the program's own logits. With the same noise on both programs' logits 3.48 % of steps part (95 %: 2.72 to 4.28), measured in free runs at 0.9 2.70 % (2.13 to 3.38).
The first of the two runs ended with FAIL: its check of the rounds read the drafter's logits, which lie in the same buffer as the pass's. Corrected, it passes in all 16 slots.

**2. 80 of the 4,800 steps have a KL above 1 from the one-user step** in the pass or the 16-user program; from 2048 on 1.6 % of the steps, below 0.27 %. Each of these steps three times, and the one-user step a
fourth way, behind a prefill of the whole text: all repeat bit for bit. KL here is the mean of both directions:

| Pair | above 1, of 80 | median |
|---|---|---|
| one user / pass | 57 | 1.84 |
| one user / 16 users | 38 | 0.89 |
| the one-user step on the state decode wrote / on the state prefill wrote | 38 | 0.88 |
| pass / 16 users | 34 | 0.66 |
| pass / one-user step on prefill's state | 35 | 0.86 |
| 16 users / one-user step on prefill's state | 30 | 0.50 |

- The steps were chosen by their distance from the one-user program, so its rows are biased upwards. Alone against three that agree: one user 5, pass 6, 16 users 3, prefill's state 0; the other 66 have no single outlier.
- The third row is one program on two states. Slot 7 step 94 is the clearest case: pass, 16 users and the one-user step on prefill's state give the same token with 99 %, the one-user step on its own state another.
- Rounding alone moves such steps: between the two runs the 16-user program got HY41_ROT=4 and HY41_SUM=1, and of its 54 steps above 1 only 30 stayed there.
- Where the last three tokens had occurred before: nowhere 1,392 steps, 0.22 % of them jumps; only in the prompt 443, 0.90 % (4 jumps); only in what decode wrote 2,263, 2.78 %; both 654, 1.53 %. This does not show which
  positions the attention used.

**3. Against fp32: the weight formats alone do the same** (slots 10, 15 and 3; 900 steps; variant A of `ref/quant_sim.py` on the CPU: experts bfp4, other weights bfp8, all arithmetic fp32)

| | KL mean | above 0.3 | above 1 | above 3 | top-1 |
|---|---|---|---|---|---|
| variant A, no board | 0.196 | 62 | 25 | 14 | 94.0 % |
| one-user step | 0.177 | 58 | 27 | 16 | 93.7 % |
| pass | 0.188 | 66 | 30 | 16 | 93.9 % |

- Of the one-user step's 27 steps above 1, 20 are above 1 in variant A as well, of the pass's 30 22; by chance about 1.
- Pass less one-user step +0.011 (95 %: -0.036 to +0.061); top-1 right alone: one user 7, pass 9.
- The jumps grow in number over the 300 steps in variant A too, which has neither a decode state nor a prefill boundary.

| Slot / step | variant A | one user | pass | 16 users | one-user step on prefill's state |
|---|---|---|---|---|---|
| 10 / 292 | 7.31 | 0.01 | 7.62 | 1.66 | 1.51 |
| 15 / 77 | 4.11 | 0.01 | 0.00 | 2.81 | 1.03 |
| 15 / 105 | 10.28 | 11.15 | 11.08 | 11.74 | 13.35 |
| 15 / 235 | 29.19 | 0.47 | 9.60 | 0.61 | 0.13 |
| 3 / 77 | 2.17 | 3.06 | 2.53 | 3.06 | 5.01 |
| 3 / 134 | 0.09 | 0.24 | 1.91 | 0.93 | 1.07 |

So in these slots there is no sign of a fault in either program. It does not rule one out:
- The device figures of the first fp32 table are lower bounds (256 best logits, the rest as one class). The second table has full logits.
- 7 steps of the one-user program and 8 of the pass are above 1 where variant A is not. The boards' arithmetic may be the reason; not shown.
- 16 users have fp32 figures at the six steps only.
- The three slots end at 1,801 tokens. Past 2048, where the choice of groups starts and jumps are six times as frequent, nothing here is compared with fp32; own_swe32k takes that place (next section).

**4. Every program on every program's state** (b6fbb399d68, `1226_164920_spec.log`, PASS; the 16-user program's sums of routing scores are exact again in this build). The difference goes with the state, not the program:

| Steps with KL above 1, of the 80 | |
|---|---|
| one user's step, on two of the four states (one user, pass, 16 users, prefill): six pairs | 32 to 48 |
| the pass's step / the 16-user step, the same | 33 to 48 / 31 to 38 |
| two programs on one state: twelve pairs | 8 to 19 |

Mean KL 2.37 between states and 0.66 between programs; at 35 steps the state counts more than four times as much as the program, at none the other way round. All pairs of states are far apart, not one state from the others.

- **Engram rows** in L1 before the 80 steps, 4 layers on 4 chips, against the tables: 0 of 1,280 differ. The one-user step going on by itself and given its tokens: the same bits at 80 of 80.
- **Words of the states** at five of the steps (10/292, 15/235, 3/77, 7/94, 6/20), relative distance by layer and position: the median grows with depth from 1e-4 to about 5 %. In the first 4 sparse and the first 12 window
  layers no decoded position is off by more than 5 % between any two states. Single positions are off by up to 95 % from the middle layers on. In the last layers the three decode states are as far from each other
  (3.4 to 4.2 %) as from prefill's (3.8 to 4.7 %). Two prefills of the same prompt's last block with other chunks differ alike: single positions by up to 91 %. What both read from the snapshot is the same bits.
- **Without any prefill** the jumps stay. Slots 10, 15 and 3 against fp32, 900 steps, full logits:

| | KL mean | above 0.3 / 1 / 3 | top-1 |
|---|---|---|---|
| one user, behind the prefill | 0.199 | 62 / 28 / 16 | 93.7 % |
| one user, all tokens by decode from position 0 | 0.222 | 68 / 34 / 16 | 92.7 % |
| pass, behind the prefill | 0.204 | 69 / 31 / 16 | 93.9 % |
| pass, from position 0 | 0.211 | 66 / 30 / 15 | 93.2 % |
| variant A, no board | 0.196 | 62 / 25 / 14 | 94.0 % |

  No difference between these is outside its 95 % interval (+-0.05 to 0.08). 19 steps are above 1 in all five.

So the jumps are small rounding differences in the state that these texts magnify in the middle layers, not wrong rows and not a wrong step. Not covered: which positions the attention used at the 80 steps, and fp32 past 2048 on these texts.

### The pass on a long agent text of the model's own (own_swe32k, 3e0a69de436, `1226_172035_spec.log`)
PASS (`tests/test_spec_long.py`). 36,864 tokens in passes of 4 and 5 rows in turns; scored are the positions whose next token the model wrote. Run 1: from position 0. Run 2: 16,384 tokens by prefill in calls of 2048, as the
server gives them, passes from there on. One user: decode from position 0 (`1226_164659_own32k_decode.log`, build fd5149841c9), at the same positions. Bounds, set before the run: KL at most 0.020, top-1 at least
95.0, KL at most 0.0005 above one user's.

| Run, positions | n | pass: KL, top-1 | above 0.3 / 1 / 3 | one user: KL, top-1 | above 0.3 / 1 / 3 | pass less one user |
|---|---|---|---|---|---|---|
| **1, all** | 17,509 | **0.00829, 97.36** | 33 / 1 / 0 | 0.00818, 97.38 | 26 / 0 / 0 | **+0.00011 (+-0.00020)** |
| 2048-8192 | 274 | 0.00630, 97.45 | 1 / 0 / 0 | 0.00504, 98.18 | 0 / 0 / 0 | +0.00127 (+-0.00260) |
| 8192-16384 | 1,415 | 0.00622, 96.68 | 0 / 0 / 0 | 0.00635, 97.03 | 0 / 0 / 0 | -0.00013 (+-0.00057) |
| 16384-24576 | 6,777 | 0.00919, 97.08 | 12 / 1 / 0 | 0.00908, 97.03 | 10 / 0 / 0 | +0.00011 (+-0.00039) |
| 24576-30720 | 5,273 | 0.00927, 97.23 | 13 / 0 / 0 | 0.00931, 97.14 | 13 / 0 / 0 | -0.00005 (+-0.00027) |
| 30720-36863 | 3,770 | 0.00622, 98.28 | 7 / 0 / 0 | 0.00592, 98.41 | 3 / 0 / 0 | +0.00031 (+-0.00040) |
| **2, all** | 15,820 | **0.00846, 97.40** | 28 / 1 / 0 | 0.00840, 97.40 | 26 / 0 / 0 | **+0.00006 (+-0.00021)** |

- Largest single KL: pass 1.48 (position 22,680; one user 0.81) in run 1 and 1.18 (34,661; 0.93) in run 2; one user 0.93. Between the two programs: mean 0.0012, largest 0.46.
- The pass behind the prefill less the pass from 0, same positions: -0.00005 (+-0.00023). Against the one-user step behind the same prefill (1,122 positions from 16,384 on): 0.00000 (+-0.00027).
- One text. Below 8192 it has only 274 scored positions; that range rests on the four own_* texts. The drafter did not run here, so this says nothing about acceptance or speed.

### Bound for the window attention (on paper, nothing built)
Stamps, us after the item's input: one-user step layer 6 at position 1000 (`1226_014948_dec.log`), pass with 4 rows layer 40 (`1226_140943_spec.log`). No stamps with one row exist yet; up to 4 rows
each row has the same two K cores, so the K stages should be the same with one row. That is inferred, not measured.

| Step of a window item | One-user step | Pass, 4 rows | More | Depends on the rows? |
|---|---|---|---|---|
| until the gate is done | 21.3 | 22.6 | 1.3 | no |
| gate done to o there | 0 (o comes first) | 10.8 | **10.8** | 1-4 rows the same, 8 rows 25.6 |
| o_proj | 12.9 | 14.1 | 1.2 | no |
| o_proj done to the next input: sums, chips, norm, scalars, input | 17.5 | 27.4 | **9.9** | no: 23.4 with 8 rows; owners and users always work on all 8 rows |
| **item** | 51.7 | 74.9 | 23.2 | |

- **K cores: 10.8 us, 0.32 ms a pass.** The query reaches the K core 3.6 us later than in the one-user step, and the core needs 17 us to o (scores of 8 units and exchange 10.4, output 6.6) instead of 4.5. The gate
  is done at 22.6, so nothing earlier than that helps. One row could have all the K cores. **4 rows, the setting with 3 drafts, already use all 8 cores that hold window code**: more cores a row need the window code on
  the other 8 K cores, which have only the sparse code now. Four cores a row: about 9.5 us to o, o at about 25.7, a gain of about 7.7 us or 0.23 ms.
- **The way back: 9.9 us, and not only here.** Experts and sparse items end with the same steps. With one row the experts' item is 10.0 us longer than the one-user step's, the same size; that it is the same
  cost is inferred, not stamped. Over all 88 items it would be 0.87 ms.
  4 rows need part of it: if it grew evenly with the rows, working on 4 instead of 8 would save 5.6 us an item, 0.5 ms. That share is a guess.
- **Not explained: 19 us an item with 4 rows.** Layer 40 takes 75 us, the mean of the 30 is 94 and the median 105 at 2520 (one row: 76.7). 0.58 ms a pass. `parts` prints the stages of every window
  item for both programs, and of the way back in every window, sparse, experts and dense item (66ddeee7b09, queued).

Of the 0.76 ms of one row: K cores 0.32, way back 0.30, gate and o_proj 0.08, not explained 0.07. What each is worth in a round with 3 drafts past 2048 (12.99 ms, 204 tokens/s):

| | Saved, ms | tokens/s |
|---|---|---|
| Four K cores a row | 0.23 | 208 (+2 %) |
| Way back on 4 rows instead of 8 (guess) | 0.5 | 212 (+4 %) |
| The 19 us, if they can be had at all | at most 0.58 | at most 214 (+5 %) |

### Batches in parts: wrong until c237ce35c87
The rows of a batch choose up to 65 units of 8 groups each on a chip, and 72 fit. With more, the batch goes on in parts. After the first part one data movement processor of a core
could read the next part's groups to where the other one was still sending tiles from: each sends half of the tiles, and every tile has pieces from both. The result was wrong bits in
rows of that batch, no stop. Now nobody reads before all 24 cores have finished the part. Every build with HY41_SPEC before that commit has the defect, at any length.

| `tests/test_spec_far.py`, 64 positions a case, bits against single rows | Without the fix | With it |
|---|---|---|
| Real text, all batches in parts (HY41_SPEC_UNITS=40), 8192 and 32768 | 37 to 64 of 64 differ (132a1a9fca6, 1226_212013) | 0 of 64 (c237ce35c87, 1226_212021) |
| Page table that repeats 32 blocks, 12 lengths from 8192 to 1,048,064 | wrong from 32768 on (edb2bf33ef1, 1226_210837) | 0 of 64 in all 48 cases, 5674 of 22080 batches in parts (1226_212030) |

It was found by a repeated page table, not by the soak: no test said whether a batch had run in parts. test_spec_far and test_soak now fail if none did.

On real text about 1 batch in 80 runs in parts: 179 of 14,720 (4 rows, the five sparse layers from 25 on, four chips), over eight lengths from 8192 to 1,047,808; most at 65,536, 94 of 1840
(bf654be3850, 1226_212812).

### Paths that no test had taken before
Run on the boards one by one; "bits" are those of single rows, for 2, 3 and 4 rows, changing sizes, and a right row before three wrong drafts.

| Path | Result | Commit, log |
|---|---|---|
| Rows on both sides of 2048 in one batch: rows that attend to all groups beside rows that choose. 300 positions from 1792, and 400 tokens by rounds | 0 differ, in five passes over it (one alone, four behind the next line's case in the same process) | bf654be3850, 1226_230300, 1226_231535 |
| More equal scores at the cut than candidates are kept (128): a page table that repeats 16 blocks, 655,360 and 1,048,064 | 0 of 64 differ, 512 groups in every list | bf654be3850, 1226_231535 |
| The cut outside the first window of scores: window moved up, and moved down with all batches in parts | choice exact, see below; both give the same bits and lists | 6262b04e5a6, 1226_233850; 02b733dd71b, 1226_232025 |
| The slot's page table grows block by block under running rounds, 700 tokens | 0 differ | d9dc0f54148, 1226_213338 |
| To the last position of the page table (1,048,576), with the fix above in | 511 tokens as single rows, no word behind the table changed; without the rule the test sees it | bf654be3850, 1226_212815 |

- **The choice is exact.** In the last sparse layer (41) the host chose the 511 best from the scores that the device had computed, lower group first among equals: 0 of 256 lists of the pass and 0 of 32 of the
  one-user program are another set (8192 and 32,768, usual and moved window).
- **The order of the list goes into the bits.** Groups that are certainly chosen are listed before the candidates, so another window means another order and another order of the sums. In the first sparse
  layer, whose input is the same, usual and moved window list the same groups at all 64 positions of both lengths, in another order at 57 and 43 of them. From the second one on 1 to 3 groups of 512 differ
  on average, and all 64 logits have other bits. `against` in test_spec_far therefore fails for a run with another window, and is left like that. The one-user program has a third order.
- On this text no cut lay outside the usual window: 0 of 12,144 (8192 and 32,768; 6262b04e5a6, 1226_233848).
- **Open: position 8197, blocks HY41_SPEC=3.** fp32 gives its first token 0.9998, the one-user program 0.96, the pass with the moved window 0.99, with the usual window 0.13. No choice of experts or groups is a near-tie where
  the runs part. The boards' weight formats alone, on fp32 arithmetic, give 0.48. Errors of 1e-3 a layer in the new tokens on exact fp32 did not tip it in 12 runs (lowest p 0.995), but they were about half the programs' difference.
- **Rule for 8197, written down on 2026-12-27 before the run it judges had a result** (nobody had seen a number of it; it was still in its trial over 3 layers). The run: errors of 1e-3, 2e-3 and 4e-3 a layer in the new
  tokens, 16 runs each, on the arithmetic of the boards' weight formats. Judged is the largest level whose latents differ no more than the usual pass's do from the one-user program's (median, window layers 2 to 20).
  A change is the difference between two runs in the log odds of fp32's first choice. 8197 was not chosen beforehand, it is the most extreme position looked at, so the change to be explained is the largest one:
  - the largest change over the positions where fp32 is sure (over 0.9: 46 of the 64) reaches 5.0 in at least 5 % of the 120 pairs of runs: chance of this size is enough, 8197 blocks no longer;
  - below 5 %: it stays blocked, and the cause is looked for in the pass (one row a pass against four, and each row at every place of the batch).
  - The share for 8197 alone (its own change between the programs, 4.98) is printed beside it, whatever it is, and at which positions the largest changes are.
  - Between the programs themselves the largest changes at the other 45 sure positions are 0.86 (usual pass and one user), 1.07 (moved, one user) and 1.06 (usual, moved).
  - Apart from this the sign test on read text (`tests/spec_sure.py`, rule 3) has to pass on the boards.
- **Result: blocked.** 0 % of the 120 pairs at the judged level (2e-3; largest change 4.61), 0 % at 1e-3 and 4e-3 as well. Neighbours in the batch are not the cause: the same bits with 1 row, 4 rows, 2 then 4, and wrong drafts
  behind the row (1226_233848_spec, 1226_233850_spec). At 8197 the programs part in one jump between the latents of layers 14 and 15 (usual against moved window 6e-3, then 7e-2); the usual pass is the one near the formats' run there.
- **What counts as the cause found, written down on 2026-12-27 before the first of these results was read; all three:**
  1. The experts of layer 14 (and 15 if needed) at 8197, read back from the boards in the one-user program, the usual and the moved pass, differ exactly where the latents part, and what differs is an expert at the cut.
  2. The gap at that cut in the program's own scores is no larger than the measured difference of the scores between the programs in this layer at this position (not the median over the 64). Then either choice is within the
     arithmetic's error and neither program has a fault there. If the gap is larger, one program's routing has a fault: which one is to be said.
  3. In the formats' arithmetic, exchanging that one expert by hand moves p("ens") by at least 5.0 in log odds, or from above 0.5 to below, in the same direction.
  - **Condition 3 tightened on 2026-12-27, about 05:50Z, with six results known, before any read-back:** "or from above 0.5 to below" is withdrawn. What counts is a change of at least 5.0 in log odds by the exchange or exchanges
    read from the boards, together if there are several. Known then, single exchanges of layer 14's experts at 8197 on the formats' arithmetic (base log odds -0.21, p 0.45): 176 for 41 +0.14, 176 for 33 -0.66, 111 for 41 -0.93,
    111 for 33 +1.49, 111 for 188 -1.74, 497 for 41 -0.98.
  - Beside this table: the base itself moves by 1.2 in log odds between three CPU runs of the same arithmetic (p 0.48, 0.74, 0.45), so changes below about that size say nothing. The runs differed in what was computed beside the
    text, perhaps in threads. Over 8,256 tokens and layers 0 and 1: the same thread count twice gives the same bits; 5 threads or 1 against 6 give other bits at 6,900 positions behind layer 1 (median 4.5e-8, largest 3.2e-7), seven
    short texts beside at 4 positions (largest 7e-9). So the order of sums does change the bits; that these differences grow into the 1.2 over 42 layers is inferred, it was not followed layer by layer.
  - **Bound:** without the cause by 14:00Z on 2026-12-27, HY41_SPEC=3 does not ship in this run.
  - **Read back on 2026-12-27.** The build in which the jump was found (6262b04e5a6 on bf654be3850) gives it again, the same three values: log odds -1.90 with the usual pass, 3.08 with one user, 4.23 with the moved pass.
    With 9c9cdc187cb and the plain formats: p 0.812 (1.46), 0.928 (2.56), 0.791 (1.33). With the fitted experts, which ship: 0.509 (0.03), 0.461 (-0.16), 0.555 (0.22). There the token is even in all three programs;
    that unblocks nothing.
  - Condition 1 holds on the old build: in layer 14 the usual pass takes expert 176 where the other two take 41, in layer 15 all take the same. The programs' choices differ before that too: experts in layers 1 (434, 487), 2 (340, 16)
    and 8 (191, 145), groups from layer 1 on.
  - **Condition 2 as worded is not met for the usual pass.** The gap at its cut is 2.02e-3 (176 to 41: 2.45e-3); its scores differ from the one-user program's by at most 1.91e-3 and from the moved pass's by at most 2.28e-3.
    In the one-user program the gap is 1.8e-4, in the moved pass 4.4e-4.
  - **What is asked instead, written down on 2026-12-27, about 07:42Z, before the router's inputs were read back: does any program have a fault there?** Condition 2 was meant to ask that. At 8197, for layers 1, 2, 8 and 14
    (all up to 14 in which the experts differ), for each of the three programs: its 512 scores agree with those computed on the host from its own router's input within 4e-4 at every expert (largest error of the router in the item
    tests against fp32: 3.9e-4, 16 users, 1227_051432), and its 16 are the best of the host's scores, except where the host's gap is below twice the largest error seen in that layer. One miss is a fault in that program.
    The groups of layer 1 likewise, from the program's own index query, head weights and keys, with the limits of `tests/test_v_sel.py`: scores within 0.05 x max(1, 4 x largest head weight), and the 511 groups are the best of the
    host's scores except within 2.5 x the largest error of the cut. If the query or the scores cannot be had from the boards, this part is not met, and what is missing is said here.
  - Condition 3 stays: at least 5.0 between the usual pass and one user, with all exchanges read from the boards together.
  - **Condition 3: does not hold** (07:56Z). The formats' arithmetic on the CPU, over the 1M text up to 8197, with the experts and groups of all layers at 8197 as read from the boards (old build). Log odds of the text's token:

    | choices at 8197 | log odds | p |
    |---|---:|---:|
    | its own | -0.21 | 0.447 |
    | usual pass | -2.10 | 0.109 |
    | one user | 1.39 | 0.800 |
    | moved pass | 1.85 | 0.864 |
    | one user, but layer 14's expert as in the usual pass (176 for 41) | 1.41 | 0.804 |
    | usual pass, but layer 14's expert as with one user | -1.98 | 0.121 |
    | experts of the usual pass, groups of one user | -2.25 | 0.095 |
    | experts of one user, groups of the usual pass | 1.55 | 0.825 |
    | usual pass up to layer 14, one user behind it | 1.44 | 0.808 |
    | usual pass up to layer 25, one user behind it | -1.34 | 0.208 |

    One user to usual pass: -3.49 by the choices, -4.98 on the boards; moved to usual: -3.95 and -6.13. So the choices have the right direction and about two thirds of the size, and 5.0 was asked. What the rest is, was not found.
    The table also says that the jump does not come from layer 14, where the latents part first: that expert moves the token by 0.02 and 0.12. It comes from experts chosen in layers 15 to 25, and the groups hardly count.
    One run each; the base of this arithmetic moves by about 1.2 between runs.
  - **The routers have no fault there** (08:06Z, 1227_073812_spec, old build; `work/spec/judge_8197.py`). Scores computed on the host from what each program's router had, fp64, gate weights bf16 as the boards hold them (the checkpoint's
    own values). Layers 1, 2, 8 and 14, usual pass, moved pass and one user: largest error of a score 2.2e-4 (limit 4e-4). The 16 chosen are the best of the host's scores in 11 of the 12 cases; in the twelfth (moved pass, layer 8,
    145 for 191) the host's gap is 3.8e-5, below twice the error of 1.8e-4. So the programs choose differently because their inputs differ, and every one chooses rightly by its own.
    For information, the layers which were not judged: among all 41 the largest error is 5.5e-4 (one user, layer 37), and 4e-4 is exceeded in 8 of the 123 cases, in none of them with another choice than the host's.
  - **The exchange was not complete, one last test, written down before it runs (08:00Z).** Only 8197's own choices were exchanged. Each program has also computed the rows 8192 to 8196 itself, with its own experts and groups, and
    their latents and keys go into 8197. So: the choices of all layers at 8192 to 8197 are read from the boards (old build, usual pass and one-user program), and all of them are exchanged together in the formats' arithmetic, usual
    pass and one user side by side in one run. Four such runs, with 3, 4, 5 and 6 threads. The bar stays 5.0: the mean over the four runs of the change in log odds at 8197, one user minus usual pass, has to reach it (the mean,
    because one run moves by about 1.2).
    - If this and the question about the routers and the groups of layer 1 (above) are both met, 8197 blocks no longer, and the sign test on read text with the fitted experts and the current build decides.
    - If one is not met, the drafter is off in this run. That is final, there is no further test. End 14:00Z as before.
  - **The groups of layer 1: met** (09:01Z, 1227_075904_spec, old build). Scores of all 2,049 groups computed on the host from each program's own index query, head weights and keys: largest error 4.0e-3 (limit 7.7e-2). Every program took
    exactly the 511 best of its own scores. Against the host's scores 4 groups are different in the usual pass, 4 with one user, none in the moved pass, all within 1.2e-3 of the cut (allowed 2.5 x the largest error, 8.8e-3).
  - **The last test: not met** (09:08Z; `work/spec/swap_rows.py`, choices from 1227_075859_spec, which gave -1.90 and 3.08 again). At 8192 to 8197 the programs differ in 21, 20, 14, 45, 3 and 45 experts and 22, 41, 21, 101, 20 and 98
    groups, all layers together. All exchanged: usual pass -2.16, one user 2.21, **change 4.37 of the 5.0 asked** (3.49 with 8197's alone; 4.98 on the boards).
    The runs with 3 and 4 threads gave the same bits, those with 5 and 6 as well, and the two results differ by less than 1e-3 in log odds: the mean averages nothing. The 1.2 by which one run was seen to move came from runs that differed in what was computed beside the text as well. So
    0.63 below the bar is less than that scatter: the test does not show that the choices explain the difference, nor that they do not. The rule was fixed before, there is no further test: **HY41_SPEC=3 is off in this run.**
  - If 1, the question in place of 2, and 3 all hold, 8197 blocks no longer, and the sign tests on model-written and on read text (`tests/spec_sure.py`) decide, with the fitted experts and the build that ships, about HY41_SPEC=3. If not, it stays blocked.
- **A fixed order would not make drafts-on and drafts-off the same tokens:** below 2048 both programs list all groups in ascending order and still differ (922 of 926 greedy tokens equal, table above).
- An earlier run seemed to stop in the case at 2048 (1226_212811). It did not: prefill kernels were compiled until 22:57:31, and the job's limit of 500 s ended it at 22:58:02, before that case could print.

**Limits.** HY41_SPEC takes 0 to 3 and HY41_SPEC_USERS 1 or 2, else the backend refuses to start: with 4 drafts the fifth row starts a second batch, which only `tests/test_dfly.py` has run.
The tags of the batches, 4 x number + part, pass 2^32 after 63 million rounds, about 230 h of rounds at 13.2 ms without another program in between (loading one starts them again).
The comparisons are written for the wrap; that was read, not run.

## Two users in turns (tt/spec/turns.py): right and 26 % faster on the boards; soak and server still to come

`HY41_SPEC_USERS=2` (default 1: as before) serves two running users by whole rounds in turns; no kernel differs. The loop can do three, the backend does not allow it: no gain. Reason: the 16-user program gives two users about 82 tokens/s each,
a round of one user 2.65 to 3.19 tokens in 12.96 ms.

- **A round can start from the host.** From one round to the next only the hub's header carries over, and all of it is in the published line. So the next round of a slot starts with its
  anchor and its drafts as rows (`Verify.block(.., flow=True)`), whatever rounds of other slots ran in between. It is submitted once the slot's last line has been read, or right behind that round.
- **Order.** A step of the plugin takes one token of every row, so the next round goes to the slot with the fewest tokens in hand; two rounds under way at most.
- **Per slot:** position, anchor, limit (pages), the rule about raw keys, the end of the page table. The mailbox holds one limit: a slot's new one goes there at once only if the
  device's header is that slot's, else with its next rows.
- **A single row at the end of the page table** replaces the header. Another slot whose round is under way then starts from the host's rows as well. The stand-in found this in 1 of
  60 runs with three slots; it cannot happen with two.
- **Ordinary steps instead:** more running users than the switch says, a step sampled on the host, and any step while a slot's prompt has been read only in part (few steps between two calls).
- **Expected** before it was built (calculation, equal acceptance): 105 to 122 tokens/s each for two users, 68 to 82 for three.

**Measured** (45c2d316280, `1226_204031_spec.log`, `tests/test_spec_duo.py`: real text at 4K, 400 tokens a user at 0.9, no server):

| | Tokens/s each, mean (runs) | Tokens a round | ms a round |
|---|---|---|---|
| 2 users, rounds in turns | 110.3 (104.2 to 117.1) | 2.93 | 13.22 |
| 2 users, 16-user program | 87.7 (87.6 to 87.7) | | |
| 1 user, switch at 1 | 221.4 (204.0 to 240.4) | 2.94 | 13.21 |
| 1 user, switch at 2 | 221.4 (203.8 to 240.5) | 2.94 | 13.21 |

All tokens of both slots are those of single rows run alone, in 16 cases (4 pairs, both at 0.9 and greedy beside 0.9, whole and cut three times with the rows swapped). Three users get 79.6
each from the 16-user program (`1226_202511_spec.log`), more than the 75 that turns would give.

| Check, no boards | Result |
|---|---|
| `tests/test_spec_turns.py`: pool, rings, raw keys, mailbox and header as the boards keep them; changing sets of 1 to 4 rows in changing order, new and ended requests, prompts in parts, early and late pages, snapshots, late reads, texts to the table's end | 1, 2 and 3 in turns: 200 runs each, 0 with mistakes; every planted fault seen (6 with two slots, 7 with three); steps from one thread and results read by another: 12 runs each with two and three slots, 0 mistakes |
| `tests/test_spec_feed.py`: the real lookup loop, reload before, while and after the line of the round before | 6000 rounds with 2 and with 3 texts, 0 with wrong rows; both planted faults seen |

Bar on the boards, fixed before the first run: two users on real text at 4K at 0.9 get at least 95 tokens/s each and at least 15 % more than from the 16-user program, no wrong token
(`tests/test_spec_duo.py`, `tests/test_soak.py` with the switch), one user within 1 % of before.

## Hours left (agent time)
| Item | h |
|---|---|
| Steps on the pass: check of the split window attention, histograms on two RISCs | 0.7 |
| Drafter: kernels (the pass's sources built a second time), weights, test against `ref/dfly.py` | 2.5-3 |
| Accept and next pass on the device, confidence head, one trace for both programs | 1.5 |
| Lists and last hidden state left by the pass | 0.5 |
| Buffer and loop in the backend, stand-in with the same loop, joining and leaving, served checks | 2-2.5 |
| **Sum** | **7-8.5** |

Spent before this: 1.6 h (bound), about 3 h (pass), about 2 h (reference, acceptance, design). Order: drafter against the reference, loop, serving; off by default until the
API tests and the same-text check pass. It speeds up one user only: at 16 users the experts are most of the step and grow with every row.

**Estimated and actual, whole feature** (agent time as far as it was noted; the rest is time on the clock, most of it in the board queue; per item in HOURS.md)

| Item | Estimated, h | Actual, h |
|---|---:|---|
| Bound: is it worth it | 1.5 | 1.6 |
| Verify pass, up to 8 rows | 5 | 1.2, and 2.1 waiting for the boards |
| Sparse layers with 4 rows in one job, first checks back | 2 | 1.5, and 2.5 waiting |
| Drafter's reference, acceptance, design | 2 | 2 |
| Drafter's kernels, loop, engram rows, backend | 7-8.5 | 2.8 with the queue |
| Two users in turns | 1.0 | 0.65 on the clock |
| Is the pass good enough: partings, large steps, long text | - | not timed; 15:14-18:05Z on the clock |
| Batches in parts, end of the table, clock of slow rounds (defects and an instrument) | - | 0.45, 0.3; the clock not timed |
| Position 8197: rules, noise runs, read-backs, exchanges | - | not timed; on the clock from the evening of the 26th to 09:10Z on the 27th |

## Uncertain
- **own_quantum from 2048 on:** the pass's KL is 0.00116 higher than the one-user program's (+-0.00061; 0.01952 against 0.01836, 2,048 positions). **Cause not found.** The four texts together are inside the bounds
  (KL 0.0169, top-1 95.69). What is known (3e0a69de436, `1226_172255_spec.log`):
  - Not the choice of groups, as far as it was looked at (layer 41, every 20th position, 103 positions; reference: fp32 arithmetic with the devices' weight formats): of its 511 groups the pass misses 4.01, the one-user step
    4.62 (difference -0.61 +-0.33). Whether the pass misses more groups at a position has nothing to do with its KL there (correlation -0.04). The other 11 sparse layers were not compared.
  - It sits in few positions: the median difference is 0, the pass is worse at 53.8 %, and 50 of the 2,048 positions make 76 % of the sum. They are positions where both programs are far from fp32.
  - It does not come back on own_swe32k: +0.00011 over 17,509 positions, and no stretch of 2,048 scored positions there exceeds +0.00072.
  - The run ended with exit code 1 after these results: the stored stages of its second text, mixed4k, never covered layer 41, so that control did not run. The reference now comes from that layer's stored fp32 input
    (`ref/group_reference.py`; it gives the layer's stored output to 5e-7 at all positions but 3743, where two groups tie at the cut), and a text without one stops the test before the boards open (66ddeee7b09, queued).
- **32K and up**: acceptance is measured on one text (long32k, 954 anchors). The drafter sees 2048 positions, chosen by the target, at any length. The time of a pass there is to be measured from a current commit.
- **Texts**: four, all long science answers with thinking. The six short texts range from 2.2 (prose) to 4.1 (tool call) tokens per pass.
