# dtypes: lower weight dtypes only where our own fp32 measurements show no loss (agent "dtypes")

Goal (user): lower dtypes in the order of least accuracy risk, enough to fit 1M context for one user. Order: (1) PLE
n-gram table bf16 -> bfp8 (frees ~5 GB per chip), (2) gated-residual (GR) weights bf16 -> bfp8, (3) routed experts
bfp4 (study only). The KV cache is the kv8 agent's. Other ports' dtype choices are hints, not evidence: every
decision here rests on our own measurements against the fp32 CPU reference.

## Method (stated 2026-12-07 12:30Z, before any result of this study)

CPU emulation (tools/precision_study.py: the fp32 reference with block-float-emulated weights, activations fp32),
teacher-forced. One run computes every variant layer-major on the same tokens, so the comparison is paired:
- base: v1 = dense bf8, experts bf8, GR bf16, router / norms bf16, LM head bf8, PLE table bf16 (`dense8_exp8_gr16`);
- item 1: v1 + PLE table bf8 (`v1_ple_tab8`; 16 consecutive values of a 128-wide row share an exponent, 7-bit
  mantissa + sign, as tools/blockfloat.py; the device layout below keeps exactly this grouping);
- item 2: v1 + GR bf8 (`dense8_exp8_gr8`), and both (`v1_ple_tab8_gr8`).
Texts (all of A's accuracy texts except `long`, whose 300 response tokens are hand-written; ~14K scored positions,
vs A's 3 x 496): reasoning (2634 scored), code (3389), agentic (925: system / user / assistant; tool output not
scored), golden (user-pasted code review, positions 16..4095, scored against an fp32 stream of the same run), long2
and long3 (32K-token prompts; 255 sampled prompt positions 2K..32K + 1300 model-written response positions each).
Per position: KL(fp32 || variant) and top-1 agreement with fp32. Statistic: paired difference variant - v1 of KL mean,
KL p95 and top-1, with 95% block-bootstrap intervals (blocks of 32 consecutive scored positions resampled within each
text, 2000 resamples; positions are correlated through route-flip cascades, so an iid bootstrap would be too narrow;
block 128 reported as a check). Pools: ALL scored positions, and ALL model-written (assistant) positions.
Tool: tools/paired_study.py.

Decision rule (an equivalence test: "no difference beyond noise" must be shown, not assumed from a wide interval).
ACCEPT a variant iff, for both pools (ALL, ALL model-written):
  (a) KL mean: upper 95% bound of the difference <= max(0.005, 10% of v1's KL mean in that pool);
  (b) KL p95: upper 95% bound of the difference <= 10% of v1's KL p95 in that pool;
  (c) top-1: lower 95% bound of the difference >= -0.5 pt;
and (d) no single text has an interval entirely on the harmful side (KL mean difference > 0, or top-1 difference < 0).
If (a)-(c) fail only because an interval is wide while the point estimate shows no harm: inconclusive, add text;
otherwise REJECT. Then the device gates (tools/accuracy_gate.py rows, traced tie gates) must pass unchanged.

Scale of the noise, for reading the intervals (smoke test of the tool on A's two v1 emulations, before / after the GDN
in_proj bf8 fix, reasoning + agentic): ALL pool KL mean difference +0.004 [-0.006, +0.016], top-1 -1.15 [-1.89,
-0.48] pt (agentic alone -3.8 [-6.4, -1.5] pt: route-flip cascades on the system prompt); model-written pool KL
-0.0001 [-0.0009, +0.0005], top-1 -0.21 [-0.69, +0.23] pt.

## Results, short texts (2026-12-07 13:05Z; p05t01, 8 threads, 4 variants per run: 12-15 min per text)

v1 of this run vs A's stored v1b emulation: not bitwise equal (max |logit diff| 1.7 on reasoning: thread count
changes the fp32 summation order, which flips near-tie routes). So every comparison here is within one run (paired);
the long texts recompute v1's 32K prompt state in the same run as the variant.

Paired differences (variant - v1), 95% block-bootstrap interval (block 32, 1000 resamples); pools over reasoning, code,
agentic, golden (ALL n 11028; model-written n 6160):

| variant | pool | KL mean v1 -> var, d [95%] | KL p95 d [95%] | top-1 v1 -> var, d [95%] |
|---|---|---|---|---|
| PLE table bf8 | ALL | 0.1174 -> 0.1162, -0.0011 [-0.0126, +0.0105] | +0.004 [-0.041, +0.048] (v1 0.431) | 92.87 -> 93.42, +0.54 [+0.09, +1.03] |
| PLE table bf8 | model-written | 0.0095 -> 0.0100, +0.0006 [-0.0002, +0.0014] | -0.000 [-0.004, +0.003] (v1 0.038) | 97.87 -> 97.95, +0.08 [-0.23, +0.39] |
| GR bf8 | ALL | 0.1174 -> 0.1301, +0.0127 [-0.0006, +0.0246] | +0.036 [-0.006, +0.094] | 92.87 -> 92.83, -0.05 [-0.52, +0.42] |
| GR bf8 | model-written | 0.0095 -> 0.0108, +0.0013 [+0.0006, +0.0021] | +0.005 [+0.001, +0.010] | 97.87 -> 97.73, -0.15 [-0.51, +0.23] |
| PLE bf8 + GR bf8 | ALL | 0.1174 -> 0.1338, +0.0165 [+0.0004, +0.0330] | +0.017 [-0.017, +0.080] | 92.87 -> 93.18, +0.31 [-0.16, +0.74] |
| PLE bf8 + GR bf8 | model-written | 0.0095 -> 0.0106, +0.0012 [+0.0002, +0.0023] | +0.004 [-0.001, +0.009] | 97.87 -> 97.92, +0.05 [-0.28, +0.39] |

Per text, PLE table bf8 (KL d; top-1 d): reasoning -0.0004 [-0.0050, +0.0032]; -0.11 [-0.76, +0.57] pt. code +0.0013
[-0.0002, +0.0027]; +0.18 [-0.18, +0.50]. agentic -0.0346 [-0.0764, -0.0034]; +4.11 [+1.29, +7.46] (system-prompt
cascades: every variant gains 3-4 pt there, i.e. v1's own draw is unlucky on that text). golden +0.0040 [-0.0252,
+0.0374]; +0.47 [-0.54, +1.42] (A's n=496 golden: -1.8 pt; at n=4080 the sign reverses: A's result was noise).
GR bf8 per text: golden KL +0.0313 [-0.0002, +0.0613], p95 +0.261 [+0.071, +0.544]; reasoning +0.0046 [-0.0035,
+0.0127], top-1 -0.61 [-1.32, +0.08].

Against the rule:
- PLE table bf8: (a) pass in both pools (ALL upper +0.0105 <= 0.0117; model-written +0.0014 <= 0.005); (c) pass
  (lower -0.23 / +0.09 pt); (d) pass (no text harmful; agentic significant the other way); (b) model-written pass
  (+0.003 <= 0.0038), ALL: upper +0.048 vs 0.043 with point +0.004 = wide interval, no harm shown: inconclusive on the
  short texts alone -> decided with long2 / long3 added (below).
- GR bf8: (a) fails (ALL upper +0.0246 > 0.0117 with point +0.0127; model-written KL higher by +14%, interval
  excludes 0); (b) fails (model-written p95 upper +0.010 > 0.0038). REJECTED (GR stays bf16). Same for PLE + GR.

Long texts: the long2 / long3 run on p05t01 was lost when that host went unreachable (~13:40Z, during long2's 32K
prompt); restarted on p05t05 at 14:05Z (long2 and long3 in parallel, 7 threads each, v1 and v1 + PLE table bf8 per
run; ~1-1.5 h).

## Item 1 device format (built, not yet run on device)

tools/ple_bfp8.py: per row 128 code bytes (sign << 7 | |q|) in one 128-byte DRAM page + 8 block exponents, packed 8
rows per 64-byte page (DRAM pages are 64-byte aligned, so a 136-byte row page would be padded to 192). 136 bytes per
row vs 256: 5.44 instead of 10.24 GB per chip, frees 4.80 GB per chip (not 5.12: the exponents). Values are exactly the
study's emulation (blockfloat.quantize_rows16(row, 7)): checked bitwise on 200K random table rows; decode to bf16 is
exact (|q| < 2^7, every block exponent of the table is 123..127, so no subnormals). Encoding from the checkpoint:
147 s per head slot (4 slots, 8 threads, disk-bound) on p06t04, so the table can be built in host RAM at load
(5.4 GB per slot transient) with no disk copy; an optional cache (21.8 GB, dir ple_cache_bfp8r1, a new name) skips it.
Decode kernel (kernels/stages/ple.hpp, C::BFP8): 4 code pages + 4 exponent pages per user, decoded on the "pl" data
movers to the same 4 x 256 B bf16 rows as before. Prefill (tt/prefill.py ple_rows_bfp8): the rows' code and exponent
pages are gathered on device (ttnn.embedding, row-major: raw bits), decoded on the host, uploaded as the host-table
path does. Switch: QWEN4_PLE_FMT=bfp8 (default bf16).

1M with bf16 KV: A's measured B=1 pool ~653K tokens at 10.88 KB / token / chip; + 4.80 GB / 10.88 KB = +441K ->
~1.09M tokens, ~48K (0.5 GB) above 1,048,576 before any other DRAM change since A's measurement (bucket stacks etc.):
fits, with a thin margin; the served pool must be re-measured (tools/dram_measure.py) with the bfp8 table.

## Item 1 device checks (p06t04, devjob)

- dt_ple_ab (14:50Z): test_mk_ple B 1 / 8: bf16 ALL PASS; QWEN4_PLE_FMT=bfp8 ALL PASS with the device's all-gathered
  embedding bitwise equal to the study's emulation (blockfloat.quantize_rows16) at every step, chip and user (out pcc
  0.99994 vs the bf16-table golden). Table upload from ple_cache_bfp8r1: 13 s. (Its test_decode_stack part was run
  without --tiny and hit a static-CB clash at the base too: an invocation error, not this change.)
- dt_ple_ab2 (15:38Z): bf16 default unchanged: test_generator_accuracy B 1 (served prefill + traced decode) code
  (3289 positions) and agentic (570): logits bitwise equal between the base (19dab245412) and this change.
- dt_ple_time (15:48Z): traced decode step, 40 layers + head, ctx 4096 (--tiny --fill, distinct tokens at B > 1),
  A/B interleaved:

  | B | bf16 us/step | bfp8 us/step | change |
  |---|---|---|---|
  | 1 | 6043 / 6043 (two runs) | 6057 / 6057 | +14 us (+0.23%), reproducible |
  | 8 | 12336 | 12283 | -53 us (noise) |
  | 16 | 16881 | 16850 | -31 us (noise) |

  B 1: +14 us = the 4 rows' bf16 decode on the one data mover serving the single user (the PLE stage is on the step's
  critical path at B 1); at B >= 8 it is hidden in the run-to-run noise.

## Item 1 verdict

Long texts on CPU (p05t05, paired, same run): long2 (n 1555) KL -0.0036 [-0.0142, +0.0045], p95 -0.043 [-0.209,
+0.119], top-1 +0.06 [-0.89, +1.08] pt; model-written (n 1300) KL -0.0001 [-0.0008, +0.0006], top-1 +0.00 [-0.85,
+0.84]. long3 and the short-text rerun were lost when p05t05 stopped accepting SSH (~15:40Z); the CPU short-text
logits went down with p05t01. CPU study jobs on shared hosts were stopped (they may have caused both outages: ~35 GB
RSS, 8 threads).

Device A/B (replaces the CPU rerun; dt_ple_acc / dt_ple_acc2, 16:19-16:45Z): served generator path, B 1,
teacher-forced, every logit, QWEN4_PLE_FMT=bf16 (c6a9408ab4d) vs bfp8 (165b9d703ed; the two differ only in the bfp8
path), cases reasoning, code, agentic (from the first assistant token), long, long2, long3, both against the fp32
reference (/home/ubuntu/bringup/ref/accuracy_tt/dtypes_12071619). Paired bfp8 - bf16, block 32, 1000 resamples:

| pool | n | KL mean bf16 -> bfp8, d [95%] | KL p95 d [95%] (bound) | top-1 bf16 -> bfp8, d [95%] |
|---|---|---|---|---|
| ALL | 9083 | 0.00978 -> 0.00992, +0.00014 [-0.00066, +0.00089] | +0.00064 [-0.00250, +0.00387] (0.00402) | 97.42 -> 97.25, -0.18 [-0.47, +0.10] |
| model-written | 9060 | +0.00014 [-0.00066, +0.00089] | +0.00107 [-0.00240, +0.00402] (0.00397) | -0.18 [-0.48, +0.10] |
| reasoning | 2324 | +0.00086 [-0.00020, +0.00240] | -0.0005 [-0.0040, +0.0062] | -0.69 [-1.33, -0.09] |
| code | 3289 | -0.00012 [-0.00188, +0.00190] | +0.0026 [-0.0045, +0.0125] | +0.09 [-0.24, +0.43] |
| agentic | 570 | -0.00113 [-0.00260, +0.00051] | -0.0037 [-0.0233, +0.0173] | -0.53 [-1.40, +0.53] |
| long | 300 | -0.00269 [-0.00440, -0.00091] | -0.0123 [-0.0212, +0.0016] | -1.00 [-2.33, +0.31] |
| long2 | 1300 | -0.00009 [-0.00078, +0.00061] | -0.0036 [-0.0080, +0.0023] | +0.46 [-0.39, +1.37] |
| long3 | 1300 | +0.00091 [+0.00002, +0.00181] | +0.0021 [-0.0047, +0.0082] | -0.23 [-0.99, +0.47] |

By position bucket the 32K-65K bucket (n 2897) is +0.0001 [-0.0005, +0.0006] KL, top-1 +0.00 [-0.52, +0.49] pt.
Block 128 check: reasoning top-1 [-1.33, +0.00], long3 KL [-0.0001, +0.0020] (both touch 0).
tools/accuracy_gate.py (unchanged bounds, vs v1b): every row of the bfp8 run is ok, the same rows as the bf16 run; the
only DEFECT in both is the known `long` alone row (n 299; the pooled long + long2 + long3 row is ok).

Against the rule: (a) passes (KL upper +0.0009 <= 0.005); (c) passes (-0.47 / -0.48 >= -0.5); (b) ALL passes
(0.00387 <= 0.00402), model-written FAILS by 0.00005 (0.00402 > 0.00397); (d) FAILS on two texts: reasoning top-1
-0.69 [-1.33, -0.09] pt and long3 KL +0.0009 [+0.00002, +0.0018] (both marginal; at block 128 both touch 0; 12
per-text intervals were tested with no multiplicity correction, so one or two excluding 0 by chance is likely, but
the rule as stated does not allow for that and is not loosened here). The CPU emulation (weights only) passed every
criterion it could be scored on, ALL-pool p95 being inconclusive.

Verdict by the rule: NOT ACCEPTED (marginal). The measured cost, if bfp8 is taken anyway for 1M (a decision for the
lead / user as an accuracy-for-memory trade, accuracy skill "Changes"): top-1 -0.18 pt [-0.47, +0.10] and KL +1.4%
[-7%, +9%] on the served path at B 1; all accuracy-gate rows within bounds; decode step +14 us at B 1, none at B 8 / 16;
frees 4.80 GB per chip.

Decision (lead, 2026-12-07 17:00Z): no default flip. QWEN4_PLE_FMT stays bf16; bfp8 is opt-in, used only where 1M
context cannot fit otherwise, as a recorded accuracy-for-memory trade (the numbers above; REPORT.md Choices / Known
limits). Whether that trade is acceptable for the 1M setup (and a possible single 8-seat 1M setup that would run the
evals on bfp8 too) is with the user.
