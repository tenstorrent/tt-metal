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
