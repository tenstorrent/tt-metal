# Prefill stage 1: baseline (pplx-embed-v2-context-0.6b, ISL 512, one Blackhole P150a)

Model code unchanged (af58640975), default `PrecisionConfig()`. Targets and hardware identity:
[../target_contract.json](../target_contract.json).

## Harness (frozen)

`tests/perf/bench_prefill.py` builds the text-only model once on one open device, then per shape
and path: one eager forward, trace capture of `PplxContextualModelTT.forward` (as in `perf.py`),
replay-equals-eager check (bit exact), 5 warmup replays, 20 timed blocking replays. Inputs come from
`tests/perf/prefill_common.py`: real text (model card + `tech_reports/*.md`), query prefix token,
`full` = 512 valid tokens per row, `padded` = fixed seeded lengths in [64, 512] right-padded to 512.

    python models/demos/pplx_embed_v2_context/tests/perf/bench_prefill.py --config default --n 20 --warmup 5 --out <json>

Compare numbers only from this exact command: a single-shape process measured B32 full at
988.7 ms against 991.2 ms in the six-shape process (0.25%, larger than the run-to-run noise below).

## Baseline (two runs of the unchanged tree, N = 20 each)

| shape | run A median ms | A min-max (spread) | run B median ms | B min-max (spread) | A vs B | tok/s |
|---|---:|---|---:|---|---:|---:|
| b8 full | 211.71 | 211.45-211.96 (0.24%) | 211.74 | 211.61-211.95 (0.16%) | 0.013% | 19347 |
| b8 padded | 214.49 | 214.32-214.69 (0.17%) | 214.47 | 214.25-214.59 (0.16%) | 0.010% | 19097 |
| b16 full | 416.71 | 416.50-417.08 (0.14%) | 416.83 | 416.45-417.11 (0.16%) | 0.027% | 19659 |
| b16 padded | 422.15 | 421.91-422.51 (0.14%) | 422.13 | 421.66-422.42 (0.18%) | 0.005% | 19406 |
| b32 full | 991.24 | 990.15-991.89 (0.18%) | 991.17 | 990.17-991.66 (0.15%) | 0.007% | 16529 |
| b32 padded | 1002.17 | 1001.54-1002.82 (0.13%) | 1002.31 | 1001.31-1003.04 (0.17%) | 0.015% | 16349 |

Noise: within a run max-min <= 0.24% of the median; run to run medians agree within 0.03%.
A kept change must move the median by more than 0.5% (twice the worst within-run spread).
Sensitivity: full vs padded at B8 differ by 1.3% with disjoint min-max ranges, and B8/B16/B32 scale
211.7 / 416.7 / 991.2 ms, so the harness separates shapes and paths far beyond its noise.

Regime: B32 full, 300 back-to-back replays (15 windows of 20): median 988.56 ms, first window
988.51, last 988.50; burst in the same process 988.69. No sustained drop; headline = burst.

## Accuracy gate (frozen)

    python models/demos/pplx_embed_v2_context/tests/perf/gate_prefill.py --config default --out <json>

Per row cosine vs HF fp32 (`PplxContextualModel._pool`, query task, same input ids and mask) of the
projected float vectors and of the int8 vectors; PASS iff min over rows >= 0.99 for both, for each
shape and path. Proof it bites: default PASS 6/6, planted `weight_dtype=bfloat4_b` +
`matmul_fidelity=LoFi` (throwaway, not committed) FAIL 6/6 (min cosine 0.932 to 0.947), default
again PASS 6/6.

| shape | min cos float | min cos int8 | int8 exact |
|---|---:|---:|---:|
| b8 full | 0.999982 | 0.999924 | 0.838 |
| b8 padded | 0.999979 | 0.999919 | 0.812 |
| b16 full | 0.999980 | 0.999918 | 0.835 |
| b16 padded | 0.999979 | 0.999919 | 0.818 |
| b32 full | 0.999974 | 0.999903 | 0.830 |
| b32 padded | 0.999973 | 0.999904 | 0.817 |

## Profile (B32 full and B8 full, one eager forward between signposts)

    python -m tracy -p -r -v --no-web-server -t 8199 --op-support-count 10000 \
        models/demos/pplx_embed_v2_context/tests/perf/bench_prefill.py --profile b32_s512_full

Device kernel sum 987.0 ms against 991.2 ms traced wall: the forward is device bound, dispatch gaps
under trace are about 0.4%. Top costs at B32 (share of device time):

1. GDN causal conv (`GatedDeltaNet.causal_conv_silu`): 26.9%. fp32 row-major pad, four shifted
   slices, four tilizes, four multiplies and three adds over [B, 512, 6144], about 44 ms per layer.
2. GDN tile re-layout reshapes (q, k, v to [B, S, 16, 128], z to [N*16, 128], back to [N, 2048]):
   21.9%. Superlinear in batch (q reshape 0.5 ms at B8, 10.9 ms at B32).
3. Projection matmuls: 23.0% (all matmuls), at about 20% of the HiFi4 peak for the 1024-K
   projections (fp32 output, default program config). Floor for the linear layers at HiFi4 is
   43.6 ms, at HiFi2 21.8 ms, at LoFi 10.9 ms.

Full tables: run folder `prefill-opt-1/profile_b32_baseline.md` and `profile_b8_baseline.md`.
