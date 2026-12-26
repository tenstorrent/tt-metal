Status: current: first server on the device backend (prompts read by decode steps until prefill is in) | started at: 2026-12-26T02:25:00Z | next: 16-user program, prefill, gates | decode DRAM utilization (b1, 32K): not measured yet at 32K; 0.74 at positions 2K-4K (6.45-6.79 ms per step, floor 4.79)

# Hy4.1-flash on QB2: report (in progress)

Started 2026-12-25T23:14:25Z, budget 60 h.

## Whole model, one user, first complete run (2026-12-26 02:24Z, commit 804b516337d)

`tests/test_model.py reason,code,agentic,mixed4k`: every token of a text forced through the traced decode step, logits
against the fp32 reference at the positions the model wrote itself, then 200 free-running steps from the end of the text.

| Text | Scored | KL mean | KL p95 | Top-1 % | ms per step after it |
|---|---|---|---|---|---|
| reason | 1840 | 0.0110 | 0.053 | 95.65 | 6.49 |
| code | 1810 | 0.0096 | 0.052 | 98.34 | 6.77 |
| agentic | 739 | 0.0128 | 0.061 | 97.29 | 6.79 |
| mixed4k (not written by the model) | 186 | 0.0395 | 0.137 | 93.55 | 6.45 |

Same formats simulated on the CPU (weights only, rest fp32), all texts: KL mean 0.0106, p95 0.057, top-1 97.0. So the error is
that of the bfp4 experts; the kernels add nothing that shows.
