# Qwen/Qwen4-35B-A3B on p300 (1×2 Blackhole, TP=2)

**Status:** current: fused GDN decode layer (S1: qkvzab proj + GDN core) | started 2026-12-18T05:28Z | next: MoE stage, all-reduce, QSA layer | decode DRAM util @ b1/32K: n/a

(Full report is filled in as the run progresses.)

## Running notes (folded into the sections above at the end)
- 05:05–05:27 fused HC-mix stage (64 HC cores + 8 leaders + hub, 2-level reductions, mcast): correct vs fp32 on real
  layer-0 weights, PCC 0.99998 (mixed) / 0.99995 (inject), B=32. Bugs found: NOC1 multicast rectangle must be given
  end→start (as ttnn matmul does); remote tile sends must target the receiver CB address.
- fp32 reference subagent was stopped by an API safeguard (request id req_011Ci8buDou7Evj8kwagoWCf, flagged
  "reasoning_extraction", most likely because it printed the model's thinking text). Its finished, reviewed
  `reference/qwen4_ref.py` and component tests are used; per-layer goldens are produced inside each layer test
  instead of by a separate task; model thinking text is not printed in logs.
- Serving stand-in (Qwen3-0.6B, 1x2): stack works (chat, streaming, reasoning split, tool call, prefix cache).
  Qwen4 blockers: (1) `qwen4_moe` config unknown to vLLM 0.32 → served config copy with `qwen4_exp` names
  (`tools/serving/make_served_config.py`); (2) vocab 124160/chip > 64K ttnn.topk → custom/chunked device top-k;
  (3) plugin crash: structured output + reasoning parser ("sample-time grammar output is absent") → evals use
  tool_choice auto; plugin fix pending. Fetching gated Llama weights was denied to the subagent (not retried).
- Eval harness built (evals/), validated on a mock server; DeepSWE uses mini-swe-agent 2.4.6 (datacurve-pier did not
  resolve), network none, 5400 s/task. Task images pre-pull in background.
