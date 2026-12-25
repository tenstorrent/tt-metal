# Mistral 5 Flash prefill on one Blackhole Galaxy

Blaze selects [Mistral 5 Flash Preview](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview) with `mistral_5_flash`. The Python package takes its name from the published checkpoint, `mistralai/NemoChonk-Flash-422B-A24B-Preview`. We use its text decoder. The tests cover operators, blocks, layers, two 4×4 stages and the worker handoff. Both F1 and F4 use a trace for aligned full chunks when enabled. A partial or rotated chunk runs the forward eagerly through the same socket buffers. This guide covers local verification on one Galaxy. A production decode worker needs separate deployment validation.

## Qualification status

One Blackhole Galaxy uses two 4×4 line × ring stages. Stage 0 owns layers
0–25 and stage 1 owns 26–51. Each stage has SP4 × TP4 and a 7,232-byte
fabric payload. F1 processes one 2,560-token chunk per forward. F4 packs
up to four consecutive chunks, which can belong to the same user or to
different users. Both widths support 16 slots with 1,048,576 tokens each.

| Local measurement | F1 | F4 |
| --- | ---: | ---: |
| 56,320-token request, including pipeline fill | 43,409 tokens/s | 35,767 tokens/s |
| 16 full slots, valid tokens through retirement | 34,623 tokens/s | 34,455 tokens/s |
| State checks passing at 7,680 tokens | 107/116 | 107/116 |

**Local generation passed two prompts.** The model answered Paris and
returned all four requested inventory fields correctly. Both questions reached
EOS with greedy full-prefix replay. For exactly 50,000 real input tokens, the
median prefill time from submission to the last acknowledgment was 1.245 s
across seven warm runs. This excludes queueing, handoff and decode.

**Accuracy against the original checkpoint remains open.** On the short accuracy
fixture, seven DSA value caches and two recurrent states exceed 10% normalized
error. On 144 isolated F1 MoE calls, all 144 pass against the projected
BFP4_B weights and 127 pass against the original checkpoint. In 16 of the
17 misses, conversion alone exceeds 10%. Median MoE time is 1.471 ms.
All 144 meet the whole-call limit and 113 meet every component limit.

**All 52 F1 layers pass in isolation over the same three chunks.** Feeding
each layer the recorded input while keeping its own state gave 348/348
passing cache and recurrent comparisons and 468/468 passing residual
comparisons. The nine failing fields from the full run measured 1.11% to
2.82% error on those inputs. The gap points to accumulated error in the
incoming activations. See [the layer replay](docs/layers.md) to reproduce
the comparison. All results here are local Galaxy measurements.

## Where to start

| Task | Code and instructions |
| --- | --- |
| Generate answers and time a single user | [Greedy prefill](docs/blaze.md#generate-a-local-answer-through-prefill) · [Exact-length latency](docs/blaze.md#time-an-exact-input-length) |
| Check layers, state layout and precision | [Layer tests](docs/layers.md) · [reference](reference/) · [device blocks](tt/) |
| Run the two ranks and qualify d-gen | [Blaze and handoff](docs/blaze.md) · [CI launcher](scripts/blaze.sh) |
| Reproduce block timings, memory and bandwidth estimates | [Timing and capacity](docs/blocks.md) · [performance tests](tests/perf/) |
| Compare one BFP4_B matrix per projection with the checkpoint | [MoE checks](docs/moe.md) · [converter](scripts/routed_conversion.py) |
| Reproduce earlier offline experiments | [Diagnostic controls](docs/experiments.md) |

## Reproduce the results

Run from the tt-metal root in the built Python environment. Point `M5_CHECKPOINT` at the local consolidated checkpoint and `TT_D_GEN_HOME` at a compatible tt-d-gen tree containing `kv_manager/tools/kv_dump_compare.py`. The qualification script uses the existing Galaxy binding generator and stage launcher. Reserve an idle Galaxy and use a fresh output directory for each run.

```bash
pkg=models/demos/nemochonk_flash_422b_a24b_preview
mod=models.demos.nemochonk_flash_422b_a24b_preview
launcher=models/demos/deepseek_v3_d_p/tests/run_4x4_stage_tests.sh
python -m pytest "$pkg/tests/host"
bash "$pkg/scripts/verify.sh" /tmp/flash-qualification
python "$pkg/scripts/evidence.py" /tmp/flash-qualification
```

The host tests use a small geometry fixture derived from the checkpoint. Device tests use the checkpoint itself. The qualification runner rejects skipped cases. The JSON summary omits prompts, system names, paths, tensor data and addresses. Pass `--f1` and `--f4` with the respective two-rank test logs to include per-layer measurements, per-rank completions, expert overlap and eager timings. Use one attempt per log. Partial runs retain their incomplete status. Publishing the summary to Sites is a separate step.

The guides use these same shell variables. Use a private work directory for
`work` and a fresh output path for each run.

To replay the complete CPU graph, use a host with access to all 13 shards. The reference reads selected experts on demand. The two-token check is a quick regression probe. Long-context recording can require substantial RAM and storage.

```bash
python -m "$mod.reference.golden" "$M5_CHECKPOINT" /tmp/flash-full --tokens 1 1723
python -m "$mod.reference.golden" "$M5_CHECKPOINT" /tmp/flash-split --tokens 1 1723 --chunk-size 1
python -m "$mod.scripts.compare_replays" /tmp/flash-full /tmp/flash-split
python -m "$mod.reference.golden" "$M5_CHECKPOINT" /tmp/flash-rounded --tokens 1 1723 --fp8-diagnostic
python -m "$mod.scripts.compare_replays" /tmp/flash-full /tmp/flash-rounded
```

## Release gate

Require independent native reference parity, every isolated layer on its assigned stage, both 4×4 ranks together, packed F4 and F1 trace replay, rotated starts and partial tails, slot recycle and prefix resume, d-gen acknowledgments and exact decode continuation. Measure peak memory per bank with all weights resident and report throughput, TTFT and stage skew against the stated assumptions before advertising capacity or enabling serving.
