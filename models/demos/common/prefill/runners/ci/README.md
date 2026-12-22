# Measuring prefill stage balance with `run_multirank_pcc.sh`

`run_multirank_pcc.sh` is CI's launcher for the disaggregated prefill runner. It can also time a pipeline stage by
stage, with a stage split and tracing of your choice, through exactly the path CI runs. This page is the recipe for
that, written for GLM-5.3 MTP on SC4 8x[4,4] [RING,RING] (`glm53 sc4_rr`), the configuration it was first used on.

## What one launch measures

One launch brings up 12 runner ranks (8 stages; stages 1, 3, 5 and 7 span two hosts, one rank each) and one producer,
loads the weights, compiles and captures the trace, sends 10 untimed warmup chunks, then sends **one request** of
1,044,480 tokens (408 chunks of 2,560) on slot 0, and compares every rank's KV cache with the golden.
`summarize_ci_run.py` then writes, at six probes (2k, 50k, 100k, 252k, 510k and 1020k tokens of context):

| Metric | Definition |
|---|---|
| `ttft` | request's first layer ack → the probe chunk's last layer ack (producer clock) |
| `throughput` | Tokens retired over eight forward intervals centred on the probe. If another packed probe would start at the same forward as the first chunk, the first probe uses six intervals. Packed windows shift inward at either edge and use all available intervals for short requests. A partial last forward contributes its actual tokens. Unpacked windows clip at the edges as before. |
| `pre_drain_throughput_tok_s` | For packed requests with layer acknowledgements, the last eight complete intervals ending by the first layer acknowledgement of the final forward. This diagnostic requires a full window and has no gate. |
| `chunk_time` | the stages' working times summed: each stage's first → last layer ack, scaled to all its layers; median of the probe's forward and 4 either side. Hand-offs and queueing between stages are excluded, and a stage spanning two ranks counts once |
| per-stage table | each stage's time a chunk at every probe, ms a layer and share of `chunk_time` at the deepest probe. The last stage includes its auxiliary tail (the MTP level): trunk's last ack → the tail's last ack |
| `queued`, `latency` | per forward: the waits between stages (not before stage 0), and first → last layer ack over all stages |

Two cautions:

- **"Packed" means four 2,560-token chunks in one forward of one request**, not four concurrent users. Its stage times
  are per chunk.
- **Only slot 0 is filled.** `PREFILL_NUM_USERS` sets how many KV slots are allocated, which sets free DRAM, not the
  work done. Every rank logs `DRAM after trace capture, num_users=N: free X MiB/bank` once all slots, weights and the
  trace are allocated; that line is what capacity estimates rest on.

## Modes

| Mode | Command line | Environment |
|---|---|---|
| batch 1, traced | `glm53 sc4_rr --variant mtp_kv_share` | `PREFILL_USE_TRACE=1` (the manifest's default) |
| batch 1, untraced | same | `PREFILL_USE_TRACE=0` |
| packed (4 chunks a forward), traced | `glm53 sc4_rr --variant mtp_kv_share_packed` | `PREFILL_USE_TRACE=1` |
| packed, untraced | same | `PREFILL_USE_TRACE=0` |

Untraced RING,RING does not run on main yet: a non-first rank whose inbound boundary spans two ranks asserts
`a row-block D2D boundary drains into persistent whole-mesh buffers (traced runtime)`. Traced runs are reproducible
as described here; untraced RING,RING needs the runner change that gives eager receives their own destinations.

## Knobs

| Variable | Meaning |
|---|---|
| `PREFILL_PP_LAYER_COUNTS` | trunk layers per stage, comma-separated, e.g. `7,11,9,11,9,11,9,11` (8 counts summing to 78 for GLM-5.3; the MTP level always runs on the last stage on top of its count). Unset: the runner's default split (`9,10,10,10,10,10,10,9` for the MTP variants, `9,9,10,10,10,10,10,10` for the trunk) |
| `PREFILL_USE_TRACE` | `1` traced, `0` untraced. Exported after the model's own runner environment, so it wins |
| `PREFILL_NUM_USERS` | KV slots. The MTP manifests' slot counts were sized for the even split; a stage of 11 layers plus the MTP level does not fit them. All comparisons so far used `36` |
| `PREFILL_SUMMARIES` | required: output root, shared by every host (the KV table is published there) |
| `TABLE_WAIT_SECS`, `PREFILL_STALL_SECS`, `PREFILL_JOB_DEADLINE` | CI's waits: KV-table publish (3000 s in the SC4 job), stall watchdog (600 s), and a deadline (epoch s) when one job runs several launches |
| `PREFILL_TTNN_CACHE` | weight cache root, if not the default. Every file must be readable by the container's user; a batch container that runs as `uid:gid` without supplementary groups cannot read group-only cache files |

Each launch reloads the weights: the split, tracing, packing and slot count are fixed when the runner starts. A launch
takes about 3.5 minutes of setup (about 5 cold) and about 30 s of measured request.

Packed prefill with the MoE block counts non-empty chunks per forward. One long prompt can fill the pack. In eager
and traced mode, partial packs automatically run one MoE head and tail block per live chunk. Full packs
retain automatic grouping when compatible with the same weights and buffers. Warmup compiles
the loop bounds up to the configured pack width (currently at most eight chunks in the MoE metadata).
Dispatch still sees the full tensor. Individual pad tokens inside a live chunk stay masked
from routing. For a plan split on chunk boundaries, a fully empty split also skips the routed experts.
Plans without whole chunks per row block retain their ordinary padding masks and loop bounds.

## Example: one traced split on SC4 [RING,RING]

On four exclusive Galaxy hosts with the SC4 [RING,RING] mesh graph descriptor
(`topology_configuration/ci/sc4_4x4_rr_mgd.textproto`) and the hostfile CI uses:

```bash
export TT_METAL_HOME=/path/to/tt-metal
export PREFILL_SUMMARIES=/shared/prefill_summaries/my_run
export TABLE_WAIT_SECS=3000 PREFILL_STALL_SECS=600
PREFILL_PP_LAYER_COUNTS=7,11,9,11,9,11,9,11 PREFILL_USE_TRACE=1 PREFILL_NUM_USERS=36 \
  bash models/demos/common/prefill/runners/ci/run_multirank_pcc.sh glm53 sc4_rr --variant mtp_kv_share_packed
```

The perf summary lands in `${PREFILL_SUMMARIES}/perf/*.md` (the `perf metrics` block), the metrics as JSON in
`perf_json/`, the PCC verdicts in `pcc/`, and the rank logs next to them. The PCC gate requires the MTP caches on
exactly the last stage's ranks (ranks 10 and 11 here).

## Record with every result

- The commit, and any local change, that ran: the KV transport, core allocation and runtime change from commit to
  commit, so a stage-balance result belongs to its commit.
- The Galaxy hosts and their power class (`TDP_LIMIT_MAX` in the chips' telemetry). On 75 W (8 kW) Galaxies the chips
  are TDP-clamped through a long-context request, and clock differences between runs can be as large as the effect of
  a split; read the clock over the measured request only (warmup complete → last chunk retire), not over the launch,
  which is mostly weight loading at idle clock. Firmware refreshes its telemetry about every 100 ms.
- Firmware, UMD and KMD versions, the resolved split (the summary's `run:` line), the slot count, and the run-to-run
  spread (repeat at least one launch: it was about 0.3% on TTFT at 1M).
