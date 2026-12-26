# Cascade CPU accuracy reference

The reference loads the original 13 safetensors shards at revision
`382ac0c782af4bf77e1648df08cbfd219b99dcf1`. A single Hugging Face
Nemotron-H block is materialized in fp32 at a time. Strict loading covers
each parameter, including router correction biases and both expert projections.
The checkpoint's Mamba configuration specifies `mamba_dt_limit=(0, inf)`.
The installed Transformers 5.16.1 mixer instead applies the initialization
lower bound of 0.001 to prefill, so the reference restores the checkpoint limit.
Attention is causal, without a rotary embedding. Each Mamba norm covers 512
channels after SiLU gating. The CPU environment has PyTorch 2.11.0+cpu.

Run from the checkout root with the pinned environment active. The output
directory is local scratch. The replay command opens all four devices and
must run under the job wrapper after committing.

```bash
W=$(echo ../hf/hub/models--nvidia--Nemotron-Labs-Cascade-3-30B-A3B/snapshots/382ac0c*)
D=/tmp/cascade-reference
mkdir -p "$D"
R=models/autoports/nemotron_cascade/reference
python "$R/goldens.py" "$W" "$D/short.pt"
python "$R/trajectory.py" "$W" "$D/agent.pt" --context 512 --steps 512 --threads 3
python "$R/trajectory.py" "$W" "$D/long.pt"
nice -n 15 python "$R/trajectory.py" "$W" "$D/max.pt" --context 1048192 --steps 384 --threads 8 --checkpoint "$D/resume.pt"
python "$R/../job.py" --timeout 7200 --idle 900 -- python -m models.autoports.nemotron_cascade.reference.compare "$D/short.pt" "$D/agent.pt" "$D/long.pt" "$D/max.pt"
```

The 128-token reasoning sample stores all 53 residual stream boundaries and
all next-token logits. The longer trajectories use deterministic synthetic
code reviews with generated numeric inputs, a tool call, tool response and
a worked answer per turn. Score masks exclude logits predicting tool tokens.
The short trajectory has 479 scored positions out of 513. The 32768-token
prefill and 384 decode steps have 358 scored positions out of 385. The
maximum trajectory uses 1048192 + 384 to end at the context limit. Logit
positions are zero-based. The first row is the last prefill logit. The
adapter replay checks both cold chunks and a second run split inside a chunk,
and reports KL(fp32 || candidate) in nats and top-1 agreement. A split within
a live request checks continuation state. It does not exercise independent
HTTP requests or persisted prefix caching.

## CPU validation and time

Initial estimate 0.5 agent-hours. Work started 01:40:30 UTC 2026-12-26.
The 128-token run took 25.22 s. The long run started at 01:43:44 UTC
and took 475.59 s. The 512-token prompt run took 49.81 s with three
threads. All 52 layers and logits were finite in each run. CPU artifact
production used 0.20 elapsed hours overlapping development of the TT kernel.
Source commit db6e4230748 includes the short and 32K implementations.

For long texts, HF's SSD contraction would allocate intermediate tensors
proportional to sequence length times chunk size times head count times
state size. The CPU reference uses 128-token batched matrix products and
propagates the fp32 SSM matrix at chunk boundaries. The largest isolated
relative L2 error over the 23 Mamba blocks was 1.38e-7 versus the stock
HF contraction on the 128-token goldens. A 2099-token layer-zero run
crossing the 2048-token cache boundary had relative error 1.09e-7.
The six attention blocks gave bit-identical results on the goldens with
the memory-linear SDPA backend. Above 65536 tokens the CPU path processes
eight query heads at a time with their correct KV group, reusing the query
buffer. This also agreed exactly on all six attention blocks at 128 tokens.
A CPU probe at 32768 tokens measured 17.09 s for SDPA with non-contiguous
four-head groups on six threads, versus 11.86 to 12.90 s for contiguous
eight-head groups on eight threads, extrapolated per layer from one group.
The first head was bit-identical. This reduces the 1M reference projection
from 31 to about 25 host hours, scaling the six attention blocks
quadratically and the rest linearly. These are estimates, not 1M results.

## Prefix replay and reporting

`compare.py` reports both overall metrics across all eligible rows and
128-position buckets. Without `--cached`, the second replay splits a
prompt at a deliberately unaligned position within a live request. This
can change the SSD partition. With `--cached` the logits path instantiates
the cached adapter, releases the live request after its cold pass, retains
the same KV pages, clips the new hit to the longest surviving 128-aligned
snapshot and checks that the physical restore count increments by one.
Every eligible and excluded distribution must then match the cold logits
exactly. The direct adapter replay excludes HTTP and scheduler timing.

## Agentic sensitivity

Reproduce from the checkout root with
`nice -n 16 python "$R/controls.py" "$W" "$D/agent.pt"`. This diagnostic
rounds selected activations to BF16 inside the CPU implementation,
leaving everything else in FP32. It uses the same 479 scored rows as
the TT run. It does not model every source of hardware error. The
first trials ran these seven branches in two processes in succession
(03:04:14 UTC, estimate 0.25 agent-hour, actual 0.16 h including host
time). The native chat template generated identical token IDs. The
tokenizer splits the assistant role name in two. With only residual
rounding the two highest KL divergences occur inside that role marker
at positions 883 and 808, both retained in the score.

| CPU path or BF16 round | Mean KL | Overall p95 | Top-1 matches | p95 511–638 | p95 767–894 |
|---|---:|---:|---:|---:|---:|
| HF stock blocks | 7.34e-8 | 6.86e-8 | 479 | 2.02e-7 | 2.66e-7 |
| Repeated streamed blocks | 3.91e-8 | 1.05e-8 | 479 | 5.50e-11 | 7.93e-8 |
| Residual only | .008979 | .010257 | 475 | .044194 | .104346 |
| Input RMS only | .008194 | .007025 | 474 | .011397 | .100619 |
| Mamba and attention input projections only | .008943 | .008658 | 474 | .028332 | .024311 |
| RMS + input projections | .014300 | .014832 | 474 | .020423 | .064397 |
| RMS + input projections + residual | .020820 | .014010 | 473 | .036112 | .143806 |

This motivates a hardware measurement with the residual carried in
FP32. `compare.py --serial-probe` additionally feeds a single token to
prefill and forces the remainder through ordinary decode, retaining
the same suffix for comparison. `--logits-dir PATH` saves all logits
for per-position analysis in local scratch. The normal replay still
measures the served prefill and decode path.

A follow-up with `--families --threads 3` took 0.10 h (estimate
0.15 h, 03:10:30 to 03:16:19 UTC). Residuals remain FP32. These
controls isolate rounding at the layer input RMS and Mamba or
attention input projection. The first row restores the unrounded
normalized values at the MoE gate only. The second restores them
throughout MoE. The other two round only in the named layer family.

| CPU path | Mean KL | Overall p95 | Top-1 matches | p95 511–638 | p95 767–894 |
|---|---:|---:|---:|---:|---:|
| Gate restored | .017520 | .007635 | 476 | .028664 | .116896 |
| MoE restored | .013582 | .020567 | 474 | .038381 | .137260 |
| Mamba rounded | .010793 | .010812 | 476 | .012833 | .078772 |
| Attention rounded | .005186 | .005720 | 476 | .019152 | .064692 |

Both independent families produced spikes, and restoring the router
alone increased mean KL. The served adapter at e4345295df4 with FP32
residuals gave 471/479 matches, KL .015198 mean and .019542 p95 on
the agent sample. Cold and aligned restored logits were identical,
including unscored tool outputs, for both the agent and 32K samples.
The 32K replay gave 353/358 matches, .002312 mean and .000826 p95.
