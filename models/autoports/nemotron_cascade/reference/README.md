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
python "$R/../job.py" --timeout 7200 --idle 900 -- python -m models.autoports.nemotron_cascade.reference.compare --cached "$D/short.pt" "$D/agent.pt" "$D/long.pt" "$D/max.pt"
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

At 62965abc814, `--cached` follows the prefix-enabled server and
uses `PromptCascadeForCausalLM` unless `CASCADE_DEVICE_PREFILL=0`.
The prefill sampling mask is false for every intermediate chunk. Only
the final chunk returns full vocabulary logits. Use `--logits-dir DIR`
to retain all outputs as FP32 tensors, then run `--exact-directory DIR`
on the same trajectories to check every entry, including tool rows.
Output file names include the trajectory stem and replay mode.
Implementation and CPU mock estimate 0.05 h, actual 0.02 h.

The d6654d01b53 adapter check reproduced all 252182528 entries of
the five tensors saved in the mixed-head comparison. This equivalence
checks the masked and ordinary prefill paths. Against FP32 the
short, agent and long results were respectively 124/128, 471/479
and 353/358 top-1 matches. Their mean/p95 KL values were
0.009184/0.017259, 0.015119/0.019562 and 0.002313/0.000826 nats.
Both eligible cache restores returned the same logits as cold prefill.
Refer to the model report for the final candidate and bucket results.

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

## BFP8_B sensitivity

The expert control rounds the residual stream once at each block
boundary to BF16, as in the previous residual-only control. It
otherwise uses the CPU FP32 blocks with selected weights converted
to BFP8_B values. Both shared and routed experts count. The router
stays at source precision. The separate head-only mode uses the
unmodified FP32 block outputs. These are CPU probes. The shipping
precision still needs validation on the served path.

```bash
g++ -std=c++20 -march=native -O3 -fopenmp -I. -Itt_metal/api "$R"/bfp.cpp "$R"/verify_bfp.cpp -o "$D"/verify_bfp
"$D"/verify_bfp
nice -n 16 python "$R"/bfp.py "$W" "$D"/short.pt "$D"/agent.pt
nice -n 16 python "$R"/bfp.py "$W" "$D"/short.pt "$D"/agent.pt --head-only
```

Following `tt_metal/impl/data_format/blockfloat_common.cpp`, every
16 output channels share the maximum exponent along a row of the
transposed matrix. All 464-channel expert slices and 32768-token
vocabulary shards align with these groups. Integer alignment precedes
17-bit nearest-even rounding and saturation to seven magnitude bits.
The checkout's CPU row encoder matched the dequantized test values bit
for bit for 4,257,792 inputs in 266,112 groups. With FP32 hidden states
and only the LM head rounded, short KL was .000232 mean, .000710 p95,
127/128 matches. Agent KL was .00002079 mean, .00012378 p95, all
479 matches. The table below uses BF16 residuals throughout.

| Sample | Expert matrices in BFP8_B | Head | Mean KL | p95 KL | Top-1 | Largest bucket p95 |
|---|---|---|---:|---:|---:|---:|
| short | baseline | BF16 | 0.004757 | 0.009296 | 127/128 | 0.009296 |
| short | baseline | BFP8_B | 0.004991 | 0.009682 | 126/128 | 0.009682 |
| short | up | BF16 | 0.005471 | 0.008980 | 127/128 | 0.008980 |
| short | up | BFP8_B | 0.005642 | 0.009452 | 126/128 | 0.009452 |
| short | both | BF16 | 0.002811 | 0.011944 | 123/128 | 0.011944 |
| short | both | BFP8_B | 0.003048 | 0.011816 | 123/128 | 0.011816 |
| short | down | BF16 | 0.006629 | 0.013440 | 125/128 | 0.013440 |
| short | down | BFP8_B | 0.006838 | 0.015597 | 124/128 | 0.015597 |
| agent | baseline | BF16 | 0.008979 | 0.010257 | 475/479 | 0.104346 |
| agent | baseline | BFP8_B | 0.008952 | 0.008973 | 476/479 | 0.100645 |
| agent | up | BF16 | 0.009756 | 0.010068 | 476/479 | 0.039770 |
| agent | up | BFP8_B | 0.009773 | 0.010600 | 476/479 | 0.040769 |
| agent | both | BF16 | 0.006023 | 0.016915 | 475/479 | 0.036342 |
| agent | both | BFP8_B | 0.006031 | 0.016711 | 475/479 | 0.037449 |
| agent | down | BF16 | 0.005145 | 0.014114 | 476/479 | 0.052362 |
| agent | down | BFP8_B | 0.005105 | 0.012521 | 476/479 | 0.052645 |

Estimate 0.2 agent-hour, actual 0.13 h from 03:20:40 to 03:28:18 UTC
with CPU probe source at 5910def7ec2. The short probe with both
expert matrices converted lost four top-1 matches versus the BF16
residual control. Converting only the up projection preserved the
short match count and changed the agent count by one. The two texts
support a device measurement but cannot establish a shipping default.

The supplemental `--fp32-residual` run, estimated 0.1 h and measured
0.12 h using the same 5910def7ec2 control, keeps the entire residual stream in FP32. It
isolates compression from residual rounding and still favors trying
only the up projection first. The baseline uses original coefficients
and matches all short and agentic argmax tokens.

| Sample | Expert matrices in BFP8_B | Head | Mean KL | p95 KL | Top-1 | Largest bucket p95 |
|---|---|---|---:|---:|---:|---:|
| short | baseline | BF16 | 0.000000 | 0.000000 | 128/128 | 0.000000 |
| short | baseline | BFP8_B | 0.000232 | 0.000710 | 127/128 | 0.000710 |
| short | up | BF16 | 0.001734 | 0.005610 | 127/128 | 0.005610 |
| short | up | BFP8_B | 0.001867 | 0.005995 | 127/128 | 0.005995 |
| short | both | BF16 | 0.003367 | 0.009543 | 124/128 | 0.009543 |
| short | both | BFP8_B | 0.003581 | 0.010371 | 124/128 | 0.010371 |
| short | down | BF16 | 0.004023 | 0.017233 | 124/128 | 0.017233 |
| short | down | BFP8_B | 0.004179 | 0.016181 | 124/128 | 0.016181 |
| agent | baseline | BF16 | 0.000000 | 0.000000 | 479/479 | 0.000000 |
| agent | baseline | BFP8_B | 0.000021 | 0.000114 | 479/479 | 0.000340 |
| agent | up | BF16 | 0.012937 | 0.006066 | 474/479 | 0.045897 |
| agent | up | BFP8_B | 0.012973 | 0.005228 | 475/479 | 0.044910 |
| agent | both | BF16 | 0.013351 | 0.026489 | 474/479 | 0.129825 |
| agent | both | BFP8_B | 0.013392 | 0.026390 | 474/479 | 0.131638 |
| agent | down | BF16 | 0.009986 | 0.009899 | 472/479 | 0.090408 |
| agent | down | BFP8_B | 0.010047 | 0.010026 | 473/479 | 0.090007 |

## Saved SWE-bench reasoning and tool call

A supplemental local reference at b9e58fdf9ba uses d6654d01b53's
two-task run, selecting the first completed response with at least
384 generated IDs (zero-based relay record 9). The relay stores the
common length relative to each task's preceding prompt and the exact
new IDs. The script reconstructs the 12693-ID prompt, checks usage
counts and fixed digests, and preserves all 488 generated IDs.
The first 439 generated IDs are reasoning. They are followed by the
end of thinking, one tool call and the chat terminator.

`swe-full.pt` contains the entire 13181-ID trajectory. `swe-turn.pt`
omits the 10682-ID common prefix and starts with the newly appended
2011 prompt IDs, including the intervening tool result. The two
precomputed score masks cover only model-written IDs. Logit positions
12692–13179 and 2010–2497 predict these same 488 IDs in the two cases.
The last generated ID is still fed back, and the final logit is
excluded because it predicts the following turn. All 489 × 131072
FP32 entries in both files were finite. Both have bucket counts
128, 128, 128 and 104.

The cropped case tests local precision on a short sample. Keeping
the full history matters for agent behavior. Comparing the two
CPU controls on the identical response, KL(full || cropped) is
0.989533 mean and 4.854669 p95, with top-1 agreement 346/488. The
served path should be compared against each corresponding reference.
These controls do not change any earlier thresholds.

Run locally with the same `W`, `D` and `R` as above. The raw relay
log stays outside the model directory.

```bash
S=/tmp/nemotron-cascade-qb2/20261226-052110-d6654d01b53/swe2
OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 \
nice -n 19 python "$R/swe_turn.py" "$W" "$S/replies.jsonl" "$D" --threads 3
python "$R/../job.py" --idle 180 -- python -m models.autoports.nemotron_cascade.reference.compare --cached "$D/swe-turn.pt" "$D/swe-full.pt"
```

Estimated 0.16 h for both CPU cases, actual 183.60 and 719.18 s
(0.251 h) in sequence with a local 80 GiB virtual memory limit and
the maximum-context reference already running. Started 05:26:59 UTC
on 2026-12-26, completed 05:42:10. Extraction, validation and
documentation used about 0.05 active agent-hours.

## τ³ first-token diagnostics

These controls investigate the source of unusually short or repeated
responses. They are independent of the acceptance fixtures. The
80cb7bfd1ff `evals/tau_cpu.py` extractor reconstructed the prompts
from the d6654d01b53 relay, selecting two empty responses, two
ordinary responses and the capped task 8 response. Every native prompt
length agrees with API usage. Raw IDs were absent from these requests.
The restored variants include the preceding reasoning on the same
side. No reasoning text is printed.

All entries are CPU FP32 from the original weights. Run the 52 blocks
one layer at a time on the six user prompts or four agent prompts, with
separate sequence state per input. Project exactly the last row of
each prompt. The probabilities use the full, unfiltered softmax. EOS
probability sums IDs 2 and 11. The rank is that of the more likely
stop ID. Rows are zero-based in the relay's JSONL.

| Row | Speaker / observation | Native → restored IDs | Top ID and probability, native → restored | EOS rank | EOS probability |
|---:|---|---|---|---|---|
| 5 | user, normal | 596 → 633 | 1267 .47022 → 1784 .99951 | 4 → 1359 | .058882 → 9.93e-10 |
| 10 | user, empty | 577 → 719 | 1784 .30961 → 1784 .99991 | 2 → 2719 | .223761 → 2.73e-11 |
| 14 | agent, normal | 6350 → 6590 | 13 .97761 → 1073 .62042 | 10 → 62 | 1.02e-5 → 5.15e-8 |
| 103 | agent, empty | 15117 → 15514 | 11 .47533 → 1784 .56007 | 1 → 22 | .475333 → 7.79e-6 |
| 617 | user, cap | 4579 → 4808 | 1784 .42451 → 1784 .66409 | 72 → 549 | 3.88e-6 → 3.23e-8 |

User case 10 at temperature zero would continue in FP32, with a
0.32476 logit advantage over ID 11. Agent case 103 puts ID 11 first
with a 0.65701 logit margin. Restoring earlier reasoning suppresses
that behavior for each empty case. These are five selected turns
and cannot establish an aggregate rate.

Reproduce at checkout root with the same `W` and `D` as above. The
relay and all derived IDs remain in private temporary files.

```bash
umask 077
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
M=models/autoports/nemotron_cascade
Q=/tmp/cascade-20261226-evals/cpu_tau.jsonl
L=/tmp/nemotron-cascade-qb2/20261226-060709-d6654d01b53
python "$M/evals/tau_cpu.py" "$L" "$Q"
for side in user agent; do
  nice -n 19 python "$M/reference/tau_prefill.py" "$W" "$Q" "$D/tau-$side.pt" --side "$side"
done
nice -n 19 python "$M/reference/tau_prefill.py" "$W" "$Q" "$D/tau-suffix.pt" --suffix
python -m models.autoports.nemotron_cascade.reference.tau_compare prepare "$Q" "$D"
```

Run times with three low-priority threads and a 96 GiB virtual memory
limit alongside the million-token job were 669.14 s for user prompts
(bb220050476) and 2311.26 s for agent prompts (db2f9759948), 0.83 h
total against an estimate of 0.95 h. The first script version scored
only prefill or the final suffix, the second adds two earlier windows.
The live suffix run used elapsed wall time from its log's creation and
modification timestamps. The repetition index had overwritten the
start time used by the printed timer, with no effect on model inputs,
windows or logits. Active scripting and verification took 0.07 h.
