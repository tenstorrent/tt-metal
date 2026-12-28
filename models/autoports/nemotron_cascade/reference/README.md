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

The device replay uses the frozen d6654d01b53 adapter twice. The
58955cfdda0 fixture preparation and scoring scripts compare every logit
of a fresh request against reusing that request's prefix. They also
check that both heads produced identical logits for the first 2048
vocabulary entries per rank. All 20 cold-to-cache comparisons and all
ten comparisons of 8192 logits across head configurations passed.

```bash
python "$M/job.py" --rev d6654d01b53 --idle 180 --timeout 900 -- bash -ec '
  umask 077
  D=/tmp/cascade-reference
  for mode in mixed 0; do
    CASCADE_BFP8_HEAD="$mode" python -m models.autoports.nemotron_cascade.reference.compare \
      --cached --logits-dir "$D/tau-head-$mode" "$D"/tau-input/tau-*.pt
  done'
python -m models.autoports.nemotron_cascade.reference.tau_compare score "$Q" "$D"
```

The following values cover the first output position alone. KL is
FP32 to device, in nats. Probabilities are computed by FP32 softmax.
Both head choices returned the same first-ranked ID in every case.

| Row | Prompt | FP32 ID | Device ID | Mixed EOS | BF16 EOS | Mixed KL | BF16 KL |
|---:|---|---:|---:|---:|---:|---:|---:|
| 5 | native | 1267 | 1010 | .071923 | .071925 | .156573 | .156566 |
| 5 | restored | 1784 | 1784 | 1.09e-9 | 1.09e-9 | .00000962 | .00000964 |
| 10 | native | 1784 | 11 | .338505 | .338588 | .147993 | .147923 |
| 10 | restored | 1784 | 1784 | 3.03e-11 | 3.03e-11 | .00000184 | .00000184 |
| 14 | native | 13 | 13 | 1.20e-5 | 1.20e-5 | .000896 | .000896 |
| 14 | restored | 1073 | 1073 | 5.05e-8 | 5.05e-8 | .034187 | .034187 |
| 103 | native | 11 | 11 | .508117 | .507998 | .030180 | .030233 |
| 103 | restored | 1784 | 13 | 5.63e-6 | 5.63e-6 | .048146 | .048146 |
| 617 | native | 1784 | 1784 | 3.97e-6 | 3.97e-6 | .003145 | .003144 |
| 617 | restored | 1784 | 1784 | 3.29e-8 | 3.23e-8 | .003363 | .002604 |

Row 5 had an exact device tie at 18.875 between 1010 and 1267.
Row 10 had a genuine preference reversal. Both device heads scored
ID 11 at 20.000 and 1784 at 19.625. The reversal is present on
the cold path before sampling, and the BF16 control reproduces it.
Estimated 0.05 h for this replay. Actual 128.03 s (0.036 h), plus
0.44 h queued and about 0.03 h of preparation and verification.

### Layer attribution for the two native user responses

Run the capture script from `f97934de583` in the frozen adapter job.
This adds observation of the projections, mixers, routes, and residuals
at each 128-token boundary. It checks all 262,144 logits against the
unmodified cold adapter. The following two commands are CPU only.

```bash
python "$M/job.py" --idle 180 --timeout 600 --rev d6654d01b53 -- bash -ec '
  umask 077
  git -C "$TT_METAL_HOME" show f97934de583:models/autoports/nemotron_cascade/reference/tau_capture.py > tau_capture.py
  python tau_capture.py /tmp/cascade-reference'
nice -n19 python -m models.autoports.nemotron_cascade.reference.tau_layers "$W" "$D" --threads 2
nice -n19 python -m models.autoports.nemotron_cascade.reference.tau_intervene "$W" "$D" --threads 2
```

The table shows independent CPU controls from `59c6efd5e1f` and the
actual device. Positive margin means ID 1784 scores above stop ID 11
on row 10. Each KL shown here is from the variant to the TT logits.
The previous table measured KL
from the unmodified FP32 trajectory to each device variant. These
controls evaluate log-softmax and probabilities in FP64.

| Control | Row 10 top | Margin | Row 10 EOS | Row 10 KL | Row 5 top | Row 5 KL |
|---|---:|---:|---:|---:|---:|---:|
| FP32 | 1784 | +.32475 | .22376 | .147993 | 1267 | .156573 |
| Round layer RMS outputs to BF16 | 1784 | +.32235 | .20858 | .071766 | 1267 | .286305 |
| Round Mamba input and QKV projections only | 1784 | +.05308 | .30765 | .093857 | 1267 | .735976 |
| SSD operand and gated RMS rounding only | 1784 | +.75340 | .17697 | .236535 | 1267 | .421926 |
| FP32 with TT expert sets at each position | 11 | −.47864 | .34003 | .004393 | 1267 | .023054 |
| TT final residual through FP32 head | 11 | −.46508 | .35244 | .000623 | 1267 | .000387 |
| TT mixed | 11 | −.37500 | .33850 | 0 | 1010 | 0 |

Keeping all math in FP32 while replacing only the expert sets
reproduced the empty-response choice. The weights of those experts
were recomputed on the CPU trajectory. Relative to the unmodified
reference, the device selected a different set at 2,588 of 13,271
position-layer pairs for row 10 and 2,631 of 13,708 for row 5.
Re-evaluating the router on the actual incoming TT residuals reduced
the discrepant counts to 96 and 111. Using BF16-rounded normalized
operands reduced them to 28 and 22, with the largest missed sixth vs
seventh score margins .000134 and .000153. No last-position choices
differed on the same incoming residuals, even with FP32 norms.

The last prompt position changed expert set relative to the unmodified
FP32 trajectory at layers 36, 43, 49 and 51 on row 10. The corresponding
sixth vs seventh score margins were .000973, .003391, .005356 and
.007313. Row 5 changed at layers 40, 47, 49 and 51 with margins
.002716, .008663, .007000 and .005474. These choices amplify earlier
precision differences. The largest per-layer relative RMS error on
the same residual was 1.45% at attention layer 19, where using the
actual projected QKV for the FP32 attention narrowed the discrepancy
to about 0.24%. Mamba layers came within 0.38% on the same residuals.
These are targeted diagnostic prompts. The sample size and nonlinear
routing preclude interpreting individual KL differences as additive.

Capture estimate 0.10 h, 36.01 s on device plus 0.15 h in queue.
CPU controls estimate 0.25 h, 721.65 s measured. Preparation,
verification and analysis took about 0.14 h.

At `de4d70c1578`, taking a device residual after a specified layer and
computing the entire remaining suffix in FP32 gave the following
margins. For row 5 the margin compares 1267 to 1010. For row 10 it
compares 1784 to 11. A negative value favors the device choice.

| Through layer | Row 10 | Row 5 |
|---|---:|---:|
| Embedding | +.32475 | +.61522 |
| 4 | +.29792 | +.08562 |
| 5 | +.10447 | −.66282 |
| 10 | +.23066 | −1.28374 |
| 11 | −.03259 | +.43803 |
| 12 | −.05958 | +.43456 |
| 15 | −.39784 | +.41401 |
| 18 | −.32452 | +.48221 |
| 19 | −.63354 | +.39408 |
| 30 | −.43734 | +.04184 |
| 35 | −.52679 | +.01429 |
| 48 | −.46653 | +.06000 |
| 51 | −.46508 | +.04825 |

The first measured switch toward EOS on row 10 was after layer 11.
Every later tested boundary retained EOS. By layer 15 the suffix had
KL to device of .00209. Replacing the last-row route in isolation
at layer 36, 43, 49 or 51 left the winner unchanged, in either
direction. This compares injecting just one TT expert set in the
clean FP32 trajectory with injecting just one FP32 expert set after
running the earlier layers on TT. On row 5 the last residual still
leaves a .04825 gap, which closes to a tie at final logit precision.
Estimate 0.50 h, 1455.39 s CPU plus 0.05 h preparation and review.

The final CPU intervention starts at the measured row 10 residual
from layer 10. Run `python -m models.autoports.nemotron_cascade.reference.tau_mamba
"$W" "$D" --index 10 --layer 11 --threads 2` at `691a7ed39b2`.
Only layer 11 changes between branches. All subsequent layers use
unmodified FP32 including the routers.

| Layer 11 control | Margin of 1784 over 11 |
|---|---:|
| FP32 | +.23066 |
| BF16 input norm | +.13312 |
| BF16 input projection output | +.40246 |
| Both rounded | +.06470 |
| BF16 SSD operands and gated RMS only | +.15272 |
| Measured device input projection | +.14885 |
| Measured projection plus rounded SSD and gated RMS | −.10449 |
| Measured mixer output through FP32 down projection | −.13323 |
| Measured device residual | −.03259 |

Substituting the measured input projection and rounding the internal
scan operands together reproduced the reversal. Each change alone
preserved the original top ID. The strength and sign of individual
perturbations depend on the full input residual and later routing.
No sampler or cache is involved in these CPU branches. The controls
identify precision sensitivity in this prompt and do not establish
that changing precision in one layer would improve the whole suite.
Estimate 0.12 h, CPU 298.70 s plus about 0.03 h active.

### Continuation of the capped task 8 user response

The 65,536 re-encoded response IDs for record 617 exactly match the
reported usage length. The original raw IDs were unavailable, so this
is a retokenized diagnostic. The suffix beginning at generated index
3,424 has 62,112 consecutive IDs equal to those 520 positions earlier.
Using the original 4,579-token prompt and teacher forcing the whole
response in FP32 at `db2f9759948` gave these windows. Absolute positions
are zero-based positions of the targets. Each prediction uses the
preceding position's logit.

| Window | Absolute start | Top matches | Mean P(observed) | Min P(observed) | Max P(EOS) |
|---|---:|---:|---:|---:|---:|
| First occurrence | 7,483 | 127/128 | .968316 | .281649 | 3.02e-9 |
| First repeat | 8,003 | 128/128 | .997533 | .892259 | 6.86e-10 |
| Ending | 69,987 | 128/128 | .999996 | .999885 | 8.29e-10 |

No top prediction in the 384 rows was an EOS. This confirms that
FP32 strongly favors continuing the established loop. It leaves
the cause of entering the loop unresolved. Estimated 1.4 h.
Log timestamps 12:16:14.528 to 13:36:59.744 UTC give 4845.22 s
(1.346 h) alongside the million-token run and shorter controls.

### Residual empty replies after restoring history

For the db4ecd5fea7 run, records 101 and 105 used their original
agent prompts. Rendering the history again produced identical IDs,
so both forms share the same reference calculation. Records 512
and 1231 are user-simulator completions with no visible content.
The final stop diagnostics use 14,851 and 32,031 prompt IDs with 92
and 178 retokenized completion IDs, respectively. The API counted
93 and 179 generated IDs, including the candidate stops. Only the
length was verified for each generated prefix.

```bash
umask 077
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
L=/tmp/nemotron-cascade-qb2/20261226-141753-db4ecd5fea7
Q=/tmp/cascade-20261226-evals
python "$M/evals/residual_tau.py" "$L" "$Q/tau-db4-7.jsonl" 105 101
python "$M/evals/residual_tau.py" "$L" "$Q/tau-db4-10.jsonl" 512
python "$M/evals/residual_tau.py" "$L" "$Q/tau-db4-18.jsonl" 1231
nice -n19 python "$R/tau_prefill.py" "$W" "$Q/tau-db4-7.jsonl" "$D/tau-task7.pt" --side agent --threads 2
for task in 10 18; do
  nice -n19 python "$R/tau_prefill.py" "$W" "$Q/tau-db4-$task.jsonl" "$D/tau-task$task.pt" --side user --candidate-stop --threads 2
done
python - "$D" <<'PY'
import sys, torch
from pathlib import Path
for task in (7, 10, 18):
    f = torch.load(Path(sys.argv[1]) / f"tau-task{task}.pt", weights_only=True)
    for key, row in f["logits"].items():
        p = row[0].double().softmax(-1)
        print(f["labels"][key][0]["index"], int(p.argmax()), p[[2, 11, 13, 1784]].tolist())
PY
```

Probabilities below use FP64 softmax on the FP32 logits. IDs 2 and 11
are stops and ID 13 closes the thinking field.

| Record | IDs in | Top | P(2) | P(11) | P(13) | P(1784) |
|---:|---:|---:|---:|---:|---:|---:|
| 101 | 5397 | 1784 | 1.1e-9 | .001274 | .111801 | .876889 |
| 105 | 5471 | 11 | 5.7e-9 | .597915 | .323432 | .001028 |
| 512 | 14943 | 13 | 7.81e-8 | .051985 | .946707 | 1.0e-9 |
| 1231 | 32209 | 13 | 1.32e-8 | .058528 | .941389 | 1.0e-10 |

The agent case in row 105 prefers stopping by .614458 logits.
On row 101, closing the thinking field immediately was second by
2.05966 logits. Rows 512 and 1231 favor closing the thinking field
over stopping by 2.902037 and 2.777851 logits. The observed stops
are plausible samples from these distributions. These are selected
failures, so the probabilities cannot estimate the total rate.

The prior `a4e2ccd7b24` CPU calculation with its elapsed-time fix
ran rows 101 and 105 together. The `322cf231dc3` candidate-stop
option ran rows 512 and 1231 separately. Estimates 0.24, 0.25
and 0.6 h respectively. Actual wall times with two low-priority
threads were 568.79, 817.45 and 2070.41 s (0.960 h total). Active
preparation and analysis took 0.05 h. No settings changed for
these checks.

### GPQA Diamond paired diagnostics

The first 198-question run at 65950df9335 had one capped exact
loop (task 95). Among unflagged, naturally stopped wrong answers,
task 31 was the longest that matched both usage counts under
retokenization. Use the same captured examples for both the CPU
and device probes. These two diagnostics do not change any
acceptance threshold or task list.

The API returned decoded text, without raw IDs. Re-render the
recorded single-turn request using the local tokenizer, and encode
the returned reasoning followed, for a natural stop, by the thinking
delimiter and the returned answer. Omit the terminal stop. Check
that the prompt and response decode to their original text, and
that joint encoding equals concatenated encoding. The ID lengths,
prompt checks and SHA-256 of reconstructed int64 IDs identify the
fixtures. A successful text roundtrip cannot prove which tokenization
the sampler produced. In particular, 95 is one ID shorter than usage.
No inferred token was inserted to make the counts equal.

| Task | Prompt reconstructed / API | Completion reconstructed / API | Reconstructed ID digest |
|---|---:|---:|---|
| 95 | 300 / 300 | 65535 / 65536 | `76402bebfc2caeb406aab0f32d37f4797ef965e583a47c931991077998f86c46` |
| 31 | 206 / 206 | 54082 + omitted stop / 54083 | `1734aeedaf639e0cdea121e0edc8752d212f2f6950fc2996647c7bb08587d835` |

Start at checkout root in python_env with the checkpoint path
`W` set as above. Source commit for CPU reconstruction
`3fcd0c531f7`. The tasks ran sequentially from 19:01:35 through
21:21:16 UTC, at lower priority than the ongoing 1M trajectory.
Estimated 1.5 h and 0.8 h. Actual 4,704.43 and 3,658.51 s CPU
wall time, plus 0.05 h active setup and analysis.

```sh
R=models/autoports/nemotron_cascade/reference
G=/tmp/nemotron-cascade-qb2/20261226-172756-65950df9335/gpqa198
Q=/tmp/cascade-reference/diamond
export TOKENIZERS_PARALLELISM=false OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
for task in 95 31; do
  nice -n19 python "$R/gpqa_diagnostic.py" "$W" "$G" "$Q" --task "$task" --threads 2
done
```

Every target is scored by the immediately preceding input position.
The two windows for task 31 overlap by 49 tokens. The table reports
FP32 model preference for each observed token conditioned on the
reconstructed history. Probabilities use FP64 logit normalization.

| Task, window | First target, zero based | Top matches | Mean P(observed) | Minimum | Maximum P(EOS) |
|---|---:|---:|---:|---:|---:|
| 95 before loop | 16400 | 62/64 | 0.945728 | 0.116205 | 3.294e-6 |
| 95 loop entry | 16464 | 16/16 | 0.973734 | 0.837887 | 9.398e-7 |
| 95 next | 16480 | 48/48 | 0.975175 | 0.881792 | 1.007e-6 |
| 95 ending | 65707 | 128/128 | 0.999986 | 0.999982 | 4.531e-8 |
| 31 through closing delimiter | 54081 | 102/128 | 0.682698 | 0.012363 | 7.087e-7 |
| 31 through selected option | 54160 | 112/128 | 0.828551 | 0.012363 | 7.087e-7 |

In task 95 a four-ID period repeats from generated index 16164 for
49371 retokenized IDs. FP32 predicts every checked repeated token as
its top choice. In task 31 FP32 assigns 0.99991591 to the observed
closing delimiter, and predicts the observed wrong option D with
probability 0.999999309. The frozen correct option C receives
3.702e-7. Across all windows no observed token had higher-ranked
mass of at least 0.95. This evidence concerns the reconstructed
prefixes only. It cannot establish the path an independently
sampled FP32 model would have taken earlier in either response.

#### Device check on the same GPQA precision

`20261226-215356-65950df9335` used the frozen model that generated
the original HTTP replies. The original job set the evaluation
harness revision and enabled decode/prefill profiling. The served
adapter used prefix caching and device prefill. No override of
the model's default BF16 experts and mixed vocabulary precision
was present. Set those choices explicitly for the teacher.
For each window the adapter prefilled the reconstructed prefix
in chunks of at most 4096 tokens, produced the first set of
scores, then decoded the remaining 127 tokens with fixed IDs.
Each comparison was repeated from the aligned saved prefix.
All cold and restored logits were bitwise equal on each window.
The prefixes restored at 16384, 65664, 54016 and 54144 tokens.
Estimate 0.08 h. Actual 123.02 s on device, 0.32 h queued and
0.03 h active preparation and analysis.

```sh
M=models/autoports/nemotron_cascade
python "$M/job.py" --idle 180 --timeout 1200 --rev 65950df9335 -- env \
  MESH_DEVICE=P300x2 TT_METAL_TRACE_ALLOC_TRACKING=1 \
  CASCADE_PROFILE_DECODE=1 CASCADE_PROFILE_PREFILL=1 CASCADE_PROFILE_PREFILL_EVENTS=1 \
  CASCADE_DEVICE_PREFILL=1 CASCADE_EXPERT_PRECISION=bf16 CASCADE_BFP8_HEAD=mixed \
  python -m models.autoports.nemotron_cascade.reference.compare --cached \
  --logits-dir "$Q/65950df9335" "$Q"/gpqa-{95-onset,95-tail,31-closing,31-tail}.pt
for task in 95 31; do
  nice -n19 python "$R/gpqa_diagnostic.py" "$W" "$G" "$Q" --task "$task" --logits-dir "$Q/65950df9335"
done
```

| Window | TT vs FP32 top matches | KL mean | KL p95 | Max KL | TT vs observed top matches |
|---|---:|---:|---:|---:|---:|
| 95 onset | 128/128 | 0.00010684 | 0.00061053 | 0.00305349 | 126/128 |
| 95 ending | 128/128 | 4.463e-7 | 1.133e-6 | 1.507e-6 | 128/128 |
| 31 closing | 124/128 | 0.00435145 | 0.02071784 | 0.04308392 | 100/128 |
| 31 ending | 125/128 | 0.00189156 | 0.01217745 | 0.03964249 | 109/128 |

The device assigns average probability 0.973251 to the first
16 repeated IDs and 0.99998549 to the final 128. In task 31 it
assigns 0.99984004 to the closing delimiter and 0.999999278 to
the observed D, with 3.059e-7 on C. The two overlapping windows
each exposed the same next-token target at absolute position
54203 just beyond the device's 0.95 nucleus. Higher-ranked mass
was 0.956307 and 0.955450 respectively, compared with FP32
0.937734. The two prefilled histories transition into serial
decoding at different positions. Both differ from the original
HTTP run, whose prefill contained only the initial question.
Neither the exact original sampled IDs nor the initial sampler
draws were captured.

#### Exact stream replay for new captures

`reference.gpqa_stream` at f77c3fcddcb accepts only versioned
GPQA captures with complete raw IDs and counts. Use it for a
specific anomaly. Set `G` to the new GPQA run folder, `I` to
the task index, `REV` to a revision containing this utility and
the candidate under test, and `W` to the local original snapshot.
Keep the same server precision settings in the job environment.

```sh
A=models.autoports.nemotron_cascade.reference.gpqa_stream
F="/tmp/cascade-reference/diamond/stream-$I.pt"
python -m "$A" "$G" "$F" --task "$I" --check
nice -n19 python -m "$A" "$G" "$F" --task "$I" --weights "$W" --threads 2
python models/autoports/nemotron_cascade/job.py --rev "$REV" --timeout 2400 --idle 180 -- \
  python -m "$A" "$G" "$F" --task "$I" --adapter "$F.device"
```

The default selects the last 128 generated IDs. To score an
earlier window, use the same zero-based `--start` and `--count`
on all three commands. The versioned protocol validates both
counts, full prompt and streaming options. The original prompt
alone is prefilled. Decode consumes every logged predecessor
including all preceding unscored IDs. Keep the stop-bearing
chunk and append nothing. This is a single-user teacher replay
and does not reproduce sampling randomness or a particular
concurrent request schedule. The unversioned 65950df9335
capture cannot establish the earlier sampled IDs.

Estimate 0.12 h, active 0.04 h. CPU checks covered five synthetic
windows including first ID, final stop and truncated final window,
plus rejection of a dropped stop against the original count.
No additional device run was made with the legacy capture.

### Exact GPQA stream cohort for a92c409a7b6

The diagnostic plan was fixed before starting the first CPU reference
at 03:16:15 UTC on December 27. The grading and sampling protocol is
unchanged. The comparison controls are drawn from the same evaluation,
so this small stratified comparison has no interpretation as an
independent score estimate.

| Case | Task | Original prompt IDs | Generated IDs | First generated index scored (zero-based) |
|---|---:|---:|---:|---:|
| Shortest miss |120|90|157|29|
| Same-domain control |25|150|714|586|
| Shorter ordinary miss |38|374|3189|3061|
| Same-domain control |47|246|2933|2805|
| Longer ordinary miss |162|195|18607|18479|
| Same-domain control |168|279|18085|17957|
| Capped repetition |26|2981|131072|34320|

For the two ordinary misses, exclude cases 120 and 26 above, strict
format miss 173 and script flags 8 and 66. Sort the 37 remaining
misses by completion count then task number, split into groups of
18 and 19, and take the minimum SHA-256 of ASCII
`a92c409a7b6:<decimal task index>` in each group. Pair each
uncapped miss with the correct same-domain response of closest
generated length, breaking ties by task number. The six stop cases
all end in IDs 31106, 1058, one space-prefixed letter and 11.
The model's tokenizer vocabulary maps A through D with the leading
space to 1349, 1398, 1359 and 1407. Score 128 rows through the stop.
For task 26 score 32 before the onset, two complete 46-ID periods
and four more IDs. Every generated ID from 34398 through 131071
matches the ID 46 positions earlier. The previous pair differs.

Run from the checkout root with the same snapshot `W` used for the
full CPU teacher. The CPU loop takes an estimated 35 to 55 minutes
with six threads at nice 15. The adapter replays the original prompts
in chunks of up to 1024, followed by 78,126 serial decode inputs,
estimated 8 to 15 minutes with one shared model load. Each request
starts cold. The diagnostic checks all original prompt and output IDs
including the unscored remainder of the loop, and compares runtime
sources under `tt` to the server's archived copy. The selected run
uses mixed head precision and tail expert precision. The replay uses
the single-user logits path. Its fixed prompt chunk schedule and
teacher-forced tokens exclude sampling, scheduler interleaving and
batch-dependent behavior from this comparison.

```sh
G=/tmp/nemotron-cascade-qb2/20261227-012758-a92c409a7b6/gpqa198
Q=/tmp/cascade-reference/gpqa-a92
A=models.autoports.nemotron_cascade.reference
mkdir -p "$Q"
python -m "$A.gpqa_cohort" "$G" "$Q" --check
for i in 120 25 38 47 162 168 26; do
    args=()
    if [ "$i" = 26 ]; then args=(--start 34320); fi
    nice -n 15 python -u -m "$A.gpqa_stream" "$G" "$Q/$i.pt" --task "$i" "${args[@]}" \
        --count 128 --threads 6 --weights "$W"
done
python -m "$A.gpqa_cohort" "$G" "$Q"
python models/autoports/nemotron_cascade/job.py --rev "$REV" --timeout 2400 --idle 180 -- \
    python -m "$A.gpqa_cohort" "$G" "$Q" --adapter "$Q/adapter"
python -m "$A.gpqa_cohort" "$G" "$Q" --compare "$Q/adapter"
```

#### Conditional CPU results

The seven sequential processes ran from 03:16:15 to 03:52:22 UTC
on December 27. Elapsed 0.602 h against 0.58–0.92 h estimated.
The teacher uses six CPU threads at nice 15. Generation times
exclude Python startup and scoring. With the recovered runtime
from a6ffecbc913, `--check` matched all 156 code files in the
archived `tt` folder. Loading a newer source tree with different
runtime files correctly stopped the check. The diagnostic used
the committed version with its own Python package search path.
A mock receiver verified all 78,126 decode inputs, the completion
mask of each prefill and the alignment of scored rows.

| Task | FP32 seconds | Top choice agrees with observed /128 | Observed letter probability | Stop probability | Outside p=.95 |
|---|---:|---:|---:|---:|---:|
|120|25.39|99|0.99999582|0.99996797|0|
|25|25.81|117|0.99998944|0.99975354|0|
|38|63.77|97|0.99999193|0.99999058|0|
|47|54.79|112|0.99999980|0.99986220|0|
|162|285.41|121|0.99999786|0.99993345|0|
|168|494.39|125|0.99999996|0.99999691|0|
|26|1170.96|125|n/a|n/a|1|

FP32 selects the same answer letter in all six uncapped responses
given the captured histories, including the three wrong letters.
This only tests the final selection conditioned on the work
already done. It cannot establish whether sampling an independent
FP32 response would reach the same conclusion.

At index 34323 in the capped response, 29 positions before the
exact repetition, the recorded token has probability 0.03754994.
The most likely token has 0.95946832, so the recorded token
falls outside the FP32 nucleus. Once the repetition starts, all
46 first-period IDs are FP32 top choices. In the second period
44 of 46 are top choices. The other two are ranked second, at
indices 34398 and 34442 with probabilities 0.303058 and 0.349992.
Maximum EOS mass over the whole window was 6.36e-10. Conditional
FP32 thus strongly favors continuing the repeated content once
present.

The paired adapter replay at a6ffecbc913 finished in 952.22 s
(0.265 h against 0.13 to 0.25 h estimated). The adapter returned
all 78,126 sampled positions to the host for teacher forcing.
Across 896 scored logit vectors the device agreed on 884 top
choices with mean KL 0.001852 and p95 0.009065. At the precursor
the TT top probability was 0.943465 and the captured ID had
probability 0.053227, inside the TT nucleus. The FP32 top
probability alone exceeds 0.95. This demonstrates a local
sampling boundary change, without identifying a unique cause
of the later repetition.

## Maximum-context checkpoint record

The maximum run uses f7c125c738a with `--threads 8` and
`--checkpoint` as above. The first shell command at 02:06:01 UTC
on Dec 26 pointed to a missing local script and exited before
loading the model. The corrected command started at 02:06:08.
The tokenizer warns about the 2,658,715-token source text.
`trajectory()` truncates this text to exactly 1,048,576 IDs
before embedding. `generate()` explicitly checks the context
limit. Positions 1,048,191 through 1,048,575 yield 385 logits,
351 eligible after excluding next tokens in tool messages.
The aligned snapshot to restore in the cached replay ends
at token 1,048,064.

A planned restart at 14:14 UTC used the last atomic checkpoint,
after layer 19. The reference verified the complete token vector
and original snapshot path before processing layer 20. It writes
an atomic checkpoint after each attention block, after checking
every row of that block for finite values. At the end of layer 33
an independent check compared all input IDs to the frozen
trajectory. The saved hidden state was FP32 [1048576, 2688],
and 257 evenly spaced rows had RMS 2.83681, max absolute
value 111.862 and no nonfinite elements.

| Full attention layer | Measured seconds including checkpoint |
|---|---:|
|5|12,669.96|
|12|13,027.89|
|19|13,762.08|
|26|12,897.80|
|33|13,525.31|
|42|12,403.40|

The original segment took 43,620.65 seconds through layer 19.
The resumed segment took 46,233.75 seconds for layers 20 through 51
and output generation. Total elapsed compute time was 89,854.40
seconds (24.96 hours) against a 25-hour estimate, excluding the
restart interval.

### Investigating the maximum-context miss

All 1,048,576 IDs, 385 predictor positions and the 351-row scoring
mask in `max.pt` matched the frozen `max-trajectory.pt`. The
`resume.pt` state is the FP32 output of layer 42 for every input
token. Its recorded checkpoint path and all input IDs matched.
Atomic checkpointing retained only the last attention boundary.
All 385 × 131072 final logits were finite. Indices are zero-based.

The a92c409a7b6 comparison observed 306/351 matches with mean and
p95 KL 0.0440984 and 0.2015232. The following diagnostics address
causation only. They use the same trajectory and score mask.

* Starting the final nine layers from the exact last 16,384 rows
  at layer 42 but zeroing every recurrent state at that boundary
  gave just 276/351 matches (KL 0.163705 and 0.728326) on FP32.
  A similarly truncated early pass produced 7.05% relative L2
  error in the last 1,024 outputs of layer 0 alone. Although
  short memory is common, many Mamba heads preserve information
  from much earlier positions. A fresh suffix without the saved
  state is unsuitable for attribution.
* `max_layers.py` recovers layers 0 through 4 on the full sequence.
  Layer 5 projects K and V for all positions, then computes attention
  on the last 4,096 query rows only. Right-aligned suffix masks on
  blocks of 1,024 queries matched full causal FP32 SDPA bit-for-bit
  in a 4,096-row control. The final group uses the saved layer 42
  output and reruns layers 43 through 51 from position zero.
* `max_mamba.py` takes each observed device residual as input to
  one FP32 block. It restores all three convolution history rows and
  all 64 FP32 recurrent matrices at the suffix boundary. A sequential
  CPU control packed a 128-row step with the device layout, unpacked
  it, then ran 896 further rows identically to the original HF cache.
  Both the residual and terminal state were exact. The first
  development test found a Python wrapper that accepted keyword-only
  arguments while the installed HF call uses five positional inputs.
  The corrected wrapper delegates to the same `chunk_scan` used to
  produce the original teacher. Reported errors are relative to the
  branch change. This avoids hiding an error behind the skip connection.
  `state_change` uses the net change from saved to final state as
  its denominator. The reported carry drift compares a product of
  FP32 exponential values to a single double-precision exponential
  of the summed block exponents. It isolates the rounding of carry
  factors under the CPU model. The actual state errors also include
  convolution, projection and other rounding differences.
* `tt.max_tail` replaces the first 43 layers by a direct FP32 upload
  of their stored output at every position. The nine remaining
  layers start with fresh state at position zero. The prompt uses
  1,023 full 1,024-row chunks and 512 and 128 rows, then 384
  single-user decode inputs. An orchestration test with a simulated
  receiver checked every input position and all 385 readouts with
  and without intermediate captures. The real `--capture` run
  used the same compute programs for the final 16,384 rows and
  observed their DRAM results after each layer. Attention pages
  cannot affect this control since all six attention layers are
  upstream of the injected checkpoint.

Commands use original full precision checkpoint `W` and the directory
`D=/tmp/cascade-reference` containing both `max.pt` and `resume.pt`.
Choose a fresh output directory for each CPU recovery.

```sh
R=models.autoports.nemotron_cascade.reference
nice -n 10 python -u -m "$R.max_layers" "$W" "$D" "$D/window-control" --window 16384 --threads 6
nice -n 15 python -u -m "$R.max_layers" "$W" "$D" "$D/all-boundaries" --threads 8
python models/autoports/nemotron_cascade/job.py --rev 6d433e08702 --timeout 600 --idle 180 -- \
    python -m models.autoports.nemotron_cascade.tt.max_tail "$D" --capture --expert-precision tail
nice -n 19 python -u -m "$R.max_mamba" "$W" "$D/long.pt" "$LONG_CAPTURE" --count 1408 --threads 2 > "$D/local-long.log"
nice -n 15 python -u -m "$R.max_mamba" "$W" "$D/max.pt" "$MAX_CAPTURE" --threads 4
```

The initial CPU scripts ran directly from the diagnostic directory
and are reproduced by 446345ff7ef and b257f76b430. The early 16K
window test saved only the last 1,024 residual rows. The reusable
script saves every available row up to the last 16,384. Neither
script modifies the saved trajectory or teacher.

| Post-42 injection at 6d433e08702 | Time including startup | Top choice /351 | KL mean | KL p95 |
|---|---:|---:|---:|---:|
| Current mixed head, BFP8_B tail experts | 84.02 s |337|0.001742|0.005399|
| Current mixed head, BF16 tail experts | 103.27 s |342|0.000881|0.001921|

These isolate computation after layer 42. The difference from
the full adapter KL is substantial in both variants. This narrows
the search to errors already present by that layer. These are
conditional measurements, with no separate acceptance test.

#### Local controls and propagated suffix

The 32K fixture capture at 8df9c01ca0f matched all 50,462,720
logits. Its final 1,408 layer residuals per block allowed direct
comparisons after restoring the convolution and recurrent states.
Over the 23 Mamba blocks the largest decode branch relative L2
error was 0.00877, peak row 0.03237, and worst terminal state
relative L2 error 0.002098. The largest absolute drift attributable
to rounding the carry exponentials in CPU FP32 was 3.59e-6.
The worst expert row had a relative branch error of 0.49815 in
layer 38. The local control took 136.81 s on two CPU threads.

`max_routes.py` uses observed incoming residuals and CPU RMS
normalization. It counts top-six expert set changes induced solely
by rounding the normalized input to BF16. At 32K, 99 of 8,832
rows changed. In 20 of 23 expert layers the row with the largest
local branch error coincides with such a change. Adding a second
projection of the rounded-away normalized input, itself rounded
to BF16, then summing both logits in FP32 reduced the number of
changes to zero in this CPU control. Both matrix products used FP32
accumulation. This tests a sensitivity hypothesis independently of
the device's router implementation.

`max_mamba.py --save-boundary 1024` saves new states computed on
the captured TT inputs up to the last 1,024 rows. It starts from
actual device history and state at the beginning of the capture.
`max_reconstruct.py` consumes these states at each Mamba layer,
logical device K,V up to that boundary only, and the original
token IDs. It regenerates all 1,024 suffix rows through every
layer in FP32, including fresh K,V for the entire suffix. This
approximates how much error would persist if only the most
recent inputs were computed in higher precision. The Mamba
state at the boundary is estimated by independently projecting
the captured residuals. The earlier recorded context can still
affect every output through the state and attention history.

```sh
nice -n 19 python -m "$R.max_routes" "$W" "$LONG_CAPTURE" "$D/local-long.log"
nice -n 18 python -m "$R.max_mamba" "$W" "$D/long.pt" "$LONG_CAPTURE" \
    --count 1408 --threads 2 --kind linear_attention --save-boundary 1024 --boundary-dir "$D/long-b"
nice -n 18 python -m "$R.max_reconstruct" "$W" "$D/long.pt" "$LONG_CAPTURE" "$D/long-b" --threads 3
nice -n 15 python -u -m "$R.max_mamba" "$W" "$D/max.pt" "$MAX_CAPTURE" \
    --threads 4 --save-boundary 1024 --boundary-dir "$D/max-b" > "$D/local-max.log"
nice -n 15 python -m "$R.max_routes" "$W" "$MAX_CAPTURE" "$D/local-max.log"
nice -n 15 python -m "$R.max_reconstruct" "$W" "$D/max.pt" "$MAX_CAPTURE" "$D/max-b" \
    --threads 4 --resume "$D/resume.pt"
```

The 32K state preparation took 33.11 s. The propagated suffix
took 166.83 s, yielding 354/358 matches, KL 0.001798 and p95
0.000295, compared with 354/358, 0.002478 and 0.000762 for the
actual adapter. Relative L2 drift from the actual adapter in
the last residual was 0.08793.

The maximum-context capture from 8df9c01ca0f also matched all
50,462,720 adapter logits at a92c409a7b6. Reconstructing each
individual layer with its saved inputs took 360.32 s on four
CPU threads. Among Mamba layers the largest branch relative L2
error was 0.01445 on the 16,000 prefill rows and 0.01306 on the
384 decode rows, both at layer 32. The largest individual decode
row error was 0.03174 and the largest terminal state error was
0.001886. The largest change from rounding the exponential
carry products in FP32 was 9.25e-6. The largest expert branch
row error was 0.54193 at layer 47. Rounding only the router
input changed 104 of 8,832 selected expert sets including the
peak row in 20 of 23 MoE layers. Splitting the input into two
BF16 pieces removed all of those changes in this CPU calculation.

Propagating only the last 1,024 tokens in FP32 starting from
the estimated earlier state took 466.56 s on four threads.
This produced 310 of 351 matches and KL 0.039256 mean, 0.178768
p95. Relative to the exact layer 42 checkpoint, the reconstructed
residual had relative L2 error 0.090606 against 0.097570 for the
device on those rows. The two reconstructions differed at layer
51 by relative L2 0.12131. Because the latest 1,024 rows were
recomputed entirely in FP32, this shows the importance of
errors inherited through attention and recurrence. It does
not distinguish their separate effects. Improvements to the
last few decode steps alone are unlikely to restore the target.

#### Mamba precision sensitivity

The layer 0 suffix experiment holds the device state at
1,032,192 fixed. The loss below is relative L2 error of the
branch update over the following 16,384 positions versus a
local FP32 recomputation with identical inputs. This explains
the precision choice for the opt-in experiment. It does not
test end-to-end position accuracy.

| CPU BF16 rounding location | Flag | Relative error |
|---|---|---:|
| Normalized activation | n | 0.000572 |
| Input projection result | p | 0.001242 |
| Convolution output | c | 0.001010 |
| Matrix operands inside SSD | s | 0.000686 |
| Gate product before group norm | g | 0.000836 |
| Group norm output | m | 0.000774 |
| Each output projection partial | t | 0.001163 |
| All seven | npcsgmt | 0.002462 |
| Original device branch | actual | 0.002458 |
| Two BF16 components at p, c, s, m and FP32 elsewhere | d | 0.00000284 |

The single-flag controls are independent and do not add linearly.
The combined rounding model captures the error scale, with
different per-row errors from the device. The last row
still differs from the full-sequence residual by relative L2
0.000386 across the suffix because it inherits the saved device
state. The precision trial uses a high BF16 operand and a second
BF16 operand representing its residual. It performs projections
on both and keeps FP32 values between projection, convolution,
gating and recurrence. Flag `w` models that choice with CPU
matmuls, including both terms at the normalized input. It
omits device-specific FPU and SFPU effects. The CPU decomposition
tested in the table took 131.75 s with two CPU threads.
Reproduce with the output directory from
`max_layers.py` as the last positional argument.

```sh
nice -n 15 python -u -m "$R.max_components" "$W" "$MAX_CAPTURE" "$D/all-boundaries" \
    --layers 0 --threads 2 --variants npcsgmt n p c s g m t d csg np npcsgm sg csgm
```

An additional sweep on 94b123700bb isolated the same terms in
the second Mamba block and the most locally sensitive block
at maximum context. Layout, token IDs, state and preceding
hidden input were fixed independently per block. The 16,384
rows include decode. The sweep applies 32-row SSD to the whole
window so it captures the effect of rounding each component
without duplicating the device's distinct final 384 serial
updates. The observed device row uses the actual schedule.

| Precision control | Layer 0 | Layer 2 | Layer 32 |
|---|---:|---:|---:|
| Observed device branch |0.00245835|0.00453290|0.01441361|
| Seven BF16 factors together |0.00246232|0.00451095|0.01436450|
| Normalization |0.00057192|0.00186226|0.00535019|
| Projection |0.00124167|0.00203447|0.00864989|
| Convolution |0.00100990|0.00218996|0.00786632|
| SSD |0.00068635|0.00179876|0.00580334|
| Gate product |0.00083592|0.00129779|0.00140418|
| Group norm output |0.00077397|0.00115723|0.00141682|
| TP partials |0.00116318|0.00139952|0.00147076|
| Normalization and projection |0.00136847|0.00275001|0.01016118|
| Convolution through group norm |0.00167128|0.00330834|0.00998852|
| High and low components with BF16 partials |0.00116336|0.00139964|0.00147110|
| High and low components with FP32 partials |0.00000201|0.00000489|0.00001481|

Elapsed 499 s from December 27 04:22:50 UTC to 04:31:09 UTC
(0.139 h versus a 0.083 h estimate for two layers, with layer 0
added as a control and concurrent recovery of middle and final
million-row states). Layer times were 160.17 s, 158.28 s and
170.07 s in invocation order, excluding setup. Even with local
FP32 math the layer 2 residual differs from the exact full run
by 0.005341 on these rows. The original observed error was
0.006027. The residual comparison includes inherited differences.
These empirical sensitivities support wider projections, mixer,
and TP partials as a combined trial.

```sh
nice -n 18 python -u -m "$R.max_components" "$W" "$MAX_CAPTURE" "$D/all-boundaries" \
    --threads 2 --layers 32 2 0 --variants w npcsgmt n p c s g m t wt np csgm
```

#### Effect of two-term activation splits

The device isolates in [MAMBA.md](../tt/MAMBA.md) still show errors
about two orders of magnitude above CPU rounding of a BF16 high term
and its BF16 remainder. A synthetic integer experiment in
[tp_alignment.py](../tt/tp_alignment.py) suggests alignment of HiFi4
products to a shared exponent. A CPU sweep on every eighth row starting
at row 1 and every 101st output starting at output 13 probes this
hypothesis. It assumes K16 groups, 6 and 4 high fraction bits, alignment
of the high product to a 10-bit fraction at the maximum sum of input
exponents, and further shifts by 4, 6 and 10 bits for the three lower
phases. The high-phase rule passed dedicated integer tests. The other
phase rules are estimates. Each FP32 teacher activation is rounded to
the grid shown, stored in BF16, and the BF16 remainder product is
added. A face grid uses spacing 2^(largest input exponent in its K16
group minus b). The numbers are predicted relative L2 projection errors
including the quantization of both terms and the estimated FPU effects.

| Grid | Layer 0 | Layer 2 | Layer 32 |
|---|---:|---:|---:|
| BF16 |0.00027752|0.00035096|0.00026241|
| Face b=2 |0.00011821|0.00016557|0.00016792|
| Face b=3 |0.00009737|0.00014733|0.00013009|
| Face b=4 |0.00011828|0.00019347|0.00014404|

The BF16 predictions exceed the observed errors of 0.0002037 and
0.0002414 in the first two layers. The purpose of these estimates is
to select trials. Lowering per-element precision alone gave little
improvement. The first sweep ran 17 s and the expanded sweep 40 s
at nice 18 on two threads. CPU estimate 0.02 h, elapsed 0.016 h.
The command below reproduces the expanded sweep. The shared-grid
device control also measures a one-hot matrix with exactly one
nonzero product per output, eliminating alignment as a confounder.

```sh
nice -n 18 python -u -m "$R.face_alignment" "$W" "$D/short.pt"
```

#### Full-prefix recovery and suffix controls

The eight-thread low-priority recovery began on December 27
at 03:25:57 UTC. It preserved full-row FP32 outputs of layers
0–4, all K and V rows of layer 5, the last 4,096 post-attention
rows of layer 5 and the last 16,384 post-block rows of layers
42–51. The early run took 2,146.40 s. The tail used the prior
full layer 42 checkpoint, verified its token IDs against the
original teacher and ran every remaining layer from position 0.
The preceding three layer times projected completion at 06:08:30
UTC, 2.71 h total. Layer 51 finished after 9,797.75 s. At
06:09:23 UTC, 2.72 h after starting, the regenerated logits for
all 385 predictor rows agreed exactly with the original 1M teacher.
Maximum absolute difference was zero. On the 351 scored rows
both KL values were zero and all top choices matched. This checks
the CPU recovery path only.

For higher precision caches, `max_reconstruct.py` reads any
available `k_low` and `v_low` terms in the prefix before running
FP32 attention. This models the stored values. Device arithmetic
can omit products between two low terms. The new suffix K and V
are generated in FP32 for every comparison. A permuted three-page
test at 03a7a092576 checked the combined K representation. The
extension at de17b5d5c32 tested all four high and high-plus-low
combinations for K and V against explicit prefix additions.
All 524,288 outputs per combination agreed bit for bit. The two
changes and CPU checks used about 0.01 h each, estimated 0.02 h
each. Final test runtime 2.36 s on one thread.

#### Vocabulary precision at maximum context

`reference.max_head` begins from the exact final residuals. Every
input and output row is aligned to the 1M trajectory. The original
385 full-vocabulary reference rows match bit for bit before any
rounding. The model's full-precision head weights are all exactly
representable in BF16, checked before the controls. The mixed head
uses those original values for the first 2,048 entries in each
rank of 32,768 vocabulary columns and applies the tested CPU
BFP8_B converter to the rest. The RMS column indicates the storage
of the normalized operand after FP32 normalization. For a centered
pack the scorer receives 20 + BF16(logit − 20).

```sh
nice -n 18 python -m "$R.max_head" "$W" "$D/max.pt" "$D/all-boundaries/51.pt" --check-teacher
```

| RMS output | Matrix | Logit pack | Top choice /351 | KL mean | KL p95 |
|---|---|---|---:|---:|---:|
|FP32|BF16|FP32|351|0.00000000|0.00000000|
|FP32|BF16|Centered BF16|351|0.00001663|0.00009679|
|BF16|BF16|FP32|351|0.00000261|0.00000919|
|BF16|BF16|BF16|342|0.00024031|0.00076481|
|BF16|BF16|Centered BF16|350|0.00001892|0.00010651|
|BF16|BFP8_B|Centered BF16|344|0.00016733|0.00047870|
|BF16|Mixed|FP32|351|0.00003086|0.00020223|
|BF16|Mixed|BF16|342|0.00026601|0.00077308|
|BF16|Mixed|Centered BF16|350|0.00004671|0.00029539|

These CPU controls use FP32 accumulation. Device dot-product
alignment and normalizer approximations are excluded. On matched
teacher inputs, uniform BF16 after centering saves 0.00002779
mean KL and 0.00018888 p95 KL over mixed, with equal top-choice
agreement. The extra per-chip read is 77,414,400 bytes, or
151.2 µs per step at 512 GB/s. Recovering these errors alone is
unlikely to compensate for the discrepancy already present at
the input to the head. The result is conditional on the exact
states and does not bound errors on other incoming states.

Estimated 0.06 h implementation and 0.02 h CPU. Implementation
took about 0.01 h, followed by 39.35 s at nice 18 on one CPU
thread, December 27 06:10:51–06:11:31 UTC. Peak RSS 4.63 GiB.

The paired control below uses the actual device final residuals
at 8df9c01ca0f. That run used the mixed vocabulary with no
centering. The subsequent 5d6dc37f56d maximum-context capture
aborted inside nanobind in the observed decode loop before saving
the final residuals. The paired controls therefore describe the
earlier trajectory.

```sh
nice -n 18 python -m "$R.max_head" "$W" "$D/max.pt" "$MAX_CAPTURE/residual-51.pt" \
    --observed "$MAX_CAPTURE/observed.pt" --observed-center 0
```

| Output on fixed 8df9c01ca0f states | Top choice /351 | KL mean | KL p95 |
|---|---:|---:|---:|
|FP32|307|0.04367467|0.20233034|
|BF16, centered|307|0.04368537|0.20333711|
|Mixed, centered|307|0.04376224|0.20318645|
|Mixed, raw|306|0.04410049|0.20157712|
|Observed device, raw|306|0.04409841|0.20152315|

Metrics above always use the original FP32 teacher and mask.
Comparing the two raw mixed outputs to each other, all 351 top
choices agreed and 41,944,122 of 50,462,720 logit values agreed
exactly. The largest absolute discrepancy was 0.125. This control
also gives little reason to expect a large gain from increasing
vocabulary weight precision. The paired test took 33.52 s on one
thread, estimated 0.02 h. Implementation and analysis took 0.02 h
during delayed device checks on December 27 06:44–06:48 UTC.

#### Inherited Mamba errors at the final positions

The two `state-*.pt` sets come from device runs 8df9c01ca0f
(03:46:57 UTC) and 5d6dc37f56d (06:30:57 UTC). Both recorded all
23 histories and states before position 1,032,192. The latter
run aborted after 32 observed decode rows while constructing a
collective descriptor. Its boundary snapshots had already been
written. The isolated calculation needs only these snapshots and
the original CPU per-layer suffixes. It uses no unfinished logits
or hidden observations from that job.

Each layer in the table starts with the device convolution history
and recurrent state, then receives all 16,384 exact FP32 input rows
from the complete CPU trajectory. The reference for that block's
output is its saved FP32 suffix. The error thus includes the effect
of every discrepancy up to the boundary that reached that block's
stored state. It excludes propagation of fresh upstream errors after
the boundary. Branch error divides the output difference by the
reference change across the block. Residual error divides by the
complete output. Retained heads have more than 35% of their initial
state remaining after 16,384 steps, based on the summed log decay
using the exact FP32 inputs.

| Layer | Capture | Retained heads | Maximum retention | First 4096 branch | 16384 branch | Last 385 branch | Last 385 residual |
|---:|---|---:|---:|---:|---:|---:|---:|
|0|5d6dc37f56d|2|0.48798|0.0000244|0.0000175|0.0000096|0.0000080|
|0|8df9c01ca0f|2|0.48798|0.0006293|0.0004674|0.0002809|0.0002322|
|2|5d6dc37f56d|4|0.78874|0.0000648|0.0000545|0.0000428|0.0000260|
|2|8df9c01ca0f|4|0.78874|0.0008097|0.0005900|0.0003778|0.0002295|
|4|5d6dc37f56d|8|0.99998|0.0000528|0.0000368|0.0000275|0.0000216|
|4|8df9c01ca0f|8|0.99998|0.0007802|0.0007070|0.0006371|0.0004997|
|44|5d6dc37f56d|23|0.99120|0.0018999|0.0018421|0.0017642|0.0011152|
|44|8df9c01ca0f|23|0.99120|0.0121733|0.0120121|0.0115672|0.0073121|
|46|5d6dc37f56d|25|0.99996|0.0045661|0.0042309|0.0040529|0.0011494|
|46|8df9c01ca0f|25|0.99996|0.0289634|0.0277898|0.0272514|0.0077285|
|48|5d6dc37f56d|21|0.99768|0.0074909|0.0071342|0.0065744|0.0029002|
|48|8df9c01ca0f|21|0.99768|0.0460388|0.0437277|0.0398468|0.0175779|
|50|5d6dc37f56d|12|0.99957|0.0017533|0.0015345|0.0013478|0.0005431|
|50|8df9c01ca0f|12|0.99957|0.0176760|0.0167140|0.0148763|0.0059944|

The strongest carry effect in the later capture is at layer 48,
with relative error 0.0029002 on the residual. The largest error
in the first three Mamba layers is 0.0000260. Layer 4 preserves
up to 99.998% of a head's initial state across the segment. All
seven final-window residual errors decreased relative to the older
capture. Earlier-layer changes affect the incoming state, so the
difference cannot be assigned to a single kernel.

```sh
R=models.autoports.nemotron_cascade.reference
OLD=/tmp/nemotron-cascade-qb2/20261227-034657-8df9c01ca0f
NEW=/tmp/nemotron-cascade-qb2/20261227-063057-5d6dc37f56d
EXACT=/tmp/cascade-reference/max-diag/exact
nice -n 18 python -m "$R.max_inherited" "$W" "$EXACT" "$NEW" "$OLD"
nice -n 18 python -m "$R.max_inherited" "$W" "$EXACT" "$NEW" --tail "$D/max.pt"
```

The two-capture isolated run took 281 s, one CPU thread at nice 18,
2.48 GiB peak RSS. Estimate 4–6 min. The chained tail uses a single
exact post-42 input followed by layers 43 to 51 in FP32, retaining
the four recorded Mamba states at the initial boundary. It keeps
the original score mask and all 385 full-vocabulary rows.

With only the four 5d6dc37f56d histories and states transferred at
the 16K boundary, the resulting FP32 tail scored 346/351 with
KL mean 0.00041321 and p95 0.00041387. The final 385 rows'
relative residual errors at layers 43–51 were 0, 0.001115,
0.004550, 0.004503, 0.005118, 0.005087, 0.014424, 0.012993
and 0.018143. The largest changes occurred in the intervening
expert blocks even with FP32 operations. These conditional errors
are much smaller than the full replay discrepancy. They cannot be
subtracted from end-to-end KL because of nonlinear propagation.

The chained test took 251.53 s at nice 18 on one thread, including
checkpoint loads, with 20.11 GiB peak RSS while using the expert
matrices. This exceeded the preliminary estimate of 2–3 min.
Control implementation, analysis and documentation took about
0.04 h during the device queue on December 27 06:52–07:02 UTC.

### Million-token early key diagnosis

[The early key and routing analysis](MAX_KEY_DRIFT.md) follows
the 12 largest KL rows from the 8e6d1a0e208 sample through
the complete 269cf256a5a cache and the first 32,768 hidden
rows. It includes conditional effects of earlier K and V,
the layer 1 near-tie screen, clipping bounds, commands and
timings. The selected rows are diagnostic only.

[The full context study](MAX_CONTEXT.md) covers all 351 scored
rows, all six attention layers and all 23 recurrent histories.
It includes the thread-count discrepancy during state recovery,
the unchanged check and corrected replay, individual K, V and
state substitutions, downstream amplification and full commands.
