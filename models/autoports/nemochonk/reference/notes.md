# NemoChonk Nano CPU reference log

The reference uses the snapshot named in the run spec. No Transformers model implementation or config.json ships with it. I implemented the fp32 equations in PyTorch based on params.json, the consolidated safetensors and [Mistral's model source at 16916ca8](https://github.com/mistral/Mistral5-NemoChonk-Preview/tree/16916ca8d880553d3fa46e40715654c1b6d2f2c3/vllm/models/mistral/mistral_large5/nvidia). The fp32 baseline upcasts BF16 directly, unpacks the already quantized MXFP4 routed expert weights and avoids deployment-time requantization of activations, weights, indexer or KV cache. The scope is text inference with no speculative draft head.

|Attempt on Dec 18 UTC|Estimate (agent h)|Actual (agent h)|Result|
|---|---:|---:|---|
|01:12:20 inspect checkpoint, reconcile equations|0.15|0.04|72 sublayers with three residual streams. GDP uses 3 updates after each decay. Shortcut MoE reads the block input. DSA selects up to 2048 causal tokens.|
|01:14:50 implement CPU reference, validate and generate short data|0.6|0.05|Using 8 CPU threads.|

Short generation finished at 01:17:41 in 20.18 s (0.0056 h CPU wall, implementation plus generation 0.05 agent h). Native helpers vs direct PyTorch were bit-identical on E2M1 unpacking and within 1.2e-7 max absolute difference on a 100-token GDP state. The short logits predict 65.90% of the 481 available non-tool observed next tokens, NLL 2.016 nats per token. This is a smoke test against a fixed text, not a TT accuracy measurement.

Estimated 32768 + 512-token fp32 generation is 0.3 h CPU wall (roughly 400 TFLOP projection work at 0.6 TFLOP/s, plus irregular indexing and recurrence). Trace capture is disabled to avoid writing ~240 GiB. Started 01:17:55 UTC.

## Reproduce the reference

From this directory using the checkout's Python environment and HF_HOME:

```bash
mkdir -p _local
g++ -O3 -march=native -fopenmp -shared -fPIC native.cpp -o _local/native.so
export MKL_NUM_THREADS=8 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
python fp32.py
python check.py --short
nice -n 10 python fp32.py --prefix-length 32768
nice -n 10 python stream.py --bench
nice -n 10 python stream.py
```

Each output directory must be new. Use --output to choose a different one. The native helpers are optional for short tests. The longest run streams 16384 tokens at a time, reusing one 36 GiB tensor of wide residuals, carrying three causal-convolution inputs and the recurrent state between chunks, or concatenating the sparse-attention keys, values and index keys. It saves one restart point at the end of each expensive sparse block. Use --resume to continue an interrupted run at the last completed sparse block, keeping the same code, checkpoint and text.

The short directory contains tokens.pt with input_ids, score_mask and layer_NN.pt for each mixer index NN in params.json. The latter contains input, post_attention and output (tokens × 3 × 3072), normalized inputs, raw outputs and routing information where applicable. For GDP, state has shape [24,64,128]. Long directories omit those large per-layer traces. Each logits.pt contains positions (0-based after consuming the input at that index) and logits (512 × 262144). The default 1M test puts the 512 rows at the end of the 1048576-token limit.

Collect full pre-sampling served logits with positions on these exact input_ids into a torch file with matching positions and logits plus input_ids. Run `python score.py _local/short candidate.pt` or use _local/long_32768 or _local/long_1048064. The mask excludes logits predicting tool-result tokens, leaving 482 scorable positions in all three cases. KL uses natural logarithms, fp32 reference distribution first. The short self-comparison produced zero KL and 100% top-1 across 482 positions. Masking and KL orientation passed a two-class unit test. The long context prefix includes source excerpts pinned to bringup-base. The teacher-forced conversation is synthetic reasoning and code with one tool call. It is independent of any evaluation question.

## Long positions

32768 + 512 ran in 865.80 s (0.241 h), completing around 01:32:25 UTC. Against observed non-tool tokens, the reference had top-1 hit rate 67.36% and NLL 1.8896 over 481 positions with a known target. The complete 512-position logits and mask are ready for TT comparisons.

Planning the 1M stream and the short-score utility took approximately 0.09 agent h across 01:18–01:33 UTC, excluding overlapping GDP kernel work. Compared with the corresponding unchunked short goldens, chunks of 1, 2 and 62 positions through mixers 0, 5 and 7 yielded maximum relative L2 error 2.36e-7. The DSA path on 2181 tokens split into [1048,951,122,60] produced matching sparse index sets and relative L2 error 1.18e-7. A validation invocation during pre-commit temporarily saw the previous version of fp32.py and lacked the Carry class. Validation passed after the commit hook restored the working copy.

At half the full context length, a probe of 512 query rows took 1.812, 1.764 and 1.696 s for indexer groups of 64, 128 and 256. At group size 256 that projects to 7.72 h for the eight sparse layers. The sparse MQA step took 0.480 s for those query rows, projecting to 2.19 h. Including the GDP blocks and feed-forwards, estimated total is ~16 h wall. The 1M run started 01:33:26 UTC on eight CPU threads at nice 10 with a 48 GiB headroom check per chunk.

## GDP projection sensitivity

The short CPU-only tests below use the same reference arithmetic after rounding the chosen matrices to BFP8_B. Run `python precision.py` from this directory for all GDP input projections. Add `--both` for the output matrices as well, or `--first 7` to preserve the first three GDP layers. The 16-value groups span output channels and place the beta, decay and gate weights in shared groups as in the packed DRAM layout. These are estimates against the original fp32 reference. Changes to TT precision still require separate device and service checks.

| BFP8_B weights | Masked count | KL mean | KL p95 | Top-1 | Generation time |
|---|---:|---:|---:|---:|---:|
| Both projections | 482 | 0.0059715 | 0.0062816 | 98.13% | 132.32 s |
| Input projection | 482 | 0.0010663 | 0.0032503 | 98.34% | 119.60 s |
| Input from mixer 7 | 482 | 0.0008206 | 0.0025130 | 98.96% | 142.18 s |

Two positions (214 and 49) contributed about 77% of total KL in the both-projections trial. The up-only option reduces the weight traffic by nearly as much and leaves more precision margin. The first two trials used a local wrapper around the reference GDP function. The saved equivalent Checkpoint subclass ran the third. Estimated planning time was 0.1 h and elapsed agent time through the three CPU trials was 0.14 h, overlapping decoder work. Each trial ran with two CPU threads while the 1M stream continued.

### Isolated projection tests

Run `python gdp_sensitivity.py` to measure one projection group at a time with fixed fp32 layer inputs. The following are rms values over the 32 layers of relative L2 norms against the saved fp32 traces. Estimated 0.08 h, elapsed 0.04 h including the first two-thread run.

| Weights rounded to BFP8_B | Attention update | Recurrent state |
|---|---:|---:|
| Q | .001756 | <.000001 |
| K | .001696 | .003067 |
| V | .003646 | .002941 |
| Beta | .000986 | .000992 |
| Decay | .000666 | .000966 |
| Gate | .002054 | <.000001 |
| All six | .004981 | .004458 |

The V projection produces 54% of the squared update error on its own. Reducing one shared exponent step wherever it decreased weight L2 error reduced V weight error by ~0.5%, so the clipping idea was dropped. The first mixed test preserved six groups of 160 columns per device, at worker indices 3,8,13,18,23,28, reducing CPU-estimated mean KL to .00086245, p95 .00320457 and raising top-1 to 98.96%. This took 136.45 s. Preserving two more groups imposes no extra traffic on the busiest DRAM banks. Run `python precision.py --protect-v` for the corresponding eight-worker version.

The eight-worker run took 134.24 s. CPU-estimated mean KL .00071707, p95 .00182194 and top-1 98.76% over 482 tokens. Relative to input-only BFP8_B, mean and p95 decreased 33% and 44%. A synthetic ordinal test restored the original 160-column slices exactly for all 128 chip/bank/worker assignments.

### Local BF16 rounding costs in GDP, 05:42–05:56 UTC

Run `python gdp_rounding.py` after generating the short fp32 layers. The script starts each of 32 GDP layers from its fp32 input and computes the relative L2 error of the update, isolating each BF16 rounding operation. The baseline update reproduces the corresponding fp32 golden within 2e-6 relative error on every layer. An independent repeat exactly reproduced all printed per-layer metrics in 96.55 s with two CPU threads. Estimated 0.20 h, elapsed 0.23 h including other work.

| Rounded values | RMS of layer-relative errors |
|---|---:|
| Input | .000981 |
| Q and K | .001182 |
| V | .001470 |
| Beta and decay | .000341 |
| Gate | .001721 |
| All input projections | .002575 |
| Gated activation | .001821 |
| Four local output projections | .001828 |
| All sites | .003773 |

After writing these perturbed updates into fp32 residuals, the contribution was .001214 RMS. The largest contributions were layers 0 (.00249), 34 (.00223), 32 (.00208), 70 (.00190) and 29 (.00186). Separately rounding the clean residual to BF16 gave .001659 RMS. This sensitivity test does not estimate whole-model KL or the error from device reciprocal, recurrence or sparse selection.

## 1M timing update at 06:31 UTC

Through the second sparse mixer and its MoE, elapsed time was 17871 s on eight threads. The sparse mixer pairs took 6011 and 7952 s. Remaining work is six sparse mixer pairs plus eighteen GDP+MoE, six GDP-only and two GDP+dense pairs. Applying the measured averages with 67 s per checkpoint gives approximately 18 h remaining, or 00:30 UTC on Dec 19 with an uncertainty of ~3 h due to other CPU work.

## TF32 source sensitivity, 07:03–07:06 UTC

Ran gdp_sources.py on two CPU threads for layers 0, 32, 34 and 70 with the same BF16 inputs and BF16 projections for every comparison. This estimates a subset of the numerical effects in the eight-token recurrence. The baseline is the sequential FP32 recurrence after those projections. PyTorch implements the nonlinear functions, and this simulation excludes final BF16 packing, mixed-precision matmul accumulation details and downstream projections. It models 19-bit source truncation as in models/demos/blackhole/qwen38_flash_next/ttnn/fused/gdn_rows_reference.py. Elapsed ~0.05 h including the probe implementation.

| 19-bit source model | Gated output relative RMS | State relative RMS |
|---|---:|---:|
| No truncation, affine vs sequential FP32 | .0000004 | .0000008 |
| Truncate all modeled sites | .0018132 | .0014982 |
| Round normalized QK and triangular solve to nearest | .0012018 | .0011246 |
| Round activations and normalization to nearest | .0010295 | .0009650 |
| Round both and the decayed inverse to nearest | .0007928 | .0007153 |
| Round every modeled site to nearest | .0006348 | .0004703 |

Values are the root mean square of four layer-relative L2 errors. The largest individual improvements to gated output when restoring one site to FP32 were Gram and its triangular solve (.001408), QK normalization (.001473) and the final gate multiplication (.001588). These are estimates to select device trials and do not establish a change in KL.

### 07:21 UTC, compare rounded source operands across 32 GDP layers

CPU budget 0.04 h, two threads. Actual 0.05 h for two runs ending 07:24. Run gdp_compare.py in the reference directory after generating short layer goldens. For 512 positions, propagate state independently in each of four simulations. Use the same rounded BF16 normalized input, projections, TP4 partials and output residual. Layer inputs always come from fp32 goldens. Compact uses an ordered triangular solve within each row. Its truncation control preserves the exact sigmoid result, as compact CB26 unpacks FP32 directly to DST. Prompt uses eight-row blocks. Both use PyTorch nonlinear functions and full fp32 sums, so this experiment estimates the local effect of source rounding, excluding device SFPU and input normalization differences.

| RMS of 32 relative errors | State | Update | Residual |
| --- | ---: | ---: | ---: |
| Compact truncation | .0022639 | .0046292 | .0026847 |
| Compact nearest | .0020689 | .0042033 | .0026286 |
| Prompt truncation | .0025018 | .0046091 | .0026810 |
| Prompt nearest | .0021353 | .0042102 | .0026269 |

Prompt nearest reduced all three metrics on each layer. Largest update reduction was 17.54% at layer 52 and largest residual reduction was 5.46% at layer 32. Compact reduced each metric on 31 of 32 layers. Compact state error rose 1.38% on layer 43. Layer 70 update and residual errors rose 1.74% and 0.50% in simulation. The one-token device comparison with the same starting states in 1797578644 vs 1797577990 measured improvements at all three tested layers including 70, which tests four positions without the full error history of 512 decode steps.

At 07:23 UTC the 1M CPU reference was processing layer 18 through 606208 positions with 20973 s elapsed. The last checkpoint at layer 12 remains available. Project completion around 00:30 UTC on Dec 19, with ±3 h uncertainty from CPU contention and high-context routing.

At 09:15 UTC the 1M CPU reference was processing layer 21 through 933888 positions, with 5516.57 s on this layer and 27389.90 s total. Prior sparse blocks 5 and 12 took 6010.88 and 7952.49 s in all, of which 4927.68 and 6454.83 s were spent reaching the same position. Estimate another 1.3 ks on 21, five sparse blocks at ~7.4 ks each, 22 other blocks and checkpoints at ~20 ks combined. This suggests completion around 01:30 UTC Dec 19 ±3 h. The last completed checkpoint is at 12. The file is 36 GiB plus metadata, replaced atomically after each sparse block, requiring room for both copies during a save.

### 09:56 UTC, 1M recurrent checkpoints

The running million-token reference writes an atomic restart point after each sparse block. While its last completed block was layer 21, replay GDP layer 23 directly from this input. Then replay GDP layer 0 directly from the token embeddings. Each pass reads the actual 1M-token prompt and runs one FP32 mixer without its FFN. Use one extra CPU thread at nice 10, chunks of 8192 tokens and 48 GiB headroom checks. Estimate 0.11 h implementation and 65 minutes CPU total. With 1.7 TiB free retain a separate 18 GiB of BF16 inputs for independent TT layer 23 replay. Opening saved.pt with mmap keeps the earlier checkpoint readable across subsequent atomic replacements. No changes to the source reference or its outputs.

From reference/ run `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 nice -n 10 python carry.py _local/long_1048064 _local/long_carry --checkpoint 21` while that restart point exists. Omit --checkpoint to regenerate layer 0 alone at any time, with a new output directory. Validate carries at 32768, 262144, 524288, 1046528, 1048064 and 1048576 tokens. The last two are immediately before and after the 512-token teacher-forced answer segment. Running the same recovery with `_local/short <new_directory> --ends 128 512 --chunk 64` matched the unchunked FP32 layer 0 state within 1.90e−7 relative error, and the final update within 7.89e−8.

The isolated device job `tt.gdp.check_carry <carry_directory> --layers 23 0` reads the embedding or saved BF16 residuals in 2048-row pieces and compares state, convolution history and last-row update at each checkpoint. The teacher checker accepts `--carry-dir <carry_directory>` to print errors from the live request's physical state lane on the same tokens. These observations are diagnostic. The official KL and top-1 measures use the served logits. The isolated layer includes BF16 input rounding and projection effects and excludes propagated error from preceding layers. The teacher measurement includes that error and the real transition from prefill to decode.

The 1M isolated probes finished at 11:04 UTC. One additional CPU thread took 1955.71 s for layer 23 and 2125.70 s for layer 0, or 1.13 h in total vs the estimated 1.08 h. Each produced six finite state, history and update checkpoints. The separate input replay ends at the full 1048576 tokens without changing the reference's restart point.

In isolated job 1797590837 at 3e53171bcc, layer 23 measured state relative L2 of .003067, .003059, .002976, .002818, .002860 and .003272 at the six lengths above. Its worst individual head relative error across all points was .004153. At the final position, history and update errors were .002017 and .006124. These isolated measurements show no sustained growth with position on this layer.

Job 1797593833 at 9cf239b1e1 gave layer 0 state relative errors of .003212, .002822, .002867, .002954, .003070 and .002904, respectively. The highest per-head error was .007292 at 1048064 tokens. At the final position, history and update relative errors were .002098 and .003878. As with layer 23, the final error was within the range observed at shorter contexts.

### 20:20 UTC, independent 32K stream validation

Before using the 1M logits, compare the same streaming implementation at 32768 + 512 tokens with the unchunked FP32 reference. One SCHED_IDLE thread ran the 16384-row chunks from 18:17 to 20:19 UTC, 7337.28 s (2.04 h vs estimated 1.0–1.4 h). Equivalent commands with a fresh destination are

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
chrt -i 0 ionice -c3 nice -n 19 python stream.py --threads 1 --chunk-size 16384 --prefix-length 32768 --output _local/check_stream
python score.py _local/long_32768 _local/check_stream/logits.pt
```

The original eight-thread reference and one-thread replay differed by KL mean 0.000017974 and p95 0.000053492 over 482 masked positions. Top-1 matched on 480/482. Positions 32928 and 33133 swapped their two leading tokens, whose original logit margins were .000437 and .046122. Over all 512 positions the mean was .000017349 and p95 .000052170. This comparison changes both thread count and chunk boundaries.

Across the 512 suffix rows, residual relative L2 rose from 2.25e-7 at layer 5 to .000121 at layer 30 and .006378 at layer 48. The 1M run uses the same chunk length with eight threads. At layer 48 its first 16384 positions and the one-thread replay differed by .014407 residual relative L2. Retain that 576 MiB prefix in isolated scratch for a same-thread check once the 1M run finishes.

### 22:53 UTC, million-token reference and prefix replay

The 1048576-token stream, started at 01:33 UTC, finished at 22:46 UTC in 76357.09 s (21.21 h). All 40 mixer blocks finished with finite outputs, with 51674.35 s spent on the eight sparse-attention blocks including their FFNs. The last atomic restart point is the residual after layer 64. The final file at `_local/long_1048064/logits.pt` contains 512 × 262144 finite FP32 scores at absolute positions 1048064 through 1048575. Suffix tokens and score mask match the 32K test exactly. Scoring against itself yielded zero KL and identical top-1 predictions over 482 positions in four buckets of 128, 98, 128 and 128. Of the 481 scored positions with a known next token, the reference predicted 330 correctly (68.61%), mean NLL 1.49997.

For the same-prefix control, save a clone of `saved["residual"][:16384]` while `saved["index"] == 48`. In a new process with eight CPU threads, load those first 16384 token IDs, initialize their embedding on three residual streams and evaluate `block` with a fresh `Carry(16384)` at every mixer through layer 48. Running at idle priority took 388.70 s against an estimate of 450 s. All 150994944 FP32 elements matched the million-token run bit for bit. This isolates the prior layer-48 first-chunk discrepancy to thread-dependent CPU arithmetic. For repeatability use eight threads and the original 16384-token streaming size.

### 245760 positions, bounded host memory

The conversation comparison uses the same masked suffix after 245248 tokens. The worker in panels.py is a separate traversal of fp32.block. A 16384-row panel is advanced through a group ending on a sparse mixer, then stored as FP32 in a temporary shared file. The next panel uses each layer's own causal state. The final group may end with GDP. Positional reads from the installed safetensors library avoid large private mappings. The worker limits data allocations to 24 GiB, waits for that budget plus 48 GiB of headroom to start, and checks the latter before each block. Use a fresh output directory with space for the 8.44 GiB file and final teacher logits.

From the reference directory, verify the short run and launch the longer one with the following commands.

```bash
chrt -i 0 ionice -c3 nice -n 19 python -B panels.py _local/panel_check --threads 8 --prefix-length 0 --verify _local/short
chrt -i 0 ionice -c3 nice -n 19 python -B panels.py _local/long_245248 --threads 5 --prefix-length 245248
```

Short verification requires equal inputs and masks, identical output tensors at every block, exact panel round trips and identical positions and logits. The first run took 34.55 s inside the worker.
