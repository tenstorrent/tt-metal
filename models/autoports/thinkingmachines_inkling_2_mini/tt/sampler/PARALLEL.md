# Filtered sampler parallelization

At 16:48 UTC the serial filter spent 60.76/67.73 ms with one row per pack RISC, iterating over all 200,058 logits for each radix digit. Estimate 0.25 h for the first distributed implementation and test.

Keep the existing gather of 704 logits per stripe so every chip sees all active vocabulary entries. The B1 kernel splits one row across 72 workers. At B16 each rank handles four rows, with 18 workers per row. The maximum per-worker stripe length falls from 200,064 to 2,816 (B1) or 11,136 (B16). Ideal arithmetic scaling from the serial measurement suggests 0.84 ms or 3.76 ms respectively, plus the gather and synchronization. Separate maximum and cutoff messages avoid transmitting any float reductions out of order. At most nine exchanges of 2,048 bytes per worker feed a leader that accumulates integer histograms and returns a shared threshold. At B1 full histogram traffic into one leader is at most 1.33 MB.

First exchange the per-stripe maxima. Run four count passes if k is bounded, then compute relative masses once and run four mass passes for p below one. The leader picks one byte of the ordered FP32 key per pass. On the last pass it divides the remaining count or mass among stripes in increasing token order so exact ties retain the lowest IDs. Apply the same per-token random draw to the survivors. The final TP4 exchange and last-token write reuse the unfiltered path.

At 8695013240e the same CPU reference and all masking, tie, replay and seed probes passed. Filtered B1/B16 took 4.712/5.219 ms, versus 60.76/67.73 ms serial. Full-distribution B1/B16 took 71.397/530.917 µs. Elapsed 0.18 h. Estimate 0.10 h to repeat the async integration probe. At 18770b69b54 with INKLING_FILTER_PARALLEL=1 all async cases passed with the trace tracker, including delayed reads, movement between buckets, host transitions and reseeding. Elapsed 0.116 h including the queue.

## Optional smaller batches

Estimate 0.12 h from 17:19:59 UTC for sampler configuration, probes and offline compiler checks. The generator chooses which plans to allocate. The async adapter selects the smallest allocated size that fits the number of active rows. With the usual two plans that is 1 or 16. The optional 2, 4 and 8 plans retain 16 metadata slots and 32 ID slots, and transfer only the valid number of contiguous 128-byte vote slots through the sampler's fabric connection.

Each filtered row uses 72 workers at B2 or B4, 36 at B8 and 18 at B16. Two ranks process each B2 row independently, using identical full-vocabulary data, absolute positions and seeds. The max reduction sees duplicate candidates with the same score and ID. At B4 each rank owns one row and at B8 each rank owns two. The 2,816/5,568/11,136 element stripe lengths round up to multiples of 64. At full batch the largest stripe needs 44,544 bytes for logits and 89,088 bytes for masses, within the existing 11 and 22 FP32 tile buffers. The default B1 and B16 use the original compiled row mapping.

The CPU geometry check is `python_env/bin/python models/autoports/thinkingmachines_inkling_2_mini/tt/sampler/shapes.py`. The additional offline DM and TRISC compiler checks use the existing frozen command lines for parallel.cpp and the new shape defines. Verify seed invariance and timings with the probe module's `--rows 1 2 4 8 16` and mixed active row counts with integration_probe's `--buckets 1 2 4 8 16` through the job runner with INKLING_FILTER_PARALLEL=1. These probes require the matching decoder Plan API and Fabric constructor accepting intermediate row counts.

At b248ff36a1a the CPU geometry and 15 offline compilations passed in 0.045 h. The device probe took 0.23 h including queue time and stopped at the first B2 filtered run. B2 full sampling passed at 72.96 µs. The watchdog captured 36 of 72 arrivals in semaphore 0 on the first leader at histogram round one. The partial-shape defines were passed to the data movement descriptors but omitted from the compute descriptor. Consequently only the first two 18-worker groups produced histograms for active rows, while the writer awaited all 72. The runner performed its automatic reset. Estimate 0.10 h to share the flags and repeat the exact comparison.

## Penalty feasibility

Keep supports_device_penalties false. The pinned plugin's model_runner.py routes a whole penalized batch to host sampling and rebuilds padded INT32 prompt and committed-output histories every decode step. async_decode.py steady_decode_scheduler_invariants_met also rejects overlap on any such batch, even if the adapter advertises device penalties. At B16 the current host route reads 12,803,712 bytes of logits across the four ranks per step. Input histories are still copied on the CPU under either route. Only the API suite requests penalties in the targeted workload.

If the workload changes, first benchmark the host phase. A device version could keep one packed word per token and active row with the high bit for prompt membership and the low 31 bits for the generated count. Shard exactly like the logits for 16 × 50,016 × 4 = 3,201,024 bytes per chip. On initial decode and every transition, rebuild from the plugin's prompt_tokens and output_tokens in current active-slot order, stripping -1 padding. Include the first token sampled on the host after prefill. On resident steps update the count for each new sampled ID once on its owning rank. A page-only refresh leaves counts unchanged. A preemption, slot remap, batch change, host transition or resumed suffix requires an authoritative rebuild. Verify generated history lengths against the committed input before applying the optimization.

For each vocabulary stripe, repetition applies to IDs seen in either history. Divide positive logits by the repetition factor and multiply negative ones. Then subtract frequency times generated count and finally presence for a nonzero generated count. Use FP32 in the same order as pinned vLLM. Leave neutral rows untouched. Apply before greedy comparison, top-k, top-p or the full-distribution Gumbel race. A separate preprocessing pass would read logits and counts and write logits for roughly 9.60 MB/chip at B16, at least 18.8 µs of DRAM per step at 512 GB/s. It would need a separate output or a guard against applying penalties twice on replay. Test mixed neutral rows, signed penalties, repeated prompt-only versus generated IDs, identical seeds, host/device transitions and long histories against the existing host sampler before considering a serving change.

## Smaller batch validation

At b245b224947 the repeated comparison with INKLING_FILTER_PARALLEL=1 passed in 25.3 seconds (0.21 h including the fix and queue). CPU comparisons, eager execution, traces, exact ties, padding, movement, mixed control values and unseeded requests passed. With 16 repeats the replay times in µs were as follows.

| Active | Full | Filtered |
| ---: | ---: | ---: |
| 1 | 71.451 | 4,705.931 |
| 2 | 76.578 | 4,776.213 |
| 4 | 120.238 | 4,974.498 |
| 8 | 252.141 | 4,092.315 |
| 16 | 536.039 | 5,208.007 |

Estimated 0.05 h for integration_probe --buckets 1 2 4 8 16. At b245b224947 it passed in 15.3 seconds (0.14 h with queue). The three delayed outputs, token feedback, page-only refresh, host transition and reseeding passed. Active counts 2, 3, 4, 5, 8, 9, 16, 7 and 1 selected the expected buckets with both k=0 and k=64. This check uses fixed logits.

## Optional full-distribution experiment

Estimate 0.14 h from 18:07:20 UTC plus queue. The eval recipe uses temperature 1, top_k 0 and top_p 1 for GPQA, SWE and Pi. The only explicit top_k in TTI 024254b3ab is 1, handled by argmax. Its explicit top_p=0.01 triggers filtering. On the a767dbbaff server the 602.68 s TTI run counted 6,058 host, 2,891 full and 8 filtered decode batches. Even eliminating 5.21 ms per filtered batch would save under 42 ms, or 0.007%. The three speed tests together counted 635 full, zero filtered and zero host batches. Focus on unrestricted draws. At 536 µs for a mixed B16 versus 50.7 ms for the short decoder, expect less than 1% end-to-end gain. The all-stochastic baseline needs a separate timing.

The offline screen.py probe substitutes screen.cpp only inside its own sample calls. For each 704-token stripe, draw the same Philox words and approximate -log(u) by linear interpolation between adjacent powers of two. The result q is above -log(u) by at most 0.060 on each octave in real arithmetic. For u at most 0.5, the difference between -log(u) and -log(-log(1-u)) is at most log(2 log 2) = 0.327. Larger u has a wider lower bound because the smallest complement is 2^-33. Test the actual FP32 implementation with [q−0.6,q+0.05] in the low half and [q−4.1,q+0.05] in the high half.

Exhaustively compare the FP32 bounds for every possible random word by compiling screen_bounds.cpp with g++ -std=c++20 -march=native -O3 -ffp-contract=off -fopenmp-simd -fno-math-errno. Explicit fused multiply-adds follow the RVV code. The score's fused multiply-add is monotone for nonnegative temperatures. A 16-lane group may be skipped only if its maximum upper score is strictly below the best lower score anywhere in the stripe. Recompute the original exact scores for every remaining group. Preserve order through exact ties. Retain the original sampler for greedy, inactive and final short stripes, including the six padding columns. Compare all 288 winners per row, both raw score bits and IDs, across all replicas, plus the final IDs and positions. This is an offline timing experiment. Production code has no switch for it.

At ae4f341485e the exhaustive host check ran in 73.9 s with zero violations. The device comparison via tt.sampler.screen --rows 1 2 4 8 16 --repeats 32 ran in 17.51 s. Elapsed 0.20 h including 0.10 h in the device queue. Each of 151,776 per-stripe pairs of score bits and IDs matched on every replica (17 comparisons × 31 rows × 288 stripes). Final token and position tensors matched. Cases included unrestricted draws, greedy decoding, flat logits, mixed controls, inactive slots, oversized padding logits and ties after rounding with temperature 1e-9.

| Rows | Unrestricted baseline µs | Screened µs | Greedy baseline µs | Screened µs | Mixed baseline µs | Screened µs |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 70.13 | 46.49 | 28.51 | 28.61 | 69.40 | 47.33 |
| 2 | 111.48 | 64.39 | 31.05 | 31.11 | 68.91 | 46.81 |
| 4 | 199.90 | 101.07 | 36.90 | 37.31 | 77.90 | 54.67 |
| 8 | 377.79 | 175.86 | 52.35 | 52.56 | 216.56 | 114.75 |
| 16 | 733.90 | 320.04 | 83.03 | 84.13 | 449.06 | 217.96 |

The unrestricted timing uses synthetic Gaussian logits and all rows at temperature 1. The mixed case here uses different controls from the original sampler probe. Saving 413.86 µs at B16 is about 0.82% of a 50.7 ms short-context decode. Real timing depends on how many groups can be excluded. Exact ties with tiny nonzero temperatures can require reevaluating every group. Keep this change isolated until a serving release can verify end-to-end behavior. Only the compact full-distribution exchange can use screen.cpp. The wide raw and parallel filtered exchanges retain their original kernels.
