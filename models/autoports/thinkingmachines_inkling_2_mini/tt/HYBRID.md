# Hybrid KV plan for 1,048,576 tokens

The default server uses the hybrid adapter. At 4b7a2a12817 the live 1,048,576-token configuration passed the 22 API parameter tests, staggered HTTP generation, cold versus cached suffix comparison and both SWE smoke tasks. Configured capacity and measured lengths are reported separately in [REPORT.md](../REPORT.md). The adapter uses the pinned plugin. It preserves the model’s attention masks and the precision of the uniform implementation.

## Physical allocation

The loop produces 48 logical visits from 24 layers. Global visits are 5, 11, 17, 23, 29, 35, 41 and 47. The remaining 40 use a 1,024-token causal window. Checkpoint layer numbers repeat, but each visit needs independent history. The current homogeneous adapter allocates one complete buffer set per visit. Each 128-token page uses the following device storage per chip and per visit.

| State in decoder/graph.py cache_pages | Bytes |
|---|---:|
| K and V, each two BF16 heads of width 128 | 131,072 |
| Last three raw K and V vectors for two heads | 3,072 |
| Two FP32 post-reduction histories, each three rows of 2,304 | 55,296 |
| Total | 189,440 |

vLLM groups visits of equal attention type with eight layers per group. It gives each group its own logical-to-physical block table and leases page IDs from one common pool. The groups can share the same eight buffer sets because physical block IDs used concurrently by different groups are disjoint. For each group, block ID b belongs to all eight layers in that group, one page at offset b in each buffer set. The entire history tuple uses the same block ID. Convolution touches at most three previous tokens, already inside the 1,024-token local window.

The CPU probe uses pinned vLLM's LBNHC planner and reconstructs the plugin's layer-to-buffer map from tensor offsets and layer strides. With ascending logical names, visits 0, 6, …, 42 use the first group table, 1, 7, …, 43 use the second and so on. The sixth table is global. Visits 0 through 5 share buffer set 0, visits 6 through 11 share set 1 and so on. Assert this layout at startup and validate the allocation triples. Avoid treating a repeated physical weight index, or a shared buffer index, as a group index.

## Sizing

For an explicit context C and pool P ≥ C, async scheduling at PP1 and chunk size K reserves at most 2K in-flight tokens. Each sliding group has an upstream admission bound of ceil(min(C,1023+2K)/128)+1 blocks. For K=2048 that is 41. The floor for one full-length request plus B output reservations is ceil(C/128)+5×41+1+B, including the null page. With the plugin hybrid sizing flag and sliding_window=1024 the heuristic is ceil((P+B×(128+8×1024))/128). The plugin uses the larger of the two. Headroom is a scheduling bound for one maximum-length request plus output reservations. Sixteen simultaneous maximum-length prompts would need a much larger pool.

The following planner cases passed at B16, K=2048, P=C. Device values include both tap histories but exclude allocator rounding, model weights, trace reservation and workspaces.

| C | Floor | Planned blocks | Hybrid GiB/chip | Homogeneous GiB/chip |
|---:|---:|---:|---:|---:|
| 65,536 | 734 | 1,552 | 2.19 | 4.47 |
| 131,072 | 1,246 | 2,064 | 2.91 | 8.81 |
| 262,144 | 2,270 | 3,088 | 4.36 | 17.48 |
| 524,288 | 4,318 | 5,136 | 7.25 | 34.82 |
| 1,048,576 | 8,414 | 9,232 | 13.03 | 69.51 |

At B1 and C=P=1,048,576 the admission floor dominates and gives 8,399 blocks. For B16 the raw model estimate of 12.84 GiB and 13.03 GiB of pages leave about 6 GiB of nominal DRAM for everything else. Measure free bytes per bank with ttnn.get_memory_view after loading weights, then again after allocation and warmup. The plugin computes a synthetic byte budget and never measures available TT memory.

## Hook and graph changes

1. Keep stand-in and offline uniform callers on the single-table path. For hybrid serving, expose a class-callable get_kv_cache_spec(vllm_config) keyed by model.layers.i.self_attn for all 48 logical visits. Use torch.bfloat16, block_size 128, **eight** KV heads and head_size 128, with FullAttentionSpec globally and SlidingWindowSpec(sliding_window=1024) locally. The plugin divides the head count by TP4. Set _HYBRID_KV_CACHE_GROUPS_ENABLED on the hybrid adapter. Check get_sliding_window() resolves to 1024 via InklingTextConfig's alias. Expand local_layer_ids in the scheduling overlay to all 40 logical indices so derived layer_types reflect the loop. Reject disabled hybrid management on this path before allocating.
2. Implement allocate_kv_cache_per_layer(per_layer_specs). Validate 48 triples of ((N,2,128,128), dtype, tensor_idx), eight distinct indices with the sharing pattern above. Call cache_pages once per index and construct a 48-entry list of aliases. Preserve the list's identity throughout warmup and execution. A single-group layout would return 48 distinct indices, so fail early on that discrepancy for long contexts.
3. Accept page_tables_per_layer on both forwards. Use the plugin's per-layer list in visit order, slice to the token rows, check membership in each expected group and upload one table per group. Group zero's page_table covers only one set of local visits. Keep six persistent page tensors in every decoder Plan and wide Prompt. Bind each descriptor and all its attention and post-reduction convolution kernels to its own visit's table. Include the dynamic prompt's trailing start and valid fields in every wide table. A 1M-token context needs 8,192 absolute columns and 32 KiB per row. Six B16 tables total 3 MiB per refresh. Pad columns to multiples of 16 as today. Verify the additional dynamic header space stays separate from the wide attention's 8,192-entry array.
4. Warmup can assign six distinct scratch IDs, one per group, for a single active row. For real requests validate required entries in [1,N). Keep absolute columns, including null or stale evicted IDs before the window. Global pages must be present from zero. Local pages must cover max(0,start−1023) through end−1 for each prefill slice, or max(0,pos−1023) through pos on decode. Check only the IDs used by computation. Never compact columns, apply a modulo to the absolute position, or read old local pages. Decoder Schedule and wide Task already start their local reads at pos−1023. The 3-tap history must cross 128-token boundaries via the preceding physical page.
5. Update AsyncDecode on both reload_inputs and reload_page_table. The pinned plugin's _page_tables_changed compares every group. On table-only refresh use initial_positions+advanced and the saved active rows, leave persistent token and position buffers untouched, and preserve sampler seed state. Repack all groups on request movement. On a stable resident step no upload is needed. The CPU plugin may create new padded objects for visits in the same group, so identity is insufficient to determine membership.
6. A prefix hit can include null entries before the local window. SlidingWindowManager requires eight consecutive cached blocks per local group at a full-page resume boundary. The prior three convolution rows therefore survive. Always resume from the scheduler's exact hit length, which can shrink if a local page has been recycled.

## Validation order

- Run the CPU sizing check from the checkout using `VLLM_PLUGINS="" VLLM_NO_USAGE_STATS=1 HF_HUB_OFFLINE=1 python_env/bin/python -m models.autoports.thinkingmachines_inkling_2_mini.tests.hybrid_plan --context 1048576`. The test imports the upstream planner only and applies the pinned worker's sizing formulas. It asserts the six groups and all 48 aliases.
- Compare homogeneous and shared-page logits at equal precision with scattered, disjoint physical IDs across all six groups. Exercise 127/128/129 and 1023/1024/1025, an unaligned multi-page prefill, page-only refresh, a cold/resumed suffix, active masks and row movement. Poison old pages, reassign them to a different group and check its contents after the original request advances. Test early eviction under pressure.
- Check actual memory and traced warmup at 1M context. Exercise the final absolute page with synthetic sparse fixtures, then measure real prompt lengths as required by the accuracy suite. Synthetic indexing checks establish address coverage only. Repeat the live comparisons in tests/SERVED.md, TTI, eval scans and accepted trajectory replay with async scheduling and prefix caching enabled.

The standalone investigation and CPU probe took about 0.06 h. Estimate 0.35 h for the first adapter and graph experiment plus 0.20 h for device and serving checks, excluding queue time and true long-prefill runtime.

## Serving adapter

The standalone target is `models.autoports.thinkingmachines_inkling_2_mini.tt.hybrid:Inkling2ForCausalLM`. It inherits the serving adapter and its warmup, counters, sampler and readback contract. The launcher registers it through TT_MODEL_CLASS_OVERRIDES. The stand-in retains the uniform adapter. The adapter requires the following graph APIs.

- Generator.allocate_cache(count, 128, hybrid=True) aliases eight cache sets across logical visits and binds six tables per plan. At runtime all incoming tables at the generator boundary are CPU INT32 [batch,6,columns]. Prompt receives one [6,columns] slice. Select column group visit % 6 in every attention and convolution descriptor.
- Generator._check_pages delegates rank-three tables to tt.hybrid_layout.check_pages(table, positions, num_blocks, starts=None). Supply the prefill starts and inclusive ends−1 when processing prompt slices. The check ignores inactive decode positions.
- Plan.update_pages(table) copies just the tables, using the same padding as Plan.update. The hybrid subclass of AsyncDecode invokes it only after reordering active rows and validating their advanced positions. Resident steps avoid assembling the tables.

The adapter and CPU checks took 0.035 h of the first experiment estimate. All eight `tests.test_hybrid` cases passed, including a page-only refresh with reversed slots, stale IDs, null live pages, unaligned long prefill and the final absolute page. The fixture uses mock device calls. The CPU planner check now calls the adapter's spec and allocation functions directly. The hardware result for this configuration follows.

A CPU check using the pinned InklingTextConfig and checkpoint data confirmed sliding_window=1024 via sliding_window_size. The expanded scheduling overlay must also expand local_layer_ids. Reusing the checkpoint's 20 physical indices at 48 visits produced only 20 hybrid_sliding entries. Using the visit list produced the intended 40. The adapter's hook obtains its 48 specifications independently from the visit list.

The dual-layout comparison and replay fixture took about 0.05 h of the 0.13 h estimate. The fixture rotates expired IDs among local groups and retains all global IDs. The offline CPU cases cover page uniqueness within every live range, forks with shared prior pages and independent suffixes, and correct construction and reading of the optional sampling count file.

## Hardware verification

At 8a0e8569d2f the check_hybrid job ran from 17:33:51 to 17:35:36 UTC on the TP4 mesh. The dual-cache fixture took 105.6 seconds. All 12 prefill comparisons were exact over 200,058 logits. The comparison included cuts at 127, 128, 129, 1,023, 1,024 and 1,025, and a suffix resumed at 2,048 produced the exact cold logits. Three resident token steps agreed through a table-only refresh. The two 16-row submissions with holes and reordered users, followed by one active user, all had exactly equal logits.

Estimate 0.10 h to check memory and replay at 1,048,576 configured tokens with the static narrow plan. Use the tests.hybrid_size module via tools/job.py with INKLING_FILTER_PARALLEL=1. It requests 9,232 physical IDs, B16 capacity and a 512 MiB trace region, measures DRAM before and after loading weights, after allocating the cache, after eager warmup and after trace capture, then submits B16 using the last 96 physical IDs at position zero. This exercises the upper end of physical storage. It does not establish 1M-token numerical accuracy or long-prefill runtime.

At 65826cbdb2a, tests.hybrid_size passed in 70.8 seconds (0.020 h on hardware, 0.22 h including queue). With a separate 512 MiB trace reservation the allocator exposed 33,641,860,096 DRAM bytes per chip. Weights occupied 13,851,131,904 bytes and cache plus narrow plans brought this to 27,913,910,784. Eager, captured and replayed each used 27,914,467,840, leaving 5,727,392,256 free with 715,924,032 contiguous bytes per bank. All 16 rows had finite logits using the last physical pages.

## CPU scheduling costs

The pinned default scheduler issues either prompt or decode rows per forward. They can interleave across forwards. On cached or resumed prompts the runner takes [num_computed, num_computed + scheduled) and clears the resident decode chain. The next decode reloads inputs. A stable resident step checks all six groups, including the local ones. A table-only refresh validates at the advanced device position. tests.host_tables asserts that a change confined to group 3 triggers refresh. Request reordering requires authoritative inputs and remapped sampling state.

Use tests.host_tables --count 101 from the checkout with four Torch threads. This CPU-only test isolates the pinned runner's Python methods and uses a 32K shared prefix. Times below are medians in µs for packing the group tables, expanding to 48 visits and checking for changes. CPU allocation and host load affect the results. No device traffic is included.

| Context capacity | Runner rows | One active | Four active | 16 active |
| --- | --- | ---: | ---: | ---: |
| 65,536 | 16 | 167 | 120 | 148 |
| 65,536 | active | 264 | 279 | 146 |
| 262,144 | 16 | 189 | 227 | 323 |
| 262,144 | active | 1,613 | 3,029 | 319 |
| 1,048,576 | 16 | 799 | 1,205 | 1,683 |
| 1,048,576 | active | 3,490 | 5,881 | 1,617 |

Keep the runner at 16 input rows while selecting device plan sizes internally. The full runner shape reuses six CPU tensors, 3 MiB total at 1M. A shorter runner shape creates 48 separately padded tensors, 24 MiB, via _block_tables_per_layer. In the full shape at 1M the additional host work to refresh six device tables, excluding copies to the device, was 357/278/1,285 µs at 1/4/16 active rows. Cloning the plugin's submitted table state took 46/29/30 µs.

When host sampling is required, converting TP4 logits to the contiguous active vocabulary took 4.6/44/833 µs for 1/4/16 rows. Trimming the final shard before concatenating the four parts gave identical tensors in 21/32/192 µs. A one-row view remains cheaper. The runner's separate advanced indexing of all active rows cost another 34/144/550 µs. These are candidate optimizations for host logits. Steady device-sampled decode already avoids these copies. Estimate 0.10 h for this audit, elapsed about 0.08 h.

## Full startup test

Estimate 0.16 h plus queue to implement and run tests.hybrid_wide through tools/job.py with INKLING_FILTER_PARALLEL=1. It uses scaled direct weights and the S variant, seven dynamic widths from 32 to 2,048, the narrow prefill and five decode plans, and ten sampler traces. At 1M context capacity with the same static cache and trace reservation it checks DRAM and trace allocations. It then prefills 127 real input positions per user and compares async B4 and B8 outputs across a page-only refresh with three greedy host steps. The test defines its own offline generator configuration.

At 3aa27256d62 tests.hybrid_wide passed from 18:04:50 to 18:06:06 UTC (75.85 s on hardware, elapsed 0.16 h including queue). The run used scaled direct weights and all 18 S flags enumerated in the script. All seven dynamic widths warmed and captured. Sizes below are cumulative bytes per chip, with the 512 MiB trace region reserved separately.

| Stage | DRAM allocated | TRACE allocated |
| --- | ---: | ---: |
| Weights | 13,851,918,336 | 0 |
| Shared KV | 27,843,198,976 | 0 |
| Narrow prefill and B1/2/4/8/16 decode plans | 27,925,835,776 | 0 |
| Wide plans and samplers | 28,498,629,632 | 0 |
| Prefill warmup | 28,499,907,584 | 0 |
| Decode and sampler warmup | 28,501,103,616 | 0 |
| Narrow capture | 28,501,103,616 | 21,233,664 |
| Wide capture | 28,501,103,616 | 53,936,128 |
| All 10 sampler traces | 28,501,103,616 | 54,673,408 |
| After replay | 28,501,103,616 | 54,673,408 |

Remaining DRAM was 5,140,756,480 bytes with 642,594,560 contiguous per bank. Remaining trace space was 482,197,504 bytes. For both B4 and B8, the test filled 127 input tokens per active row with dynamic prefill, then compared three delayed token readbacks against the argmax of host logits at zero-based positions 127, 128 and 129. All 36 active tokens and every inactive slot matched through the page-only refresh at 128. The four shared rows produced the same token triples across both batch sizes. This is a capacity and feedback test with short histories. The ten CPU hybrid unit tests also passed.
