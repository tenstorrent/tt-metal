Current item: fit twelve prompt shapes and all sampled decoder traces | started 2026-12-19 03:36:44 UTC | next: check arithmetic drift on the paired 32K and recorded SWE sets | latest B1 32768 DRAM utilization: 28.74% mixed at 20483a46a98, 50.92% fast real text at a92f48f87c6

# Inkling 2 Mini on QB2

Text only. The supplied [run spec](run_spec.json) selects a 1×4 mesh, TP4, B1 and up to B16. The 48-hour budget began on 18 December at 15:22:31 UTC. Long evals open at 24 active hours or measured 50% DRAM utilization at B1 with 32,768 cached tokens.

## Platform

- Host qb2-120-p02t05, four p300c chips with firmware 19.15.0.0 on two cards. Slurm reports this exact node allocated in job 294137 (vk-release) since 14:43:17 UTC, before checkout preparation at 15:05. The run service uses the local ttuser account, distinct from the allocation owner. Treat the supplied whole-node target as scoped to that active allocation. Verify it remains active and check the four nodes for other holders before every device job. No scheduler or other session changes.
- At entry, 224 GiB available RAM and 1.2 TiB local free disk. All four device nodes idle. Idle AICLK 800 MHz.
- Codex 0.179.0 gpt-6.3-astra, bringup plugin 0.2.0. See the spec for stack sources and bases. Checkout after preparation 2973d14fe89e41806072a554b0c42d2a721720f7 and vLLM TT plugin 0.1.0 at 4349966094f9327d60762a6810b9216bb406ef3d. vLLM 0.32.0+empty, installed version file has no commit. TTNN 0.75.0rc10.dev4821+g047ade5eb65, torch 2.11.0+cpu, Transformers 5.16.1.
- No changes outside this model directory.

## Measured checkpoints

**Development in progress.** The production selection and experiment results are separate below. All measurements are on TP4. The target was first reached on a real 32,768-token history at 20:33 UTC. Long evaluations are eligible on the release candidate.

| Outcome | Observation | Scope |
|---|---|---|
| Decode | 11.1386 ms at B1 with 32,768 cached tokens, 5.6024 ms DRAM minimum, **50.30%**. B16 at that context took 50.5133 ms, 45.54%. | 17e95aa29d1, scheduled decoder. Repeated at b1cc009daea with 50.15% B1. [Breakdown](#real-32k-target-reached) |
| Prefill | At 128, 4096 and 32768 tokens, 0.124, 2.419 and 20.810 s. Useful FPU utilization ~1.6%, 2.8% and 3.0%. | 17e95aa29d1. The [initial 2048-row gaps](#measured-wide-gaps-on-the-first-chunk) are largest in experts, input projection and attention. |
| HTTP | **87.60 tokens/s** for one user, 190.8 ms TTFT at 128/128, FUNCTIONAL. 306.85 tokens/s total for 16 users. One-user 4096/32768 TTFT 3.142/29.007 s. Host samples 0% in this sweep. | 4b7a2a12817. **22/22 API cases passed.** A staggered long-generation, batch and reuse check passed. These results precede the latest kernel experiments. |
| FP32 | Matched 436 positions at short and 32K prefix lengths gave mean KL 0.00569/0.01855, p95 0.01852/0.06314 and top-1 97.48/96.10%. Long KL remains outside the short-context bound. | Adapter, initial serving selection. [Historical substitution](#prefix-history-intervention-results) and [FP32 order control](#how-much-the-fp32-order-changes-results) measure possible causes. Neither changes the acceptance criteria. |
| Evaluations | [SWE smoke](#served-swe-bench-verified-checkpoint-at-4b7a2a12817) 2/2 raw and audited, Wilson 95% interval 34.24–100%, card 79.2%. 1465 s total. | GPQA anonymous dataset access denied (401), no retry. Terminal-Bench subset and SWE-100 pending. The two SWE tasks cannot establish parity. |

All kernel experiments in the work log are diagnostic until selected in the generator. The setup uses the pinned model revision and stack. No external publication.

[Device job ledger](DEVICE_RUNS.md) · 438 completed jobs through 2026-12-19 03:36:07 UTC. Total 11.0924 device hours.

<!-- measured-costs -->

## Run cost at 2026-12-19 03:36:44 UTC

[Run cost script](../../../bringup/run_cost.py) usage and elapsed wall time by status. Overlapping work by agents is included in the current item. Device queue wait counts toward elapsed time.

$1,085.4501 API-equivalent · 2,039,612,188 tokens

12.2371 budget hours, 0.0000 paused. Agent spans overlap. Model hours sum agent spans. Cached and write tokens are included in input.

| Model | input | cached | writes | output | total | USD | hours |
|---|---:|---:|---:|---:|---:|---:|---:|
| gpt-6.3-astra | 2029497230 | 2013629140 | 0 | 3794785 | 2033292015 | 1084.1878 | 59.7119 |
| gpt-6.2-sol | 6283866 | 6141293 | 0 | 36307 | 6320173 | 1.2623 | 0.5305 |
| Total (elapsed) | 2035781096 | 2019770433 | 0 | 3831092 | 2039612188 | 1085.4501 | 12.2371 |

| Agent | input | cached | writes | output | total | USD | hours |
|---|---:|---:|---:|---:|---:|---:|---:|
| main | 818783752 | 812339406 | 0 | 1434331 | 820218083 | 433.8638 | 12.2371 |
| 01a289bf-c0a1-7133-bf69-938e0ba7d472 | 437448375 | 433905058 | 0 | 833921 | 438282296 | 235.2654 | 12.2029 |
| 01a289bf-de20-7943-88d3-07c960d5a0b2 | 113843865 | 112997209 | 0 | 191456 | 114035321 | 59.6304 | 2.9689 |
| 01a289bf-f5c3-7151-9fce-8b7d70ca26ae | 4620155 | 4505899 | 0 | 27880 | 4648035 | 0.9579 | 0.1805 |
| 01a289ca-11b7-7012-896e-48a6b72368d1 | 447989471 | 444631673 | 0 | 872495 | 448861966 | 239.6149 | 12.0424 |
| 01a28a8e-aff0-7ad3-8a1f-870bad74a606 | 1663711 | 1635394 | 0 | 8427 | 1672138 | 0.3044 | 0.3500 |
| 01a28aa4-54ba-7a53-99c7-be1f012b404c | 211431767 | 209755794 | 0 | 462582 | 211894349 | 115.8134 | 8.0579 |
| 01a289bf-6668-73f0-ad76-8c2908c195fb | 0 | 0 | 0 | 0 | 0 | 0.0000 | 12.2028 |
| Total (elapsed) | 2035781096 | 2019770433 | 0 | 3831092 | 2039612188 | 1085.4501 | 12.2371 |

| Work item | input | cached | writes | output | total | USD | hours |
|---|---:|---:|---:|---:|---:|---:|---:|
| (before first status) | 46380 | 40093 | 0 | 249 | 46629 | 0.0763 | 0.0049 |
| architecture and platform survey | 4488967 | 4210387 | 0 | 17597 | 4506564 | 3.7300 | 0.0431 |
| platform probe and runner | 6482140 | 6404674 | 0 | 31146 | 6513286 | 3.8771 | 0.0540 |
| layer graph and floor model | 5865874 | 5801794 | 0 | 16667 | 5882541 | 2.9917 | 0.0341 |
| fused projection stage | 15517081 | 15351553 | 0 | 33347 | 15550428 | 7.8703 | 0.0721 |
| residual attention and controller primitive | 45340158 | 45083156 | 0 | 77414 | 45417572 | 23.1858 | 0.1723 |
| integrate residual path with projections | 32823606 | 32673085 | 0 | 34163 | 32857769 | 15.6399 | 0.1091 |
| low rank message controllers | 14659277 | 14540570 | 0 | 30048 | 14689325 | 7.9678 | 0.0688 |
| residual convolutions | 6289023 | 6210566 | 0 | 21488 | 6310511 | 3.9714 | 0.0485 |
| integrated 72-worker decoder | 33756818 | 33490089 | 0 | 57850 | 33814668 | 17.8439 | 0.1774 |
| all visits and traced graph | 10602369 | 10539636 | 0 | 31946 | 10634315 | 5.9956 | 0.0611 |
| traced decoder sweep and profiling | 15960949 | 15834827 | 0 | 35488 | 15996437 | 8.7624 | 0.0861 |
| first real vLLM and all 22 TTI cases | 24903373 | 24761015 | 0 | 36954 | 24940327 | 12.5214 | 0.1485 |
| B1 distributed block attention and cross-pass gates | 9621020 | 9516341 | 0 | 27640 | 9648660 | 5.7496 | 0.1000 |
| wide prompt residual and projection fusion | 4773653 | 4739748 | 0 | 15699 | 4789352 | 2.7951 | 0.0452 |
| wide attention output projection | 5548447 | 5519235 | 0 | 7933 | 5556380 | 2.7587 | 0.0450 |
| API failure classification and visible text mode | 1724098 | 1716045 | 0 | 2504 | 1726602 | 0.8510 | 0.0152 |
| trace sweep and stage attribution | 9180740 | 9138378 | 0 | 11401 | 9192141 | 4.4503 | 0.0469 |
| adapter accuracy and cache resume | 5067977 | 5031665 | 0 | 7707 | 5075684 | 2.6114 | 0.0210 |
| pinpoint prefill vs decode divergence | 8824008 | 8769533 | 0 | 21124 | 8845132 | 4.7886 | 0.0363 |
| direct distribution of normalized activations | 6194784 | 6165156 | 0 | 10674 | 6205458 | 3.1300 | 0.0257 |
| direct transfers in wide prompt projections | 4574940 | 4557169 | 0 | 8394 | 4583334 | 2.3008 | 0.0204 |
| full wide prompt and per-visit checks | 11367820 | 11323610 | 0 | 15177 | 11382997 | 5.4902 | 0.0389 |
| measure activation and expert precision sensitivity | 17985684 | 17897600 | 0 | 23319 | 18009003 | 8.7965 | 0.0817 |
| integrate async device sampling, fixed splits and the direct answer template | 4207059 | 4168910 | 0 | 8457 | 4215516 | 2.3110 | 0.0237 |
| rerun all 22 TTI cases and three speed points on async vLLM | 4612685 | 4558225 | 0 | 7344 | 4620029 | 2.5527 | 0.0243 |
| trace wide prefill with ordered attention and expert accumulation | 5689394 | 5642193 | 0 | 11542 | 5700936 | 3.0962 | 0.0270 |
| measure residual and gate phase times | 4344957 | 4304275 | 0 | 8796 | 4353753 | 2.3990 | 0.0222 |
| check traced variable prompt lengths on independent physical pages | 9077753 | 8993887 | 0 | 17566 | 9095319 | 4.9711 | 0.0369 |
| distribute residual softmax rows among channel workers | 4982065 | 4932910 | 0 | 18255 | 5000320 | 3.0966 | 0.0415 |
| handle the plugin greedy sentinel and repeat all 22 API cases | 8878275 | 8818452 | 0 | 16806 | 8895081 | 4.6782 | 0.0382 |
| overlap controller work and QKV weight reads | 4078015 | 4033080 | 0 | 7351 | 4085366 | 2.2668 | 0.0183 |
| allocate comparison logits before capture and repeat dynamic replays | 16261170 | 16169202 | 0 | 29703 | 16290873 | 8.3915 | 0.0677 |
| retain the BF16 activation remainder for expert input | 603033 | 600460 | 0 | 330 | 603363 | 0.2740 | 0.0031 |
| compare scaled experts with two-term activations in the fused layer | 7898091 | 7809590 | 0 | 22032 | 7920123 | 4.7131 | 0.0436 |
| compare two-term decode and chunked prefill, then run the same weights through timing sweeps | 10228117 | 10177590 | 0 | 19046 | 10247163 | 5.2371 | 0.0483 |
| profile seven wide stages on traced real activations | 2097315 | 2091018 | 0 | 1836 | 2099151 | 0.9602 | 0.0082 |
| compare shared and uniform KV pages with eviction and prefix reuse | 5175917 | 5132381 | 0 | 9487 | 5185404 | 2.7807 | 0.0300 |
| verify 2, 4 and 8-row fabric payloads | 4605868 | 4366063 | 0 | 7065 | 4612933 | 3.9475 | 0.0256 |
| measure loading already packed expert tiles from owned memory | 5598529 | 5546778 | 0 | 7794 | 5606323 | 2.9445 | 0.0625 |
| verify wide activation correction and alignment | 1819093 | 1790876 | 0 | 5443 | 1824536 | 1.1598 | 0.0196 |
| bound frozen test storage during device sweeps | 900628 | 885992 | 0 | 1940 | 902568 | 0.5491 | 0.0092 |
| overlap wide residual fetch and controller reads with computation | 2074111 | 2052402 | 0 | 5621 | 2079732 | 1.2195 | 0.0213 |
| compare full scaled precision and overlapped attention at 32K | 4900510 | 4841024 | 0 | 13574 | 4914084 | 2.9553 | 0.0332 |
| direct TP sum into convolution and local stripe synchronization | 3651870 | 3629927 | 0 | 8877 | 3660747 | 1.9826 | 0.0278 |
| test a second BF16 input term for QKV projections | 10563856 | 10499280 | 0 | 19958 | 10583814 | 5.5146 | 0.0590 |
| bound 128 and 2048 prefill stages and record expert unions | 5465616 | 5427492 | 0 | 13172 | 5478788 | 3.0029 | 0.0262 |
| verify isolated Harbor and Docker prerequisites for short evals | 8687537 | 8657768 | 0 | 10984 | 8698521 | 4.1406 | 0.0286 |
| combine high and low attention output projections | 3406614 | 3392659 | 0 | 7848 | 3414462 | 1.7826 | 0.0198 |
| measure long prefill and 32K fp32 accuracy with six dynamic cache groups | 2128518 | 2118015 | 0 | 3878 | 2132396 | 1.0863 | 0.0170 |
| combine corrected QKV and output projections in wide prefill | 3086510 | 3072757 | 0 | 5767 | 3092277 | 1.5698 | 0.0283 |
| protect overlapped inputs until the pack RISC finishes | 1383002 | 1378530 | 0 | 4056 | 1387058 | 0.7494 | 0.0121 |
| isolate projection and expert precision on a fixed attention build | 2594739 | 2584728 | 0 | 4182 | 2598921 | 1.2813 | 0.0258 |
| fix a pack-only mailbox wait in two-plane projection | 1761760 | 1755359 | 0 | 2451 | 1764211 | 0.8514 | 0.0166 |
| multicast activation completion and specialize one-row packing | 2432883 | 2423909 | 0 | 3259 | 2436142 | 1.1717 | 0.0175 |
| verify short-eval task manifests and images | 4302324 | 4283615 | 0 | 6076 | 4308400 | 2.1062 | 0.0288 |
| send normalized controller pairs directly in matmul tile order | 10009550 | 9962312 | 0 | 12875 | 10022425 | 4.8778 | 0.0399 |
| attribute prompt traffic and eval sampling from measured counters | 10884316 | 10785799 | 0 | 22954 | 10907270 | 6.0206 | 0.0619 |
| stage hybrid adapter and 32K replay controls | 2921512 | 2792885 | 0 | 12157 | 2933669 | 2.6325 | 0.0476 |
| reduce redundant vector work in the prompt and decode controllers | 11103082 | 10994854 | 0 | 26527 | 11129609 | 6.3248 | 0.0750 |
| check attention gating precision and ordered expert reuse | 1764795 | 1748018 | 0 | 3035 | 1767830 | 0.9548 | 0.0129 |
| compare 32K output projection precision and coordinated prompt improvements | 3820808 | 3779367 | 0 | 8019 | 3828827 | 2.1640 | 0.0260 |
| remove per-worker retiling by multicasting active faces | 7911218 | 7841458 | 0 | 19140 | 7930358 | 4.4603 | 0.0381 |
| measure decode on a shared text prefix with independent page leases | 5093915 | 5054582 | 0 | 13501 | 5107416 | 2.8765 | 0.0273 |
| trace high-KL positions through attention residuals and expert selection | 10616815 | 10570661 | 0 | 14996 | 10631811 | 5.1973 | 0.0468 |
| compare the highest precision full path at 32K | 2025736 | 2016281 | 0 | 3634 | 2029370 | 1.0275 | 0.0121 |
| retain unchanged residual stripes and share query coefficients across rows | 4831669 | 4811152 | 0 | 5719 | 4837388 | 2.3174 | 0.0187 |
| measure end-to-end error with hardware-aware half-precision attention | 4057459 | 4043536 | 0 | 5734 | 4063193 | 1.9582 | 0.0244 |
| prepare one warm model for adapter accuracy and offline serving controls | 11237007 | 11180764 | 0 | 19829 | 11256836 | 5.7154 | 0.0620 |
| keep the convolution identity in FP32 and increase recent-history precision | 4631037 | 4588337 | 0 | 5608 | 4636645 | 2.4013 | 0.0526 |
| measure 32K precision with scaled FP16 attention and parallel expert products | 2330536 | 2130046 | 0 | 7502 | 2338038 | 2.7560 | 0.0326 |
| compare corrected attention alone with corrected experts at 32K | 5534693 | 5504963 | 0 | 8662 | 5543355 | 2.7863 | 0.0246 |
| pull normalized stripes from producer L1 in one-row decode | 4631201 | 4612026 | 0 | 8120 | 4639321 | 2.3230 | 0.0249 |
| track error through the down and up projections of the message controllers | 3717555 | 3693107 | 0 | 6838 | 3724393 | 1.9463 | 0.0322 |
| capture FP32 controller and attention data on the same continuation after 32K | 3222639 | 3205044 | 0 | 5740 | 3228379 | 1.6524 | 0.0229 |
| match each 32K continuation row against instrumented narrow replay | 4978630 | 4934227 | 0 | 8727 | 4987357 | 2.6780 | 0.0439 |
| test ties-to-even vector narrowing in the stripe projection inputs | 2952523 | 2914478 | 0 | 4774 | 2957297 | 1.6611 | 0.0175 |
| time one-row remote activation reads and parallel prompt experts on real text | 5436434 | 5389684 | 0 | 13596 | 5450030 | 3.0737 | 0.0337 |
| separate error in cached keys and values from downstream routing errors | 11274224 | 11225775 | 0 | 14636 | 11288860 | 5.4633 | 0.0537 |
| validate the hybrid serving candidate on short and 32K fp32 teacher logits | 4963445 | 4940444 | 0 | 5879 | 4969324 | 2.3953 | 0.0344 |
| split local attention across otherwise idle decode workers | 9419300 | 9366473 | 0 | 17835 | 9437135 | 4.8826 | 0.0526 |
| check adapter accuracy and session reuse on the exact hybrid configuration | 3804564 | 3789961 | 0 | 7561 | 3812125 | 1.9352 | 0.0187 |
| run all 22 TTI parameter tests on 4def4a1d25f and measure serving | 7829684 | 7797985 | 0 | 15740 | 7845424 | 4.0024 | 0.0398 |
| expose the sliding window through the pinned vLLM metadata reader and rerun all 22 tests | 4485758 | 4472397 | 0 | 7031 | 4492789 | 2.1771 | 0.0220 |
| evaluate SFPU controller gates offline while the parameter suite runs | 3863724 | 3718236 | 0 | 10305 | 3874029 | 3.0634 | 0.0592 |
| trace early route divergence and recover low relative logits | 6040165 | 5969015 | 0 | 16210 | 6056375 | 3.6052 | 0.0409 |
| schedule idle attention workers for the first three pages | 5158767 | 5121475 | 0 | 12619 | 5171386 | 2.8517 | 0.0348 |
| share arithmetic between paired controller softmaxes | 4426984 | 4400076 | 0 | 6710 | 4433694 | 2.2437 | 0.0225 |
| measure staggered requests and break down slow wide prefill | 6291640 | 6235620 | 0 | 9606 | 6301246 | 3.3266 | 0.0448 |
| measure SiTU and relative precision through the full graph | 7134790 | 7067771 | 0 | 17143 | 7151933 | 4.0490 | 0.0455 |
| run SWE short with frozen 4b7a2a12817 and instrument early precision | 6810299 | 6753542 | 0 | 22155 | 6832454 | 4.0417 | 0.0477 |
| verify nonstreaming evaluation timing and follow SWE short | 1551883 | 1544663 | 0 | 1773 | 1553656 | 0.7465 | 0.0082 |
| prepare all-visit precision verification and inspect SWE telemetry | 8467007 | 8420064 | 0 | 12909 | 8479916 | 4.1283 | 0.0279 |
| reuse attention reduction factors and time decode stages | 5313866 | 5274244 | 0 | 12491 | 5326357 | 2.8645 | 0.0300 |
| combine the two controller gates and output norm in one pass | 5914900 | 5874420 | 0 | 9891 | 5924791 | 3.0264 | 0.0342 |
| implement server-side teacher forcing for recorded SWE turns | 8896205 | 8749975 | 0 | 25737 | 8921942 | 5.5046 | 0.0916 |
| time cached suffixes with real expert unions | 2339485 | 2289738 | 0 | 7833 | 2347318 | 1.5335 | 0.0598 |
| shard prefill residual and controller rows across four chips | 6216084 | 6164023 | 0 | 14457 | 6230541 | 3.3097 | 0.0843 |
| reduce decode TP exchange latency with independent phase storage | 3213965 | 3192974 | 0 | 7316 | 3221281 | 1.4999 | 0.0369 |
| check relative queries and SiTU on 32K continuation | 14898553 | 14770521 | 0 | 17228 | 14915781 | 7.6216 | 0.0746 |
| combine distributed controller and SFPU attention in prefill | 7764025 | 7709424 | 0 | 13034 | 7777059 | 4.0419 | 0.0411 |
| multicast distributed activation tiles within 24-worker groups | 15535272 | 15470951 | 0 | 19030 | 15554302 | 7.4641 | 0.0620 |
| isolate full precision K and V convolution history | 14317014 | 14247511 | 0 | 23979 | 14340993 | 7.2142 | 0.0637 |
| measure Blackhole matmul error on identical BF16 operands | 4249790 | 4221450 | 0 | 10035 | 4259825 | 2.3167 | 0.0176 |
| warm all instrumentation before trace capture | 9337989 | 9223991 | 0 | 17523 | 9355512 | 5.3025 | 0.0433 |
| fit FP32 raw history beside paired KV in decoder scratch | 10659233 | 10523095 | 0 | 33627 | 10692860 | 6.6434 | 0.0629 |
| check distributed prompt stages on real history and replay served trajectories | 5697437 | 5643696 | 0 | 18724 | 5716161 | 3.4364 | 0.0368 |
| measure prefill read and compute gaps on all four ranks | 1748801 | 1733646 | 0 | 4764 | 1753565 | 1.0053 | 0.0121 |
| bound amplification using reversed FP32 expert sums | 4522421 | 4468975 | 0 | 15692 | 4538113 | 2.8428 | 0.0271 |
| replay recorded SWE sessions through the served baseline | 6187413 | 6145808 | 0 | 15539 | 6202952 | 3.4127 | 0.0273 |
| pipeline TP4 sums and causal convolution during HTTP replay | 8324196 | 8267459 | 0 | 20157 | 8344353 | 4.5672 | 0.0540 |
| test two-term matrix formats and route sensitivity during API checks | 3400037 | 3374220 | 0 | 11035 | 3411072 | 1.9976 | 0.0201 |
| measure continuation sensitivity to local and global cache history | 10310827 | 10266124 | 0 | 17446 | 10328273 | 5.1619 | 0.0461 |
| align prefix diagnostics with served per-batch scheduling | 6852613 | 6824987 | 0 | 8328 | 6860941 | 3.2841 | 0.0379 |
| gather immutable QKV input stripes with contiguous NoC reads | 1542878 | 1534950 | 0 | 4801 | 1547679 | 0.8694 | 0.0319 |
| overlap TP4 prompt row communication and controller computation | 6380192 | 6358076 | 0 | 4497 | 6384689 | 2.9000 | 0.0269 |
| handle repeated scheduling of one replay request after a passing API suite | 8856961 | 8820795 | 0 | 9923 | 8866884 | 4.2146 | 0.0308 |
| combine exact single-row controller and B16 transfer schedules | 7159998 | 7097554 | 0 | 11556 | 7171554 | 3.8008 | 0.0389 |
| test expert selection with eight separate K lanes | 11487319 | 11419747 | 0 | 15071 | 11502390 | 5.7113 | 0.0690 |
| isolate prefix sensitivity and time the multi-stage decoder | 5521329 | 5480341 | 0 | 6372 | 5527701 | 2.7749 | 0.0266 |
| validate the final legal decode position with private copies of partial pages | 8425854 | 8294621 | 0 | 19947 | 8445801 | 5.1656 | 0.0944 |
| isolate matrix precision in the first six QKV projections | 7559897 | 7490605 | 0 | 16175 | 7576072 | 4.1976 | 0.0589 |
| amortize Ethernet write acknowledgements across FP32 reduction packets | 4183392 | 4155373 | 0 | 7673 | 4191065 | 2.1932 | 0.0304 |
| pipeline the output projection into TP4 reduction and convolution | 15594684 | 15451063 | 0 | 31161 | 15625845 | 8.5758 | 0.0878 |
| measure the effect of paired attention at every visit | 8112658 | 8046869 | 0 | 15685 | 8128343 | 4.3725 | 0.0362 |
| validate the 139-reply HTTP trajectory with strict request reattachment | 4249023 | 4227867 | 0 | 6619 | 4255642 | 2.1252 | 0.0171 |
| accelerate the inner products in decode and distributed QKV | 3891940 | 3873430 | 0 | 6814 | 3898754 | 1.9700 | 0.0263 |
| add genuine SWE prompts and model-written continuations to FP32 controls | 4963320 | 4930804 | 0 | 10830 | 4974150 | 2.6656 | 0.0257 |
| reduce per-packet decode overhead and broadcast completion to worker groups | 14676834 | 14553769 | 0 | 30959 | 14707793 | 8.0444 | 0.0707 |
| verify fused WO with convolution on changing inputs and page tables | 3857606 | 3817073 | 0 | 9877 | 3867483 | 2.2462 | 0.0254 |
| split the row-distributed front end into controller, exchange, gather and projection costs | 1815201 | 1798666 | 0 | 3987 | 1819188 | 1.0112 | 0.0145 |
| pair high and low QKV rows at replicated visits | 2734536 | 2707133 | 0 | 8330 | 2742866 | 1.6353 | 0.0239 |
| combine measured prompt schedules with dynamic stage attribution | 1427372 | 1415489 | 0 | 3995 | 1431367 | 0.8211 | 0.0125 |
| align HTTP prompt and reply positions with real SWE FP32 references | 3705426 | 3655488 | 0 | 7110 | 3712536 | 2.1461 | 0.0284 |
| overlap TP4 worker reads with the two-hop transfer | 1344675 | 1332914 | 0 | 5145 | 1349820 | 0.8331 | 0.0180 |
| separate sensitivity of the long FP32 reference from hardware error | 2226022 | 2213918 | 0 | 7320 | 2233342 | 1.2752 | 0.0232 |
| rebalance projection tiles across 96 workers and prefetch full activation rows | 7172450 | 7138992 | 0 | 11976 | 7184426 | 3.6023 | 0.0543 |
| verify TTI and HTTP trajectory capture while preparing SWE100 images | 4085849 | 4060667 | 0 | 5507 | 4091356 | 2.0460 | 0.0398 |
| profile both reductions inside the full decoder including read, compute and store overlap | 1704932 | 1695183 | 0 | 4127 | 1709059 | 0.9211 | 0.0268 |
| reduce repeated WO activation reads and group four projected rows per FPU instruction sequence | 4654798 | 4630567 | 0 | 7699 | 4662497 | 2.3540 | 0.0551 |
| locate where controlled FP32 hidden replacements change subsequent routing and KL | 1832526 | 1823197 | 0 | 4728 | 1837254 | 0.9930 | 0.0412 |
| attribute complete dynamic prefill traces to stages at every requested length | 4019054 | 4007303 | 0 | 7172 | 4026226 | 1.9838 | 0.0452 |
| cross-check cumulative stage bounds, suffix windows and marker costs | 440498 | 438532 | 0 | 1595 | 442093 | 0.2549 | 0.0091 |
| measure router sensitivity on identical FP32 inputs across the 48 visits | 2923103 | 2915471 | 0 | 2590 | 2925693 | 1.3308 | 0.0247 |
| balance the two fabric directions for prompt activation exchange | 1871018 | 1863357 | 0 | 4561 | 1875579 | 0.9891 | 0.0385 |
| validate model-written outputs at 10K against independent FP32 scores | 1756624 | 1750552 | 0 | 2150 | 1758774 | 0.8348 | 0.0149 |
| share stationary QKV weight reads among four prompt groups and overlap setup | 3243599 | 3157488 | 0 | 6713 | 3250312 | 2.2204 | 0.0807 |
| locate which visits propagate FP32 prefix errors into the 32K continuation | 2269812 | 2240662 | 0 | 4827 | 2274639 | 1.3225 | 0.0336 |
| batch independent fresh prompts in a single fused prefill trace | 3459013 | 3424392 | 0 | 9999 | 3469012 | 2.0467 | 0.0683 |
| measure intermediate batch sizes and the largest cold requests through vLLM | 1678960 | 1670846 | 0 | 3304 | 1682264 | 0.8654 | 0.0242 |
| estimate evaluation throughput under the SWE-bench task deadline | 1664861 | 1657077 | 0 | 2534 | 1667395 | 0.8265 | 0.0231 |
| consolidate hardware, accuracy and evaluation checkpoints | 1881573 | 1868836 | 0 | 3359 | 1884932 | 0.9838 | 0.0168 |
| index all device timings including unsuccessful runs by commit | 2356365 | 2348414 | 0 | 3672 | 2360037 | 1.1499 | 0.0270 |
| verify complete HTTP trajectory, sampler counts and causal token alignment | 4520268 | 4493286 | 0 | 3445 | 4523713 | 2.1510 | 0.0325 |
| measure high-precision QKV on the cached 32K continuation | 3979783 | 3942970 | 0 | 5593 | 3985376 | 2.0954 | 0.0095 |
| stress partial-page padding with nonfinite KV and ring contents | 4508794 | 4471606 | 0 | 9721 | 4518515 | 2.4750 | 0.0210 |
| check grouped convolution and transport timing across all four ranks | 2637149 | 2624280 | 0 | 6179 | 2643328 | 1.3998 | 0.0101 |
| overlap the TP sum with convolution by adding the last pair in vector registers | 11763114 | 11685638 | 0 | 30330 | 11793444 | 6.5073 | 0.0561 |
| compare K grouping and transport streaming on the decoder and distributed prompt path | 4298521 | 4277803 | 0 | 8153 | 4306674 | 2.2030 | 0.0158 |
| isolate the rejected B16 K loop in individual decoder visits and establish matched short scores | 1312402 | 1308766 | 0 | 2251 | 1314653 | 0.6426 | 0.0058 |
| measure grouped completion signals and handshake fanout on TP4 | 1990607 | 1985049 | 0 | 1758 | 1992365 | 0.9088 | 0.0073 |
| evaluate paired KV and FP32 history across all 48 visits | 3843543 | 3821794 | 0 | 8786 | 3852329 | 2.0541 | 0.0113 |
| retain local TP partials on workers instead of rereading through transport | 4330195 | 4265195 | 0 | 9420 | 4339615 | 2.6029 | 0.0263 |
| check fused attention output projection and row distribution timelines | 1265746 | 1227816 | 0 | 6290 | 1272036 | 1.0462 | 0.0133 |
| close the prefill gap measured in activation gathering | 7618997 | 7463541 | 0 | 29571 | 7648568 | 5.4119 | 0.0652 |
| split projection activation pulls over both on-chip networks | 271501 | 267252 | 0 | 1530 | 273031 | 0.2021 | 0.0038 |
| group cold prompt rows using the existing trace widths | 1937946 | 1905878 | 0 | 8876 | 1946822 | 1.3739 | 0.0130 |
| analyze TP stage handoffs and long-context precision interventions | 13061299 | 12946396 | 0 | 38943 | 13100242 | 7.6555 | 0.0755 |
| move MLP controller and router reads ahead of the row release | 364702 | 362536 | 0 | 541 | 365243 | 0.1840 | 0.0026 |
| repair the dynamic stage clock tensor registration | 1509621 | 1468930 | 0 | 5000 | 1514621 | 1.1131 | 0.0109 |
| overlap MLP controller and router reads with the preceding stage | 8782034 | 8704673 | 0 | 24055 | 8806089 | 5.0630 | 0.0529 |
| forward the diagonal TP payload as soon as its half arrives | 922118 | 916907 | 0 | 1265 | 923383 | 0.4591 | 0.0049 |
| check long-context adapter agreement and eval readiness | 15549128 | 15455353 | 0 | 30033 | 15579161 | 8.1337 | 0.1092 |
| compare fp32 margins and agentic replay at 32K and 131K | 711989 | 706825 | 0 | 1660 | 713649 | 0.3904 | 0.0026 |
| bound denser prompt trace widths on the SWE smoke requests | 2996815 | 2979326 | 0 | 8245 | 3005060 | 1.6614 | 0.0297 |
| isolate large fp32 discrepancies inside the first SWE system and user prompt | 2162766 | 2152831 | 0 | 3846 | 2166612 | 1.0945 | 0.0133 |
| pipeline the prompt controller into independent QKV projection workers | 6749287 | 6723206 | 0 | 16561 | 6765848 | 3.5604 | 0.0577 |
| measure sensitivity to history depth and the first SWE prompt | 7920212 | 7897933 | 0 | 7920 | 7928132 | 3.6542 | 0.0438 |
| validate cold-prompt packs against independent requests | 682442 | 680283 | 0 | 635 | 683077 | 0.3148 | 0.0026 |
| reserve packed logits before trace capture | 7659053 | 7592480 | 0 | 11979 | 7671032 | 4.0487 | 0.0541 |
| verify two-stage expert exchange through full decoder | 1540992 | 1520703 | 0 | 5866 | 1546858 | 1.0052 | 0.0144 |
| align staged transport signals and isolate first route divergence | 3838902 | 3792491 | 0 | 10821 | 3849723 | 2.3211 | 0.0250 |
| measure full-depth high precision projections and FP32 perturbation sensitivity | 32578742 | 32366636 | 0 | 65904 | 32644646 | 17.2797 | 0.1423 |
| profile combined prefill and map FP32 route stability | 3631464 | 3618858 | 0 | 5673 | 3637137 | 1.7753 | 0.0082 |
| integrate two-network gather, fused output, row exchange and local TP partial | 11957887 | 11887757 | 0 | 21967 | 11979854 | 6.1948 | 0.0574 |
| produce isolated QKV contraction lanes in local memory | 6883044 | 6855064 | 0 | 9301 | 6892345 | 3.3379 | 0.0300 |
| size validation pages for mixed cold and resumed prompts | 9973787 | 9940438 | 0 | 15783 | 9989570 | 4.8743 | 0.0460 |
| bound whole-request two-term precision and test expert exchanges | 8521464 | 8487540 | 0 | 13220 | 8534684 | 4.1952 | 0.0315 |
| measure a byte per residual for the paired cache | 3162369 | 3153776 | 0 | 5422 | 3167791 | 1.5471 | 0.0165 |
| test local partial retention with staged peer release | 7049898 | 6892097 | 0 | 16416 | 7066314 | 4.6759 | 0.0621 |
| compare complete precision controls across packed and single-row schedules | 1736424 | 1716553 | 0 | 5726 | 1742150 | 1.0746 | 0.0236 |
| verify high precision on prompt and independent decode branches | 3736961 | 3682364 | 0 | 9104 | 3746065 | 2.2739 | 0.0448 |
| bound local QKV masks and compare the merged real history trace | 118747 | 116847 | 0 | 565 | 119312 | 0.0845 | 0.0015 |
| plan local QKV masking in the fused schedules | 4190676 | 4142987 | 0 | 9310 | 4199986 | 2.4111 | 0.0295 |
| reduce long QKV accumulation error with four FP32 sums | 10847672 | 10770415 | 0 | 29935 | 10877607 | 6.1236 | 0.0618 |
| limit truncation before expert selection on narrow and wide paths | 6864762 | 6824436 | 0 | 12906 | 6877668 | 3.5686 | 0.0392 |
| combine local QKV masks with four independent accumulators | 5169293 | 5142993 | 0 | 12726 | 5182019 | 2.7766 | 0.0319 |
| time the corrected graph at measured cache capacity | 4508473 | 4485793 | 0 | 8076 | 4516549 | 2.2988 | 0.0327 |
| fit high precision decode without splitting the program | 6963661 | 6933957 | 0 | 9661 | 6973322 | 3.3977 | 0.0332 |
| compare precision at 32K with prompt reuse and serial teacher forcing | 4602332 | 4579974 | 0 | 10257 | 4612589 | 2.4211 | 0.0293 |
| bound precision by visit on reasoning and SWE texts | 6661904 | 6593437 | 0 | 13483 | 6675387 | 3.7244 | 0.0504 |
| test short FP32 expert sums and corrected activation tails | 819961 | 808674 | 0 | 1577 | 821538 | 0.4768 | 0.0080 |
| cut repeated instruction work in local mask products | 6441718 | 6387317 | 0 | 14038 | 6455756 | 3.5517 | 0.0640 |
| separate history error from corrected decode at 32K | 3581647 | 3560834 | 0 | 5306 | 3586953 | 1.8031 | 0.0312 |
| profile 512K allocation and stages of corrected arithmetic through 32K | 2739543 | 2730037 | 0 | 4349 | 2743892 | 1.3420 | 0.0086 |
| isolate activation tail precision after the expert sum failure | 11083224 | 11013172 | 0 | 19461 | 11102685 | 5.7441 | 0.0452 |
| trace the score margin through each earlier projection on CPU | 6580914 | 6537162 | 0 | 15100 | 6596014 | 3.5689 | 0.0347 |
| measure signed device contributions to the first flipped route | 8599289 | 8540871 | 0 | 19320 | 8618609 | 4.6565 | 0.0629 |
| capture full-prefix FP32 selection margins and layer states | 4987420 | 4969873 | 0 | 5317 | 4992737 | 2.3410 | 0.0156 |
| capture every routed expert set over 32K with corrected position scaling | 11915635 | 11804297 | 0 | 22836 | 11938471 | 6.5259 | 0.0827 |
| bound projection error using separate scales for the two activation terms | 5067394 | 5042414 | 0 | 7116 | 5074510 | 2.5014 | 0.0425 |
| test scaled QKV projections on short and SWE histories | 6483561 | 6450063 | 0 | 8665 | 6492226 | 3.1946 | 0.0423 |
| compare attention schedules at both ends of a 32K trace | 2541292 | 2521395 | 0 | 4967 | 2546259 | 1.3664 | 0.0222 |
| isolate activation rounding at the first expert disagreement | 2141897 | 2125963 | 0 | 5875 | 2147772 | 1.2129 | 0.0173 |
| attribute the gap to projections, attention, TP and convolutions | 20019896 | 19728935 | 0 | 30132 | 20050028 | 11.4245 | 0.0818 |
| probe projection accuracy and cost against partial sum and operand width | 17913994 | 17830637 | 0 | 28470 | 17942464 | 8.9379 | 0.0567 |
| parallelize the sixteen independent router sums | 11650152 | 11608020 | 0 | 14862 | 11665014 | 5.5747 | 0.0291 |
| profile the local masked decoder with 786432-token capacity | 15612492 | 15384829 | 0 | 26455 | 15638947 | 9.0334 | 0.1132 |
| measure the precision boundary for a 1M pool | 3903179 | 3852927 | 0 | 11513 | 3914692 | 2.4037 | 0.0311 |
| cancel the directional error in TP projection and expert sums | 12322535 | 12187501 | 0 | 27474 | 12350009 | 7.0542 | 0.0667 |
| improve QKV accuracy with a shorter leading term | 6138713 | 6086012 | 0 | 13481 | 6152194 | 3.3953 | 0.0429 |
| separate expert partials from router transfers | 3757666 | 3732410 | 0 | 8342 | 3766008 | 2.0287 | 0.0272 |
| test parallel lane sums in spare decode rows | 4607628 | 4579153 | 0 | 8842 | 4616470 | 2.4131 | 0.0346 |
| profile the local masks and prepare the 32K sign comparison | 4200663 | 4170845 | 0 | 8808 | 4209471 | 2.2592 | 0.0216 |
| assess precision by visit and routing over the full prefix | 5702873 | 5666163 | 0 | 10406 | 5713279 | 2.9764 | 0.0268 |
| test matching expert arithmetic with sparse weight masks above one row | 10081024 | 10014606 | 0 | 28618 | 10109642 | 5.6819 | 0.0592 |
| compare two-pass single-row QKV with lane-grouped wide sums | 15024879 | 14948421 | 0 | 25397 | 15050276 | 7.6069 | 0.0515 |
| trace the signed SWE margin at visit 10 position 149 | 18054824 | 17995455 | 0 | 24250 | 18079074 | 8.6431 | 0.0684 |
| combine the validated row exchange and grouped K masks | 8767256 | 8731958 | 0 | 13979 | 8781235 | 4.3343 | 0.0509 |
| account for the 1M byte-correction pool in all graphs | 2442113 | 2394203 | 0 | 4680 | 2446793 | 1.5282 | 0.0323 |
| scale W13 and router products and isolate TRISC address loads | 7643412 | 7349139 | 0 | 17778 | 7661190 | 6.0050 | 0.0450 |
| cancel QKV bias across contraction lanes | 9034852 | 8965478 | 0 | 22412 | 9057264 | 5.0377 | 0.0787 |
| cut vector spills when forming the four QKV rows | 7464535 | 7366903 | 0 | 13911 | 7478446 | 4.2843 | 0.0600 |
| measure folded QKV and signed TP with weight-side expert masks | 5760994 | 5725956 | 0 | 10785 | 5771779 | 3.0021 | 0.0264 |
| reuse each masked QKV tile across both input terms | 6411895 | 6376093 | 0 | 14442 | 6426337 | 3.4145 | 0.0406 |
| size the 1M candidate with complete trace and sampler allocations | 5657793 | 5627825 | 0 | 8182 | 5665975 | 2.8182 | 0.0396 |
| trace the first remaining SWE divergence at visit 15 | 4057785 | 4039757 | 0 | 7359 | 4065144 | 2.0545 | 0.0240 |
| restore two-byte QKV weight pages and verify all 96 matrices | 3999454 | 3979596 | 0 | 4162 | 4003616 | 1.9172 | 0.0263 |
| reduce rounding in the gated attention output product | 5266089 | 5235463 | 0 | 9151 | 5275240 | 2.7052 | 0.0391 |
| return expansion clocks and comparison counts on distinct pages | 2720281 | 2708314 | 0 | 4712 | 2724993 | 1.3675 | 0.0180 |
| integrate tiled long prefill and the ninth correction bit | 14993753 | 14931886 | 0 | 21314 | 15015067 | 7.3203 | 0.0718 |
| measure scheduled folded projections on a 32K causal history | 1751032 | 1745479 | 0 | 3165 | 1754197 | 0.8692 | 0.0084 |
| fix FP16 tie rounding across the precision transition at visit 24 | 2454102 | 2446833 | 0 | 4758 | 2458860 | 1.2272 | 0.0131 |
| align half-word conversion and check signed halfway values | 6163417 | 6111479 | 0 | 7327 | 6170744 | 3.1532 | 0.0637 |
| reduce repeated masked QKV weight reads in distributed prefill | 2956099 | 2909069 | 0 | 5304 | 2961403 | 1.7520 | 0.0243 |
| trace the remaining signed expert margin with matching weight upload | 868069 | 854781 | 0 | 1613 | 869682 | 0.5127 | 0.0072 |
| check signed QKV against every routed set through 32K | 1334133 | 1325211 | 0 | 2026 | 1336159 | 0.6825 | 0.0087 |
| prefetch half of the grouped router while preparing its input | 4074740 | 4050995 | 0 | 9925 | 4084665 | 2.2074 | 0.0281 |
| precompute sparse QKV masks for one token | 2011440 | 1998721 | 0 | 3452 | 2014892 | 1.0393 | 0.0127 |
| evaluate corrected binary16 output projection with paired QKV loads | 943876 | 935293 | 0 | 1471 | 945347 | 0.5016 | 0.0083 |
| keep signed QKV through a switch to cheaper attention and experts | 3393583 | 3368772 | 0 | 6943 | 3400526 | 1.8237 | 0.0293 |
| profile all decoder buckets on private real continuations | 5223939 | 5192218 | 0 | 7936 | 5231875 | 2.6481 | 0.0195 |
| reduce bias in the router partial sums | 10487052 | 10421257 | 0 | 24028 | 10511080 | 5.6560 | 0.0549 |
| separate the 8-row attention layout from the incompatible instruction sequence | 173180 | 172350 | 0 | 110 | 173290 | 0.0800 | 0.0014 |
| audit real-history stage totals and timing medians | 778103 | 774234 | 0 | 538 | 778641 | 0.3622 | 0.0023 |
| compare real text stage gaps and schedule the compact workspace | 1369806 | 1365067 | 0 | 1328 | 1371134 | 0.6371 | 0.0113 |
| integrate high-only sparse expert weights and four-row loads | 2682347 | 2671449 | 0 | 2906 | 2685253 | 1.2720 | 0.0164 |
| validate the combined signed and sparse projections | 3247581 | 3236005 | 0 | 2917 | 3250498 | 1.5037 | 0.0087 |
| share the compact KV expansion across prefill widths | 8010443 | 7917851 | 0 | 15877 | 8026320 | 4.5430 | 0.0369 |
| switch tile geometry inside the fused decoder for the attention stage | 4162778 | 4133558 | 0 | 7100 | 4169878 | 2.1712 | 0.0271 |
| measure projection error and routing through the first global attention visit | 12450324 | 12373515 | 0 | 15643 | 12465967 | 6.1896 | 0.0812 |
| measure row folding at two and four users | 2575062 | 2479841 | 0 | 6926 | 2581988 | 2.0307 | 0.0321 |
| check offset nine-bit KV in the fused 48-visit model | 2040441 | 1998500 | 0 | 7400 | 2047841 | 1.4309 | 0.0298 |
| bound lossless expert packing for an expanded 1M cache | 3009377 | 2981885 | 0 | 6355 | 3015732 | 1.6669 | 0.0269 |
| audit aligned continuations and generated-only position buckets | 10097333 | 10030744 | 0 | 16968 | 10114301 | 5.2237 | 0.0594 |
| design mixed precision cache schedules for 1M | 6059804 | 5991816 | 0 | 14514 | 6074318 | 3.5212 | 0.0409 |
| validate compact middle banks and instrument expert choices | 4825844 | 4790752 | 0 | 8032 | 4833876 | 2.5183 | 0.0202 |
| forecast per-task timeouts using recorded cache hits and measured step costs | 4741473 | 4723127 | 0 | 6567 | 4748040 | 2.2987 | 0.0300 |
| isolate page-boundary feedback after independent 127-token prompts | 12950548 | 12895087 | 0 | 16190 | 12966738 | 6.2493 | 0.0523 |
| fit 40 expert pages in the full-history L1 partition | 4634643 | 4623317 | 0 | 2382 | 4637025 | 2.0352 | 0.0126 |
| fix the missing compute-core callback relocation | 4263718 | 4247179 | 0 | 5653 | 4269371 | 2.0573 | 0.0176 |
| compact two- and four-row activation exchange | 16792828 | 16726082 | 0 | 21835 | 16814663 | 8.0978 | 0.0732 |
| validate compute-core callback addresses offline before queueing variants | 3269616 | 3258883 | 0 | 3617 | 3273233 | 1.5341 | 0.0134 |
| screen signed scaled projections and compact history on both short corpora | 5541545 | 5468462 | 0 | 6555 | 5548100 | 3.0342 | 0.0652 |
| isolate 8-row SDPA geometry from scaled projection operands | 8336042 | 8285158 | 0 | 11689 | 8347731 | 4.1887 | 0.0553 |
| test dense signed scaled QKV after the paired-cache boundary | 6303625 | 6257881 | 0 | 11189 | 6314814 | 3.3167 | 0.0490 |
| share the immutable router weights across prefill rows | 8566739 | 8457141 | 0 | 13131 | 8579870 | 4.7849 | 0.0546 |
| compare transition points on real 32K histories with identical weight allocation | 5648025 | 5605529 | 0 | 11946 | 5659971 | 3.0600 | 0.0305 |
| parallelize masked router projections and selection for short prefill | 5850016 | 5800175 | 0 | 11525 | 5861541 | 3.1798 | 0.0455 |
| fold two and four short rows directly from contiguous stripe transfers | 6915753 | 6863756 | 0 | 12146 | 6927899 | 3.6473 | 0.0468 |
| audit prompt and generated precision separately over the cache sweep | 5290783 | 5247489 | 0 | 7532 | 5298315 | 2.7466 | 0.0309 |
| localize the attention completion signal to the six head reducers | 19778880 | 19671970 | 0 | 28432 | 19807312 | 9.8613 | 0.0773 |
| screen the changed MoE reduction across all visits at tight L1 | 8840400 | 8733091 | 0 | 21064 | 8861464 | 5.1943 | 0.0618 |
| check prefetch of tiny attention terms and direct B2 and B4 assembly | 9104658 | 9029259 | 0 | 17074 | 9121732 | 4.8979 | 0.0512 |
| issue eight contiguous router products at once on prefill | 4495773 | 4459967 | 0 | 10794 | 4506567 | 2.5022 | 0.0254 |
| isolate the effect of lowering precision in each stage after visit 24 | 6751483 | 6647778 | 0 | 11181 | 6762664 | 3.9360 | 0.0540 |
| measure long-context changes at fixed scaled projection weights | 1724850 | 1714196 | 0 | 1413 | 1726263 | 0.8274 | 0.0099 |
| correct the split reader cursor for sharded router columns | 3682028 | 3666996 | 0 | 6353 | 3688381 | 1.8412 | 0.0229 |
| score real-text decode on the timing traces with all five batch buckets | 6320656 | 6293692 | 0 | 8181 | 6328837 | 3.0604 | 0.0681 |
| reduce vector work in offset KV expansion during decode | 6500956 | 6478657 | 0 | 8120 | 6509076 | 3.0947 | 0.0597 |
| size additional prompt traces at 1M and compare resumed requests | 8808555 | 8775802 | 0 | 12707 | 8821262 | 4.2806 | 0.0471 |
| preflight folded experts with direct head arrivals on five decoder widths | 8160344 | 8132776 | 0 | 10054 | 8170398 | 3.8758 | 0.0365 |
| model asynchronous SWE requests and measured tool waits | 4420272 | 4404433 | 0 | 6514 | 4426786 | 2.1490 | 0.0170 |
| qualify folded expert projections against all routes and independent branches | 8559176 | 8510324 | 0 | 10107 | 8569283 | 4.1992 | 0.0261 |
| trace the first B1 divergence at position 512 | 16589798 | 16501340 | 0 | 17306 | 16607104 | 8.0004 | 0.1129 |
| verify the corrected router and time mixed cache with 1M allocated | 3709258 | 3689601 | 0 | 4257 | 3713515 | 1.8034 | 0.0662 |
| repair prefill cache accounting across mixed visits | 3561723 | 3539364 | 0 | 4810 | 3566533 | 1.7870 | 0.0330 |
| integrate exact carry on offset-nine compact visits | 4666760 | 4646737 | 0 | 5030 | 4671790 | 2.2201 | 0.0261 |
| fit additional prompt traces by measuring live state storage | 3218217 | 3196077 | 0 | 8686 | 3226903 | 1.8030 | 0.0349 |
| reserve L1 for prompt and decode semaphores on all traces | 2796102 | 2756458 | 0 | 3176 | 2799278 | 1.5468 | 0.0231 |
| validate the 1472-token scheduling boundary and cost the additional prompt traces | 10469314 | 10396432 | 0 | 14662 | 10483976 | 5.3281 | 0.0442 |
| isolate the folded QKV and tiny head interaction | 1262741 | 1248683 | 0 | 2876 | 1265617 | 0.7270 | 0.0095 |
| time mixed cache with unfolded QKV and folded experts | 3142856 | 3080237 | 0 | 8200 | 3151056 | 2.0610 | 0.0261 |
| compare cache writes across folded input and controller variants | 8980706 | 8903212 | 0 | 14279 | 8994985 | 4.7524 | 0.0372 |
| enforce one producer for folded two- and four-row input | 12197799 | 12106245 | 0 | 20809 | 12218608 | 6.4073 | 0.0528 |
| reuse captured candidate traces for teacher forcing | 3974467 | 3913980 | 0 | 9547 | 3984014 | 2.4314 | 0.0217 |
| audit all 48 prefill and decode visits on both short inputs | 12824580 | 12728863 | 0 | 25843 | 12850423 | 6.8910 | 0.0643 |
| check the full 1M pool with shared expert down weights and live residual slots | 6088846 | 6033259 | 0 | 9102 | 6097948 | 3.2221 | 0.0280 |
| integrate measured wide attention schedules for paired visits | 7172149 | 7129734 | 0 | 14720 | 7186869 | 3.7800 | 0.0294 |
| isolate the visit-10 routing error with folded experts | 22220159 | 22090976 | 0 | 38843 | 22259002 | 11.4236 | 0.1122 |
| preserve the original expert reductions in the first two banks | 12970302 | 12841963 | 0 | 24438 | 12994740 | 7.1410 | 0.0804 |
| audit served teacher buckets and resumed logits | 12478176 | 12401319 | 0 | 25434 | 12503610 | 6.5927 | 0.0623 |
| reduce wide output projection time with resident mask products | 4734738 | 4672164 | 0 | 10750 | 4745488 | 2.7995 | 0.0400 |
| distribute wide WO over 108 workers | 2476762 | 2456018 | 0 | 4809 | 2481571 | 1.3407 | 0.0209 |
| Total (elapsed) | 2035781096 | 2019770433 | 0 | 3831092 | 2039612188 | 1085.4501 | 12.2371 |

<!-- /measured-costs -->

## Work log

| Attempt | Estimate (agent h) | Actual (h) | Finding |
|---|---:|---:|---|
| Survey | 0.05 | 0.04 | Studied DeepSeek B1 decoder_block's unified RISC roles, CB reuse and in-program fabric and Qwen Flash Next gr_fold's two-phase TP4 line. The checkpoint requires relative bias, sinks, causal conv, residual attention and cross-pass messages. |
| Platform probe and runner | 0.2 | in progress | Measure the read ceiling with the weight tile size and a traced replay. |

## Platform measurement and layer graph

The first attempt (6dcd52de3bb) hit a TT_FATAL before launching the probe because generic_op needs an output. After reset and cooldown, 0fb2cfafbb3 returned a 32-byte sample per reader. Per-chip traced reads of 61–67 MB reached 408.50 GB/s at 110 readers × 8 outstanding 2 KiB pages, 399.06 at 72 × 4, 399.53 at 32 × 4. Writer RISC at 110 × 4 gave 246.26. AICLK read 1350 MHz on all chips under load. Probe and runner took 0.076 h including recovery. These are synthetic rates.

The single-program decoder design uses 72 workers (9×8), specialized attention helpers and a reserved transport row. Each worker owns 32 hidden channels. Each chip owns six Q heads, two KV heads and 288 intermediate channels of each expert. Keep controllers and router replicated to avoid extra collectives. Start with BF16 weights and HiFi4, FP32 accumulation. Layout before optimization, per chip per visit at B1 and 32K, uses the following dependency order.

| Stage | Ready after | Cores | DRAM floor, µs | Math |
|---|---|---:|---:|---|
| Block residual attention, message gates, RMS | visit input, previous pass summary | 72 | 9.22 for four controllers when active, plus norms and queries | four 4608×64 and 64×4608 pairs, three before attention, one before router |
| Q, K, V, gate, relative, sink, dynamic taps | normalized Q/K/V inputs | 70 | 19.35 local, 19.49 global | 2304×2150 local, 2304×2166 global |
| Conv, clip, relative bias, attention | projections and paged history | 72 + helpers | KV 2.05 local or 65.54 global | six heads × 2 × 128 MACs per key, six 16×1024 relative |
| Gated O, TP sum, conv and residual | attention | 72 + transport | 6.91 for O | 768×2304 |
| Block attention, MLP norm, router | updated residual | 72 | 1.15 router | 2304×128 |
| Gate/up and SiTU | top 8 IDs | 72 | 41.47 | 8 × 2304×576 |
| Down and weighted sum, TP sum, conv and residual | activation and route weights | 72 + transport | 20.74 down | 8 × 288×2304 |

The two TP sums and activation-dependent math add to the critical path. Read projection weights while waiting on residuals, then read O while attention runs. Expert weights become available only after selection. Reuse activation buffers by phase. Re-enter physical layers 6–17 twice with the same weights and independent pages. The message inputs come from the previous pass. Each pass restarts from the pre-loop residual.

### Predicted lower bounds

These are planning estimates, not measured model timings. See tt/roofline.py. B16 uses real expert unions from the first 16 positions of the 32-position CPU golden, pending routes from concurrent users. B1 at 32K reads 2.866 GB/chip and needs ≤11.195 ms to reach 50%. The largest contributor is the 2.986 ms spent reading routed weights. Raw storage estimate is 12.84 GiB per chip.

| Context | B1 DRAM ms | B16 DRAM ms |
|---:|---:|---:|
| 128 | 5.004 | 17.346 |
| 4096 | 5.139 | 19.508 |
| 32768 | 5.597 | 26.848 |
| 1048576 | 21.850 | 286.894 |

Useful causal matmul work at 110 cores, 1350 MHz, 64 cycles per tile yields 0.00197, 0.06697, 0.61465 and 105.755 seconds at 128, 4096, 32768 and 1048576. The bandwidth bound dominates short prefill. The 1M B16 point exceeds physical memory even with local window recycling. The 1M B1 point requires local recycling and compact conv state.

## Attempts

| Start UTC | Work | Estimated h | Actual h | Expected and observed |
|---|---|---:|---:|---|
| 15:27:52 | Graph and roofline | 0.06 | 0.04 | Calculated bounds above. Probe completed concurrently. |
| 15:30 | Fused projection stage | 0.35 | 0.06 | Pack outputs in K-minor tile order. Seven projection groups share a dispatch. Avoid six launches and target 19–25 µs of reads for useful weights. |

At fa0fd6f4dc9 the projection stage on injected 32-token inputs took 50.48, 50.53, 50.77, 50.42, 51.03 µs for visits 0, 5, 18, 23, 47. It uses 70 cores and reads 10.322 MB of padded weights (20.16 µs) plus the diagnostic's redundant 10.322 MB of input (20.16 µs). The median gap to weight floor is 30.37 µs. Delivering activations directly from the previous stage can remove the latter read. Relative L2 for raw Q/K/V ≤0.00149 and gain error ≤0.000345 against initial micro FP32. All projected columns compared with BF16 inputs in FP32 matmul gave relative L2 ≤0.000222. The final oracle corpus micro_fp32 corrects an FP32 stride-dependent SiTU rounding difference and is used for further checks.

### Parallel tracks

- Reference b559dbd971d estimated 1 h, actual 0.155 h. The final 32-position oracle matched 48 hidden outputs and 6,401,856 logits exactly. See [reference](reference/README.md).
- Serving stand-in 9ce8141f889 failed architecture registration before any of 22 TTI cases ran. At 9c0042dbe62 all 22 ran in 5.71 s with host sampling (100%). 18 passed. The verbatim echo failure was incoherent output from random weights. The three repetition penalty failures (repeat trap, natural and semantic) were metric saturation at 1.0 unique words, each output a single word. Seeded paired probes changed all three strings. See [per-case evidence](serving/RESULTS.md). These are stand-in outcomes only. EngineCore forced shutdown prompted a reset and cooldown.
- Eval harness fa0fd6f4dc9 estimated 1 h, actual 0.17 h. [Official web card](https://thinkingmachines.ai/model-card/inkling-2-mini/#5-evaluations) GPQA Diamond 86.6%. GPQA dataset access returned 401. No retry. See [harness](evals/README.md).

### Residual path

Estimate 0.15 h to test TRISC2 vector math. Each 32-channel worker can reduce the first row of 5 block states and query products locally in one pass, avoiding SFPU launches and reformatting for each tiny reduction. Test vector FP32 sum of squares with a DRAM loopback before depending on it.

Vector probe 8842326375f returned wrong data. The TRISC cursor uses 16-byte units. The corrected test (0c249a7a218) squared 1,024 FP32 elements per core, reduced the first 16, and verified exact results on all 72 workers and four chips. Median 5.48 µs including input, output and launch. The first block mix build 5de658b006f lacked a runtime argument include. The repaired build in 811fdd4ab71 hung with TRISC2 PC 0xb0e8 on every chip, inside inverse square root. Triage and reset completed. Tried integer estimates plus Newton refinement (5b227c112ce), then eliminated all observed vector spills (70d136f6de0, checked in pack object disassembly). Residual work to here used 0.16 h including the hang.

### Fused residual to projection

Estimate 0.20 h. Saved activation traffic has a 20.16 µs ceiling in the diagnostic. Each token owner mixes its residual sources, applies learned RMS weights and multicasts one row to each consuming worker group. Projection weights start reading on the other NoC before the input arrives. The compiler hit an internal error combining the tilize routine with vector code during offline compilation. Use explicit RVV loads and stores for the row-to-face transformation.

At 6e45bf17926 the residual primitive passed the injected FP32 check for visits 0, 5, 18, 23, 47 at 1 and 32 rows. The five-block case took 57.26/62.78 µs respectively and two blocks took 30.34/33.76 µs. Max absolute error across the cases was below 0.000012. The integrated test stalled on a multicast write barrier (front_io.hpp line 40). The hardware worker rectangle has gaps in translated coordinates. Split the multicast into contiguous rectangles, validate all 72 destinations, and use explicit completion credits.

The multicast correction passed at e30da49c7da, including all chips. Maximum relative L2 of Q/K/V against FP32 was 0.001563. Active time for integration and diagnostics 0.08 h. Actual translated x coordinates are 1–7, 10, 11 and y are 2–9. The stage combines the block mix, normalization, conversion, multicast and GEMM. For one row on visit 1 it saves 17.3 µs over the sum of the isolated mix and projection probes. Serial work across three query groups and the 32-row transfer still need optimization.

| Visit | 0 | 1 | 5 | 17 | 42 | 47 |
|---|---:|---:|---:|---:|---:|---:|
| B1 µs | 43.54 | 63.40 | 131.05 | 184.58 | 81.80 | 209.25 |
| 32 rows µs | 190.84 | 211.51 | 291.15 | 346.41 | 232.42 | 375.25 |

Two in-program FP32 TP4 reductions on the physical square under the 1×4 logical mesh agreed exactly across all ranks at e30da49c7da. The two together, including injected DRAM reads, copies and output writes, took 21.056 / 64.447 / 118.017 µs for 1 / 16 / 32 valid rows.

### Message controllers

Estimate 0.6 h. Use a 24-core group per branch to overlap independent Q/K/V work in the second and third passes. Split each 4608×64 projection across four input stripes and two output tiles. Share eight partial tiles within a branch. A second 64×4608 product uses six output tiles per worker. The three branches together have 6.91 µs of BF16 weights, versus three serial mix and matmul launch sequences. One group handles the subsequent MLP branch. Keep query, message and residual math in FP32.

bda7d6fb1c7 passed QKV and MLP controller checks against FP32 on visits 18, 23, 29, 30, 41 at B1 and B16, all ranks. Max relative L2 0.002463. B1 QKV 184–204 µs, MLP 191–201 µs, B16 QKV 222–247 µs, MLP 224–235 µs. Initial implementation took 0.075 h. The per-token serial reductions are a large target.

### Concurrent stage checks

- The attention stage passed injected layer checks through position 578 after aligning DRAM and L1 page-table reads. At bda7d6fb1c7 the synthetic 32K KV probe took 63.47/171.90 µs for B1 local/global (2.046/65.536 µs of useful KV) and 224.95/2022.66 µs at B16 (32.736/1048.576 µs). Relative error ≤0.00360. At bc83c84cfaa contiguous prefill passed 20 chunk checks including page boundaries and padding. Estimate 2.5 h, actual 0.36 h. Reference short and long estimate 0.55 h, actual 0.365 h.
- Routed experts at 8f3296e606b passed 5 visits including bitwise batch invariance with explicit FP32 copies. B1 97.66 µs versus 62.21 µs routed floor. B16 683 µs and 32 rows 911 µs.
- Wider grouped prefill estimate 2 h to first tests. At 128 tokens measured CPU routes imply 91.21 unique experts, bandwidth floor 0.71 ms per layer. Padding each expert to 32-row multiples costs 100.27 blocks at 0.78 ms. At 512 tokens and 2048 tokens the padded read floors are 1.52 and 4.43 ms. Target 2–3, 4–6 and 12 ms for initial implementation respectively.

### Post-reduction causal convolutions

Estimate 0.3 h. Each of 72 workers owns 32 channels of the reduced FP32 output. Read three previous raw rows per request and one residual stripe. Use a three-slot ring per page. At B1 32K the ideal memory time for reads is ≤0.144 µs per convolution. Avoid a dispatch and a separate DRAM round trip of the TP sum by using pack RISC vector math directly on the reduced CB.

### Fused decoder integration

Estimate 0.8 h to first fused layer golden. On the 72 workers reuse the BF16 distribution buffer in the expert phase. This saves 144 KiB per worker. Transfer FP32 state handles between visits and avoid copies at block boundaries. A fabric send and receive pair runs concurrently on each transport worker. First measurements include two inter-rank reductions per layer. Estimate 0.6–1.2 ms at short B1 from current isolated probes. The convolution probe is queued behind reset after the embedding load timed out. Update the watchdog to stop a timed-out device job before reaping a blocked diagnostic subprocess.

At 5e37418c7cf the convolution test showed a 0.000588 relative error in the batch of 16 on visit 5. Two reads could overwrite the same page-table scratch words on crossing page 16. At 150bd0480ce the fix passed all 24 cases including exact ring updates. Maximum relative FP32 error 7.37e-8. Injected B1/B16/chunk-16 mean 6.17/20.65/28.35 µs. Actual active time for the stage 0.049 h. Wider attention and experts passed first probes. At 128, 512, 2048 rows local attention took 1.076, 4.593, 22.701 ms and global took 1.222, 5.165, 26.441 ms. MoE took 2.122, 3.425, 10.336 ms on visit 0. See [fabric and tail](tt/FABRIC.md).

The complete binary at 150bd0480ce was 79,904 bytes against the default kernel config ring of 70,688 bytes. A scratch compile with size optimization failed on hardware instruction immediates. O2 and specializing the two message cases reduced pack text by 2–4 KiB. The standard mesh worker_l1_size option can reserve an extra 60,416 bytes for the ring with the original binary, preserving the same instructions. Test 1368 KiB of worker memory, allowing 1315 KiB of active buffers and 24 KiB of small L1. Use the plugin's matching option when serving.

### Complete graph and all-visit checks

Estimate 0.45 h. Pass the FP32 visit inputs directly to each fused binary, then separately check the entire autoregressive path against the same prompt. Build persistent graph descriptors with preallocated buffers. Compare traced B1, one active slot in B16 and 16-token prefill chunk logits bit for bit. First fused visit at 578947ccdbc completed in 269 µs for one row and 1169 µs for 16 contiguous tokens including both TP sums. Estimated 25–35 ms for one short decode step before optimization. Integration through this first result took 0.16 h.

At 578947ccdbc the integrated layer passed visits 0, 5, 18, 23, 47, including identical first rows in B1 and contiguous prefill and exact trace replays. Maximum relative L2 on layer output was 0.002373. B1 times were 269, 361, 610, 613, 459 µs. Chunk-16 times were 1169, 1191, 1496, 1429, 1218 µs.

Checkpoint staging estimate 0.08 h. Initial direct decode, layout transforms and upload measured 4.2–5.1 s per physical layer before the concurrent disk preparation. Retain an optional local preprocessing cache of the ~49 GB expert payload in 2048-byte tile order so warm starts can skip those CPU transforms. Target <25 s for 24 cached layers. No change to device math or stored precision. Profiling estimate 0.15 h. Timestamp program boundaries per worker in a separate instrumentation run and use the schedule from that same input to count useful expert reads.

All 48 isolated visit checks passed at 1c86ba4e7d7 in a complete four-chip run. Median residual relative error 0.001106, max 0.004414. Output median 0.001514 and max 0.023287 on visit 40. Above 0.005 on visits 1, 4, 24, 40 and 42. Audit the routing decisions separately. End-to-end 32-position logits from B1, one active row of B16, and two 16-token chunks were bit identical across methods. Against FP32 the mean KL was 0.0006683, p95 0.0020844, top-1 32/32. Short B1 device step median 23.33 ms including a synchronization per token, before sampling. The full run took 174 s including loading and compilation. Actual time on this item 0.059 h. This does not establish served accuracy.

### Traced decoder sweep

Estimate 0.12 h. First isolate context cost by mapping each older logical page to the same 128-token immutable prefix. The current page is private per user. Every scheduled key and value is read and processed. This synthetic sweep exercises the complete token-ID to device logits trace and measures the expert union for each visit on a separate profiled replay. Keep profiling overhead outside timings. The largest page-aligned context that can accept one more token within the specified model maximum is 1,048,448 tokens.

The cbcb08edfa8 measurement stalled on the first memory-mapped expert layer. The watchdog stopped it after diagnostic collection timed out, followed by automatic reset. The revised loader at 3ff4b36c9f2 restores owned column-major shards before transfer. Preprocessing produced 24 local files in about 0.036 h. No checkpoint files are checked in.

### Initial text server

Estimate 0.25 h. Serve synchronous decode with full-logit host sampling as an initial reference point. Use one or 16 rows by active request count, trace the entire 48-visit graph, retain all KV, K/V conv and post-reduction conv histories by physical page, pad partial chunks with disabled positions, and project only the final prefill row. Use a 65,536-token limit with a 131,072-token KV pool in the initial API check. Each 128-token page currently uses 48 × (131072 + 3072 + 55296) bytes per chip. First 128-token prediction estimate 0.5 s at 8 × 60 ms from the short chunk timings. Expect host-sampled single-user decode below 43 tokens/s from the 23.33 ms device step. The queue now pins the committed snapshot at submission.

The first API test at 31fee0bef95 started 16:21:45 UTC with 16 concurrent requests by 16:22:01. The supplied effort setting of `none` still allowed the model to spend a 32-token budget on reasoning. A controlled local reproduction with the same prompt gave no visible sentence. Seeding the assistant text header yielded the requested sentence. An offline check of the pinned Inkling parser confirmed that plain text following this seed is parsed correctly. Keep the normal reasoning path for tool calls and evals. First cached load measured 45.73 s, down from about 130 s. Trace capture at d59018a5e17 failed with a program cache miss because the instrumentation variant had not been warmed. Correct this by warming both programs in 6d25cf86a51.

### Single-row residual attention and gates

Estimate 0.25 h to first result. The serial 2304-channel reduction and two controller passes cost about 190 µs per controlled branch at B1. Partition each branch among 24 workers with 96 channels apiece. Exchange partial dot products and squared norms, run the low-rank projection on eight workers, distribute its 64 outputs and merge on the 24 owners. Target 30–60 µs per controlled branch, or roughly 6–8 ms saved across 48 controlled branches per step plus savings in the earlier passes. Controller weights require 2.304 µs per branch at full chip read bandwidth.

Extend the same reduction tree to 16 rows for exact batch invariance (0.04 h estimate, 0.04 h actual for the implementation). Cost bound for attention multicast is 8 µs/visit from the attention probe, or 0.384 ms per decode step. The two benchmark switches select these paths independently. The vLLM adapter still uses its initial kernels. Standalone and integrated pack-RISC compiles show no whole-vector register spills.

### Wide prompt programs

Initial implementation estimate 0.45 h. At 128 and 2048 tokens the useful QKV MAC floors are 8.3 and 133.5 µs/visit at 1350 MHz HiFi4. Output projection needs 3.0 and 47.7 µs. The initial fused 16-row program would take 8 and 128 invocations, respectively. Use 96 workers in four disjoint 24-worker groups. Each group owns 32 tokens of one branch, reuses the decoder's 16-row fixed reduction tree twice, multicasts normalized stripes, tilizes, then multiplies by three resident 32-channel weight columns per worker. Streaming normalized activations independently to all column owners would read ~660 MB/chip at 2048 rows even with one shared input, costing at least 1.29 ms. The same grouping can produce the router input for grouped expert prefill. Check against the exact supplied rows and repeated tile groups. The 96-worker attention, two-row fabric exchange and grouped experts require different core layouts and L1 lifetimes. Size these programs and measure boundaries before further fusion.

The wide front implementation took 0.034 h to a committed probe. Output projection estimate 0.12 h. At 2048 rows, having all 72 columns read a private copy of the context would read 226 MB. Partition into three multicast groups of 24 columns, one source per input tile in each group. This lowers the traffic floor from 0.486 to 0.062 ms including weights and output. Overlap eight-row-tile broadcasts with accumulation on the prior eight.

### TTI API test record

Suite commit 024254b3abed6b4e428c56d08ef9e5f17a483182. See [stand-in startup, cases and failure details](serving/RESULTS.md) for 9ce8141f889 and 9c0042dbe62. The random stand-in has no language ability. Its four failures were the verbatim echo and all three repetition-penalty diversity checks. The real checkpoint uses host sampling on every step of 31fee0bef95. The server runs the API tests before the three cold 128/128 timings. Analysis and explicit visible mode estimate 0.10 h.

**31fee0bef95, real TP4.** The first server job on that commit returned 14/22 in 1012.32 s. Server exited cleanly, test command returned failure. Report directory 1797610818879233300. All failures are visible-content defects in this configuration. No checks were waived.

| Failed case | Evidence |
|---|---|
| stop_seq0 | Null content. Independent greedy replay returned finish reason stop and stop reason Stop after 15 tokens, during reasoning. The stop string worked. |
| coherence_verbatim_echo | Null content in 32 tokens. The same text with the assistant text header gave the exact sentence. |
| non_uniform_seeding | Seed 1 returned null content before the variation check. Seed 0 also reached 50 tokens with no visible text on a direct replay. |
| frequency_penalty 1.2, repeat_trap | Empty reply at seed 4. |
| frequency_penalty 1.2, semantic_repetition | Empty reply at seed 2. |
| repetition_penalty 1.5, repeat_trap | Empty reply at all five seeds. |
| repetition_penalty 1.5, natural_repetition | Empty reply at all five seeds. |
| repetition_penalty 1.5, semantic_repetition | Empty reply at all five seeds. |

All other cases passed, including the lone seed, temperature zero, logprobs, top-k, top-p and three presence penalties. Direct greedy completion of nine copies of the word red repeated the same token eight times unpenalized. Frequency penalty 1.2 changed the fourth token. Repetition penalty 1.5 changed the first. This verifies a sampling effect and leaves the empty-reply defect open. A strict opt-in visible answer header passed offline rendering, preserving the supplied template for normal and tool prompts. Recheck live on the next serving build.

**Initial served speed.** At 128 in, 128 out, three cold prompts on a warm server, TTFT was 494.32, 485.94, 488.36 ms, mean 489.54 ms. Decode 35.36 tokens/s per user and total, 30.92 including prefill. Host sampled 100%. The 5.00 ms device DRAM floor is 17.7% of the served step. With one full routed weight read per visit the TTFT planning floor is 49.78 + 5.00 = 54.78 ms (11.2%), assuming all experts route. The short matmul floor alone is 1.97 ms. Using the [card](https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/5703cc202c340ac1bfcaa761345d5fd4cfc1d21c/README.md) rounded 5.4B effective active and 26.4B physical parameters, the TTI ceilings are 207.41 tokens/s and 23.57 ms. This is 17.05% and 20.77×, below FUNCTIONAL because TTFT exceeds 235.71 ms. COMPLETE needs 103.70 tokens/s and 47.14 ms. The spec asks for 100 ms. Wall time of the first full job including startup and speed 0.311 h.

### Baseline decode and part gaps, 6d25cf86a51

All timings use a 1×4 trace with a repeated immutable prefix page and one writable page per user. This measures the specified amount of device work with synthetic history and real router decisions. It does not demonstrate capacity for 16 independent long prompts. The long context is rounded down to allow the next token. Five timings per point, median of synchronized traces, device token to device logits. The separate profiled replay agreed bit for bit with the timed replay. Estimate 0.12 h, 0.086 h initial profiling work plus 0.024 h stage analysis. Job lasted 0.0194 h, with 43.46 s spent loading.

The second table gives measured / DRAM floor / gap in µs over all 48 applications. A worker's end timestamp is taken after the last producer arrives. Group stages with overlapping reads, particularly O, whose weights stream during attention. The remaining time is the difference between the uninstrumented whole step and the instrumented worker intervals. It includes head, embedding and gaps. The DRAM-only floor for TP and conv excludes the cost of transfers over Ethernet. The original estimates count the padded 201,024-column head. The loaded tail actually uses 200,064, a 2.16 µs correction in the next revision.

| Batch | Prefix | Step ms | DRAM ms | Utilization |
|---:|---:|---:|---:|---:|
| 1 | 128 | 23.2602 | 5.0036 | 21.51% |
| 1 | 4,096 | 23.5258 | 5.1386 | 21.84% |
| 1 | 32,768 | 24.2491 | 5.5974 | 23.08% |
| 1 | 1,048,448 | 52.8066 | 21.8483 | 41.37% |
| 16 | 128 | 59.9421 | 15.8842 | 26.50% |
| 16 | 4,096 | 65.0442 | 17.9523 | 27.60% |
| 16 | 32,768 | 77.7623 | 25.3623 | 32.62% |
| 16 | 1,048,448 | 528.7010 | 285.3297 | 53.97% |

| Batch | Prefix | Block mixes + gates | QKV | Attention + O | Two TP sums, conv, barriers | Router + experts | Tail + remaining |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 128 | 12644 / 226 / 12418 | 1090 / 930 / 160 | 2923 / 351 / 2572 | 1364 / 3 / 1362 | 4540 / 3041 / 1498 | 700 / 452 / 248 |
| 1 | 4,096 | 12648 / 226 / 12422 | 1088 / 930 / 158 | 3148 / 486 / 2661 | 1380 / 3 / 1377 | 4542 / 3041 / 1500 | 721 / 452 / 269 |
| 1 | 32,768 | 12647 / 226 / 12421 | 1090 / 930 / 159 | 3853 / 945 / 2908 | 1404 / 3 / 1401 | 4528 / 3041 / 1486 | 728 / 452 / 276 |
| 1 | 1,048,448 | 12645 / 226 / 12419 | 1088 / 930 / 158 | 30437 / 17196 / 13241 | 3166 / 3 / 3163 | 4538 / 3041 / 1496 | 933 / 452 / 481 |
| 16 | 128 | 20278 / 226 / 20053 | 2725 / 930 / 1795 | 7367 / 536 / 6832 | 5924 / 46 / 5878 | 22604 / 13694 / 8910 | 1043 / 452 / 590 |
| 16 | 4,096 | 20237 / 226 / 20011 | 2724 / 930 / 1794 | 12311 / 2697 / 9615 | 6220 / 46 / 6174 | 22591 / 13601 / 8990 | 961 / 452 / 509 |
| 16 | 32,768 | 20348 / 226 / 20122 | 2726 / 930 / 1796 | 24241 / 10037 / 14204 | 6912 / 46 / 6866 | 22604 / 13671 / 8933 | 931 / 452 / 478 |
| 16 | 1,048,448 | 20188 / 226 / 19962 | 2726 / 930 / 1796 | 450821 / 270051 / 180770 | 31883 / 46 / 31837 | 22407 / 13624 / 8783 | 676 / 452 / 223 |

At B1 with 32,768 cached tokens the message visits account for 9.75 ms in the two block mixes, versus 2.76 ms in plain visits. B16 routed a mean 36.48 distinct experts per visit. For B1, router collection and scheduling averaged 14.47 µs per visit. A wave of eight experts took 67.56 µs from latest gate/up reader start to latest completion, 1.14 µs for the writer barrier, 4.29 µs gathering activations. The down reader interval overlaps earlier reads on other cores, so its isolated 9.42 µs delta does not represent the 20.74 µs whole-chip down read. Combined reads and math are the meaningful comparison in the table. The pressure on attention increases at long context. At B1 and the target prefix, cutting only the mix phases to zero would still leave about 11.73 ms, above the 11.19 ms target.

### Short adapter accuracy and divergence

At 6d25cf86a51 on 553 scored positions, mean KL 0.01808, p95 0.04317 and top-1 96.02%. The first 128 positions had mean 0.05236, p95 0.21132, top-1 92.19%. Final cold and resumed chunk-prefill logits were bit identical. Final chunk vs single-step logits differed by up to 4.46588 on position 578. This is a defect. The initial short check took 0.0204 h on device. Budget 0.2 h to localize. Test adjacent shape transitions on a common prefix and report the first layer that diverges. The attention reduction splits each sequence among 32 cores in B1 and two in B16. Once the third page is present this can change BF16 rounding.

Standalone B1 (790c6958674) and B1/B16 (bf42b9d305d) align all 18 branch cases across batch sizes with bit-exact first rows. Isolated controlled B1 takes 28.6–32.7 µs against the 30–60 µs target. Largest relative error 0.00301 on the single row at visit 41. Integrated speed and final logits remain separate checks.

### Activation distribution

The 8b8e978196a probe passed visits 0, 5, 18, 23 and 47 and first-row batch equality. At B1 32K, 20.4734 ms or 27.34%, a 3.78 ms gain vs an expected 6–8 ms. B16 regressed to 113.039 ms (22.45%). Front + MLP fell to 8.25 ms on B1 but rose to 53.99 ms for B16. The isolated stripe probes account for about 2 ms of the B1 total, leaving roughly 6 ms for distribution and synchronization. The 24 concurrent multicasts contend on overlapping routes. Test staggered unicast and direct 16-row half-tile placement. Target 4–6 ms more reduction at B1 and >25 ms at B16. Estimate 0.12 h. Fit the fixed-order attention experiment by reclaiming 33 KiB of unused space in the striped input.

Output projection (f11be068b10) passed repeated rows and TP4 checks. Visit 5 took 146 µs at 128 and 1682 µs at 2048, above even the 486 µs private-copy bandwidth bound. Wide front (e403f518757) passed all 20 cases. At 128 rows QKV/MLP times were 899/171 µs on visit 0, 2640/167 on visit 5 and 3505/506 on visit 18. Apply the same direct transfers if the improvement is confirmed. First wide output implementation took 0.044 h.

The attention-only probe at 359f3d108b7 found no B1 vs B16 mismatch through 255, then 16 differences at 256 with the same projected input. Storing a fixed split index per page avoids changing the BF16 probability scale when the scheduler changes the number of active rows. Check all layers.

Wide projection direct delivery estimate 0.08 h. Each 24-worker group can move a 32×2304 BF16 activation in 24×3×2 unicast transfers per sender at 1 KiB each, around 3.4 µs at 32 B/cycle injection per sender, excluding overhead. Target <500 µs per 128 QKV visit without controllers. The same distribution of 8-tile contiguous reads bounds output projection local injection at 73 µs for 2048 rows. Target <300 µs vs 1682 µs.

At dc33f62869f all 256 initial logit vectors agreed. The first mismatch at position 256 arose in visit 1's attention residual (relative L2 3.45e-6), then amplified to 0.00304 at visit 47. 323 positions differed, max absolute logit difference 15.485. This confirms the attention experiment at full-model level. Chunked short KL mean 0.01964, p95 0.04188, top-1 95.48%. Time to reproduce about 0.08 h, including 0.023 h of device time.

### Wide prompt integration

Estimate 0.25 h. Keep residual activations in a bounded set of row buffers across the three loop passes. The 96-worker front, 96-worker attention, 72-worker projection, 72-worker plus transport TP reduction and 72-worker expert plan use different ownership and staging areas. Combining the live QKV and attention scratch sizes exceeds 1368 KiB per worker. Each TP reduction has private transport cores requiring a common CB address map. Check the seven programs per visit and measure the residual cost of separating stages. Following the initial wide timing data the expected prefill time for 128 rows is 0.2–0.4 s vs 0.49 s on narrow chunks. This experiment remains isolated from default serving.

At e7c0abf8fbe all five integrated isolated tests passed exact B1 vs B16 equality at row zero. Times in µs for visits 0, 5, 18, 23, 47 were 223, 222, 268, 270, 234 for B1 and 1068, 1017, 1336, 1276, 989 for contiguous 16. At 678c4a907d8 projection fell from 146 to 47.1 µs at 128 rows and 1682 to 503 µs at 2048. The latter misses the 300 µs estimate. Revisit after the combined profile.

### Precision attribution

Estimate 0.15 h. Probe 579 positions under software rounding at linear inputs and expert weights to distinguish expected BF16 arithmetic effects, discrete router changes, and possible implementation defects. This is a separate diagnostic with FP32 attention. Do not use the rounded results as the reference. The 0–127 KL tail predates any change of page partitioning.

### Fixed partitions and direct activation delivery

At e7c0abf8fbe all logits at all 579 positions were identical for single-token and contiguous 16-row execution, maximum absolute difference zero. For 553 scored tokens, KL mean 0.01996, p95 0.05010 and top-1 95.84%. Positions 0–127 had KL mean 0.02955, p95 0.1582 and top-1 92.19%. This is a diagnostic on the TT graph.

The direct transfer and partition changes together save 6.921 ms at B1 and 37.928 ms at B16 at the target context, above the estimated 4–6 and 25 ms respectively. About 0.15 h elapsed including the attention comparison. Trace timings use the same synthetic prefix protocol as 6d25cf86a51. The second table gives measured / DRAM floor / gap in µs.

| Batch | Prefix | Step ms | DRAM ms | Utilization |
|---:|---:|---:|---:|---:|
| 1 | 128 | 12.3857 | 5.0036 | 40.40% |
| 1 | 4,096 | 12.7978 | 5.1386 | 40.15% |
| 1 | 32,768 | 13.5525 | 5.5974 | 41.30% |
| 1 | 1,048,448 | 42.0965 | 21.8483 | 51.90% |
| 16 | 128 | 53.9137 | 15.8842 | 29.46% |
| 16 | 4,096 | 62.5437 | 17.9678 | 28.73% |
| 16 | 32,768 | 75.1114 | 25.3701 | 33.78% |
| 16 | 1,048,448 | 526.2508 | 285.3919 | 54.23% |

| Batch | Prefix | Block mixes + gates | QKV | Attention + O | Two TP sums, conv, barriers | Router + experts | Tail + remaining |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 128 | 2581 / 226 / 2355 | 1088 / 930 / 158 | 2098 / 351 / 1747 | 1392 / 3 / 1389 | 4532 / 3041 / 1491 | 694 / 452 / 242 |
| 1 | 4,096 | 2578 / 226 / 2352 | 1091 / 930 / 161 | 2409 / 486 / 1922 | 1518 / 3 / 1515 | 4533 / 3041 / 1492 | 668 / 452 / 216 |
| 1 | 32,768 | 2579 / 226 / 2354 | 1088 / 930 / 158 | 3195 / 945 / 2250 | 1530 / 3 / 1527 | 4530 / 3041 / 1489 | 630 / 452 / 178 |
| 1 | 1,048,448 | 2578 / 226 / 2353 | 1088 / 930 / 158 | 30066 / 17196 / 12870 | 2915 / 3 / 2912 | 4533 / 3041 / 1492 | 915 / 452 / 463 |
| 16 | 128 | 16587 / 226 / 16361 | 962 / 930 / 32 | 7665 / 536 / 7129 | 5195 / 46 / 5149 | 22586 / 13694 / 8891 | 919 / 452 / 467 |
| 16 | 4,096 | 16586 / 226 / 16360 | 964 / 930 / 34 | 16165 / 2697 / 13468 | 5343 / 46 / 5297 | 22670 / 13617 / 9053 | 817 / 452 / 364 |
| 16 | 32,768 | 16586 / 226 / 16360 | 965 / 930 / 35 | 28121 / 10037 / 18084 | 6049 / 46 / 6003 | 22425 / 13679 / 8746 | 966 / 452 / 514 |
| 16 | 1,048,448 | 16589 / 226 / 16363 | 964 / 930 / 34 | 454044 / 270051 / 183993 | 30916 / 46 / 30870 | 22510 / 13687 / 8823 | 1228 / 452 / 776 |

### Async scheduling, direct continuation and device sampling

Estimate 0.12 h to wire and check, then 0.25 h to run the parameter suite. At B1 the 128-position step fell by 10.87 ms. Adding 74 µs sampled on the device with resident token feedback should allow 75–80 tokens/s through vLLM vs 35.36 with host sampling. Eight 16-token chunks still require at least 0.4 s at current timings. Only explicit enable_thinking=false without tools selects the text continuation. Keep tool prompts, default thinking and model-card eval formatting unaltered.

At e7f1786b048 the standalone sampler and adapter passed three delayed readbacks, page-only updates, row movement, host transitions, trace selection and reseeding. The updated adapter also passed the CPU paging and template checks. Integration to first run took 0.035 h.

At d797892d76b wide prefill passed visits 0, 5, 18, 23 and 47. Grouped eager seconds / HiFi4 FPU utilization were 0.43247 / 0.114% (32), 0.44004 / 0.447% (128), 0.52010 / 1.53% (512), 1.72935 / 1.90% (2048). 128-row KL mean 0.04643, p95 0.19894 and top-1 92.97%, which misses the goal. At 512 rows, 501 scored, 0.02694, 0.05501 and 96.21%. Elapsed to combined measurements 0.20 h. At 678c4a907d8 direct QKV at visits 0, 5 and 18 took 207, 594 and 1504 µs for 128, down by 692, 2046 and 2001 µs from the original wide projection. MLP remained 170, 170 and 515 µs.

CPU rounding at a3082b363e2 of linear weights and inputs alone gives 0.02374 mean, 0.04577 p95, 97.11% top-1 and 5,775 changed expert sets in 27,792 token-visits. Large early divergence also appears here with FP32 attention. For NVFP4 experts, test deferring the outer scale until after GEMM to retain the exact product of E2M1 and E4M3.

### Wide prefill trace experiment

Estimate 0.07 h to capture and 0.15 h to check ordered computation against narrow chunks. The difference between 32 and 128 rows was only 7.6 ms in eager mode. Summing standalone times predicts a ~0.15 s trace at 128, saving ~0.29 s. The initial trace uses fixed positions. Dynamic chunk bounds will come from the page table in a separate test.

### Residual cost breakdown

Estimate 0.05 h. At 32K B1, 2.579 ms in residual mixing and distribution exceeds the 0.226 ms DRAM bound by 2.353 ms. Isolate the normalization, residual exchange, controller low-rank products and final normalization with 14 timestamps on each writer. The 16-row reduction currently repeats the same 24×16 all-gather calculation on 24 workers. Splitting the 16 rows among 16 workers for the softmax could remove up to 15 of 16 serial softmax calls per group.

Dynamic wide comparison estimate 0.15 h. Test the 579 short positions in 111, 128, 97, 121 and 122-token chunks on a 128-row trace, keeping absolute positions and valid counts in an extra 16 words after the page table. Compare the first 16 residuals and outputs at every visit and all 579 logit vectors with a contiguous 16-row trace. The warmup includes a dummy projection before capturing either shape.

### Parallel residual reduction

Estimate 0.15 h. At B16 each stripe loads 24×16×64 bytes and evaluates 16 or 32 softmaxes. Send each 64-byte partial to a single token owner for normalization, then return one 64-byte coefficient line. Vectorize the final RMS over tokens. Estimated savings of 15–35 µs per 16-row branch and 2–4 ms per B16 step. Keep scalar token work for B1. A separate opt-in degree 4/4 rational approximation in squared gate input on [0,8.5] replaces exp, float sample max absolute error 3.23e-7, targeting a 25% reduction in gate evaluation.

### API regression and greedy sentinel

**c80afc8a636**, TTI 024254b3abed6b4e428c56d08ef9e5f17a483182. 11/22 passed in 17.41 s, output directory 1797613311726203632. Elapsed job 0.038 h. Computed 1140 prefill tokens and 256 decode steps including 18 host (7.03%). No speed results, since the engine terminated.

- Determinism top_k=1 was an adapter defect. The pinned plugin input_batch.py lines 530–539 forces top_p=0 when k=1. At 17:04:07 the adapter forwarded t=1, k=1, p=0 to pack(), which correctly requires a probability in (0,1]. Model execution terminated. The adapter must map the sentinel to an unrestricted nucleus for the explicit k=1 argmax branch.
- Determinism top_p=0.01 and the nine penalty cases (presence 1.2, frequency 1.2 and repetition 1.5, each with repeat_trap, natural_repetition and semantic_repetition) failed due to that same service defect. All ten received engine-dead or connection errors. Their parameter effects could not be measured on this revision. No waivers.
- The stop, verbatim echo and seed tests passed with direct text enabled. All 22 tests are required again after correcting the sentinel.

Estimated 0.04 h to implement and 0.23 h to repeat. Standalone distributed filtering at 8695013240e passed reference draws, ties, signed seeds and mask checks. Filtered B1/16 4.71/5.22 ms versus serial 60.76/67.73 ms. Expect ~56 ms improvement per filtered decode, with no change to greedy or unrestricted sampling.

### Wide traces and residual profile

At 18770b69b54, all 48 wide isolated checks passed. Traced prefill medians in ms (vs eager, HiFi4 utilization) were 105.08 (362.69, 0.468%) for 32, 181.38 (451.56, 1.085%) for 128, 494.73 (572.57, 1.609%) for 512 and 1882.30 (1889.88, 1.750%) for 2048. The trace saved 270 ms at 128 vs the estimated 290 ms, and 8 ms at 2048. At 128, KL and top-1 exactly reproduce the narrow test's first bucket. Device time ~0.032 h. A full wide prompt is not yet used in the server.

At dbc1cd8afc8, visit 18, QKV controller B1/B16 in µs. Input read 2.82/21.16, products 1.24/18.76, first exchange 1.95/2.14, mix 3.07/47.99, second exchange 1.96/4.24, normalization 1.11/16.67, input distribution 0.91/4.35, down 5.33/22.56, return 3.13/4.13, up and tanh 5.19/67.81, final exchange 1.96/4.46, last norm 0.89/13.29 and store 0.31/0.70. Use these marks to check the predicted gain. About 0.05 h development, 0.004 h device.

At a3082b363e2 software cast of weights alone caused 4,495 token-visit expert set changes and short KL mean 0.01130, p95 0.03523, top-1 97.29%. Independent experiments at 2f89fc5949b showed the inner NVFP4 products are exactly representable in BF16. Folding the per-expert scale into FP32 results before rounding is viable.

### QKV read overlap

Estimate 0.09 h. QKV costs 1.088 ms at B1 including a useful transfer floor of 0.930 ms. The 72-tile expert down block can hold the entire QKV column. The first controller transfer currently stalls after 12 of 48 tiles until the residual paths produce the activation. Share the 48-tile control buffer with the key stream after the KV publish barrier. Expect to hide 0.4–0.6 ms of the 1.088, leaving the 72-tile FPU time and the end of the weight read on shorter visits. Also probe dual NoC experts (expected 0.46 ms at B1 based on isolated medians) and overlapping attention page lookup (~0.08 ms).

At 965f4e14116 the initial 16 rows agreed after each of the 48 layer applications. All 111 first-chunk logits agreed with narrow. The allocation tracker stopped the second replay because the diagnostic projection retained a device output allocated after capture. Keep the tracker enabled and project into a persistent 32-row workspace allocated before capture. Diagnostic adjustment estimate 0.02 h, first test 0.025 h device.

### Low activation term

Inputs-only rounding on CPU changed 5,087 selected expert sets with KL mean 0.01535, p95 0.03249 and 97.65% top-1. Estimate 0.10 h to recover the MLP input residual by writing BF16(x − BF16(x)) into the lower 16 rows of each input tile in the existing distribution phase. The extra 4608 activation bytes per channel recipient at B1 cost 0.11 µs receiver bandwidth at one 32-byte NoC per cycle. Each of 24 senders adds 13.8 KB, 0.32 µs ideal injection plus command overhead. No extra weight reads. Compare against outer scaling alone and separately reducing SiTU rounding. Expect p95 below 0.03 with both on if the CPU rounding experiments predict TT behavior.

At 0eac198c057 the new residual kernel passed 36 tests and B1/B16 equality. Visit 18 mix with coefficient broadcast fell 47.99→25.58 µs, controlled normalization 16.67→10.33, gate evaluation 67.81→57.62 and final norm 13.29→6.44. At B1 the gate part saved 0.65 µs. The 15% gain in gate time at B16 was smaller than predicted. Implementation ~0.04 h before queueing, device ~0.004 h.

At 92ba17f7f31 all 40 isolated MoE probes passed. Deferring both weight factors and adding input and activation remainders gave median relative error 0.000706 B1 and 0.000848 B16. Deferring factors alone gave 0.002282 and 0.002133. Stage time increased from 88.56 to 92.29 µs B1 and from 507.71 to 628.61 µs B16. The integrated test will check the full accuracy effect before choosing terms. Treat the extra ~5.8 ms at B16 as an optimization target.

### Joint accuracy and speed sweep

Estimate 0.08 h plus queue. Reuse the backbone after a 579-position exact replay to time both batch sizes. This avoids an extra 45–90 s of host packing and upload for each integrated experiment. In CPU sensitivity analysis, rounding only router inputs caused 4,965 changed expert sets, KL mean 0.01306, p95 0.04775 and top-1 96.75%. Four CPU runs took ~0.38 elapsed h including contention, above the 0.15 h estimate. The first routing discrepancy can affect all subsequent layers, so counts do not add across experiments.

Accounting correction for subsequent runs. The older floor columns counted all 201,024 checkpoint output rows, while the unembedding uses 4 × 50,016. Count the replicated input norm, FP32 final query, FP32 gains, FP32 post-reduction convolution taps and FP32 histories, BF16 raw KV history, and a 1 KiB factor read per visit for split-scale experts. The additional split activation does not increase required expert weight bytes. Earlier percentages above retain the earlier accounting for reproducibility.

### Prompt stage timings

Estimate 0.08 h development, 0.06 h device. In a sequence starting at zero, run each stage twice on all 48 visits and subtract the original replay time. Verify logits match exactly on every such trace. This captures routing, traffic and real synchronization with the other stages. The prefill test includes scaled expert weights and the row-distributed striped front. Based on 50 µs saved per 16-token branch in controlled layers, four branch groups and 24 such layers, forecast ~154 ms saved at length 2048. Limited additional gains are possible by tracing host launch overhead at that length.

### Sliding window page reuse

Hybrid plan and tests [here](tt/HYBRID.md). Estimate 0.17 h for device-side page selection and comparisons after CPU planning. The uniform pool would require 69.5 GiB per chip for 1,048,576 total tokens. Eight physical buffers and six independent page tables use 13.03 GiB for the same pool at B16, with no weight or cache compression. Each consecutive group of six visits shares a backing store, one page ID per independent group. Absolute table columns remain fixed after eviction. The experimental path activates only from the hybrid allocation interface. The server remains on the uniform interface for its current 22-case test.

On CPU, rounding router inputs alone caused 4,965 changed expert sets, 0.01306 KL mean, 0.04775 p95 and 96.75% top-1. The same rows in the integrated experiment include the residual term in the router as well as the expert matmuls.

### Intermediate batch sizes

Estimate 0.10 h. TTI showed sustained periods with three active users at ~19 tokens/s/user in a 16-row trace. The B16 trace at short context attributes 16.59 ms to front and MLP mixing alone. Smaller buckets could remove up to 12 ms there at B4 plus a fraction of the ~5 ms TP overhead and attention time. Aim for >24 tokens/s/user at B4. Add 2, 4 and 8-row fabric transfers using two partial faces, retaining the exact ordering for activations and attention. Check all common rows after each sampled layer. These are additional diagnostic shapes. Current serving still selects between 1 and 16.

### Checkpoint traffic during validation

Estimate 0.06 h. The cached two-step uploader takes 1.7–2.7 seconds per physical layer in recent validation runs. Each layer uploads ~2 GiB, nominal 65 ms at 32 GB/s aggregate or 250 ms at 8 GB/s. Avoid CPU untilize and retilize by sending cached 2048-byte pages in row layout after cloning to owned memory. Expect to save ~1 s per physical layer. Compare layer outputs exactly on both weight formats and both expert quantizations. This probe is isolated from serving and uses the usual watchdog.

### Async server with parallel filtering and pinned plugin sentinel handling

**a767dbbaff3**, same 22-case suite at 024254b3abed6b4e428c56d08ef9e5f17a483182. **22/22 passed**, no failures, 602.68 s. Report 1797613893864080525. Host sampled 6,058/8,957 steps (67.63%), including the penalty workloads. The device sampled 2,891 full and 8 filtered steps. Uncached prefill 3,464 tokens. Wall time including startup, tests and speed ~0.22 h.

| Users | Input per user | Output per user | Mean TTFT s | Decode per user | Total decode | Total including prefill | Host steps |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 128 | 128 | 0.4071 | 83.00 | 83.00 | 65.34 | 0/381 |
| 16 | 128 | 128 | 5.4926 | 16.07 | 257.10 | 152.52 | 0/127 |
| 1 | 4096 | 128 | 12.8132 | 78.58 | 78.58 | 8.87 | 0/127 |

At 128/128 one user, 40.02% of the 207.41 tokens/s ceiling, 17.27× the 23.57 ms TTFT ceiling. Below FUNCTIONAL on TTFT (235.71 ms limit). A 12.05 ms served step spends 41.50% of its time at the 5.00 ms DRAM floor. The 54.78 ms TTFT planning floor represents 13.46% of measured time. Async and direct kernels together lifted throughput 2.35× over 31fee0bef95. The 16-row prompt path leaves the largest gap.

### Wide activation correction

Estimate 0.08 h. The narrow 59f72534bd1 probe passed all ten checks in 0.006 h of device time, at visits 0, 5, 18, 23, 47 respectively 204,199,247,247,203 μs single row and 938,932,1222,1156,919 μs for 16. Extend scaled weights and activation residuals to wide prompts for the same precision at both sides of a chunk boundary. An extra 4,608 bytes/token per visit written and reread costs at least 0.11 ms at 128 tokens and 1.77 ms at 2,048. The extra projection work may cost more. Polynomial attention saved 0.59–0.83 ms/visit at 2048 in the isolated probe. Test both together for exact equality to serial inference on irregular chunks.

**0ba1092695b**, 0.021 device h. All 96 first-chunk intermediate comparisons were exact (residual and output, 48 visits). Zero differences in the complete 579-token logits over five chunks of length 111, 128, 97, 121 and 122 at irregular offsets and shuffled physical pages. Warm 128-row trace 176.82, 189.50, 186.72, 199.37, 206.75 ms before final projection. This includes progressively more attention work.

**Frozen job storage**, estimate 0.015 h. 74 earlier source trees already account for 92 MiB, and each commit runs an import check over the whole models directory. Future jobs release their own temporary source archives on completion. Keep the revision ledger, logs and external result directories. No measurement change expected.

### Prefetch residuals and controller weights in wide prefill

Estimate 0.07 h. The 96-worker QKV schedule runs 96 successive 16-row groups per worker on a 2048-token controlled visit. Each reads up to 10 × 384 bytes per row plus controller weights. The isolated 16-row initial fetch was 21.16 μs on visit 18, putting the potential saving around 2.0 ms on a QKV visit plus 0.68 ms on the MLP. Move those reads from the worker that distributes the reductions to the weight reader. Two banks for inputs and controls allow the next row group to be queued during the current computation. Expect at least 1.2 ms saved per controlled visit at 2048. Use identical arithmetic and compare all values.

### Joint decoding with scaled expert weights

At e7910ff757e, separate expert factors plus two-term input and activation corrections (XA), vector RMS and rational gates passed the ten checks. Device 0.0056 h. Timings in μs in visit order 0,5,18,23,47 at B1 209,212,256,263,214 and B16 1087,1074,1286,1173,1001. Median single-user increment over 59f72534bd1 ~12 μs/visit, a projected 0.58 ms per step.

Estimate 0.05 h device and 0.025 h setup for an alternate using separate FP32 outer factors alone (S). Same vector RMS and rational gates. Add team attention reduction, overlap QK with softmax and use polynomial exp. The isolated f0480e816eb attention probe saved ~61 μs/local and ~195 μs/global at B16 32K, projecting a ~4 ms reduction over fixed splitting. Move the expert writer's work ahead of the last expert column, a projected 0.73 ms B16 and 0.02 ms B1 from aa6341459e. Compare both against fp32 and test bitwise equality of serial and chunked results before considering either.

**c3776a00ca5**, 0.026 device h. XA, resident QKV weights, dual and trimmed expert reads, fixed partition with fast output broadcast, vector RMS and rational gates. All 579 logit rows matched serial vs 16-row chunks. Short KL mean 0.01606, p95 0.04933 and 96.56% top-1 (553 scored). Versus e7c0abf8fbe mean KL improved 19.5% but 0–127 still contributes 77% of the total KL. Bucket means / p95 / top-1 for 0–127, 128–255, 256–383, 384–511, 512–578 respectively 0.05338 / 0.15986 / 92.19%, 0.00576 / 0.02003 / 97.66%, 0.00407 / 0.01320 / 98.44%, 0.00426 / 0.01935 / 99.15%, 0.00561 / 0.03202 / 94.23%.

Same synthetic replay and live expert unions as before. Stage cells contain measured / floor / excess μs. Combine gates and projection because QKV fetch overlaps the gates. B1 32K improved by 0.514 ms despite the precision change. On the profiled timeline the overlap moved 0.681 ms from QKV into the preceding stage. Together the two phases improved by 0.120 ms. MoE improved 0.149 ms, attention + O 0.198 ms and TP + conv 0.161 ms. B16 32K improved by 2.900 ms. The precision work cost an additional 1.531 ms in its expert stage.

| Batch | Prefix | Step ms | DRAM ms | Utilization |
|---:|---:|---:|---:|---:|
| 1 | 128 | 11.8298 | 5.0086 | 42.34% |
| 1 | 4,096 | 12.2638 | 5.1437 | 41.94% |
| 1 | 32,768 | 13.0390 | 5.6024 | 42.97% |
| 1 | 1,048,448 | 41.5104 | 21.8533 | 52.65% |
| 16 | 128 | 52.0796 | 15.9205 | 30.57% |
| 16 | 4,096 | 59.3602 | 18.0119 | 30.34% |
| 16 | 32,768 | 72.2111 | 25.4374 | 35.23% |
| 16 | 1,048,448 | 522.9015 | 285.3815 | 54.58% |

| Batch | Prefix | Block mixes + gates + QKV | Attention + O | Two TP sums, conv, barriers | Router + experts | Tail + remaining |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 128 | 3547 / 1157 / 2390 | 1893 / 354 / 1538 | 1298 / 6 / 1292 | 4381 / 3041 / 1340 | 712 / 450 / 261 |
| 1 | 4,096 | 3549 / 1157 / 2392 | 2263 / 490 / 1774 | 1362 / 6 / 1356 | 4378 / 3041 / 1337 | 711 / 450 / 261 |
| 1 | 32,768 | 3547 / 1157 / 2390 | 2997 / 948 / 2049 | 1369 / 6 / 1364 | 4381 / 3041 / 1340 | 745 / 450 / 295 |
| 1 | 1,048,448 | 3685 / 1157 / 2528 | 29653 / 17199 / 12454 | 2913 / 6 / 2908 | 4380 / 3041 / 1339 | 879 / 450 / 429 |
| 16 | 128 | 14906 / 1157 / 13749 | 7350 / 539 / 6811 | 4923 / 88 / 4836 | 24072 / 13687 / 10385 | 828 / 450 / 378 |
| 16 | 4,096 | 14905 / 1157 / 13748 | 14597 / 2700 / 11896 | 4869 / 88 / 4782 | 23859 / 13617 / 10242 | 1130 / 450 / 680 |
| 16 | 32,768 | 14902 / 1157 / 13745 | 26570 / 10040 / 16530 | 5714 / 88 / 5626 | 23956 / 13702 / 10254 | 1069 / 450 / 619 |
| 16 | 1,048,448 | 14913 / 1157 / 13756 | 453510 / 270054 / 183456 | 29346 / 88 / 29258 | 23853 / 13632 / 10220 | 1280 / 450 / 829 |

### Reduce live TP rows in the convolution

Estimate 0.075 h. B1 has two valid 16-value vectors in each 32×32 tile. Preserve the paired FP32 reduction order on those vectors and perform the sum in the convolution pack RISC, avoiding full-tile SFPU adds and pack/unpack. At 96 reductions per token a saving of 1 μs per call is 0.096 ms. The first output needs a three-way synchronization per MLP stripe because each 96-channel reader consumes exactly three 32-channel writes, with an upper bound of 0.126 ms from removing the global barrier. Target a combined 0.16 ms B1 gain. Test exact equality over multiple row counts.

### Correct QKV input rounding

Estimate 0.09 h for a decoder trial. All QKV projection workers currently use at most 16 rows. Put the BF16 remainder of the input in rows 16–31 to project in parallel with no additional weight bytes or FPU tile count. Combine both FP32 outputs before the attention prologue. A B1 producer sends at most another 72 × 192 bytes, ~0.32 μs at 32 B/cycle injection and 1350 MHz. The B16 extra payload is 216 KiB, ~5.12 μs per visit per producer. Expect ~0.12–0.3 ms extra B1 latency. Test whether this improves the first 128 positions, which dominate KL.

### Wide stage bounds

Estimate 0.075 h for attribution and the device route-count pass. For 5af85a4b8eb the measured expert time dominates the short prompt. To determine how closely it approaches compulsory weight traffic, record each real expert union and the histogram of 32-row expert blocks for all 48 visits in a separate profiling run. Check final logits are unchanged.

At 5af85a4b8eb, all doubled-stage traces produced unchanged final logits. 128 rows, 169.581 ms, 755 tokens/s, 1.160% useful FPU. 2048 rows, 1680.704 ms, 1219 tokens/s, 1.960%. Savings relative to 18770b69b54 were 11.8 and 201.6 ms with vectorized mixing, rational gates and scaled expert factors. The first 128 positions scored mean KL 0.04754, p95 0.27069, 94.53% top-1. The 2048 performance input cycles through the short fixture. Device time 0.0377 h.

At 8a0e8569d2f, 0.0293 h device, hybrid and homogeneous caches agreed on prefill and prefix boundaries through 3072, cold and shared page reuse, three resident steps and three moved-row comparisons. At 61146f346af both sampled visits agreed at absolute position 1,048,575 on synthetic tables. These are separate from the pending full-context run.

At 9fe8ad892e8 all 25 layer/batch probes agreed on all shared rows including checks against independent fp32 visit inputs. Median visit times for 1, 2, 4, 8 and 16 rows were 217.21, 412.51, 539.76, 737.51 and 1081.32 μs. A 4-row step projects to 26.0 ms for the 48 visits before head and sampling, saving ~26 ms vs padding to 16. Device time 0.0072 h.

### Short eval preflight

Estimate 0.08 h. Docker daemon 26.1.1, data root /var/lib/docker. Use isolated Harbor 0.29.0 from uv with Python 3.12 to keep the pinned vLLM and TT environment unchanged. GPQA remains unavailable after the dataset host's anonymous HTTP 401.

At b248ff36a1a the sampler-only trial stopped in the two-row filtered path. Watchdog collected triage, exited −9 at 17:37:07 UTC after 0.018 h and triggered a board reset and cooldown. The 2/4/8 serving buckets remain disabled pending investigation.

Isolated launcher returned Harbor 0.29.0. The default Docker bridge gateway is 172.17.0.1. Docker storage has 1,021 GiB available. The two-row sampler problem was a missing shape define on PACK, causing a mismatch between participants expected and present in the vote. A corrected standalone run is pending.

### Two-term attention output

Estimate 0.055 h. In the CPU perturbation at visit 6, BF16 rounding before the attention output projection contributed 0.00362 hidden error at early positions. Use the same second-row technique as the QKV trial. No increase in weight or cache bytes. The second activation term uses the bottom two faces already broadcast for the six heads. Allow 1–2 μs extra per visit for the pack-side FP32 sum. Measure short teacher-forced KL and the full step before enabling this.

The isolated 43ae5d6b067 direct upload ran ordinary and scaled weights for visits 0,18,47. On the first five pairs the 1.69–2.20 s load fell to 0.68–0.73 s. Use this as an opt-in experiment on complete 24-layer uploads and compare the cache results.

Last pair at visit 47 unscaled 2.05 → 1.22 s. All six layer outputs matched exactly. Upload probe took 0.008 h device.

### Traced causal prefill over a sliding page pool

Estimate 0.18 h engineering and 0.045 h device. Trace dynamic 128 and 2048 row shapes for hybrid cache and use real long-reference text. At 2048 the 1.681 s median predicts a lower bound of ~27 s for 32K before accounting for the increasing global attention. The previously served 16-row path took 12.81 s for 4096 and would take ~102 s for 32K at constant per-token cost. Look for >3× improvement with exact reuse at page boundaries. Compare next-token logits on the 32K suffix as well as a cold versus shared final projection. Use activation precision selected by variant and six disjoint page groups.

### Corrected wide QKV and WO projections

Estimate 0.16 h. 485a14c355c matched all 96 intermediates and all 579 logits of the narrow XA build. 128-row dynamic chunks took 191.81, 200.51, 198.91, 208.33, 214.89 ms. Device 0.024 h. Additional isolated measurements at 52fa920d47e matched 75/75 grouped outputs and router records, with 3 of 2,895 expert sets changed by XA on injected activations against 14 by S. Ignore that isolated job's timings because the probe used only four replays of an eight-launch trace. A validation check in the timing helper now rejects non-multiples of eight.

For wide QKV and WO, the lower faces are occupied by real input rows. Use distinct BF16 planes and accumulate each product independently in FP32, then combine in the same order as narrow. Extra useful MAC floor ~0.54 ms at 128 and 8.70 ms at 2048 over 48 visits. The current WO implementation costs 2.1/24.9 ms for one plane. Doubling it and the QKV distribution time suggests an extra 5–10 ms at 128, 60–130 ms at 2048. Check exactness across the first 579 tokens.

Wide overlap trial a49929ad841 failed exactness on visit 0, 2048 MLP rows (631,616 values of 4,718,592, largest delta 3.84375). QKV passed and fell from 1897 to 1589 μs. At 128 rows QKV 206 → 214 μs, MLP 129 → 122 μs. The input CB is popped on UNPACK, but its contents stay live on the vector pack RISC. Enforce lifetime by waiting for the output publication two half-groups back, allowing only one speculative fetch. Estimate 0.04 h. Keep disabled until exact.

### Scaled build with early writes and team attention

At c0545647df2, 0.025 h device, the S precision run with pipelined QK, team reduction, polynomial exp, vector RMS, rational gates and early expert writes agreed on every logit across all 579 positions. Mean KL 0.01179, p95 0.04057 and 96.20% top-1 (553 scored). First 128 0.02673 / 0.14321 / 92.19%. Against c3776a00ca5 it lowered mean KL 26.6% but top-1 was 0.36 points lower. These configurations differ in attention arithmetic as well as expert precision. At B1/16 32K it removed 0.602/10.646 ms per step with 0.22/4.00 ms from attention alone. B1 is 1.233 ms from 50%. Same measured / floor / excess in μs as c3776a00ca5.

| Batch | Prefix | Step ms | DRAM ms | Utilization |
|---:|---:|---:|---:|---:|
| 1 | 128 | 11.2674 | 5.0086 | 44.45% |
| 1 | 4,096 | 11.6993 | 5.1437 | 43.97% |
| 1 | 32,768 | 12.4374 | 5.6024 | 45.04% |
| 1 | 1,048,448 | 39.7095 | 21.8533 | 55.03% |
| 16 | 128 | 44.1310 | 15.9282 | 36.09% |
| 16 | 4,096 | 49.2335 | 18.0430 | 36.65% |
| 16 | 32,768 | 61.5652 | 25.5074 | 41.43% |
| 16 | 1,048,448 | 494.7120 | 285.4593 | 57.70% |

| Batch | Prefix | Block mixes + gates + QKV | Attention + O | Two TP sums, conv, barriers | Router + experts | Tail + remaining |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 128 | 3216 / 1157 / 2059 | 1816 / 354 / 1462 | 1334 / 6 / 1329 | 4220 / 3041 / 1178 | 681 / 450 / 231 |
| 1 | 4,096 | 3213 / 1157 / 2056 | 2235 / 490 / 1745 | 1342 / 6 / 1336 | 4222 / 3041 / 1181 | 687 / 450 / 237 |
| 1 | 32,768 | 3217 / 1157 / 2060 | 2962 / 948 / 2014 | 1317 / 6 / 1311 | 4221 / 3041 / 1180 | 720 / 450 / 270 |
| 1 | 1,048,448 | 3356 / 1157 / 2200 | 29012 / 17199 / 11813 | 2264 / 6 / 2258 | 4228 / 3041 / 1187 | 849 / 450 / 399 |
| 16 | 128 | 13950 / 1157 / 12793 | 5635 / 539 / 5096 | 4278 / 88 / 4191 | 19444 / 13695 / 5750 | 823 / 450 / 373 |
| 16 | 4,096 | 13958 / 1157 / 12801 | 10676 / 2700 / 7975 | 4358 / 88 / 4271 | 19337 / 13648 / 5689 | 905 / 450 / 454 |
| 16 | 32,768 | 13950 / 1157 / 12793 | 22423 / 10040 / 12383 | 4858 / 88 / 4770 | 19352 / 13772 / 5579 | 982 / 450 / 532 |
| 16 | 1,048,448 | 13959 / 1157 / 12802 | 439551 / 270054 / 169496 | 20590 / 88 / 20503 | 19302 / 13710 / 5592 | 1310 / 450 / 860 |

### Precision comparison at fixed scheduling and attention arithmetic

Estimate 0.06 h development, 0.06 h device. Keep identical local reductions, dual KV reads, early expert scheduling, fixed attention and one shared set of 24 scaled weight tensors. Cross activation corrections at QKV, WO and MoE over the same 579 input rows and 553 scored positions. A second QKV term costs ~0.3 ms B1 by the distribution bound above, WO up to ~0.1 ms and the expert trial XA ~0.6 ms. Measure the end-to-end step for the endpoints.

At 086aa7a06df all 25 shapes and visits returned identical outputs with local stripe fences and vector TP sums. At 1,2,4,8,16 rows median pairwise savings were 3.41,2.25,8.63,2.51,7.81 μs per visit. The B1 extrapolation 0.164 ms matches the estimate. Visit 47 regressed across shapes so confirm on full traces. Device 0.009 h. At 61146f346af, dual KV reads cut 32K global time to 134.50 μs B1 and 1486.88 μs B16. Local 42.78 and 196.55 μs. Expected total saving ~0.12 ms B1 and ~3.42 ms B16.

### Projection mailbox correction

At 6d8bbd7f48f, the first eager pass stopped after JIT. get_tile_address uses mailbox sends on UNPACK and receives on both MATH and PACK (tt_metal/hw/inc/internal/tt-1xx/dataflow_buffer.inl lines 150–166). I called it inside the PACK-only guard for the new sum. UNPACK never sent the address. The same pattern existed in the wide helper. Withdrawn from the queue before dispatch were ccd84f8f16c, ee0cccf6361 and 392a086c37d. Estimate 0.03 h for a correction shared across both helpers, 0.09 h device for repeat verification. Call the mailbox operation on all three controllers, leaving vector arithmetic on PACK. Retain all equality checks.

### Activation completion

Estimate 0.045 h. The barrier before MLP measured 126.5 μs for 48 fan-outs. Two front releases per step use the same 72 individual NoC increments and are bounded by ~0.25 ms. Keep staggered data delivery. Send only the four-byte ready word by multicast using the translated worker rectangles. At one row remove the dynamic row loop in the contiguous-to-tiled copy (0.13 ms total MLP layout span, including rendezvous). Expect 0.15–0.23 ms saved at B1. Check exactness versus the previous implementation for each of five layers at B1 and B16.

### Harbor task selection

Estimate 0.08 h. Harbor 0.29.0 resolved all 101 distinct SWE tasks (two smoke tasks, one overlapping SWE-100) in the 500-record revision 2 manifest b934b0cc3dc800fe945eaf9f1623329db97ee3133c706d20644524c7759fb341. All nine Terminal-Bench 2.1 short tasks occur in the 89-task revision 2 manifest 906d044a944e6d35044701250f6140d764192e17772b8d35f72937c7d1ef68e2. Resolve only the selected short tasks for inspection. These preflight operations do not score the model.

The 6d8bbd7f48f run stopped under the watchdog at 17:48:10 UTC (0.0556 device h). Collected triage and started the runner's automatic reset and cooldown.

Both SWE-short tasks specify a 3000 s agent timeout, Internet enabled and a Dockerfile FROM image. Registry downloads completed. Both images report 2026-08-13 creation dates. All nine selected Terminal-Bench 2.1 tasks specify 900 s, network enabled and alexgshaw task images tagged 20251031.
- 2026-08-13T02:46:45.479960307Z 2673598544 [swebench/sweb.eval.x86_64.psf_1776_requests-1142@sha256:b2733e57feb4cfaeac24ab5ec496d4cb89a37db53bd0ca72eaededdb2ce19d1c]
- 2026-08-13T04:34:19.804114216Z 5102313841 [swebench/sweb.eval.x86_64.pydata_1776_xarray-3993@sha256:701fb2a4aa664b5762bb554652e7557c637bcb498462065688d7d86dfb6aaa2b]

### Direct controller input tiles

Estimate 0.08 h. On visit 18, 0eac198c05 spent 22.23 μs of the 16-row QKV critical path after distributing the pair of controller inputs and before the down projection completed. For B1 the same span takes ~5 μs. It includes converting 36 tiles with two 16-element vector copies per row per tile. Pack both normalized inputs directly into the upper and lower faces of three scratch tiles per stripe. Route the corresponding face rows to the eight down workers. Save the repeated conversion and reduce the B16 sender from 64 messages to 12 at unchanged payload. With 24 controlled visits and two such phases, a 15 μs saving is 0.72 ms B16. At 2048 rows the controlled layers execute 96 + 32 sequential half-groups each, projecting 46 ms saved. At B1 the increased message count can offset the saved conversion. Test separately for all shapes.

### Measured prompt traffic and eval counters

At e3d8a59a782 (0.021 h device) the second expert launch for route recording preserved the last-token logits on both prompts. Times from 5af85a4b8eb, same input and arithmetic. DRAM ms count useful distinct reads per stage, including states, measured expert unions and weights. The difference method can overcount overlapping work or drift between replays. In particular −0.952 ms is residual noise below 0.06% of total time. TP gaps include the two interchip transfers, writes and FP32 convolution. The no-convolution transport probe at cb4872ea63f cost 3.32 and 49.59 ms per 48 exchanges for the two lengths.

128 tokens. 4403 distinct visit-expert pairs, 91.73 per visit, range 53–123. 4834 expert blocks of at most 32 tokens. Replay less the sum of stage deltas 0.468 ms.

| Stage | Measured ms | FPU ms | Read ms | Excess over larger ms |
|---|---:|---:|---:|---:|
| front_qkv | 37.205 | 0.472 | 1.579 | 35.626 |
| attention | 16.339 | 0.016 | 0.111 | 16.228 |
| project | 2.066 | 0.143 | 0.350 | 1.716 |
| attn_tp_conv | 4.802 | 0.000 | 0.206 | 4.596 |
| mlp_mix | 13.698 | 0.024 | 0.555 | 13.143 |
| experts | 90.133 | 1.311 | 34.348 | 55.785 |
| mlp_tp_conv | 4.870 | 0.000 | 0.225 | 4.645 |

2048 tokens. 5834 distinct visit-expert pairs, 121.54 per visit, range 81–128. 27613 expert blocks of at most 32 tokens. Replay less the sum of stage deltas -0.952 ms.

| Stage | Measured ms | FPU ms | Read ms | Excess over larger ms |
|---|---:|---:|---:|---:|
| front_qkv | 541.824 | 7.556 | 8.767 | 533.057 |
| attention | 258.810 | 1.738 | 1.724 | 257.072 |
| project | 24.895 | 2.288 | 0.627 | 22.607 |
| attn_tp_conv | 74.638 | 0.000 | 3.247 | 71.391 |
| mlp_mix | 200.159 | 0.381 | 8.020 | 192.139 |
| experts | 505.896 | 20.972 | 46.305 | 459.591 |
| mlp_tp_conv | 75.435 | 0.000 | 3.542 | 71.893 |


The short trial expert read time of 34.35 ms is well below the 47.89 ms all-expert scenario. The larger prompt pays for 27,613 expert blocks despite only 5,834 distinct visit-expert pairs. The activation phases and repeated weight reads dominate.

b245b224947 validated 1/2/4/8/16-row sampling with matching compiler settings on every processor. Full sampler μs 71.45, 76.58, 120.24, 252.14, 536.04. Filtered μs 4705.93, 4776.21, 4974.50, 4092.32, 5208.01. Device 0.007 h.

Eval accounting estimate 0.05 h. Snapshot all four worker counters at the same boundaries as the server metrics, excluding the preliminary streaming check. Retain both counts and fractions for per-step host sampling. Preserve Dockerfile image references even when task.toml delegates the build.

All five eval offline tests passed, including a nonzero-offset worker counter case and detection of counter resets.

### Hybrid server integration and replay controls

Estimate 0.25 h. Keep the plugin at a fixed outer width and bucket internally. A host-only timing at 1M on four threads measured 1.55 / 1.18 / 1.16 ms for ordinary B1/4/16 preparation vs 7.76 / 8.10 ms for B1/4 with separate per-layer padding. At 65826cbdb2a the 9232-block hybrid pool, 512 MiB trace area and narrow B1/16 plans left 5,727,392,256 bytes per chip after warmup and replay. Final 96 physical IDs gave finite output at B16. Device 0.0197 h. Confirm room for seven prompt widths and three intermediate decode widths before deploying.

507ef48ec7a measured dynamic S with dual KV reads, eight shared stores, real history and shuffled pages. Device 0.0246 h. Prefix times include a last-token projection and host logits per 2048 tokens. Respectively at 128/4096/32768 the measured seconds were 0.17079/3.34293/31.09904 vs FPU seconds 0.001967/0.066972/0.614650, utilization 1.15/2.00/1.98%. Per-chunk time grew to 2.238 s at the last 2048 queries. The measured gap relative to the TTFT goals at 4096 and 32768 is over sixfold even before HTTP scheduling.

At 32K on 436 scored positions, KL mean 0.01944, p95 0.06327 and top-1 95.41%. By absolute position (count, mean, p95, top-1 percent):

| Positions | N | KL mean | p95 | top-1 |
|---|---:|---:|---:|---:|
|32767|1|.02989|.02989|100|
|32768–32895|128|.04639|.13302|90.63|
|32896–33023|128|.00463|.02087|97.66|
|33024–33151|127|.01104|.02390|97.64|
|33152–33279|52|.00986|.03890|96.15|

The full suffix, resumed 17+444 and serial teacher forcing yielded bit-identical final logits. The early bucket remains a defect to investigate. This measurement used the hardware graph below the vLLM adapter.

### Vector reductions for the controller

75ecc9653bf passed all exact checks with the two-slot PACK completion fence (0.008 device h). At 2048, visit 0/5/18/23 front μs dropped 1908→1551, 6002→4416, 17657→15419, 18572→16155. MLP μs 1745→1151, 1753→1156, 5926→5165, 5908→5157. At 128, visit 0 front regressed 206→213 and visits 18/23 MLP rose ~2–4 μs. Retain pipelining for larger prompts. 87ec43e484f passed all 579 positions wide vs narrow with the four low terms including QKV and WO after moving the mailbox calls (0.014 h device). The adapter tests at f69d2f496df now exercise separate and forked page leases with 48 per-layer inputs. 15 CPU contract and replay tests passed.

At 49f5ff27fe2 all five visits matched with multicast release (0.006 h). B1 median gain 1.81 μs, range −6.41 to 7.72, B16 0.16 μs, range −3.81 to 8.24. Too noisy to select without a full trace.

Estimate 0.10 h. In a single-block stripe, every token's query score cancels. Eliminate that dot product and aggregate 16 norms together, saving 15 of 16 reduction and inverse calls per 16-row stripe. The measured first-visit pipelined MLP bound is 1.15 ms per 2048. Expect ~0.5 ms per applicable stage. For multi-block stripes at B16 the measured products take 18.76 μs, mix 25.58 μs on a controlled visit. Store reduce results directly to their final scalar positions and reuse each coefficient for three vectors, expecting ~5 μs per branch or ~20 ms per 2048 across all visits.

### Gate precision and ordered expert reuse

Estimate 0.09 h + 0.05 device h. The input to the attention sigmoid also passes through BF16. Use its lower term (G) on fixed attention and rerun matched precision tests. At 5841ad1ad75 ten ordered wide probes and dynamic replay agreed with narrow. d320fefc1bd measured 32K local attention B1/B16 41.93/153.84 μs and global 134.10/1421.72 μs with grouped setup and low WO.

3b29b0bb11f matched all 25 comparisons (0.009 h device), per-visit median savings 0.87, −2.49, 6.99, 24.85, 46.14 μs for 1/2/4/8/16 rows. Use direct tiles for at least four rows, preserving the original for the two smallest sizes. The B16 reduction projects to 1.107 ms across 24 visits. At e96d974349 ordered grouped S expertise with weight reuse and activation column relays measured 1.18–1.28 ms vs 2.11 at 128 and 6.70–6.87 vs 10.67 at 2048 on visits 0/5. Projected gain ~41 ms and ~185 ms over 48 visits, in addition to the residual overlap above. Exercise together under INK_WIDE_FAST. Probe low-input expert sharing for the correction variants.

### Precision sweep with identical attention schedules

87ec43e484f, 0.0364 device h. Each comparison covers 579 teacher-forced positions with 553 scored. S preserves the expert tensor scales but supplies one BF16 term for intermediate activations. Q/O/X/A supply a second term for the QKV, attention output, MLP input and weighted SwiGLU activations respectively. All variants use the same polynomial attention path, ordering, TP sum and scaling. More terms do not uniformly improve KL. The first 128 positions dominate the error. O achieved the best p95 and top-1 in this sweep. Compare with longer history and the most precise complete configuration before committing to a speed trade.

| Terms | Mean KL | p95 KL | Top-1 % | First 128 mean | First 128 p95 | First 128 top-1 % |
|---|---:|---:|---:|---:|---:|---:|
| S | 0.01179 | 0.04057 | 96.20 | 0.02673 | 0.14321 | 92.19 |
| QOXA | 0.01887 | 0.04861 | 96.56 | 0.06309 | 0.31496 | 92.97 |
| QO | 0.02683 | 0.05024 | 96.02 | 0.09843 | 0.26134 | 90.62 |
| XA | 0.02328 | 0.04984 | 96.38 | 0.05636 | 0.17759 | 91.41 |
| X | 0.01404 | 0.05428 | 96.56 | 0.03492 | 0.19639 | 92.97 |
| Q | 0.02542 | 0.05211 | 96.93 | 0.08391 | 0.20340 | 93.75 |
| O | 0.01458 | 0.03280 | 97.47 | 0.04421 | 0.18558 | 94.53 |
| QOX | 0.01577 | 0.03688 | 96.93 | 0.03118 | 0.16788 | 93.75 |

Per group, measured / floor / excess in μs. Steps use the same B1/B16 cache geometry as the earlier decode sweep.

S

| Batch | Prefix | Step ms | DRAM ms | Utilization |
|---:|---:|---:|---:|---:|
| 1 | 128 | 11.1225 | 5.0086 | 45.03% |
| 1 | 32,768 | 12.1324 | 5.6024 | 46.18% |
| 16 | 128 | 43.8943 | 15.9282 | 36.29% |
| 16 | 32,768 | 57.8918 | 25.5074 | 44.06% |

| Batch | Prefix | Block mixes + gates + QKV | Attention + O | Two TP sums, conv, barriers | Router + experts | Tail + remaining |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 128 | 3241 / 1157 / 2084 | 1855 / 354 / 1500 | 1056 / 6 / 1051 | 4222 / 3041 / 1181 | 749 / 450 / 299 |
| 1 | 32,768 | 3241 / 1157 / 2084 | 2859 / 948 / 1911 | 1126 / 6 / 1121 | 4226 / 3041 / 1185 | 680 / 450 / 230 |
| 16 | 128 | 13809 / 1157 / 12652 | 5593 / 539 / 5054 | 4199 / 88 / 4112 | 19429 / 13695 / 5735 | 863 / 450 / 413 |
| 16 | 32,768 | 13802 / 1157 / 12646 | 19560 / 10040 / 9520 | 3985 / 88 / 3897 | 19579 / 13772 / 5806 | 965 / 450 / 515 |

QO

| Batch | Prefix | Step ms | DRAM ms | Utilization |
|---:|---:|---:|---:|---:|
| 1 | 128 | 11.2989 | 5.0086 | 44.33% |
| 1 | 32,768 | 12.3419 | 5.6024 | 45.39% |
| 16 | 128 | 45.0063 | 15.9516 | 35.44% |
| 16 | 32,768 | 58.8082 | 25.4141 | 43.22% |

| Batch | Prefix | Block mixes + gates + QKV | Attention + O | Two TP sums, conv, barriers | Router + experts | Tail + remaining |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 128 | 3443 / 1157 / 2286 | 1848 / 354 / 1494 | 1062 / 6 / 1057 | 4204 / 3041 / 1163 | 741 / 450 / 291 |
| 1 | 32,768 | 3440 / 1157 / 2283 | 2914 / 948 / 1965 | 1091 / 6 / 1085 | 4211 / 3041 / 1170 | 687 / 450 / 237 |
| 16 | 128 | 14766 / 1157 / 13609 | 5753 / 539 / 5214 | 4156 / 88 / 4068 | 19501 / 13718 / 5783 | 832 / 450 / 381 |
| 16 | 32,768 | 14760 / 1157 / 13604 | 19613 / 10040 / 9572 | 4223 / 88 / 4135 | 19342 / 13679 / 5663 | 870 / 450 / 420 |

QOXA

| Batch | Prefix | Step ms | DRAM ms | Utilization |
|---:|---:|---:|---:|---:|
| 1 | 128 | 11.7534 | 5.0086 | 42.61% |
| 1 | 32,768 | 12.8163 | 5.6024 | 43.71% |
| 16 | 128 | 50.7171 | 15.9127 | 31.38% |
| 16 | 32,768 | 64.6543 | 25.4530 | 39.37% |

| Batch | Prefix | Block mixes + gates + QKV | Attention + O | Two TP sums, conv, barriers | Router + experts | Tail + remaining |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 128 | 3752 / 1157 / 2595 | 1841 / 354 / 1487 | 1086 / 6 / 1080 | 4381 / 3041 / 1340 | 694 / 450 / 244 |
| 1 | 32,768 | 3750 / 1157 / 2593 | 2871 / 948 / 1923 | 1095 / 6 / 1090 | 4376 / 3041 / 1335 | 723 / 450 / 273 |
| 16 | 128 | 15704 / 1157 / 14547 | 5707 / 539 / 5168 | 4639 / 88 / 4551 | 23677 / 13679 / 9998 | 990 / 450 / 540 |
| 16 | 32,768 | 15704 / 1157 / 14547 | 19698 / 10040 / 9658 | 4685 / 88 / 4597 | 23619 / 13718 / 9901 | 949 / 450 / 498 |

S B1 32K at 12.1324 ms reduces the gap to 50% to 0.9276 ms. The TP vector and local synchronization changes collectively removed 0.305 ms relative to c0545647df2 at 32K. Differences in the union of active experts change the floor at B16.

Estimate 0.07 h for the O long-context check with grouped attention setup, controller tiles, vector reuse, ordered experts and residual overlap. Expect the measured 128-token expert improvement to outweigh the extra output projection pass. Require equality between serial decoding, cold prefill and a branch inside the suffix.

### Direct delivery of live faces

3aa27256d62 verified all five decode buckets, seven dynamic prompt widths and ten sampler traces with 9232 blocks at context 1,048,576. Page-only refresh at 128 agreed with forced greedy logits for 4/8 active noncontiguous slots at positions 127, 128 and 129. Per-chip usage after replay 28,501,103,616 bytes, free 5,140,756,480 bytes. Trace bytes 21,233,664 narrow, 53,936,128 including wide and 54,673,408 with samplers (52.14 MiB). Device 0.0211 h. Keep 128 MiB for the production trace region to cover program changes while freeing additional cache capacity.

Estimate 0.08 h plus device. B1 MLP layout accounts for 130.5 μs, and the QKV variant can also expose that cost. Distribute six 32-byte faces from each producing stripe straight to their final positions in the activation tiles. For the full group that is 12 multicast requests instead of 72 unicast writes per sender. At B16 it is six multicast requests of 1024 bytes instead of 216 unicast writes per sender. Use the 72-worker completion broadcast. Expect at least 0.2 ms improvement for B1 and a larger B16 effect. Require identical residuals and outputs on every live row checked by the existing probe.

### Real-history replay

Estimate 0.13 h plus 0.05 device h for the 32K trial. The immutable repeated-page probe models physical reads but reuses one 128-token history. Warm one causal text context, keep a shared prefix on shuffled hybrid pages and allocate six independent next-token pages per active user. Check unprofiled vs profiled and the same active row in two batch sizes. Preserve aligned replay boundaries because the three-entry convolution history rotates on each page. At maximum length measure the last page-aligned decode and the entire 1,048,576-token prefill separately.

46e8df25910 gave identical activation results in all 25 comparisons. Scalar-store and coefficient reuse changes saved a median −2.39/3.41/1.90/9.44/19.60 μs at B1/2/4/8/16. Test reuse only from B4 upward for the full graph. The first 6 visits have a different reduction shape. At visit 5 B16 the combined measurement regressed by 31.10 μs. Device 0.010 h.

93034de1063 matched the narrow results on every live activation in 42 tests at seven widths, visits 0/5 and S/X/XA, with zero padding. B128 / B2048 S 1.185–1.311 / 6.707–6.856 ms. X 2.212–2.360 / 12.740–12.750, XA 2.226–2.381 / 13.506–13.629 ms. Use the same ordered expert path when measuring actual prompt and continuation.

989088c185f failed the strict e5m10 identity diagnostic. The Blackhole HiFi4 source path on one operand omits the least significant fraction bit and flushes subnormals, including 1+2⁻¹⁰ becoming 1. Random GEMM relative error ~0.00060 vs BF16 ~0.00237. Preserve the diagnostic. 655c4939468 supplies separately rounded scaled inputs, with the fixed alignment and storage size of BF16. Testing behind a separate flag on both prefill and decode. Estimated 0.08 h integration and 0.1 h device.

### Matched attention gate sweep

53bd63a9bd9, 0.0356 device h. Each comparison covers 579 teacher-forced positions with 553 scored. G supplies a lower gate term on fixed attention. This run also enables grouping and tiled controller inputs. The most precise QOGXA scored 97.29% top-1 with p95 0.03121. Mean KL of 0.01726 is elevated by large divergences on a few early positions.

| Terms | Mean KL | p95 KL | Top-1 % | First 128 mean | First 128 p95 | First 128 top-1 % |
|---|---:|---:|---:|---:|---:|---:|
| G | 0.02117 | 0.06008 | 96.38 | 0.07245 | 0.29022 | 92.19 |
| QOG | 0.01378 | 0.03889 | 97.29 | 0.04212 | 0.13254 | 92.97 |
| QOGXA | 0.01726 | 0.03121 | 97.29 | 0.05351 | 0.15033 | 92.19 |
| OG | 0.02488 | 0.04048 | 96.75 | 0.08366 | 0.25351 | 93.75 |
| OGA | 0.01564 | 0.04468 | 96.20 | 0.04864 | 0.28263 | 92.19 |
| QOGX | 0.01339 | 0.03261 | 96.38 | 0.04262 | 0.13715 | 92.19 |
| GXA | 0.01448 | 0.03552 | 96.02 | 0.02327 | 0.14164 | 92.97 |
| GX | 0.01608 | 0.04577 | 96.38 | 0.05396 | 0.19834 | 90.62 |

Per group, measured / floor / excess in μs. Steps use the same B1/B16 cache geometry as the earlier decode sweep.

G

| Batch | Prefix | Step ms | DRAM ms | Utilization |
|---:|---:|---:|---:|---:|
| 1 | 128 | 11.1252 | 5.0086 | 45.02% |
| 1 | 32,768 | 12.1622 | 5.6024 | 46.06% |
| 16 | 128 | 40.6787 | 15.9516 | 39.21% |
| 16 | 32,768 | 54.5679 | 25.3986 | 46.54% |

| Batch | Prefix | Block mixes + gates + QKV | Attention + O | Two TP sums, conv, barriers | Router + experts | Tail + remaining |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 128 | 3245 / 1157 / 2088 | 1806 / 354 / 1451 | 1153 / 6 / 1147 | 4222 / 3041 / 1181 | 700 / 450 / 250 |
| 1 | 32,768 | 3240 / 1157 / 2083 | 2874 / 948 / 1926 | 1142 / 6 / 1137 | 4219 / 3041 / 1177 | 687 / 450 / 237 |
| 16 | 128 | 12882 / 1157 / 11725 | 3417 / 539 / 2878 | 4130 / 88 / 4042 | 19465 / 13718 / 5747 | 785 / 450 / 335 |
| 16 | 32,768 | 12886 / 1157 / 11729 | 17372 / 10040 / 7332 | 4053 / 88 / 3965 | 19345 / 13663 / 5682 | 913 / 450 / 462 |

QOGXA

| Batch | Prefix | Step ms | DRAM ms | Utilization |
|---:|---:|---:|---:|---:|
| 1 | 128 | 11.7834 | 5.0086 | 42.51% |
| 1 | 32,768 | 12.8321 | 5.6024 | 43.66% |
| 16 | 128 | 47.6210 | 15.9282 | 33.45% |
| 16 | 32,768 | 61.6324 | 25.4763 | 41.34% |

| Batch | Prefix | Block mixes + gates + QKV | Attention + O | Two TP sums, conv, barriers | Router + experts | Tail + remaining |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 128 | 3744 / 1157 / 2588 | 1870 / 354 / 1515 | 1069 / 6 / 1063 | 4379 / 3041 / 1337 | 722 / 450 / 272 |
| 1 | 32,768 | 3751 / 1157 / 2594 | 2915 / 948 / 1967 | 1077 / 6 / 1072 | 4386 / 3041 / 1345 | 703 / 450 / 253 |
| 16 | 128 | 14797 / 1157 / 13640 | 3496 / 539 / 2957 | 4790 / 88 / 4703 | 23589 / 13695 / 9895 | 949 / 450 / 498 |
| 16 | 32,768 | 14793 / 1157 / 13636 | 17477 / 10040 / 7437 | 4677 / 88 / 4590 | 23723 / 13741 / 9982 | 962 / 450 / 512 |

The first 128 logits include a high-confidence fp32 prediction at position 79 (top-two margin 6.388 nats, entropy 0.015). Across the first 15 precision variants, its KL ranged from near zero to 6.46. Other recurrent large differences include positions 64, 67, 70, 76, 80 and 94. Trace intermediate activations and selected expert sets across visits at the same positions, before modifying precision again. Estimate 0.10 h.

### Long-context precision decision

53bd63a9bd9 (0.026 h device) ran the O candidate on a real shuffled 32K history. Added group setup, row vector changes, tiled pairs and ordered fast expert and front pipelines. Measured seconds 0.12759 / 2.57678 / 25.02629 with FPU utilization 1.54 / 2.60 / 2.46% at 128 / 4096 / 32768. Compared with 507ef48ec7a the gains were 43.19 ms / 0.766 s / 6.073 s respectively. All three suffix replay methods gave identical final logits.

O on 436 scored long tokens had 0.02771 mean KL, 0.11373 p95, 94.50% top-1. The long top-1 loss of 2.97 percentage points versus its short check, with more than triple the p95, rejects O as a default. Position buckets below. Estimate 0.03 h device to retest QOGXA at 32K with the same schedules.

| Positions | Count | KL mean | KL p95 | Top-1 % |
|---|---:|---:|---:|---:|
|32767|1|.06215|.06215|100|
|32768–32895|128|.07661|.35191|87.50|
|32896–33023|128|.00608|.03108|96.88|
|33024–33151|127|.00860|.04734|97.64|
|33152–33279|52|.00661|.03045|98.08|

90c335cb69f is also measuring O on immutable forks for direct speed attribution only. The corrected production configuration must be measured again.

### Reuse of residuals within one program

68327922216 produced identical outputs on 25 comparisons, but the many concurrent rectangle multicasts regressed median latency per visit by 282.19/259.18/262.06/257.82/152.43 μs at B1/2/4/8/16. Reject this schedule on all sizes. Device 0.010 h.

Estimate 0.08 h. A controlled B16 stripe reads up to seven residuals and three parameter stripes per row, ~61 KiB per worker and a measured 21.16 μs input span. The 24 MLP workers retained the same 96 channels through QKV. Republish the same 11-page bank, replacing only the new residual, and fetch each row-independent parameter once per branch. At 16 rows reduce MLP reads to 19 × 384 bytes per worker and save 45 reads on each QKV worker. Expect ~15 μs on controlled visits and smaller savings on plain ones. Test all five batch sizes.

### Scaled FP16 attention

655c4939468 preserves BF16 container sizes and applies separate rounding to the two matmul operands. The rounded RHS diagnostic passes the identity-product test with normal e5m10 by e5m9. Random GEMMs still missed the 1e-4 error check (worst ~0.000345 vs BF16 ~0.00243). Preserve this failure as a limit on local matmul precision. Narrow coverage passed all 40 cases, with gated-context mean/max relative error reduced from .002113/.002904 to .000970/.001172. No memory growth. Check short logits on eight precision choices, compare expert IDs and state errors against the fp32 per-layer tensors, and time the two endpoints. Estimate 0.065 h device. Cache storage and query arithmetic must always use matching formats in narrow and wide programs.

### Forked decode with real 32K history

At 90c335cb69f (0.022 device h), each fork starts on a new private page after a shared, physically scattered, causal text prefix. The first user's entire vocabulary matched at B1 and B16 on every measured length. Timing and instrumented replays matched. Prompt at 4096/32768 took 2.57618/25.01009 s. This O candidate was rejected on long-context error. The B16 floor uses actual selected expert unions and is lower for this shared text than for the repeated-page control.

| Batch | Prefix | Step ms | DRAM ms | Utilization |
|---:|---:|---:|---:|---:|
| 1 | 128 | 11.1179 | 5.0086 | 45.05% |
| 1 | 4,096 | 11.5326 | 5.1437 | 44.60% |
| 1 | 32,768 | 12.1496 | 5.6024 | 46.11% |
| 16 | 128 | 38.9837 | 15.3839 | 39.46% |
| 16 | 4,096 | 43.8606 | 17.4520 | 39.79% |
| 16 | 32,768 | 50.6024 | 23.0813 | 45.61% |

| Batch | Prefix | Block mixes + gates + QKV | Attention + O | Two TP sums, conv, barriers | Router + experts | Tail + remaining |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 128 | 3242 / 1157 / 2085 | 1835 / 354 / 1481 | 1184 / 6 / 1179 | 4226 / 3041 / 1185 | 630 / 450 / 179 |
| 1 | 4,096 | 3235 / 1157 / 2078 | 2294 / 490 / 1805 | 1134 / 6 / 1129 | 4223 / 3041 / 1182 | 646 / 450 / 196 |
| 1 | 32,768 | 3238 / 1157 / 2081 | 2897 / 948 / 1948 | 1150 / 6 / 1144 | 4219 / 3041 / 1178 | 645 / 450 / 195 |
| 16 | 128 | 11738 / 1157 / 10581 | 3431 / 539 / 2892 | 4317 / 88 / 4230 | 18644 / 13150 / 5494 | 853 / 450 / 403 |
| 16 | 4,096 | 11749 / 1157 / 10592 | 8473 / 2700 / 5773 | 4256 / 88 / 4168 | 18567 / 13057 / 5510 | 815 / 450 / 365 |
| 16 | 32,768 | 11742 / 1157 / 10585 | 17360 / 10040 / 7320 | 4161 / 88 / 4074 | 16386 / 11346 / 5040 | 953 / 450 / 503 |

Estimate 0.04 h to reuse the warmed adapter for greedy and seeded controls after teacher forcing. The startup at 3aa27256d62 took most of 75.85 s, and one combined job does not need a duplicate load or compilation pass. The same history allocation is reused only after the comparison against the independent cold path and the forked resume.

### Route divergence and convolution precision

6c2e306f67d spent 0.016 h capturing 128 consecutive tokens × 48 visits on each of S, O and QOGXA. Of 6144 sets of eight experts, 1671, 1532 and 1481 sets respectively differed from fp32. Profiles reproduced the uninstrumented score. On QOGXA the 14 first changes during visits 0–5 had median 8th–9th score gap 0.000192 vs 0.005738 for all rows. Median relative activation error rose from 0.001625 before those MLPs to 0.030707 afterward. At position 76, the first changed set on visit 2 had a 0.000335 margin. At 79 the first selection change happened at 12. By visit 11, row 78 already had 0.4173 relative output error and row 79 had 0.1027. The temporal convolution and attention propagate earlier changes, including across rows that have not yet changed their own routing.

29c63647d06 (0.032 h device) QOGXA at 32K on the same 436 positions gave KL 0.01719/0.07915 and 94.50% top-1, 2.79 points below short. Reject for long-context accuracy. Prefix seconds 0.18245 / 3.40400 / 31.59916 at 128/4096/32768. The three suffix replays matched.

Estimate 0.10 h + 0.03 device h. Previously the first tap and residual identity were added before BF16 storage. Preserve the learned tap exactly and add the identity in FP32. The last three raw rows are read only by RVV. Keep their two-byte size but use nine explicit fraction bits with a six-bit exponent instead of seven fraction bits. Maintain exact zero and use the same rounding for in-chunk and cached history. Correct both the previous-row and current-row inputs of dynamic wide attention. Test as an optional change.

### Parallel wide experts and history checks

dd8fba1e7b8, 0.0095 device h, 25/25 identical. Retaining source stripes where the second mix can use the same core and sharing its coefficients saved median −0.92 / 3.38 / 2.67 / 5.15 / 14.12 µs per visit at batch 1/2/4/8/16. Keep both for large schedules only. The single-row median does not justify an additional variant there.

Estimate 0.04 h plus 0.03 device h. Select the verified parallel low-term expert launcher inside the full wide graph. The direct tests on 2048 rows at f101f252744 put XA at 9.63–9.70 ms per visit. Test the resulting end-to-end time and long-context accuracy against the same 32K continuation before changing any server default.

### Fixed-split scaled FP16 dot products and weighted values

7a86141f3e4, 0.0317 device h. Same 553 scored positions. The first 128 include system and tool definitions. Changed sets count locations whose eight routed expert IDs differ from fp32, across all 6144 row/visit pairs. The ordering of end-to-end accuracy differs from the ordering of those counts. Early switches close to the threshold have unequal downstream effects. The QOG configuration gets a long check too (estimate 0.02 h to configure and analyze, 0.03 device h). Avoiding the two expert correction terms could save ~4.6 ms × 48 visits per 2048 input tokens using the isolated expert estimates for XA vs S.

| Build | KL mean | KL p95 | Top-1 % | 0–127 mean | 0–127 p95 | 0–127 top-1 % | First 128 changed sets |
|:---|---:|---:|---:|---:|---:|---:|---:|
| S | 0.01885 | 0.04622 | 97.65 | 0.06043 | 0.17000 | 93.75 | 1646 |
| O | 0.02587 | 0.04127 | 96.75 | 0.09383 | 0.29514 | 91.41 | 1440 |
| QOGXA | 0.01331 | 0.04776 | 95.66 | 0.04177 | 0.18706 | 91.41 | 1506 |
| QOG | 0.01012 | 0.03532 | 98.37 | 0.03160 | 0.12221 | 96.09 | 1525 |
| QOXA | 0.01374 | 0.03487 | 97.29 | 0.04676 | 0.18061 | 93.75 | 1552 |
| QOX | 0.01459 | 0.03756 | 96.02 | 0.04678 | 0.23568 | 89.84 | 1557 |
| XA | 0.01331 | 0.03877 | 96.38 | 0.03947 | 0.13750 | 93.75 | 1570 |
| G | 0.01213 | 0.03028 | 96.38 | 0.03510 | 0.18850 | 91.41 | 1322 |

S with FP16 attention, repeated-page benchmark. Stage cells in µs give measured / DRAM floor / excess.

| Batch | Prefix | Step ms | DRAM ms | Utilization |
|---:|---:|---:|---:|---:|
| 1 | 128 | 11.1046 | 5.0086 | 45.10% |
| 1 | 32,768 | 12.1686 | 5.6024 | 46.04% |
| 16 | 128 | 40.8664 | 15.9282 | 38.98% |
| 16 | 32,768 | 54.8866 | 25.4219 | 46.32% |

| Batch | Prefix | Block mixes + gates + QKV | Attention + O | Two TP sums, conv, barriers | Router + experts | Tail + remaining |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 128 | 3234 / 1157 / 2077 | 1882 / 354 / 1528 | 1102 / 6 / 1096 | 4218 / 3041 / 1177 | 668 / 450 / 218 |
| 1 | 32,768 | 3236 / 1157 / 2079 | 2928 / 948 / 1979 | 1077 / 6 / 1071 | 4227 / 3041 / 1186 | 701 / 450 / 251 |
| 16 | 128 | 12880 / 1157 / 11723 | 3543 / 539 / 3004 | 4246 / 88 / 4158 | 19361 / 13695 / 5666 | 837 / 450 / 387 |
| 16 | 32,768 | 12884 / 1157 / 11727 | 17634 / 10040 / 7594 | 4157 / 88 / 4069 | 19366 / 13687 / 5679 | 845 / 450 / 395 |

QOGXA with FP16 attention, repeated-page benchmark. Stage cells in µs give measured / DRAM floor / excess.

| Batch | Prefix | Step ms | DRAM ms | Utilization |
|---:|---:|---:|---:|---:|
| 1 | 128 | 11.7811 | 5.0086 | 42.51% |
| 1 | 32,768 | 12.8489 | 5.6024 | 43.60% |
| 16 | 128 | 47.8880 | 15.9671 | 33.34% |
| 16 | 32,768 | 61.7662 | 25.4297 | 41.17% |

| Batch | Prefix | Block mixes + gates + QKV | Attention + O | Two TP sums, conv, barriers | Router + experts | Tail + remaining |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 128 | 3744 / 1157 / 2587 | 1895 / 354 / 1541 | 1100 / 6 / 1095 | 4379 / 3041 / 1338 | 662 / 450 / 212 |
| 1 | 32,768 | 3742 / 1157 / 2585 | 2924 / 948 / 1976 | 1075 / 6 / 1069 | 4378 / 3041 / 1336 | 730 / 450 / 280 |
| 16 | 128 | 14792 / 1157 / 13635 | 3708 / 539 / 3169 | 4718 / 88 / 4631 | 23754 / 13733 / 10021 | 916 / 450 / 465 |
| 16 | 32,768 | 14806 / 1157 / 13649 | 17763 / 10040 / 7723 | 4550 / 88 / 4462 | 23662 / 13695 / 9968 | 986 / 450 / 535 |

### One-row remote reads

Estimate 0.065 h and 0.01 device h. Where all 72 projection cores need the same input, the 24 producers issue 72 writes each per plane, up to 144 writes. Change to 24 reads per consumer per plane. Source data stays in separate QKV and MLP regions of the existing CB7 through program retirement. With 72 × 192 B at 32 B/cycle, the producer injection floor falls from 0.32 to 0.11 µs per plane before command overhead. The observed B1 plain-MLP span of 15.5 µs includes ~8 µs of stripe arithmetic and exchanges in isolation. Two front phases × 48 visits bound the potential gain near 0.7 ms per step. Test alongside the single-row packing and ready signal specialization.

### History and controller precision

At b808f171748, 0.0186 device h, unfolding the identity and using nine fraction bits for three rows of history reduced the first 128 changed expert sets by 317 on QOGXA. Short mean KL improved by 0.00309, p95 by 0.01710 and top-1 by 1.09 percentage points for another 61 µs at batch 1, 32K. The corresponding QOG trade was worse, with mean KL up by 0.00288 and top-1 down by 1.63 points.

| Build | KL mean | KL p95 | Top-1 % | 0–127 mean | 0–127 p95 | 0–127 top-1 % | First 128 changed sets |
|:---|---:|---:|---:|---:|---:|---:|---:|
| QOGXA | 0.01022 | 0.03066 | 96.75 | 0.02985 | 0.15328 | 92.19 | 1189 |
| QOG | 0.01300 | 0.03351 | 96.75 | 0.03908 | 0.15284 | 94.53 | 1428 |
| S | 0.01858 | 0.04730 | 96.56 | 0.06192 | 0.21297 | 93.75 | 1587 |
| O | 0.01264 | 0.03260 | 97.29 | 0.03868 | 0.09208 | 95.31 | 1533 |

QOGXA, repeated-page measurements. Stage cells in µs give measured / DRAM floor / excess.

| Batch | Prefix | Step ms | DRAM ms | Utilization |
|---:|---:|---:|---:|---:|
| 1 | 128 | 11.8375 | 5.0086 | 42.31% |
| 1 | 32,768 | 12.9097 | 5.6024 | 43.40% |
| 16 | 128 | 47.8941 | 15.9205 | 33.24% |
| 16 | 32,768 | 61.8957 | 25.4452 | 41.11% |

| Batch | Prefix | Block mixes + gates + QKV | Attention + O | Two TP sums, conv, barriers | Router + experts | Tail + remaining |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 128 | 3742 / 1157 / 2585 | 1929 / 354 / 1574 | 1104 / 6 / 1098 | 4376 / 3041 / 1334 | 687 / 450 / 237 |
| 1 | 32,768 | 3748 / 1157 / 2591 | 2967 / 948 / 2018 | 1078 / 6 / 1072 | 4388 / 3041 / 1346 | 730 / 450 / 280 |
| 16 | 128 | 14784 / 1157 / 13627 | 3696 / 539 / 3157 | 4583 / 88 / 4495 | 23813 / 13687 / 10127 | 1018 / 450 / 568 |
| 16 | 32,768 | 14795 / 1157 / 13638 | 17726 / 10040 / 7685 | 4677 / 88 / 4590 | 23565 / 13710 / 9855 | 1132 / 450 / 682 |

Estimate 0.10 h plus 0.03 device h to test controller corrections. The controller-only BF16 rounding simulation produced KL 0.00473. Use two BF16 terms in the two 16-row halves of an otherwise half-empty projection tile. Reduce both terms in FP32 before decomposing the low-rank intermediate. This adds no DRAM weight bytes, projection tiles or L1 allocation. At most eight workers send an extra 2 KiB each to 24 peers during the down reduction, 49 KiB / (32 B × 1350 MHz) = 1.14 µs per sender at 16 rows. Routers still make discrete choices after these projections. Measure on the unchanged masks.

### Matching the teacher-forced continuation

The two scaled FP16 32K tests ran the same 436 scored positions, 461 decode steps. The first build uses QOGXA, the second QOG. Both used the parallel expert mode. Time includes the final projection of each 2048-token chunk. Each took ~0.024 device h.

| Commit | 128 s | 4096 s | 32768 s | KL mean | KL p95 | Top-1 % | Cold vs resumed |
|---|---:|---:|---:|---:|---:|---:|---|
| c0f0d2332cb | 0.1561 | 3.0427 | 28.8629 | 0.01443 | 0.04834 | 95.41 | exact |
| cee66e543a7 | 0.1298 | 2.5735 | 25.119 | 0.01865 | 0.05894 | 95.18 | exact |

QOG loses 3.19 points against its 553-position short result and is rejected. QOGXA loses only 0.25 points but its short-context precision is poorer than with the improved history. In addition to the complete short comparison, align the 436 scored continuation positions exactly by verifying the next-token IDs and masks. On these rows QOG scored 0.00389 / 0.01694 / 98.85% short, QOGXA 0.00500 / 0.01937 / 96.79%. Even for QOGXA the long mean KL is 2.9 times higher than on the same tail at short context.

Estimate 0.06 h implementation plus 0.34 h CPU. Collect the continuation's FP32 per-visit tensors and all visible keys and values, keeping the original 8-thread reduction order and verifying exact final states and logits against the saved teacher. Compare growth in attention and router errors by visit. This preserves all short scores and held-out tool masks.

The corresponding device capture is estimated at 0.06 h plus 0.03 device h. Record visible KV in physical visit order and instrument the 16-row plan after the teacher, cold and split replays. Require bitwise equality between every live diagnostic logit and single-row decode. At 32K the first query sees about 1.16 GiB of FP16 history across TP4. Dump it separately from all timed paths.

78a9c8d9c17 QOGXA plus unfolded history took 0.0295 device h. The 32K result was 0.01863 / 0.06417 / 95.87%, with 0.1570, 3.0521, 28.9404 s prefix times and exact cold vs resumed logits. On the matched 436 short positions it scored 0.00579 / 0.01682 / 97.94%. The smaller short route error did not predict the long KL regression over c0f0d2332cb. Keep testing the controller term.

### BF16 vector narrowing

Estimate 0.05 h and 0.015 device h. Isolated 16-row normalization and BF16 conversion took 10.33 µs for paired inputs plus 6.44 µs for a single output on visit 18. Two normalizations for the 24 controlled visits plus the remaining final normalizations amount to 1.11 ms per 16 rows, an upper bound before adding the residual-term conversions. Replace the rounding sequence of two shifts, mask and two adds with one narrowing integer shift using hardware round-to-nearest-even. Keep the high part in a vector register when computing the low part. On finite FP32 values saturation is unreachable, even when the rounded BF16 is infinite.

### Combined prompt and one-row schedule

The separate fused probe at 78a9c8d9c17 passed all ten exact checks at B1 and B16 in 0.0094 device h. Reads plus specialized pack and release saved 4.79 / 14.56 / 14.83 / 14.05 / 17.63 µs at B1 on visits 0/5/18/23/41. B16 median 1.96 µs, range −7.09 to 8.97. Select the pair for one row. At 6eb81381f06, 42 direct checks of expert mode 3 passed. Short 128-row XA expert times fell from 1703–1818 to 1295–1361 µs for visits 0/5. Use that launcher through 1024, retaining the existing 2048 schedule.

Estimate 0.05 h plus 0.04 device h to verify the combined schedule on shared text. Median single-visit gains project to 0.70 ms per step at B1, including both activation transfers. Mode 3 projects to 20 ms saved on 128 inputs. Use one selector to keep the transfers identical between measurements and release.

Also select the mask-free interior page special case for exact FP16 wide attention. At 827b8f57a9b it matched both comparison outputs and reduced a global 2048-token layer from 87.12 to 74.25 ms after 32K. That saves up to 0.103 s per subsequent 2048-token chunk over eight global visits.

### Isolating prior-context drift

Estimate 0.07 h for the CPU diagnostic and 0.04 h to run it. Evaluate attention on the same new queries using the complete original FP32 history, the original history rounded to the cache format, and actual device history. Preserve the relative bias, sink, sliding mask and all current-interval keys and values. Isolate history sensitivity even when the earlier visits have already diverged on the suffix. A preliminary check over the first local and global visit reproduced FP32 context within relative L2 8.7e-8 and 3.3e-8. The mean mass on the prefix was 17.8% and 51.5% respectively for every 40th query.

### Two-term controller results

313ec892ff8 (0.0281 device h), QOGXAC combines all six two-term activations with scaled FP16 attention and unfolded recent history. Scores cover 553 positions overall. C supplies the residual on both message controller products, and moves no additional weights. The 32K synthetic time including C was 13.077 ms, 0.167 ms slower than the b808f171748 comparison. The C trial also enables shared queries and retaining MLP source stripes.

| Build | KL mean | KL p95 | Top-1 % | 0–127 mean | 0–127 p95 | 0–127 top-1 % | First 128 changed sets |
|:---|---:|---:|---:|---:|---:|---:|---:|
| QOGXAC | 0.01103 | 0.02878 | 96.56 | 0.03348 | 0.16751 | 92.97 | 1193 |
| QOGC | 0.01322 | 0.04048 | 97.11 | 0.03825 | 0.17535 | 92.19 | 1455 |
| OC | 0.01516 | 0.04483 | 97.83 | 0.04730 | 0.18031 | 95.31 | 1544 |
| C | 0.02384 | 0.05586 | 96.56 | 0.07762 | 0.23990 | 92.19 | 1603 |

QOGXAC repeated-page measurements. Stage cells in µs give measured / DRAM floor / excess.

| Batch | Prefix | Step ms | DRAM ms | Utilization |
|---:|---:|---:|---:|---:|
| 1 | 128 | 12.0569 | 5.0086 | 41.54% |
| 1 | 32,768 | 13.0770 | 5.6024 | 42.84% |
| 16 | 128 | 47.5760 | 15.9360 | 33.50% |
| 16 | 32,768 | 61.4888 | 25.3986 | 41.31% |

| Batch | Prefix | Block mixes + gates + QKV | Attention + O | Two TP sums, conv, barriers | Router + experts | Tail + remaining |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 128 | 3914 / 1157 / 2757 | 1902 / 354 / 1547 | 1084 / 6 / 1079 | 4389 / 3041 / 1347 | 768 / 450 / 318 |
| 1 | 32,768 | 3919 / 1157 / 2762 | 3013 / 948 / 2064 | 1038 / 6 / 1032 | 4387 / 3041 / 1346 | 720 / 450 / 270 |
| 16 | 128 | 14471 / 1157 / 13314 | 3702 / 539 / 3163 | 4805 / 88 / 4717 | 23756 / 13702 / 10054 | 842 / 450 / 392 |
| 16 | 32,768 | 14475 / 1157 / 13318 | 17759 / 10040 / 7719 | 4862 / 88 / 4775 | 23595 / 13663 / 9932 | 797 / 450 / 347 |

The six-correction candidate at f1f159c9948 gave 0.01855 / 0.06314 / 96.10% top-1 on 436 scored positions at 32K, down 0.46 points from complete short, down 1.38 points from the identical suffix at short context (0.00569 / 0.01852 / 97.48%). Top-1 meets the long-context criterion. The KL growth remains an open defect. The paired per-layer diagnosis continues in parallel with the required API validation. Prompt times at 128, 4096 and 32768 were 0.1638 / 3.2241 / 30.3064 s. The teacher, cold and resumed final vectors matched.

### Hybrid serving checkpoint

Estimate 0.15 h integration plus 0.06 h teacher and 0.35 h API, speed and deterministic checks. Choose all six terms for the first hybrid checkpoint for the improved short p95 and highest observed long top-1. The 15 CPU tests, contract check including tokenizer, tools and template, and pinned vLLM planner passed on the staged adapter. That planner returned 9232 blocks per shared store, 13,991,280,640 bytes per chip, above the 8414-block minimum. Preserve the existing 16-slot wire shape with internal 1/2/4/8/16 buckets. Use independent dynamic prompt traces through 2048, shared sliding-window buffers, and screen unrestricted sampling candidates using the tested conservative threshold. The device's sampler had a 414 µs standalone gain on unrestricted B16. A one-user 4096-token prompt previously needed 12.8 s. The new traces project ~3.2 s plus vLLM and transport overhead. SWE-short projection at 90 aggregate decode and 1000 prefill tokens/s is 0.097 model h before agent and Docker overhead.

At f1f159c9948 every one of the 461 replayed rows matched the teacher-forced decode vector, including all vocabulary entries. Capturing all 48 visits and cache plus the prefix, short and split probes took 0.0366 device h. At the first global visit the prefix carried 45.8% of the mean probability of the sampled queries. Holding the suffix at FP32, relative attention L2 from packing the ideal prefix was 0.000275, rising to 0.001031 with the actual prefix. The fraction of differing routed sets grew from 0.22% at visit zero to 4.34% at visit ten. Test further corrections on the intermediate history.

Hardware narrowing at a373a2f6a0f passed all 25 layer comparisons across all four chips. Device time 0.0133 h. Median savings by batch 1/2/4/8/16 were −0.02 / 0.92 / 3.75 / 14.68 / 24.97 µs per visit. Individual measurements were noisy (B16 −66.64 to +68.10 µs). Enable for the hybrid timing check to test the predicted benefit to 16-row stripes.

### Combined schedule measurements on causal text

6b2e9b058ab, 0.0297 device h. Complete first-row logits identical between B1 and B16 at all three points, each matching the corresponding instrumented replay. B1 at 32K improved by 0.5414 ms over the repeated-page six-term benchmark vs the 0.70 ms projection. Prefix times including the projection of each final chunk were 0.14416 / 3.22051 / 29.58531 seconds at 128 / 4096 / 32768. FPU utilization 1.365 / 2.080 / 2.078%. This measurement precedes the hardware narrowing change. At 128 the measured improvement over the six-term sweep was 19.6 ms, consistent with the 20 ms projection across 48 expert calls, with the caveat that the two tests use different cache sizes and CPU load. Stage cells in µs give measured / DRAM floor / excess.

| Batch | Prefix | Step ms | DRAM ms | Utilization |
|---:|---:|---:|---:|---:|
| 1 | 128 | 11.4711 | 5.0086 | 43.66% |
| 1 | 4,096 | 11.8961 | 5.1437 | 43.24% |
| 1 | 32,768 | 12.5356 | 5.6024 | 44.69% |
| 16 | 128 | 46.6860 | 15.4461 | 33.09% |
| 16 | 4,096 | 51.4189 | 17.3665 | 33.77% |
| 16 | 32,768 | 57.8979 | 23.1980 | 40.07% |

| Batch | Prefix | Block mixes + gates + QKV | Attention + O | Two TP sums, conv, barriers | Router + experts | Tail + remaining |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 128 | 3283 / 1157 / 2126 | 1931 / 354 / 1577 | 1180 / 6 / 1175 | 4424 / 3041 / 1383 | 652 / 450 / 202 |
| 1 | 4,096 | 3287 / 1157 / 2130 | 2358 / 490 / 1868 | 1203 / 6 / 1197 | 4424 / 3041 / 1382 | 626 / 450 / 175 |
| 1 | 32,768 | 3291 / 1157 / 2134 | 3014 / 948 / 2066 | 1101 / 6 / 1096 | 4423 / 3041 / 1382 | 707 / 450 / 256 |
| 16 | 128 | 14471 / 1157 / 13314 | 3701 / 539 / 3162 | 4819 / 88 / 4731 | 22844 / 13212 / 9632 | 851 / 450 / 401 |
| 16 | 4,096 | 14472 / 1157 / 13316 | 8771 / 2700 / 6071 | 4964 / 88 / 4877 | 22400 / 12971 / 9428 | 811 / 450 / 361 |
| 16 | 32,768 | 14469 / 1157 / 13312 | 17732 / 10040 / 7692 | 4755 / 88 / 4667 | 20051 / 11463 / 8588 | 892 / 450 / 441 |

### Local one-user attention

Estimate 0.15 h design and implementation plus 0.04 device h. For one user the 1024-token window occupies at most nine physical 128-token pages. The 32 workers per KV group leave at least 23 idle even at maximum history. Assign one head per worker for local pages, preserving the ordered reduction. Per-page probability work falls by two thirds, from 24 to eight 16-lane vectors. Repeated KV reads could add up to 2.36 MB per chip per visit (4.61 µs DRAM), or 0.184 ms across the 40 local visits. The 1.93 ms attention-plus-O span at 128 and 3.01 ms at 32K leave 1.58 and 2.07 ms over floor. Separately remove clearing and rescaling a new partial whose previous mass is zero, and prepare padding while the reducer waits.

Use the full checkpoint, fixed repeated page, real projected rows, alternating baseline and trial builds, and all-logit comparison. Compile the attention variants under separate flags. The first test combines fresh accumulation and early padding. Compare that to adding the extra head workers. Offline TRISC2 and writer compiles passed, with no RVV spill/fill instructions. Shared helper changes preserve the original branch when the flags are absent.

The server build 4def4a1d25f passed the 15 CPU checks and the adapter paging, tokenizer, tool parser and template assertions. With the hybrid adapter and all seven prompt widths warm, the short teacher-forced KL was 0.01103 / 0.02878 and top-1 96.56%. Its final logits reproduced exactly after the cold prompt and the page-boundary fork with a 17-token partial chunk.

### Adapter teacher and resume results for 4def4a1d25f

The four-chip adapter used context 1,048,576 and 9232 physical blocks per shared buffer. Device time 0.044 h. This checks the adapter used by the server with teacher forcing. A separate HTTP check measures generation. Restore from an independent prefix at a full 128-token page, prefill another 17 tokens, then process the remainder. That final vector, a separate cold prefill, and iterative one-token decode agreed bit for bit at both lengths. Both greedy and seeded generator controls ran. The 32K teacher's first prompt pass took 28.799 s.

short

| Positions | Count | Mean KL | p95 KL | Top-1 % |
|---|---:|---:|---:|---:|
| All | 553 | 0.011028 | 0.028783 | 96.56 |
| 0-127 | 128 | 0.033482 | 0.167506 | 92.97 |
| 128-255 | 128 | 0.005883 | 0.025890 | 98.44 |
| 256-383 | 128 | 0.002184 | 0.012382 | 97.66 |
| 384-511 | 117 | 0.005877 | 0.015986 | 97.44 |
| 512-639 | 52 | 0.001784 | 0.006742 | 96.15 |

long

| Positions | Count | Mean KL | p95 KL | Top-1 % |
|---|---:|---:|---:|---:|
| All | 436 | 0.018555 | 0.063143 | 96.10 |
| 32640-32767 | 1 | 0.004833 | 0.004833 | 100.00 |
| 32768-32895 | 128 | 0.050203 | 0.143469 | 89.06 |
| 32896-33023 | 128 | 0.005071 | 0.020625 | 98.44 |
| 33024-33151 | 127 | 0.005886 | 0.031312 | 100.00 |
| 33152-33279 | 52 | 0.005048 | 0.017081 | 98.08 |

14 of 17 long top-1 disagreements occur in the first full 128-token bucket. On the identical tail without the 32K insertion the first 32 rows had three disagreements vs nine after insertion. The 97th long logit alone contributed 2.092 of the total KL sum 8.090. None of these rows are dropped. Continue the investigation of accumulated drift.

The API test, speed sweep, greedy and seeded HTTP checks, and two-task SWE smoke have been scheduled against the same frozen snapshot. Each phase measures its own host and device sampling counts. These are development measurements pending the accuracy work.

### Server startup failure at 4def4a1d25f

The 22-test runner launched at 18:47:45 UTC and stopped in worker initialization before HTTP readiness, 0/22 executed, no request counts. The hybrid adapter rejected the cache specification. The generated metadata had 48 layers and sliding_window_size=1024, and the CLI logged block size 128 and disable_hybrid_kv_cache_manager=False. vLLM 0.32.0 ModelConfig.get_sliding_window reads only sliding_window. The earlier CPU planner supplied a stand-in accessor that returned 1024, hiding that discrepancy. Keep the adapter guard. Expose both names in the generated text config and check the installed accessor on the actual parsed config. No weights or inference arithmetic change. Estimate 0.04 h plus a complete suite rerun. This run and its replacement cover the same model changes.

### Fresh attention partials and extra query workers

2bcbb066f66, 0.0198 device h. Exact logits at all three lengths and both batches for both variants against baseline. These are repeated pages. Fresh accumulation plus early output padding gained 0.0903 ms at B1 32K, so carry it to the next speed round. The extra head workers instead lost 0.1659 ms vs fresh at B1 32K and 0.1350 ms at 4096. This is close to the extra KV floor estimated above. At 128 it saved 0.0941 ms. Retain as diagnostic only until a short-page schedule is tested.

| Batch | Context | Baseline ms | Fresh partial and early pad ms | Also head workers ms |
|---:|---:|---:|---:|---:|
| 1 | 32768 | 12.4899 | 12.3996 | 12.5655 |
| 1 | 4096 | 11.8536 | 11.7814 | 11.9164 |
| 1 | 128 | 11.4477 | 11.3664 | 11.2723 |
| 16 | 32768 | 60.7154 | 60.6705 | 60.6247 |
| 16 | 4096 | 51.6167 | 51.3420 | 51.3792 |
| 16 | 128 | 46.6831 | 46.6876 | 46.6534 |

### Message activation on the SFPU

Estimate 0.10 h plus 0.02 device h. Each 16-row paired controller used 57.62 µs from the down reduction to ready-to-exchange normalized squared sums. Moving the rational gate evaluations off the vector processor is bounded by 2.77 ms per 16-row decode or 177 ms per 2048-row prompt with four groups. Six 16×32 half tiles on a single SFPU require 96 groups of 32 lanes, roughly 50 instructions per group, ~3.6 µs at one instruction per 1350 MHz cycle before overhead. Preserve the rounding between each reciprocal product and subtraction. A helper forcing non-LTO compilation hit an internal error in rvtt_immvar_expand on both unchanged and trial inputs. Using the checkout's one-partition LTO and a native relocatable link generated the expected separate multiply and subtraction.

### Early divergence and relative attention

The partial 32K diagnostic reached visit 32. Keeping all current-interval inputs in FP32, the error induced by the device history exceeded the contribution from casting the ideal history into the storage format by over two orders of magnitude at late global visits. The statistic is relative L2 on every eighth query. At visits 5 / 11 / 17 / 23 / 29 the measured errors were 0.001031 / 0.016412 / 0.044212 / 0.054193 / 0.075445. Rounding the CPU history alone gave 0.000275 / 0.000196 / 0.000204 / 0.000187 / 0.000215. This implicates the projections and propagated earlier activations. There is little return in widening only storage. Continue to isolate early errors.

Estimate 0.08 agent h and 0.06 device h. A remaining BF16 activation is the 16-component query for the learned 1024-position bias. Duplicate each profile inside its existing 32-column alignment and use the other 16 columns for the low component of the query. Same weight bytes, same number of matrix tiles. Up to 6 × 32 extra query bytes per three-head group, replacing explicit zero stores in decode. The BF16 rounding bound on each query component drops from 2^-8 to 2^-16. Also expose the previously isolated SFPU exponent schedule to the offline full prompt graph. Neither trial changes the running server.

2b504362038 elapsed 0.036 h to commit, including offline pack-kernel compilation. No whole vector stack spills on the narrow or wide kernels. Isolated across 48 × 579 CPU golden rows, the error due solely to relative-query BF16 casting was 0.000406 at the attention context and 0.001331 at the relative projection. With the remainder those fell to 0.000000619 and 0.00000196. Full trajectory effects pending.

For the long continuation the high-KL logits do not all follow an immediate router change. At logit index 96 (KL 2.092), the corresponding row first changed routes on visit 23. Its residual error was already 5.76% before that change. The nearby three rows first changed at visits 24, 15 and 34. At index 2 (KL 0.850), the first change occurred on visit 5 at a reference margin of 0.000316 and MLP branch error rose to 5.68%. Among the first 128 rows only one had changed routes by visit 5, compared with 12 of 333 later rows. These counts show the early bucket is more sensitive to error, not uniformly more divergent.

### Short context query workers

Estimate 0.04 agent h and 0.02 device h. The 0.0941 ms gain at 128 came from assigning otherwise idle workers to query heads. With 2–3 pages, the extra two reads per head group cost 0.256–0.384 µs per visit at peak DRAM bandwidth. The measured gain at 128 is 2.35 µs per local visit. Test this assignment at B1 for all attention layers below 384 positions. Above that cutoff all workers use the regular three-head assignment. CPU checks cover ownership through 1,048,575 and the idle sentinel plus the unchanged schedule tests.

### Paired controller softmaxes

Estimate 0.06 agent h and 0.02 device h. The two groups already occupy one vector of partial sums. Share the second read of 24×64 bytes and one of two sequences of reciprocal RMS, exponential and reciprocal, preserving independent max and mass reductions. For one 16-lane vector at VLEN 128 this removes roughly 24 loads, 24 adds and 40 arithmetic instructions, at least 352 vector lane-group operations before issue and dependency stalls. The measured controlled branch cost is an upper bound. At 48 paired reductions per step, even 1 µs saved per reduction means 0.048 ms per decode and up to 3.07 ms per 2048-row prompt in four groups. Test behind INK_DUAL_COEFF with no change to live settings.

### HTTP checkpoint 4b7a2a1281

TTI 024254b3abed6b4e428c56d08ef9e5f17a483182. Report 1797619782876322827. **22/22 passed** in 440.48 s (0.1224 h). No failures. The corrected sliding-window configuration retained all checks. Host sampling covered 6,052/8,802 steps (68.76%). Device sampling covered 2,742 full and 8 filtered steps. Uncached prompt tokens 3,464.

Warm server, fresh prefix per request, completions with greedy sampling, 128 output tokens, three repeats at B1 128 and one elsewhere. Cached-token counts must be zero. Speed excludes the first token from the decode interval. The first-token estimate uses the greater of useful HiFi4 work and one all-expert weight read across the 48 visits (49.781 ms), then one decode step at that input length. As on earlier runs the all-expert assumption overestimates bytes when the prompt has incomplete expert coverage. No synthetic estimate for B16 union coverage.

| Users | Prompt | TTFT s | TTFT floor ms | Floor / TTFT | Per user t/s | Total decode t/s | End-to-end t/s | Host steps |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 128 | 0.1908 | 54.789 | 28.71% | 87.60 | 87.60 | 76.98 | 0/381 |
| 16 | 128 | 2.0281 | — | — | 19.18 | 306.85 | 235.87 | 0/127 |
| 1 | 4096 | 3.1419 | 72.116 | 2.30% | 82.60 | 82.60 | 27.35 | 0/127 |
| 1 | 2048 | 1.5717 | 54.891 | 3.49% | 84.79 | 84.79 | 41.45 | 0/127 |
| 1 | 8192 | 6.4562 | 142.287 | 2.20% | 80.87 | 80.87 | 15.95 | 0/127 |
| 1 | 32768 | 29.0069 | 620.253 | 2.14% | 70.50 | 70.50 | 4.15 | 0/127 |

**FUNCTIONAL** at 128/128 for one user. Decode 42.24% of the TTI 207.41 tokens/s ceiling. TTFT 8.09× its 23.571 ms ceiling. COMPLETE needs ≥103.71 tokens/s and ≤47.14 ms. At the hardware DRAM floor of 5.009 ms, the corresponding decode ceiling is 199.66 tokens/s. Measured 11.416 ms represents 43.87% of it. Relative to a767dbbaff3 the 128-token TTFT fell by 53.1%, while decode rose by 5.5%.

First-token times relative to the supplied targets (128, 4096, 32768): 1.91×, 6.28×, 7.25×. Longer prompts need the most work.

4935d30d93b and 0f5e99558cc each took ~0.02 h through precommit. The first native build of the paired coefficient helper emitted 22 register saves and restores on the stack. Inlining that helper reduced the number to zero. This addresses the ABI risk before a device launch.

The seven-stage timings above place the controlled front and MLP mix at up to 742 ms per 2048-row chunk, including projection. Estimate 0.10 h plus 0.02 device h. Measure the current controlled and plain branch costs in isolation. Check independent prefetch of the next controller weights and split the work by task before changing the layout.

### More precise SiTU activation

At 3919bfa49f7 the offline SiTU comparison isolates a significant remaining approximation. The standard softcap uses the Sollya tanh polynomial even in the FP32 destination mode. On activations from the 48 visits the relative errors were 0.000615–0.001000 for stock and 1.51e-7–1.83e-7 for the rational replacement. With the same router and first projection on visits 0, 5, 18, 23 and 47, the errors after down projection using the two-term activation were 0.000453–0.000856 and 1.75e-6–2.03e-6. Allow 0.04 h for graph integration, 0.08 h device. Match the wide and narrow implementations, check isolated goldens and the long tail separately and together with the two-term relative query. Check a B1-only specialization using active faces against the entire tile. Expose the previously built expert overlap options to the diagnostic probes. Keep the public generator unchanged pending checks.

The 32,768-token repeat with continuation captures completed at 19:02:47 UTC. All 48 layer snapshots were written. Hidden states and logits reproduced exactly against the initial FP32 goldens. Actual 1,929.51 s (0.536 h), peak RSS 15.87 GiB. Input and sample filters unchanged.

### Separating KV storage error from propagation

The f1f159c9948 continuation used the six corrected paths. For every visit, recomputing the FP32 context at every eighth query agreed to within 1e-5 relative L2. The next comparison replaces just the prior history, retaining every query, relative input, sink and key/value in the suffix at FP32. The first two error columns compare stored K and V to the FP32 history. The next two compare attention using actual device history or rounded ideal history to attention using full FP32 history. Prefix mass includes the sink in the normalization. The route and output columns use all 461 suffix rows and the original device graph. The table lists the first visit and all eight global visits.

| Visit | K | V | Context with TT history | With rounded FP32 history | Prefix mass | Changed expert sets | Output |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.000547 | 0.000471 | 0.0000653 | 0.0000560 | 14.4% | 0.22% | 0.003250 |
| 5 | 0.003508 | 0.005612 | 0.0010307 | 0.0002753 | 45.8% | 1.30% | 0.003729 |
| 11 | 0.057046 | 0.088547 | 0.0164119 | 0.0001964 | 38.8% | 8.68% | 0.034099 |
| 17 | 0.105157 | 0.163263 | 0.0442118 | 0.0002044 | 51.5% | 6.51% | 0.029742 |
| 23 | 0.191804 | 0.273670 | 0.0541925 | 0.0001870 | 43.6% | 28.20% | 0.107566 |
| 29 | 0.193208 | 0.288488 | 0.0754447 | 0.0002151 | 50.5% | 18.44% | 0.071272 |
| 35 | 0.272538 | 0.372213 | 0.0818332 | 0.0001606 | 51.0% | 39.48% | 0.162994 |
| 41 | 0.255938 | 0.350088 | 0.0750916 | 0.0001802 | 53.6% | 36.23% | 0.156576 |
| 47 | 0.240355 | 0.299555 | 0.0316569 | 0.0002788 | 37.5% | 31.02% | 0.153220 |

Across visits, 5,019 of 22,128 expert sets differed. The gap between the two context columns measures accumulated upstream divergence. Earlier rounding can induce new expert choices, so an ideal-history cast alone also underestimates the effect of changing precision throughout the graph. At the final visit the context error with actual history is 113.5 times the isolated packing error. The CPU-only short activation experiment at c0531fbfd6f estimates KL mean/p95 and top-1 of 0.009587/0.027526, 96.93% for the existing casts, 0.006956/0.020669, 98.19% with paired relative queries, then 0.002065/0.007806, 99.10% retaining FP32 normalized KV as well. It omits hardware reduction errors. The initial 128 positions remain sensitive. The first-bucket p95 increased from 0.0779 to 0.0939 for paired relative queries alone. These are sensitivity measurements only.

At 19:04:11 UTC the supplemental 524,288-position reference started. Using eight CPU threads, one 256-query global block took 1.766 / 3.431 / 5.201 / 7.206 s at 131K / 262K / 393K / 524K. The integrated estimate is 15.93 h for global attention plus ~5.5 h for other layers, 25–29 h allowing for contention. At 1,048,576 the quadratic term alone projects to 63.7 h, beyond the 48 h budget.

### Staggered HTTP generation at 4b7a2a12817

The full profile passed. The greedy and seeded HTTP control requests and their repeats matched the generator. Ten staggered streams reached nine simultaneously generating requests. The two longest responses completed at 10,047 and 10,241 tokens. Six shorter streams reproduced token IDs in solo runs. The 30,000-token parent and 17-token follow-up after generation used 29,952 cached tokens. The follow-up and independent cold prefill produced the same 97 IDs. Zero host samples in 11,318 decode steps, 62,935 uncached prefill tokens. Elapsed ~0.088 h. These are first-run recordings, with the earlier independent generator controls. Time for the full HTTP sweep before these controls was ~0.017 h.

The SWE short evaluation started at 19:05 UTC on the same unmodified process. Use its own preflight and counters. This is an early checkpoint. Scoring and solution review are pending.

### Optional extra precision in the first visits

Estimate 0.8–1.2 agent h for kernels, 0.2 h for graph integration plus tests. Correcting the first six visits requires one buffer set with an additional 128 KiB per page on each chip. At 9232 physical pages this is 1.127 GiB. Twelve visits cost 2.254 GiB. Use two terms each for Q, K, V and the numerator weights, accumulating high by high and both cross terms in FP32. The additional cache read for B1 32K over the first twelve visits is 74 MiB per chip, 0.152 ms at peak bandwidth. Release decisions depend on the short and long measurements, including the paired query and SiTU gains already in testing.

### Evaluation timing

Estimate 0.035 h. The SWE client used nonstreaming completions. A nonstreaming HTTP response lacks the first-token timestamp. Compute mean TTFT and decode tokens/s per user from the server's time_to_first_token_seconds and inter_token_latency_seconds histogram differences. Require TTFT count equal to logged replies with usage, each reply nonempty, and decode interval count equal to total generated tokens less one per reply. Withhold the derived rates on a discrepancy. This is offline accounting on the existing before and after snapshots. It does not change any requests or the live engine. The preflight baseline had 187 requests and 60,255 intervals for 60,442 generated tokens.

73039915359 selects early attention precision on complete six-visit groups in the diagnostic graph. Three CPU unit tests passed for all 48 visits and the additional traffic, including the rejection of a four-plane cache for an eight-plane kernel. Estimate 0.04 h and 0.08 device h to cover the same shapes in the two isolated FP32 probes. Kernels are a separate item pending measurements. Nonstreaming timing accounting passed three unit tests including one inconsistent counter example. The SWE endpoint accepts tool calls and has reused 344,192 of 387,768 prompt tokens through the first 21 replies.

### Decode attention reduction

Estimate 0.06 h plus 0.02 device h. From the 72 worker marks of 6b2e9b058a on real 32K history, median early local visit at B1 used 7.3 µs to publish KV, 34.3 µs for attention, and 4.3 µs for the output projection. At B16 these were 29.8, 121.5, 5.2 µs. Controlled visits used 46.5 / 35.2 µs on the B1 front / MLP mix vs 13.2 / 11.5 on the first 18 visits. At B16 the corresponding times were 221.8 / 201.1 and 81.4 / 76.8. At attention completion the median lag behind the last core was 0.3 µs for both batches, after the barrier. Measure reduction separately.

Each head combines up to 32 stripe outputs with independent channel accumulations. The current loop reads each 64-byte stripe factor eight times. Sharing it across four contiguous 16-channel groups saves 6 × 64 × (40 × 9 + 8 × 32) = 236,544 bytes of loads per reducer across 48 visits at B1 32K. At 16 bytes per RVV cycle and 1.35 GHz the removed loads cost at least 10.95 µs in isolation, before address and loop overhead. This leaves the weighted FP32 sum order unchanged. Also test RNE narrowing on the final gated pair, which currently rereads its high term before computing the low term.

d6a47dcf13f compiled offline with zero whole-vector saves in both cache configurations. The 16-byte-per-cycle vector load ceiling above is an issue-width estimate, subject to the device check. Elapsed to native compilation and commit ~0.019 h.

### Paired gate application

Estimate 0.035 h and 0.01 device h. On the SFPU controller schedule, both gates are ready when PACK reads their tiles. Applying the carry and incoming message together and accumulating the norm eliminates the intermediate L1 write and two reads of six 64-byte vectors per row. At 16 rows, three groups for the front and one for the MLP, with 24 participants each and 24 controlled visits this would save 42.47 MB per 16-token decode across the chip and 5.44 GB at 2048 rows. The bound per critical worker per half-chunk is 18 KiB, with the up-and-gate stage taking 57.62 µs on the older RVV gate implementation. Compare output equality and timing against SFPU alone.

### Replay through the live server

Estimate 0.16 agent h implementation, ~0.25 h per 25,000 generated positions at 40–80 steps/s including prefill, plus API checks. The previous trajectory replay drove the same model adapter offline. Add an independent test using vLLM's custom logits processor on the loopback server. The hook copies the entire vocabulary before selecting the recorded next ID and uses one replay request at a time. Compare the returned IDs with the recording and later builds against the accepted logits at every generated position. The plugin selects host sampling for a custom processor, so these requests measure accuracy only. Do not include this configuration in serving or eval speed. The ordinary async device path retains the concurrent controls above.

### Shared-prefix suffix measurement

At 32K the read bound for a 2048-token suffix is at most about 51 ms if all 128 experts activate on every visit, plus the cost of any paired history. Estimate 0.05 h to instrument, 0.02 device h incremental. Replay the last measured chunk from the same aligned boundary outside the timed interval, record actual routing and require exact last-token logits. Count the prefix once across rows, all touched experts once per visit, and all embeddings. At maximum length use the final chunk ending exactly at 1,048,576. A suffix beyond that length would exceed the declared model limit.

The HTTP replay harness took ~0.04 h through the initial commit. All nine CPU tests covering replay, serving controls and page sizing passed. A deliberately changed distribution with the same forced output was detected. Live replay remains to run.

### Distribute residual attention and controller work across TP4

88fd6d97c11 implemented the suffix counters in 0.042 h including hooks. Two CPU tests passed. The device check is pending the end of SWE short.

Estimate 0.70 agent h to first working distributed layer, 0.12 h additional device work. At 75ecc9653bf visit 18 the front took 15.42 ms and the MLP mix 5.17 ms for 2048 rows. These revisit the same inputs with identical controller weights on each chip. Four equal row partitions would remove at most 15.44 ms from that 20.59 ms per controlled visit. Preserve each 24-worker reduction order and keep both BF16 planes. A controller input to each projection is 18.87 MB across 2048 rows. Two pair exchanges send 1/4 then 1/2 the total volume per chip, 14.16 MB for a single branch or 42.47 MB for all three QKV branches. At two links per direction and 50 GB/s per link, without overlap this costs at least 0.566 ms for the four branches. The measured 2048-row two-stage reduction moved 37.75 MB per chip in 1.03 ms. Allow for sequential publication, unbalanced row counts and the remaining projection. Predict 7–11 ms saved per controlled visit, ~170–260 ms per 2048 tokens.

Use local memory for gathered rows and alias the temporary stripe input banks with the stationary projection weights after the last reader fence. Limit an exchange to 1024 rows, 288 KiB gathered per worker. Exchange only identical normalized activations. Every column projection remains on the chip owning the rank-local weights. Test against the existing fused program before integrating. Unchanged serving defaults.

The initial exchange and probe took 0.07 h through offline compilation, including precommit. The BRISC and NCRISC kernels compiled natively, as did PACK without vector register spills. Each chip produces disjoint intervals of 32-row tasks per branch. All four chips receive those same intervals, then project their own columns. The test changes every tile after the first to distinguish misrouted rows, poisons the outputs, compares all four ranks with replicated computation bit for bit, and separately checks the first tile against FP32.

### Independent decode exchange buffers

aa4ffc3bc4c is the first distributed prefill candidate. The next independent item has a 0.10 h implementation estimate plus 0.04 device h. At e30da49c7d, the two-phase exchange took 21.056 / 64.447 µs at B1 / B16 including read, copy and write. Full decode at 6b2e9b058a used ~21 and ~96 µs per pair of reductions including convolution. Separate the two transport buffers so a late peer cannot overwrite live data and the second cross-chip rendezvous can be removed. This costs another 18 KiB per transport worker at B1, 288 KiB at B16. Try 4 KiB packets with eight independent packet headers. Per link and direction the second change reduces direct and relay packets per phase from 5 to 3 at B1 and 54 to 27 at B16. Saving a microsecond per phase is 96 µs per step. Check changed inputs on trace replay and the complete layer independently.

### Served SWE-bench Verified checkpoint at 4b7a2a12817

The server drained and exited cleanly. Engineering smoke test only. Harbor completed both tasks with no trial errors. **Raw 2/2, audited 2/2 (100%, Wilson 95% interval 34.24–100%)**, compared with [the model card's 79.2%](https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/5703cc202c340ac1bfcaa761345d5fd4cfc1d21c/README.md) on the full 500. Each of the two represented difficulty groups had one solve (20.65–100% individually). This sample is too small to establish a difference.

| Task | Difficulty | Reward | Replies | Tool calls | Generated tokens | Largest prompt |
|---|---|---:|---:|---:|---:|---:|
| psf__requests-1142 | <15 min | 1 | 64 | 64 | 37,844 | 93,223 |
| pydata__xarray-3993 | 1–4 h | 1 | 75 | 76 | 20,308 | 68,856 |

The requests trajectory used loopback and example URLs for tests. The xarray trajectory searched local Git history and inspected an earlier two-file diff. Eight subjects contained no target issue ID. The four-file working diff shared one path and only one of its 49 distinct nonempty added lines with that diff. The history lookup is a caveat. No evidence of fetching or copying an upstream fix or installing a solved release on either task. Zero reply scan flags, malformed tool arguments, cap hits, adjacent repeated-line bursts, exactly repeated commands or replacement characters. Both progressed through editing, running tests and submitting. The audit decisions are saved with the private run artifacts.

Pinned Verified revision 2, Harbor 0.29.0, mini-swe-agent 2.4.6, Bash-only agent with network access, temperature 1, top-p 1, top-k 0, min-p 0, high reasoning, 8192 output tokens per call, 250 turns and 3000 s agent time per task. One active trial at a time. These two predetermined tasks, agent version, local template and parser, inference arithmetic, caps and environment are specific to this run. The card specifies bash only and does not establish equivalence of the other details.

Wall time 0.4070 h (1465.22 s), 39.69 output tokens/s aggregate including tests, setup and tool time. The planning estimate was 0.0969 model h. Engine histograms agree with all 139 replies and 58,013 post-first-token intervals. Mean TTFT 1.8611 s, 77.23 output tokens/s per user during decode. The nonstreaming client cannot measure first-byte streaming latency. Of 6,482,810 prompt tokens, 6,312,320 were cache hits (97.37%) and 170,490 were actually processed. Zero preemptions. Per-request prefill time share 24.75%. Worker counters reported **0 host samples out of 58,152 steps**, all full-distribution device samples. The usage and ID lengths match for all 139 replay records. Maximum generated length 3743. The complete server job including parameter tests, controls and timing took 0.6654 h.

### Initial relative and activation precision results

4becb24b9b2 took 0.021 h through compilation and hooks for the two exchange options. Both transport RISCs passed offline compilation.

32a3c87bc37, 0.0135 device h. With all six corrections, two-term relative query and rational SiTU, short mean KL 0.010083, p95 0.023677, 97.65% top-1 on 553 scored positions. The initial 128 still have 0.032876 / 0.112314 / 92.19%. Matched short tail on the 436 positions also used for long measurements 0.005212 / 0.016441 / 99.08%. On synthetic shared history, without the B1-only schedule, B1 at 128 / 32768 took 11.9676 / 12.9651 ms, 41.85 / 43.21% DRAM, B16 took 46.6377 / 60.5710 ms, 34.15 / 42.12%. These timings include the precision changes together. Test the additional early KV precision against the same continuation.

### Measured distributed prefill and long-context effects

All 40 row exchange cases at aa4ffc3bc4c matched replicated results exactly on every rank, both planes included. 0.0118 device h. Times below include the rank-local QKV projection. The combined controlled visit saving at 2048 is 9.74–10.17 ms compared with the estimated 7–11 ms.

| Visit | Rows | Front µs replicated → distributed | MLP mix µs replicated → distributed |
|---:|---:|---:|---:|
| 0 | 128 | 217.99 → 273.77 | 80.69 → 214.64 |
| 0 | 512 | 520.92 → 614.88 | 274.0 → 259.57 |
| 0 | 1024 | 937.11 → 1173.93 | 524.65 → 507.32 |
| 0 | 2048 | 1738.3 → 2338.41 | 1030.28 → 1029.56 |
| 5 | 128 | 488.7 → 495.72 | 82.53 → 212.01 |
| 5 | 512 | 1598.19 → 1601.62 | 274.77 → 256.09 |
| 5 | 1024 | 3068.15 → 3227.04 | 529.58 → 495.47 |
| 5 | 2048 | 5996.94 → 6436.82 | 1042.55 → 985.31 |
| 18 | 128 | 1140.69 → 737.73 | 349.4 → 462.56 |
| 18 | 512 | 4116.8 → 2331.41 | 1296.16 → 551.78 |
| 18 | 1024 | 8105.23 → 4614.96 | 2493.04 → 1009.03 |
| 18 | 2048 | 16032.33 → 9199.34 | 4931.72 → 2022.2 |
| 23 | 128 | 1198.79 → 746.79 | 365.36 → 461.76 |
| 23 | 512 | 4284.65 → 2364.15 | 1272.73 → 529.38 |
| 23 | 1024 | 8365.91 → 4669.35 | 2512.12 → 1016.31 |
| 23 | 2048 | 16550.83 → 9282.88 | 4935.85 → 2032.88 |
| 47 | 128 | 587.76 → 565.18 | 202.7 → 252.56 |
| 47 | 512 | 1897.82 → 1747.68 | 445.21 → 322.59 |
| 47 | 1024 | 3707.74 → 3447.85 | 851.83 → 613.01 |
| 47 | 2048 | 7122.85 → 6896.58 | 1647.19 → 1202.01 |

Opt in on the controlled front at 128 and above. Retain replicated projections on plain visits and use distributed MLP from 512 rows with at least three input blocks. Shorter MLP calls underfill the four chips. Estimate 0.04 h integration and 0.08 h device checks. Also select dense SFPU attention casting and shifting for a combined diagnostic. Agent test 10fe7a902e7 reduced the 2048-token global attention at 32K from 87.14 to 30.82 ms, vs 53.85 ms with SFPU exponential alone. All compared outputs were exact. Over eight global visits that promises up to another 184 ms at 32K on top of the exponential change.

At 32a3c87bc37 the real prefix with the new relative query and SiTU, plus SFPU exponential, took 0.1451, 3.1141, 27.5887 s at 128/4096/32768. Useful FPU 1.36%, 2.15%, 2.23%. Device run 0.0287 h. Long KL mean 0.018794, p95 0.092534, top-1 95.64%, n=436. The first full bucket scored 0.045815 / 0.138910 / 89.06%. Full and resumed prefill had identical logits. The instrumented serial continuation matched every row. The matched short interval had 3.44 points higher top-1 and 5.63× lower p95 KL. In the follow-up CPU replay the first residual relative error fell from 0.000559 to 0.000385. The output after visit 47 still diverged by 0.145925 and 30.15% of its expert sets differed. These changes alone fail to close the gap. Test the paired prefix.

### Controller timing and intra-chip movement

32a3c87bc37, 0.0155 device h, all 48 wide comparisons exact. On visit 18 at 2048 rows in the replicated layout, front and MLP mix took 16.029 / 4.920 ms, 15.924 / 4.915 ms with paired coefficient calculation, 12.464 / 3.659 ms with SFPU gate evaluation added and 12.184 / 3.574 ms with combined gate application. At 128 the same combinations took 1171 / 355, 1139 / 357, 920 / 276 and 905 / 270 µs. The measured up-projection and gate span on the first front group dropped from 64.84 to 23.17 µs at 2048. Combined gate application saved 365 µs per visit above the other two changes, or ~8.8 ms across 24 controlled visits.

46834662622 and 0f5e99558cc each matched in 25/25 narrow comparisons. Each took ~0.0095 device h. Medians over visits 0, 5, 18, 23 and 41 for 1/2/4/8/16 rows were −1.85 / −0.06 / 10.09 / 34.46 / 78.10 µs saved for SFPU alone and −0.70 / 0.64 / −6.10 / −2.64 / 6.91 µs saved for combining the coefficients alone. Avoid SFPU under four rows. There is little evidence for keeping the combined coefficients in narrow decode.

ba360544e92 took 0.037 h through precommit for the integration. Estimate 0.10 h for distributed multicast and 0.02 h device. For a 2048-token controlled front at aa4ffc3bc4c each worker processed 48 projected groups. Of each three, one sends to 24 peers and two to 9 each, with twelve 1 KiB transfers per peer. This amounts to 8064 sends per worker. At 32 bytes/cycle and 1350 MHz, injection alone needs 191 µs per worker, plus command overhead. The last replicated front group used ~15–23 µs per half for distribution. Rearrange the 96 workers into three 8×3 rectangles and one 3×8, split only at physical coordinate gaps. Multicast to every peer, keeping idle columns in the synchronization. Target 0.5–1.0 ms saved per controlled front. Compare the whole result again against replication.

### Raw projection history

6a4f0cc23a3 took 0.035 h through offline compilation and precommit. It selects SFPU only for ≥4-row scheduled calls if requested, with multicast disabled unless explicitly selected.

At 0e88ac4ee6e paired first twelve visits cost 0.0162 device h. Short KL 0.008079 / 0.032887 / 96.93% top-1, first 128 0.019511 / 0.085102 / 91.41% and matched tail 0.004833 / 0.017960 / 98.39%. Mean KL improved relative to the unpaired relative+SiTU test, but p95 and top-1 regressed. B1 32768 took 13.2308 ms against 5.7539 ms (43.49%), 0.266 ms extra vs the estimated additional 0.152 ms DRAM floor. B16 took 63.1407 ms against 27.8153 ms (44.05%). At 128 positions, B1 and B16 took 12.0504 and 46.6395 ms.

One remaining independent rounding site is the history of three raw K and V vectors. These values are later multiplied by learned convolution coefficients before the KV stored for attention is even computed. CPU simulation of removing this cast with the paired relative query gave 0.007112 / 0.028063 vs 0.006956 / 0.020669 with E6M9. First 128 p95 improved from 0.09392 to 0.06695. Test in conjunction with the other changes because early error can change expert selection. Estimate 0.30 h kernel and 0.08 h host integration. Per device add 12 × 128 × 2 × 9232 × 8 = 216.375 MiB of storage. Extra traffic for 48 visits at B1 is 147,456 bytes, 0.288 µs at peak before accounting for the larger CB allocations.

### Precision and transfer checkpoints at 19:44 UTC

At ba360544e92, 0.0309 device h, the paired first twelve visits, distributed rows, combined coefficients, streamed SFPU gates and wide cast and shift gave 0.1246 / 2.5357 / 22.3057 s at 128/4096/32768 (1.58 / 2.64 / 2.76% useful FPU). The teacher continuation matched the resumed suffix exactly. KL mean 0.020332, p95 0.068309, 94.72% agreement overall after 32K, and 0.055765 / 0.239046 / 89.84% in the first full bucket. The isolated history rounding contribution to visit 5 attention fell from 0.000275 to 0.0000016. Context with actual TT history still differed by 0.000208 on that visit and by 0.011617 at visit 11. The visit 0 output error rose to 0.005148 with three changed expert sets. Visit 47 output error 0.160436, changed expert sets 32.32%. Keep the paired-cache option experimental. At f6ec2744f07 and c2b3edeb509 both sides of the FP32 raw-ring experiment compiled. Host integration including queue ~0.034 h. Six CPU tests passed.

At 4becb24b9b2 all 168 transport checks had zero maximum absolute difference after fresh inputs, trace timing and 12 changed-input replays per case. Device time 0.0053 h.

| Rows | Two phases µs | Separate storage | Bursts | Both | Saving across 48 visits |
|---:|---:|---:|---:|---:|---:|
| 1 | 20.831 | 20.064 | 19.631 | 19.125 | 81.9 µs |
| 16 | 65.168 | 64.387 | 49.079 | 48.055 | 821.4 µs |
| 32 | 117.114 | 115.610 | 82.855 | 82.017 | 1684.7 µs |

At 6a4f0cc23a3 (0.0124 device h), multicast was exact in 40/40 cases. At visit 18, 2048-row front projection took 21.180 ms vs 12.183 ms replicated with the same controller options, worse than the original unicast distributed time even before adding faster gates. Visit 23 cost 21.318 vs 12.482 ms. At 128, 1.418 vs 0.904 ms on visit 18. Reject multicast. Every peer had to receive even unused columns and wait for all senders. The independent MLP at 2048 benefited from the gate changes, 1.681 vs 3.568 ms for replication. The combined decode test will include the 30/30 exact split-stripe cases from ac317cf13d6 which saved 45.84 µs median at B16, plus the two TP changes.

### Matrix rounding sensitivity

The first QKV projection probe found relative error 0.000158–0.000221 even when the FP32 reference multiplied the exact same BF16 operands. This is about 60 times the input error from two-term rounding. Estimate 0.09 h to isolate. Probe one active product, sparse and dense K reductions, and the real layer with the same sum in several orders, complementary partial sums and reduced input mantissas. Compare total error and the gain component. Splitting K across two independent accumulators costs one extra FP32 tile addition and at least one extra pack on a full tile. Retain a more expensive reduction only if it materially reduces error under actual activations.

### Suffix instrumentation warmup

At 6a4f0cc23a3 the unpaired graph with row distribution, streamed SFPU gates at ≥4 rows, wide cast and shift and the corrected expert optimizations reached B1/B16 10.8938 / 43.7205 ms at 128 and 11.3224 / 48.0267 ms at 4096. The first 2048-token suffix after 4096 took 1.2725 s with 4711 visit-expert pairs. Last-token logits exactly matched the ordinary trace. DRAM 38.81 ms and FPU 34.72 ms, 3.05% utilization of the larger bound. On the next step the allocation checker caught a new persistent GenericOp program-cache buffer, number 3868, created by the extra route recorder. The run ended cleanly on exception after 0.019 h. Preallocate the records and run the instrumented shape once before capturing any trace. Keep tracking enabled. Estimate 0.025 h and 0.03 device h.

### Scheduled decode comparison

6ab2e8aa291, 0.0236 device h, synthetic shared prefix. The baseline uses the two-term relative query, high-accuracy SiTU and normalization, single-row SiTU, overlapped expert scheduling, fresh attention partials, early padding and SFPU controller gates for rows ≥4. The second schedule adds both fabric changes and independent stripe row groups. The third also uses query workers for short contexts, combines four channel groups per reduction weight and uses RNE narrowing for the attended context. All comparisons were exact across all logits at both batch sizes and all five lengths. The first transfer change at B1 32K saved 90.7 µs vs 81.9 µs projected from the standalone TP probe. At B16 the transfer and split-row changes saved 3.457 ms vs 3.022 ms from the sum of the two isolated estimates. The third schedule saved another 38.5 µs at B1 32K and 216.5 µs at 128. At B1 32K, 11.8158 ms vs 5.6024 ms gave 47.41%. The remaining gap to 50% is 0.611 ms.

| Batch | Context | Baseline ms | Two-stage exchange and split rows ms | Also adaptive heads and reduction ms |
|---:|---:|---:|---:|---:|
| 1 | 32768 | 11.9450 | 11.8543 | 11.8158 |
| 1 | 4096 | 11.3221 | 11.2267 | 11.1748 |
| 1 | 384 | 11.0018 | 10.8946 | 10.8482 |
| 1 | 256 | 10.9449 | 10.8523 | 10.7226 |
| 1 | 128 | 10.9298 | 10.8549 | 10.6384 |
| 16 | 32768 | 58.4682 | 55.0112 | 54.8092 |
| 16 | 4096 | 49.1430 | 45.6652 | 45.5914 |
| 16 | 384 | 45.1226 | 41.6679 | 41.6121 |
| 16 | 256 | 45.0209 | 41.5561 | 41.5036 |
| 16 | 128 | 44.5784 | 41.1022 | 41.0372 |

At c2b3edeb509 the combined paired-cache and FP32-history program hit the L1 guard before execution (0.0083 device h). Its static boundary 1,551,360 exceeded the live limit 1,547,904 by 3456 bytes. The watchdog reset the chips after TT_THROW. I retired the queued duplicate before launch. The two-term controller writes six tiles directly, so CB13's 36-tile legacy conversion area can shrink by 60 KiB on this diagnostic path. Require the tiled two-term controller at descriptor construction. Estimate 0.02 h and 0.025 device h.

### Matrix product and full-precision history probes

At 0a0129c2f2b (0.0044 device h) single nonzero K products exactly matched double. BF16 × BF16 over K=2304, with HiFi4 and FP32 accumulation, gave relative L2 0.000194, 0.000214, 0.000183, 0.000221 on visits 0, 5, 18, 47. For visit 0, sequential halves, quarters or eighths recombined in FP32 all gave 0.000194. Splitting by K modulo 2, 4 and 8 instead gave 0.000134, 0.000080 and 0.00000053. This localizes the larger error to combining eight concurrent products. A scalar gain correction would remove only 1.2% of relative error. Sorting by input strength reached 0.000177. Eight complete passes over dense inputs would be expensive even with weight reuse, particularly at wide prefill.

After the guard failure the launcher reset the four chips and the next run initialized all four. At 6801132df88 (0.016 device h) the smaller scratch allocation fit. Keeping the raw convolution ring in FP32 with two paired groups achieved 0.009793 mean and 0.03960 p95 KL with 97.65% top-1 over 553 positions, 0.005207 / 0.021232 / 98.39% on the matched 436. B1 32K measured 13.1602 ms against 5.7542 ms. This has yet to justify the additional storage and execution time.

### Real text and route attribution

2643dc0ba64 (0.024 device h) warmed the recording program before capture. The distributed row variant with precise SiTU, router normalization and SFPU prefill took 0.12489, 2.5011, 21.4236 s for 128, 4096, 32768 tokens at 1.58%, 2.68%, 2.87% useful FPU. All shared first rows matched across batches. The 2048-token extensions at 4096 and 32768 took 1.2710 and 1.4492 s with 4711 and 5776 total distinct visit-expert pairs. The actual read floors were 38.81 and 47.55 ms, FPU floors 34.72 and 44.21 ms. Instrumented replays matched the final logits exactly.

The second table gives measured / DRAM / difference in µs. Last column includes residual time outside the instrumented intervals. Collective costs include on-chip and cross-chip communication which the read bound omits.

| Batch | Prefix | Step ms | DRAM ms | Utilization |
|---:|---:|---:|---:|---:|
| 1 | 128 | 10.8891 | 5.0086 | 46.00% |
| 1 | 4,096 | 11.3196 | 5.1437 | 45.44% |
| 1 | 32,768 | 11.9613 | 5.6024 | 46.84% |
| 16 | 128 | 43.7035 | 15.4772 | 35.41% |
| 16 | 4,096 | 48.0263 | 17.4053 | 36.24% |
| 16 | 32,768 | 54.5295 | 23.0036 | 42.19% |

| Batch | Prefix | Block mixes + gates + QKV | Attention + O | Two TP sums, conv, barriers | Router + experts | Tail + remaining |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 128 | 3251 / 1157 / 2094 | 1852 / 354 / 1498 | 1117 / 6 / 1112 | 3963 / 3041 / 922 | 706 / 450 / 256 |
| 1 | 4,096 | 3249 / 1157 / 2092 | 2280 / 490 / 1791 | 1136 / 6 / 1131 | 3965 / 3041 / 923 | 690 / 450 / 239 |
| 1 | 32,768 | 3252 / 1157 / 2095 | 2917 / 948 / 1969 | 1148 / 6 / 1142 | 3964 / 3041 / 923 | 680 / 450 / 230 |
| 16 | 128 | 11655 / 1157 / 10498 | 3640 / 539 / 3101 | 4649 / 88 / 4562 | 22720 / 13244 / 9477 | 1039 / 450 / 589 |
| 16 | 4,096 | 11654 / 1157 / 10497 | 8401 / 2700 / 5701 | 4887 / 88 / 4799 | 22236 / 13010 / 9225 | 849 / 450 / 398 |
| 16 | 32,768 | 11654 / 1157 / 10497 | 17573 / 10040 / 7533 | 4823 / 88 / 4736 | 19466 / 11268 / 8198 | 1013 / 450 / 563 |

### Sensitivity to routing

At 6801132df88 long 32K continuation (0.0305 device h), FP32 history gave 0.017702 / 0.05591 / 94.95% after a 22.158 s prefill. The 3.44-point loss and increased KL still fail the long check. Exact raw storage improved first-visit K relative L2 from 0.000363 to 0.000263 and V from 0.000156 to 0.000132. At visit 7 the error returned to 0.01014 / 0.01120 and at visit 47 it was 0.22934 / 0.28806. All 461 captured continuation logits matched their original TT replay. Keep the FP32 ring experimental. Next control reverses the order of eight FP32 expert contributions while retaining the same inputs, checkpoint, router, normalization and attention (0.04 h implementation and 0.6 CPU job h estimated). Score against the same frozen goldens throughout.

### Real prefix with resident expert weights and revised decoder scheduling

At 6801132df88 (0.028 device h) against 2643dc0ba64, both TP phases with burst transfer, split rows, short-head and reduction scheduling, context RNE and resident experts saved 0.2265 ms at B1 32K and 3.6359 ms at B16. The projected gain based on the synthetic A/B was 0.129 and 3.659 ms. Another 0.530 ms would meet the B1 read target. Shared first rows and the instrumentation replays were bit-exact. Prompt 128/4096/32768 took 0.12319/2.41860/20.81018 s at 1.60/2.77/2.95% of peak useful FPU. The two suffixes took 1.23365 and 1.40164 s with unchanged expert unions and floors, saving 37.3 and 47.5 ms. Per-part cells below are measured / read floor / gap in µs.

| Batch | Prefix | Step ms | DRAM ms | Utilization |
|---:|---:|---:|---:|---:|
| 1 | 128 | 10.6243 | 5.0086 | 47.14% |
| 1 | 4,096 | 11.1520 | 5.1437 | 46.12% |
| 1 | 32,768 | 11.7348 | 5.6024 | 47.74% |
| 16 | 128 | 40.2093 | 15.4772 | 38.49% |
| 16 | 4,096 | 44.4612 | 17.4053 | 39.15% |
| 16 | 32,768 | 50.8936 | 23.0036 | 45.20% |

| Batch | Prefix | Block mixes + gates + QKV | Attention + O | Two TP sums, conv, barriers | Router + experts | Tail + remaining |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 128 | 3252 / 1157 / 2095 | 1699 / 354 / 1344 | 1025 / 6 / 1019 | 3964 / 3041 / 923 | 685 / 450 / 234 |
| 1 | 4,096 | 3258 / 1157 / 2102 | 2190 / 490 / 1700 | 1047 / 6 / 1042 | 3956 / 3041 / 914 | 700 / 450 / 250 |
| 1 | 32,768 | 3258 / 1157 / 2101 | 2832 / 948 / 1884 | 1028 / 6 / 1022 | 3948 / 3041 / 907 | 669 / 450 / 219 |
| 16 | 128 | 8947 / 1157 / 7790 | 3635 / 539 / 3096 | 4092 / 88 / 4005 | 22726 / 13244 / 9483 | 808 / 450 / 358 |
| 16 | 4,096 | 8937 / 1157 / 7780 | 8269 / 2700 / 5568 | 3998 / 88 / 3911 | 22336 / 13010 / 9326 | 921 / 450 / 470 |
| 16 | 32,768 | 8929 / 1157 / 7772 | 17511 / 10040 / 7470 | 4008 / 88 / 3920 | 19562 / 11268 / 8294 | 884 / 450 / 434 |

### Pipelined wide TP4 residual exchange

Prior dynamic wide-reduce timings at bfbd6e8c18b were 111.14/1573.37 µs for 128/2048 rows. The two-link per-direction payload minimum is 11.80/188.74 µs. The 2048-row stand-alone sum without convolution took 1033 µs. The last channel stripe waits for 64 FP32 tiles before receiving either pair and executing its convolution. Partition each stripe into bursts of 8, 16 or 32 tiles and exchange the same burst from all stripes before advancing. That allows earlier convolution and overlaps the final worker tail with communication. With unchanged transport throughput the removable tail is at most about 540 µs. Target 250–400 µs per reduction, 24–38 ms per 2048 chunk. Estimate 0.15 h implementation plus 0.04 h for the device comparison. Guarded experimental path only.

The first HTTP replay test at 32a3c87bc37 stopped before API collection (0.044 h). Its output directory under the checkout caused pytest to load the enclosing tt-metal conftest in the separate TTI interpreter, which lacks numpy. This is a harness error. Repeating the same pinned suite and commit with output under the TTI workspace, as in the successful production run. No package, assertion or test changed.

### Mixed format sensitivity

The precision screen takes 0.07 h implementation and about 0.006 device h. At 0a0129c2f2b the eight-term sum error survived BF16 source correction at 0.000194 relative on visit zero. Probe FP16-A after exact binary scaling with the same FP32 destination, and split the K groups by local magnitudes. If FP16-A preserves more partial-product bits, a two-term FP16-A input can fit the same storage and use the same FLOP count as two-term BF16 on early dense and router projections. Also measure changed top-eight sets with identical expert-normalization inputs. Eight full input passes would be four times as much math and are a diagnostic bound. Pipelined residual kernel 42d30a1583f passed independent RVV PACK, MATH, UNPACK, BRISC and NCRISC compilation. Dummy compile-time arguments were corrected from sharded to interleaved DRAM.

### Diagnostic prefix substitution

Estimate 0.08 h implementation and 0.05 device h. Earlier FP32 attention measurements showed up to 0.04 relative context error from history propagated through preceding visits. To measure the logit contribution, keep the same TT graph, freshly computed convolution rings, decoder positions and actual 32K prefix, and overwrite only the visible KV from per-visit FP32 captures. Compare local only, global only and all visits. Preserve and score the unaltered boundary logit. Check that restoring the original pages reproduces every original logit. These diagnostic results never count as served accuracy.

At 7f02b770c9f the reversed FP32 expert accumulation preserved every expert set on 32 and 579 tokens, and every top-1 on 32 and 553 scored logits. Mean / p95 KL were 5.26e-13 / 1.51e-12 and 1.63e-12 / 6.20e-12 respectively. CPU times 188 and 245 s at five threads. The 32K control is running. At the substitution checkpoint the host route and cache layout suite passed 5/5 including page boundaries, every head and both high/low planes. Use --scheduled to select the generator’s batch-dependent schedule for B1 and B16 during prefix tests, including resumed suffixes and instrumented replays. Estimate 0.01 h for this extension.

### Evaluation package preflight

Harbor exported all 100 planned SWE-bench packages from its revision 2 manifest, including the one task overlapping the smoke test. Checked 100 task descriptions, 100 environment recipes, 100 timeouts of 3000 s and 100 network-enabled configurations. These use 100 distinct swebench base images. Only the two short images have been pulled. Their reported 2.67/5.10 GB full sizes compare with 1039 GB available on the Docker filesystem at 20:07 UTC. Disk use depends on layer reuse and needs monitoring during the long run. At 240 aggregate tokens/s and 1,300 new prompt tokens/s the recipe estimates 2.15 model hours. The two-task mean of 29,076 generated tokens would instead require 3.37 h just for decode across 100 tasks. No long task started. Package preparation 0.06 h estimated, 0.038 h actual, including review.

### Gather from immutable stripe storage

At aa4ffc3bc4c the 2048-row controlled front was 9.20–9.28 ms, before SFPU controller updates. For the four groups of 24 workers, 64 row tiles × 70 QKV columns × 144 BF16 tiles × 64 cycles take ≥0.319 ms on the 96 workers at 1350 MHz, before load imbalance. Current distribution sends twelve 1024-byte messages from each of 24 sources per active destination, with two full barriers per slot. Assemble the high and low planes once before TP exchange, then pull each 12 KiB stripe directly into the consumer. This retains payload volume, reducing the 288 individual commands to 24 per receiver and eliminating 95 of 96 group barriers over the 48 slots. The three-tile inner grouping keeps the K order. At 30–50 cycles per command and an extra 1.5 µs per slot for synchronization, projected gain is 0.2–0.6 ms per controlled visit. Estimate 0.09 h implementation and 0.02 device h. An earlier rectangular multicast was substantially slower.

### Ordered overlap for distributed prefill

574048901fb built the contiguous gather in 0.017 h. The new math, pack, unpack and writer kernels compiled independently. For a controlled front over 2048 rows, the first and second exchanges transfer respectively 7.08 and 14.16 MB per link across two launches, or ≥142 and ≥283 µs at 50 GB/s. Using the 9.1 GB/s realized by the standalone FP32 reduction as a guide, sequential exchanges can take ~2.33 ms per visit. Send both directions the locally finished stripes and forward the opposite quarter one slot later. Use one semaphore per slot plus a final acknowledgement to bound scattering across the 48 workers on each link. Target 1–1.6 ms less time per controlled visit (24–38 ms per 2048 tokens), estimated 0.12 h implementation plus 0.02 device h.

### HTTP diagnostic at 32a3c87bc37

The second launch using a TTI-local output directory passed **22/22** unique parameter tests in 590.09 s. No parameter failures. Host 8698/8698, full and filtered device draws both zero, 3464 new prefill positions. The injected diagnostic logits processor forces host sampling. Keep this separate from the measured production server. Immediately afterwards the first replay produced HTTP 500 when the runner called update_state with an active replay turn. Its memory-mapped output contained exactly one completed score vector of 67. The pinned TT runner removes temporarily unscheduled rows and can later add their cached state in _update_states. Implement and check reattachment of the same active stream with exact prefix agreement before continuing. Estimated 0.06 h plus a fresh 22-test run and replay.

### Controller integration into the diagnostic scheduler

At e384a88e3e5 (0.0250 device h) all 60 exact comparisons passed. Relative to the same six shapes of controller experiments, final B1 visit savings at visits 18/23/41 were 17.39 / 25.27 / 22.89 µs. For B16, through the tree distribution, savings were 153.69 / 151.17 / 158.58 µs. Over the 24 controlled visits the means predict ~0.524 ms and 3.71 ms gains respectively. The existing B16 schedule already splits the rows, so its additional saving will be smaller. Select early controller reads, compact down tiles, contiguous remote reads and shared source reads only at B1. Keep the narrow SFPU activation disabled below four rows unless the corrected short schedule is present. This makes no change to serving defaults. Estimated 0.04 h implementation plus 0.05 device h.

### Router sensitivity on identical FP32 inputs

13d244f37ab (0.0236 device h) used every short and 32K continuation layer. This isolates matrix multiplication and CPU sigmoid/top-k with FP32 oracle inputs on all 49,920 token-visits. The two-term FP16-A trial made about the same errors as BF16. In the eight-way split only one high-plane term out of each eight is nonzero per call. Add one residual term and recombine in FP32.

| Matrix schedule | Changed expert sets at short, /27792 | At long, /22128 |
|---|---:|---:|
| Two-term BF16 | 28 | 26 |
| Two-term FP16-A | 32 | 27 |
| 2 K classes, BF16 | 24 | 18 |
| 4 K classes, BF16 | 11 | 7 |
| 8 K classes, BF16 | 0 | 0 |

For QKV at visits 0/5/18/47, relative L2 was 1.94/2.14/1.83/2.21 ×10⁻⁴ using BF16 and nearly unchanged under FP16-A. Splitting off the largest two of each eight activation magnitudes gave 0.96/1.03/0.94/1.06 ×10⁻⁴. Eight classes gave 1.49/1.60/1.40/1.70 ×10⁻⁶. The first six router visits alone account for four short and three long flips. A full diagnostic with exactly split weights still has the same logical read floor, but reads 4.13 MB of redundant zeros per visit. For the 48 decoder visits that adds at least 0.387 ms and the four projection cores do ~1.15 ms of extra matrix work at peak. Try the effect on accuracy before spending time hiding this cost. Estimated 0.10 h implementation plus 0.06 device h.

### Prefix-history intervention results

cee31193e94, 0.045 device h. Full 32768 prefill 20.8372 s, FPU floor 0.61465 s and 2.95%. Teacher-forced continuation, cold suffix and resumed split agreed exactly. Recomputed diagnostic 436-position scores with the same boundary logit and the same locally computed convolution state. All four ranks were read back and their storage words verified after each replacement.

| Historical KV replaced from FP32 | Mean KL | p95 KL | Top-1 |
|---|---:|---:|---:|
| None | 0.012456 | 0.055976 | 95.64% |
| Sliding windows only | 0.011277 | 0.026787 | 96.10% |
| Global only | 0.016955 | 0.049285 | 95.87% |
| Both | 0.008602 | 0.016727 | 97.71% |
| Original device pages restored | 0.012456 | 0.055976 | 95.64% |

Every restored logit matched its initial value. Local-window error accounts for much of the p95 change. Replacing both groups closes the long-context gap on this continuation, while global-only substitution increases mean KL. These scores measure propagation through the prefix. Only the unmodified path is eligible to serve. Early CPU accumulation reversal also shows a changed extension expert set at visit 14, compared with zero across the entire short control. Continue testing precision upstream, retaining the initial reference and criteria.

### Full decoder with compact gates

At 76ebb30abae (0.022 h device) the six full-model A/B pairs were bitwise identical. All B1 points improved by 0.49–0.53 ms. The 32K saving was 0.510 ms vs 0.524 expected, leaving 0.100 ms to reach 50% DRAM utilization. At B16 the comparator already uses split row assignment. Extra gain 0.38–0.47 ms. A separate e384a88e3e5 layer comparison without B1-specific delivery matched across all 30 visit/shape pairs through B16.

| Batch | Reused prefix | Before ms | After ms | DRAM ms | Utilization |
|---:|---:|---:|---:|---:|---:|
| 1 | 128 | 10.6951 | 10.1653 | 5.0086 | 49.27% |
| 1 | 4096 | 11.1730 | 10.6790 | 5.1437 | 48.17% |
| 1 | 32768 | 11.8147 | 11.3050 | 5.6024 | 49.56% |
| 16 | 128 | 41.0149 | 40.6363 | 15.9593 | 39.27% |
| 16 | 4096 | 45.6016 | 45.2025 | 18.0974 | 40.04% |
| 16 | 32768 | 54.9138 | 54.4464 | 25.4841 | 46.81% |

### Final page benchmark

Context 1,048,576 includes the token being processed. Use 1,048,575 existing cache entries with a final token on a private partial page. Restore its convolution and KV state from the same immutable page before each instrumented or timed call. Check all logits across restores and batch sizes and against the full prompt's last vector. Restore time is test setup, excluded from the single decode step. Keep the existing fresh-page point too. Estimate 0.09 h implementation, 0.04 device h for short checks. A 1M live prompt depends heavily on the measured global attention growth.

### Real text at 76ebb30abae

The same three B1/B16 pairs matched exactly at their shared first row. Prefill at 128/4096/32768 took 0.12240/2.41770/20.80334 s (1.61/2.77/2.95% FPU). B1 at 32K improved by 0.4183 ms over 6801132df88, leaving 0.112 ms to reach the 50% target. The second table gives µs measured / minimum DRAM / gap. Computation, overlap, page transfers and fabric costs affect these gaps. The second column of each triplet counts mandatory reads only.

| Batch | Prefix | Step ms | DRAM ms | Utilization |
|---:|---:|---:|---:|---:|
| 1 | 128 | 10.1581 | 5.0086 | 49.31% |
| 1 | 4,096 | 10.6785 | 5.1437 | 48.17% |
| 1 | 32,768 | 11.3165 | 5.6024 | 49.51% |
| 16 | 128 | 39.7291 | 15.4772 | 38.96% |
| 16 | 4,096 | 44.0076 | 17.4053 | 39.55% |
| 16 | 32,768 | 50.4720 | 23.0036 | 45.58% |

| Batch | Prefix | Block mixes + gates + QKV | Attention + O | Two TP sums, conv, barriers | Router + experts | Tail + remaining |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 128 | 2754 / 1157 / 1597 | 1664 / 354 / 1309 | 1088 / 6 / 1083 | 3975 / 3041 / 934 | 677 / 450 / 227 |
| 1 | 4,096 | 2753 / 1157 / 1596 | 2201 / 490 / 1712 | 1037 / 6 / 1031 | 3964 / 3041 / 923 | 724 / 450 / 273 |
| 1 | 32,768 | 2759 / 1157 / 1602 | 2807 / 948 / 1858 | 1026 / 6 / 1020 | 3976 / 3041 / 935 | 748 / 450 / 298 |
| 16 | 128 | 8524 / 1157 / 7367 | 3625 / 539 / 3086 | 4185 / 88 / 4097 | 22588 / 13244 / 9344 | 808 / 450 / 357 |
| 16 | 4,096 | 8521 / 1157 / 7364 | 8218 / 2700 / 5518 | 3999 / 88 / 3912 | 22199 / 13010 / 9189 | 1071 / 450 / 620 |
| 16 | 32,768 | 8522 / 1157 / 7365 | 17565 / 10040 / 7525 | 3873 / 88 / 3785 | 19606 / 11268 / 8337 | 906 / 450 / 456 |

### Isolate QKV projection errors in the first loop entry

At 1ca14b01af7 the eight-plane router ran in 0.0164 device h. Matched short 436 positions gave 0.006273 mean KL, 0.019026 p95, 98.17% top-1. Synthetic B1 and B16 at 32K took 14.8454 and 62.2799 ms, including 1.15 ms of extra B1 matrix work at peak and the extra reads. The more precise router does not repair inaccurate inputs. Check 32K separately.

All five visits at 0531c68f956 were exact at both projections and all four lengths, 0.0144 device h. Distributed controlled front and MLP times with both changes at 2048 rows were 6.861/1.352 ms and 6.977/1.387 ms at 18 and 23. Separate the overlap and pull gains next. At 17e95aa29d1 prioritizing controller reads saved a median 7.55 µs per visit at B1, 10/10 exact comparisons. Expect 0.18 ms per step over 24 controlled visits, subject to schedule overlap.

Projection test estimate 0.10 h implementation, 0.09 device h. First six QKV visits with eight disjoint K classes cost an additional 6 × 70 × 72 × 2048 × 7 bytes per chip (0.847 ms at peak) for decode if materialized. For a 2048-wide prompt, the diagnostic streams a copy per 32 rows, bounding the added read time from below by 54.2 ms for those visits. Project high and low inputs on the same partition before adding the two accumulators. Evaluate the influence on routing, full short logits and the continuation before optimizing storage.

### Grouped residual exchange at 42d30a1583f

All 52 offset, length and base combinations passed with exact raw history. 224 decoder comparisons had zero maximum error. Measured 0.0126 device h. The four-tile window cuts 573 µs at 2048 dynamic rows vs. 250–400 µs predicted and 540 µs estimated removable from whole-stripe synchronization. At 96 reductions this saves 55 ms per full chunk. A streamed group also eliminates some gaps between worker reads.

| Group | Dynamic 128 µs | Static 512 µs | Static 1024 µs | Dynamic 2048 µs |
|---:|---:|---:|---:|---:|
| Whole | 106.15 | 411.63 | 794.24 | 1575.19 |
| 16 | 105.31 | 402.91 | 642.08 | 1118.99 |
| 8 | 109.43 | 326.22 | 570.02 | 1050.98 |
| 4 | 106.67 | 283.64 | 533.26 | 1001.95 |

The eight-plane router at 1ca14b01af7, 0.031 device h, took 21.853 s at 32K with 0.016225 / 0.051872 / 95.18% on the long continuation. Cold, incremental and resumed suffixes were bit-identical. Drop the split router. QKV diagnostic b6aaf234010 took 0.043 h to commit. All 70 columns reconstructed bitwise in the host unit test for plane counts 2, 4, 8.

### Reduce fabric acknowledgement frequency

The busiest 2048-row link moves 9.437 MB per phase, currently 9.42 GB/s with four-tile groups vs. 50 GB/s nominal. Each packet forces the receiving Ethernet RISC to wait for write acknowledgements before incrementing the destination's counter. Send each group's packets to the same worker on one ordered link. Use one flushed atomic after the last payload to acknowledge the whole group. The stack implements this ordering in fabric/hw/inc/edm_fabric/router/router_local_delivery.hpp and fabric_edm_packet_transmission.hpp. Four tiles remove 1728 waits per link. A 100-cycle effective wait at 1350 MHz would save 128 µs at 2048, or ~12 ms per chunk. Check exact sums with changing data and all convolution, page and decoder checks. Estimate 0.06 h implementation, 0.03 device h.

### Measured wide gaps on the first chunk

At cee31193e94, 0.0348 device h. Duplicate one stage inside the trace on all 48 visits, retaining all other stages. Subtract the median complete-graph replay. Every duplicated-stage logit must match. Prompt measurements at 128/2048 rows took 121.161/1196.179 ms, 1.62/2.75% of useful FPU peak. The sum of stage deltas need not equal the original trace time. The expert floor counts the routed union at each visit. The table gives milliseconds, using the larger of the two floors for the final difference. Fabric transfer is additional.

| Rows | Part | Measured | FPU | DRAM | Gap |
|---:|---|---:|---:|---:|---:|
| 128 | front_qkv | 23.655 | 0.472 | 1.579 | 22.076 |
| 128 | attention | 17.643 | 0.016 | 0.111 | 17.532 |
| 128 | project | 3.872 | 0.143 | 0.369 | 3.503 |
| 128 | attn_tp_conv | 4.995 | 0.000 | 0.206 | 4.789 |
| 128 | mlp_mix | 9.367 | 0.024 | 0.555 | 8.812 |
| 128 | experts | 54.482 | 1.311 | 34.155 | 20.327 |
| 128 | mlp_tp_conv | 4.689 | 0.000 | 0.225 | 4.464 |
| 128 | other | 2.458 | 0.002 | 0.451 | 2.007 |
| 2048 | front_qkv | 273.434 | 7.556 | 8.767 | 264.667 |
| 2048 | attention | 241.479 | 1.738 | 1.724 | 239.741 |
| 2048 | project | 46.754 | 2.288 | 0.922 | 44.466 |
| 2048 | attn_tp_conv | 74.328 | 0.000 | 3.247 | 71.081 |
| 2048 | mlp_mix | 67.856 | 0.381 | 8.020 | 59.836 |
| 2048 | experts | 412.285 | 20.972 | 47.159 | 365.126 |
| 2048 | mlp_tp_conv | 74.619 | 0.000 | 3.542 | 71.077 |
| 2048 | other | 5.424 | 0.002 | 0.469 | 4.955 |

### Pipeline the attention projection with its reduction

At 2048 rows a projection and its corresponding TP sum take 974 + 1549 µs. With the four-tile reduction alone, expect ~1976 µs in two launches. Use the spare 36 workers to produce two output channel tiles each. A 128-row group passes directly to the 72 FP32 reduction workers while projection continues. The two Ethernet workers retain one sender per link in each direction. Each projection worker reads the full 6.29 MB of corrected contexts per chunk, plus 96 KiB of weights. Combined contexts, weights, base and output take at least 523 µs at peak DRAM bandwidth. The two-term FPU work takes ≥291 µs on 36 workers. Removing 37.75 MB of partial output traffic also saves ≥73.7 µs of bandwidth demand. Estimate 1.1–1.5 ms combined, saving 23–42 ms per chunk vs. grouped transport. Estimate 0.35 h development and 0.07 h device tests. Require exact results at all ranks with varying prompt data and metadata.

### Real 32K target reached

17e95aa29d1, 20:33 UTC, 0.030 device h. Priority on the controller weight reads saved 0.1779 ms vs. the 0.18 ms estimate at B1 32768. Median 11.1386 ms, 5.6024 ms minimum, 50.30% DRAM. The five samples in ms were 11.1085, 11.1193, 11.1386, 11.1625 and 11.2773. All shared first rows were identical at B1 and B16. Real prompts 128/4096/32768 took 0.124/2.419/20.810 s (about 1.6/2.8/3.0% useful FPU). A new 2048-token suffix after 32768 took 1.401 s with 5776 expert visits, 44.21 ms FPU minimum and 47.55 ms DRAM minimum. This clears the utilization gate for long evaluations. The long runs still need the reported serving setup and time for diagnosis. The table format matches the real-text comparison above, with µs measured / DRAM / difference in the second table.

| Batch | Prefix | Step ms | DRAM ms | Utilization |
|---:|---:|---:|---:|---:|
| 1 | 128 | 9.9881 | 5.0086 | 50.15% |
| 1 | 4,096 | 10.5553 | 5.1437 | 48.73% |
| 1 | 32,768 | 11.1386 | 5.6024 | 50.30% |
| 16 | 128 | 39.7607 | 15.4772 | 38.93% |
| 16 | 4,096 | 44.0043 | 17.4053 | 39.55% |
| 16 | 32,768 | 50.5133 | 23.0036 | 45.54% |

| Batch | Prefix | Block mixes + gates + QKV | Attention + O | Two TP sums, conv, barriers | Router + experts | Tail + remaining |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 128 | 2617 / 1157 / 1460 | 1697 / 354 / 1342 | 1056 / 6 / 1051 | 3969 / 3041 / 927 | 649 / 450 / 199 |
| 1 | 4,096 | 2620 / 1157 / 1463 | 2207 / 490 / 1717 | 1019 / 6 / 1014 | 3970 / 3041 / 929 | 740 / 450 / 290 |
| 1 | 32,768 | 2620 / 1157 / 1463 | 2820 / 948 / 1872 | 1005 / 6 / 999 | 3962 / 3041 / 920 | 732 / 450 / 282 |
| 16 | 128 | 8523 / 1157 / 7366 | 3592 / 539 / 3053 | 3996 / 88 / 3909 | 22741 / 13244 / 9498 | 909 / 450 / 458 |
| 16 | 4,096 | 8508 / 1157 / 7351 | 8288 / 2700 / 5587 | 4039 / 88 / 3952 | 22317 / 13010 / 9307 | 852 / 450 / 401 |
| 16 | 32,768 | 8513 / 1157 / 7356 | 17424 / 10040 / 7383 | 4085 / 88 / 3997 | 19514 / 11268 / 8246 | 978 / 450 / 528 |

### Terminal row and projection preparation

At b1cc009daea the endpoint test passed at positions 127 and 4095 (0.035 h device). Both logits matched the final full-prefill row bitwise through private page replication, B1 and B16, five independent restores and a final full page rewrite. B1/B16 step times were 9.971/41.926 and 10.466/43.546 ms. No clone cost is included. The follow-up run extends to position 32767. At 353e91d77b3 the fused WO implementation took 0.051 h including commits. All three compute RISCs, both dataflow kernels, reduction reader and transport compiled in isolation. Device measurement pending.

### Full two-term attention control

The paired KV trial corrected only the first 6 or 12 visits. A storage-intensive diagnostic can evaluate the two-term limit on all 48 visits together with FP32 convolution history. Extra bytes per chip at 32K and B1 are 8 × (32768 + 5 × 1023) × 1024 + 48 × 3 × 1024, adding 0.606 ms to the read minimum. At a 9232-page hybrid pool the extra KV allocation would be 9.016 GiB per chip. Use a 33792-token pool for this experiment. Do not assume it fits 1M. Estimate 0.035 h for extending the layout validation, 0.08 device h for short and long scores.

### HTTP reference and local precision checks

At 04fbf8f5b00 the full attention option and all four CPU checks took 0.016 h through the hook. Device tests are serialized with the wide and short precision probes. The 8a98e57bd17 server diagnostic is queued after them with 22 TTI cases and 139 recorded completions. It requires a matched prompt, the same request state and a committed prefix of the precise length to reattach. Budget estimate 0.20 h for launch and TTI plus ~0.38 h for trajectory capture.

### Projection issue rate

B1 at 17e95aa29d1 spends 538 and 202 µs in QKV and WO. At 1350 MHz, 48 visits × (72+24) tiles × 64 cycles is 218 µs on each critical worker, before read overlap and rounding. Measure one Blackhole math micro-op per complete reuse row and a single inner loop per 24 or 8 K tiles instead of separate destination updates. Estimate 0.05 h implementation and 0.035 device h. Removing 25–50 cycles per iteration saves 85–171 µs.

At 0531c68f956, controlled front and MLP for 2048 rows at visit 18 took 8.204 and 1.706 ms without the transport changes and 6.861 and 1.352 ms after both. The activation gathering strategy especially changes the front timings. Test evaluating high and low rows of each projection together. This halves dispatches from 144 to 72 per result tile, preserving the 72 input-channel tiles in order. With 4480 result tiles on 96 workers and 50 dispatch cycles hidden, expect ~124 µs per projection. Also test one final flushed atomic per three 4096-byte packets at each distribution destination. At 14.16 MB across both launches on the busy link that eliminates 2304 waits, ~171 µs at 100 cycles each. Estimate 0.07 h implementation plus 0.04 device h.

### Standalone sums and controlled activation distribution

At 65fc4748e51 (0.0086 device h) coalesced acknowledgements passed 162/162 exact full-tensor comparisons, including seven fresh-input replays per shape. The pinned stack offers two links on all eight directed edges with payloads up to 4352 bytes. The 2048-token FP32 sum without convolution took 499.39/450.43/456.62 µs for groups of 4/8/16. With eight, effective bandwidth per link was 20.95 GB/s, up from 9.13. Saving 583 µs against cb4872ea63f is above the 128 µs conservative estimate. Verify the fused convolution before selecting a group.

At 0531c68f956 a further 120 exact comparisons passed (0.043 device h). At 2048 rows, visit 18 front / MLP in µs was 8204/1706 in the baseline, 7724/1708 with pulls, 6822/1358 with streaming, 6861/1352 with both. Visit 23 front was 8316, 9638, 7054 and 6977 respectively. Keep streaming for controlled visits, given 1.26–1.38 ms front gains vs. 1–1.6 ms expected. Pull measurements change sign with shape. Visits 5 and 47 with three plain projections both benefited from streaming and pulls, reaching 4324 / 4659 µs vs. 5993 / 7160 replicated. One-input plain QKV at visit 0 was faster replicated (1746 vs. 2561 µs).

### QKV diagnostic and new reference samples

At b6aaf234010 (0.021 device h) eight QKV planes reduced changed expert sets in the initial 128×48 visits to 952. Across 553 short positions KL mean 0.011522, p95 0.022326, top-1 96.93%. Matched 436 positions 0.006510 / 0.017620 / 97.71%. B1/B16 32K diagnostic 14.1299/61.6169 ms. Long-context comparison queued.

Add independent FP32 checks from the original served SWE smoke run without replacing any reference. Use the first reply with the complete system and user prompt. Then take the first replies of length ≥512 after 8192 and 32768 input tokens, scoring the first 512 model-written tokens. These are recorded indices 0, 5 and 18, selected by length before scoring. Never count tool output. Estimate 0.05 h setup and 1.35 CPU wall h at five threads, extrapolated from the 32K FP32 reordering diagnostic. Keep input records and generated tensors local.

### Decode handoff

d79d0c75031 built the two projection schedules and activation acknowledgement option in 0.042 h including lock waits. At 306095c5d15 the column relay on the decoder produced 18/18 exact results. Controlled MLP distribution 26.55→11.98 µs, median visit savings 16.29/8.44 µs at controlled/plain visits, with one regression. Take it to the full decoder comparison before adoption.

Two 4096-byte streams deliver a 36-stripe packet bank to adjacent ranks then forward disjoint halves to the diagonal. For B16 that costs 18+9 flushed increments per direction in each phase. Reduce to one per complete stream with the same packet counts acknowledged at the receiver. B1 removes one flush from the two-packet first stage. The standalone wide sum saved 583 µs at 2304 packets per link. At 0.25 µs per packet the upper estimate is 6.3 µs per B16 phase or ~0.61 ms per step. Independently multicast the scratch address and completion words to the exact translated 36-worker groups. Replacing 36 atomic increments by a handful of rectangles may save another 0.5–1.5 µs per phase, 0.05–0.14 ms per step. Require every phase of each changing-input replay to reproduce every rank. Estimate 0.08 h implementation plus 0.02 device h.

### Endpoint, attention and full paired KV

b1cc009daea passed the 32K replication and partial-page checks (0.032 device h). At context 32768, B1 and B16 were 11.1724 and 50.4329 ms, DRAM minima 5.6024 and 23.0036 ms. At 32767 they were 11.2500 and 52.8218 ms, minima 5.6024 and 24.4652 ms. All logit comparisons including the full final page rewrite were bitwise exact. The B16 minima vary with the union of selected experts.

At b98136ade14 the attention agent's fenced shared reads and resident scores passed 8/8 exact comparisons, including 2039 rows from 32765. At 4096+2048 local attention fell from 5.001 to 3.649 ms. At 32768+2048 global attention fell from 87.22 to 18.494 ms (previous fast path 30.82). Initial 4096 rows local/global 7.083/10.753 ms. Include the opt-ins at 4ce944cb2a3 in whole-model testing.

04fbf8f5b00 (0.018 device h) measured 553 short tokens at 0.010517 mean KL, 0.036619 p95 and 97.11% top-1. Matched 436 tokens 0.004853 / 0.018393 / 98.39%. B1/B16 diagnostic 32K 13.7964/71.7847 ms. The long comparison is queued.

353e91d77b3 stopped in the Python shape check after 11 s. The pinned Shape binding accepts integer indices only. Convert it to a tuple before checking the final two dimensions. Estimate 0.01 h to fix and rerun with coalesced completion.

### Row-distribution timeline

A controlled visit 18 front end with 2048 rows costs 6.82 ms. A plan that only overlaps gathering with projection can never save more than the smaller of the two. Add four-rank timestamps to partition the critical worker and identify any stalled transport before building it. Use 1350 ticks/µs and compute elapsed ticks modulo 2³². The last boundary at 1024 rows precedes the second launch. Retain exact agreement checks both before and after instrumentation. Estimate 0.035 h plus 0.018 device h.

### Replicated projection issue rate

For unshared visits the three stripes of weights are stationary throughout all local tasks. Just as in the distributed program, high and low input tiles are 72 tiles apart. Test a 2×1 block with 72 K iterations in increasing order. In 2048 rows each of the 24-worker groups on a four-group grid handles 16 tiles of tokens at an unbranched visit. At up to 3 active output columns a 50 cycle saving per paired update yields up to 128 µs per visit, about 2.6 ms across 20 visits. Estimate 0.025 h setup and 0.02 device h. Check each rank including controlled and MLP paths. Preserve the separately streamed multi-plane diagnostic.

### Combined wide measurement

At 858892ece65 added the exact profiling comparison (0.012 h including hooks after acquiring the commit lock). The 22 API checks at 8a98e57bd17 are in progress, with no serving default changes. Optional prompt schedules now include distributed plain three-input visits at 1024+ tokens, grouped reductions with coalesced acknowledgements, and projection fusion. An independent dynamic trace profile reuses serving's separate final-token head. Keep the non-shared six-visit precision diagnostic, whose expanded QKV strides differ.

Initial 2048-row estimate from stage deltas is 1.196 s minus 48×3.5 ms expert, 24×1.35 ms controller, 4×2 ms plain, 96×0.58 ms TP and at least 40×1.35 ms local attention, giving ~0.88 s before gains in global attention. Measure combined without WO fusion first. The direct WO program, if faster, removes another 48×2048×2304×4 = 906 MB of intermediate reads per chip at this length. Estimate 0.04 h integration and 0.045 device h for stage attribution including warmup.

### HTTP vs FP32 on SWE prompts

Score the actual captured server distributions at replies 0, 5 and 18 against the independent CPU transcripts. Offset the first reply by exactly the number of scored logits from the system and user input. Those positions are tested separately in the adapter. HTTP captures one output vector per model token, including the prefill boundary and excluding any vector after the last generated token. Verify prompt IDs, continuation, absolute positions and model-output mask first. Require a complete TTI and replay run. Estimated 0.04 h setup, 0.006 h to score 1091 positions once artifacts exist.

### Two-stage worker release

B16 at 32K costs 4.085 ms in the two reductions with convolution and synchronization. Move three of the four reads on each of 36 workers per link into the overlap with the final diagonal transfer. The 221184 bytes per port at 50 GB/s would occupy 4.424 µs per phase, across 96 phases about 0.425 ms. B1 scales to ~27 µs before extra release overhead. Compare the extra multicast before and after issuing the diagonal send. Issue reads by local XOR 0, 1, 3, 2 and deposit by absolute rank for bitwise-identical summation. A consumer seeing the second event can proceed through both waits. Do not clear the first. Estimate 0.04 h implementation plus 0.02 device h. Stress both coalesced and per-packet acknowledgement paths.

### How much the FP32 order changes results

At 7f02b770c9f the long CPU control reversing the order of FP32 expert accumulation finished in 3115 s (0.8653 wall h before logit scoring). No expert set or top-1 changed on the complete short control, mean KL 1.63e-12. At 32K, 92 of 461 final-visit expert sets changed. Overall 436-position mean KL 0.005187, p95 0.025304, top-1 97.02%. All other arithmetic, routing and inputs are unchanged in the CPU program.

| Position | Scored | Mean KL | p95 KL | Top-1 |
|---|---:|---:|---:|---:|
| 32767 | 1 | 0.004426 | 0.004426 | 100% |
| 32768–32895 | 128 | 0.013786 | 0.050822 | 90.63% |
| 32896–33023 | 128 | 0.000940 | 0.004140 | 100% |
| 33024–33151 | 127 | 0.002439 | 0.004887 | 100% |
| 33152–33279 | 52 | 0.001202 | 0.004843 | 98.08% |

Twelve of the thirteen changed next tokens occur in the first full bucket. This establishes sensitivity to perturbations on the fixed long transcript. It cannot explain away the remaining deviation from the actual reference. Keep the original scoring, pursue upstream precision and run the independently chosen SWE samples in addition. Setup of the independent HTTP comparison took 0.0139 h through a1837be9f89. Three CPU tests passed, including a deliberate shift of candidate top tokens.

ed3931ed4ec passed the four bound pairs. Dynamic head, unshared precision mapping, and option wiring are queued for the on-device comparison. 73faaf61a39 completed staged receive implementation in 0.015 h through the hook. Issue tests with 12 new inputs for each shape and flag set.

### Balance projection tiles over all workers

At a 1024-row controlled visit each group of 24 workers projects 52 Q/gate columns, 9 K columns and 9 V columns per 32 rows. Four workers each own three active columns in branch zero. The others each receive a different mix. After distribution all 96 workers can read any of the four groups. Partition the 2240 column-major output tiles into 96 intervals, each spanning one or two weight columns. The most loaded worker performs 24 projections, vs up to 32 previously. For 144 HiFi4 tile products at 64 cycles each and 1350 MHz, this can save 54.6 µs per 1024 rows on compute alone. A second version double-buffers inputs, with two 288 KiB activation banks, shortening each launch to 512 rows to cap the row store at 144 KiB. A full 288 KiB gather per projection takes at least 5.9 µs at 50 GB/s local NoC bandwidth. Expect up to 142 µs additional per 1024 rows if hidden. Weigh against extra launch and fabric initialization. Estimate 0.09 h plus 0.05 device h. Require no changes in rank-local values and verify against FP32 inputs.

### HTTP teacher run at 8a98e57bd17

TTI 024254b3abed6b4e428c56d08ef9e5f17a483182 passed **22/22** in 580.34 s. Test counts passed were n 2, max_tokens 2, stop 2, seed reproducibility 1, coherence/verbatim echo 1, non-uniform seeding 1, logprobs 1, determinism parameters 3 and penalties 9. No failures. Worker delta 8,695 host steps of 8,695 total and 3,464 new prompt tokens. The trajectory instrument uses a host logits processor when collecting full distributions. It does not change the device sampler used in the production speed tests or SWE. Reattachment at the prefill boundary worked. The first 67 model outputs all passed the original prompt/ID/length checks. Interim comparison to the independently computed FP32 tensors yielded 67/67 top-1, 0.000216 mean KL and 0.000567 p95 (25 outputs at 896–1023, 42 at 1024–1151). Recheck these and both longer samples against the completed trajectory.

Implementation at 58a49a49c88 took 0.035 h through the hook. In a separate host build the actual scheduler header mapped all 73,920 assignments once over 64 grids. Hardware A/B jobs are queued. No service changes.

The 100 SWE recipe tags are checked in order. Pull missing images singly, logging each new image. Existing tags remain untouched. Starting available disk 959.5 GiB. At 15–60 s per image, preparation estimate 0.42–1.67 h, stop before using the remaining working space for trajectories and trial containers.

### Timing both in-layer TP exchanges

The B1 32K clock at 17e95aa29d1 indicates 0.560 ms for attention reduction after publishing and 0.402 ms for the expert sum including publication. At B16 these cost 1.614 and 2.295 ms. Capture per-worker clocks for the source, release from peers, on-chip gather, concurrent history/parameter reads, combination, and writeback. This bounds the gain from overlapping any given transfer and records how much of the history cost is actually exposed. Require valid monotone marks on both timelines at all 48 visits. A phase can finish receiving before its local writer observes the final atomic completion, in which case durations relative to that observation can be slightly negative. Estimate 0.045 h setup and 0.04 device h.

### Projection delivery and read sharing

Corrected the 58a49a49c88 projection balancing estimate from 218 to 54.6 µs per 1024 rows. The throughput denominator is 64 cycles per HiFi4 tile product. No measured time or scripted FPU floor changed. The in-layer clocks at 2c8aaec2bcf took 0.026 h including hooks. A full-model timing comparison is queued.

For WO over 2048 rows in the direct-to-reducer program, each of 36 producers originally reads the same 6.29 MB from DRAM. Three groups of 12 reduce aggregate reads by 207.6 MB, corresponding to 405.5 µs at peak. Each producer shares 16 of 192 contiguous tiles in every 128-row wave with 11 peers. Transmitting the 5.77 MB on chip at 50 GB/s takes at least 115 µs. Require all peers to reserve a bank before sending into it, with a second event after all writes are visible. Independently test a 4-row matrix block with 24 K iterations and the same product order. 6144 tile products per producer now use 64 API calls instead of 6144. The floor is 291 µs on 36 cores. At 20 cycles removed per product the issue bound is 90 µs. Compare against the separate projection with the same coalescing and group size. Estimate 0.065 h implementation and 0.05 device h.

### Hidden-state propagation at fixed prefix and attention history

At a9cbdee90ef the three WO compute RISCs and both dataflow kernels compiled offline. Independently built the balanced and measured distribution writers. Implementation through hook ~0.035 h. No serving changes. The 8a98e57bd17 replay has covered the first 22 turns and 14,268 model tokens.

For six precision variants the earliest short error in the eight-expert set occurred between visits 0 and 2. Median residual relative error at visit 5 ranged from 0.00033 to 0.00049, rising to 0.00186–0.00746 at visit 11. To distinguish propagated errors from the final projection, replace the output of each visit below a cutoff with the CPU golden state. Use the unchanged earlier device history, and measure the exact same short positions plus the same long extension. Require the complete unmodified 32K continuation to agree with single-token decode and both unmodified runs to reproduce logits and routes. Verify each injected state on all chips. Compare propagation after the first six visits individually, then at each group boundary. Do not treat injected results as model scores. Estimate 0.045 h implementation plus 0.07 device h.

### Complete prefill stage accounting

6e137bead04 passed the 48-visit and mask checks on both CPU fixtures, with 608 and 480 padded rows. Implementation including hook correction took 0.035 h. Waiting for the serialized board window.

A clock on worker (0,0) of each chip can measure 336 stage boundaries in a second dynamic trace per 2048 rows. Use independent timestamps modulo 2³², requiring every individual interval to be under three seconds. A first pair of adjacent marks measures marker cost. Report raw observed stage sums with their instrumentation overhead, separate from uninstrumented elapsed time. Measure all 512 chunks rather than extrapolating the increasing global attention cost. Reuse the same physical tables and workspace, require a page-aligned prompt, identical last logits and agreement across all four copies of the expert IDs. Compare with the stage-specific FPU and useful read floors, including the unique expert union from each visit. Estimates 0.06 h implementation and 0.04 device h first check. At 1M the extra replay adds about 0.4–0.6 device h. The clock is an observation between programs, only in this diagnostic.

The cumulative accounting script, tools/chunk_report.py, sums observed subintervals and compares total plain elapsed time and FPU work with the independent prompt points. It counts one logically required final head projection in the full FPU floor and every physical projection in the chunk DRAM estimate. Marker, embedding and head timing are visible separately from the plain measurement. The host checks covered four complete synthetic lengths through 1,048,576, three suffixes, 32-bit wrap, chip-local epochs, corrupt signatures and five missing-record cases. The isolated marker kernel compiled for BRISC. Initial profiling implementation took ~0.047 h through formatting and hook waits. Aggregation estimate 0.035 h, including synthetic controls.

### Router sensitivity at the decision boundary

Measure how large an input perturbation would be needed to explain changes in the selected expert set. For each FP32 row differentiate the score difference between the eighth and ninth choices, including the learned offsets in selection. Divide the observed margin by the gradient L2 norm and input RMS. This is the relative scale of independent equal-variance input errors giving a one-standard-deviation logit displacement under a linear approximation. It is a diagnostic of narrow margins. It neither models the distribution of the device errors nor sets an accuracy allowance. Require exact agreement with the saved FP32 sets and each existing disagreement mask. Estimate 0.03 h implementation plus 0.006 CPU h for the two fixtures.

### FP32 margins and independent baseline

At 66108add5a6 (0.016 h through hooks), 34/27,792 short and 32/22,128 long token-visits had a first-order scale below 0.0002. Median scales were 0.09295 and 0.09356. The first six visits had 4/3474 and 6/2766 respectively. At short row 39 visit 2 the difference between the two boundary scores was 0.00000312, corresponding to scale 0.00004656. The earlier changes to all-paired KV and eight-way QKV both changed this expert set, as did the earlier two-term graph. In the 32a3c87bc37 short control, the median scale at a position's first expert-set change was 0.00798. The first change at row 40 came two visits after that at row 39, at scale 0.00347. History can amplify a local selection difference.

Queued 76c122ccd66 with unchanged production flags for a hybrid adapter check through 131072 and the first two SWE samples, including cold and resumed logits. Budget 0.16 device h. The aggregate floor parser took 0.013 h after acquiring the commit lock and passed the seven full and suffix cases plus missing-record controls.

### Symmetric exchange of projection inputs

Each rank currently sends one quarter of the prompt work across one edge and a pair of quarters across the other. Send both local copies concurrently and let each stream forward half of the opposite neighbor's copy. On a 48-stripe port the first 24 stripes count the direct-only path on edge 1, the others count it on edge 0. Thus the direct counter gates safe forwarding while the other counter reaches twice the total. Reuse the existing payload slots. Pair consecutive stripes per NoC read barrier and per six-header flush. For 2048 rows and three projections, per-port traffic on the busiest direction falls from 14.16 MB to 10.62 MB per 1024-row launch. The ideal savings at 50 GB/s are 142 µs per visit plus up to 25% of the issue time on the busier RISC. Enable publication also for a single slot at 128 rows. Estimate 0.055 h implementation plus 0.025 device h per A/B. Check exact changing states, 1152 lane/rank/length assignments and builds for all three affected RISCs.

### Sharing stationary QKV weights

At 128 rows the replicated front end reads 96 × 216 BF16 tiles (42.47 MB including padding) per rank per visit. The 82.94 µs bandwidth floor falls to 20.74 µs if four workers each read one quarter of the same columns and directly write three copies. That costs 331,776 bytes sent per worker (at least 6.64 µs at 50 GB/s). Across 20 visits the ideal read saving is 1.24 ms. Independently test starting the controller before projection weight loads, with input generation overlapping the reads. Expect roughly 20 µs per visit available for overlap. In the row-partitioned program all four recipients must first retire their overlapping inputs. Distinct ready and completion semaphores protect those banks. Both reader builds passed. Estimate 0.05 h plus 0.03 device h.

Interim 8a98e57bd17 SWE teacher-forced HTTP check against aebe212c809 CPU generation (1063 s for the second sample). On 512 model-written positions after 10,371 prompt tokens KL mean/p95 0.001117/0.006091 and 509/512 top-1 matches. Aligned 128-position buckets starting at 10,368 have counts 126, 128, 128, 128, 2, mean KL 0.00277/0.00096/0.00065/0.00013/0.00013, p95 0.01159/0.00539/0.00171/0.00056/0.00020, top-1 misses 2/1/0/0/0. Await full manifest validation.

### When errors in the prefix reach decode

The first hidden-state replacement experiment is queued. Also measure errors which enter through attention to older positions, keeping every suffix score and rolling convolution path intact. After the original local/global comparisons, substitute all visible historical KV at visits [0,6), [0,12), ... through [0,48) and separately from the last six back through all 48. In each sweep the full replacement must reproduce the prior all-corrected logits. A separate sweep varies temporal extent from the last 128 to 16,384 tokens. Each reset must reproduce all original TT logits exactly. Estimate 0.035 h development and 0.08 device h. These comparisons are diagnostic only. The model must still run independently. 291e6041a6e took 0.073 h through hooks, including snapshot recovery.

### Independent requests in one prefill

TT plugin submit_prefill forwards whole token batches, prompt lengths, start positions and page tables. Our current generator iterates those rows. Sixteen independent 128-token prompts use the equivalent of 16 × 54.48 ms for experts at cee31193e94. Combining their rows into the existing 2048-token shape would take 412.29 ms for experts on the previous schedule or ~242 ms at 5.05 ms per visit on the new team. The prior expert DRAM floors differ by ~499 ms. A larger trace can also improve short-request attention occupancy and read only one set of QKV and WO parameters. Aim to save 0.55–0.95 s against 2.028 s B16 TTFT. Estimate 0.19 h implementation and 0.09 device h. Keep the option out of production until it matches independent requests, including continuation logits after page boundaries and staggered starts. Only group requests starting at zero with disjoint page assignments. Preserve arbitrary reused prefixes on the existing absolute-position path.

An opt-in dynamic control field uses a 16-bit request-start mask and a byte of padding per page. Current kernels receive only cold prompts of at most 2048 rows in this mode. Reset both short convolution rings and attention's three raw lags on these boundaries. Subtract the request base when counting reduction stripes, and keep physical addresses in the combined table. Skip writes to the padded suffix of each physical page. The diagnostic compares every live cache word at all visits on all ranks, every last-row logit and three decode steps against serial prefill on independent shuffled pages. The 512 independent single-page layouts and the mixed 16-page case passed host checks. The reader, writer, attention and convolution PACK builds passed. No change to serving selection.

Plan a cold serving check at 2, 4 and 8 users on 4K prompts to budget concurrent evaluation (0.03 h harness, ~0.05 device h). Also measure the context boundary separately. With 128 outputs, 1,048,448 input tokens are the largest request at context 1,048,576. The initial 9232-block pool on 8a98e57bd17 cannot serve 16 such requests. Sixteen independent 65,408-token prompts plus 128 outputs need 8192 global pages, 5 × 16 × 9 active local pages and space for chunk allocation and the null block. Only attempt this point with sufficient headroom for a full 2048-row chunk and the hybrid allocator.

601ca0035c2 (0.085 h to commit with one formatter correction) queues the integrated packed cache and logits checks. db6db974623 (0.031 h through hooks) queues the historical extent test, with three CPU tests passed. For the cold HTTP suite add an independent engine-histogram measurement and preemption counts. Require exactly one time-to-first-token observation and 127 inter-token observations per completion, while continuing to measure streamed response times. Isolate cold prompts using distinct cache salts and still require zero cached tokens. The histogram unit test rejects extra TTFT or inter-token observations. The archived SWE run has matching 139 and 58,013 counts.

### Deadline and image preparation for SWE-100

From 21:00:32 through 21:30:36 UTC the serial image preflight took 0.501 h. All 100 distinct specified base tags are available, one already present and 99 pulled. Free space on the Docker volume went from 959.51 to 804.62 GiB. This step only fetched the containers and ran no tasks. Do not remove pre-existing images.

At 0dc28d9332a (0.037 h through hooks) the intermediate timing client and exact counter checks are ready. Estimate 0.03 h to model concurrency. On the initial server, the two SWE trials spent about 227 s each outside the measured engine times, including setup and verification. Use the observed mean 77.23 decode tokens/s and 659 fresh prompt tokens/s, scaling decode with measured batch throughput and prefill with measured 4K TTFT. Assume prefill times add across users and charge all time outside the engine to each deadline. New tokens per task are 30K/13K prefill/decode in the recipe, compared with 85,245/29,076 for the short pair. The simultaneous 90th percentile input estimates are stress scenarios, not empirical 90th percentile wall times.

| Active | Recipe hours | Short mean hours | Mean trial s | 33K output, 4M summed input s | 46K output, 5.6M summed input s |
|---:|---:|---:|---:|---:|---:|
| 1 | 12.26 | 20.38 | 734 | 815 | 1047 |
| 16 | 2.99 | 6.97 | 4017 | 4733 | 6524 |

B16 here scales only by 128-token rates and is at risk of exceeding the 3000 s agent limit even for a trial like the short pair. Choose the highest measured bucket with sufficient margin on the candidate stack, leaving a full re-run in the budget. Use `tools/eval_budget.py` with the original and candidate served logs to recompute.

### Device accounting

Estimate 0.025 h for a reproducible schedule and command-duration ledger. Indexed all 248 jobs before the full HTTP replay, 4.7162 device h, with 187 normal zero exits, 55 nonzero exits and 6 signal exits. Include every failed or incomplete attempt. The other elapsed time includes board resets, preparation and CPU-only work. The per-item cost table includes queue time.

### Completed SWE teacher-forced HTTP control

8a98e57bd17 exited normally at 21:36:01 after 0.8006 h including setup, the full 22-case API suite and shutdown. All 139 replies matched the original token sequences and lengths under teacher forcing. A second scan verified the 58,152 causal positions individually against their inputs. All logits were finite. Of 6,482,810 prompt tokens, 6,312,320 came from cache and 170,490 were processed, exactly matching the earlier SWE run. The test-only full-logit recorder forced host sampling for **58,013/58,013** decode steps. The 139 first tokens are prefill. On 51,890 positions the greedy token agreed with the recorded stochastic draw. This is distinct from the FP32 comparison. The accepted HTTP matrices are retained locally for the next candidate.

d57a57593b2 reached commit after an end-of-file correction and 0.054 h of implementation and validation. The job ledger at 21783316837 took 0.025 h through hooks.

### Partial-page stress

Review of 601ca0035c2 exposed a read hazard. The packed writer correctly skips padded KV, but the reader cleared invalid rows only beyond the combined input. A stale NaN in one of those rows could contaminate a product even with zero attention probability. Clear invalid rows in the local attention staging buffers for each page (b348f5bdaa1). Test this with every KV, raw and convolution ring prefilled with NaNs as well as testing the original fixtures. Check invalid rows and ring slots retain their NaN bit patterns in storage. Estimate 0.025 h implementation and 0.05 device h. This option remains disabled in the serving generator.

### QKV splitting on long histories

b6aaf234010 (0.0359 device h) completed the 32K prefill in 21.929 s. Teacher-forced, cold and resumed suffix checks passed exactly. At 436 long positions the eight-plane first-six projection had KL mean 0.018512, p95 0.063784 and 94.72% top-1, a 2.99-point loss against its matched short test. At the first full long bucket, mean 0.044835, p95 0.128803 and 87.50% top-1. Compared with the 20.837 s cee31193e94 baseline, slower by 1.09 s (vs ≥0.867 s expected extra reads), with worse KL and lower top-1. Drop the extra planes. Improving the matrix products in isolation did not clear the long-context defect.

### Coalesced acknowledgements in the fused reduction

65fc4748e51 passed all 39 convolution cases and three metadata replays, with 168 bitwise-equal comparisons to the decoder on four ranks. 0.0094 device h. Dynamic 128/2048 µs at 4/8/16 tiles per group were 76.36/812.45, 75.49/810.93 and 75.25/914.60. Static 512/1024/2048 at group 4 took 212.56/384.89/747.80 µs vs 235.16/458.24/814.62 at group 8. Prefer four when mixing projection and reduction. Group 4 saved 189.5 µs in the original dynamic 2048 trace vs 42d30a1583f, less than the 534 µs reduction in standalone sum time.

At group 8 the 2048-row reduction alone took 450.43 µs, 360.5 µs less than with convolution. A worker currently copies both partials to DST, adds, packs back to CB17 then reads for convolution. Read both immutable partials directly in the vector loop and add in rank order. This removes 64 SFPU tile adds, 128 tile copies and 64 pack rounds per stripe. Additional vector work is 65,536 adds, at least 12.1 µs at four lanes per cycle. Aim for 50–120 µs saved per call, ~5–12 ms per 2048 rows. Estimate 0.055 h implementation plus 0.02 device h. Keep first-stage publication unchanged.

52b308ed35a (0.022 h including test design and hook) adds the nonfinite guard test. The extra vector-sum comparison uses the original SFPU path as an independent device control on every output element and rank, including updated dynamic metadata, and retains all CPU, decoder and history tests.

### Projection K grouping and stream reduction

At d79d0c75031 the full decoder probe took 0.0227 device h. B1 repeated-page baseline vs K grouping at 128, 4096 and 32768 cached tokens took 10.0177→10.0076, 10.5271→10.5327, 11.1336→11.1192 ms. All B1 logits matched exactly. 50.32→50.38% on this repeated-page diagnostic. The apparent B16 improvement from 54.4953 to 54.1245 ms at 32768 is **invalid**. All 3,200,928 logits differed at the first comparison, maximum absolute difference 7.279, and the measured expert union changed. Reject this option across batches and retain the original check. Isolate the change at five individual visits on the same revision. Estimate 0.025 device h.

The separate distributed prefill at d79d0c75031 took 0.0154 device h and passed 40/40 full-tensor comparisons. With streaming, grouped acknowledgements and two simultaneous rows in the projection, 2048-token visit 18 and 23 front costs were 6730/6864 µs, MLP 1195/1194 µs. The streaming-only baseline at 0531c68f956 took 6822/7054 µs for front and 1358 µs for the visit 18 MLP. A 128-row controlled MLP takes 352 µs distributed vs 270 µs replicated. Keep the small MLP replicated. 4abcee60f26e took 0.026 h through hooks to assemble the vector-sum trial.

### Short-context control for the scheduled precision path

At 17e95aa29d1, 0.0195 device h with unscheduled kernels. Corrected relative queries, controller, QKV inputs, WO, gates, MoE inputs, activations, rational SiTU and normalization. Over all 553 scored tokens mean KL 0.011380, p95 0.022316, top-1 97.65%. At the matched 436 continuation positions KL 0.005972/0.012852 and 98.62%. With these arithmetic choices cee31193e94 had long KL 0.012456/0.055976 and 95.64%, a 2.98-point loss. Long KL and agreement both still need work. The unscheduled 32K repeated-page step took 13.002 ms B1 (43.09%) and 60.562 ms B16.

At c85d5ca9d4f (0.0026 device h) both phases matched exactly for one row before the timing utility rejected my choice of 100 repetitions. It requires a positive multiple of eight. The other queued command with the same argument was retired before taking the lock. Run both comparisons together at 73faaf61a39 with 128 repetitions and the original 12 stress inputs. Allow 0.03 additional device h.

### Local partials on TP workers

Currently each of 36 workers sharing a transport core rereads its own output through that core after both network hops. Retain the local tile in the corresponding rank slot in CB4. This removes 36 × 2048 B per transport core at 16 rows and 36 × 128 B at one row, 1.71 and 0.107 µs respectively at 32 B/cycle, or 164/10 µs across the step. At one row it also removes 72 small read packets per transport port. A full-tile local write takes ≥0.095 µs. Test copying only occupied faces. Estimate 0.034 h implementation and 0.02 device h, with fresh randomized values per phase and validation at all active batch sizes.

### Full paired KV results

04fbf8f5b00 (0.0332 board h) keeps two-term keys and values plus fp32 convolution history across all visits. Teacher, cold and resumed outputs agree exactly. At 32K the 436 scored rows give KL mean .021612, p95 .070253, top-1 95.18%, with .052399/.196701/88.28% on the first 128. Matched short .004853/.018393/98.39%. Prefill 128/4096/32768 takes .12596/2.54425/24.12028 s (2.55% at 32K), up from 20.837 s at 32K. Reject for cost and long-context accuracy.

### Row distribution and K grouping

At 858892ece65 (0.0139 board h), first-half 2048 attention critical workers at visits 18/23 spent 1265/1343 µs on controller work, 248/141 on exchange, 1670/1757 on gathering and only 224/218 on projection. At visits 5/47 gathering stayed at 1710/1708 µs while controller work fell to 395/611. Thus ~81 ms per 2048 is in repeated activation transfer even before the MLP side. Multiple read issuers, pipelining and balancing traffic across all projection workers have more leverage than grouping the final matmul loop.

At f27dc2edda2 (0.0115 board h) the separate replicated front's K grouping passed exact comparison. At 2048, the two times were 12246/12253 and 12583/12570 µs for visits 18 and 23. Even visit 47 was 7178/7117 µs. No material gain. Keep off.

At aab428c3280 the first fused projection passed its initial equality check. Both timing loops then needed a repeat count divisible by eight, as for the earlier TP probe. 0.0037 board h. Retired my still-queued a9cbdee90ef block variant before it reached the same guard. Use 16 in both places and retain the checks, 0.016 h estimate including edits.

### Combined prompt stage trace

At ed3931ed4ec (0.0363 board h), 128 and 2048 traced medians fell to 116.384/829.752 ms (1.69/3.97% useful FPU). 2048 saved 366.43 ms vs 1196.18. Incremental duration by duplicating stages in a trace, in ms at 128/2048, was 25.360/232.528 for QKV and front, 16.231/174.287 for attention, 4.082/45.690 WO, 3.892/36.553 attention TP and convolution, 9.597/51.744 MLP mixing, 54.723/236.158 experts and 3.665/37.896 final TP and convolution. The sum is 117.55/814.856, leaving −1.166/14.896 ms for trace variation and other work. 128 text rows here gave .035908/.063628/92.97% KL mean, p95 and top-1. Do not treat it as the matched accuracy set.

### Dual-network activation pull

A critical worker at 2048 sees up to 32 active 288 KiB gathers in two 1024-row controlled launches. A 32 B/cycle link at 1350 MHz has a 218 µs lower bound before contention, versus up to 3.4 ms measured in the distribution phase. Split at 12 sources per network with two CB handoffs for exclusive leases. Ideal ceiling on savings from splitting a 3.4 ms transfer is 1.7 ms/visit, expect ~0.5 ms on 28 visits. Estimate .05 h implementation, .025 h validation.

At 58a49a49c88, 0.0142 and 0.0154 h of device time. Global ownership of projection columns passed all 30 exact comparisons each, including 128/512/2048. Controlled visits 18/23 at 2048 took 10550/9235 µs for a single buffer and 10057/10422 µs for double buffering. Visit 0 plain was 6226 and 6562 µs versus 1753 replicated. Both increase activation traffic by independently fetching an input per output. Reject. Split-network code and native check took 0.028 h elapsed including commit-lock waits.

### Cold prompt grouping

Interpolate 116.38 ms for 128 and 829.75 ms for 2048 as ~69 ms per independent trace + .372 ms per padded row. Avoiding a launch pays for up to 185 padded rows per request eliminated. For 16 × 128 the prediction is 1.862→0.830 s before the last projection and vLLM overhead. Use contiguous disjoint requests only, with separate rows for every resumed prompt, and dynamic programming over the available captured widths. Preserve page-conflict ordering. Estimate .04 h and .04 h validation. The generator has no call to this until checks against independent prompts on every rank pass.

Four CPU test groups passed (0.034 h to edits and tests with lock wait), covering collisions, resumed rows, padding, three available width combinations, token indices and both page table layouts. Add one 16-row shuffled-page run containing a 128-token resumption in the middle. Do not enable serving until live validation.

### TP phase breakdown

At 2c8aaec2bcf, 0.023 board h, repeated pages, separate critical-worker intervals inside both reductions. In order, measured publication, peer wait, local gather, unhidden convolution inputs, combine and write. For B1 32K baseline the two phases summed to .0581/.6455/.1707/0/.0520/.0390 ms. For B16 32K they cost .1021/2.5936/.5355/.0257/.6092/.1483 ms. The peer term also includes arrival skew from work on other ranks. With grouped ACK and fanout B16 reduced peer waits to 2.3005 ms, while unhidden convolution reads rose to .1470 ms. Total B16 step at 32K fell 54.494→54.240 ms (25.4841 floor), at 128 fell 40.638→40.298. B1 32K was flat at 11.135→11.1331 ms (5.6024 floor) and 128 was 10.019→10.020. All logits matched for both shapes at both positions. Use the B16 candidate for a real prompt trial, leave the B1 selection open for the handoff tests.

### Hidden state substitution through each visit

At 6e137bead04 (0.0626 board h), restored control was bit-exact before and after both tests. Replacing the first 6/12/18/24/30/36/42/48 outputs on the suffix using the FP32 reference left 4360/3599/2951/2245/1432/815/293/0 altered route sets among later visits at 32K. Keeping the original history, the independently induced route errors when given exact earlier layer outputs were 6, 12, 22, 85, 65, 153, 143, 130 per six visits (616/22128) vs 7, 1, 4, 4, 9, 5, 13, 3 (46/27792) on short input. The relative difference grows sharply starting with the second pass.

| FP32 through N visits | Short mean / p95 KL / top-1 % (553) | 32K (436) | First 128 after 32K |
|---:|---:|---:|---:|
| 0 | .011380 / .022316 / 97.65 | .012456 / .055976 / 95.64 | .025377 / .098938 / 91.41 |
| 6 | .005712 / .018029 / 97.29 | .021703 / .060934 / 96.56 | .040544 / .123207 / 92.19 |
| 12 | .001661 / .007044 / 99.10 | .009147 / .041645 / 96.56 | .020724 / .074011 / 92.19 |
| 18 | .001171 / .004141 / 99.46 | .012893 / .043863 / 97.02 | .034119 / .084581 / 93.75 |
| 24 | .000719 / .003199 / 99.46 | .012617 / .031252 / 95.87 | .034605 / .105798 / 91.41 |
| 30 | .000397 / .000673 / 99.82 | .010989 / .033152 / 96.56 | .032282 / .070101 / 92.19 |
| 36 | .000255 / .000288 / 100 | .004744 / .020478 / 96.10 | .013157 / .047995 / 89.84 |
| 42 | .000035 / .000011 / 100 | .003294 / .011428 / 97.71 | .010367 / .031643 / 92.97 |
| 48 | .000001 / .000008 / 100 | .000022 / .000006 / 100 | .000002 / .000009 / 100 |

Even perfect output states through the penultimate six-visit group leave a large first-bucket gap in the long case. The last-token projection alone agrees to 100% on both tests. Historical states consumed by later layers merit investigation. The separate test on page ranges will distinguish local and older states.

### Hiding controller and router loads

The MLP controller consumes 576 tiles on the first 24 cores of each controlled layer. At 512 GB/s the cost across 24 visits is at least 55.3 µs at B1, 165.9 µs if three row groups read them. Start the reads after the first O block retires the aliased key buffer and before peer delivery. Potential overlap is bounded by 0.45 ms in the first TP reduction for B1 (all 48 visits). For 4 router owners 72 tiles at a 32 B/cycle endpoint need at least 3.41 µs per owner. Reading these 48 projections before the MLP input release has ~164 µs of ideal payload time to hide. Expect 0.10–0.20 ms combined. Estimate .06 h for both, .05 device h to compare and verify.

### In-place stage records

The validation trace at aff50acd3c5 stopped at marker zero during warmup, 0.0194 board h. generic_op_device_operation.cpp:143 requires at least one input and one output tensor. Register the timestamp tensor as an in-place update preserving all earlier records. Retain per-rank monotonicity and signature checks and bitwise last-logit equality. Estimate 0.014 h for the fix and 0.03 h device validation.

f5c32f61989 took 0.012 h to the marker correction. The launcher reset after the generic-op fatal and waited 60 seconds. For the two preload experiments (0.024 h to dual native builds), the final WO block fits only after the first eight WO pages have been consumed, proving all attention key storage reusable. CB15 holds 48 tiles, enough for one full controller read, and all 72 router tiles fit CB48 once QKV retires. Require single-plane routing. Both builds compiled with unchanged launch and arithmetic checks.

At 28fe2e04665 (0.0120 board h), square neighbor routing, paired forwarding and grouped arrival counters passed 30 comparisons. 2048 attention-side mixing at visits 18/23/0/5/47 took 6707/6850/1879/4917/5381 µs, MLP 1154/1148/478/475/669. The 128 controlled front took 531 µs versus 912 replicated, the 128 MLP took 315 against 269 replicated. Preserve a row-dependent selection. caad3ffe173 includes both opt-in controller and router load schedules.

### Earlier forwarding in the decode exchange

At B16 the transport sends two directions in parallel, 73,728 B each. Each direction needs just the other direction's first or second 36,864 bytes to forward. Make the forwarded half arrive first on each edge. Use a dedicated counter for the two priority halves, another for the two ordinary halves and both diagonal copies. The bytes per direction stay at 110,592. Ideal opportunity at 50 GB/s is 0.737 µs of payload time hidden per phase or 70.8 µs for 96 phases, with a larger opportunity at measured rates. At B1 splitting still takes two packets and the floor saving is 4.4 µs total. Estimate .05 h to implement, .02 device h to compare and stress.

The priority-halves implementation and both native builds took 0.018 h including waiting on the commit lock. Add 12 changing-input checks and 128 timing replays per variant, for all supported widths and both phases. Disallow the separate early worker release because the first counter now covers only half of each edge.

### Available evaluation set

All 100 SWE packages and the nine-task Terminal-Bench subset have locally available task descriptions. Review of the four SWE security-related matches found URL field validation, middleware async return type handling, invalidation on an account email change and file upload permission defaults, all ordinary software maintenance. The full Terminal-Bench list includes security tasks outside the permitted scope. Use the named nine-task subset, per the run spec's subset-first policy, and never present its score as a full-suite result.

### 131,072-token adapter checkpoint

76c122ccd66 on the first serving selection. Prefill through the TT adapter took 167.899 s for 131072 inputs. Scoring a single boundary distribution plus the continuation with tool replies masked leaves 436 logits and exact correspondence with the short and 32768-token suffixes. Times include repeated CPU-to-device history table preparation. The measured global FP32 visit in the independent 512K reference took ~8836 s, projected ~24–26 h total.

| Position | n | Mean KL | p95 KL | Top-1 |
|---|---:|---:|---:|---:|
| 131071 | 1 | .017831 | .017831 | 100% |
| 131072–131199 | 128 | .029543 | .161804 | 93.75% |
| 131200–131327 | 128 | .004485 | .015369 | 98.44% |
| 131328–131455 | 127 | .010158 | .040015 | 96.85% |
| 131456–131583 | 52 | .004449 | .018622 | 98.08% |
| All | 436 | .013520 | .062057 | 96.56% |

Margin analysis estimate .015 h, actual .010 h. On the matched positions, disagreements at short, 32768 and 131072 were 11/17/15. Of these 9/14/13 occurred when the first two FP32 logits were within .25. No disagreement at any of these lengths had a margin ≥1. The first complete bucket is still outside the KL and agreement targets. Keep all disagreements, with the original mask and bounds. The two long-context p95s are similar to one another (.06314 and .06206), well above short (.01852).

Offline planning for SWE-100 took .009 h. The resolved recipe contains all 100 task IDs at temperature 1, top_p 1, top_k 0, min_p 0, high reasoning, response cap 8192. Use four simultaneous tasks as the baseline estimate until candidate sweep measurements are available.

### Trace counts on agent requests

Estimate .02 h. At most six short launches follow a sequence of full 2048-row chunks today. They each cost about 69 ms of fixed overhead at negligible past length. Bound the potential gain by counting launches on the 139 real requests using only fresh length after cache hits, with unchanged ≤31 row padding and a fixed 2048-token scheduler budget.

Using only the 170490 uncached tokens in 139 replies gives 419 launches with the current seven widths. All five extra widths (96,192,384,768,1536) together yield 314, an estimated 7.25 s off 1465 s. The best single addition is 384 with 42 fewer launches (2.90 s). Even every multiple of 32, 64 traces, yields 168 calls worth 17.3 s of fixed overhead. Skip for now in favor of the larger projection and attention gaps. Analysis .01 h.

At 76c122ccd66 (0.1415 device h) the 131K teacher, cold and resumed last logits agreed bitwise. The same checks passed on the two SWE prompts. A newly measured **defect** within the first SWE prompt needs isolation. Scoring 1066 system/user/model positions gave mean KL .377669, p95 1.992150 and 85.65% top-1. At 768–895, .897557 / 5.974349 / 81.25%. At 1024–1065, .000034 / .000115 / 100%. The 512 model tokens after the 10371-token prompt scored .001117 / .006091 / 99.41%. The first HTTP reply's generated-only result also looks good, but excludes the initial prompt. Keep all system and user rows in the main comparison.

Compare independent CPU FP32 expert sum orders, initial and corrected TT arithmetic and per-layer golden state and expert sets. Estimate .13 h for CPU generation and diagnostics, .04 device h for a matched probe. The sharp recovery at the assistant boundary means final-token or response-only checks could mask large internal drift.

The first SWE request has 153 top-1 disagreements over positions 0–998 and none in positions 999–1065. In the worst bucket the largest margin on a disagreement reached 9.14, with relative logit L2 .183. Unlike the short reasoning control these differences extend well beyond near ties. Run tests.agent_drift with the entire 1066-token transcript and check all 213 million logits against the independent TT adapter replay. The fp32 run saves per-visit expert sets and hidden states, reproduces logits with no tolerances and then reverses only the order of the expert sum. The corrected-visit trial restores the original TT cache and routes after the interventions.

At 291e6041a6e (0.0156 board h) sharing, early loads and both together gave identical activations. Respectively 1695/1627/1646 vs 1748 µs on 2048 rows in visit 0, 5871/5948/5852 vs 5996 on visit 5, 12069/12190/12053 vs 12373 on visit 18, 12551/12529/12483 vs 12576 on 23, 7251/7091/7143 vs 7118 on 47. Hiding the load helps the replicated single-input front. Keep the distributed route for controlled visits.

### Overlap QKV consumer projections with normalized input generation

A 2048-row controlled visit currently costs ~6.7 ms. Four groups of 24 gate workers generate normalized rows on selected ranks, exchange them and then use the same workers for the projection. Allocate one 24-worker group to each of Q, K and V, and 26/5/5 independent consumers with two columns each. Two transport cores leave 110 workers total. Each controller group now generates 16 local rows of tiles vs 12, implying ~3.5 ms for controller work at the measured per-group rate. A consumer reads 18.87 MB of stripes for 64 row tiles. A 32-byte/cycle endpoint floor is 437 µs at 1350 MHz, and 64 × 288 matmul tiles cost 874 µs at 64 cycles/tile. The consumer only needs 5.4 GB/s per worker to finish in 3.5 ms before drain. With 0.6–1.3 ms of fill/drain the estimate is 4.1–4.8 ms per visit, saving 46–62 ms on controlled visits per chunk. Target .35 h design, implementation and dry checks and .06 h device checks.

Pipeline by absolute 32-row groups. Producers publish a local slot and wait only for remote slots at least two iterations behind. Final release covers all earlier direct and forwarded packets. Each release depends on all 24 members of its source group. A consumer reads through two alternating 288 KiB input banks while projecting and writing the preceding pair. Keep all changes behind INK_ROW_TEAM until per-element and stage checks pass.

Offline exercise of the producer and consumer schedules covers 1–8 slots, all ranks, each branch, a nonzero absolute row and all 32 possible consumer tile indices. The first transport compilation rejected a lambda default argument referring to a local constant. Fixed using a sentinel for the full transport span. All twelve native controller, projection and transport builds passed. Implementation to offline checks took .055 h after .05 h design.

### HTTP replay of model-written SWE tokens

The five-thread CPU reference at 33611 prompt tokens + 512 model tokens took 3182.89 s (0.8841 h), 14.77 GiB peak. 8a98e57bd17 HTTP on 501/512 matching top choices gave **97.85%**, KL mean .001731, p95 .009831. The two shorter replies were 67/67 and 509/512. These HTTP scores are isolated to model-written tokens. Retain the separate full request result, including the poor agreement inside the first prompt.

### Which cached tokens influence the 32K errors

db6db974623, .0964 board h. Restored the original TT cache after the first-to-last and last-to-first sweeps. The original distributions and the two full substitutions matched their respective controls bitwise. Values below are diagnostic only, no FP32 history is available to production.

| KV replaced from FP32 at 32K | Mean KL | p95 | Top-1 % | First full bucket p95 |
|---|---:|---:|---:|---:|
| None | .012456 | .055976 | 95.64 | .098938 |
| Visits 0–5 | .017171 | .056689 | 95.87 | .111022 |
| 0–17 | .015172 | .045392 | 96.79 | .112729 |
| 0–41 | .010047 | .025563 | 97.25 | .038390 |
| 42–47 | .010573 | .050835 | 95.18 | .097403 |
| 30–47 | .008023 | .032627 | 95.87 | .052666 |
| 18–47 | .009475 | .027966 | 97.25 | .031637 |
| 6–47 | .010664 | .017153 | 97.02 | .018433 |
| 0–47 | .008602 | .016727 | 97.71 | .018802 |
| Most recent 128 | .008005 | .032038 | 95.87 | .068701 |
| 256 | .011611 | .028535 | 96.56 | .082594 |
| 512 | .007752 | .025046 | 96.79 | .061865 |
| 1024 | .005688 | .019923 | 96.10 | .037547 |
| 4096 | .006292 | .024913 | 95.87 | .043494 |
| 16384 | .005679 | .024153 | 96.33 | .043121 |

Recent history matters at all depths, particularly deep layers. More precise storage alone cannot fix an already divergent hidden state. The short SWE per-visit FP32 run reproduced all logits and hidden states bitwise in 323.7 s plus projection. FP32 score margin analysis found 84/51168 positions within 2e-4 relative RMS and 449 within 1e-3. The eight-class router alone cannot repair divergent inputs at these layers.

The TT projection pipeline is queued at 5c0e6236d8c. Retired my stale queue entry pointing to 28fe2e04665 before hardware launch.

### Protect all output buffers across trace replays

The first packed-prompt probe at 601ca0035c2 (0.0207 h device) failed before the first comparison. TT_METAL_TRACE_ALLOC_TRACKING correctly rejected both logits buffers created after capture, IDs 3809 and 3811. Allocate the exact per-batch result shapes for rows 1–16 in Sequence when the packed option is active, before any capture. Cost 136 × 50016 × 4 B = 25.95 MiB/chip. Retired the still-queued 52b308ed35a test with the same lifetime error. Retain the allocation guard, poisoned padding check, all-rank comparisons, feedback and mixed resume checks. Estimate .02 h to fix, .04 h device.

### Integrate the two-stage expert exchange

Estimate 0.04 h integration and 0.04 h device. At 21783316837 (0.0152 h device) all 50 expert comparisons were exact. Spreading the activation to nine local workers first cut B16 median gather from 34.02 to 10.05 µs and expert time from 587.85 to 444.18 µs. Saving 23.97 µs across 199 full waves predicts 4.77 ms per B16 step, plus a smaller saving on short waves. Measure all logits at B2/4/8/16, reserving the existing sparse single-row path for B1. CB3 is free after attention and has 24 BF16 tiles for two alternating nine-tile rows. No serving change.

Parallel controls. The exact duplicate and reverse FP32 expert sum on the real 1066-position SWE request took 0.161 h plus output projection. Reversing those additions changed no routes or top choices, mean KL 1.85e-10. Next round just the first FP32 visit output to IEEE FP16 (estimate 0.09 h CPU) to isolate amplification. At cf0381d4da4 the WO conversion test passed all 73,728 values per rank, including even ties on both parts. At 817b92a24a4 the stripe product change alone matched on visit 18 B16 (1060.39 to 1053.87 µs) but the fetch change corrupted 4,608 values. It shared a live release semaphore. Exclude it. At d79d0c75031 the K-block decode probe failed the original residual check at visit 18 B16, relative 0.0870 against 0.000275 control. Reject this path.

### Staged transfer alignment and vector FIR

At 73faaf61a39 (0.0391 h device including watchdog), the first 84 two-phase B1 comparisons including fresh inputs were bit-exact. Baseline 20.637 µs, burst with phase banks 18.945, final acknowledgements 18.396, fanout 18.614, both 18.010. The early second-stage release stalled in GenericOp 74. The watchdog captured triage, killed the process and requested the post-hang reset. Cancelled the queued 881119b0921 job before launch because it shared the defect. The second source word at +4 violated the destination semaphore alignment. Use +32 in the same reserved page and stress all sizes including local retention (0.025 h implementation and 0.05 device h estimate). The first-stage data alone cannot release the consumer until it observes that second word.

At 4abcee60f26 the vector residual path passed all 26 convolution cases, two metadata replays and 112 bitwise decoder comparisons (0.0102 h device). Dynamic 128/2048 µs measured 80.01/746.60 at group 4 and 78.27/833.45 at group 8. At 2048 this is a 65.85 µs improvement on the earlier group 4 run, up to 6.32 ms per chunk across both residuals and 48 visits. At 128 this costs 3.65 µs per call. Test the longer case in the full graph before enabling.

### Amplification after a single rounding operation

CPU-only, 0.058 h to the last visit. Round only visit zero's output to FP16 and return to FP32. Median relative L2 at that visit was .0002014. It declined to .00000949 at visit 6 with all routes intact. The first set changed at visit 7 position 139. Changed sets per 1066 rose to 190 at visit 22, 240 at visit 27 and 431 at visit 47. Mean KL .264214, p95 1.400047 and 87.90% top-1. Thus a single ordinary operand rounding is sufficient to reproduce most of the discrepancy on CPU. Test 17 significant bits after each visit to estimate how far precision needs to go. Do not filter these positions.

Full-depth diagnostic estimate 0.10 h initial integration, 0.08 device h. Stream disjoint K classes of 70 columns of 72 tiles through all visits, retaining independent controller banks on physical layers 6–17. The seven extra reads of 10.32 MB per rank at each of 48 visits cost at least 6.77 ms per decode step, before any additional arithmetic or skipped overlap. For prefill the nonstationary schedule repeats this per 32-token tile. The diagnostic tests the potential accuracy benefit before attempting faster ways of producing the same sparse operands. Use it together with eight-class router weights, paired KV and FP32 history. Reserve CB60 as a CB3 alias only for the separate expert precision probe. The row exchange is mutually exclusive. All diagnostics remain outside serving.

At a693c35a228 (0.0051 h device) WO plus TP reduction and FIR fused on 36 producers and 72 consumers passed 32/32 full comparisons with fresh, resumed and partial inputs. At 128/512/1024/2048, separate to fused µs for visit 0 were 158.77→155.15, 457.93→343.15, 856.68→578.12, 1642.96→1049.02. For visit 5 they were 161.63→158.35, 481.77→355.96, 897.97→610.32 and 1727.70→1100.61. At 2048 this implies about 28.8 ms per chunk saved. Probe extra K grouping and input sharing before integration.

### Combined prompt measurements and CPU stability sweep

At f5c32f61989, 0.0286 h on device. With shared real input at B1/B16, the decode at position 127 took 9.9658/41.959 ms, and position 4095 took 10.487/43.5444 ms. Shared and terminal logits were both exact at both lengths. The following is the sum of the actual stage intervals, after charging each clock pair the measured overhead and checking every variant against the ordinary replay.

### Tokens 0 + 128

Uninstrumented 0.122401 s, 1.607% useful FPU utilization. The second replay took 0.116838 s, with 0.116162 s between stage clocks. Maximum marker 1.455 µs. Maximum rank spread 0.0763 ms.

| Part | Observed ms | FPU ms | DRAM ms | Gap ms |
|---|---:|---:|---:|---:|
| experts | 54.2422 | 1.3107 | 34.3416 | 19.9006 |
| front_qkv | 22.9906 | 0.4723 | 1.5787 | 21.4120 |
| attention | 16.0591 | 0.0159 | 0.1111 | 15.9480 |
| mlp_mix | 9.2750 | 0.0238 | 0.5551 | 8.7198 |
| mlp_tp_conv | 4.4476 | 0.0000 | 0.2246 | 4.2229 |
| attn_tp_conv | 4.4118 | 0.0000 | 0.2062 | 4.2056 |
| project | 4.0485 | 0.1430 | 0.3686 | 3.6798 |
| other | 0.6872 | 0.0015 | 0.4513 | 0.2359 |

### Tokens 0 + 4,096

Uninstrumented 1.675521 s, 3.997% useful FPU utilization. The second replay took 1.671657 s, with 1.657753 s between stage clocks. Maximum marker 1.448 µs. Maximum rank spread 0.5627 ms.

| Part | Observed ms | FPU ms | DRAM ms | Gap ms |
|---|---:|---:|---:|---:|
| front_qkv | 463.3652 | 15.1130 | 17.5343 | 445.8310 |
| experts | 462.4819 | 41.9430 | 83.3383 | 379.1436 |
| attention | 368.2759 | 4.5763 | 3.5628 | 363.6995 |
| mlp_mix | 105.8286 | 0.7626 | 16.0402 | 89.7885 |
| project | 93.1024 | 4.5756 | 1.8432 | 88.5268 |
| mlp_tp_conv | 82.2451 | 0.0000 | 7.0874 | 75.1577 |
| attn_tp_conv | 80.2180 | 0.0000 | 6.4976 | 73.7205 |
| other | 2.2363 | 0.0015 | 0.9372 | 1.2991 |

### Tokens 4,096 + 2,048

Uninstrumented 0.854322 s, 4.063% useful FPU utilization. The second replay took 0.853759 s, with 0.846789 s between stage clocks. Maximum marker 1.436 µs. Maximum rank spread 0.4157 ms.

| Part | Observed ms | FPU ms | DRAM ms | Gap ms |
|---|---:|---:|---:|---:|
| front_qkv | 231.7026 | 7.5565 | 8.7671 | 222.9354 |
| experts | 231.2194 | 20.9715 | 38.4576 | 192.7618 |
| attention | 200.6249 | 3.5166 | 1.8716 | 197.1083 |
| mlp_mix | 52.9269 | 0.3813 | 8.0201 | 44.9069 |
| project | 46.6323 | 2.2878 | 0.9216 | 44.3445 |
| mlp_tp_conv | 42.0770 | 0.0000 | 3.5450 | 38.5320 |
| attn_tp_conv | 40.4877 | 0.0000 | 3.2501 | 37.2376 |
| other | 1.1182 | 0.0015 | 0.4686 | 0.6496 |

At 7c272f2dfbd all 24 full-tensor cases passed, 0.0129 h on device. The two-network gather with paired row math and final acknowledgements reduced visits 18/23 front time to 3886/4014 µs at 2048 tokens, from 6730/6864. At 5/47 it took 2097/2612 µs. MLP times for 18/23/5/47 were 1204/1195/496/714 µs. At visit 18 the first half spent 1293 µs in the controller, 37 µs exchanging activations, 350 µs gathering and 237 µs projecting. The change saves more than the original 1.7 ms ceiling for a single network split. The two implementations differ in how they distribute the remote reads, so the original ceiling was too narrow. Project about 68 ms per 2048 tokens across 24 controlled visits, plus the 29 ms WO fusion. Check these together on the real-text timing trace.

Added tests.sensitivity to reproduce the FP16 first-visit perturbation and sweep all-visit significant bits with otherwise FP32 calculations. Estimate 0.04 h integration, 0.30 h CPU. This is a measure of how precision affects routing, independent of the decision whether TT accuracy is within bounds.

### FP32 sensitivity and combined transfer schedule

Rounding to 17 significant bits after each visit, with the rest of the CPU math in FP32, preserved every one of 51,168 route sets and all 1,066 top choices. Mean KL 5.57e-9, p95 4.39e-9, 0.068 h to the last visit. Final median and peak relative hidden error were 6.88e-6 and .000489. This is a useful engineering target. Rounding only the visit outputs is distinct from rounding each internal product.

At caad3ffe173 (0.0233 h device) reading controller and router weights earlier gave bitwise equality at B1/16. B1 32K 11.1465→11.0798 ms, 50.56% DRAM on repeated pages. B1 128 9.9988→9.9437 ms. B16 32K 54.4251→54.3933, 128 40.5876→40.5653. The latter changes approach the noise level.

At 48988a146d1 (0.0137 h device), all 588 comparisons at 1, 2, 4, 8, 16 and 32 rows were exact across both phases and all four chips. B1 transport µs with phase banks 19.614, forwarded priority half 17.994, grouped acknowledgements and fanout 18.781, plus forwarding 18.224, retaining a local copy instead 17.177, with both 17.388. B16 in the same order 46.500, 45.863, 35.202, 33.561, 32.865 and 30.660. Variable small-shape outliers include 40.49 and 46.76 µs. Use grouped acknowledgements, fanout and local retention first, leaving the priority change out until measured in the full decoder. At 48 visits project a reduction up to 0.117 ms B1 and 0.654 ms B16 at constant workload.

Combined graph estimate 0.06 h integration and 0.06 device h for real 32768. Compare to f5c32f61989 at 128 and 4096, and retain both exact last-row and shared-prefix checks. Select the shorter vector convolution only at 512 rows and up. No serving defaults changed.

#### Recorded HTTP accuracy by absolute prediction position

8a98e57bd17, model-written targets only. Keep the all-position evaluation separately.

| Sample | Positions | Count | KL mean | KL p95 | Top-1 % |
|---|---|---:|---:|---:|---:|
| agent_first | 896-1023 | 25 | 0.0005212 | 0.0007149 | 100.00 |
| agent_first | 1024-1151 | 42 | 0.0000344 | 0.0001153 | 100.00 |
| agent10k | 10368-10495 | 126 | 0.0027715 | 0.0115913 | 98.41 |
| agent10k | 10496-10623 | 128 | 0.0009646 | 0.0053937 | 99.22 |
| agent10k | 10624-10751 | 128 | 0.0006453 | 0.0017099 | 100.00 |
| agent10k | 10752-10879 | 128 | 0.0001290 | 0.0005561 | 100.00 |
| agent10k | 10880-11007 | 2 | 0.0001318 | 0.0002043 | 100.00 |
| agent32k | 33536-33663 | 54 | 0.0039187 | 0.0168587 | 96.30 |
| agent32k | 33664-33791 | 128 | 0.0009858 | 0.0048897 | 99.22 |
| agent32k | 33792-33919 | 128 | 0.0008830 | 0.0051830 | 97.66 |
| agent32k | 33920-34047 | 128 | 0.0014226 | 0.0078654 | 96.88 |
| agent32k | 34048-34175 | 74 | 0.0034272 | 0.0171033 | 98.65 |

### Route propagation on the first recorded SWE request

At ff35663b585 (0.0620 device h), one 1088-padded wide chunk reproduced every one of the adapter's 1066 × 200064 next-token logits with no tolerance. The following diagnostic overwrites each visit output up to the indicated boundary with its FP32 state. Restoring the baseline reproduced all logits and routes exactly.

| FP32 through first N visits | Changed sets after N | Mean KL | KL p95 | Top-1 % | Prompt top-1 % | Generated top-1 % |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 14544 | 0.3776687 | 1.9921505 | 85.65 | 84.68 | 100.00 |
| 1 | 14471 | 0.3517582 | 2.0460740 | 84.24 | 83.18 | 100.00 |
| 3 | 11991 | 0.3326632 | 1.6330440 | 86.12 | 85.19 | 100.00 |
| 6 | 10415 | 0.2548754 | 1.3049016 | 87.43 | 86.59 | 100.00 |
| 12 | 6680 | 0.1364029 | 0.4940117 | 91.65 | 91.09 | 100.00 |
| 18 | 3983 | 0.0748606 | 0.1969308 | 93.15 | 92.69 | 100.00 |
| 24 | 1384 | 0.0372601 | 0.0505895 | 97.19 | 97.00 | 100.00 |
| 30 | 435 | 0.0053233 | 0.0111695 | 98.69 | 98.60 | 100.00 |
| 36 | 105 | 0.0048462 | 0.0006161 | 99.44 | 99.40 | 100.00 |
| 42 | 51 | 0.0032409 | 0.0000947 | 99.53 | 99.50 | 100.00 |
| 48 | 0 | 0.0000049 | 0.0000174 | 100.00 | 100.00 | 100.00 |

The raw number of differing expert sets before substitution is 14,544 of 51,168. With every visit starting from the FP32 state only 118 sets change before the result of each layer is overwritten. At visit 0 median residual and output relative errors are .000567/.000680 with four changes, the first at position 182. By visit 47 those errors grow to .0856/.0893 with 527 changes, compared with .000340/.000461 and three changes when earlier inputs are exact. The separately measured final projection has mean KL .00000485 and top-1 100%. Treat propagation as the main source. Neither reference activations nor reference routes are available during ordinary inference.

Rounding CPU outputs to 15 significant bits after every visit first changed one expert set at visit 9 position 300. It reached 283 changed sets at visit 47, mean KL .099349, p95 .368301, 92.40% top-1 after 0.078 CPU h to the last visit. The 17-bit control avoided every change. The updated probe computes all three mask summaries from the same finite-checked double-precision per-position KL, with a regression test against three independent calculations including invalid masks and nonfinite rejection. Expected saving up to 110 s per sensitivity run from removing two redundant reductions on 213 million logits for 12 diagnostic inputs. Implementation and tests 0.04 h.

### Local sparse right operand

At 5c0e6236d8c (0.0152 device h), the separate 72 producers and 36 projection workers matched all 40 full tensors. At 2048 rows the fronts at 18/23/0/5/47 took 8178/9196/1918/6615/8795 µs. The first two cost more than twice the split-network gather on the same visits. Reject the dedicated producer schedule. The real 32K replay of the selected transfers is queued at a92f48f87c6.

Estimate 0.12 h integration and 0.02 device h. An expanded bank for the 70 QKV stripes reads 82.58 MB per chip, at least 161.28 µs per visit. At 1.35 GHz eight independent passes through 72 tiles take at least 27.31 µs of FPU time per worker. Read 10.32 MB once, a 20.16 µs DRAM floor, and spread the rows of each RHS tile into one of eight immutable zero patterns with TRISC PACK. Each group overwrites exactly the same 64 locations across eight tiles, without clearing any previously live data apart from the first use. Reading and writing 72 tiles at 16 B/cycle per core would take 13.65 µs plus an initial 1.52 µs to clear sixteen scratch tiles. Expect to save 50–100 µs per visit after staging. Compare against both a dense one-pass schedule and an exactly ordered pre-expanded eight-pass schedule from DRAM, using unmodified FP32 inputs rounded to BF16 for this product test.

At 0e9229e39b7 (0.0158 h device) all 36 short expert tests matched. F saved about 37 µs at 128 and 55 µs at 256, equivalent to about 1.78 and 2.64 ms per prompt. Do not roll this into the precision control without a full-graph check. The local projection probe compares each cold and traced output across 286,720 values per visit, after explicitly checking BF16-exact checkpoint inputs and summing every sparse matrix back to the original. Its target of 4e-6 relative error concerns the matrix unit only. Both inputs and weights are held at the same BF16 values for FP64 reference multiplication.

### Mixed packed-prompt fixture

At 58136e992e1 (0.0368 h device) the seven cold cases all passed on NaN-poisoned pages. Each matched all prompt logits, every live KV and ring word on all ranks and all visits, and three feedback steps. For 16 × 128 tokens time fell from 1.8153 to 1.0867 s and from 1.8098 to 1.0849 s. For seven uneven requests 0.8805→0.5604 s. For three 0.6412→0.5678 s and 1.3500→1.2081 s. For four 0.4191→0.3185 s and for two 0.2282→0.2066 s.

The final mixed case failed in the CPU allocator before device dispatch. Seven cold users, one resumed at 128 with 256 total, eight more cold users and room for three additional tokens require 33 pages per group per side. The test used 32. Derive the maximum from all test lengths including the resumed prefix and verify capacity before every allocation. Keep all cases and checks. Estimate 0.025 h to fix and 0.045 h device to validate with the latest optimized kernels.

### Two-term arithmetic over the entire request

With 16 significant bits after each CPU visit, the first changed expert set occurred after visit 23. Mean KL .002879, p95 .003474, 99.62% top-1. This is highly sensitive to the particular stage and magnitude of rounding. Pushing computation to 17 significant bits eliminated the errors for this perturbation. Next keep attention and norms in FP32 and apply two- or three-term BF16 rounding to each linear operand, including both expert projections and controller matrices. Contract each term in CPU FP32 with the original weight. This isolates the precision of the operand representation across the whole sequence, independent of hardware partial products. Estimate .04 h integration and .27 h CPU. The explicit two- and three-product checks match exactly on a 32 × 2304 by 2304 × 128 matrix.

At cf0381d4da4 (0.0028 device h) explicit half conversion matched every word. The native shift path missed all 148 even ties for Q and 146 for KV per chip. Keep INK_HALF_RNE off. The earlier BF16 shift-16 context conversion passed its separate tie check.

Queued a diagnostic of all projection classes plus eight-way expert operands, paired attention with split high-high products, full FP32 KV ring and corrected relative profiles at 7c6557bab65. Estimate 0.09 device h. This compares the same recorded request and repeats all visit restorations. Absolute cost before optimizations includes 6.77 ms for QKV and 3.87 ms for extra dense reads at B1 plus expert and attention masking. Use this to identify the least expensive path to satisfactory fidelity.

### Multi-row decoder and fabric isolation

At 1cedec01849 (0.0321 device h) each repeated-page diagnostic matched all output logits before and after the row-local exchange. At B16 the instrumented expert stage fell from 23.3514 to 17.4754 ms at 32K and the second TP reduction and convolution from 2.3834 to 1.6148. The uninstrumented saving of 6.49 ms exceeded the 4.77 ms estimate for full waves alone.

| Batch | At 128 ms before → after | At 32768 ms before → after | 32768 floor ms | 32768 utilization |
|---:|---:|---:|---:|---:|
| 2 | 19.3768 → 16.8571 | 21.3311 → 18.7510 | 7.7926 | 41.56% |
| 4 | 24.7328 → 21.0115 | 28.5277 → 24.9220 | 11.4497 | 45.94% |
| 8 | 30.6403 → 25.6543 | 38.0630 → 32.9823 | 17.0765 | 51.77% |
| 16 | 40.6253 → 33.9598 | 54.4760 → 47.9838 | 25.4841 | 53.11% |

At 813473a7206 (0.0226 device h) 1092/1092 two-phase trials passed after the source alignment fix. With acknowledgements, multicast and local retention, earlier release changed B1 16.939→16.729 µs, B16 33.385→27.521 µs. Integrated B16 ceiling based on this delta 0.281 ms in 48 visits. At 18ecf1a5448 (0.0373 h) 128 strict wide comparisons passed with stripe and controller updates. Replicated visit 18 front and MLP 12185/3582→10388/2780 µs at 2048 and savings of 94/49 µs at 128. Check on the faster distributed front before keeping.

### Capacity bound for compressed residuals

At 9232 pages per bank the ordinary hybrid pool needs 13.03 GiB per chip. Adding the FP32 ring costs another 216.4 MiB. A second full KV term adds 9.016 GiB, beyond the 4.79 GiB of free DRAM measured after warmup with a 512 MiB trace reservation. With 128 MiB reserved instead, a one-byte correction at 4.508 GiB per chip would leave about 450 MiB before the wider workspaces and additional weights. Test the arithmetic on every layer of the CPU trajectory before building. A signed byte in units of 1/256 of a high half-precision ULP should preserve 18 significant bits, a precision range of interest from the CPU rounding sweep. Estimate 0.04 h and 0.01 CPU h for feasibility.

### Host precision limits and transfer plan

The cache feasibility sweep used 48 visits each from the first SWE request, the short fixture and the 32K continuation. A signed byte scaled by the high word's exponent gave relative errors in K/V of 1.630/1.633, 1.632/1.633, 1.632/1.631 × 10⁻⁶, worst layer 1.746 × 10⁻⁶. The uncorrected high words were about 0.000415 relative. Using both half words gives 1.56–1.57 × 10⁻⁷. Among 104,792,064 SWE words 207,605 positive endpoint corrections hit the 127 limit. These are included in both errors. This justifies considering the representation at the 1M capacity point. At 512K using the full two-word correction fits with more memory for precision diagnostics. 0.007 h CPU.

At a693c35a228 the additional K grouping in the fused WO program matched all 32 replay cases (0.0067 h device). At 2048 visits 0/5 took 1049.08/1102.58 vs 1049.02/1100.61 µs previously. No benefit. CPU significant-bit control at 14 bits after each visit gave .088267/.267029/93.15% top-1. The first affected rows and visits differ with rounding level and trial. Compare staged peer releases with the updated row exchange on B1/B16 at both 128 and 32768 with exact full-logit checks. The priority half yielded 2.205 µs improvement in isolated B16 or up to 0.106 ms per step. Earlier release saved up to 0.281 ms. Estimate 0.012 h for submission and .035 device h.

### Whole-path precision control

6849cf90c25 isolated QKV and router products with paired KV and FP32 convolution history. First-visit median residual relative error improved from 0.000567 to 0.000305 but the error after all 48 visits remained large, 14224 changed sets and .364483 / 2.139488 / 84.33% top-1. QKV and router splitting alone fails the target. The whole-sequence CPU control with two BF16 terms on every linear input retained every route through the first 34 visits. Check all device products together. Expect the eight-way projections to increase the prompt time substantially. The purpose of this phase is to determine which precision is sufficient.

For validating these controls, add a single short full-path test that covers all logits, every selected route, fused chunks of up to 16 consecutive tokens, batched and single-token decoding, and independent repeated timing. This can catch numerical and schedule defects before spending 7–10 minutes on a server startup. Runs outside the serving defaults. Estimate 0.08 h for the test and 0.07 h device. The 32-bit probe for each input uses existing per-visit goldens. Separate useful bytes from expanded sparse reads.

### Cross-check precision through both schedules

At 6849cf90c25 the eight-way QKV and router, paired KV and FP32 recurrence control took 0.0858 device h, with exact restoration. Isolated expert set differences fell from 118 to 71. Median relative error at visit 0 on FP32 inputs was 0.000305 for the residual, 0.000308 after experts. The remaining attention, output and expert products still matter. Scores across all 1066 rows follow.

| FP32 through first N visits | Changed sets after N | Mean KL | KL p95 | Top-1 % | Prompt top-1 % | Generated top-1 % |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 14224 | 0.3644834 | 2.1394879 | 84.33 | 83.28 | 100.00 |
| 1 | 14410 | 0.4125511 | 2.1930124 | 84.62 | 83.58 | 100.00 |
| 3 | 10951 | 0.2664159 | 1.2982475 | 86.59 | 85.69 | 100.00 |
| 6 | 10938 | 0.2575779 | 1.2762864 | 87.43 | 86.59 | 100.00 |
| 12 | 5610 | 0.0965343 | 0.3030602 | 92.21 | 91.69 | 100.00 |
| 18 | 2890 | 0.0580623 | 0.1318172 | 94.28 | 93.89 | 100.00 |
| 24 | 1155 | 0.0296994 | 0.0491784 | 97.56 | 97.40 | 100.00 |
| 30 | 295 | 0.0079321 | 0.0055319 | 98.97 | 98.90 | 100.00 |
| 36 | 100 | 0.0034424 | 0.0004303 | 99.53 | 99.50 | 100.00 |
| 42 | 20 | 0.0030500 | 0.0000327 | 100.00 | 100.00 | 100.00 |
| 48 | 0 | 0.0000049 | 0.0000174 | 100.00 | 100.00 | 100.00 |

On CPU two BF16 input terms per linear except vocabulary projection gave mean KL 1.77 × 10⁻⁹, p95 3.20 × 10⁻⁹ and 100% top-1. This supports keeping two activation terms and targeting product accumulation. For each of two fixtures check all wide scores, the exact same logits and expert IDs through consecutive 16-row visits, then exact B1 versus B16 on independent branches from one prefix with disjoint write pages. Time captured execution including vocabulary projection. Estimate 0.065 h preparation and 0.08 h device.

### Local precision without extra DRAM reads

At 19 significant bits the rounding-only CPU control gave 2.31 × 10⁻¹⁰ mean KL, 3.17 × 10⁻¹⁰ p95 and every top choice correct. Median relative error at visit 47 was 1.86 × 10⁻⁶ and peak 1.02 × 10⁻⁴. It took .108 h to visit 47. CPU linear operands at two terms had 1.93 × 10⁻⁶ median error at the first layer.

For the localized weight control, the cold mask contributes one 32–48 KiB L1 initialization per worker. Each subsequent 2 KiB tile incurs one 2 KiB L1 read and 2 KiB of updates in the eight output slots. The wide form can reuse the 216-tile ordinary bank across all tasks and never stream expanded weights. At width 2048, a single ordinary visit with 64 row tiles, 70 stripes, 72 K tiles, eight classes and two inputs has a 2.55 ms FPU floor on 96 workers at 1.35 GHz. This imposes a lower bound even if every weight is resident. At decode, on top of the projected 6.77 ms of avoidable reads, avoiding expansion saves 1.61 GiB per chip. Estimate .08 h integration for both schedules if the probe wins, .04 h device validation.

### Joint speed control on real history

At a92f48f87c6, 0.0394 device h with dynamic traces, prefill at 128 / 4096 / 32768 was .113281 / 1.434363 / 12.272941 s. At 128 and 4096 this saves 9.1 and 241.2 ms vs f5c32f61989. At 32768 measured savings vs 17e95aa29d1 were 8.537 s prefill, 0.1354 ms B1 and 5.6908 ms B16 decode. This combines the distributed front, fused output/TP, 108-worker expert schedule, row exchange and read-ahead. It passed shared-query and terminal-row equality at all three lengths. This is the speed comparator for the precision work. Its arithmetic still has the SWE system-prompt problem. No default change.

Grouped times show observed / useful DRAM floor / difference in microseconds. The tail includes timing residuals.

| Batch | Prefix | Step ms | DRAM ms | Utilization |
|---:|---:|---:|---:|---:|
| 1 | 128 | 9.9007 | 5.0086 | 50.59% |
| 1 | 4,096 | 10.4040 | 5.1437 | 49.44% |
| 1 | 32,768 | 11.0032 | 5.6024 | 50.92% |
| 16 | 128 | 33.0910 | 15.4772 | 46.77% |
| 16 | 4,096 | 37.5202 | 17.4053 | 46.39% |
| 16 | 32,768 | 44.8225 | 23.0036 | 51.32% |

| Batch | Prefix | Block mixes + gates + QKV | Attention + O | Two TP sums, conv, barriers | Router + experts | Tail + remaining |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 128 | 2627 / 1157 / 1470 | 1732 / 354 / 1378 | 952 / 6 / 947 | 3906 / 3041 / 864 | 684 / 450 / 234 |
| 1 | 4,096 | 2631 / 1157 / 1474 | 2178 / 490 / 1689 | 1010 / 6 / 1005 | 3900 / 3041 / 859 | 684 / 450 / 234 |
| 1 | 32,768 | 2624 / 1157 / 1467 | 2804 / 948 / 1856 | 990 / 6 / 984 | 3907 / 3041 / 865 | 679 / 450 / 228 |
| 16 | 128 | 8505 / 1157 / 7348 | 3683 / 539 / 3144 | 2980 / 88 / 2892 | 17033 / 13244 / 3790 | 890 / 450 / 439 |
| 16 | 4,096 | 8498 / 1157 / 7341 | 8269 / 2700 / 5569 | 3171 / 88 / 3083 | 16669 / 13010 / 3658 | 914 / 450 / 464 |
| 16 | 32,768 | 8494 / 1157 / 7337 | 17435 / 10040 / 7395 | 3108 / 88 / 3020 | 14724 / 11268 / 3456 | 1061 / 450 / 611 |

### Tokens 0 + 128

Uninstrumented 0.113281 s, 1.737% useful FPU utilization. The second replay took 0.111421 s, with 0.110726 s between stage clocks. Maximum marker 1.456 µs. Maximum rank spread 0.0341 ms.

| Part | Observed ms | FPU ms | DRAM ms | Gap ms |
|---|---:|---:|---:|---:|
| experts | 54.1982 | 1.3107 | 34.3416 | 19.8567 |
| front_qkv | 18.3844 | 0.4723 | 1.5787 | 16.8057 |
| attention | 16.0347 | 0.0159 | 0.1111 | 15.9236 |
| mlp_mix | 9.2847 | 0.0238 | 0.5551 | 8.7296 |
| project_tp_conv | 7.8090 | 0.1430 | 0.4643 | 7.3447 |
| mlp_tp_conv | 4.3272 | 0.0000 | 0.2246 | 4.1026 |
| other | 0.6876 | 0.0015 | 0.4513 | 0.2363 |

### Tokens 0 + 4,096

Uninstrumented 1.434363 s, 4.669% useful FPU utilization. The second replay took 1.429623 s, with 1.413244 s between stage clocks. Maximum marker 1.446 µs. Maximum rank spread 0.4710 ms.

| Part | Observed ms | FPU ms | DRAM ms | Gap ms |
|---|---:|---:|---:|---:|
| experts | 463.1588 | 41.9430 | 83.3383 | 379.8205 |
| attention | 368.0652 | 4.5763 | 3.5628 | 363.4889 |
| front_qkv | 300.1508 | 15.1130 | 17.5343 | 282.6166 |
| project_tp_conv | 110.6423 | 4.5756 | 4.8018 | 105.8405 |
| mlp_mix | 91.9372 | 0.7626 | 16.0402 | 75.8970 |
| mlp_tp_conv | 77.0571 | 0.0000 | 7.0874 | 69.9697 |
| other | 2.2326 | 0.0015 | 0.9372 | 1.2954 |

### Tokens 4,096 + 2,048

Uninstrumented 0.732351 s, 4.740% useful FPU utilization. The second replay took 0.730912 s, with 0.723341 s between stage clocks. Maximum marker 1.459 µs. Maximum rank spread 0.1404 ms.

| Part | Observed ms | FPU ms | DRAM ms | Gap ms |
|---|---:|---:|---:|---:|
| experts | 231.4987 | 20.9715 | 38.4576 | 193.0410 |
| attention | 200.5039 | 3.5166 | 1.8716 | 196.9873 |
| front_qkv | 150.2411 | 7.5565 | 8.7671 | 141.4739 |
| project_tp_conv | 55.3029 | 2.2878 | 2.4022 | 52.9007 |
| mlp_mix | 45.9583 | 0.3813 | 8.0201 | 37.9382 |
| mlp_tp_conv | 38.7175 | 0.0000 | 3.5450 | 35.1725 |
| other | 1.1182 | 0.0015 | 0.4686 | 0.6496 |

### Tokens 0 + 32,768

Uninstrumented 12.272941 s, 5.008% useful FPU utilization. The second replay took 12.248805 s, with 12.116880 s between stage clocks. Maximum marker 1.461 µs. Maximum rank spread 0.9811 ms.

| Part | Observed ms | FPU ms | DRAM ms | Gap ms |
|---|---:|---:|---:|---:|
| attention | 3767.1570 | 115.4947 | 32.7471 | 3651.6623 |
| experts | 3692.3176 | 335.5443 | 606.2867 | 3086.0309 |
| front_qkv | 2401.7736 | 120.9040 | 140.2741 | 2261.4994 |
| project_tp_conv | 885.1875 | 36.6048 | 38.4327 | 846.7547 |
| mlp_mix | 735.4129 | 6.1008 | 128.3213 | 607.0917 |
| mlp_tp_conv | 617.1590 | 0.0000 | 56.7173 | 560.4417 |
| other | 17.8720 | 0.0015 | 7.4978 | 10.3742 |

### Tokens 32,768 + 2,048

Uninstrumented 0.826746 s, 5.347% useful FPU utilization. The second replay took 0.824544 s, with 0.815980 s between stage clocks. Maximum marker 1.442 µs. Maximum rank spread 0.7104 ms.

| Part | Observed ms | FPU ms | DRAM ms | Gap ms |
|---|---:|---:|---:|---:|
| attention | 291.5749 | 13.0067 | 2.3304 | 278.5682 |
| experts | 233.1690 | 20.9715 | 46.7391 | 186.4299 |
| front_qkv | 150.3115 | 7.5565 | 8.7671 | 141.5444 |
| project_tp_conv | 55.0847 | 2.2878 | 2.4022 | 52.6825 |
| mlp_mix | 45.9496 | 0.3813 | 8.0201 | 37.9295 |
| mlp_tp_conv | 38.7732 | 0.0000 | 3.5450 | 35.2282 |
| other | 1.1171 | 0.0015 | 0.4686 | 0.6485 |

### Four FP32 partials for the masked product

At 7c6557bab65 the 11 s standalone projection stopped on the first expanded-weight test. Ordinary visit 0 took 50.97 µs with 1.94146 × 10⁻⁴ relative error. Masking took 233.006 µs with 7.55184 × 10⁻⁶, exceeding the fixed 4 × 10⁻⁶ threshold. This represents a single uninterrupted accumulation over 576 tiles and 2304 nonzero terms. If summation error scales with the number of nonzero terms, splitting it into four disjoint 576-term FP32 accumulators should reduce this component to ~1.9 × 10⁻⁶. The arithmetic costs three FP32 tile adds per worker after the same GEMM work, under 1 µs at 8 results per cycle. Keep both layouts in identical order, compare every element and recheck the same target. Keep the single sum reproducible. Estimate 0.03 h development and .012 h device.

7c6557bab65 whole trajectory results are arriving. First visit median residual relative error fell from 3.05 × 10⁻⁴ to 1.07 × 10⁻⁵ and output error to 1.04 × 10⁻⁵. The first route change was at zero-based visit 9 and the full-score top-1 was 92.40%, still outside the short bound. Measure systematic output gain and residual orthogonal error separately in the partial-sum probe. The two-term CPU linear test took 0.1390 h to visit 47 with median output error 5.35 × 10⁻⁶ there.

### Earliest affected expert selection

7c6557bab65 combined precision (0.04836 h). All wide logits and route IDs were restored exactly. FP32 inputs at every visit leave just one mismatched expert set of 51,168 at visit 22, position 692. With ordinary model inputs the first changed choice now comes at visit 9 position 300. The score gap at that row in FP32 is 1.028 × 10⁻⁶. Its normalized first-order margin is 9.28 × 10⁻⁶, fourth smallest of the 51,168. The residual at that row is already 8.59 × 10⁻⁶ from FP32. The next affected decision is at visit 12 position 395 where input error has risen to 1.01 × 10⁻⁴. Precision has to improve before that first decision. This is a general arithmetic requirement. No token, visit or fixture-specific overrides.

| FP32 through first N visits | Changed sets after N | Mean KL | KL p95 | Top-1 % | Prompt top-1 % | Generated top-1 % |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 4641 | 0.1265128 | 0.3981053 | 92.40 | 91.89 | 100.00 |
| 1 | 4641 | 0.1265079 | 0.3983980 | 92.40 | 91.89 | 100.00 |
| 3 | 4633 | 0.1343210 | 0.4035570 | 92.31 | 91.79 | 100.00 |
| 6 | 4628 | 0.1343559 | 0.4028242 | 92.31 | 91.79 | 100.00 |
| 12 | 2808 | 0.0736798 | 0.1876292 | 95.78 | 95.50 | 100.00 |
| 18 | 80 | 0.0006566 | 0.0000615 | 99.62 | 99.60 | 100.00 |
| 24 | 463 | 0.0053706 | 0.0076760 | 98.78 | 98.70 | 100.00 |
| 30 | 0 | 0.0000048 | 0.0000171 | 100.00 | 100.00 | 100.00 |
| 36 | 0 | 0.0000048 | 0.0000173 | 100.00 | 100.00 | 100.00 |
| 42 | 0 | 0.0000048 | 0.0000171 | 100.00 | 100.00 | 100.00 |
| 48 | 0 | 0.0000049 | 0.0000174 | 100.00 | 100.00 | 100.00 |

CPU three-term operands gave mean KL 1.31 × 10⁻¹⁰, p95 1.54 × 10⁻¹⁰, all top choices retained, in .122 h to visit 47. The device router has only four output tiles per chip and currently accumulates all 576 weight tiles for each in one FP32 register tile. Reduce the accumulation length per destination by four, then pay three FP32 tile adds per visit. Expected extra cost below 0.05 ms per B1 step. Use the same common projection in prefill and decode. Estimate .035 h integration, .05 h device.

### Joint prefill and local masking

e41aad9ecf3 (0.0304 h) passed cold and mixed, randomly leased pages poisoned before use. The 16-request mixed test resumed the eighth row after 128 tokens and compared against sixteen full independent prompts. All logits and 17 pages per group across all visits and ranks matched exactly. All seven cold trials included three autoregressive feedback checks. Time in seconds for independent vs joint prompt ingestion, including last logits.

| Requests | Total aligned length | Independent s | Joint s |
|---:|---:|---:|---:|
| 2 | 256 | 0.208744 | 0.154831 |
| 16 | 2048 | 1.644913 | 0.615553 |
| 4 | 512 | 0.358938 | 0.226003 |
| 3 | 1024 | 0.515183 | 0.345715 |
| 3 | 2048 | 0.977542 | 0.700383 |
| 7 | 1024 | 0.811177 | 0.346289 |
| 16 | 2048 | 1.655929 | 0.61435 |

7a51c055251 passed the eight-plane input, output and controller validation on visits 0, 18, 23 and 47. a4228656915 (.0076 h) failed the separate unmasked half GEMM limit. All masked attention tests in the same job passed serial vs wide, B1 vs B16 and cached history. Mean gated result error vs FP32 was 2.77–3.03 × 10⁻⁶ at 128 and 512 rows with the higher precision path. The two-term WO input conversion alone is about 2.44 × 10⁻⁶. Keep the aligned mask checks. The single accumulation of 576 tiles earlier raised the output error above the local test threshold. Use four FP32 partials for the fused local version as well. Process 18 K tiles per partial, with both input terms co-resident. Allocate eight destinations using full synchronization in wide programs. During decode use the lower half of each tile for the second input term. This keeps the reduction order identical. Six offline compute builds passed. Time against the streamed diagnostic on the same fixtures and require exact cross-schedule equality before considering this for serving.

a693c35a228, third WO run, 0.0044 h, 32 identical comparisons. With sharing added to the blocked strategy the 2048 projections on visits 0 and 5 took 1073.95 and 1104.29 µs vs 1049.02 and 1100.61 µs without either. Both switches stay off.

### Real history at higher precision

The new arithmetic controls reserve additional weight banks and an extra half-word per KV element. Their short checks alone cannot establish either working capacity or trace costs. For 524288 tokens, 5136 pages in each of eight banks include one rolling local pool and space for independent branches. A 1024-page plus 16-page reserve matches the 1M pool policy. This reduces KV and history allocation by 4096 pages vs 9232 or about 9.87 GiB per chip with two planes and the FP32 ring. Check actual free and largest contiguous DRAM after capture. Use the same unforked texts and shared prefix checks including the last row. Estimate .05 h integration, .07 h short measurement, .20 h for 32K with full products. Pause deployment changes until exact prompt and decode agreement is established.

e4d7090b4e7, .0215 h device. Two-phase release trials with fixed batches and repeated history. Every full-logit comparison passed. At B1 the early release saved .0544 ms and at B16 .0377 ms at the target context, below the .281 ms isolated B16 ceiling. At 128 the savings were .0481 and .0445 ms. Forward priority alone saved only .0027 and .0286 ms at 32768, exclude it. Verify the joint version before adoption.

| B | History | Baseline ms | Early release ms | Forward priority ms |
|---:|---:|---:|---:|---:|
| 1 | 128 | 9.9076 | 9.8595 | 9.8869 |
| 1 | 32768 | 11.0322 | 10.9778 | 11.0295 |
| 16 | 128 | 33.6401 | 33.5956 | 33.6349 |
| 16 | 32768 | 47.6104 | 47.5727 | 47.5818 |

### Fused kernel capacity

At 941d323f8f0, .0193 device h. Wide short 553 scored positions mean KL .00007765, p95 .00008551, 100% top-1. Decode at 16 rows failed before launch on program memory capacity, 133824 B required vs 130144 B. Code bytes BRISC 30444, NCRISC 11204, TRISC0/1/2 18448/31060/40568. The FP32 history diagnostic has the smaller six-tile CB13 and about 56 KiB of headroom from the previous live allocation limit. Move 40 KiB to kernel configuration using worker_l1_size 1328 KiB for that path alone. No additional operations or extra traffic. Retired only the two queued duplicates at 479fa263286 and 46ff1fcc95d before launch. The first rerun uses the local four-way sums and new router. Estimate .023 h integration and .07 h device.

### Isolated corrected projection and joint experts

At 62e24eef764 (.00375 h on device), all five four-way partial sum cases passed the unchanged limit of 4 × 10⁻⁶. Local reuse is bit-identical to streamed masks for 1,433,600 values. At visit 0 summation error improved from 7.55 to 1.18 parts per million. Median time saved 149 µs per standalone projection, or 7.16 ms of potential across 48 visits before overlap. The streamed and local tests use the same tile-major and lane-minor order.

| Visit | Standard µs | Expanded µs | Local µs | Error ppm | Gain error ppm | Orthogonal ppm |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 50.574 | 231.714 | 82.845 | 1.178 | -0.308 | 1.137 |
| 5 | 51.849 | 232.378 | 82.457 | 1.124 | -0.487 | 1.013 |
| 18 | 50.079 | 232.285 | 83.576 | 0.997 | -0.201 | 0.976 |
| 23 | 50.139 | 232.885 | 83.693 | 1.012 | -0.273 | 0.975 |
| 47 | 50.478 | 233.625 | 83.121 | 1.387 | -0.123 | 1.382 |

The ordinary half GEMM limit in a4228656915 remains a failure. ce7f0611bd7 passed the separate masked microtest at 6.1 × 10⁻⁸ relative for eight terms and 1.7 × 10⁻⁷ for 32 terms. Expert trials at f7b2cd68287 (.0193 h) matched all tested routes and partial outputs in the optimized probe vs its control. Reusing masks, pairing gate and up, and overlapping producer work brought 2048 rows from 56.17/56.77 ms to 25.40/25.69 ms at visits 0/5. At visit 0 the same sequence improved 128 rows from 11.95 to 5.53 ms. Estimate about 1.46 s reduction per 2048 rows for the full model relative to uncached precision masks. Validate all 32K teacher-forced scores, exact suffix and resume, using these options with local QKV. Estimated .024 h integration and .07 h device. This is an offline precision control.

### Bound how long high precision is needed

The isolation measurement improves to 98.97% after using FP32 through visit 30 in the earlier paired input control at 6849cf90c25 and to 100% in the all-product control at 7c6557bab65. This suggests a direct speed test. Keep whole blocks of six visits in the higher precision arithmetic, then use the faster arithmetic for the rest. Choose the same visits for all rows and prompts, retaining all branches, convolution taps and messages. Do not alter token-dependent routing or the scoring mask. Evaluate 0/18/24/30/36/42/48 as diagnostic endpoints before changing any serving code. At 30 visits the maximum reduction in extra cache storage for 9232 pages is 3.38 GiB. Replacing the final 18 corrected expert projections at 2048 rows with the ordinary path could save roughly 0.37 s per chunk (25.4−4.8 ms per visit). The attention work saved will depend on global positions. Estimate .10 h tooling and .06 h device.

At 52eaec8459c (.0398 h device) the router partials alone left 4641 changed sets and the same single isolated flip at visit 22 position 692. The earliest changed set in the full run was still at visit 9. Retain this as a controlled variable for the local projection comparison. Isolate the decline in late visits by switching physical banks and attention cache together. Each independent cold replay uses real teacher-forced IDs. Require every earlier choice to match the most precise schedule bitwise, and every choice and logit on full restoration. Timings here are eager and exclude the head, for diagnosis only.

| FP32 through first N visits | Changed sets after N | Mean KL | KL p95 | Top-1 % | Prompt top-1 % | Generated top-1 % |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 4641 | 0.1265053 | 0.3982929 | 92.40 | 91.89 | 100.00 |
| 1 | 4651 | 0.1265081 | 0.3981861 | 92.31 | 91.79 | 100.00 |
| 3 | 4631 | 0.1323448 | 0.4035296 | 92.40 | 91.89 | 100.00 |
| 6 | 2992 | 0.0742498 | 0.2022270 | 94.37 | 93.99 | 100.00 |
| 12 | 2719 | 0.0703215 | 0.1776150 | 95.87 | 95.60 | 100.00 |
| 18 | 80 | 0.0006567 | 0.0000612 | 99.62 | 99.60 | 100.00 |
| 24 | 387 | 0.0033618 | 0.0060458 | 99.16 | 99.10 | 100.00 |
| 30 | 0 | 0.0000048 | 0.0000175 | 100.00 | 100.00 | 100.00 |
| 36 | 0 | 0.0000048 | 0.0000176 | 100.00 | 100.00 | 100.00 |
| 42 | 0 | 0.0000048 | 0.0000172 | 100.00 | 100.00 | 100.00 |
| 48 | 0 | 0.0000049 | 0.0000174 | 100.00 | 100.00 | 100.00 |

### Independent branches after memory correction

At b7f509c53d0 (.0363 h), both fixtures passed wide vs narrow on every logit and all 48 expert sets per token. All 16 separately writable branches also matched B1, including a nontrivial common prefix. Capture and warmup use the production trace allocation guard. Measured medians include vocabulary projection. Useful B1 DRAM floors count both terms of KV, the FP32 convolution history, and exclude multiply-read operands.

| Fixture | Scored | Mean KL | p95 | Top-1 | Prompt length / padded | Prompt ms | Decode prefix | B1 ms / floor ms | B16 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Short | 553 | .00000409 | .00000828 | 100% | 579 / 608 | 1543.60 | 512 | 49.8291 / 5.0949 | 180.5520 |
| SWE first | 1066 | .134326 | .402894 | 92.31% | 1066 / 1088 | 2460.44 | 1024 | 49.9323 / 5.1930 | 191.0545 |

The projection fix helps ordinary reasoning and leaves the unstable SWE choices. Next reduce the 72 K tile expert inputs in groups of eight (W13) and nine (W2). Each merge costs a tile add and clear, up to 18 such pairs for W13 and eight for W2, vs 1728 main matrix tile products at one wave. Preserve 15 additional activation tail bits in transport. Include explicit first changed expert positions and measure per-visit errors and gain on the wide replay. Estimate .05 h implementation, .045 h device.

### Grouping the eight product instructions

At 62e24eef764 local QKV with one 32-row term took 83.1 µs median per projection. Each worker's 576 HiFi4 tile products cost 27.31 µs at peak plus three add instructions over FP32 tiles. The read floor for 70 ordinary matrices of 72 BF16 tiles is 20.16 µs. The approximately 56 µs of scope to reduce per visit would be 2.69 ms across the model. First test the effect of handing the entire group to the arithmetic unit at once. The in-tree matmul_block_k assumes advancing tiles of A. For this case retain its state tracking and Blackhole throttling but unpack a stationary input tile and all eight successive weight tiles. The second variation tests the existing decoder bank sizes, increasing mask slots from two to three and the block per weight address handoff from eight to 24 tiles. PACK already overlaps UNPACK between handoffs. Verify both against every result from the streamed and current local controls at each of five visits. Estimate .06 h and .006 h device.

All three offline TRISC builds passed with the stationary input and three slots enabled. At d21bd758d99 the attention probe measured 1.22–1.49 ppm mean context error over the final 32 queries up through 64 pages. QK and PV each contributed about 1 ppm or less. At 256 pages both RVV products together still left 4.8 ppm. Check the length scale separately before considering another product change.

### Higher precision continuation

At 250b908cb56 (.0414 device h) on the corrected local four-way schedule with expert mask reuse, 128 rows took .345122 s (0.570% useful FPU), 4096 took 5.488015 s (1.220%), 32768 took 53.140468 s (1.157%). For 128 rows this is 228.5 ms below the observed wide expert-only latency projected from the initial 11.95 ms at visit 0 across 48 visits, before including other stages. First 384 serial teacher steps after prefill took 12.017 s including host validation (~31.2 ms/step). Last logits of cold and resumed continuations matched every bit of serial replay. Agreement with FP32 still fails, in particular on the first complete position bucket.

| Position | Scored | Mean KL | p95 | Top-1 % |
|---|---:|---:|---:|---:|
| 32767 | 1 | .064077 | .064077 | 100 |
| 32768–32895 | 128 | .047785 | .181205 | 89.84 |
| 32896–33023 | 128 | .001392 | .006633 | 98.44 |
| 33024–33151 | 127 | .002985 | .010144 | 97.64 |
| 33152–33279 | 52 | .001745 | .007706 | 98.08 |
| All | 436 | .015662 | .048737 | 95.64 |

Extend the stored-history intervention to the corrected two-half layout, and measure per-visit error and propagated route changes. The first suffix row's logit comes from the original prefill. Retain it in all comparisons. Estimate .06 h code, .07 h device.

CPU layout tests checked the signed residual, high and low order, all four shards, page boundaries, invalid configuration and exact reconstruction of 1, 127, 128, 129, 256 and 1023 rows. Each observed page is compared with its original FP32 history before replacement. Keep the cache checksum and final restoration test on the full tensor.

### Precision over fixed visit ranges

At b52c14e47dd (.0403 device h) every first segment retained exactly the routes of the full-precision device schedule. The final restoration recovered every logit and route on both fixtures. These eager seconds exclude final projection, and include host dispatch. Do not use as traced measurements. Boundaries are fixed across all inputs. At visit 9 the first changed set on the SWE fixture predates every nonzero switch under test, limiting the attainable improvement. The 30-visit and shorter switches are also distinguishable from full precision on the short fixture. No defaults changed.

| Fixture | Precise visits | Eager s | Changed sets | Mean KL | p95 | Top-1 % |
|---|---:|---:|---:|---:|---:|---:|
| agent_first | 48 | 1.54074 | 4630 | 0.13432608 | 0.40289351 | 92.308 |
| agent_first | 0 | 0.78027 | 14248 | 0.39666973 | 2.23020008 | 83.302 |
| agent_first | 18 | 0.77717 | 5111 | 0.12072427 | 0.44981517 | 91.651 |
| agent_first | 24 | 0.98036 | 4876 | 0.13190939 | 0.39320633 | 92.214 |
| agent_first | 30 | 1.10745 | 4729 | 0.13366120 | 0.40505211 | 91.651 |
| agent_first | 36 | 1.26495 | 4679 | 0.13474668 | 0.42810159 | 92.214 |
| agent_first | 42 | 1.42891 | 4639 | 0.13415519 | 0.40341615 | 92.308 |
| agent_first | 48 | 1.53838 | 4630 | 0.13432608 | 0.40289351 | 92.308 |
| short | 48 | 0.93958 | 1 | 0.00000409 | 0.00000828 | 100.000 |
| short | 0 | 0.72688 | 3959 | 0.01138037 | 0.02231574 | 97.649 |
| short | 18 | 0.74357 | 696 | 0.00103452 | 0.00432070 | 99.277 |
| short | 24 | 0.75538 | 407 | 0.00101203 | 0.00288918 | 99.458 |
| short | 30 | 0.72218 | 212 | 0.00033698 | 0.00070912 | 99.819 |
| short | 36 | 0.76258 | 61 | 0.00025273 | 0.00028495 | 100.000 |
| short | 42 | 0.87258 | 6 | 0.00003789 | 0.00001156 | 100.000 |
| short | 48 | 0.95845 | 1 | 0.00000409 | 0.00000828 | 100.000 |

At 7a51c055251 (.0133 h) distributed row changes matched all 24 rank and trace comparisons. Grouped coefficients, face operations and gate scheduling lowered the 2048-row visit 18 front / post mix from 3886.19 / 1203.67 to 3210.65 / 1017.53 µs. Scope is about 20 ms across 24 controlled visits. Use the dynamic traced measurement to choose further work. For the 512K allocation measure all stages at 128, 4K and 32K now with the same arithmetic and expert schedule as 250b908cb56. This also tests the actual timing ceiling of a run of the full length. Estimate .09 device h, including a second instrumentation pass and B16 branches.

### Activation correction independent of partial sums

At 55e2fca9511 (.0056 h) the isolated expert partial sum variant failed its first B1 result with relative error 63.43, gain 62.66 vs 1.0 and routing error 1.19 × 10⁻⁷. The control with ordinary accumulation passed. At that point the integrated arithmetic probe was already running. Reject this implementation of short expert sums. Keep the same accuracy limits. Run the activation correction separately on the original accumulation order, keeping earlier QKV and router improvements. Estimate .012 h submission and .045 device h. The post-activation BF16 pair contributes about two ppm of input error, of interest against errors of a few ppm from prior projections.

### Score margin attribution

At f391aadb2a8 (.0149 h device) the first residual was within 4.39 ppm median on short inputs but the failed expert summation caused 2.00 relative error after experts. At 27,210 changed selections the run scored KL 13.0072/21.6495 and 2.17% top-1, and repeated last logits differed in all 200,058 entries. Reject. At 6f68266469d (.0049 h) all 20 output checks matched the streamed control. Median times for two slots, grouped instructions, three slots at 24 tiles per handoff, and both were 84.54, 83.30, 96.98, and 97.26 µs. The instruction result is within variation. Use the two-slot schedule in subsequent trials where possible.

At 686998fe238 (.0074 h) 39/39 exact local WO and controller checks, 23,986,176 values. WO B16 82.90 → 41.54 µs, down 43.62 → 41.41 µs, up 42.41 → 27.47 µs. Estimated narrow savings 1.99 ms for WO and up to .36 ms for each controlled projection type, before overlap. At 9133f0bb0e7 the Q28 length scale reduced pre-gating error from 4.61 to 1.98 ppm at 32K. The speed helper rejected five replays. Do not infer its cost yet.

To locate the early route change, differentiate the FP32 gap between the eighth and ninth scores on the unperturbed trajectory, holding prior selections fixed. Use the first changed expert pair in the measured device run, zero-based visit 9 position 300. Replay one layer at a time from saved tensors including residual blocks. Require exact reproduction of the original CPU outputs. The independent gradients at each residual, normalized router input and output enable a signed, first-order attribution using device errors measured with upstream states restored. Estimate .12 h tooling, .06 h CPU, .03 h device. This diagnostic does not alter the model or scoring.

The four-thread CPU replay had 26 unequal entries out of 136448 router scores, maximum absolute difference 2.98 × 10⁻⁸. The saved CPU references for this sequence used five threads. Matching that count recovered the exact target scores, residuals and MLP inputs across all ten visits, and all nine intervening outputs. FP32 differentiation took 72.01 s (.0200 CPU h). At visit 9 position 300 the eighth and ninth biased scores are separated by 1.0281801 × 10⁻⁶. The norm of the derivative at the input to that layer is .12424, and .02742 at the embedding after propagating through all saved blocks. Future positions have exactly zero derivative. Verify the device's local error terms by restoring the input, attention residual, then the two-word MLP operand. Keep a natural run on each side to detect failed restoration. Compare the linear prediction with a full CPU router on the measured TT inputs. Estimate .04 device h.

### History correction with paired half words

9be56029506 (.0768 device h) restored all logits exactly. Every intervention included the original first logit at position 32767. Changed sets are counted on the 461 additional rows vs FP32.

| Replaced from FP32 | Changed expert sets | First changed visit / row in continuation | Mean KL | p95 | Top-1 % |
|---|---:|---:|---:|---:|---:|
| None | 2676 | 12 / 107 | .01566169 | .04873696 | 95.64 |
| Local | 2022 | 12 / 107 | .00459634 | .01634022 | 96.79 |
| Global | 2476 | 13 / 117 | .01498351 | .04119664 | 96.10 |
| Both | 344 | 24 / 337 | .00078564 | .00079558 | 98.85 |

The stored words themselves introduced ~0.16 ppm of K/V relative error on the FP32 input. By the first global visit 5, median actual K/V errors were 5.72/6.26 ppm but nine keys and thirteen values already exceeded 1%, starting near position 2858. At global visit 11 the corresponding counts were 1263 and 1602, median 140/188 ppm. At visit 17, counts 16273 and 19383. The precision of the historical activations matters more than the encoding. Retain the actual prefix states and margins using the same eight-thread fp32 run, and check exact equality to the prior reference on the suffix, all K/V histories and all logits. Estimate .04 h tooling, .50 h CPU from the 1209 s isolated reference plus shared bandwidth and about 44 GiB on disk.

### Long position scaling with route recording

The 32K CPU replay is in progress. At visit 0 alone, five rows have a gap under 2 × 10⁻⁶ between selected and excluded scores, with minimum 5.07 × 10⁻⁷. Trace the complete set of choices for every 2048-row chunk, using the existing per-visit route recorder. This adds 48 × 2048 × 128 = 12 MiB of writes per chip per chunk with an ideal write cost of 24.6 µs at 512 GB/s, plus separate readback. The trace is for diagnosis. Compare recorded and ordinary terminal logits before continuing. Apply the Q28 tau control on the same precise path, using both narrow and wide kernels. This calculation only changes full attention beyond 8192 and has no additional KV reads. Estimate .08 h tooling and .055 device h.

Started full FP32 record at 23:22:10 (estimate .75 h CPU). Require exact reproduction of every saved suffix, retained history and final output. Compare all 1,572,864 sets of eight experts through 32K across all four ranks with precise position scaling, checking last logits against the ordinary trace-free chunk and forced decode against prefill. Estimated .06 h device and .07 h tooling. At 546afce8913 the precise operand schedule without this change ran 27.63 ms at B1 or 22.47% of its own floor, a 16.63 ms regression versus the fast run. The floor increased by only .61 ms, leaving at least 16 ms of additional overhead to investigate.

### Precision cost on real history

546afce8913 (.0691 device h). Same paired history, masked expert, expanded output and controller and streamed masked QKV arithmetic as the continuation. The hybrid pool held 5136 physical pages per bank at context capacity 524288. After trace capture, 5,395,621,888 bytes were free per rank, largest contiguous block 5,385,079,808. The shared row and the last prefill row matched independent decode exactly at all three lengths. Decode stage entries are observed, DRAM floor and difference, in µs. Stage observations use the device clocks apportioned to the step with vocabulary projection and remaining overhead in the final column.

| Batch | Prefix | Step ms | DRAM ms | Utilization |
|---:|---:|---:|---:|---:|
| 1 | 128 | 23.4397 | 5.0212 | 21.42% |
| 1 | 4,096 | 24.5015 | 5.2913 | 21.60% |
| 1 | 32,768 | 27.6296 | 6.2088 | 22.47% |
| 16 | 128 | 134.5551 | 15.6551 | 11.63% |
| 16 | 4,096 | 150.1849 | 19.7757 | 13.17% |
| 16 | 32,768 | 187.5421 | 32.7529 | 17.46% |

| Batch | Prefix | Block mixes + gates + QKV | Attention + O | Two TP sums, conv, barriers | Router + experts | Tail + remaining |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 128 | 7906 / 1157 / 6749 | 6780 / 367 / 6413 | 1267 / 6 / 1261 | 6679 / 3041 / 3637 | 809 / 450 / 359 |
| 1 | 4,096 | 7917 / 1157 / 6760 | 7890 / 637 / 7253 | 1238 / 6 / 1232 | 6682 / 3041 / 3641 | 775 / 450 / 325 |
| 1 | 32,768 | 7909 / 1157 / 6752 | 10984 / 1554 / 9430 | 1248 / 6 / 1242 | 6679 / 3041 / 3638 | 809 / 450 / 359 |
| 16 | 128 | 13949 / 1157 / 12792 | 10030 / 735 / 9295 | 4412 / 92 / 4320 | 105267 / 13220 / 92047 | 897 / 450 / 447 |
| 16 | 4,096 | 13950 / 1157 / 12793 | 27251 / 5058 / 22193 | 4153 / 92 / 4060 | 103993 / 13018 / 90975 | 838 / 450 / 388 |
| 16 | 32,768 | 13954 / 1157 / 12797 | 77128 / 19738 / 57390 | 4180 / 92 / 4088 | 91187 / 11315 / 79872 | 1093 / 450 / 643 |

Prefill stage clocks include instrumented full replays and the next 2048 rows in isolation. The gap is against the larger of DRAM and FPU floors.

### Tokens 0 + 128

Uninstrumented 0.343681 s, 0.572% useful FPU utilization. The second replay took 0.342503 s, with 0.339928 s between stage clocks. Maximum marker 1.436 µs. Maximum rank spread 0.2746 ms.

| Part | Observed ms | FPU ms | DRAM ms | Gap ms |
|---|---:|---:|---:|---:|
| experts | 231.7318 | 1.3107 | 34.3649 | 197.3669 |
| front_qkv | 49.4334 | 0.4723 | 1.5787 | 47.8547 |
| attention | 24.7007 | 0.0159 | 0.1111 | 24.5896 |
| mlp_mix | 12.4318 | 0.0238 | 0.5551 | 11.8767 |
| project | 10.1869 | 0.1430 | 0.3686 | 9.8182 |
| mlp_tp_conv | 5.4029 | 0.0000 | 0.2246 | 5.1783 |
| attn_tp_conv | 5.3518 | 0.0000 | 0.2062 | 5.1456 |
| other | 0.6885 | 0.0015 | 0.4513 | 0.2372 |

### Tokens 0 + 4,096

Uninstrumented 5.490131 s, 1.220% useful FPU utilization. The second replay took 5.484558 s, with 5.459330 s between stage clocks. Maximum marker 1.448 µs. Maximum rank spread 0.8512 ms.

| Part | Observed ms | FPU ms | DRAM ms | Gap ms |
|---|---:|---:|---:|---:|
| experts | 2447.6358 | 41.9430 | 83.2372 | 2364.3986 |
| front_qkv | 1264.7143 | 15.1130 | 17.5343 | 1247.1800 |
| attention | 970.8732 | 4.5763 | 3.6777 | 966.2968 |
| mlp_mix | 271.3188 | 0.7626 | 16.0402 | 255.2786 |
| project | 198.4846 | 4.5756 | 1.8432 | 193.9090 |
| mlp_tp_conv | 152.6853 | 0.0000 | 7.0874 | 145.5979 |
| attn_tp_conv | 151.3874 | 0.0000 | 6.4976 | 144.8898 |
| other | 2.2308 | 0.0015 | 0.9372 | 1.2936 |

### Tokens 4,096 + 2,048

Uninstrumented 2.868438 s, 1.210% useful FPU utilization. The second replay took 2.867452 s, with 2.855288 s between stage clocks. Maximum marker 1.436 µs. Maximum rank spread 0.6330 ms.

| Part | Observed ms | FPU ms | DRAM ms | Gap ms |
|---|---:|---:|---:|---:|
| experts | 1218.2551 | 20.9715 | 38.4654 | 1179.7897 |
| front_qkv | 632.1767 | 7.5565 | 8.7671 | 623.4095 |
| attention | 616.9270 | 3.5166 | 2.0193 | 613.4104 |
| mlp_mix | 135.6521 | 0.3813 | 8.0201 | 127.6321 |
| project | 99.2527 | 2.2878 | 0.9216 | 96.9649 |
| mlp_tp_conv | 76.1730 | 0.0000 | 3.5450 | 72.6280 |
| attn_tp_conv | 75.7364 | 0.0000 | 3.2501 | 72.4863 |
| other | 1.1151 | 0.0015 | 0.4686 | 0.6465 |

### Tokens 0 + 32,768

Uninstrumented 53.122742 s, 1.157% useful FPU utilization. The second replay took 53.085190 s, with 52.885352 s between stage clocks. Maximum marker 1.530 µs. Maximum rank spread 1.4934 ms.

| Part | Observed ms | FPU ms | DRAM ms | Gap ms |
|---|---:|---:|---:|---:|
| experts | 19414.0883 | 335.5443 | 604.4515 | 18809.6368 |
| attention | 17142.6046 | 115.4947 | 37.9112 | 17027.1099 |
| front_qkv | 10118.5389 | 120.9040 | 140.2741 | 9978.2648 |
| mlp_mix | 2170.9269 | 6.1008 | 128.3213 | 2042.6056 |
| project | 1587.9209 | 36.6048 | 14.7456 | 1551.3161 |
| mlp_tp_conv | 1220.8384 | 0.0000 | 56.7173 | 1164.1212 |
| attn_tp_conv | 1212.5890 | 0.0000 | 51.9987 | 1160.5903 |
| other | 17.8452 | 0.0015 | 7.4978 | 10.3474 |

### Tokens 32,768 + 2,048

Uninstrumented 4.050756 s, 1.091% useful FPU utilization. The second replay took 4.050966 s, with 4.037989 s between stage clocks. Maximum marker 1.461 µs. Maximum rank spread 0.5137 ms.

| Part | Observed ms | FPU ms | DRAM ms | Gap ms |
|---|---:|---:|---:|---:|
| attention | 1776.3365 | 13.0067 | 2.9368 | 1763.3298 |
| experts | 1240.0554 | 20.9715 | 46.8402 | 1193.2153 |
| front_qkv | 632.5333 | 7.5565 | 8.7671 | 623.7662 |
| mlp_mix | 135.8031 | 0.3813 | 8.0201 | 127.7830 |
| project | 99.2362 | 2.2878 | 0.9216 | 96.9483 |
| mlp_tp_conv | 76.7977 | 0.0000 | 3.5450 | 73.2527 |
| attn_tp_conv | 76.1118 | 0.0000 | 3.2501 | 72.8618 |
| other | 1.1152 | 0.0015 | 0.4686 | 0.6466 |

### Scaled projection precision

At 9ff3e61f9a2 the extra W2 activation bits gave 100% top-1 on 553 short positions but 142 route differences, KL mean .00007394, p95 .00004727. On 1066 positions from the first SWE request, 4570 route sets differed starting at visit 9, position 300. KL mean .135076, p95 .435701 and 92.40% top-1. This leaves the same early defect. B1/B16 took 24.14/170.06 ms at 512. Hold off adopting the extra activation work.

Test fixed power-of-two scaling inside the 8-way dense schedule. The maximum RMS gain times sqrt(2304) was 648 across all 24 layers, maximum |QKV weight| .89844. Scale the leading term by 64, residual by 65536, weight by 32768. Thus the largest possible leading input is at most 41472 and its absolute rounding error before scaling back at most 16. The required product count, weight traffic, input bytes and mask scratch are unchanged with both terms masked. A single pass over the lower term instead of eight could save 7/16 of the matrix work on wide inputs but would require repacking the narrow input. Measure both errors. Estimate .05 h tooling and .01 h hardware. Record full-prefix differences at the same time as reference visits become available.

Integrate the scaled projection as an explicit test option on the original local-mask schedule. Estimate .13 h to implement, .06 h device. Reuse the 16-bit activation and weight storage. Preserve 32-bit accumulation and weight format in every other stage. Measure prefill, B1 and B16 costs against b7f509c53d0 and the updated scheduling control. Test replay, deactivation of the scale for all other products, route sets and logits. At 9ff3e61f9a2 (.0461 h), B1/B16 at 1024 were 24.214/180.154 ms and the 1066-token prefill took 1.7961 s. Every separate branch and prompt logit was exact against the same arithmetic. At 7a51c055251 the 16-row diagnostic exceeded the larger worker allocation's 130144-byte text limit by 96 bytes. A 1328 KiB worker allocation leaves another 40960 bytes for kernel text on the paired path.

### Paired attention schedule

Native checks on the scaled QKV change at 0abc7809b6e passed all six wide and narrow TRISCs after supplying the full polynomial and low relative projection flags to the standalone compiler. Keep the hardware test queued. At 895c4e8b9bc (.0394 device h) nine scheduling choices retained identical attention outputs on both local and global visits after 32K with 512 new queries. Best enabled cached operand masks, pipelined loads and stores, register conversion and exponential, hardware loops, double buffering and relative profile reuse. Measured local 2.300 → 1.348 ms, global 43.366 → 16.968 ms. Applying .586–.391 time ratios to the previous 17.14 s total for attention gives 7.1–10.4 s potential savings for the 32K prefill. Add dynamic prefill checks at the first and last 2048 rows, all ranks and block outputs, assignments and final logit, with the original scheduling and Q28. Estimate .045 h tooling, .07 h hardware.

### Error propagation on the first SWE request

At ca69da43d6f (.0216 h), replaying FP32 routing on the actual normalized input at visit 9 position 300 changed the margin from +1.02818 to −1.28150 millionths. At that input the linearized margin was −1.32967, and with each layer independently restored the sum predicted −.84746. The router itself retained the FP32 expert when the layer started from the original input. The error has built up by then. The complete final state and all assignments were bitwise reproduced after removing the interventions. Separate the contributions from just rounding normalized Q, K and V inputs, the gated context and expert input in the FP32 reference. Use the same derivative and correct normalization, testing paired BF16 and scaled binary16 without the device matrix products. Estimate .04 h tool and .02 h CPU.

All numbers in millionths of the score gap. The last column of terms includes only MLP input rounding at the target visit, and the expert branch including activation rounding on previous visits. Contributions are first-order estimates around identical FP32 inputs.

| Visit | Attention branch | MLP mix | Experts or rounding | Total |
|---:|---:|---:|---:|---:|
| 0 | -0.10517 | -0.00522 | -0.10030 | -0.21068 |
| 1 | -0.11878 | +0.00465 | -0.14931 | -0.26344 |
| 2 | -0.18844 | -0.01505 | -0.08874 | -0.29223 |
| 3 | -0.14076 | -0.00270 | -0.09920 | -0.24266 |
| 4 | -0.13699 | +0.01218 | -0.17719 | -0.30200 |
| 5 | -0.09314 | -0.00196 | -0.03092 | -0.12603 |
| 6 | -0.04176 | -0.01586 | -0.12726 | -0.18488 |
| 7 | -0.42172 | +0.07698 | -0.16373 | -0.50847 |
| 8 | +0.10728 | -0.09550 | +0.21334 | +0.22511 |
| 9 | +0.21213 | -0.43716 | +0.25381 | +0.02877 |

Rounding paired BF16 activations at the unperturbed values gives shifts of −.20458, +.00810, +.10484, +.26505 and +.29932 millionths for Q, K, V, gated context and expert input respectively. The sum is **+.47272**, opposite the measured shift. Scaled binary16 reduces the combined rounding estimate to +.00824. CPU .00762 h. The negative contributions from both branches in the first eight visits merit checking each operation, in particular shared operations such as TP and residual convolution. Save projections, gated context, both rank sums before exchange and both residuals, with inputs restored at exactly the same sites. Require all original checks and all rank tensors finite. Estimate .04 h tooling, .035 h device, .03 h CPU.

### Earliest divergences over 32K

At ef449ab7507 (.0539 device h) Q28 scaling and full-prefix recording took 53.123 s prefill excluding record reads. Four ranks selected identical ordered lists, with identical terminal logits after uninstrumented replay. Teacher forcing, full-suffix prefill and resumed suffix still agree exactly. KL mean .016539, p95 .060063 and top-1 96.10% vs .015662 / .048737 / 95.64%. The first complete bucket (32768–32895) scores .048757 / .188319 / 90.63%. Remains outside bounds. The first changed choice was at position 11220 in the first visit, with .50664 millionths between #8 and #9. The next four changes at visit 2 were at 12070, 14051, 26382 and 26590. The first of these was 850 tokens after the previous change and had a much larger margin of 27.17 millionths. The change at 2858 that already affects the first global keys started at visit 4. Through visit 17, 14047 of 589824 sets differed and 7033 positions had changed at least once.

At 8a9b7287d34 (.0052 device h) scaled input term reconstruction reduced relative error from 2.42–2.62 ppm to .043–.045 ppm. Largest weight error .000026 ppm. After matrix multiplication and FP32 addition of eight independent results on visits 0/5/18/47, paired BF16 errors were 1.461/1.571/1.375/1.670 ppm, scaled binary16 errors 1.593/1.650/1.459/1.798 ppm. The residual alone can use an ordinary matrix product with <.001 ppm change in the norm of the error on the scaled schedule. Keep both terms masked for the integrated four-way test to match narrow.

Next test uses 4 or 8 independent partials with 6 through 10 leading fraction bits. With 6 bits on the left, a two-phase product might be exact. At 576 tiles per worker this reduces the high-term floor from 27.31 to 13.65 µs and leaves the 20.16 µs shared weight read floor. Estimate .06 h implementation, .015 h device. Activation rounding and accumulation may move oppositely. Check the whole projection against double using the unchanged inputs. The saved-gradient replay for within-layer attribution matched all ten attention outputs, residuals and MLP inputs in FP32 in .007 h before loading any device errors.

### Router work distribution

At 0abc7809b6e (.0449 h) both paths and all independent trials agreed on every route and logit. The 579-token prefill took .93173 s and B1/B16 at 512 took 23.90/135.47 ms. The first SWE request took 1.5610 s prompt and 23.99/144.10 ms decode at 1024. KL short .00000409/.00000821, 100% top-1, one changed set. Agent request .121749/.355792, 92.87%, 4332 changed sets starting at (9,300). Keep the scaled version diagnostic only. At d37fc57c935 (.0156 h) local WO and controllers passed narrow vs wide outputs on visits 18, 23, 0 and 47 with 1328 KiB of worker L1.

For B1 at 32K, expert work including routing at 546afce8913 costs 6679 µs against 3041 µs floor. Four workers each consume 576 BF16 tiles, 1.18 MB per visit after expansion. The useful router bandwidth floor is only 1.15 µs for four ordinary stripes, while even the expanded DRAM floor is 9.22 µs and the existing four-worker FPU floor is 27.31 µs. Split among sixteen workers to cut the compute floor to 6.83 µs. Target .87 ms/step from the gap between matrix and expanded DRAM floors before extra synchronization, with room for a further gain from lower per-worker NoC load. Transmit each worker's one 4096-byte partial to its stripe owner. Reuse the empty schedule area, retain the exact high and low lane sums, add in the same order and use the same sigmoid. Check against the identical single-worker sums and FP32 across the five visits and both batch sizes. Estimate .10 h implementation and .02 h device.

### Capacity with local weight masks

Use the first 32768 real tokens, earlier intermediate lengths and private branches with an allocation for 786432 tokens. Each rank adds 2048 physical pages × 8 banks × (6144 raw bytes + 262144 KV + 55296 residual convolution bytes) = 5,301,600,256 bytes. With 5,395,621,888 free previously and 990,904,320 bytes recovered by dropping the redundant zeros from WO and controllers, projected headroom is 1,084,925,952 bytes before allocator effects. This capacity check precedes any run that actually fills the full allocation. Keep four-way partial sums and the Q28 length factor. Use the local WO and control schedule from d37fc57c935, faster validated stripe phases and the separate grouped TP reductions. Expected savings at B1 of order 2 ms WO and .5 ms controller, up to 27% of the 12.29 s front/mix prefill time at 32K. Estimate .05 h setup, .09 h device.

At ecf3a420b14 (.0484 h) the 12-option attention combination passed 32768 + 512 at 13.77 ms global, 1.082 ms local. It failed one-row checks at pages 64/65/128/256/8192 and the 32765 + 2039 resumed case for both global and local attention. Leave off. At ef449ab7507 the expert partial-sum experiment with a new accumulator per W2 expert had gain 59.95 at visit zero. Keep that off too. The new 16-worker router uses a different buffer and keeps the expert math unchanged.

#### Full 32K comparison and precision schedule

80055fa6564 took 0.0575 device hours. With the pipelined wide attention schedule 128, 4096 and 32768 tokens took 0.342782, 5.047565 and 43.79336 s (0.574%, 1.327%, 1.404% FPU). Saved 9.33 s at 32K against 7.1–10.4 predicted. All 1,572,864 ordered expert sets match ef449ab7507, with all 20 block × rank tensors equal bitwise in both the first and last 2048 prompt rows. Teacher-forced, cold and resumed logits also match the previous run exactly. Awaiting narrow and unaligned comparisons before promotion.

bfa10633580 (0.023 device h) decomposed the first SWE margin change using local errors with restored FP32 inputs and the reference gradient. Signed parts in millionths are QKV −0.1813, context −0.0402, output projection −1.1098, attention residual −0.0038, experts −0.7337, MLP residual +0.0104 and final mixture +0.1355. Concentrate on the two large products before spending on other components. Try the first four whole banks with high arithmetic, retaining FP32 history and the high router throughout, 0.07 h tooling and 0.06 h hardware estimated. Prior 24-visit short top-1 simulation was 99.46%. Forecast half the high arithmetic penalty removed and 4.508 GiB per rank saved for a 1M pool.

#### Sign of the projection error

Measured the error relative to the exact FP64 product on the actual stored inputs and BF16 weights, with the same comparison on the reference's original inputs. At visits 0 through 3 the projection mean errors were all positive, +3.638, +3.677, +3.929, +3.790 ppm of output RMS. Overall RMS relative errors 4.354, 4.282, 4.501, 4.289 ppm. CPU means <0.001 ppm in magnitude, RMS 0.242–0.257 ppm. The complete expert result also has a large positive component (+2.455, +2.521 and +2.439 ppm in the first three visits). This direction predicts a negative shift in the sensitive margin via the derivative. CPU analysis 0.013 h.

Sign trial, estimate 0.06 agent h and 0.05 device h. Multiply each odd TP rank's WO and W2 shards by −1 on upload. Replace the first two adds with subtraction, leaving the tree, mathematical product and DRAM floor unchanged. No extra multiply or synchronization in a forward pass. Equal directional bias would cancel. The visit 1 projection would have 2.194 ppm scatter left if that were the only change. Expect near-neutral speed and a smaller signed error. Check both ordinary and vector summation, wide against decode and against FP32. The active dense path uses local masks and four partial accumulators, which can also reduce the original expanded-bank bias.

#### High and low projection terms

At bec9b4b46c3 (.0061 h), QKV RMS errors in ppm against FP64 from the original FP32 inputs were as follows. Four vs eight denotes independent accumulation groups, not the number of masked lanes (eight throughout).

| Visit | 10 fraction bits, four | 6 bits, four | 6 bits, eight | Four, high HiFi4 / HiFi2 µs |
|---:|---:|---:|---:|---:|
| 0 | 3.142 | .664 | .433 | 83.82 / 84.06 |
| 5 | 3.112 | .666 | .474 | 82.58 / 82.57 |
| 18 | 2.798 | .576 | .395 | 82.72 / 83.03 |
| 47 | 3.466 | .782 | .483 | 83.51 / 82.57 |

The six-bit HiFi2 high products were bitwise identical for both group counts. The saved 13.65 µs of matrix arithmetic did not shorten the critical path, so leave HiFi4 on. Try this split in the existing four-group kernels, using a single RNE step to prevent double rounding. Scale the low word by 8192 here (65536 in the microfixture) to cover any residual up to 4 given the 648 normalized activation bound. The high-product scale stays 2²¹ and the low product scale becomes 2²⁸. Expect QKV error below one ppm on real activations and near-neutral speed. Budget .045 agent hours and .05 device hours. Compare to the other signed trial before adding any schedule improvements.

All six TRISC compilations for wide and decoder passed with opposite TP signs, six-bit leading operands and local controller, QKV and WO masks. Job 74228b32e23 (.0518 h) established bitwise equivalence for the nine-option wide schedule on individual rows through 1M by repeated pages, across B1 and B16, and on actual unaligned and resumed segments (32765+2039, 32768+2048) in both attention types. The combined experiment exited nonzero when two later diagnostic sets including the tiled bias operation diverged. Those sets remain excluded.

#### Multiple waves of expert work

2673ee67ab2 stopped on B16 visit zero (.0457 h to watchdog exit). For B1 all outputs matched and grouping cut scheduled time 35.14 to 16.85 µs and stage 471.69 to 454.08 µs, .85 ms extrapolated across 48 visits vs .87 ms predicted. Disallowed for serving until all tests pass. The unclean exit triggered the locked triage, process-group kill and board reset path. At B16 there are seven expert waves vs one at B1. CB49 was used by both the writer in routing and UNPACK in later waves. All 64 router workers across ranks stopped after pushing two activation tiles to CB46. All 224 other workers pushed three. All consumed exactly 144 tiles of CB47 and had 2 pushes and 1 pop on CB49. On the router workers this counts the initial routing transfer, so the second expert partial could not advance. Reuse the writer-only score queue for the initial transfer. Pack a full two-tile rotation to retain score offsets and leave CB49 with its single consumer for all waves. Same acceptance test, .04 agent and .04 device h estimated.

At the first 37 prefix visits a CPU router-only diagnostic took .039 h. On unchanged FP32 MLP inputs, computing the matrix in FP64 then sigmoid in FP32 changed three selections out of 1,229,473 (two at visit 7, one at visit 23). Rounding MLP inputs to a BF16 pair before this calculation changed six, compared to three with a scaled binary16 pair. Applying sigmoid in double then narrowing before adding bias gave the same counts. At v0 row 11220 the winning margin (millionths) was .5066 in FP32, .4321 using a double dot product and .3725 with BF16-paired activations. The isolated rounding did not cause that selection to change.

#### Contraction lanes in the token dimension

Estimate .075 agent h and .01 device h. One and two live tokens leave enough room in a 32-row tile to expand each token into two activation terms and eight disjoint K classes. A single multiply by the original matrix then yields the same eight independent sums per term as a wide kernel grouping by contraction index modulo eight. This changes summation order from the previous four K ranges. First require that row and destination groupings give identical sums with both BF16 and binary16, and check against the full FP64 product. The decoder projection FPU floor falls from 27.31 to 3.41 µs. With the same 20.16 µs DRAM floor the theoretical gap to the measured 83.1 µs is 62.94 µs per visit, or 3.02 ms across the model. The first probe uses prebuilt input tiles and measures the multiplication alone. Account for the row preparation and final reduction in the integrated test.

At 4096 tokens, 9d4659e9c54 spent 3.536 ms in QKV vs a useful bandwidth bound of .930 ms. With other costs fixed, reaching that bound would shorten 22.51 ms to 19.90 ms. Compare b5544ebef7e with the pipelined attention control over all 1,572,864 prefix positions × visits followed by the original 32K teacher-forced and resumed tests, contingent on the short and independent decode checks. Estimate .02 h analysis and .06 h device.

#### 786432 capacity and 32K timing at 9d4659e9c54

The larger hybrid pool left 1,082,271,744 B free per rank after capture, within 0.25% of the forecast (0.0693 device h). This run filled only 34816 positions. The B1 logits matched the first of 16 independent branches. The last cold row at each boundary also matched sequential decode, including after prefill restored the partially overwritten page. This trial deliberately retained the earlier attention schedule to measure the other changes. At B1 32K vs 546afce8913, 27.6296 to 25.6714 ms saved 1.9582 ms. Attention and output projection together saved 1.765 ms and TP 0.382 ms. The mixes and QKV regressed 0.193 ms. That falls short of the anticipated 2.5 ms net. At 32K prefill the two mix stages dropped 12.289 to 11.661 s (5.1% vs a 27% ceiling), while WO cost an additional 13.6 ms. Prefill overall took 51.3124 s vs 53.1227 s.

Below, stage triplets are measured, DRAM bound and excess in microseconds. Critical-path stage totals use unrounded times for arithmetic. Layers can overlap work internally. B1 32K spends 3.5361 ms on QKV, .3573 ms on clip, 7.5656 ms on attention and 1.2965 ms on WO.

| Batch | Prefix | Step ms | DRAM ms | Utilization |
|---:|---:|---:|---:|---:|
| 1 | 128 | 21.4364 | 5.0212 | 23.42% |
| 1 | 4,096 | 22.5110 | 5.2913 | 23.51% |
| 1 | 32,768 | 25.6714 | 6.2088 | 24.19% |
| 16 | 128 | 131.0894 | 15.5929 | 11.89% |
| 16 | 4,096 | 147.5717 | 19.7757 | 13.40% |
| 16 | 32,768 | 185.7921 | 32.7995 | 17.65% |

| Batch | Prefix | Block mixes + gates + QKV | Attention + O | Two TP sums, conv, barriers | Router + experts | Tail + remaining |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 128 | 8108 / 1157 / 6951 | 5026 / 367 / 4659 | 857 / 6 / 851 | 6694 / 3041 / 3652 | 752 / 450 / 302 |
| 1 | 4,096 | 8106 / 1157 / 6949 | 6084 / 637 / 5447 | 853 / 6 / 847 | 6691 / 3041 / 3650 | 777 / 450 / 327 |
| 1 | 32,768 | 8102 / 1157 / 6945 | 9219 / 1554 / 7665 | 866 / 6 / 860 | 6679 / 3041 / 3638 | 805 / 450 / 355 |
| 16 | 128 | 13263 / 1157 / 12106 | 8234 / 735 / 7498 | 3642 / 92 / 3550 | 105035 / 13158 / 91877 | 916 / 450 / 465 |
| 16 | 4,096 | 13296 / 1157 / 12140 | 25418 / 5058 / 20359 | 3526 / 92 / 3434 | 104238 / 13018 / 91220 | 1093 / 450 / 643 |
| 16 | 32,768 | 13250 / 1157 / 12093 | 75360 / 19738 / 55622 | 3851 / 92 / 3759 | 92346 / 11362 / 80984 | 985 / 450 / 535 |

### Tokens 0 + 128

Uninstrumented 0.332169 s, 0.592% useful FPU utilization. The second replay took 0.330740 s, with 0.328488 s between stage clocks. Maximum marker 1.455 µs. Maximum rank spread 0.2681 ms.

| Part | Observed ms | FPU ms | DRAM ms | Gap ms |
|---|---:|---:|---:|---:|
| experts | 231.8479 | 1.3107 | 34.3649 | 197.4830 |
| front_qkv | 45.6830 | 0.4723 | 1.5787 | 44.1044 |
| attention | 24.7038 | 0.0159 | 0.1111 | 24.5927 |
| mlp_mix | 10.0798 | 0.0238 | 0.5551 | 9.5246 |
| project | 7.7402 | 0.1430 | 0.3686 | 7.3715 |
| mlp_tp_conv | 3.9455 | 0.0000 | 0.2246 | 3.7209 |
| attn_tp_conv | 3.8003 | 0.0000 | 0.2062 | 3.5941 |
| other | 0.6871 | 0.0015 | 0.4513 | 0.2358 |

### Tokens 0 + 4,096

Uninstrumented 5.261574 s, 1.273% useful FPU utilization. The second replay took 5.257267 s, with 5.231440 s between stage clocks. Maximum marker 1.448 µs. Maximum rank spread 0.9983 ms.

| Part | Observed ms | FPU ms | DRAM ms | Gap ms |
|---|---:|---:|---:|---:|
| experts | 2448.8265 | 41.9430 | 83.2216 | 2365.6049 |
| front_qkv | 1197.3442 | 15.1130 | 17.5343 | 1179.8099 |
| attention | 970.8905 | 4.5763 | 3.6777 | 966.3141 |
| mlp_mix | 259.7861 | 0.7626 | 16.0402 | 243.7459 |
| project | 200.1656 | 4.5756 | 1.8432 | 195.5900 |
| mlp_tp_conv | 77.1796 | 0.0000 | 7.0874 | 70.0922 |
| attn_tp_conv | 75.0163 | 0.0000 | 6.4976 | 68.5188 |
| other | 2.2309 | 0.0015 | 0.9372 | 1.2937 |

### Tokens 4,096 + 2,048

Uninstrumented 2.755214 s, 1.260% useful FPU utilization. The second replay took 2.752657 s, with 2.740861 s between stage clocks. Maximum marker 1.451 µs. Maximum rank spread 0.9717 ms.

| Part | Observed ms | FPU ms | DRAM ms | Gap ms |
|---|---:|---:|---:|---:|
| experts | 1217.4648 | 20.9715 | 38.3566 | 1179.1082 |
| attention | 616.9226 | 3.5166 | 2.0193 | 613.4060 |
| front_qkv | 598.9040 | 7.5565 | 8.7671 | 590.1368 |
| mlp_mix | 129.9877 | 0.3813 | 8.0201 | 121.9676 |
| project | 100.0888 | 2.2878 | 0.9216 | 97.8010 |
| mlp_tp_conv | 38.6687 | 0.0000 | 3.5450 | 35.1237 |
| attn_tp_conv | 37.7088 | 0.0000 | 3.2501 | 34.4588 |
| other | 1.1158 | 0.0015 | 0.4686 | 0.6472 |

### Tokens 0 + 32,768

Uninstrumented 51.312399 s, 1.198% useful FPU utilization. The second replay took 51.258371 s, with 51.061989 s between stage clocks. Maximum marker 1.496 µs. Maximum rank spread 1.3238 ms.

| Part | Observed ms | FPU ms | DRAM ms | Gap ms |
|---|---:|---:|---:|---:|
| experts | 19422.6314 | 335.5443 | 604.7937 | 18817.8378 |
| attention | 17141.1317 | 115.4947 | 37.9112 | 17025.6370 |
| front_qkv | 9580.9074 | 120.9040 | 140.2741 | 9440.6332 |
| mlp_mix | 2079.7232 | 6.1008 | 128.3213 | 1951.4019 |
| project | 1601.4722 | 36.6048 | 14.7456 | 1564.8673 |
| mlp_tp_conv | 612.5357 | 0.0000 | 56.7173 | 555.8184 |
| attn_tp_conv | 605.7332 | 0.0000 | 51.9987 | 553.7345 |
| other | 17.8542 | 0.0015 | 7.4978 | 10.3564 |

### Tokens 32,768 + 2,048

Uninstrumented 3.947683 s, 1.120% useful FPU utilization. The second replay took 3.935309 s, with 3.922969 s between stage clocks. Maximum marker 1.439 µs. Maximum rank spread 0.5541 ms.

| Part | Observed ms | FPU ms | DRAM ms | Gap ms |
|---|---:|---:|---:|---:|
| attention | 1775.8564 | 13.0067 | 2.9368 | 1762.8497 |
| experts | 1240.8107 | 20.9715 | 46.8168 | 1193.9939 |
| front_qkv | 598.8805 | 7.5565 | 8.7671 | 590.1133 |
| mlp_mix | 130.0501 | 0.3813 | 8.0201 | 122.0300 |
| project | 100.1199 | 2.2878 | 0.9216 | 97.8321 |
| mlp_tp_conv | 38.4774 | 0.0000 | 3.5450 | 34.9325 |
| attn_tp_conv | 37.6573 | 0.0000 | 3.2501 | 34.4072 |
| other | 1.1162 | 0.0015 | 0.4686 | 0.6476 |

#### Full prefix comparison at 32K

The CPU reference reproduced the saved suffix, prior K/V, hidden states and logits bit for bit, 2743.10 s (.762 h vs .75 forecast). On the same FP32 MLP inputs through all 48 visits and all 33229 positions, including the suffix, the double-precision router product changed 4 of 1,594,992 expert sets. Using BF16-paired inputs changed 10 and scaled binary16 pairs changed 4. Counts were unchanged when computing sigmoid in double and rounding before the bias. The final 11 visits took .011 h to check. These are independent counterfactuals. The reference remained FP32.

The actual stored choices of ef449ab7507 and 80055fa6564, as unordered sets, diverged from FP32 in 310808 of 1572864 prompt rows × visits. A total of 32042 distinct positions changed at least once. At visits 5, 11, 17, 23, 29, 35, 41 and 47 respectively, 4, 504, 1740, 7201, 6462, 11302, 10334 and 10873 sets differed out of 32768. Arithmetic outside the final router and the propagation of early changes matter much more than casting the input at that final step.

#### Expert masks on the weight side

At b5f804934fe (.0176 device h) the two sides of fully masked multiplication gave identical narrow results at all five visits but large differences in throughput. Median B1 stage went from 139.72 to 242.65 µs. B16 went from 4572.93 to 1435.15 µs. Keep the activation masks on one row. Switch to weight masks at larger batches and on prefill. This is also an accuracy trial, as it masks the lower term at every shape, unlike earlier full-model runs. Compared with the prior partially masked B16 block at 3177 µs for 51 experts, 1635 µs for the same visit suggests a 74 ms saving over 48 visits before accounting for different expert populations. Estimate .04 h setup and .06 device h. No default change pending full validation.

#### Split schedule result

At 17392143b38 (.0353 device h) the first 24 high visits followed by the lower-cost arithmetic gave short 553 mean .001266, p95 .003823 and top-1 99.638%, with 446 changed expert sets starting exactly at visit 24. The 579-token prompt took .60237 s. Decode at 512 took 16.0207 / 85.7292 ms B1/B16 with B1 floor 5.0703 ms. On 1066 SWE positions there were 4755 changed sets starting at (9,300), mean .131105, p95 .451242 and top-1 92.120%. Prompt 1.01958 s and B1/B16 at 1024 16.1317 / 91.4713 ms, B1 floor 5.1439 ms. All independent branches, narrow and wide logits and routes matched. The first SWE change predates the precision boundary.

#### Four-way row layout

The eight-term isolated comparison is queued. Independently try a four-way alternative on the full graph. In the full schedule eight separate terms per high and low row would require 16 full-tile accumulators where there are only eight. Use four accumulators per term in wide and in B16 and intermediate batches. In B1, generate two complementary input matrices with one nonzero per group of eight in each of four rows on each face. Store one in the usual input, the other in the 72-tile bank that received activations. Expand the compact stripes in reverse order to preserve unread inputs and hold both reservations until their last use. Each original weight tile is used twice. Per worker, the matrix floor is now 144 × 64 cycles, 6.83 µs vs 27.31. The 20.16 µs weight bandwidth bound still dominates. The useful bound is the 2.61 ms gap from the integrated QKV clocks, without additional DRAM traffic or L1 storage. Estimate .10 h development and .05 device h. Test all logits against the wide lane grouping and measure the effect on expert sets and comparisons with FP32.

All six offline device compilations passed with folding, paired attention, local WO, local control, binary16 operands and signed TP.

#### First signed result

At b5544ebef7e (.0332 device h), 72 of 27792 short expert sets differed from FP32 starting at (26,293), mean KL .00012066, p95 .00002536, top-1 100% on 553 positions. Prompt .88590 s for 579, step 21.9228/132.142 ms for B1/B16 at 512. On the SWE prompt, 6753 of 51168 sets changed. It retained the original expert at (9,300) but diverged at (10,149), two experts 108 and 57 separated by 1.01328 millionths in FP32. This is a larger error overall, mean .140044, p95 .539285 and 90.62% top-1. Prompt 1.47685 s for 1066 and steps 22.0039/141.326 ms at 1024. Wide, single and grouped traces agreed exactly with one another. Retain as a diagnostic while locating the numerical error. The scale of independent noise corresponding to one boundary width at the first two flips was 9.281 and 8.067 ppm respectively.

Estimate .05 h analysis, .025 h CPU and .03 h board for a second propagation test. Use the same FP32 derivatives and saved intermediates, undoing the rank sign on host copies only for the product check. Estimate what further input precision could save. In parallel, the distributed controller and QKV schedule at abef0906147 took .0199 device h, all 24 comparisons exact. At 2048 tokens on visits 18 and 23, front fell 18.91/19.27 to 6.80/7.00 ms, MLP mixing from 4.32/4.30 to 1.38/1.37 ms. Forecast 5.8 seconds saved at 32K from the 24 controller visits alone.

#### Range checks and integrated schedule

At the second expert boundary the derivative norm at the embedding was .03369 (83.11 s CPU). Casting only the inputs to two BF16 terms in the exact derivative gives a signed margin shift of −.40152 millionths. Its Q, K, V, output-input and MLP parts were −.00184, +.05374, −.28173, +.12509, −.29678. Two scaled binary16 terms instead gave −.000739 in total on the reference activation test (.006 h). The input representation is only part of the error.

Full 24-layer host range scan, estimate .03 h and measured .019 h. For the 7077888 nonzero router coefficients, multiplying by exactly 65536 fits all values in the normal binary16 range. The smallest magnitude is 1.20781e−9 and largest .56640625. For W13 the 15371060403 nonzero coefficients range from 2⁻²² to 2688 and the W2 range is 2⁻²¹ to 2688. No common multiplier can preserve the extremes. Use the original inner scale in the 20 NVFP4 layers and multiply by 256 on the four MXFP8 layers when encoding W13. The largest possible normalized MLP input magnitude from the learned gains is 246, leaving room for the two-term projection scaling.

At b5f804934fe the simultaneous attention diagnostics took .0522 device h. The combined job failed the additional tiny and grouped cases, kept disabled. At B1 on 2048 local and 32768 full, the five normal-geometry options matched exactly. They took 67.159 and 431.027 µs against 93.160 and 553.191 µs (KV floors 4.092 and 131.072). Project 40 × 26 + 8 × 122 µs = 2.02 ms off B1 at 32K before overlap. Integrate these with the distributed local controller and ordinary rank signs in a diagnostic, .05 agent and .06 hardware hours estimated. Compare all 16 branches and both prompt shapes before keeping these options. The attention-only options are specific to decode.

#### Router recovery and row verification

At 86ac257b18b (.0138 h), all 20 comparisons passed using only CB44 for writer transfers. At visits 0, 5, 18, 23 and 47 the median B1 savings from the distributed router were 17.75 µs vs 18.1 forecast, equivalent to .852 ms over 48 visits, and 20.41 µs at B16. No further stall. At 4ade3806a51 (.00425 h) all 32 spare-row QKV comparisons were exact. Folded BF16 49.96–51.26 µs, 1.37–1.67 ppm error vs FP64. Scaled six-bit high plus binary16 remainder 50.26–50.72 µs, .391–.481 ppm. Against the 83.1 µs single-term projection this saves about 32.5 µs of 62.94 µs theoretical headroom. These are pre-expanded inputs. Against the 166.8–178.4 µs pair of full 32-row kernels, this measurement uses only two tokens.

The six-bit signed path 3ddea475485 (.0372 h) changed 88 short sets and 6755 SWE sets. 553 short mean .00012965, p95 .00003569 and 100% top-1. SWE .140024, .539547, 90.62%, still first change at (10,149). The 579 and 1066 prompts took .90183 and 1.50510 s and B1/B16 steps took 21.921/132.6816 ms at 512 and 21.9699/141.943 at 1024. Every branch and all grouped comparisons matched. The projection-only change is insufficient.

#### Byte accounting

Estimate .05 h and .01 h CPU for descriptors and tests. With six instead of eight 128×128 BF16 matrices per paired page, a 9232-page, eight-bank pool saves 4,840,226,816 bytes. Against the observed free space at 786432 that projects 620,898,304 B free per rank at 1M. The B1 32K read floor for correction data falls by .303064 ms before decompression. Propagate the exact physical stride for both forks and counters, reject mismatched geometry. The attention implementation at e57f541557a is still under standalone test. Wait for that result before full model runs.

### Expert input precision and integrated relocation check

The CPU scan over all 24 physical layers completed in 75.46 s. Inner W13 tiles round trip exactly through normal binary16 with exponent shifts 0 on layers 0–19 and 8 on 20–23. Router matrices admit shift 16. Use the same paired six-bit high and ten-bit residual activations as QKV, undo the shifts in the existing two-term merge and compensate W13's weight shift in its outer scale. Two additional multiplies per vector in 3 tiles per active wave should cost under 0.1 ms over 48 batch-one visits. The v10 p149 FP32 sensitivity check predicts removal of about 0.30 millionths of margin error from MLP input rounding. Estimate 0.24 h including a full model comparison.

The integrated weight-mask trial aa1f9fe30e5 reached a loader assertion before producing a score. Disassembly of TRISC1 shows an unpaired HI20 for the residual callback at 0xe4a0 on a branch to 0xcecc. Keep the small SFPU wrapper out of line for weight masks to avoid sharing a low address instruction across branches. Expected cost under 10 µs over the model at batch one. Estimate 0.05 h, verify with the integrated job.

#### Signed QKV partials

273546c8633 passed six offline builds for the scaled expert inputs. The job before that needed the 180 s idle watchdog after the address relocation failure and took .0731 device h before recovery. The next probe 8e592ac8f53 (.0011 h) exited on CLI ordering before opening the mesh.

In ten visits on restored FP32 inputs, Q/K/V projection biases averaged 1.016, .977 and .893 ppm relative to output RMS (overall errors 2.375, 2.148, 1.997). The sink bias is 1.265 ppm out of 1.644. Even with no other improvement, cancelling this component would lower these errors by 10–37%. Estimate .06 h implementation and .04 device h. Negate the odd contraction indices in the stored weights, then subtract the two corresponding partials in the existing tree. Four lane groups, same bandwidth, no extra additions. Estimate under .05 ms additional SFPU initialization time B1 over the model, zero change in the folded reduction cost. Check odd and even signs by reconstructing the original product exactly with FP64 inputs.

#### TP sign and folded row results

b5544ebef7e on the 32768 prefix, .0421 device h. Time .33918, 4.82013, 41.93750 s at 128, 4096, 32768. 288766 expert sets out of 1572864 changed at 31723 distinct positions. First at visit 0, row 11220 again. At visits 5, 11, 17, 23, 29, 35, 41, 47 the counts were 6, 397, 1489, 6279, 5914, 10643, 9802, 10369. The 436 teacher scores had KL mean .008117 p95 .039302 and top-1 96.79%, vs .016539 / .060063 / 96.10% without the sign change. By 128-position bucket after 32K the mean / p95 / top-1 % values were .020237/.092801/92.19, .001666/.008258/97.66, .004160/.016560/100, .001991/.009318/98.08 plus the single preceding position .103463 and exact top choice. First bucket still below the goal.

5f403f527e6 passed all three CPU encoding tests and all six native TRISC builds. 326955009f8 folded the eight contraction classes onto four rows per term at batch one. At 512, 20.0405 vs 21.9228 ms, 1.8823 ms gained vs 1.5 predicted. Batch 16 132.04 ms. Short 553 .00019045/.00015002/100%, 215 route differences starting at (20,485), .86364 s for 579. SWE 1066 .039758/.051914/97.37% with 1405 changed sets starting at (15,839). Stronger overall, still at 91.41 and 86.72% in buckets 768 and 896. Compare this same arithmetic at 32K, .05 h device.

The offline PACK disassembly shows five whole-vector spills plus five reloads from the expansion loop per input tile. At 72 tiles and two vector registers per spill instruction that is 1440 registers per worker. For 16-byte registers and one register per cycle as a working estimate, this is 1.07 µs per visit, .051 ms total before issue and stack address generation. Measure register bytes and loop cycles directly. Estimate .05 h to compare two implementations offline then test the most promising.

At 326955009f8 (.0325 device h) all chunk, batch and solo branches matched with no tolerance. SWE 1066 took 1.39720 s, B1/B16 at 1024 took 20.0788/140.9086 ms. The four-row code has ten spill instructions in the current PACK binary, zero for a reverse face loop, a separate call, and an indexed gather with two rows per vector. All three substitutions compiled offline. Compare the two inline alternatives with the original through 36 expansions per alternative, including the overlapping final stripe. Estimate .006 h on board.

24d593d3188 (.0183 device h) on the signed TP build located the change at (10,149). The FP32 router margin was +1.01328 millionths and the same FP32 router on TT inputs gave −.58115. With fresh FP32 layer inputs, sensitivity summed over eleven visits was −.42704 from attention, −.34335 from mixing and −.32711 from expert/activation error, predicting −.08525. The linear estimate at the actual target input was −.49822. Separately on FP32 inputs for each individual branch, the QKV, context, WO and expert product contributions were +.04942, −.53215, +.02023 and −.04492. These exclude intermediate MLP mix errors and nonlinear interaction, so their sum is not the entire error. Repeating the unmodified execution restored the exact choices and final state.

The first compact page probe e57f541557a stopped at the Python descriptor check after .0021 h. The tensor shape type only exposes integer subscripts. 40ccc1a3e16 converts to a tuple before checking each dimension.

#### Combining the signed TP and folded QKV schedules

At f260648999a (.0316 device h), 553 short positions with all expert sets matching yielded KL .000001416/.000008064 and 100% top-1. On 1066 SWE positions 4332 sets changed starting at (9,300), KL .121819/.355855 and 92.96%. All grouped and individual checks passed exactly. 579 and 1066 prompts took .69036 and 1.11592 s. Steps at 512 took 20.7432 and 80.4550 ms and at 1024 took 20.7833 and 85.4335 ms (B1 and B16). At 512 the combined scheduling gains were 1.18 and 51.69 ms against b5544ebef7e although this also includes masking the lower expert terms. 651a644499e passed all six prefill sizes for the batched weight mask on visit 0, .0092 device h. It took 4.88 / 22.45 ms per visit at 128 / 2048 against 4.83 / 25.36 ms with the earlier unbatched activation masks across 48 visits.

Now test TP signs, four QKV lanes, folded decode and the recovered 16-worker router with the faster schedule, estimate .04 h per integration job. Predicted B1 512 step 20.74 − 1.88 − .85 = 18.01 ms. Then test the same through the first 24 visits and keep the late, less expensive path only if the accuracy checks hold. The prior split saved 5.9 ms at 512, predict ~3.5 ms remaining with the faster projection and expert schedule.

#### Two input tiles per masked product

Both full and split schedules are queued. Next target the 2048-row QKV stage. For 72 K tiles and 8 lanes the high and low terms cost 1152 HiFi4 products per output, 54.61 µs on one worker at 1.35 GHz. In a 1024-row wave, 16 groups of workers distribute 32 row tiles for each of Q, K and V. The worker owning three Q columns processes six output tiles, at least .328 ms of matrix arithmetic per wave. In the replicated program sharing that worker among all three terms is unnecessary. In the distributed pull layout both activations are adjacent, so a 2×1 block with the same RHS halves matmul issue calls from 1152 to 576. Group both rows in adjacent DEST slots and preserve the original FP32 tree. If each avoided call saves ten non-overlapped cycles, expect 4.27 µs per output, ~51 µs per two-wave visit. For the scatter, four L1 rows in one load instead of four shrink the 64 load instructions per tile to 16. Estimate .08 h development, .02 h device for isolated comparisons with each change separately and combined.

273546c8633 had no short route changes. KL .000001439/.000008195 and 100% top-1. The 1066-position SWE result .121865/.355678/92.87% had 4331 changed sets, first (9,300). No near-boundary improvement compared with f260648999a. Both sets of independent paths matched exactly. B1/B16 at 512 and 1024 took 22.0313/84.6171 ms and 22.0666/91.9351 ms. The 579 / 1066 prompts took .82485 / 1.34847 s. This build omitted the separate distributed-row and aligned-attention speedups, and spent about 64 s preparing the scaled banks. Keep the BF16 expert inputs unless a further comparison establishes an advantage.

The paired QKV kernel compiled in all three TRISC modes. RVV group indices require literals even in fully unrolled loops. Four explicit field selections resolved the initial PACK error.

#### Full pool with sampler and prompt traces

Estimate .07 h tooling plus .07 h for a warmup covering B1/2/4/8/16, seven prompt widths and ten sampler traces. At 3aa27256d62, DRAM allocated per chip was 28,501,103,616 B with 5,140,756,480 B free using a 512 MiB trace region. A 128 MiB region frees 402,653,184 B. Add 4,840,226,816 B for a correction byte per element on all banks (or two bytes on half the banks), 226,885,632 B for unrounded raw history, 99,090,432 B for eight router planes, ~27 MB of packed logits, and an extra term for 768-wide gated vectors (~6.2 MB). That leaves about 344 MB before other changes to weights, transient allocations, decode contexts, and fragmentation. Measure the actual payload using the logical page widths, allocator headroom before and after all traces, and an async boundary crossing on noncontiguous users in each bucket. Test-only selection of the candidate flags, weights and physical shapes leaves the server configuration unchanged.

Estimate .04 h CPU for the FP32 score derivative at (15,839), then .02 h for fixed-input rounding contributions. The target is the first changed set on the signed TP four-lane projection, 326955009f8. At that visit the median relative post-layer error was 4.618 ppm and the maximum .10197 after a single change.

#### Repair signed projection page size

At f446f78709f (.0546 h) all 72 distributed comparisons and their instrumented replays matched. For the controlled 2048-row front, six-bit scaled leading terms at visits 18 and 23 took 7.330 and 7.467 ms vs 20.461 and 20.722 ms replicated. Per-rank peak relative errors 1.562 and 1.901 ppm (2.185 and 2.481 for ordinary BF16 pairs). Ordinary half pairs gave 3.105 and 3.607 ppm. This costs about .5 ms per controlled front beyond distributed BF16.

5f403f527e6 (.0223 h) failed the all-rank routing check on the short prompt with 107960/222336 entries unequal. Traced this to the type of the signed projection matrices. All 96 rank-local matrices returned by the reference were FP32. Negating odd rows preserved this dtype and the resulting 4096-byte tile size instead of 2048. The device instructions read BF16. The values on all 24 layers are exactly representable as BF16 and must be stored that way. Add a payload check before every replacement upload and test both FP32 and BF16 sources, including rejection of a nonrepresentable coefficient. Estimate .025 h correction and .04 h for the same integrated check with strict identity tests intact. No arithmetic or floor change.

#### Long history with four QKV lanes

The second run at 326955009f8 measured .32940 / 4.81958 / 41.94907 s at 128, 4096, 32768. Among 1572864 prompt route sets, 271320 differed from FP32 across 31246 positions. At visits 5 through 47 every six, changed counts were 4, 366, 1298, 5743, 5397, 10077, 9439, 10063. On 436 positions the teacher scores were mean KL .010701, p95 .028412, 97.48% agreement. Per absolute bucket:

| Predictions | N | Mean KL | p95 | Top-1 % |
|---|---:|---:|---:|---:|
| 32767 | 1 | .013574 | .013574 | 100 |
| 32768–32895 | 128 | .030956 | .069720 | 92.97 |
| 32896–33023 | 128 | .001119 | .004985 | 99.22 |
| 33024–33151 | 127 | .003864 | .011296 | 100 |
| 33152–33279 | 52 | .001066 | .004851 | 98.08 |

For the first SWE mismatch (15,839), the FP32 gap between 65 and 110 was 1.99676 millionths. Gradient calculation took .0344 h. In a separate CPU sensitivity experiment on unchanged FP32 inputs, rounding only operands at the first 16 visits moved this gap by +.772, +.130, +.780, −1.363, +1.628 for Q, K, V, output and MLP. Overall positive, so operand rounding alone cannot explain the change. Scaled binary16 pairs reduce these predicted shifts to +.002, +.002, +.006, −.066, −.010. The CPU derivative test uses ten bits for both terms. A separate replay with stored TT stage outputs will quantify the local product errors.

#### Scaled attention output

Forecast .12 h development and .04 h hardware. Gated values are bounded by sqrt(128) because of RMS normalization, convex weighting with a sink, and sigmoid gating. Try a leading six-bit word at 2^11 and residual ten-bit word at 2^18, using the same regular matrix arithmetic as QKV. Across 24 layers the smallest nonzero output coefficient is 1.16e−10, max .76953125. Use 2^16 on WO, measure losses below the scaled normal cutoff and charge these to accuracy. Estimated overhead per head at B1 is eight vectors × ~20 extra instructions, plus two scales in the existing merge. Even at four cycles each this adds under .04 ms per step if it serializes across all visits. Keep off unless accuracy and speed warrant it.

The scaled WO scan (.00089 CPU h) found 6 under-range coefficients out of 169869312. Largest magnitude removed 8.586e−10, relative weight norm error 4.919e−12. The exact split, storage and outer-scale CPU checks passed 4/4 after the page fix. The full rank scan on BF16 payloads passed 96/96. The scaled WO native builds passed for UNPACK, MATH, PACK of the decoder, wide QKV and wide output.

At 0a1c1d43ddc (.0232 device h), the four extra tiled prefill options including the cross-boundary fix now pass every aligned, unaligned and single-position test through 1048575. At 32768 + 2048 they measured 55.869 ms global and 3.908 ms local vs 178.654 / 8.695 ms without scheduling. Also measured no effect of changing bit zero on normal E5M9 RHS words across all four chips, all 30720 signed finite normal prefixes, identity and dense inputs, ordinary and eight-plane products.

The expansion probe d3f0c39c41f (.0021 device h before recovery) had one result tensor. The generic-op validator requires at least two tensors and stopped the run before any measurements. Return two independent pages for timings and mismatch counts, also checking the launch processed 331776 lanes per chip in each configuration. Keep all per-element checks. Estimate .02 h to update and .006 h to verify.

#### Tiled wide attention and compact expansion options

Estimate .04 h integration and .06 h device. The 0a1c1d43ddc block check measured 55.869 ms with final 32K + 2048 tiled prefill at a global visit. Eight global visits in the last 2048-token chunk at that length plus forty local visits at 3.908 ms each would spend about .603 s in attention. Compare this with the prior measured stage and require identical routes and logits with the corresponding full-history control. Propagate both the offset and ninth bit options to writers and readers, guarantee six physical matrices per page on every hybrid group using either flag, and reject incompatible partial schedules.

#### Real-history stage check on folded projection arithmetic

The first path test at 40ccc1a3e16 passed all rank and all-logit checks (.031 h). 579 / 1066 prompts took .69047 and 1.11609 s. B1 / B16 at 512 took 18.2725 / 79.8477 ms (B1 forecast 18.01), at 1024 18.3168 / 85.1099 ms. Short 553 had .00019076/.00014981/100% and 215 changed sets from the same (20,485) as 326955009f8. SWE 1066 .140229/.496520/90.62%, 6784 changed sets from (10,149), substantially worse. The new expert schedule changes arithmetic by masking the low term as well as the high. Strict branch and chunk equivalence removes dependence on how this request is batched but does not guarantee agreement with FP32.

On 32K, measure the 326955009f8 arithmetic again with schedule-only changes (grouped router, distributed front, aligned attention, tiled prefill). Leave out the low term mask for this run. Estimated .075 h device with 786432 allocated. Expect 25.67 − 1.88 − .85 − 2.02 = 20.92 ms B1 vs 6.21 ms DRAM. Use the same 32K tokens, cache forks and last-row checks as 9d4659e9c54. The earlier SUM probe d3f0c39c41f (.0064 h) captured a correct individual expert dot within 1.36 ppm but incorrect first accumulation on two ranks. Keep off pending a repaired, fully checked sum.

#### Split-schedule rounding defect

The second 40ccc1a3e16 run (.0255 device h) scored .001172/.003582/99.64% on 553 short positions with 525 changed sets and .50243 s at 579. It then failed the exact chunk check on 3200717 of 3200928 logits of the first 16 tokens, peak .0247802, despite all expert sets matching. Do not use this result as a passing configuration. The 1M feedback benchmark waits on this defect.

Found a concrete schedule error. At visit 24 the split discarded the alignment flag but kept the native conversion. This selected exactly the shifts that missed 148/146 even ties per chip at cf0381d4da4 while the wide path uses the explicit conversion. Keep both flags together on paired visits and drop both on the late ordinary schedule. Also fix the fallback when only a subset of cache banks is compact. Require both or neither for integrated plans. Estimate .025 h patch and .036 h device for a direct rerun.

#### Projection conversion ties

The new projection encoder also uses narrowing shifts 13 and 17. Standardize these on the verified 16-bit rounding instruction. Shift the first left three places and the second right one with a sticky bit so exact halfway cases remain distinct from adjacent values. This adds at most three vector instructions for each leading term and one for the residual, about 576 instructions per 2304 inputs divided among 24 producers. Expect less than .04 ms per step. Estimate .04 h implementation and .006 h device. Compare all 147456 raw words per chip and format with the CPU mantissa/exponent calculation, including both sides of all ties, at scale pairs 6/16, 6/13 and 11/18. No default uses these experimental operands.

**Distributed QKV issue experiment.** 07323614b31 tested four schedules on visits 18/23/5. At 2048 rows the distributed stage took 6799.94/6986.36/4448.71 µs originally, 6623.28/6811.02/4306.50 with wider weight loads, 6789.10/6971.49/4428.47 with paired issue and 6536.62/6695.46/4189.54 together. The paired schedule alone saved 11 µs vs the 51 µs estimate at v18. Together the v18 projection maximum fell from 1592 to 1427 µs per 1024 rows. Both options are candidates for integration. Visit 18 also improved 682.45→656.36 µs at 128. All four schedules passed the numerical checks. Test took .068 h on device.

**Correction to the distributed estimate.** Each group generates six slots locally, then consumes all 24 slots after the exchange. This is 24 outputs for a worker with three columns (eight slots per branch), 1.311 ms for its 27,648 masked products at 64 cycles apiece, 92% of peak at 1.427 ms. Saving ten cycles per paired issue across both waves would be 205 µs before overlap. The extra arithmetic from isolation of each K lane remains in the gap to the useful FLOP floor. Eliminating the remaining issue time can save at most .18 s in the controlled 32K prefill visits, so prioritize the number of products.

The 326955009f8 diagnostic (.0084 device h) rejected signed reductions with unsigned weights before execution. Its transport probe predates the matching sign-aware upload in 24d593d3188. Re-run unchanged flags with the corrected probe at 706ca7fb41b. Estimate .02 device h and .02 h analysis.

**Signed QKV at 8b02e48168f.** Short 553 scores .00000141/.00000835/100% with every selected set intact. SWE first 1066 .00065514/.00086980/99.62%. The first changed set moved from visit 15 to 33, changed count 1405 to 129. Prompt times .86356 s at 579 and 1.39760 s at 1066. Compare at 32K with both distributed weight load and pairing plus the aligned attention flags and grouped router at 706ca7fb41b, estimate .06 h device. Expect 41.95 s less tiled-attention savings and about .2 s additional QKV savings. The new result will test whether the arithmetic improvement generalizes to a different trajectory.

8b02e48168f completed all routing and logit identity checks (.0303 device h). B1/B16 512 20.0079/132.1076 ms, 1024 20.0637/140.8514. Against 326955009f8 the B1 1024 difference was .0151 ms, within timing variation.

**Earlier grouped router transfer.** 16 workers consume two 72-tile K classes each. CB48 is free after QKV and holds exactly the first half. It can hide up to 2,359,296 B / 512 GB/s = 4.61 µs per visit at peak bandwidth, .221 ms over the stack. The two 3.41 µs matrix passes set a 6.83 µs floor against a previous 16.85 µs scheduled stage. Target .2 ms by starting the reader before MLP input release. After 72 pages it will block until the independent UNPACK consumer obtains that input. A separate RVV reduction would need to reproduce the matrix processor's biased rounding in order to match prefill. First assess overlap with the same reductions. Estimate .05 h coding and .025 h device for B1/16 at five visits.

#### Folded expansion

At 29687ed86f0 (9.3 s board), the original, reverse face loop and gather expansions matched every word across four chips and nine overlapping expansions per mode. Median cycles 37088 / 28155 / 94313 at 16-byte VLEN. The loop avoided 8933 cycles (6.62 µs), up to .318 ms across all visits. Reject the indexed gather.

Estimate .045 h to precompute all eight 16-bit masks per invocation. Replace each compare/merge with a single bitwise AND. Each worker writes 73,728 bytes and reads 9,216, at least 5184 cycles at one 16-byte transfer per cycle. Eliminating two cycles for each of the 2304 destination rows would save 3.41 µs per visit, .164 ms per step. Try both one face at a time and four unrolled faces. Keep the complete overlap test and compare the fastest valid loop in the fused decoder.

40ccc1a3e16 passed the first 8-bit compact global decode, batch, cold and resume comparisons. Its 4 timing repeats for wide failed the multiple-of-eight trace requirement after .0133 h board. B1 at 32K on this global visit rose from 351 to 1838 µs. The alternate 9-bit and pipelined formats need separate measurements.

At 34c2a8a5a64 (.030 h device) scaled output projection with signed TP and four ordinary QKV lane partials gave no SWE selection differences at any of 51,168 positions × visits. Score on 1066 .00000483/.00001767/100%. On 553 short .00012978/.00003539/100%, 89 changed sets beginning at visit 26. All chunk, solo and batch logits matched exactly, 579 / 1066 inputs .86555 / 1.40028 s and B1/B16 512 20.0682/132.2108 ms, 1024 20.0968/140.9864 ms. Speed impact at 1024 +.018 / +.078 ms vs 326955009f8. This build predates the fix to half-word ties. Measure again on the corrected conversion with the distributed speed options (.04 device h). Expect step within 1% of the ordinary projection at the same settings.

**Retain signed QKV in the second half.** The sign-adjusted QKV matrix is shared across visits. Its cancellation requires four independent lane groups, so the ordinary light schedule is ineligible. Test a new schedule that retains the signed projection including the masked weights, its input and partial sum order in both segments. It changes the controller, attention, O and expert projections at visit 24, retaining the masked router and TP signs. First 24 visits should match 8b02e48168f exactly, including expert IDs. Total KV bytes at 1M are identical to six planes in every visit, while at 32K eight full global visits split evenly between four and eight planes. At B1 512 estimate ~14.6 ms using the midpoint of 18.27 ms (corrected) and ~10 ms (fast) plus .45 ms for retaining the folded products. Estimate .045 h coding and .04 h device.

7d0db2a9a94 passed all twelve CPU tests for the old and signed split, all widths, conflicting flags and exact physical page extents. The full split is queued. At c08572b8502, 128 / 4096 / 32768 prefill was .32528 / 4.70090 / 40.29670 s, useful FPU .605 / 1.425 / 1.525%. Relative to 326955009f8 the tiled prefill saved 1.652 s at 32K. All 12,582,912 ordered routing IDs matched 326955009f8 exactly. The same 271,320 of 1,572,864 sets differed from FP32. Long scores are unchanged at .010701/.028412/97.48% for n=436. Timing includes real scattered prefix pages.

**Eval concurrency.** Extend the 128, 4096 and 32768 text and last-row checks to 2/4/8 users on request. Require each smaller batch to equal the entire corresponding prefix of 16 independent branches for all logits. This supplies a bound on eval time before server overhead. A 3000 s SWE trial spending 227 s in tools and setup and sharing the prefill engine at 750 input/s with three others can spend 2318 s in decode for 85,245 fresh tokens. At 29,076 generated that requires at least 12.54 decode tokens/s per user (under 79.7 ms/step). Estimate .025 h harness and .095 device h for the signed QKV schedule at 786432 capacity. Include the reverse-order expansion, forecast B1 improvement .32 ms.

**Router partial sums.** Estimate .08 h implementation and .04 h device. On the same FP32 activation, using a rounded BF16 pair and a FP64 router changed ten choices over 1,594,992. The device has an extra directional error from each long FP32 accumulation. Typical maximum score errors in the isolated XA tests are about 1.4 × 10⁻⁶, larger than the first decision margin at 32K (5.07 × 10⁻⁷). Negate planes 2/3 and 6/7, subtract adjacent K pairs before the final sum in each of the 4-worker, 16-worker and prefill implementations. For a common additive bias this cancels all four terms, without any additional BF16 products, tiles or bytes. Replacing one SFPU initialization with two should cost well under .1 ms across all visits. Test the integrated signed QKV path, including independent all-rank routing checks and every short and SWE logit. The baseline for this comparison is 8b02e48168f. The 32K tiled prefill and unchanged continuation scores at c08572b8502 completed in .0379 h.

Signed router at b74469816bf passed CPU reconstruction for every one of 294,912 coefficients and rejected mismatched storage. This experiment remains off awaiting the device check.

**8-row attention.** B1 SDPA carries only three live rows per KV group. The f265ef4537f diagnostic isolates 8×32 operands, vector masks, aligned half conversion, cached QK groups and page iteration without the incompatible 32×32 instruction. At b5f804934fe 8-row alone matched 32×32 and reduced 32K global B1 from 431 to 309 µs against the same expanded-cache DRAM bound of 132 µs. Even if the local path is unchanged this would save .98 ms across the eight global visits. The matrix floor drops from 152 to 38 µs assuming proportional issue time. Test against the original five flags on B1 and B16, estimate .05 device h.

Estimate .05 h to make the real text step breakdown reproducible directly from the device logs. Require each timing median, component sum, recorded bandwidth ratio and final batch agreement marker to agree. Show the independent last row times separately, since the 1M model has room for a final token after 1,048,575 prior tokens and no legal logit position after 1,048,576.

#### Distributed front, grouped router and aligned paired attention on real text

At c08572b8502, .0496 device h including both end-of-page and next-page checks. Capacity 786432, free bytes per rank 1,082,140,672, largest contiguous 1,082,068,992. Timing spans actual prompts up to 32768 with a further 2048 suffix. Every shared row and all restored last logits matched across 1 and 16. At B1 32K, prediction 20.92 ms vs measured 20.5863 ms. Against 9d4659e9c54, QKV 3.5361→1.6877 ms (1.85 ms saving vs 1.88 expected), attention 7.5656→4.9805 ms (2.59 vs 2.02), WO 1.2965→1.2898, router and experts 6.679→6.027 ms (.652 vs .852 expected). The signed TP/four-lane arithmetic also passed the independent long checks on the same commit. The distributed front saved 6.04 s at 32K vs 5.8 expected compared to the replicated sweep. Experts alone still cost 19.415 s of 34.256. This is the largest prefill gap by a factor of 3.

Reproduce from the real-history log with `python tools/decode_report.py LOG`, then add `--terminal` for the independent last rows. Values in the stage table are observed / minimum / gap in µs. The first timing uses isolated new pages. The next timing restores the rotating history before each observation. Per-stage rounding and host overhead in the tail account for small differences from total step times.

| Batch | Cached tokens | Step ms | DRAM ms | Utilization |
|---:|---:|---:|---:|---:|
| 1 | 128 | 17.7776 | 5.0212 | 28.24% |
| 1 | 4,096 | 18.6196 | 5.2913 | 28.42% |
| 1 | 32,768 | 20.5863 | 6.2088 | 30.16% |
| 16 | 128 | 129.6214 | 15.6551 | 12.08% |
| 16 | 4,096 | 139.2823 | 19.7757 | 14.20% |
| 16 | 32,768 | 158.5030 | 32.9006 | 20.76% |

| Batch | Cached tokens | Block mixes + gates + QKV | Attention + O | TP sums + conv | Router + experts | Tail + remaining |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 128 | 6252 / 1157 / 5095 | 3862 / 367 / 3495 | 846 / 6 / 840 | 6030 / 3041 / 2989 | 787 / 450 / 337 |
| 1 | 4,096 | 6249 / 1157 / 5093 | 4764 / 637 / 4127 | 890 / 6 / 884 | 6028 / 3041 / 2986 | 688 / 450 / 238 |
| 1 | 32,768 | 6248 / 1157 / 5091 | 6631 / 1554 / 5077 | 855 / 6 / 849 | 6027 / 3041 / 2986 | 825 / 450 / 375 |
| 16 | 128 | 13276 / 1157 / 12119 | 6912 / 735 / 6177 | 3447 / 92 / 3355 | 105017 / 13220 / 91797 | 969 / 450 / 519 |
| 16 | 4,096 | 13268 / 1157 / 12111 | 17503 / 5058 / 12445 | 3872 / 92 / 3780 | 103550 / 13018 / 90532 | 1090 / 450 / 640 |
| 16 | 32,768 | 13265 / 1157 / 12108 | 47117 / 19738 / 27379 | 3596 / 92 / 3504 | 92634 / 11463 / 81171 | 1890 / 450 / 1440 |

#### Restored last tokens

| Batch | Cached tokens | Step ms | DRAM ms | Utilization |
|---:|---:|---:|---:|---:|
| 1 | 127 | 17.7642 | 5.0210 | 28.26% |
| 1 | 4,095 | 18.4492 | 5.2913 | 28.68% |
| 1 | 32,767 | 20.3784 | 6.2088 | 30.47% |
| 16 | 127 | 140.1409 | 17.0750 | 12.18% |
| 16 | 4,095 | 134.8128 | 19.3476 | 14.35% |
| 16 | 32,767 | 166.1181 | 34.2298 | 20.61% |

| Batch | Cached tokens | Block mixes + gates + QKV | Attention + O | TP sums + conv | Router + experts | Tail + remaining |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 127 | 6257 / 1157 / 5100 | 3782 / 367 / 3416 | 830 / 6 / 824 | 6026 / 3041 / 2985 | 868 / 450 / 418 |
| 1 | 4,095 | 6254 / 1157 / 5098 | 4492 / 637 / 3855 | 832 / 6 / 827 | 6026 / 3041 / 2985 | 844 / 450 / 394 |
| 1 | 32,767 | 6253 / 1157 / 5096 | 6375 / 1554 / 4820 | 848 / 6 / 843 | 6027 / 3041 / 2986 | 875 / 450 / 425 |
| 16 | 127 | 13255 / 1157 / 12098 | 6460 / 732 / 5727 | 3260 / 92 / 3168 | 116181 / 14643 / 101538 | 985 / 450 / 535 |
| 16 | 4,095 | 13253 / 1157 / 12096 | 16088 / 5058 / 11031 | 3423 / 92 / 3331 | 100899 / 12590 / 88308 | 1149 / 450 / 699 |
| 16 | 32,767 | 13306 / 1157 / 12149 | 45645 / 19738 / 25907 | 3481 / 92 / 3389 | 102068 / 12792 / 89275 | 1619 / 450 / 1168 |

### Tokens 0 + 128

Uninstrumented 0.307074 s, 0.641% useful FPU utilization. The second replay took 0.306568 s, with 0.304206 s between stage clocks. Maximum marker 1.447 µs. Maximum rank spread 0.3559 ms.

| Part | Observed ms | FPU ms | DRAM ms | Gap ms |
|---|---:|---:|---:|---:|
| experts | 231.7461 | 1.3107 | 34.3649 | 197.3812 |
| front_qkv | 28.0172 | 0.4723 | 1.5787 | 26.4386 |
| attention | 17.9307 | 0.0159 | 0.1111 | 17.8195 |
| mlp_mix | 10.0674 | 0.0238 | 0.5551 | 9.5122 |
| project | 7.7338 | 0.1430 | 0.3686 | 7.3652 |
| attn_tp_conv | 4.0581 | 0.0000 | 0.2062 | 3.8518 |
| mlp_tp_conv | 3.9648 | 0.0000 | 0.2246 | 3.7402 |
| other | 0.6874 | 0.0015 | 0.4513 | 0.2361 |

### Tokens 0 + 4,096

Uninstrumented 3.942341 s, 1.699% useful FPU utilization. The second replay took 3.940685 s, with 3.910849 s between stage clocks. Maximum marker 1.454 µs. Maximum rank spread 1.3326 ms.

| Part | Observed ms | FPU ms | DRAM ms | Gap ms |
|---|---:|---:|---:|---:|
| experts | 2448.1263 | 41.9430 | 83.2994 | 2364.8269 |
| front_qkv | 601.2052 | 15.1130 | 17.5343 | 583.6710 |
| attention | 411.9277 | 4.5763 | 3.6777 | 407.3514 |
| project | 200.1882 | 4.5756 | 1.8432 | 195.6126 |
| mlp_mix | 98.5824 | 0.7626 | 16.0402 | 82.5423 |
| mlp_tp_conv | 75.5880 | 0.0000 | 7.0874 | 68.5006 |
| attn_tp_conv | 72.9975 | 0.0000 | 6.4976 | 66.4999 |
| other | 2.2333 | 0.0015 | 0.9372 | 1.2961 |

### Tokens 4,096 + 2,048

Uninstrumented 2.004599 s, 1.732% useful FPU utilization. The second replay took 2.003092 s, with 1.987726 s between stage clocks. Maximum marker 1.456 µs. Maximum rank spread 1.1672 ms.

| Part | Observed ms | FPU ms | DRAM ms | Gap ms |
|---|---:|---:|---:|---:|
| experts | 1217.0103 | 20.9715 | 38.3721 | 1178.6381 |
| front_qkv | 300.5566 | 7.5565 | 8.7671 | 291.7895 |
| attention | 245.9368 | 3.5166 | 2.0193 | 242.4202 |
| project | 100.1443 | 2.2878 | 0.9216 | 97.8565 |
| mlp_mix | 49.2915 | 0.3813 | 8.0201 | 41.2715 |
| mlp_tp_conv | 37.2766 | 0.0000 | 3.5450 | 33.7316 |
| attn_tp_conv | 36.3949 | 0.0000 | 3.2501 | 33.1449 |
| other | 1.1152 | 0.0015 | 0.4686 | 0.6466 |

### Tokens 0 + 32,768

Uninstrumented 34.255774 s, 1.794% useful FPU utilization. The second replay took 34.231870 s, with 33.968318 s between stage clocks. Maximum marker 1.457 µs. Maximum rank spread 1.5104 ms.

| Part | Observed ms | FPU ms | DRAM ms | Gap ms |
|---|---:|---:|---:|---:|
| experts | 19415.4146 | 335.5443 | 604.6459 | 18810.7687 |
| attention | 6143.3195 | 115.4947 | 37.9112 | 6027.8248 |
| front_qkv | 4810.7331 | 120.9040 | 140.2741 | 4670.4590 |
| project | 1601.2042 | 36.6048 | 14.7456 | 1564.5993 |
| mlp_mix | 788.6993 | 6.1008 | 128.3213 | 660.3780 |
| mlp_tp_conv | 607.1464 | 0.0000 | 56.7173 | 550.4291 |
| attn_tp_conv | 583.9531 | 0.0000 | 51.9987 | 531.9544 |
| other | 17.8475 | 0.0015 | 7.4978 | 10.3497 |

### Tokens 32,768 + 2,048

Uninstrumented 2.382881 s, 1.855% useful FPU utilization. The second replay took 2.382101 s, with 2.364102 s between stage clocks. Maximum marker 1.458 µs. Maximum rank spread 0.6413 ms.

| Part | Observed ms | FPU ms | DRAM ms | Gap ms |
|---|---:|---:|---:|---:|
| experts | 1240.4310 | 20.9715 | 46.8402 | 1193.5909 |
| attention | 597.9689 | 13.0067 | 2.9368 | 584.9621 |
| front_qkv | 300.4054 | 7.5565 | 8.7671 | 291.6383 |
| project | 100.1052 | 2.2878 | 0.9216 | 97.8174 |
| mlp_mix | 49.2922 | 0.3813 | 8.0201 | 41.2721 |
| mlp_tp_conv | 37.9985 | 0.0000 | 3.5450 | 34.4535 |
| attn_tp_conv | 36.7869 | 0.0000 | 3.2501 | 33.5368 |
| other | 1.1139 | 0.0015 | 0.4686 | 0.6453 |

**Sparse expert weights with an unmasked lower term.** Forecast .05 h integration and .04 h board for the full signed-QKV path after isolated validation. All 100 narrow masked comparisons at c08572b8502 (.0183 device h) were exact. Wider loads over four rows reduced the B16 median, 1,442.77→1,146.52 µs. Batched issue alone 1,441.99 µs and both 1,151.00. These use eight masks on both high and low terms, the arithmetic that lost selection agreement on SWE. Preserve the original high-only order by separating the lower activation faces in the spare CB60 pages, leaving batch one on input masks. The extra transfer per product copies 2 KiB in and 2 KiB out. Compared to the 16 KiB of isolated weights, budget 25% extra PACK time, estimating 1.43 ms per B16 visit or 68.8 ms in experts across 48. Against 92.6 ms at 32K this could remove ~24 ms, more on the short trace.

At 3a3be4d88a9, .0325 h device, the alignment guard fixed the failed exact check. All short and SWE rows matched between wide, consecutive, batched and solo executions. At 512 and 1024 B1/B16 13.8348/59.1961 ms and 13.9634/63.0399 ms. Prefill 579/1066 .50269/.83743 s. Short vs FP32 .001172/.003582/99.64% with 525 changed sets. SWE .147977/.599712/90.43%, 6861 changed sets, first (10,149). Reject this arithmetic. The first mismatch precedes the split itself. Continue the full-size allocator check independently, using the same physical shapes. A distinct 706ca7fb41b projection-rounding run (.0026 device h) exactly matched raw high and low words at all three scale/precision combinations, including halfway cases with both signs, on every chip.

7cc3ceca0a1 passed all 13 schedule and cache tests, estimate .04 h board. Check the original signed QKV result at 8b02e48168f with the lower terms still unmasked and faster weight loads, distributed front, tiled attention, reverse face expansion and grouped router. Require identical KL and route counts in addition to exact chunk and batched logits. This path leaves the old serving selection intact.

**Bounded temporary for compact KV.** On 1M, 512 chunks of 2048 and eight full visits extend the ordinary paired 55.87 ms global cost at 32K + 2048 to about 57 minutes on the global attention stages. Direct expansion repeats conversion on each column and head. Every 1 ms added on global 32K + 512 would add about 4.37 minutes in total if proportional to length. Use one 32 MiB workspace per chip shared across the serialized prompt widths. This would leave an estimated ~310 MB after trace capture vs ~344 MB with no window. Select only when configured with the six-plane layout, tiled wide attention and a compatible call. Estimate .04 h integration. Window measurement pending at e9a432a728d.

The narrower d872ceb22ab test (.00375 device h) confirmed exact WO and down on 16 rotations. WO 42.36→27.99 µs and down 40.87→24.52 µs per stage, upper bound ~1.47 ms saved across their respective 48 invocations. Measure this inside the decoder before selecting it.

**Visit-15 margin diagnosis.** At 706ca7fb41b the restored-input test ran .0173 device h. On 326955009f8 arithmetic, the reference +1.99676 millionths margin at (15,839) became −2.38419 for the FP32 router on the computed inputs (linear prediction −2.47153). The first wrong choice was restored with fresh inputs. Contributions from resetting the input of each visit separately total −6.26781 for attention, −.39259 for mixing and −.68159 for experts and activation rounding. Their sum predicts −5.33595, so interactions are material. Visit 6 dominates (−5.043 from attention). The separate branch-level diagnostic, which excludes intermediate MLP mix interaction, gave QKV −1.47778, context −1.54538, WO −.38246, attention convolution +.06130, experts +.20051, MLP convolution +.01618, final mix −.87913. On 8b02e48168f signed QKV this selection matched the reference.

**Small tile geometry.** Implement the isolated 8×32 option inside the one-program decoder with a full operand and pack reconfiguration at both edges of SDPA. Leave prologue, TP and projection geometry at 32×32. The two switches can consume at most ~20 µs per visit (assuming .98 ms gain from the eight global visits) before erasing their benefit. Hold the full-row instruction flag off in this trial and reject mixed schedules explicitly. Estimate .08 h programming, .03 h device on five fused layers. The shared-window descriptor 7f73336063b passed the CPU layout and segment tests. Integration awaits the window performance check.

#### Signed QKV at 32K

At 706ca7fb41b (.0404 h board) the teacher-forced and resumed suffix matched exactly. Prompt points 128/4096/32768 .30862/3.92952/34.14273 s (.637%, 1.704%, 1.800% useful FPU). The extra paired issue and weight loads saved .113 s vs .2 forecast at 32K with the sign change. Long n=436 mean KL .009070, p95 .018778, top-1 97.48%.

| Absolute positions | N | Mean KL | p95 KL | Top-1 |
|---|---:|---:|---:|---:|
| 32767 | 1 | .011198 | .011198 | 100% |
| 32768–32895 | 128 | .025423 | .034931 | 94.53% |
| 32896–33023 | 128 | .001254 | .006126 | 98.44% |
| 33024–33151 | 127 | .003638 | .015705 | 99.21% |
| 33152–33279 | 52 | .001288 | .005833 | 98.08% |

Sets differing from FP32 on 32K fell from 271,320 to 213,817. Of 32768 rows, 29631 differed at least once. At visits 5/11/17/23/29/35/41/47 the new counts are 3/161/765/3847/3912/8144/8073/8756. Visit 0 row 11220 remains a disagreement, margin .50664 millionths. Measure the complete first six visits of this prompt for each candidate, requiring reproduction of the signed reference device choices as the control. On each, estimate how much of the local error arises before the router by scoring the actual two activation terms with the checkpoint router on CPU. Track median error up to the input of each expert, and estimate drift in the choices separately. Estimate .1 h coding and .04 h board.

At 2039f6f991d all ten grouped-prefetch comparisons were bitwise exact. B1 savings across visits 0/5/18/23/47 in µs 11.89/−1.08/4.78/16.35/10.47. At B16 −.29/6.99/2.23/4.06/9.07. Compare on the full real graph as local variation is substantial.

f628b8d37e8 measured 20,882 cycles (15.47 µs) for unrolled masks over one row versus 22,850 mask loop, 28,155 index loop and 37,088 original, all exact on four chips. Use unrolled. For two and four rows the upstream stripe already delivers tiled input. Expand in place in descending row order, with a second activation bank reserved until both products complete. At 2× and 4× the one-row cost plus ~13 µs to multiply, budget 44/75 µs vs ~68 µs for streamed weights. Expect ~1.1 ms saved at two users, four as crossover control. Estimate 0.07 h including test build, queued jobs excluded.

At 706ca7fb41b (.0305 h device) correcting the scaled output tie handling kept the 89 short-prompt set changes (.00012966/.00003615/100%), but removed the earlier favorable rounding at a close router boundary. On 1066 SWE rows 6753 sets changed from visit 10 row 149 (.14004/.53957/90.62%). 18.2941/135.2211 ms at 1024. Reject that combination. 090898386d5 completed the two/four-row diagnostic, queued for comparative timings.

For 1M capacity try six planes over all visits with offset high and nine-bit correction instead of omitting the low word in the last four cache groups. This costs the same physical bytes per page. Estimated .04 h device on short prompts. The isolated 32768-context B1 global read rose from 355 to 653 µs, an extra 2.38 ms over eight layers. Signed eight and nine were 1425 and 2049 µs. A 32 MiB shared expansion buffer is available on the longer prefill widths. Require identical branches at short lengths before any 1M timing.

7d0db2a9a94 (.0347 device h) kept signed QKV throughout and selected the cheaper arithmetic after visit 23. Short KL .001280/.003614/99.10%, 519 changed sets. SWE prompt plus first response .04205/.04900/96.72%, 1094 sets. First changes on both at visit 24. Prompt 579/1066 .54848/.90476 s and B1/B16 14.1145/84.924 ms at 512, 14.2058/89.6187 at 1024. Branches exact for both. Long trial queued on 090898386d5, estimate .04 h device. No release decision from these short overall scores.

**Lossless weight bound.** Estimate .04 h CPU survey. If compact KV changes too many assignments or is too slow, a second way to fit fully expanded caches at 1M would be to free ~4.5 GB of the 12.23 GB per rank used by expert matrices. Standard BFP8_B failed exact coefficients. Check possible integer shifts and exponent ranges on inner coefficients before designing a custom loader. Ten bits per element would save 4.59 GB. A second issue is cost. At B1 the 15.93M active coefficients per visit / 72 workers need 221184 conversions per worker. At an optimistic 16 bytes per cycle, one load and one store plus two vector operations already consume ~0.05 ms per visit. Reject if that exceeds the improvement from removing compact KV.

The 218 range survey (.002 h CPU) sampled every 127th tile in each W13 and W2 tensor. The first 20 layers had 13 fraction patterns on a five-bit grid, with exponents reaching 129–138, while the last four had eight on a three-bit grid with exponents reaching 106–126. A direct one-byte exponent and fraction field cannot cover the samples losslessly. At ten bits, shifting and merging two streams plus loads and stores needs at least 5 vector passes, >4.9 ms per B1 step at eight coefficients per cycle before overlap. The 4.59 GB saving at ten bits leaves little space for exception metadata. For now measure the offset schedule. Revisit if its combined accuracy and speed miss.

Estimate .05 h to automate the same matched-position and generated-token breakdown for each teacher run, preserving scores over all original rows. The immediate previous input can differ across prefix lengths. Verify the complete continuation after it and every mask before calling the scores matched. For SWE, score the last logit from the prompt as the first predicted reply token and check the origin file.

#### Real text with signed projections across five batch sizes

At c97e3aa884e (.0600 device h) the 786432-context diagnostic with all eight planes gave 20.3005 ms at B1 32768, .2858 ms saved relative to c08572b8502, vs .32 ms expected. QKV measured 1.3694 vs 1.6877 ms. Median at B16 158.1652 ms including 88.6542 ms in MoE before the last down projection. All five decode widths agreed at every measured fork and after restoring the rotating convolution state. The standalone B1 page timing first sample was 21.6214 ms, then 20.2616–20.3221 ms. At 4K with 4 users an extra 1.83 ms of useful expert weight traffic relative to 2 users is associated with 24.67 ms more step time. Prioritize the sparse weight loads before making a concurrency decision.

| Batch | Cached tokens | Step ms | DRAM ms | Utilization |
|---:|---:|---:|---:|---:|
| 1 | 128 | 17.4670 | 5.0212 | 28.75% |
| 1 | 4,096 | 18.3060 | 5.2913 | 28.90% |
| 1 | 32,768 | 20.3005 | 6.2088 | 30.58% |
| 2 | 128 | 60.3889 | 6.8400 | 11.33% |
| 2 | 4,096 | 63.0728 | 7.9324 | 12.58% |
| 2 | 32,768 | 64.1674 | 8.8188 | 13.74% |
| 4 | 128 | 80.1130 | 9.2723 | 11.57% |
| 4 | 4,096 | 87.7465 | 10.8041 | 12.31% |
| 4 | 32,768 | 82.1851 | 12.9111 | 15.71% |
| 8 | 128 | 106.5837 | 12.7452 | 11.96% |
| 8 | 4,096 | 103.0976 | 13.9113 | 13.49% |
| 8 | 32,768 | 114.0995 | 20.4659 | 17.94% |
| 16 | 128 | 129.1285 | 15.5929 | 12.08% |
| 16 | 4,096 | 138.9784 | 19.7913 | 14.24% |
| 16 | 32,768 | 158.1652 | 32.8773 | 20.79% |

| Batch | Cached tokens | Block mixes + gates + QKV | Attention + O | TP sums + conv | Router + experts | Tail + remaining |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 128 | 5939 / 1157 / 4782 | 3848 / 367 / 3481 | 858 / 6 / 852 | 6027 / 3041 / 2985 | 795 / 450 / 345 |
| 1 | 4,096 | 5937 / 1157 / 4780 | 4721 / 637 / 4084 | 936 / 6 / 930 | 6027 / 3041 / 2985 | 685 / 450 / 235 |
| 1 | 32,768 | 5935 / 1157 / 4778 | 6619 / 1554 / 5064 | 891 / 6 / 885 | 6028 / 3041 / 2986 | 828 / 450 / 378 |
| 2 | 128 | 11314 / 1157 / 10158 | 4600 / 391 / 4208 | 1546 / 12 / 1534 | 42317 / 4830 / 37487 | 612 / 450 / 162 |
| 2 | 4,096 | 11309 / 1157 / 10152 | 5616 / 932 / 4684 | 1517 / 12 / 1506 | 43980 / 5382 / 38598 | 650 / 450 / 200 |
| 2 | 32,768 | 11311 / 1157 / 10154 | 9326 / 2767 / 6560 | 1372 / 12 / 1360 | 41229 / 4433 / 36795 | 929 / 450 / 479 |
| 4 | 128 | 11754 / 1157 / 10597 | 5202 / 441 / 4761 | 1720 / 23 / 1697 | 60611 / 7202 / 53410 | 826 / 450 / 376 |
| 4 | 4,096 | 11751 / 1157 / 10594 | 8622 / 1521 / 7101 | 1836 / 23 / 1813 | 64737 / 7653 / 57084 | 801 / 450 / 351 |
| 4 | 32,768 | 11753 / 1157 / 10596 | 16016 / 5191 / 10825 | 1658 / 23 / 1635 | 51597 / 6090 / 45508 | 1161 / 450 / 711 |
| 8 | 128 | 11809 / 1157 / 10652 | 5340 / 539 / 4801 | 2482 / 46 / 2436 | 86053 / 10553 / 75500 | 900 / 450 / 449 |
| 8 | 4,096 | 11815 / 1157 / 10658 | 11508 / 2700 / 8808 | 2701 / 46 / 2654 | 76191 / 9558 / 66633 | 883 / 450 / 433 |
| 8 | 32,768 | 11809 / 1157 / 10652 | 26347 / 10040 / 16307 | 2707 / 46 / 2661 | 71951 / 8772 / 63179 | 1285 / 450 / 834 |
| 16 | 128 | 13291 / 1157 / 12134 | 6881 / 735 / 6145 | 3812 / 92 / 3720 | 104415 / 13158 / 91258 | 729 / 450 / 279 |
| 16 | 4,096 | 13291 / 1157 / 12134 | 17478 / 5058 / 12420 | 4019 / 92 / 3926 | 103202 / 13034 / 90169 | 988 / 450 / 538 |
| 16 | 32,768 | 13260 / 1157 / 12103 | 47216 / 19738 / 27478 | 3674 / 92 / 3582 | 92231 / 11440 / 80792 | 1784 / 450 / 1333 |

#### Terminal rows at all five widths

| Batch | Cached tokens | Step ms | DRAM ms | Utilization |
|---:|---:|---:|---:|---:|
| 1 | 127 | 17.4871 | 5.0210 | 28.71% |
| 1 | 4,095 | 18.1073 | 5.2913 | 29.22% |
| 1 | 32,767 | 20.0638 | 6.2088 | 30.95% |
| 2 | 127 | 60.6868 | 6.9329 | 11.42% |
| 2 | 4,095 | 62.3317 | 7.7535 | 12.44% |
| 2 | 32,767 | 64.0136 | 8.8420 | 13.81% |
| 4 | 127 | 83.7183 | 9.7459 | 11.64% |
| 4 | 4,095 | 86.5190 | 10.8661 | 12.56% |
| 4 | 32,767 | 86.0460 | 13.5019 | 15.69% |
| 8 | 127 | 111.1863 | 13.5601 | 12.20% |
| 8 | 4,095 | 106.1533 | 14.2376 | 13.41% |
| 8 | 32,767 | 120.3026 | 21.4921 | 17.87% |
| 16 | 127 | 140.2090 | 17.0750 | 12.18% |
| 16 | 4,095 | 134.8629 | 19.3398 | 14.34% |
| 16 | 32,767 | 166.6384 | 34.2220 | 20.54% |

| Batch | Cached tokens | Block mixes + gates + QKV | Attention + O | TP sums + conv | Router + experts | Tail + remaining |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 127 | 5940 / 1157 / 4783 | 3836 / 367 / 3469 | 845 / 6 / 839 | 6027 / 3041 / 2986 | 840 / 450 / 390 |
| 1 | 4,095 | 5939 / 1157 / 4782 | 4515 / 637 / 3878 | 824 / 6 / 818 | 6028 / 3041 / 2987 | 802 / 450 / 352 |
| 1 | 32,767 | 5942 / 1157 / 4785 | 6346 / 1554 / 4791 | 894 / 6 / 888 | 6024 / 3041 / 2983 | 859 / 450 / 409 |
| 2 | 127 | 11322 / 1157 / 10166 | 4523 / 391 / 4132 | 1334 / 12 / 1323 | 42747 / 4923 / 37823 | 760 / 450 / 310 |
| 2 | 4,095 | 11316 / 1157 / 10159 | 5345 / 932 / 4414 | 1403 / 12 / 1392 | 43514 / 5203 / 38311 | 753 / 450 / 303 |
| 2 | 32,767 | 11309 / 1157 / 10152 | 9081 / 2767 / 6314 | 1354 / 12 / 1342 | 41312 / 4457 / 36855 | 958 / 450 / 508 |
| 4 | 127 | 11756 / 1157 / 10599 | 5149 / 440 / 4709 | 1666 / 23 / 1643 | 64228 / 7676 / 56552 | 918 / 450 / 468 |
| 4 | 4,095 | 11757 / 1157 / 10600 | 7066 / 1521 / 5545 | 1836 / 23 / 1813 | 64950 / 7715 / 57235 | 910 / 450 / 460 |
| 4 | 32,767 | 11752 / 1157 / 10596 | 14438 / 5191 / 9247 | 1792 / 23 / 1769 | 56997 / 6681 / 50317 | 1066 / 450 / 616 |
| 8 | 127 | 11808 / 1157 / 10651 | 5226 / 537 / 4688 | 2532 / 46 / 2485 | 90727 / 11370 / 79357 | 894 / 450 / 444 |
| 8 | 4,095 | 11817 / 1157 / 10660 | 10045 / 2700 / 7345 | 2385 / 46 / 2339 | 80848 / 9884 / 70964 | 1058 / 450 / 608 |
| 8 | 32,767 | 11819 / 1157 / 10662 | 24863 / 10040 / 14823 | 2489 / 46 / 2443 | 79818 / 9799 / 70019 | 1313 / 450 / 863 |
| 16 | 127 | 13261 / 1157 / 12104 | 6472 / 732 / 5739 | 3564 / 92 / 3472 | 115890 / 14643 / 101246 | 1023 / 450 / 572 |
| 16 | 4,095 | 13283 / 1157 / 12126 | 16037 / 5058 / 10979 | 3674 / 92 / 3582 | 100794 / 12582 / 88212 | 1074 / 450 / 623 |
| 16 | 32,767 | 13290 / 1157 / 12133 | 45642 / 19738 / 25904 | 3511 / 92 / 3418 | 102503 / 12785 / 89718 | 1693 / 450 / 1242 |

### Tokens 0 + 128

Uninstrumented 0.307171 s, 0.640% useful FPU utilization. The second replay took 0.306323 s, with 0.303812 s between stage clocks. Maximum marker 1.451 µs. Maximum rank spread 0.1803 ms.

| Part | Observed ms | FPU ms | DRAM ms | Gap ms |
|---|---:|---:|---:|---:|
| experts | 231.7074 | 1.3107 | 34.3649 | 197.3426 |
| front_qkv | 27.5350 | 0.4723 | 1.5787 | 25.9563 |
| attention | 17.9400 | 0.0159 | 0.1111 | 17.8289 |
| mlp_mix | 10.0694 | 0.0238 | 0.5551 | 9.5143 |
| project | 7.7343 | 0.1430 | 0.3686 | 7.3657 |
| mlp_tp_conv | 4.0773 | 0.0000 | 0.2246 | 3.8527 |
| attn_tp_conv | 4.0591 | 0.0000 | 0.2062 | 3.8529 |
| other | 0.6895 | 0.0015 | 0.4513 | 0.2382 |

### Tokens 0 + 4,096

Uninstrumented 3.926767 s, 1.706% useful FPU utilization. The second replay took 3.925852 s, with 3.895897 s between stage clocks. Maximum marker 1.457 µs. Maximum rank spread 1.0442 ms.

| Part | Observed ms | FPU ms | DRAM ms | Gap ms |
|---|---:|---:|---:|---:|
| experts | 2447.7940 | 41.9430 | 83.2761 | 2364.5179 |
| front_qkv | 586.8507 | 15.1130 | 17.5343 | 569.3165 |
| attention | 411.8832 | 4.5763 | 3.6777 | 407.3068 |
| project | 200.2392 | 4.5756 | 1.8432 | 195.6636 |
| mlp_mix | 98.5558 | 0.7626 | 16.0402 | 82.5156 |
| mlp_tp_conv | 75.2640 | 0.0000 | 7.0874 | 68.1766 |
| attn_tp_conv | 73.0789 | 0.0000 | 6.4976 | 66.5814 |
| other | 2.2315 | 0.0015 | 0.9372 | 1.2942 |

### Tokens 4,096 + 2,048

Uninstrumented 1.998047 s, 1.737% useful FPU utilization. The second replay took 1.997445 s, with 1.982019 s between stage clocks. Maximum marker 1.438 µs. Maximum rank spread 0.8225 ms.

| Part | Observed ms | FPU ms | DRAM ms | Gap ms |
|---|---:|---:|---:|---:|
| experts | 1217.9025 | 20.9715 | 38.3799 | 1179.5226 |
| front_qkv | 293.3836 | 7.5565 | 8.7671 | 284.6164 |
| attention | 245.9297 | 3.5166 | 2.0193 | 242.4131 |
| project | 100.0704 | 2.2878 | 0.9216 | 97.7826 |
| mlp_mix | 49.2793 | 0.3813 | 8.0201 | 41.2592 |
| mlp_tp_conv | 37.9641 | 0.0000 | 3.5450 | 34.4191 |
| attn_tp_conv | 36.3761 | 0.0000 | 3.2501 | 33.1261 |
| other | 1.1136 | 0.0015 | 0.4686 | 0.6450 |

### Tokens 0 + 32,768

Uninstrumented 34.132772 s, 1.801% useful FPU utilization. The second replay took 34.119769 s, with 33.855182 s between stage clocks. Maximum marker 1.520 µs. Maximum rank spread 2.0931 ms.

| Part | Observed ms | FPU ms | DRAM ms | Gap ms |
|---|---:|---:|---:|---:|
| experts | 19414.4768 | 335.5443 | 604.7626 | 18809.7142 |
| attention | 6143.4139 | 115.4947 | 37.9112 | 6027.9192 |
| front_qkv | 4695.1706 | 120.9040 | 140.2741 | 4554.8964 |
| project | 1601.5041 | 36.6048 | 14.7456 | 1564.8993 |
| mlp_mix | 788.4610 | 6.1008 | 128.3213 | 660.1397 |
| mlp_tp_conv | 609.0670 | 0.0000 | 56.7173 | 552.3498 |
| attn_tp_conv | 585.2449 | 0.0000 | 51.9987 | 533.2462 |
| other | 17.8440 | 0.0015 | 7.4978 | 10.3462 |

### Tokens 32,768 + 2,048

Uninstrumented 2.376791 s, 1.860% useful FPU utilization. The second replay took 2.375114 s, with 2.357001 s between stage clocks. Maximum marker 1.446 µs. Maximum rank spread 1.6666 ms.

| Part | Observed ms | FPU ms | DRAM ms | Gap ms |
|---|---:|---:|---:|---:|
| experts | 1240.3545 | 20.9715 | 46.8091 | 1193.5455 |
| attention | 598.0097 | 13.0067 | 2.9368 | 585.0030 |
| front_qkv | 293.4260 | 7.5565 | 8.7671 | 284.6588 |
| project | 100.0852 | 2.2878 | 0.9216 | 97.7974 |
| mlp_mix | 49.2894 | 0.3813 | 8.0201 | 41.2693 |
| mlp_tp_conv | 37.9722 | 0.0000 | 3.5450 | 34.4272 |
| attn_tp_conv | 36.7489 | 0.0000 | 3.2501 | 33.4988 |
| other | 1.1147 | 0.0015 | 0.4686 | 0.6460 |

**Paired accuracy populations.** Two new CPU tests passed. Alignment on the real arrays checked 462 positions and the identical 436 selected at short, 32K and 131K, plus 67/512/512 targets at 1000, 10371 and 33611 SWE prompt tokens. .017 h implementation and CPU. Retain complete diagnostic populations. Also score the generated portions separately, using time order and recorded prompt boundaries.

**Intermediate KV schedules.** The first four paired banks fit the 9232-page budget with four unpaired banks. Trading one early expanded bank and one late unpaired bank for two compact banks holds bytes fixed. The CPU intervention will measure whether the visits between those boundaries need eight planes. Estimate .10 h build, .04 h CPU, .04 device h per selected schedule. Early eight-plane banks have the same cost as the corrected path. At 32K replacing one unpaired and one expanded global kernel with two compact kernels adds ~.8 ms B1 before local costs. Require a measured accuracy improvement to pay that cost.

#### Rounding of cached values at 32K

The first CPU invocation (.006 h) evaluated the three early routes, then rejected a prefix-only capture missing suffix positions. With the matching suffix-layer files the full test took .0295 h. On each visit sample every 32nd query of the suffix after 32768, keeping full FP32 values of Q, relative logits and sink. Evaluate K/V rounding of both history and suffix in isolation and sum and attend in FP64. The output reference was checked against FP32 at each layer (<10 ppm). Median and maximum relative L2 in parts per million over 48 visits follow.

| Cache | Median | Maximum | Local median | Global median |
|---|---:|---:|---:|---:|
| Single E5M9 | 299.60 | 535.66 | 283.60 | 364.33 |
| Expanded two-term | .1130 | .1929 | .1045 | .1338 |
| Signed nine | .5804 | .9391 | .5433 | .7018 |
| Offset nine | .5801 | .9433 | .5431 | .7064 |

Also apply the local gradient of the FP32 expert decision margin to rounding the keys and values of all preceding visits including the current one. Positive widens the observed gap. In millionths, on positions (9,300), (10,149), (15,839) the single word shifts the gaps by +45.53/+133.53/+57.35, expanded by −.0116/+.0456/+.2508, signed by −.0531/+.0343/−.0146, offset by −.0515/+.0433/−.0563. These are sensitivities only. Cross terms, hardware summation and assignment changes still require device checks. A mixed diagnostic with 18 expanded, 12 compact and 18 single visits can preserve the first three original margins and extend the corrected arithmetic six visits vs the 24/24 split. Also support 12/24/12 and 6/36/6. All layouts use the same bytes and 23 host tests passed across allocation, scheduling, traffic and scoring.

**Signed router control** b74469816bf (.038 h device). 72 short set differences and .000121/.0000246/100% on 553. On the 1066-row SWE sample, 6779 differences beginning at (10,149), .1371/.4961/90.71%. Branch comparisons exact. Step times B1/B16 17.884/128.234 ms at 512 and 17.953/135.257 at 1024. Keep conventional router signs.

**8-row attention control** f265ef4537f (.0252 h device). All 15 ordinary expanded versus small-head calls passed. With cached planes, dense page order and aligned conversion B1 local at 2048 fell 68.05→60.20 µs. B1 global at 32768 fell 354.68→247.12 µs. B16 global at 4096 fell 683.53→488.22 µs. Project 1.17 ms saved per B1 step at 32768 against .98 ms projected before the run. Pending combined validation and separate compact comparison.

At fa63c47ce04 the mixed layout and gradient diagnostic are committed. CPU test cost included above. Agent moe at c97e3aa884e measured new isolated folded medians at B1/3/7/16 of 120.75/287.25/494.16/872.65 µs, all 100 comparisons passed. Relative CPU error 2.97 ppm and additive bias .036 ppm at B16. This uses a new arithmetic order. Require end-to-end validation before adoption.

**Task deadline sensitivity.** Estimate .06 h harness and .002 h CPU for the initial sweep. A saturated B4 schedule with 82 ms steps at 32K would take 3098 s just to generate 37844 tokens, beyond the 3000 s SWE task budget. The critical path to better end-to-end cost includes how concurrent tasks lengthen one another. Estimate each of the two observed workloads separately by the context of every request. Calibrate the prompt and decode estimates with the independently observed smoke-test histograms and 6b2e9b058ab, which ran the same baseline arithmetic. Account for the actual number of launches in prefill.

#### Feedback state restoration

3a3be4d88a9 (.0456 h device) allocated the complete split pool. Per rank DRAM weight bytes 13,951,401,984, cache 19,058,393,088, plans 718,812,160 before warmup. After capture 309,860,352 bytes free. Traces 78,528,512 of 134,217,728. Buckets 1,2,4,8 matched in this run. At B16 the async check passed position 127 then two tokens disagreed with synchronous at 128. This is a blocking failure.

Both replays used the same physical pages. The synchronous check writes position 127 into slot (127 mod 128) mod 3 = 1, also needed for position 124 by the second pass at 127. Thus a matching first greedy token does not imply a matching state. Test the same arithmetic on two independent page sets for the 127-token prefill. Before comparison require all 200058 logits of both prefilled copies to agree for each active row, then require identical token results on all three steps, with the second page unavailable at the first async step as before. Estimate .04 h diagnostic and .05 h device. The additional 31 serial 127-token prefills are expected to add ~10 s.

**Concurrency forecast.** The new workload_budget tool checks the lengths, order and cache hit totals of both smoke trajectories. It fits per-launch cost through the observed 128 and 2048 prefixes, a history slope from first to final 2048, and decode context slope only for the attention stage to avoid fitting differences in active experts. Calibrate on the served totals, attributing non-model time equally to both tasks. This assumes synchronized arrivals, equal history lengths, no tool overlap and no cache evictions. Longer contexts extrapolate the measured 4K–32K attention slope. The .04 h initial tool returned 870.62 and 594.60 s for the original two tasks at B1, matching 1465.22 s by construction. At c97e3aa884e the projected seconds are 1239/802 at B1, 3138/1852 at B2, 4306/2544 at B4, 6488/3844 at B8 and 10105/6045 at B16. This first multi-batch precision checkpoint needs faster expert execution to make concurrent eval viable.

7cc3ceca0a1 (.0136 device h) was rejected at static program validation during wide experts. The CB region ended at 1,556,480, 9,984 bytes into the first live allocation at 1,546,496. The TT_THROW invoked the locked recovery and cooldown. Retired the queued duplicate with offset KV (090898386d5) before it opened any hardware. At 1328 KiB worker size, the 40-page mask ring costs 16 KiB more than the 32-page selection that fit. An independent expert test uses a 1368 KiB worker, which takes space from the code ring and does not address this failure.

In test harnesses only, move 16 KiB of the unused L1_SMALL reserve to ordinary worker memory for the separate-low selection. No model tensor targets L1_SMALL. Allocator sources put the reserve at the top of L1 and determine the beginning of the worker space from worker_l1_size, so 8192 B of reserve should raise the upper limit by 16384 B without moving code or static CB addresses. Expected clearance 6400 B. Estimate .035 h patch and .04 device h retry. No expected performance change vs a fitting configuration. A separately tested 32-page low pass can avoid changing that partition.

At f0aea18adec the first B1 comparison failed during loading of the ordinary (full tile) baseline without typed plane issue. This was before any small-head comparison. The TRISC1 binary contained an unpaired HI20 at 0xf0d0 for ink_residual<false>, with the path jumping to 0xd7d4. The earlier fix only guarded weight masking, while this uses the activation path. Keep the same tiny SFPU wrapper out of line for either eight-plane build so the two halves of the address occur in one block. The estimate remains under 10 µs per step. Estimate .035 h diagnostic and .025 device h retest. The 256874dde14 helper supplies the separate-low L1 reservation to the four harnesses addressed here.

At c97e3aa884e B2/B4 the two mixing stages together cost 8.064/8.500 ms at 32768 vs 4.393 at B1. On B2 the plain front accounts for 49.15 µs/visit. A B2 worker consumes only 18432 bytes, one eighth of its 147456-byte tile delivery. A B4 worker consumes a quarter. On local attention and MLP the most heavily used source injects 72×6144 = 442368 bytes per phase, 10.24 µs ideal injection vs 1.28 or 2.56 for compact sends. At 16 bytes per cycle the added local copy costs at least 1.71/3.41 µs of load/store service. Test both one contiguous unicast per producer and consumer, and 24 rotated pulls per consumer with separate phase offsets. Expect a further 7–14 µs per phase, ~.67–1.34 ms per B2 step. Estimate .08 h implementation and .03 h device.

The loader failure at f0aea18adec used .0463 device h before watchdog exit, triage and locked recovery. fb750a17304 applies the callback fix. All 24 CPU layout and score tests passed including the L1 reservation. The compact delivery experiments require the corrected QKV and expert input terms on both phases. Each producer emits rows of 96 high and 96 low values. The pull version gives the MLP stripe an independent 4096-byte source offset so it cannot overwrite outstanding QKV reads.

The previous unmatched callback occupied >4 minutes including the device cooldown. A CPU-only relink of that run's archived TRISC1 object using the Blackhole JIT flags and its own weakened firmware reproduced the entire disassembly byte for byte at O3 and located the same unmatched callback at 0xf0d0. O2 and Os retained the defect. Estimate .055 h to reproduce with fresh source and check the pending configurations before the next device slot.

The original source built offline with its archived descriptor and O3 reproduces the identical f0d0 mismatch. On the same descriptor the corrected standard baseline, tiny, tiny with cached dense pages, compact B2 and original folded B2 cases all linked without an unmatched callback. Elapsed ~.037 h including JIT source inspection and the two scratch-directory setup corrections.

At b5476a5222d the first six visits of the signed control reproduce the earlier device expert assignments. Differences vs FP32 over 32768 tokens per visit are 1/0/2/0/1/3. The first differing input (0,11220) had a margin of .5066 millionths in FP32, .0447 with FP32 projection on the TT inputs. Scaled signed six-bit QKV passed all 196608 router comparisons with no different set and raised that margin to .7749. Scaled WO alone still missed it. Evaluate the full 48-visit propagation for these combinations and offset KV with a single shared immutable backbone, keeping the short aligned reasoning suffix and SWE generated-only scores separate. Estimate .08 h build, .07 h hardware vs .03–.04 h per independent load. This diagnostic measures eager wide arithmetic. It cannot justify a release without exact replay, teacher checks and measured served speeds.

**Completed early comparison** b5476a5222d (.0387 device h). Of 196608 rows the control changed 7 expert sets. Signing just the router changed 8, scaled signed WO 6, scaled signed QKV zero, both scaled 1 and both plus signed router zero. Isolated input error and router error canceled on one row in the final case. The QKV-only comparison matched the original CPU choice and the CPU choice on the new inputs at all six visits. Neither this sample nor a short task score selects the final release. In the shared screening job check the complete 48 stages, both corpora and all four shards of expert records.

#### Two-row projection and scaled arithmetic scheduling

At 090898386d5 (.0092 device h), B2 projected rows folded into spare operand positions gave 5/5 exact visit outputs and saved 38.12/35.51/38.53/24.72/26.51 µs on visits 0/5/18/23/47. Mean projected step saving 1.57 ms. The equivalent B4 saving was .19 ms with 5/5 exact. Recheck with new expert schedule before selection.

The current half_inputs helper sets 8×32 geometry for every left FP16 operand if the head option is present. Only the attention operands are actually eight rows. Make this a separate format choice for the controller and QKV operands, guarded by an explicit scaled signed schedule. The output rescaling, cache and FPU work are unchanged. The isolated head bound from f265ef4537f remains 1.17 ms B1 at 32K and should apply to a scaled QKV candidate independently. Also allow a shared scaled QKV matrix across paired/ordinary visits only when retaining identical signed QKV throughout. This would leave capacity unchanged at 1M, while preserving the early scaled precision of b5476a5222d. Estimate .09 h engineering and .04 h device.

090898386d5 (.0470 h device) signed split 24/24. Prefill 128/4096/32768 = .21843/3.11944/28.20689 s, useful FPU .901/2.147/2.179%. At the 436 positions from the real prefix, .0088941/.017149/97.48% vs .0090705/.018778/97.48% at 706ca7fb41b. After the boundary row the next four buckets were 93.75%, 99.22%, 99.21%, 98.08%. All resumed logits equaled consecutive ones. It changed 214830 expert sets out of 1572864 vs 213817 for the control (first both at 0,11220). The weak first bucket still warrants the scaled run. All 12 cache/transition host checks passed with the new geometry and negative cases intact.

Four offline TRISC1 builds of e1d2907e9ef (B1/16, first/last visits) passed the relocation scan. Shared QKV projection weights stay in place when the KV cache changes precision.

**Later QKV schedule.** Current scaled QKV performs eight masked operations per term. With 2048 rows on 96 distributed workers, 64×70×72×2×8 tiles at 64 cycles and 1350 MHz cost at least 2.55 ms per visit. The dense product costs .319 ms on the same workers. At 24 later visits, the floor difference is 53.5 ms per 2048 and .856 s per 32K. At B2 the isolated folded savings were about 33 µs/visit and dense QKV should remove another ~20 µs/visit. Test moving the sign of odd contracted columns onto both activation terms, retaining the identical 16-bit weight bank and two output scales. This saves the lane masks but changes product rounding. Require the full short and long precision and determinism checks. Estimate .12 h engineering and .05 h initial device. In comparison, a direct repeat of the prior fused WO/TP implementation on 36 product workers would cost ≥2.33 ms for masked WO alone, vs 2.85 ms for both on the present path, even before accounting for activation sharing, lane assembly or the transfer tail. Prioritize the QKV comparison.

The dense post-boundary experiment passed all 13 host cache and weight layout tests. Three native TRISC1 builds at 1, 4 and 16 users on visit 47 also passed. Use the same physical weights to compare every six-visit transition up to 24 both with and without later masks, plus the mixed 12/24/12 bank control. Estimate .04 h screen. The dense and masked paths both split the 16-column fragments at the same precision. For the dense case, bit 31 of the FP32 input toggles on odd columns before decomposition.

**Prefill routing.** At 549454afd5d visit zero, 128 and 2048 tokens reached the routing barrier after 540 and 1698 µs. Four columns of eight masked router planes require 2304 tiles or 4718592 bytes per 16 tokens. The 37.75/603.98 MB per rank imply DRAM floors 73.73/1179.65 µs. At 2048 the maximum per-worker input is two such slabs, 9.44 MB, at least 218 µs per receiver for a 32-byte NoC at 1350 MHz. Try feeding each consumer from an immutable set of weights read in 16 KiB messages with several requests in flight. Up to four replicated banks, each distributed over 96 cores, cost 36.86 µs at peak DRAM bandwidth. This use of CB47 ends before the first global dispatch barrier and starts after the 32 KiB of router counts. Estimate .11 h coding plus .025 h device for the standalone comparison. Target 15–40 ms per fully masked 2048 chunk before changing the transition point. The router matrix shape, partial order, bias, sigmoid and selection stay fixed.

01e1de2cd90 completed in .0471 device h. The two independent page sets matched all prefill logits and all feedback comparisons at 127, 128 and 129 in each of the five buckets 1/2/4/8/16. At B16, 128 tokens each, packing 16 cold prompts took 1.30179 s vs 2.94580 s serial, saving 1.64401 s (55.8%). The following decode was exact. After capture DRAM free 309860352 bytes per rank, 78528512 trace bytes used. This validates allocation and short reuse at 1M capacity.

**Router bank storage.** Checked 55296 packet mappings across 1/2/4 copies and all readers. On the 108-worker team CB47 is 116 pages with at most 67 half-kilobyte count records at its start until the dispatch barrier. The temporary uses pages 20–115 and no additional L1 allocation. Each of up to 64 consumers waits for all 96 staging workers before reading. Semaphore 5 belongs to the reader before its first W2 use.

At fb750a17304 (.0120 device h), 30/30 full decoder comparisons with small-head tiles were exact vs the full tile baseline on visits 0,5,18,23,47 at B1 and B16. All three new modes were faster on average. Small, small+cached and small+cached+dense improved B1 by 4.40, 3.48 and 6.84 µs/visit at the short fixture, B16 by 2.86, 4.07, 5.59 µs/visit. Need a real 32K profile to confirm the 1.17 ms forecast.

Estimate .055 h for a 32K transition sweep driver and .02–.04 device h per case. Reusing just the immutable weight bank saves roughly 30–45 s per additional case. Keep cache allocation, trace warmup, full-length prefill, route comparison, autoregressive teacher forcing, cold and resumed suffix checks separate. Compare against fully expanded with the same precision on the same 436 examples. Project ~.86 s for each dense 24-visit tail. Reducing precise coverage by another six visits saves at most one eighth of 1.24 s experts, .60 s attention and .10 s WO per 2048, at most 3.88 s per 32K before charging the faster substitutes.

**Short router target.** In a 128-token launch, 4 of 108 workers evaluate eight 16-token slabs. Each worker serializes 2×4×8×72 HiFi4 tile products (218.45 µs at 1350 MHz) and 32 scans of 128 candidates. The 4–5 µs/scan measured in earlier selection work alone imply a ≥112 µs saving from reducing the serial length to 4 scans per worker. Split the columns over four workers, keep stable row order and send selected records to the original row owners. Use 32 workers on 128, 64 on 256 and two workers per slab at 512. Per-worker product floor for 128 is now 27.31 µs (576×64 / 1350 MHz). Target 150–300 µs per early visit, or 3.6–7.2 ms at 24 visits. Estimate .095 agent h and .025 device h.

At fb750a17304 the separate-low integration passed (.0307 device h). All expert selections and 200058 logits per position matched across wide, narrow, batched and independent decode. 553 short .000001409/.000008354/100%, no changed sets. SWE 1066 .00065514/.0008698/99.62%, 129 changed starting at (33,233), exactly recovering 8b02e48168f. Prefills 579/1066 took .69282/1.10488 s. B1/B16 decode 17.381/88.410 ms at 512 and 17.445/93.639 ms at 1024.

The host enumeration of all 512 lengths verified complete coverage of active tokens without cross-row writes, plus every dispatch notification count and score group. Separate areas of CB42 hold the current 1024-byte score row, 32 returned records and up to eight outgoing records. Semaphore IDs 0 and 1 are retired before dispatch on all active workers. CB44 retains the scores until all recipients deliver their selections, even if the local reader retires earlier. No extra static L1.

At f81989a9111 (.0116 h), both compact activation variants passed all 20 comparisons at B2/4. The push schedule saved 35.02/21.00 µs per visit, receiver pulls saved 39.34/32.06. Project B2/B4 step gains of 1.89/1.54 ms for receiver pulls over the original. Folding and compact rows have alternative consumer layouts, so do not add their measured savings.

**Eliminate an intermediate activation copy.** The receiver-pull and folded variants have distinct input layouts. At B2/B4 the combined graph can consume 18432/36864 bytes per worker directly from the landing buffer and skip retile-to-CB0 followed by a new pass over CB0. The 36864/73728 bytes removed per worker cost at least .85/1.71 µs at 32 bytes/cycle, plus instructions and synchronization. Estimate .07 h implementation and .016 h board time, target 3/5 µs per visit incremental, in addition to the larger savings from using both existing schedules together. For the first tile only, a temporary in CB0 keeps the original activation rows valid. Verify every source and destination on CPU and require exact decoder outputs.

The CPU index replay recovered all 9216/18432 contiguous words and verified the source was still intact at every vector read. With four live rows per group, the last input word of group zero is 767, below the start of destination tile one at 1024. Tile zero alone needs staging. Compare against direct row pulls with and without a separate fold.

**Reporting the short sweep.** Estimate .04 h for checking the 553/436 reasoning rows, 1066 whole SWE and 67 generated rows and assembling a table directly from the logged values. Keep whole-sample numbers alongside reply-only results. Check that bucket populations and per-visit route counts agree with the totals. This is model output at the prompt projection before the device sampler. No served result is inferred.

#### Projection and cache arithmetic at 7ca249d9f7f

.1199 device h, 12 complete prefill cases. Each cell gives KL mean / p95 / top-1 %. Changes count position/visit pairs with a different expert set, then the first visit,position (zero based). Exact decoder replay is separate. Input and output mean scaled signed QKV and scaled WO, both uses the two together, router adds sign compensation on the router. The control uses signed BF16 QKV with four lane sums, signed TP outputs, masked expert high terms and expanded two-term KV. Offset uses compact nine-bit corrections throughout. Mixed N allocates N expanded visits, 48−2N compact and N single-term. Split is 24 expanded followed by 24 single-term. Expanded here refers to both hardware FP16 terms, each rounded to the respective device input width. All scores compare against the same CPU FP32 reference.

| Case | Reasoning 553 | Matched 436 | Changed sets | SWE 1066 | Generated 67 | Changed sets |
|---|---|---|---|---|---|---|
| control | 1.4087e-06 / 8.3536e-06 / 100.00 | 7.9905e-07 / 6.2801e-06 / 100.00 | 0 | 0.00065514 / 0.0008698 / 99.62 | 2.7681e-07 / 6.0465e-07 / 100.00 | 129 at 33,233 |
| input | 1.4038e-06 / 8.2905e-06 / 100.00 | 7.9784e-07 / 6.2555e-06 / 100.00 | 0 | 0.0020051 / 0.0027405 / 99.25 | 9.6352e-07 / 3.1963e-06 / 100.00 | 268 at 25,712 |
| output | 0.00012087 / 2.4918e-05 / 100.00 | 0.00015233 / 3.2866e-05 / 100.00 | 72 at 26,293 | 0.0020046 / 0.0027309 / 99.25 | 6.6958e-07 / 2.3188e-06 / 100.00 | 264 at 25,712 |
| both | 0.00012106 / 2.4986e-05 / 100.00 | 0.00015256 / 3.2913e-05 / 100.00 | 72 at 26,293 | 0.044235 / 0.064431 / 97.09 | 9.6456e-06 / 6.1797e-05 / 100.00 | 1499 at 15,839 |
| both_router | 0.00012053 / 2.3157e-05 / 100.00 | 0.0001519 / 3.2834e-05 / 100.00 | 72 at 26,293 | 0.00216 / 0.0026643 / 99.34 | 6.4228e-07 / 2.6734e-06 / 100.00 | 257 at 25,712 |
| offset | 0.0001293 / 3.5285e-05 / 100.00 | 0.00016302 / 5.5014e-05 / 100.00 | 90 at 26,293 | 0.002012 / 0.002876 / 99.25 | 9.8369e-07 / 3.449e-06 / 100.00 | 276 at 25,712 |
| offset_input | 0.00018997 / 0.00015011 / 100.00 | 0.00023996 / 0.00036568 / 100.00 | 215 at 20,485 | 0.0020046 / 0.0027328 / 99.25 | 9.4671e-07 / 2.6477e-06 / 100.00 | 267 at 25,712 |
| offset_both | 0.00019063 / 0.00015057 / 100.00 | 0.00024079 / 0.00036551 / 100.00 | 215 at 20,485 | 0.13708 / 0.49609 / 90.71 | 0.00014941 / 0.00057509 / 100.00 | 6779 at 10,149 |
| mixed18 | 0.0003682 / 0.00097077 / 99.82 | 0.00018053 / 0.0004788 / 99.77 | 201 at 26,293 | 0.01112 / 0.014907 / 98.41 | 3.7659e-07 / 1.9304e-06 / 100.00 | 458 at 30,706 |
| mixed12 | 0.00047756 / 0.00057809 / 100.00 | 0.00036281 / 0.00040711 / 100.00 | 131 at 26,293 | 0.0048167 / 0.00058867 / 99.72 | 1.2499e-07 / 8.2455e-07 / 100.00 | 118 at 36,8 |
| mixed6 | 0.00019215 / 0.00014153 / 100.00 | 0.00024248 / 0.00036178 / 100.00 | 218 at 20,485 | 0.14259 / 0.52834 / 90.99 | 0.00020462 / 0.00081605 / 100.00 | 6757 at 10,149 |
| split | 0.0012798 / 0.0036139 / 99.10 | 0.00074329 / 0.0017383 / 99.08 | 519 at 24,95 | 0.042046 / 0.049005 / 96.72 | 2.0215e-06 / 6.1438e-06 / 100.00 | 1094 at 24,387 |

All 12 generated-only top-1 rates were 100%. However, offset_both and mixed6 regressed on prompted tokens at (10,149). Combined QKV/WO regressed at (15,839), fixed on this sample by adding router signs. Control and mixed12 have the best joint top-1 results. The latter has higher mean KL on both corpora despite 99.72% SWE agreement. Check long positions for the fast variants, with the same prompt coverage and precision controls. Reject the severe prompt regressions.

**Reduction barrier.** B5f804934fe recorded the last 2048-position local partial near 48.3 µs, followed by head gathering, combination, multicast and release. The first shared arrival need only cover the 32 stripes that own a given KV head. With a 72-way barrier removed, forecast .8–2 µs saved per visit plus any overlap from completing the earlier head group independently. Use the existing leader's counter only for the last global release. The first two epochs are unchanged. The six head workers have private unused counters at the corresponding address. Limit to direct B1/B2; keep all other cases unchanged. Estimate .08 h design and verification, .025 h device. Also compare a second approach sending the B1 partials directly into the head receivers before notification, avoiding up to 32 remote reads of 640 bytes per receiver (≥.47 µs link time plus issue).

At 891a33f7e3d both native B2/4 TRISC1 builds passed the relocation check. All 13 CPU cache tests also passed after adding the independent head options. The SDPA experiment compares the direct baseline against six local arrival counters, then adds B1 partial delivery. It retains B16 as a control. All area movements are inside the existing CBs. The writer observes the same 9-page metadata ring as the V stream. Each consumer owns its counter, resets it before producing a gate result, and uses only the first 32 partial slots.

**Independent folded expert sums.** At 38e2df9c00c the grouped expert products measured 104 µs B1 and 886 µs B16. Over 48 visits the expected difference between 1.936 ms B16 separate-low and .886 ms folded is 50.4 ms, a large share of the 88.4 ms B16 at 512 on fb750a17304. Prioritize full-depth verification at .04 h device and .04 h for scheduling. The folded method groups K mod 8 in spare rows, then adds eight groups with a balanced tree and accumulates W2 in expert order. Visit-level error fell by about half on two trials, but route differences can grow through recurrence. Keep the signed projection and TP control used at fb750a17304, with validated WO and controller folds and cached 8-row attention heads. Also measure short prefill since 128 on the isolated visit took 3.139 ms vs 4.98 ms, but 2048 took 28.39 ms vs 22.84 ms.

**Controller warmup failure.** e1d2907e9ef reached .00119848/.00257561/99.46% on 553 positions with 386 changed expert sets (first visit 24 token 346), then stopped in the B1 decoder after both 16-row warmups. Automatic triage found all chips at operation 814, before QKV. On the controller up projection UNPACK was in local.hpp:194, PACK reserving the fourth 8-page mask block with 24 pages still outstanding in CB60, and Math blocked on its address mailbox. The watchdog killed the job at .0815 device h including triage and reset the chips. Cancelled the queued db935a56eb3 run with the same controller options before board acquisition. Scheduled the changed expert tree separately at a1a38dfb1d5 without the two B1 controller and WO changes. Estimated .045 device h.

**Head-plane prefetch.** Use a second 4 KiB group in CB59 to overlap expansion of the next four tiny high factors with matmul. With the cached query this removes three mailbox synchronizations from each 4-tile PV product, including each local 128-token partition. Bound by the plane expansion and QK/PV time. Expect 1–4 µs per active visit at 512 positions. Assess at B2/4/8/16 with the compact-row trials. Reject a burst path that assumes a 32-row MOP. Estimate .04 agent h plus .03 device h.

**Router staging results.** e60f0828256, .0123 device h. Staging the 4.72 MB of masked router weights on 96 workers gave the following times in microseconds. All 16 comparisons matched with zero delta and zero route changes at visit 0. One copy is preferable at 128 and 2048. It saves 4.15 and 10.82 ms respectively projected over 48 visits, below the 15–40 ms forecast. The second copy only helps at 512. No reason to replicate four times.

| Rows | Streamed total | One copy | Two copies | Four copies | Route alone, streamed to one |
|---:|---:|---:|---:|---:|---:|
| 1 | 538.88 | 524.16 | 510.39 | 534.44 | 195.34 to 151.56 |
| 128 | 4959.71 | 4873.19 | 4899.06 | 4929.76 | 538.28 to 451.87 |
| 512 | 8373.40 | 8314.71 | 8284.55 | 8322.43 | 622.04 to 546.50 |
| 2048 | 22863.84 | 22638.32 | 22678.47 | 22738.50 | 1698.99 to 1494.69 |

**Contiguous router products.** At 2048 the 64 active workers each make two passes of 4 × 8 × 72 HiFi4 matmuls, 218.45 µs at 64 cycles per tile vs 1494.69 µs measured with one copy. Moving the repeated 604 MB on chip may already dominate. Issue eight K steps per call with the same partial registers and plane order, targeting 80–200 µs per visit at 2048 and 20–60 µs at 128. Estimate .045 agent h plus .02 device h. At e055f7dd3ac all 16 cache tests and all four TRISC1 loader checks passed.

**One stage at a time.** At 596a74b267b the scaled shared bank with 24 paired visits matched 99.46% on the short text and 97.00% on the first SWE exchange. At 12 visits those values fell to 98.73% and 90.90%. Both matched 67/67 generated tokens. Test each of the three remaining dense computations independently on unpaired visits. All use the same weights and KV precision. Affected B1 ceilings from c97e3aa884e are at most 2.3 ms in the front and gates, 3.0 ms in attention and WO and 3.0 ms in the experts. In the compact middle test ordinary expert products, with up to half of the 2.448 s expert stage at 4096 affected, and repeat with the late controller and WO kept precise. Estimate .06 agent h, .09 device h. No production switches.

#### Shared scaled QKV and late precision at 596a74b267b

.0939 device h for all nine cases. Each cell reports mean KL / p95 KL / top-1 percent. Set changes include the first affected visit and position. The suffix dense moves the alternating signs from the accumulator to the input and uses the dense product after the split.

| Case | Reasoning 553 | Matched 436 | Changed sets | SWE 1066 | Generated 67 | Changed sets |
|---|---|---|---|---|---|---|
| split24 | 0.0011985 / 0.0025756 / 99.46 | 0.00057389 / 0.0018235 / 99.54 | 386 at 24,346 | 0.032784 / 0.037501 / 97.00 | 6.9311e-06 / 1.6015e-05 / 100.00 | 1084 at 24,387 |
| split18 | 0.0011317 / 0.0045731 / 99.46 | 0.00071128 / 0.0021937 / 99.54 | 720 at 18,528 | 0.080149 / 0.20367 / 94.09 | 3.9269e-05 / 0.00013572 / 100.00 | 3214 at 18,42 |
| split12 | 0.0025369 / 0.0081431 / 98.73 | 0.0014743 / 0.0051809 / 99.31 | 1463 at 14,285 | 0.11906 / 0.38489 / 90.90 | 8.0887e-05 / 0.00046683 / 100.00 | 6384 at 12,395 |
| split6 | 0.0069692 / 0.017986 / 97.11 | 0.0036852 / 0.0093079 / 97.48 | 2992 at 6,568 | 0.24691 / 1.1578 / 86.40 | 0.00014775 / 0.00026108 / 100.00 | 10518 at 6,76 |
| split24_dense | 0.0013881 / 0.0039094 / 99.10 | 0.00063604 / 0.0016121 / 99.31 | 518 at 24,95 | 0.038342 / 0.051193 / 96.62 | 1.0552e-05 / 3.8133e-05 / 100.00 | 1150 at 24,387 |
| split18_dense | 0.0016424 / 0.0049025 / 99.46 | 0.00071763 / 0.0020709 / 99.77 | 671 at 19,539 | 0.08623 / 0.25176 / 93.53 | 1.4591e-05 / 6.2328e-05 / 100.00 | 3769 at 18,888 |
| split12_dense | 0.0024021 / 0.0082611 / 98.92 | 0.0013852 / 0.0050517 / 99.77 | 1510 at 13,487 | 0.10663 / 0.4031 / 90.99 | 0.00023989 / 0.00037887 / 100.00 | 6643 at 12,395 |
| split6_dense | 0.0033147 / 0.010541 / 98.55 | 0.0022698 / 0.0073345 / 99.08 | 1952 at 8,358 | 0.27682 / 1.4327 / 86.96 | 0.0002242 / 0.0012312 / 100.00 | 11392 at 6,111 |
| mixed12_scaled | 0.00027143 / 0.00050775 / 100.00 | 9.9841e-05 / 0.00033882 / 100.00 | 122 at 26,293 | 0.0054062 / 0.0057793 / 99.16 | 1.2293e-06 / 4.2135e-06 / 100.00 | 335 at 25,712 |

The first 67 generated positions all agreed on top-1 even with very different first-exchange errors, so retain the full diagnostics. Moving the switch earlier than 24 loses at least six points on the full exchange. Dense late QKV does not recover the regression. The mixed layout (12 expanded, 24 compact, 12 unpaired) with scaled QKV holds 100% on both reasoning sets and 99.16% on the full exchange. Ordinary signed QKV with that cache held 99.72%. Carry both to the long controls. At c3de2dae880 all 17 host tests passed, including the independent transitions and per-visit cache strides.

**Sharded router reader offset.** At f0da56c5096 (.0056 device h) 1 and 17 rows were exact, with routing taking 54.60 and 70.94 µs. At 128, 635866 of 1179648 values differed from the single-step reference, max .005548. Each active owner on the four-column schedule publishes 72 pages into the 144-page activation ring CB7. The second data mover still calculated its offset for 32 rows per owner, where only a partial final block rotates the ring. This can mix the lower activation term of a reused expert with another wave. Compute the phase from the exact same group as the writer. The host check enumerates 55296 worker and length pairs and 221184 wave addresses. Repeat with no shared bank, one copy and four copies on two visits. Estimate .025 h agent and .035 h device.

**Same-trace comparison at 32K.** The new real_history option retains the 32K result, scores the actual B1 plan for the following 461 tokens and checks the logits at every complete replayed page against those decoded one at a time. This fits the 436 measured positions in the timing trial for roughly 10–15 extra seconds. Select mixed12 ordinary signed QKV as the first 1M-capacity control, with a separate low expert product, small attention operands, compact rows B2/4, and a single router copy on the masked visits. Leave the sharded-column experiment out pending validation. All fifteen native TRISC1 builds passed relocation checking. Based on the separate-low measurement and the single-layer timings, expect 70–95 ms at B16 and 16–20 ms B1 at 32K from 158.17/20.30 ms fully expanded. Estimate .045 h implementation, .075 h device.

**Carry the extra correction bit.** 2d10ce94aef full scaled QKV at 32K measured .003761/.010505/97.02% at 436 positions with 170101 changed expert sets vs 213817 at 706ca7fb41b. The first six visits match every set vs seven changes previously. The first departure was visit 6, token 22966, with 0.05960 × 10⁻⁶ margin. Splitting at 24 held 97.48% and improved mean KL to .002938, with 170656 changed sets. The mixed-precision hardware budget at 1M makes expansion speed important. In earlier tests f265ef4537f, the compressed offset format cost 653 µs vs 355 µs on a B1 32768 global layer and 100.4 vs 67 µs on a local layer. Four compact groups therefore cost about 1.86 ms/step.

At 0a1c1d43ddc all 30720 normalized RHS words were invariant to toggling the last bit under QK and PV. Add 1 to bit zero of the high KV word while subtracting nine from the exponent and reversing the sign. The carry produces the missing low mantissa bit in position one. Zero the denormal lanes as before. This removes two of about ten vector instructions on the expansion path. Target .20–.37 ms per B1 step at 32K. Estimate .05 agent h and .02 device h for two vector lengths checked against both physical pages and outputs.

#### Long replays on shared scaled weights, 2d10ce94aef

This .1554 device h sweep uses the same physical projection and router weights for five different prefill and decode schedules. Every case passed cold vs resumed and teacher vs last prefill logit checks. Recording the final prompt chunk and replaying without recording gave identical logits. In 48 × 32768 expert sets, all ordered selections were identical up to the stated switch, then the sets were compared after sorting all eight expert IDs. Times include the router recording kernel. Dense24 changes the signed QKV products after the switch.

| Schedule | 128 s | 4096 s | 32768 s | Mean KL | p95 KL | Top-1 | Changed sets | Changed vs full |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| full | 0.28991 | 3.74714 | 32.69650 | 0.003760956 | 0.01050491 | 97.02% | 170101 | 0 |
| split24 | 0.20903 | 3.05993 | 27.76950 | 0.002937565 | 0.0110902 | 97.48% | 170656 | 49935 |
| split18 | 0.18896 | 2.88505 | 26.48420 | 0.004762635 | 0.0185884 | 96.79% | 173021 | 112690 |
| split12 | 0.17126 | 2.73406 | 25.41103 | 0.009921501 | 0.02545199 | 96.56% | 221705 | 206834 |
| dense24 | 0.20350 | 2.93936 | 26.80049 | 0.002957494 | 0.01154305 | 97.25% | 170612 | 49906 |

The 24-visit split slightly improves agreement on the long set over the fully paired control and gives the best mean KL here. Switching at 18 or 12 loses short and long accuracy. Dense24 saves a further .969 s on the long input, but has higher short and long error. Keep split24 as a comparison for the mixed and per-stage alternatives. These are decoder diagnostics. No API change.

**Prompt widths.** With the 139 recorded SWE requests, replaying the uncached length distribution using the seven current powers of two calls 419 wide traces including 30 full chunks. The measured 128 and 2048 slope at c97e3aa884e gives .197 s of fixed cost per call. Extra widths of 96,192,384 reduce that count to 337, saving up to 16.16 s in this two-task sample before allowing for width-dependent efficiency. Adding 768 gives 322. A dynamic program over all exact sums of these widths gave the same counts as the largest-first policy. The 672 extra rows need roughly 120 MB at 718.8 MB for all seven existing widths plus decoder plans, within the 310 MB free before reserving the 32 MiB byte workspace. A fourth extra width doubles that allocation for just 15 launches. Start with three, preserving working space for vLLM. Compare full new and baseline logits on non-page-aligned suffixes and following single-token decode. Estimate .06 agent h and .07 device h. Carry experiment at 72e789bd457 passed the exhaustive host comparison over both signs, 31 exponents, 1024 high fractions and 256 bytes.

#### Independent attention arrivals and direct placement

404dc7a1991 completed in .0173 device h with exact cache, projection and output checks for all 18 replays. Times in microseconds per isolated attention visit.

| Batch | History | Common barrier | Per-head counters | Counters and direct B1 placement |
|---:|---:|---:|---:|---:|
| 1 | 128 | 50.286 | 47.043 | 48.013 |
| 1 | 2048 | 60.170 | 59.964 | 57.633 |
| 1 | 32768 | 248.571 | 240.104 | 241.262 |
| 2 | 4096 | 138.887 | 132.603 | 132.689 |
| 2 | 2048 | 74.016 | 70.924 | 69.955 |
| 16 | 4096 | 480.225 | 485.708 | 475.188 |

Use direct placement in the next comparison for its improvement on the 40 local visits. The projected saving is .160 ms per step on B1 32K. At B16 the alternate synchronization does not execute. At a20171660a7 B2/4/8/16 folded expert transfers saved 48/80/121/208 µs per visit, projecting 1.15/1.92/2.90/4.99 ms respectively on 24 paired visits. Build-check the combined B1/2/4/8/16 images with the scaled QKV bank and two cache schedules. Estimate .03 h agent and .02 h CPU wall.

**Capacity and time control.** The final 512-row standalone global visit at 1048064 used 8192 physical addresses at a1a38dfb1d5, representative repeated prefix. Expanded 403.54 ms vs packed with scratch 417.35 ms, exact cache and output. This is not a full prefill. The linear slope projects roughly 57 minutes over eight such visits and 512 chunks, before other stages. Both joint expert and head builds passed the native relocation check (10 images split, 15 mixed, .010 wall h).

**Evaluation concurrency.** The synchronized workload estimate assumes all requests arrive together. Recovered tool waits independently from the timestamps on 64 and 75 assistant steps and non-streaming completion durations, without inspecting reply contents. Total waits after the first response were 60.71 and 220.01 s, median ~.3 s, longest 31.35 s. At B4 some slots will be vacant during those waits. Estimate .08 agent h and .006 CPU h for event-driven timing on those two workloads at candidate history costs. Evaluate time to the 3000 s cap separately from overall throughput. No change to the harness timeout or score.

**Recorded timing simulation.** The queue_budget tool uses only length and time information, calibration to 4b7a2a12817 engine TTFT, output rate and wall time, and fixed 3000-second deadline accounting. With the two tasks in order, the solo control at 6b2e9b058ab recovered the observed 1465.22 s to within 1 µs. The per-turn tool gaps are nonnegative. Cumulative estimates below are for 50 repetitions of each task with their measured prefix hits. This tests throughput and deadline sensitivity, not performance on the actual 100 distinct issues. New arrivals wait for the current step, prefill serializes, active decode cost follows the longest request in the next power-of-two bucket. Setup and verifier overhead are outside agent time, charged equally to tasks. Runs exceeding the deadline continue in the timing model so the projected hours do not get an artificial benefit from failures.

At c97e3aa884e measured step costs, 7 widths give B1/B2/B4 28.35/30.71/24.85 h with p90 agent times of 1072/2501/4420 s. The extra widths save .279/.310/.266 h. The B4 case exceeds 3000 seconds on half the simulated tasks. This older configuration cannot meet the B4 objective. Calibration and replay took ~1 s CPU per configuration. The final forecast will use the joint measurements and the new short eval.

At a1a38dfb1d5 the standalone correction window run failed the optional native conversion comparison after passing physical pages. Native changed about 1.1% of outputs. Exclude it. The exact 32768+512 wide trials measured 13.721 ms baseline, 12.730 ms deferring softmax work, 12.802 ms using the shared base for PV, 12.215 ms with staging and both options. Retain only after full coverage.

**Single-row mismatch.** a1a38dfb1d5 measured .699 s for 579 rows in the full folded expert test. KL .000001418/.000008400, top-1 100%, zero expert set changes. All 579 rows matched narrow B16 chunks exactly, then all 200058 B1 logits differed from the first fork at 512, peak 2.552. Reject until fixed. The new test records the first mismatched attention or expert branch against a simultaneous independent B16 fork before performing the same strict checks. Independently vary the expert handoff, head operand shape and QKV tile construction without changing arithmetic. Estimate .06 h agent, .06 h device. e055f7dd3ac (.0051 h) stopped at the B8 assertion for options meant for B2 and B4. Its single-layer harness passed the options directly. Repeat with per-batch scheduling, keeping the guard.

#### Role of individual corrections at c3de2dae880

.1151 device h. Same columns as the last sweep. The split24 tests restore individual or combined high-product masks from visit 24. The first two mixed12 tests disable the expert masks on visits 12–35, the second also restores the late controller and WO. Mixed12_all uses all masks to the end. The cache storage changes independently.

| Case | Reasoning 553 | Matched 436 | Changed sets | SWE 1066 | Generated 67 | Changed sets |
|---|---|---|---|---|---|---|
| split24_ctrl | 0.0014132 / 0.002189 / 99.64 | 0.00070702 / 0.00082009 / 100.00 | 351 at 24,346 | 0.017409 / 0.030063 / 96.62 | 1.2837e-05 / 2.1278e-05 / 100.00 | 1177 at 24,164 |
| split24_wo | 0.0012496 / 0.0025957 / 99.28 | 0.00073088 / 0.0011881 / 99.31 | 335 at 24,126 | 0.026871 / 0.033788 / 97.56 | 3.3642e-06 / 1.8013e-05 / 100.00 | 1055 at 24,387 |
| split24_expert | 0.00088585 / 0.0021223 / 99.82 | 0.00081209 / 0.0015159 / 99.77 | 419 at 24,346 | 0.04183 / 0.047366 / 96.90 | 2.8671e-06 / 1.8513e-05 / 100.00 | 1153 at 24,387 |
| split24_projections | 0.00082372 / 0.0014002 / 99.64 | 0.00042111 / 0.00055832 / 99.77 | 352 at 24,114 | 0.028338 / 0.032553 / 97.19 | 2.456e-06 / 1.4404e-05 / 100.00 | 1001 at 24,387 |
| split24_all | 0.00047413 / 0.0014247 / 99.64 | 0.00029628 / 0.001194 / 99.54 | 361 at 24,114 | 0.014265 / 0.025522 / 98.22 | 4.0608e-06 / 1.6543e-05 / 100.00 | 879 at 24,387 |
| mixed12_early_expert | 0.0027403 / 0.012458 / 98.37 | 0.001236 / 0.0035021 / 99.31 | 855 at 17,5 | 0.09288 / 0.31063 / 93.15 | 4.2941e-05 / 0.00023465 / 100.00 | 4785 at 13,585 |
| mixed12_projections | 0.0026046 / 0.011784 / 98.37 | 0.0010442 / 0.0034337 / 99.31 | 852 at 17,5 | 0.092232 / 0.29843 / 93.06 | 4.0077e-05 / 0.00021824 / 100.00 | 4782 at 13,585 |
| mixed12_all | 7.1769e-05 / 0.00012079 / 100.00 | 7.9318e-05 / 0.00016734 / 100.00 | 88 at 26,293 | 0.005041 / 0.0031206 / 99.34 | 9.3468e-07 / 2.4789e-06 / 100.00 | 293 at 25,712 |

The joint restoration on split24 recovered 1.22 points on the SWE prompt and completion together, while individual changes range from −.38 to +.56 points. None recovers the mixed12 prompt quality. Removing expert masks at visit 12 brought the first changed expert set forward to visit 13 from 25 in the SWE trace and cost six points. Reject. Full masks in mixed12_all give the best short reasoning KL among these eight and a .18 point gain on SWE relative to mixed12_scaled. The earlier ordinary mixed12 test was .38 points better again on that trace and uses the original eight signed planes in place of six. Carry forward full masks only where the measured time and precision warrant it. No model-written disagreements in this comparison.

337ebb9a49b stopped at fixture selection in 2.8 s. The long fixture covers visits 0 and 5. Use both instead of requesting the missing 18.

**Stage counters.** At 788b3e0777b (.0596 h) warmed all ten decode plans and both dynamic widths with 435084288 bytes free per chip after trace capture on a 9232-block pool. First 128 tokens took .24301 s. Stage accounting failed before emitting the bounds as the driver supplied expanded_prefix to a function without that argument. Mirror the byte width rule in decode and check all cache transitions against it at short, local-window, long and maximum lengths. Estimate .015 h agent and .09 h device to repeat the complete measurement. The joint controller/attention/activation offline compilation also passed all 15 relocation checks in .005 h.

#### Correction expansion in fused decode

da913b7bf99 passed nine host tests including all 30 stage-to-decode comparisons. The isolated 72e789bd457 device test took .0368 h. Each of 24 comparisons against expanded offset corrections was exact, including the final page on the 8192-address permutation of identical immutable prefixes. Times below are per visit in µs. At 1M the full and compact layouts have respective floors of 4193.79 and 3145.34 µs. The mixed diagnostics at 658106425c1 also passed the corrected inactive-row comparisons before a separate packed helper failure.

| Visit and batch | Expanded | Full heads compact | Full carry 32 | Full carry 64 | Small compact | Small carry 32 | Small carry 64 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Local 2048 B1 | 66.18 | 101.42 | 146.43 | 100.19 | 97.95 | 134.96 | 90.87 |
| Global 4096 B16 | 679.99 | 1223.52 | 1781.97 | 1144.22 | 1155.97 | 1720.97 | 1067.92 |
| Global 32768 B1 | 351.09 | 648.53 | 941.30 | 604.95 | 614.08 | 927.43 | 567.41 |
| Global 1048448 B1 | 8608.61 | 16905.10 | 25288.15 | 15553.31 | 16067.30 | 24419.36 | 14686.41 |

Four global and twenty local compact visits project a .328 ms B1 gain at the target and 5.665 ms at 1M with small heads. The 32-word group loses at every point. Select 64-word carry only on the six-plane banks. No physical encoding or wide arithmetic change. Estimate .015 agent h for integration and independent transition tests.

2c22ddcfa71 passed ten host checks. **Prompt storage and length selection.** A dry run of the actual visit schedule uses seven of ten allocated residual states at peak, visits 25–29 and 37–41. With 5472 prompt rows, releasing the three unused tensors frees 151289856 bytes per rank before allocator rounding. The remaining two controller inputs, saved blocks, current input, loop entry and output must never alias. Keep the selection of the first free slot. Enumerate independent traces in 32-token units including exact power-of-two requests. Over lengths 32 to 2048 current seven widths take 193 launches and up to six per request. Additional 96, 160, 192, 224, 736 widths with minimum-count decomposition take 136 and at most three while retaining the same amount of padding. This projects 300 launches vs 419 on the 139 recorded requests, saving 37 relative to the 10-width plan and ~.06 h per 100 trials at .12 s per avoided launch. Estimate .045 h agent and .10 h device if memory and trace predictions hold. Use width-specific checks including partial first and last pages and the next decode at the same absolute position.

At c871cda2730 both host tests passed (.000003 h execution). They track individual logical states across all 48 visits, including prior loop outputs and entry blocks, and enumerate every length from 1 through 4096. The 12 widths are the seven powers of two plus the five that minimize total launches on a uniform distribution over all 64 lengths after tile rounding with up to 1440 additional rows. The two-trajectory projection is separate from selection. Agent time ~.033 h up to the host tests.

**Upper L1 bound.** At 59e1bde7cf0 (.0174 h) 10 prompt widths left 184163328 bytes DRAM per rank before warmup. Warmup stopped on an L1 overlap in the experts, region ending at 1556480 while the first live object was at 1555008. The larger trace set has per-width global semaphores for both exchanges and reductions. Two more widths require 20 additional aligned semaphores, estimated 640 B per worker. Leave a 4096 byte small partition for the explicit slot option, freeing another 4096 B at the top of ordinary L1 in the separate-low diagnostic and 20480 B in the folded one. Expected margin with the 40-page ring is 1984 B and with the 24-page fold plus four extra FP32 tiles 18368 B. No model allocation targets the small partition. Keep all checks. Estimate .015 h agent and .10 h device including the width test.

358389412cc passed all seven length and mixed-cache host checks in .014 s. For power-of-two or 10 widths the duration model gets the same first trace under either selector at all 64 boundaries. The 12-width case differs at 1472 padded tokens, using 736 + 736 in place of 1024 + 256 + 192. Exercise this choice on the hardware check of the exact unaligned suffix and next decode, along with 480, 960 and 1984. Compare the 12-width and 11-width cases to leave one width of trace space if needed. Estimate .015 h agent within the same full-pool device run.

b06a1e07e75 (.0278 h) B16 vs wide exactly equal at 512. B1 first differs at attention residual 18, the first controller visit, all 2304 elements changed with peak 2.147083 and 200058 logits changed. Switching expert activation alone produced the same difference. Switching to full attention operands, with either expert activation, produced zero changes. Retaining the 8-row heads but disabling folded QKV and its load/pair/unroll options also gave zero changes. The temporary control plan remained referenced when replaying the earlier trace, triggering the trace liveness guard. Release all trial allocations before replay. Withdraw the incompatible da913b7bf99 mixed run while still waiting for the lock. At ba4001e3296, B1 scaled signs with tiny heads and INK_CTRL_UP_INPUT passed isolated visits 18 and 23 at 304.44/304.71 µs vs added blocking 301.84/309.80 and vector 309.51/308.18. Try that jointly with the folded controller and output, new arrival and expert transfer in the 24-visit paired case. All 15 offline relocation checks passed on its mixed-cache extension. Estimated .06 device h, .05 agent h.

All 15 mixed arithmetic images compiled offline in .006 h with the compact head schedule and the unfolded QKV path that passed the B1 comparison. Use the 12/24/12 layout, full 1M capacity, corrected per-visit floor, original eight QKV lanes, nine-bit carry, paired folded experts through 36, and separate schedule for late visits. Keep the same teacher and fork checks. The measured 567 µs compact global time implies .865 ms more overhead vs all expanded at B1 32K. Estimate .11 device h with the full two-pass stage profiles. 20483a46a98 also confirmed 27.948 h at B1 vs 28.075 h with ten traces using the c97e3aa884e control, excluding warmup.

**Address-level diagnosis.** The four live objects that stopped b06a1e07e75 were program-cache allocations from later control warmups. Construct and warm all controllers before capturing any program. Record the 12 raw convolution rows of the visit-18 private page at offset zero on all ranks and compare only the four freshly written rows per rank. The prior logits and per-stage residual checks remain in place. Test separate controller staging, input expansion, dense heads and cache selection. Estimate .04 h agent and .055 h device. At 41bb226092b prefetch gave 1140/1617/2179/3540 µs vs 1128/1620/2179/3542 µs for B2/4/8/16 visit zero. Do not select by these times.

At 41bb226092b the first folded comparison stalled on visit 0 after eight successful measurements. After 150 s idle, triage found every one of 288 UNPACK workers in fold_tiled (fold.hpp line 223). The watchdog ended the process and reset the device under the lock (.0593 device h). The compact stripe writer had already pushed 72 CB2 pages. After consuming that reservation the tiled folding path asked PACK to push the next 72 pages on the same CB. The device keeps a producer-local counter, so this second producer cannot make the expected 144 cumulative pages visible. Enforce separate producer ownership. With compact input the accepted direct path expands the same landing in reverse order and publishes only CB0 from PACK. The two masked banks per input tile replace eight separate high products for the ordinary local stream. At 64 cycles/tile, 72 × 6 saved tile equivalents per worker have a compute bound of 20.48 µs per visit. Test the 24 paired and 24 late visits through representative controller, local and global checks. Estimate .022 agent h and .024 device h.

#### Corrected short router at 337ebb9a49b

All 42 comparisons on visits 0 and 5 passed in .0166 device h. Visits used real gates, load balancing and per-expert counts. Widths 1, 17, 128, 237, 256, 263 and 512 cover both sides of the transfer threshold. At visit 0 with zero, one and four shared router copies respectively, routing took 135.91/125.90/183.80 µs at 128, 235.82/199.86/317.50 at 256 and 451.31/369.44/456.07 at 512. Visit 5 with one copy gave 124.81, 204.02 and 367.91 µs. The older 93cdf4199e9 one-copy K-block experiment took 441.94 µs at 128 and 540.94 at 512. Use one copy and the short-column split for active paired expert visits up through 512 prompt rows. Projected 11.38 ms gain at 128 over 36 such visits.

Use the same teacher, page-permutation and cold versus resumed checks as the adapter on the captured 1M-pool candidates. This avoids about 3–5 minutes of rebuilding every trace for a separate test. Retain the production adapter and HTTP checks when the selected flags are installed. Estimate .025 h agent and .04 h additional device time for five data sets with resume. At 20483a46a98, baseline timing against the two calibration trajectories gives a .406 h reduction at concurrency one per 100 tasks for all five additional trace widths, .371 h without width 224. Only a forecast.

**Layer audit.** The adapter test refactor preserved the syntax trees of warmup, prefill, decode and evaluation. Combine the two prompt checks into a table of every logical layer including recurrent visits. Confirm the count of per-position routing differences, all 48 ordered visits, all 16-row chunks and both fork checks against the prefill. The per-visit values come from the FP32-reference prefill comparison. The strict decode assertions separately cover every logit and every routed set on the chunk path, with all independent-branch logits compared between widths. Estimate .025 agent h. Run on the previous high-precision control first and keep release results separately.

At 015336fc3ac the full 8b02e48168f baseline passed all layer-report validations. Four truncated controls failed as intended. At 2c22ddcfa71 the optimized resident expert check completed in .0524 h. All 320 traces on both signs and visits 0,5 agreed with grouped decode on the expert sets and the raw partials. The shared W2 schedule lowered median 128 and 2048 timings from 2.818 and 27.959 ms to 2.226 and 21.608. A gain of .0213 and .2286 s respectively over 36 paired visits is material even with the unaffected stages. Validate 19837285b33 with both router optimizations, unfolded input QKV and all 12 prompt widths using the captured 1M pool. Record the first separate active-allocation checks before warmup, then all sampler feedback and resumed teacher checks. Estimate .16 device h including compilation and two independent cold branches for all five datasets.

#### Row-level softmax and staged probability products

The initial a1a38dfb1d5 test (.0126 h) passed corner positions but handed the timing code a non-tensor while reading its first profile. With the raw history tensor preserved, 85d66a09af4 (.0585 h) passed all 26 point comparisons, 9 global and 9 local continuations and the B1/B16 controls. At 32768+512 the options row, defer and ahead_pv cut the observed global 13.701 ms to 12.076 ms. Word8 reduced it to 11.633 ms. Local times were 1.075/1.035/1.016 ms. Versus the prior throughput, the projected saving for a 32K cold prompt with 24 expanded paired layers is .265 s across 4 × 64 global waves at half history plus .076 s across 20 × 64 local waves. At 1M the same slope suggests ~4.1 minutes off the global part alone. Use only on the paired portion, leave the timing instrumentation out and validate compact positions and packed cold requests separately. Estimate .022 agent h and .09 device h combined with a path check.

#### First folded-expert scaled result

20483a46a98 (.0372 h device) solved the independent-row failure with scaled signed QKV and the alternate controller handoff. All 579 and 1066 real prefill rows matched narrow chunks on every logit and expert selection. All 16 independent B1 forks matched B16 on each prompt. Widths 608 and 1088 took .52160 and .88641 s. At positions 512 and 1024 the B1/B16 times were 12.048/45.553 and 12.173/48.013 ms. At 512 B1 useful DRAM floor 5.0703 ms gives 42.08%. However SWE 1066 top-1 was only 90.90%, mean/p95 KL .14870/.55047, 6877 changed selections starting at (10,149), before the switch at 24. Reject this arithmetic. The changed set follows a median 2.519 ppm attention residual error. The reference margin there was +1.01328 ppm. Compare the ordinary and scaled signed QKV banks with and without the signed router. Use the identical paired arithmetic otherwise and verify both reasoning and the full SWE prompt. Estimate .026 h agent and .10 h device for seven comparisons.

<details><summary>Full per-visit audit of the rejected arithmetic</summary>

Each row gives changed top-eight expert sets, median relative attention residual error, median relative
layer output error and largest relative layer output error. Errors are parts per million against FP32.
The reasoning and SWE prompts have 579 and 1066 input positions respectively. Visits start at zero.

- short mean KL / p95 KL / top-1 percent 0.0010958 / 0.0035583 / 99.46
- agent_first mean KL / p95 KL / top-1 percent 0.1487 / 0.55047 / 90.90

| Visit | Sets | Residual | Output | Peak | SWE sets | SWE residual | SWE output | SWE peak |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 1.607 | 1.807 | 4.4 | 0 | 1.649 | 1.946 | 4.5 |
| 1 | 0 | 1.795 | 1.668 | 3.1 | 0 | 1.826 | 1.710 | 4.2 |
| 2 | 0 | 1.613 | 1.590 | 3.0 | 0 | 1.621 | 1.616 | 3.4 |
| 3 | 0 | 1.538 | 1.520 | 3.1 | 0 | 1.515 | 1.562 | 3.1 |
| 4 | 0 | 1.482 | 1.473 | 3.6 | 0 | 1.488 | 1.486 | 3.0 |
| 5 | 0 | 1.536 | 1.374 | 3.6 | 0 | 1.513 | 1.442 | 4.0 |
| 6 | 0 | 1.344 | 1.451 | 4.5 | 0 | 1.412 | 1.540 | 4.9 |
| 7 | 0 | 1.805 | 1.837 | 8.6 | 0 | 1.860 | 1.946 | 8.3 |
| 8 | 0 | 2.071 | 2.208 | 11.8 | 0 | 2.044 | 2.235 | 7.2 |
| 9 | 0 | 2.388 | 2.639 | 14.0 | 0 | 2.352 | 2.603 | 11.2 |
| 10 | 0 | 2.690 | 2.587 | 15.0 | 1 | 2.519 | 2.509 | 49483.0 |
| 11 | 0 | 3.242 | 3.138 | 18.0 | 1 | 20.818 | 20.843 | 62859.8 |
| 12 | 0 | 3.770 | 3.951 | 17.5 | 4 | 143.960 | 153.225 | 189867.7 |
| 13 | 0 | 4.175 | 4.092 | 18.2 | 6 | 392.694 | 354.273 | 168776.6 |
| 14 | 0 | 4.227 | 4.044 | 20.3 | 9 | 624.209 | 578.251 | 148485.5 |
| 15 | 0 | 3.967 | 3.767 | 23.1 | 12 | 698.516 | 644.703 | 185636.3 |
| 16 | 0 | 3.376 | 3.150 | 22.0 | 9 | 859.169 | 751.693 | 133130.1 |
| 17 | 0 | 2.899 | 1.913 | 29.1 | 8 | 941.754 | 591.426 | 98972.2 |
| 18 | 0 | 1.837 | 2.103 | 25.2 | 31 | 1292.937 | 1313.837 | 110256.5 |
| 19 | 0 | 2.102 | 2.198 | 33.1 | 51 | 2029.011 | 2202.736 | 130088.5 |
| 20 | 0 | 2.425 | 2.591 | 41.0 | 68 | 2559.438 | 2878.296 | 238978.9 |
| 21 | 0 | 2.701 | 2.979 | 47.2 | 79 | 3533.256 | 3916.217 | 334789.5 |
| 22 | 0 | 3.149 | 3.329 | 56.8 | 103 | 4559.101 | 5034.153 | 392451.0 |
| 23 | 0 | 3.939 | 4.458 | 69.3 | 124 | 6596.625 | 7122.941 | 551954.2 |
| 24 | 2 | 645.081 | 579.228 | 272874.2 | 142 | 12729.544 | 16620.424 | 592411.5 |
| 25 | 3 | 604.376 | 561.862 | 230375.9 | 171 | 18357.929 | 19074.490 | 633545.3 |
| 26 | 5 | 713.779 | 654.939 | 174153.5 | 172 | 20953.353 | 21810.703 | 663276.1 |
| 27 | 5 | 686.714 | 610.309 | 131437.7 | 179 | 20730.222 | 21512.909 | 642137.3 |
| 28 | 3 | 598.212 | 560.553 | 97147.7 | 166 | 19343.456 | 19632.133 | 524645.5 |
| 29 | 2 | 584.017 | 463.919 | 53846.3 | 121 | 16372.457 | 13253.042 | 333758.5 |
| 30 | 8 | 465.799 | 427.059 | 93214.7 | 254 | 10216.686 | 12979.860 | 484365.8 |
| 31 | 9 | 520.521 | 516.317 | 78969.2 | 258 | 13429.472 | 15310.071 | 452182.1 |
| 32 | 5 | 588.348 | 607.544 | 74343.7 | 286 | 15559.762 | 18959.904 | 479708.3 |
| 33 | 11 | 714.875 | 758.847 | 80018.7 | 289 | 18996.637 | 23782.350 | 567335.7 |
| 34 | 11 | 885.941 | 887.470 | 85996.4 | 294 | 22865.454 | 29315.321 | 593563.7 |
| 35 | 10 | 1496.109 | 1562.956 | 130937.0 | 309 | 30314.438 | 41113.067 | 826493.5 |
| 36 | 17 | 2249.155 | 2388.007 | 177888.1 | 308 | 29661.201 | 41098.416 | 671387.7 |
| 37 | 26 | 3181.480 | 3203.174 | 159334.7 | 366 | 35360.072 | 52133.363 | 720232.7 |
| 38 | 29 | 4979.703 | 4693.801 | 166953.5 | 308 | 47644.228 | 53912.152 | 864281.3 |
| 39 | 33 | 4775.617 | 4571.599 | 163568.4 | 317 | 45288.019 | 48879.702 | 910272.5 |
| 40 | 21 | 5549.699 | 4899.627 | 288142.5 | 295 | 42899.702 | 41137.319 | 1080049.5 |
| 41 | 30 | 5414.140 | 4757.036 | 199426.3 | 290 | 39502.695 | 34676.258 | 1344040.8 |
| 42 | 22 | 4106.196 | 5194.845 | 198986.0 | 222 | 30430.118 | 44069.257 | 953403.3 |
| 43 | 24 | 4632.284 | 5241.621 | 228467.5 | 329 | 37218.966 | 49698.401 | 1019288.8 |
| 44 | 29 | 4848.212 | 4985.956 | 443453.3 | 279 | 41912.775 | 51699.959 | 1272240.5 |
| 45 | 26 | 5339.250 | 5925.321 | 631336.8 | 323 | 48251.998 | 57675.727 | 1119445.0 |
| 46 | 34 | 6758.912 | 6321.195 | 541126.1 | 311 | 50739.396 | 49672.730 | 1626094.2 |
| 47 | 30 | 7089.899 | 6322.097 | 485708.1 | 382 | 51610.239 | 55310.052 | 1601872.2 |

</details>

#### Mixed 1M capacity, ordinary input and folded experts

20483a46a98, .0931 device h. The 9232-page pool left 495164416 bytes per rank after capture. All 15 shared rows and all 15 restored rows passed. At 32K gate-plus-QKV setup and projection cost 7.510 ms at B1 including both mixes, an increase from 5.935 at c97e3aa884e. Experts decreased from 6.028 to 4.849 ms. At B16 the 158.165 ms total decreased to 92.096 ms, of which 50.594 ms is attention including KV and output. Prefill 32.804 s vs 34.133. Largest excess is still experts at 16.808 s. The first 462 teacher positions including the prompt tail gave 436 scored positions at mean KL .005755, p95 .02494 and top-1 95.41%. This regressed 2.07 points vs 706ca7fb41b despite the improvement in mean KL. Do not ship. All three 128-row suffix re-entries were exact.

The recorded waits and lengths simulator with 12 widths gives B1/2/4/8/16 27.783/18.388/15.360/13.176/11.550 hours for 100 runs of the two calibration tasks. The p90 time at 4 users is 2660 s. At 8 users 49 exceed 3000 seconds, all 100 at 16. Keep at most 4 concurrent until a new short calibration. This measurement predates short router columns and shared W2.

**Device protocol incident.** At 03:21:59 UTC the attention agent used pytest for a NumPy-only scratch check. Repository discovery imported ttnn outside the job lock. No fixture, device request or board-opening log was reported. During the subsequent 32K replay lsof at 03:22:32 showed only PID 3123590, child of our active runner 3058684. The measurement and all state comparisons completed cleanly. CPU checks now use direct Python or unittest only. Treat timings in this sweep as developmental and rerun release measurements independently.

<details><summary>Per-part floors, elapsed time and gaps at all 30 mixed-cache points plus cold and continued prompts</summary>

## Mixed cache at 20483a46a98

The buffer pool holds 9232 pages per group. QKV is streamed. Expert accumulation uses eight folded classes over the first 36 visits.

### Shared prefixes

The second table under each decode heading gives measured time, useful DRAM time and excess time in microseconds.

| Batch | Cached tokens | Step ms | DRAM ms | Utilization |
|---:|---:|---:|---:|---:|
| 1 | 128 | 17.6722 | 5.0150 | 28.38% |
| 1 | 4,096 | 18.4685 | 5.2176 | 28.25% |
| 1 | 32,768 | 20.5466 | 5.9058 | 28.74% |
| 2 | 128 | 22.3427 | 6.8277 | 30.56% |
| 2 | 4,096 | 23.5187 | 7.7928 | 33.13% |
| 2 | 32,768 | 27.2182 | 8.2049 | 30.14% |
| 4 | 128 | 27.8495 | 9.2478 | 33.21% |
| 4 | 4,096 | 31.9780 | 10.5093 | 32.86% |
| 4 | 32,768 | 38.8492 | 11.6833 | 30.07% |
| 8 | 128 | 35.8232 | 12.7038 | 35.46% |
| 8 | 4,096 | 41.5798 | 13.2984 | 31.98% |
| 8 | 32,768 | 57.4394 | 18.0725 | 31.46% |
| 16 | 128 | 48.5349 | 15.5024 | 31.94% |
| 16 | 4,096 | 60.4107 | 18.5734 | 30.75% |
| 16 | 32,768 | 92.0958 | 28.1138 | 30.53% |

| Batch | Cached tokens | Block mixes + gates + QKV | Attention + O | TP sums + conv | Router + experts | Tail + remaining |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 128 | 7515 / 1157 / 6358 | 3718 / 361 / 3358 | 839 / 6 / 833 | 4852 / 3041 / 1810 | 749 / 450 / 298 |
| 1 | 4,096 | 7507 / 1157 / 6350 | 4489 / 563 / 3925 | 886 / 6 / 880 | 4851 / 3041 / 1809 | 735 / 450 / 285 |
| 1 | 32,768 | 7510 / 1157 / 6353 | 6587 / 1252 / 5336 | 829 / 6 / 824 | 4849 / 3041 / 1808 | 771 / 450 / 321 |
| 2 | 128 | 8627 / 1157 / 7470 | 4451 / 379 / 4072 | 910 / 12 / 898 | 7692 / 4830 / 2862 | 664 / 450 / 214 |
| 2 | 4,096 | 8622 / 1157 / 7466 | 5403 / 784 / 4618 | 885 / 12 / 874 | 7851 / 5390 / 2462 | 757 / 450 / 307 |
| 2 | 32,768 | 8605 / 1157 / 7448 | 9468 / 2161 / 7308 | 918 / 12 / 906 | 7488 / 4426 / 3062 | 739 / 450 / 289 |
| 4 | 128 | 9848 / 1157 / 8692 | 5035 / 416 / 4619 | 1273 / 23 / 1250 | 10972 / 7202 / 3771 | 721 / 450 / 271 |
| 4 | 4,096 | 9828 / 1157 / 8672 | 8671 / 1227 / 7445 | 1272 / 23 / 1249 | 11405 / 7653 / 3752 | 801 / 450 / 351 |
| 4 | 32,768 | 9844 / 1157 / 8687 | 16834 / 3979 / 12855 | 1212 / 23 / 1189 | 10176 / 6074 / 4102 | 784 / 450 / 333 |
| 8 | 128 | 11210 / 1157 / 10053 | 5228 / 490 / 4739 | 1848 / 46 / 1802 | 16748 / 10561 / 6187 | 789 / 450 / 339 |
| 8 | 4,096 | 11202 / 1157 / 10045 | 11721 / 2111 / 9610 | 1894 / 46 / 1848 | 15902 / 9534 / 6368 | 861 / 450 / 411 |
| 8 | 32,768 | 11207 / 1157 / 10050 | 27993 / 7616 / 20377 | 1886 / 46 / 1840 | 15593 / 8803 / 6790 | 760 / 450 / 310 |
| 16 | 128 | 12667 / 1157 / 11510 | 6561 / 637 / 5924 | 2980 / 92 / 2888 | 25396 / 13166 / 12230 | 931 / 450 / 480 |
| 16 | 4,096 | 12679 / 1157 / 11522 | 18133 / 3879 / 14254 | 3156 / 92 / 3064 | 25458 / 12995 / 12463 | 985 / 450 / 535 |
| 16 | 32,768 | 12691 / 1157 / 11534 | 50594 / 14889 / 35705 | 3212 / 92 / 3120 | 24658 / 11525 / 13133 | 941 / 450 / 490 |

### Restored final positions

| Batch | Cached tokens | Step ms | DRAM ms | Utilization |
|---:|---:|---:|---:|---:|
| 1 | 127 | 17.7798 | 5.0149 | 28.21% |
| 1 | 4,095 | 18.2045 | 5.2176 | 28.66% |
| 1 | 32,767 | 20.2541 | 5.9057 | 29.16% |
| 2 | 127 | 22.4265 | 6.9207 | 30.86% |
| 2 | 4,095 | 23.2079 | 7.5906 | 32.71% |
| 2 | 32,767 | 27.0366 | 8.2515 | 30.52% |
| 4 | 127 | 28.2039 | 9.7215 | 34.47% |
| 4 | 4,095 | 30.2233 | 10.5481 | 34.90% |
| 4 | 32,767 | 37.6589 | 12.3597 | 32.82% |
| 8 | 127 | 36.4748 | 13.5114 | 37.04% |
| 8 | 4,095 | 39.7758 | 13.6482 | 34.31% |
| 8 | 32,767 | 56.3787 | 19.1454 | 33.96% |
| 16 | 127 | 48.7192 | 16.9775 | 34.85% |
| 16 | 4,095 | 57.9320 | 18.1376 | 31.31% |
| 16 | 32,767 | 90.8872 | 29.4431 | 32.40% |

| Batch | Cached tokens | Block mixes + gates + QKV | Attention + O | TP sums + conv | Router + experts | Tail + remaining |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 127 | 7510 / 1157 / 6353 | 3683 / 361 / 3323 | 816 / 6 / 811 | 4854 / 3041 / 1812 | 917 / 450 / 467 |
| 1 | 4,095 | 7524 / 1157 / 6368 | 4230 / 563 / 3667 | 783 / 6 / 777 | 4841 / 3041 / 1800 | 825 / 450 / 375 |
| 1 | 32,767 | 7520 / 1157 / 6364 | 6299 / 1252 / 5048 | 817 / 6 / 812 | 4842 / 3041 / 1801 | 775 / 450 / 324 |
| 2 | 127 | 8623 / 1157 / 7466 | 4349 / 379 / 3970 | 911 / 12 / 899 | 7730 / 4923 / 2807 | 814 / 450 / 364 |
| 2 | 4,095 | 8632 / 1157 / 7475 | 5111 / 784 / 4327 | 824 / 12 / 813 | 7812 / 5188 / 2624 | 829 / 450 / 379 |
| 2 | 32,767 | 8626 / 1157 / 7469 | 9242 / 2161 / 7081 | 818 / 12 / 806 | 7499 / 4472 / 3027 | 852 / 450 / 402 |
| 4 | 127 | 9846 / 1157 / 8689 | 4947 / 415 / 4531 | 1185 / 23 / 1162 | 11426 / 7676 / 3750 | 800 / 450 / 350 |
| 4 | 4,095 | 9850 / 1157 / 8693 | 6941 / 1226 / 5714 | 1099 / 23 / 1076 | 11446 / 7691 / 3755 | 887 / 450 / 436 |
| 4 | 32,767 | 9850 / 1157 / 8693 | 15086 / 3979 / 11108 | 1163 / 23 / 1140 | 10676 / 6750 / 3925 | 884 / 450 / 434 |
| 8 | 127 | 11197 / 1157 / 10040 | 5085 / 489 / 4596 | 1760 / 46 / 1713 | 17461 / 11370 / 6092 | 972 / 450 / 522 |
| 8 | 4,095 | 11202 / 1157 / 10046 | 10065 / 2111 / 7954 | 1737 / 46 / 1691 | 15914 / 9884 / 6030 | 857 / 450 / 407 |
| 8 | 32,767 | 11206 / 1157 / 10049 | 26312 / 7616 / 18697 | 1676 / 46 / 1630 | 16254 / 9876 / 6377 | 931 / 450 / 481 |
| 16 | 127 | 12676 / 1157 / 11519 | 6165 / 635 / 5530 | 2650 / 92 / 2558 | 26266 / 14643 / 11622 | 962 / 450 / 512 |
| 16 | 4,095 | 12674 / 1157 / 11517 | 16770 / 3879 / 12892 | 2622 / 92 / 2530 | 24821 / 12559 / 12261 | 1045 / 450 / 595 |
| 16 | 32,767 | 12656 / 1157 / 11499 | 49155 / 14889 / 34266 | 2646 / 92 / 2554 | 25405 / 12855 / 12550 | 1026 / 450 / 576 |

### Tokens 0 + 128

Uninstrumented 0.200375 s, 0.982% useful FPU utilization. The second replay took 0.199813 s, with 0.198159 s between stage clocks. Maximum marker 1.451 µs. Maximum rank spread 0.2727 ms.

| Part | Observed ms | FPU ms | DRAM ms | Gap ms |
|---|---:|---:|---:|---:|
| experts | 126.7978 | 1.3107 | 34.3649 | 92.4330 |
| front_qkv | 27.3917 | 0.4723 | 1.5787 | 25.8131 |
| attention | 18.4807 | 0.0159 | 0.1111 | 18.3695 |
| mlp_mix | 9.5202 | 0.0238 | 0.5551 | 8.9651 |
| project | 6.8125 | 0.1430 | 0.3686 | 6.4438 |
| mlp_tp_conv | 4.4030 | 0.0000 | 0.2246 | 4.1784 |
| attn_tp_conv | 4.0633 | 0.0000 | 0.2062 | 3.8571 |
| other | 0.6900 | 0.0015 | 0.4513 | 0.2387 |

### Tokens 0 + 4,096

Uninstrumented 3.717388 s, 1.802% useful FPU utilization. The second replay took 3.710680 s, with 3.682475 s between stage clocks. Maximum marker 1.453 µs. Maximum rank spread 0.7388 ms.

| Part | Observed ms | FPU ms | DRAM ms | Gap ms |
|---|---:|---:|---:|---:|
| experts | 2185.4308 | 41.9430 | 83.3227 | 2102.1081 |
| front_qkv | 587.0317 | 15.1130 | 17.5343 | 569.4974 |
| attention | 490.6913 | 4.5763 | 3.6204 | 486.1149 |
| project | 173.4326 | 4.5756 | 1.8432 | 168.8570 |
| mlp_mix | 94.0549 | 0.7626 | 16.0402 | 78.0147 |
| mlp_tp_conv | 76.8841 | 0.0000 | 7.0874 | 69.7967 |
| attn_tp_conv | 72.7203 | 0.0000 | 6.4976 | 66.2227 |
| other | 2.2295 | 0.0015 | 0.9372 | 1.2923 |

### Tokens 4,096 + 2,048

Uninstrumented 1.898235 s, 1.829% useful FPU utilization. The second replay took 1.896167 s, with 1.882144 s between stage clocks. Maximum marker 1.450 µs. Maximum rank spread 0.4429 ms.

| Part | Observed ms | FPU ms | DRAM ms | Gap ms |
|---|---:|---:|---:|---:|
| experts | 1088.8185 | 20.9715 | 38.4188 | 1050.3998 |
| front_qkv | 293.5956 | 7.5565 | 8.7671 | 284.8285 |
| attention | 289.8481 | 3.5166 | 1.9456 | 286.3315 |
| project | 86.7508 | 2.2878 | 0.9216 | 84.4629 |
| mlp_mix | 47.0237 | 0.3813 | 8.0201 | 39.0037 |
| mlp_tp_conv | 38.3458 | 0.0000 | 3.5450 | 34.8008 |
| attn_tp_conv | 36.6471 | 0.0000 | 3.2501 | 33.3970 |
| other | 1.1149 | 0.0015 | 0.4686 | 0.6463 |

### Tokens 0 + 32,768

Uninstrumented 32.803990 s, 1.874% useful FPU utilization. The second replay took 32.764322 s, with 32.515042 s between stage clocks. Maximum marker 1.457 µs. Maximum rank spread 1.0657 ms.

| Part | Observed ms | FPU ms | DRAM ms | Gap ms |
|---|---:|---:|---:|---:|
| experts | 17412.5262 | 335.5443 | 604.8714 | 16807.6548 |
| attention | 7047.0080 | 115.4947 | 35.3313 | 6931.5133 |
| front_qkv | 4696.6027 | 120.9040 | 140.2741 | 4556.3286 |
| project | 1388.0716 | 36.6048 | 14.7456 | 1351.4667 |
| mlp_mix | 752.2970 | 6.1008 | 128.3213 | 623.9757 |
| mlp_tp_conv | 615.8518 | 0.0000 | 56.7173 | 559.1346 |
| attn_tp_conv | 584.8558 | 0.0000 | 51.9987 | 532.8572 |
| other | 17.8285 | 0.0015 | 7.4978 | 10.3307 |

### Tokens 32,768 + 2,048

Uninstrumented 2.301521 s, 1.921% useful FPU utilization. The second replay took 2.299996 s, with 2.282715 s between stage clocks. Maximum marker 1.446 µs. Maximum rank spread 1.0323 ms.

| Part | Observed ms | FPU ms | DRAM ms | Gap ms |
|---|---:|---:|---:|---:|
| experts | 1103.2624 | 20.9715 | 46.8246 | 1056.4378 |
| attention | 675.7192 | 13.0067 | 2.6337 | 662.7124 |
| front_qkv | 293.4591 | 7.5565 | 8.7671 | 284.6920 |
| project | 86.7176 | 2.2878 | 0.9216 | 84.4298 |
| mlp_mix | 47.0141 | 0.3813 | 8.0201 | 38.9941 |
| mlp_tp_conv | 38.7328 | 0.0000 | 3.5450 | 35.1878 |
| attn_tp_conv | 36.6939 | 0.0000 | 3.2501 | 33.4438 |
| other | 1.1155 | 0.0015 | 0.4686 | 0.6469 |

</details>

**Initial expert reductions.** The 1.01328 ppm router margin at visit 10 changed when we replaced ordered high-mask and separate-low accumulators throughout with the balanced class reduction. To compare the two arithmetics on a shared checkpoint, keep the first two complete six-visit banks on the earlier arithmetic. Retain the fast folded products from visit 12 through the paired extent. Driven by the first divergence, this is an architectural boundary, independent of any prompt or token. Based on isolated costs, expect a B16 penalty of 12 × (1.936 − .648) = 15.46 ms and B1 ~.26 ms. At 2048 this may add only 12 × (22.62 − 21.61) = 12.12 ms. Require full-depth tests and measured accuracy, including unaffected positions. Estimate .055 h agent, .13 device h long teacher comparisons.

**Early expert order.** 713dae6cc26 (.055 h agent including analysis) passes all six mixed layout unit tests, and all fifteen B1 through B16 offline kernel links at visits 0, 23 and 47 passed in .006 h wall. Ordered experts need two initial expanded banks and use the same weights as the folded version. Both layouts are in the device queue.

**Stall in an isolation trial.** fefab0992bb (.0747 device h) warmed the dense-off plan but stalled while warming the cache-off tiny-head variant. The watchdog collected triage, terminated the job and reset the mesh with the 60 s wait. The captured workers were at masked controller up, not head softmax, so cache-off is not established as the cause. No fork comparison was counted from this run. Use a projection-only check with the ordinary controller and separate input variant to isolate the first divergence.

**Adapter score audit.** Estimate .045 agent h. Cross-check per-bucket top-1 and mean KL with totals. Report all matched continuations and generated-only buckets separately from the full populations. Require exact final logits for cold prefill, resumed prefill and teacher-forced decode. Support signed router weights in the full-pool test harness before running a signed candidate.

**Adapter audit.** 3b11dc806a6, .028 h including local fixture reads. Verified positions and counts on all seven fixtures. The two CPU unit tests cover a complete first SWE sample and seven invalid inputs. Validate actual adapter output after capture. The controller stall has since been mapped to replay memory used for both matmul and the activation. The second half must restore the matmul instructions after SFPU use. The candidate already does this with separate controller inputs.

**Small-batch folded products.** At 6ca534ccf93 (.0117 h board) with folded compact inputs, B2 visit savings at 0/5/18/23/47 were 33.21/32.71/31.66/33.12/33.91 µs and B4 16.18/9.52/7.74/12.88/6.59 µs. All ten compared exactly to compact streamed QKV. Project about 1.58/.50 ms per step. All 27 offline TRISC1 images linked for mixed ordered and signed router combined tests. Keep for coupled measurements.

**Wide projection.** The 72-column resident version, full local masks and two input terms, has a 2048-row compute minimum of 64 × 24 × 8 × 2 × 64 / 1350 = 1165.1 µs per rank. The 108-worker minimum is 776.7 µs. The gap to the 1807 µs average over 36 masked and 12 plain visits exceeds 0.5 s at 32K even without balancing the workers. Group four masks in a single call, remove the second SFPU pass and the store and reload of eight partials per wave, and overlap the following wave of inputs. Estimate .035 h analysis and .04 device h for the existing isolated probe. Forecast 20–30% at 2048 on masked visits, .22–.39 s at 32K.

**Balanced projection.** 72 workers do 11 four-tile waves each at 2048. The other 36 do five waves twice, each with a second output column. Their extra weight read costs 3.46 µs at the DRAM floor. Every group of twelve sends two input tile pairs per row. 108 workers × 11 × 384 KiB of activation traffic require at least 4.125 MiB per active receiver. At 30 GB/s per worker that is 144 µs. This should fit under 801 µs of matmul, with the second mask expansion limiting the final group. Target .25–.42 ms per visit below the 72-worker overlapped projection, .14–.24 s at 32K if 36 visits use the masks. Estimate .065 agent h, .04 device h. All 56 possible widths above 256 have exactly one producer for each output tile. Nine host preprocessor checks found identical existing paths when the option is absent. No serving change.

**Trace sizing.** The 19837285b33 run (.0532 device h) warmed all 12 prefill shapes, solving the earlier L1 shortage. Weights per rank took 13,951,401,984 B, pages 19,058,393,088 B, plans 802,733,056 B. Free after eager warmup 223,088,640 B. Generator decode capture requested 136,929,280 B of the 134,217,728 B trace region and raised TT_FATAL before sampler capture. No replay, logit or speed result. Let the watchdog reset and wait. Increase the region in the full-pool test to 192 MiB. An extra 64 MiB still leaves ~156 MB per chip before capture. At a predicted .147 h for the five fixtures in one load, run the full 12 widths with scaled signed QKV, folded B2/B4, expanded/compact/ordinary 12/24/12 attention with carry and ordered/paired/ordinary experts. Use the exact two-processor W13 prefill after the initial banks, measured at 18.688 vs 21.599 ms at 2048 in isolation. Expected savings .233 s at 32K per five folded visits, ~1.12 s for 24.
