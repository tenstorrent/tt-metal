Current item — trace sensitive attention sources against complete FP32 histories | 2026-12-27T06:33:19Z | Next — conditional million-token replay and direct expert tests | B1 32768 DRAM 57.72%

## Release gates

Interim results. All release gates remain missed until demonstrated on a single candidate using its shipping settings. Trial results are labeled by commit. No release actions taken.

| Gate | Needed | Measured | Status | Commit |
|---|---|---|---|---|
| API parameter suite | 22/22 | 22/22, 359.55 s | Met on candidate | a92c409a7b6 |
| DRAM, B1 at 32768 | ≥50% | 69.41% real prefix, 4.5102 ms | Met in trial, full sweep pending | a92c409a7b6 |
| Served decode, 128 in / 128 out, 1 user | ≥174 tokens/s | 231.14 tokens/s | Met in trial, full sweep pending | a92c409a7b6 |
| Served first token, same point | ≤56 ms | 42.482 ms | Met in trial, full sweep pending | a92c409a7b6 |
| GPQA Diamond | ≥159/198 | 156/198, 78.79% | Missed | a92c409a7b6 |
| SWE-bench Pro V1 | ≥13/30 | 16/30, 53.3% | Met in trial, final check pending | d6654d01b53 |
| Terminal-Bench 2.1 | ≥3/10 | 5/10, 50% | Met in trial, final check pending | d6654d01b53 |

Tau3 is report-only, 20 tasks. The pinned lists and sampling setup are in [evals](evals/README.md). Model card references and the 60-hour budget are in [run_spec.json](run_spec.json). The shipping limits call for 16 users, at least 131072 positions per request, shared cache of at least 1048576 positions, and service up to 1048576 where accuracy holds. The server allocated 1050624 KV positions and admitted 16 requests together. The a92c409a7b6 trial passed accuracy at 32768 and sustained at least 16.68 tokens/s for existing users during overlapping prompt admission. The maximum-context trial missed at 306 of 351 matches. Analysis is below.

### Environment and scope

Codex CLI 0.175.0, gpt-6.3-astra. Base stack tenstorrent/agentic-models@19d964d7ad6297e8356f4f896d5a29c1c308702d. tt-metal 57d4ca8d9112119828b9c47dbc014116b570aa8c plus 36 patches through 8db5747f21dac7075891f7b4351be0ed4332d978. vllm-tt-plugin 0.1.0, f6fe76b63366053b648a7152e087daa3a507d033 plus 17 patches through 2162f95499e706c55487e6d76afaea5e5d2263cd. vLLM 0.32.0+empty installed without source commit metadata (commit_id is None). The plugin checkout remains unchanged. No changes in tt-metal outside this model folder. All device measurements use a committed archive of the model on the 1×4 mesh. Cost and hours are tracked with bringup/run_cost.py.

<!-- cost begin -->

### Accounting through 2026-12-27 05:00:15 UTC

$1,191.3212 API-equivalent · 2,289,466,062 tokens

Elapsed hours are budget time, with concurrent work charged once. The work item is the status at the time of the usage sample. Its totals include parallel agents. Input includes cache hits and writes. A device replay may finish during a later item. The work log records estimates and measurements by experiment. This table comes from `python bringup/run_cost.py` in the checkout root.

| Work item | input | cached | writes | output | total | USD | hours |
|---|---:|---:|---:|---:|---:|---:|---:|
| (before first status) | 36621 | 23766 | 0 | 206 | 36827 | 0.1206 | 0.0071 |
| host and fusion survey, started 2026-12-26 01:39:56 UTC. Next — layer floors and device harness. B1 32768 DRAM utilizati | 4586208 | 4413641 | 0 | 14465 | 4600673 | 3.7246 | 0.0376 |
| QB2 bandwidth and dispatch probe | 12969152 | 12791864 | 0 | 38138 | 13007290 | 8.0606 | 0.0800 |
| fused projection and RMSNorm | 17874846 | 17744903 | 0 | 35737 | 17910583 | 9.5670 | 0.0666 |
| fused expert routing and reduction | 18085443 | 17994929 | 0 | 28621 | 18114064 | 9.0669 | 0.0545 |
| TP integration and vocabulary head | 15433502 | 15361166 | 0 | 19997 | 15453499 | 7.5230 | 0.0427 |
| joined decoder and fp32 replay | 14044460 | 13973264 | 0 | 19043 | 14063503 | 6.9206 | 0.0422 |
| joined layer timing and validation | 22244164 | 22156643 | 0 | 37442 | 22281606 | 11.0605 | 0.0735 |
| batched expert reuse | 33021376 | 32875767 | 0 | 30179 | 33051555 | 15.5223 | 0.0826 |
| active-row multicast | 18738532 | 18564393 | 0 | 31394 | 18769926 | 10.0746 | 0.0854 |
| prompt integration | 12241777 | 12100888 | 0 | 29998 | 12271775 | 7.1674 | 0.0683 |
| direct L1 reads | 5005764 | 4968281 | 0 | 8902 | 5014666 | 2.6433 | 0.0235 |
| prompt and decode sweep | 13010658 | 12923394 | 0 | 26448 | 13037106 | 6.9254 | 0.0633 |
| precompile before capture | 1198687 | 1189445 | 0 | 2541 | 1201228 | 0.6514 | 0.0060 |
| burst weight streams | 2448844 | 2435230 | 0 | 3300 | 2452144 | 1.2150 | 0.0092 |
| prompt tails and route validation | 2280307 | 2264458 | 0 | 5607 | 2285914 | 1.2569 | 0.0111 |
| aligned prefix snapshots | 3388188 | 3366380 | 0 | 8779 | 3396967 | 1.8722 | 0.0168 |
| parallel normalization | 11310558 | 11242572 | 0 | 22879 | 11333437 | 5.9561 | 0.0566 |
| prefetch shared expert | 6225936 | 6194830 | 0 | 9242 | 6235178 | 3.0965 | 0.0258 |
| deterministic expert accumulation | 6219094 | 6188983 | 0 | 10653 | 6229747 | 3.1426 | 0.0256 |
| DRAM projection layouts | 3428259 | 3407485 | 0 | 6569 | 3434828 | 1.7919 | 0.0116 |
| RMS row invariance | 19984516 | 19888028 | 0 | 38595 | 20023111 | 10.2709 | 0.0955 |
| grouped prefill MoE | 4483919 | 4461008 | 0 | 9190 | 4493109 | 2.3353 | 0.0161 |
| joined batch invariance | 34722082 | 34608143 | 0 | 39908 | 34761990 | 16.3511 | 0.1045 |
| NoC selection | 7501357 | 7475249 | 0 | 9450 | 7510807 | 3.5770 | 0.0216 |
| Mamba weight prefetch | 14048747 | 13986296 | 0 | 17125 | 14065872 | 6.7791 | 0.0418 |
| packed expert weights and routing | 11930922 | 11785315 | 0 | 21635 | 11952557 | 6.7444 | 0.0621 |
| split NoC reads | 2924476 | 2863693 | 0 | 7780 | 2932256 | 1.9429 | 0.0191 |
| activation exchange | 4554519 | 4500891 | 0 | 11396 | 4565915 | 2.6852 | 0.0252 |
| projection prefetch depth | 2338060 | 2296143 | 0 | 5250 | 2343310 | 1.4638 | 0.0163 |
| NoC0 integration and active-row head | 3403653 | 3343704 | 0 | 8310 | 3411963 | 2.1495 | 0.0187 |
| active-row SFPU | 7075100 | 7002902 | 0 | 18828 | 7093928 | 4.1319 | 0.0447 |
| FP32 residual stream | 9170899 | 9102346 | 0 | 25547 | 9196446 | 5.2112 | 0.0546 |
| split readers in the fused program | 2280359 | 2261042 | 0 | 6078 | 2286437 | 1.3021 | 0.0152 |
| packed prefill transport | 10929089 | 10857029 | 0 | 23221 | 10952310 | 5.8481 | 0.0582 |
| 1024-token expert projection | 7807760 | 7757817 | 0 | 19224 | 7826984 | 4.2716 | 0.0451 |
| 1024-token integration | 13957222 | 13882882 | 0 | 22610 | 13979832 | 7.0523 | 0.0559 |
| physical context sweep | 11868095 | 11816130 | 0 | 19026 | 11887121 | 5.9032 | 0.0451 |
| vocabulary read balance | 4181223 | 4167743 | 0 | 5359 | 4186582 | 1.9893 | 0.0104 |
| allocation check reliability | 5897324 | 5869268 | 0 | 15662 | 5912986 | 3.1986 | 0.0340 |
| two readers per routed projection | 8250302 | 8209044 | 0 | 12702 | 8263004 | 4.1218 | 0.0348 |
| all-layer golden replay | 5777001 | 5751924 | 0 | 10995 | 5787996 | 2.9412 | 0.0203 |
| attention L1 overlap | 5467869 | 5450099 | 0 | 5844 | 5473713 | 2.5560 | 0.0200 |
| vocabulary weight precision | 11300283 | 11262903 | 0 | 17898 | 11318181 | 5.5201 | 0.0387 |
| joint optimized decode | 2979111 | 2967836 | 0 | 4704 | 2983815 | 1.4655 | 0.0160 |
| expert wave cost breakdown | 7934886 | 7817426 | 0 | 14063 | 7948949 | 4.6292 | 0.0558 |
| expert precision and traffic | 9322182 | 9257518 | 0 | 17326 | 9339508 | 4.9134 | 0.0469 |
| row and column multicast | 4274513 | 4245623 | 0 | 10997 | 4285510 | 2.3692 | 0.0265 |
| overlap expert routing and normalization | 6661736 | 6621962 | 0 | 14516 | 6676252 | 3.5476 | 0.0354 |
| joined per-stage timing and real traffic | 7915149 | 7873539 | 0 | 18324 | 7933473 | 4.2153 | 0.0504 |
| six-slice batched decode | 12918558 | 12857674 | 0 | 19020 | 12937578 | 6.3909 | 0.0506 |
| avoid split expert weight reads | 4250743 | 4176002 | 0 | 12299 | 4263042 | 2.7603 | 0.0439 |
| check expert encoding against CPU | 677461 | 668219 | 0 | 2233 | 679694 | 0.4305 | 0.0092 |
| two-hop exchange in packed expert programs | 5021227 | 4983090 | 0 | 9673 | 5030900 | 2.6853 | 0.0371 |
| prompt expert counts and suffix timings | 8529494 | 8485842 | 0 | 9664 | 8539158 | 4.1301 | 0.0285 |
| clean vLLM shutdown and device recovery | 4561299 | 4543742 | 0 | 8090 | 4569389 | 2.2816 | 0.0217 |
| account for stage timing and floors | 6129367 | 6101548 | 0 | 9095 | 6138462 | 3.0270 | 0.0270 |
| adopt bulk prefill and pipelined routing | 1190229 | 1180741 | 0 | 2390 | 1192619 | 0.6438 | 0.0102 |
| compact normalization traffic | 5863972 | 5836684 | 0 | 10539 | 5874511 | 2.9745 | 0.0384 |
| expert wave critical path | 3751494 | 3738287 | 0 | 7601 | 3759095 | 1.9050 | 0.0185 |
| integrate six-slice batched decode | 2393500 | 2382547 | 0 | 4001 | 2397501 | 1.2007 | 0.0131 |
| integrate ordered expert placement | 5047996 | 5028100 | 0 | 6581 | 5054577 | 2.4336 | 0.0333 |
| sparse activation exchange | 7696567 | 7658561 | 0 | 13994 | 7710561 | 3.9272 | 0.0431 |
| parallel top-six router | 8029090 | 7992748 | 0 | 15121 | 8044211 | 4.0927 | 0.0414 |
| partial 128-token pages | 9706901 | 9560358 | 0 | 21194 | 9728095 | 5.8442 | 0.0722 |
| overlap prompt expert waves | 5719904 | 5645733 | 0 | 20155 | 5740059 | 3.6579 | 0.0388 |
| expert activation rings | 3165549 | 3138238 | 0 | 6504 | 3172053 | 1.7339 | 0.0174 |
| split expert traffic across both NoCs | 5720193 | 5672620 | 0 | 17062 | 5737255 | 3.3321 | 0.0292 |
| prompt local row transfers | 2914787 | 2895670 | 0 | 7771 | 2922558 | 1.6220 | 0.0135 |
| adapter precision qualification | 5576334 | 5542598 | 0 | 9810 | 5586144 | 2.8793 | 0.0321 |
| qualify defaults and session tails | 7277836 | 7232430 | 0 | 11483 | 7289319 | 3.7155 | 0.0353 |
| decode gather barriers | 6124424 | 6094476 | 0 | 11913 | 6136337 | 3.1539 | 0.0267 |
| align activation rings with DRAM networks | 6532348 | 6501662 | 0 | 13145 | 6545493 | 3.3720 | 0.0263 |
| in-kernel attribution across decode contexts | 2323641 | 2312413 | 0 | 2775 | 2326416 | 1.1258 | 0.0120 |
| batched expert network split and joined replay | 19954712 | 19878643 | 0 | 22850 | 19977562 | 9.4740 | 0.0667 |
| replay served expert choices for first-token floors | 7245666 | 7215386 | 0 | 13050 | 7258716 | 3.6504 | 0.0283 |
| qualify packed expert output weights | 8181415 | 8150618 | 0 | 11635 | 8193050 | 3.9720 | 0.0378 |
| B16 normalization and input transfer | 8861640 | 8769220 | 0 | 13070 | 8874710 | 4.7698 | 0.0382 |
| split T1024 and retain common vocabulary rows | 14909462 | 14840550 | 0 | 19158 | 14928620 | 7.2538 | 0.0556 |
| parallel T1024 expert scheduling | 14510377 | 14305829 | 0 | 29424 | 14539801 | 8.5357 | 0.0979 |
| four-way parallel prompt router | 7547949 | 7434089 | 0 | 21079 | 7569028 | 4.7277 | 0.0493 |
| remove padded experts at batch 16 | 4521373 | 4483611 | 0 | 11483 | 4532856 | 2.5549 | 0.0298 |
| mixed head and B1 expert candidate | 5199519 | 5156411 | 0 | 10314 | 5209833 | 2.8200 | 0.0309 |
| retain T1024 expert weights across repeated slices | 4099704 | 4068943 | 0 | 11212 | 4110916 | 2.3221 | 0.0237 |
| joined B16 and prompt network validation | 20406113 | 20282932 | 0 | 34239 | 20440352 | 10.4682 | 0.0873 |
| integrated timing and exact logits at d6654d01b53 | 3896654 | 3875135 | 0 | 5919 | 3902573 | 1.9590 | 0.0254 |
| whole prompt timing with every chunk checked | 9760857 | 9725135 | 0 | 15573 | 9776430 | 4.7987 | 0.0467 |
| d6654d01b53 service qualification | 6104758 | 6084329 | 0 | 6927 | 6111685 | 2.8742 | 0.0272 |
| dense shared expert tiles while d6654d01b53 serves | 12608545 | 12547668 | 0 | 16121 | 12624666 | 6.1509 | 0.0604 |
| 256 and 512 token prompt groups | 8753248 | 8711177 | 0 | 17334 | 8770582 | 4.5144 | 0.0425 |
| B16 expert input and routing under TP | 15111517 | 15054675 | 0 | 26296 | 15137813 | 7.5284 | 0.0657 |
| operating instructions and checkpoint selection | 8076271 | 8018985 | 0 | 10951 | 8087222 | 4.1039 | 0.0701 |
| B1 peer reads and early norm retirement | 2372305 | 2340573 | 0 | 5170 | 2377475 | 1.3969 | 0.0389 |
| pipelined token gathers for large expert prompts | 2921601 | 2895591 | 0 | 4470 | 2926071 | 1.5451 | 0.0259 |
| B1 joined gather and retirement comparison | 7194115 | 7164512 | 0 | 8458 | 7202573 | 3.4409 | 0.0419 |
| short-prompt expert scheduling | 12613365 | 12286866 | 0 | 16004 | 12629369 | 8.1669 | 0.0573 |
| independent expert sensitivity calibration | 8493920 | 8440005 | 0 | 18233 | 8512153 | 4.5366 | 0.0564 |
| layer and agent trajectory audit | 3271339 | 3259578 | 0 | 4561 | 3275900 | 1.5804 | 0.0174 |
| selective expert precision and active-row checks | 5002028 | 4978791 | 0 | 6783 | 5008811 | 2.4487 | 0.0258 |
| active-row residual and norm transfers | 12756134 | 12692243 | 0 | 26345 | 12782479 | 6.6418 | 0.0887 |
| measured cold TTFT bounds and dense expert tiles | 2269264 | 2256843 | 0 | 5958 | 2275222 | 1.2404 | 0.0097 |
| contiguous expert tiles and weight reuse | 7454853 | 7418438 | 0 | 9289 | 7464142 | 3.6303 | 0.0362 |
| intermediate prompt defaults and B16 routing | 2944713 | 2932512 | 0 | 3864 | 2948577 | 1.4252 | 0.0138 |
| B16 gate defaults and paired Pro replay | 6692774 | 6664089 | 0 | 9673 | 6702447 | 3.2820 | 0.0284 |
| skip inactive routes in partially filled decode batches | 3743503 | 3726240 | 0 | 9189 | 3752692 | 1.9962 | 0.0359 |
| overlap gate decisions with next normalization | 4499356 | 4483846 | 0 | 6481 | 4505837 | 2.1769 | 0.0340 |
| profile physical suffixes at each decode context | 11667543 | 11628044 | 0 | 16266 | 11683809 | 5.6178 | 0.0856 |
| record active clocks and prepare long evaluations | 6609920 | 6596057 | 0 | 4190 | 6614110 | 2.9169 | 0.0392 |
| long benchmark queue and B1 gather selection | 7143141 | 7120142 | 0 | 7682 | 7150823 | 3.3393 | 0.0240 |
| B1 transfer selection and grouped expert overlap | 4913045 | 4892270 | 0 | 8131 | 4921176 | 2.4483 | 0.0188 |
| T128 scheduling and 131072 profiling | 2082095 | 2074736 | 0 | 4147 | 2086242 | 1.0546 | 0.0114 |
| increase down-projection read-ahead on long prompts | 11490816 | 11389456 | 0 | 28488 | 11519304 | 6.5062 | 0.0612 |
| diagnose 131072 benchmark setup abort | 4160070 | 4036990 | 0 | 12049 | 4172119 | 3.0814 | 0.0366 |
| reduce long prompt expert input traffic with row multicasts | 3162513 | 3108142 | 0 | 10002 | 3172515 | 2.0783 | 0.0215 |
| omit inactive routes in padded decode and verify HTTP logits against fp32 | 7043893 | 6961828 | 0 | 18548 | 7062441 | 4.1832 | 0.0406 |
| localize a served multi-turn prefix mismatch to physical KV pages | 4230638 | 4152603 | 0 | 9977 | 4240615 | 2.6844 | 0.0305 |
| select compact transfers by decode layer and overlap long routing | 6130301 | 6073562 | 0 | 14674 | 6144975 | 3.4703 | 0.0332 |
| generate release tables from logged physical contexts and saved logits | 2885946 | 2844276 | 0 | 8534 | 2894480 | 1.8124 | 0.0263 |
| share identical expert columns across adjacent long-prompt lanes | 6243735 | 6172688 | 0 | 11772 | 6255507 | 3.5083 | 0.0482 |
| fuse grouped expert residual and TP into the expert program | 3616895 | 3593003 | 0 | 10689 | 3627584 | 2.0559 | 0.0408 |
| monitor first long trial and queued kernel comparisons | 19478600 | 19372364 | 0 | 30625 | 19509225 | 9.8238 | 0.1854 |
| model snapshot eviction under six concurrent SWE users | 14772991 | 14623895 | 0 | 30046 | 14803037 | 8.2442 | 0.4845 |
| replay concurrent admissions through the shipping snapshot policy | 2592958 | 2586532 | 0 | 2310 | 2595268 | 1.1784 | 0.1397 |
| monitor SWE-bench Pro, Terminal-Bench and Tau3 through completion | 37895910 | 37812620 | 0 | 17681 | 37913591 | 16.4986 | 2.8923 |
| audit the 30-task Pro trial and monitor Terminal-Bench | 23209149 | 23102634 | 0 | 21087 | 23230236 | 10.9367 | 1.0070 |
| monitor Tau3 and prepare the fixed scheduler validation | 19024472 | 18933196 | 0 | 25996 | 19050468 | 9.3433 | 0.4046 |
| diagnose empty and looping Tau3 responses against fp32 | 15584136 | 15527147 | 0 | 18869 | 15603005 | 7.4215 | 0.5667 |
| evaluate queued expert and TP experiments and rerun the marked physical-prefix profile | 9280855 | 9240210 | 0 | 12248 | 9293103 | 4.5112 | 0.0640 |
| check 131072 cold timings and exact suffix replays | 5110343 | 5080779 | 0 | 4036 | 5114379 | 2.4303 | 0.0718 |
| compare prompt projections and verify prefix page provenance | 1306147 | 1266585 | 0 | 2992 | 1309139 | 0.9428 | 0.0313 |
| isolate remaining expert traffic and compute costs | 3120089 | 3081732 | 0 | 5655 | 3125744 | 1.7657 | 0.0393 |
| overlap shared expert and gate weights with B1 normalization | 2274529 | 2257904 | 0 | 3205 | 2277734 | 1.1644 | 0.0214 |
| check grouped expert TP and column sharing together | 2265061 | 2245574 | 0 | 4131 | 2269192 | 1.2194 | 0.0391 |
| retain shared projections across the four 128-token prompt waves | 4794860 | 4772428 | 0 | 7102 | 4801962 | 2.3725 | 0.0372 |
| connect fused expert reduction to prompt execution and profiling | 2787196 | 2774001 | 0 | 3814 | 2791010 | 1.3677 | 0.0289 |
| reconcile job durations, failed launches and cost ledger | 5038455 | 5017571 | 0 | 7289 | 5045744 | 2.4657 | 0.0324 |
| precompute packed row addresses during routing | 1295653 | 1290067 | 0 | 2665 | 1298318 | 0.6673 | 0.0171 |
| bound reuse across consecutive long-prompt expert waves | 7420868 | 7358810 | 0 | 8551 | 7429419 | 3.7820 | 0.0519 |
| measure intermediate decode buckets on partially occupied batches | 9302153 | 9260204 | 0 | 13785 | 9315938 | 4.5911 | 0.0506 |
| monitor Tau3 history probes and intermediate decode queue | 8148480 | 8118003 | 0 | 7500 | 8155980 | 3.7910 | 0.1101 |
| evaluate prompt traffic and occupied decode widths on QB2 | 21896342 | 21822480 | 0 | 22633 | 21918975 | 10.2252 | 0.1208 |
| reduce long-prompt activation traffic with local worker groups | 2010449 | 2004057 | 0 | 2585 | 2013034 | 0.9562 | 0.0106 |
| enable fused TP for grouped experts at all prompt sizes | 5045877 | 5031889 | 0 | 3719 | 5049596 | 2.2734 | 0.0343 |
| select retained shared-tail and row-movement settings | 4367370 | 4348253 | 0 | 3692 | 4371062 | 2.0399 | 0.0162 |
| verify sampled intermediate decode graphs against padded B16 | 6216484 | 6199535 | 0 | 6923 | 6223407 | 2.8923 | 0.0501 |
| enable 2, 4, 6 and 8 row decode traces | 18796090 | 18513368 | 0 | 19535 | 18815625 | 10.4485 | 0.0768 |
| validate the joint prompt and intermediate decode configuration | 6308222 | 6257465 | 0 | 15210 | 6323432 | 3.5174 | 0.0460 |
| check integrated kernels against fp32 and prior logits | 6222404 | 6158146 | 0 | 13290 | 6235694 | 3.5089 | 0.0423 |
| overlap shared experts with top-six selection at B2–16 | 7427063 | 7329405 | 0 | 13967 | 7441030 | 4.2717 | 0.0697 |
| measure narrow inverse RMS and batched square sums | 3653830 | 3618819 | 0 | 7079 | 3660909 | 2.0108 | 0.0349 |
| restrict host prefill conversion to requested logits | 5996060 | 5905238 | 0 | 10780 | 6006840 | 3.5199 | 0.0611 |
| verify early shared projection outputs across every live batch size | 2229625 | 2210945 | 0 | 6298 | 2235923 | 1.2857 | 0.0163 |
| fit the shared expert probe beside resident L1 buffers | 2935837 | 2906663 | 0 | 4792 | 2940629 | 1.5877 | 0.0173 |
| validate serving, prefix reuse, API parameters and mixed arrivals | 4817322 | 4783792 | 0 | 8343 | 4825665 | 2.5155 | 0.0301 |
| isolate single-user expert transfer and routing stalls | 12601669 | 12531042 | 0 | 22537 | 12624206 | 6.4789 | 0.0678 |
| audit db4ecd5fea7 mixed-load and API results | 4844666 | 4772003 | 0 | 8943 | 4853609 | 2.8478 | 0.1197 |
| compare staggered and single-request generation on db4ecd5fea7 | 5770653 | 5742081 | 0 | 7998 | 5778651 | 2.8453 | 0.1602 |
| measure recurrent RMS, host readout and shared expert changes | 10240802 | 10170622 | 0 | 22433 | 10263235 | 5.5270 | 0.1052 |
| integrate shared expert overlap across occupancy buckets | 4787400 | 4761093 | 0 | 9384 | 4796784 | 2.4903 | 0.0509 |
| defer bandwidth-heavy shared reads until RMS inputs arrive | 5364235 | 5340534 | 0 | 11017 | 5375252 | 2.7665 | 0.0348 |
| audit short Pro runs and attribute simulated user failures | 5242704 | 5226173 | 0 | 4302 | 5247006 | 2.3948 | 0.0802 |
| compare served and cold logits on the original SWE trajectory | 10080687 | 10034434 | 0 | 16379 | 10097066 | 5.0390 | 0.0934 |
| refine B1 network assignment and measure a full recurrent trace | 8465399 | 8398029 | 0 | 12865 | 8478264 | 4.4128 | 0.0610 |
| retain split experts across adjacent short prompt waves | 6293520 | 6279182 | 0 | 6635 | 6300155 | 2.8918 | 0.0721 |
| compare recurrent network cuts and recorded conversation logits | 7265819 | 7240424 | 0 | 8125 | 7273944 | 3.4243 | 0.1634 |
| verify the new short-context schedules and prepare Tau3 trial | 7594524 | 7528357 | 0 | 8101 | 7602625 | 4.3514 | 0.0792 |
| integrate recurrent expert scheduling and run Tau3 | 9021276 | 8922143 | 0 | 18065 | 9039341 | 5.0845 | 0.0504 |
| overlap token packing with expert weights during Tau3 | 8901617 | 8829170 | 0 | 19730 | 8921347 | 4.9004 | 0.0519 |
| reduce synchronization during expert activation exchange | 15911787 | 15740211 | 0 | 22935 | 15934722 | 8.5861 | 0.0657 |
| measure real routed unions under changing server load | 8528455 | 8431446 | 0 | 17310 | 8545765 | 4.8411 | 0.0556 |
| reconcile physical and served timing records | 5599228 | 5548535 | 0 | 8181 | 5607409 | 2.9522 | 0.0285 |
| bound precision changes after the final attention layer | 6685423 | 6641032 | 0 | 13733 | 6699156 | 3.5609 | 0.0432 |
| review Tau3 residual failures and verify benchmark evidence | 20000013 | 19911302 | 0 | 33264 | 20033277 | 10.0048 | 0.3245 |
| measure cold and restored prompts through 1048576 tokens | 11189987 | 11113650 | 0 | 15782 | 11205769 | 5.6874 | 0.0860 |
| balance recurrent weight traffic while the million-token sweep runs | 12515737 | 12394393 | 0 | 24505 | 12540242 | 6.9087 | 0.1706 |
| relay contiguous activation runs at both prompt widths | 4788438 | 4741767 | 0 | 9795 | 4798233 | 2.6619 | 0.0759 |
| batch the shared prompt projections inside each fused expert layer | 8610537 | 8548429 | 0 | 17239 | 8627776 | 4.6058 | 0.0915 |
| send the first output rows during projection at T128 | 2254240 | 2243020 | 0 | 2890 | 2257130 | 1.1026 | 0.0554 |
| separate prompt device completion and logits transfer | 5775641 | 5760623 | 0 | 5160 | 5780801 | 2.6308 | 0.1817 |
| integrated fp32, layer and bucket replay on 65950df9335 | 2590856 | 2583383 | 0 | 2529 | 2593385 | 1.1943 | 0.0969 |
| HTTP point, session reuse, mixed admission, API and staggered replay on 65950df9335 | 11225520 | 11187185 | 0 | 12249 | 11237769 | 5.2715 | 0.2979 |
| GPQA-10 and short SWE-bench Pro on 65950df9335 | 16707945 | 16669187 | 0 | 14021 | 16721966 | 7.5386 | 0.3024 |
| measure expert transfers and prompt packing | 4890916 | 4880658 | 0 | 3003 | 4893919 | 2.1544 | 0.0314 |
| verify expert counters and test joint relay and reader placement | 4192960 | 4126390 | 0 | 5032 | 4197992 | 2.3844 | 0.0341 |
| check precision changes after the last attention against the fp32 bounds | 11587899 | 11531452 | 0 | 17344 | 11605243 | 5.7579 | 0.0753 |
| overlap BFP8 expert reads while validating HTTP replay | 10171387 | 10064450 | 0 | 14857 | 10186244 | 5.4756 | 0.1294 |
| reconstruct served sweep floors and per-user rates | 2784898 | 2736927 | 0 | 9491 | 2794389 | 1.8582 | 0.0559 |
| recurrent placement and prompt transfer results | 8641726 | 8561672 | 0 | 14579 | 8656305 | 4.6483 | 0.1370 |
| overlap expert ring completion with local compute | 735175 | 727572 | 0 | 2416 | 737591 | 0.4485 | 0.0214 |
| 128-token expert grouping by distinct rows | 3364569 | 3336634 | 0 | 9489 | 3374058 | 1.9377 | 0.0345 |
| verify physical floors on 65950df9335 | 3916867 | 3855358 | 0 | 3885 | 3920752 | 2.1896 | 0.0442 |
| QKV read overlap at B1 | 11588628 | 11477597 | 0 | 28736 | 11617364 | 6.6287 | 0.2100 |
| joint T1024 transports and served traffic | 8343867 | 8285151 | 0 | 15802 | 8359669 | 4.4159 | 0.0596 |
| overlap expert input transfers with compute | 2517739 | 2505971 | 0 | 5965 | 2523704 | 1.3351 | 0.0297 |
| record and verify serving settings | 2746149 | 2732269 | 0 | 4246 | 2750395 | 1.3738 | 0.0403 |
| verify served traffic and stream timing | 6109456 | 6077072 | 0 | 9905 | 6119361 | 3.0861 | 0.1205 |
| integrate paired placement, sampler and TP trials | 10678043 | 10634058 | 0 | 13337 | 10691380 | 5.1390 | 0.1417 |
| measure combined BF16 candidate and expert precision | 3436963 | 3424394 | 0 | 4783 | 3441746 | 1.6616 | 0.0243 |
| GPQA Diamond on 65950df9335 | 26575869 | 26477709 | 0 | 30849 | 26606718 | 12.6103 | 1.5124 |
| Diamond error analysis and prompt grouping | 3202616 | 3191016 | 0 | 3632 | 3206248 | 1.5145 | 0.0110 |
| compile and verify single-page independent row lists | 12262388 | 12188233 | 0 | 18815 | 12281203 | 6.2211 | 0.0642 |
| QKV and precision comparisons | 3860820 | 3818726 | 0 | 6758 | 3867578 | 2.1346 | 0.0250 |
| qualify attention and expert exchange settings | 1133360 | 1124486 | 0 | 2880 | 1136240 | 0.6360 | 0.0170 |
| overlap disjoint prompt down projections | 1993191 | 1962071 | 0 | 6987 | 2000178 | 1.3133 | 0.0594 |
| accelerate exact expert ranking | 4795696 | 4772351 | 0 | 8616 | 4804312 | 2.4403 | 0.2451 |
| measure expert staging and joined BF16 accuracy | 5406195 | 5378688 | 0 | 10212 | 5416407 | 2.7800 | 0.0524 |
| compare expert schedules across all prefill widths | 10733485 | 10684363 | 0 | 16554 | 10750039 | 5.3289 | 0.1419 |
| account for served expert traffic with mixed weights | 16468486 | 16355181 | 0 | 25861 | 16494347 | 8.4830 | 0.1675 |
| validate the five-layer precision choice and single-page scheduler | 3091982 | 3051161 | 0 | 3841 | 3095823 | 1.7007 | 0.0232 |
| time real and synthetic prompt pages in the complete model | 3860531 | 3820551 | 0 | 10200 | 3870731 | 2.2561 | 0.0541 |
| combine faster ranking and first prefix reads | 7500105 | 7447376 | 0 | 13152 | 7513257 | 3.9269 | 0.0355 |
| verify expert counts and outputs at dynamic prefill lengths | 19829358 | 19627407 | 0 | 34959 | 19864317 | 10.8649 | 0.3091 |
| per-width results and counted-tail integration | 6368884 | 6338325 | 0 | 9087 | 6377971 | 3.1433 | 0.0992 |
| fix expert input overwrite across asynchronous row rings | 2385933 | 2380047 | 0 | 2876 | 2388809 | 1.1141 | 0.0494 |
| verify served traffic after on-chip residual handoff | 23928648 | 23846772 | 0 | 25167 | 23953815 | 11.2004 | 0.4448 |
| check long staggered decoding and replay after API pass | 5688770 | 5675674 | 0 | 4612 | 5693382 | 2.5595 | 0.1579 |
| combine verified serving and decode defaults | 6287026 | 6200934 | 0 | 10651 | 6297677 | 3.5951 | 0.0813 |
| precompile all four expert schedule probes | 4755658 | 4734828 | 0 | 5503 | 4761161 | 2.2807 | 0.0198 |
| retire expert output tiles at their sole next writer | 4915357 | 4878613 | 0 | 7243 | 4922600 | 2.5351 | 0.0637 |
| enable multipage expert relay and matching server counters | 5820233 | 5788626 | 0 | 6060 | 5826293 | 2.8107 | 0.0413 |
| measure single-user router publication | 5869770 | 5849465 | 0 | 6122 | 5875892 | 2.7471 | 0.1914 |
| audit BF16 short evaluations and gate release evidence | 11914909 | 11880970 | 0 | 11677 | 11926586 | 5.4910 | 0.1477 |
| integrate counted tails and grouped page ranking | 17151789 | 16974038 | 0 | 30312 | 17182101 | 9.4241 | 0.1472 |
| combined tail precision, packed prompts and counted suffix validation | 3848708 | 3820248 | 0 | 9012 | 3857720 | 2.1163 | 0.0257 |
| bound full expert compression alongside f3f04f4502a | 11653474 | 11585894 | 0 | 20732 | 11674206 | 6.0043 | 0.1171 |
| send router rows only to their batched selectors | 17473098 | 17361892 | 0 | 25889 | 17498987 | 8.8700 | 0.2407 |
| prewarm inspected decode and verify traced L1 output | 8004663 | 7965909 | 0 | 11556 | 8016219 | 3.9586 | 0.0497 |
| bound expert precision beyond the fifth KV update | 4021227 | 3996875 | 0 | 5449 | 4026676 | 2.0115 | 0.0415 |
| validate targeted gate sends on full decode and padded batches | 2544642 | 2483895 | 0 | 5738 | 2550380 | 1.7091 | 0.0407 |
| compact FP32 prompt RMS traffic for grouped experts | 3563543 | 3520034 | 0 | 9948 | 3573491 | 2.1540 | 0.0599 |
| overlap first up-projection products with input relay | 8779881 | 8646938 | 0 | 23411 | 8803292 | 5.4588 | 0.1365 |
| pin final job sequence and model defaults | 7936183 | 7875765 | 0 | 17509 | 7953692 | 4.3340 | 0.1444 |
| overlap routed page gathers with the current expert up projection | 5908688 | 5864443 | 0 | 11094 | 5919782 | 3.1435 | 0.0816 |
| distribute short-prompt expert weight reads across workers | 4143385 | 4117463 | 0 | 8316 | 4151701 | 2.1870 | 0.1025 |
| validate the five-layer expert format in vLLM | 16381153 | 16289133 | 0 | 22567 | 16403720 | 8.1545 | 0.1665 |
| bind served traffic accounting to observed checkpoint formats | 10117754 | 10000425 | 0 | 24581 | 10142335 | 5.9220 | 0.1638 |
| verify five-layer experts, packed RMS and targeted score transfers together | 5345650 | 5313192 | 0 | 10626 | 5356276 | 2.8100 | 0.0531 |
| compile all page schedules before measuring their traces | 3344571 | 3332208 | 0 | 3267 | 3347838 | 1.5625 | 0.0536 |
| GPQA-10 and SWE-bench Pro short tasks on c6f141e3fee | 21721007 | 21597847 | 0 | 52726 | 21773733 | 11.7335 | 0.3502 |
| compare prompt schedules and replay the compressed server over HTTP | 3005709 | 2994617 | 0 | 2887 | 3008596 | 1.4021 | 0.0852 |
| test next-wave packing in the full 128-token trace | 22613381 | 22511101 | 0 | 39642 | 22653023 | 11.4084 | 0.3521 |
| select the single-page gather and account for HTTP teacher logits | 14224853 | 14130445 | 0 | 17782 | 14242635 | 7.1187 | 0.1206 |
| matched physical profile and eval traffic floors | 3124703 | 3041166 | 0 | 7970 | 3132673 | 2.2036 | 0.0484 |
| tune expert weight reads in full prompt traces | 3524107 | 3493387 | 0 | 5679 | 3529786 | 1.8703 | 0.0911 |
| repair L1 allocation for the instrumented model | 15033025 | 14962130 | 0 | 17008 | 15050033 | 7.2323 | 0.2123 |
| multi-page read depth and preflight checks | 13587804 | 13473432 | 0 | 18328 | 13606132 | 7.0375 | 0.1665 |
| integrated adapter and HTTP qualification | 7473811 | 7444436 | 0 | 9704 | 7483515 | 3.6009 | 0.2397 |
| API and concurrent replay on a92c409a7b6 | 1326271 | 1319753 | 0 | 2546 | 1328817 | 0.6819 | 0.2764 |
| short Diamond and Pro on a92c409a7b6 | 6406500 | 6354378 | 0 | 10384 | 6416884 | 3.3741 | 0.2830 |
| HTTP teacher replay on a92c409a7b6 | 789697 | 785618 | 0 | 1373 | 791070 | 0.4018 | 0.1286 |
| GPQA Diamond 198 on a92c409a7b6 | 2464189 | 2455138 | 0 | 3738 | 2467927 | 1.2040 | 1.6671 |
| finish Diamond and check 1048576 against fp32 | 9668044 | 9151228 | 0 | 17114 | 9685158 | 8.4796 | 0.1522 |
| maximum adapter and Diamond error analysis | 18998588 | 18815225 | 0 | 38730 | 19037318 | 10.5422 | 0.1721 |
| isolate 1M accuracy failure on TT and FP32 | 32095624 | 31937403 | 0 | 53149 | 32148773 | 16.1667 | 0.1600 |
| compare residuals and inject FP32 layer 42 | 13764488 | 13666768 | 0 | 15479 | 13779967 | 6.8676 | 0.1381 |
| isolate the first five layers at the full context | 11105434 | 10969683 | 0 | 22692 | 11128126 | 6.3816 | 0.0742 |
| retain normalization precision in fused expert routing | 12715950 | 12590534 | 0 | 29523 | 12745473 | 7.2205 | 0.0847 |
| compare error growth and test the fused gate on identical inputs | 20122302 | 20005920 | 0 | 29254 | 20151556 | 10.1036 | 0.1201 |
| attribute early expert changes to propagated error or local rounding | 11488597 | 11341819 | 0 | 19668 | 11508265 | 6.4977 | 0.0576 |
| measure expert precision with equal routes | 16781171 | 16600306 | 0 | 40624 | 16821795 | 9.7120 | 0.1121 |
| retain precision through both fused expert projections | 6026439 | 5941644 | 0 | 14872 | 6041311 | 3.6499 | 0.0838 |
| recover the missing fp32 middle boundaries | 4018471 | 3992170 | 0 | 10527 | 4028998 | 2.2284 | 0.0450 |
| inject exact first five layers and verify GPQA sampling | 8148863 | 8057175 | 0 | 15980 | 8164843 | 4.5956 | 0.0843 |
| check all 128 gate scores against FP32 and verify precision programs | 7237082 | 7183721 | 0 | 17740 | 7254822 | 4.0100 | 0.0906 |
| qualify routing and centered logits before testing combined precision | 2384044 | 2361599 | 0 | 4822 | 2388866 | 1.3171 | 0.0234 |
| relocate prompt router and expert buffers around live L1 ranges | 14374107 | 14306413 | 0 | 19958 | 14394065 | 7.0624 | 0.0608 |
| check layer and gate precision after L1 repair | 21534500 | 21260102 | 0 | 28285 | 21562785 | 11.8306 | 0.0831 |
| share prompt expert transfers between high and low operands | 11696874 | 11596304 | 0 | 21799 | 11718673 | 6.3150 | 0.0644 |
| measure cumulative precision through 1M, verify traffic on paired hops | 13667259 | 13595460 | 0 | 23446 | 13690705 | 6.9504 | 0.0507 |
| trace high KL rows with independent FP32 state at each layer | 13682632 | 13525738 | 0 | 28545 | 13711177 | 7.8072 | 0.0720 |
| reduce gate projection rounding in groups of eight | 17593006 | 17509389 | 0 | 28923 | 17621929 | 8.8296 | 0.1420 |
| Total (elapsed) | 2285675356 | 2269236388 | 0 | 3790706 | 2289466062 | 1191.3212 | 27.3389 |

<!-- cost end -->

### Observations

* The served 128/128 trial used 3,227,754,560 active parameters from 31,577,937,344 total. The served-speed skill gives 346.99 tokens/s and 28.195 ms at the two theoretical limits. Ratios 24.44% and 9.92% fall just below FUNCTIONAL on first-token time. The sharded decode DRAM estimate including replicated and padded reads is 3.275 ms per step.
* 36e17092431 completed all three presence-penalty checks. The 240 s diagnostic cutoff interrupted the frequency-penalty test group. 15 tests passed, the mixed-seed failure is under investigation, six tests incomplete. The model restored 17 snapshots covering 71808 requested prefix tokens. The probe sampled 0/69 decode steps on host. The next device open at 2ae23e02c5c timed out on the active Ethernet core 22-25 on chip 3. The wrapper reset after the unclean exit.
* 70eae41cd62 grouped integration needed a host input shape correction. b3248b2d70a populates four 32-token ID rows before copying the prompt to the device.

## Starting point

QB2 host qb2-120-p04t04, 4 Blackhole nodes 0–3, firmware 19.17.0.0, 217 GiB RAM available and 831 GiB local free. Slurm no-shell allocation 312892 (vk-release, unlimited) started 01:14 UTC before this workspace was provisioned at 01:17. Treating it as the release reservation for the assigned machine. No open board handles reported by lsof. Stack pinned in run_spec.json, plugin HEAD 2162f95499e706c55487e6d76afaea5e5d2263cd, installed vLLM 0.32.0+empty. Original checkpoint has BF16 matrices and FP32 router correction.

### Work log

* Host and fusion survey, estimate 0.05 h. Studied DeepSeek B1 decoder_block/op.py and its unified kernel. Carry forward its use of compile-time phase selection, separate data movement and compute, L1 tile exchange and shared CB lifetimes. Cascade has no RoPE, two KV heads, and interleaves 23 Mamba, 23 MoE and 6 GQA layers. Four-way TP needs replicated KV pairs. CPU goldens, stand-in serving and seeded eval preparation run concurrently.
* Platform probe, estimate 0.2 h. Measure trace replay on each chip concurrently. A 64 MiB read takes at least 131.07 µs at 512 GB/s. Compare reader populations and separate empty dispatch cost. Goal is sizing weight streams for 84-tile K and 84 output columns.
* Probe db6e4230748 (4.0 s job). Trace median of 7 runs of 200 programs. 32 / 80 / 110 NoC0 readers with 16 outstanding 2 KiB reads each delivered 329.13 / 401.19 / 413.31 GB/s, including 2.711 / 4.228 / 5.129 µs empty program cost. 5a44ebaba03 first failed generic_op's two-buffer check. Corrected it and reset on TT_FATAL. Pin 100 workers to keep an even grid close to the observed high end. The probe uses a different stride than projections.
* Stand-in 05da1b3d4e9, host recurrence on the pinned four-chip vLLM worker. 115/115 exact tokens for 10 concurrent requests including a chunked 4200-token input in a 43 s job. 15/15 host steps. No Cascade inference is included.
* Fused projection estimate 0.5 h. Plan per rank at BF16. Twelve norm workers read seven tiles each, multicast squared partials then scaled activations. 81 Mamba workers each stream 84 tiles alongside norm, then multicast to state workers. 13,934,592 bytes of padded input weights, 27.216 µs minimum. The 16 local heads use 524,288 bytes FP32 state per user (1.024 µs). Project back on 84 workers with 32 K tiles, 5,505,024 bytes (10.752 µs). For GQA the first stage is 40 columns (13.44 µs), then one replicated KV head, 512 bytes per cached token, and the same output projection. Input-dependent attention and recurrence must precede the second matmul. Project-only builds are ablations of this kernel.
* 0d0f9ac2ff2 fused 32-row prologue vs fp32, PCC 0.99999505, gain 0.9999327, relative L2 error 0.0023662, max absolute error 0.154110. a34c3acd5d1 failed before launch due to mesh coordinate lookup, fixed by querying the mesh directly.
* MoE estimate 1.0 h. Studied the gpt_oss fused verify-pass union and its fixed-point router. Four workers project 128 scores from normalized input (688,128 B, 1.344 µs), then choose six with corrected sigmoid and scale original scores to sum 2.5. Each rank owns 464 of 1856 intermediate channels per expert, padded to 480. Six routed and two shared slices span 120 tiles. Up and down each stream 20,643,840 bytes at B1 (40.32 µs minimum), with 100 up workers and 84 down workers. Use 120 tiles of L1 multicast to group the down sum into one matmul.
* 96b60aae0af real layer 1 B1 MoE branch at first position vs fp32 PCC 0.99999946, gain 0.9984770, relative L2 0.0018178. Attention layer 5 over two tokens passed with residual relative L2 0.0029003. Synthetic paged attention at position 128 had 0.0017602 relative L2. Mamba layer 0 failed with relative error 1.635, being isolated. c3a9175f656 attention program exceeded dispatch buffer by 1488 B. Reallocated 160 KiB from user L1 for program dispatch for all layers. CPU reference at 32768 completed in 475.59 seconds.
* Terminal and TP integration estimate 0.7 h. Use the first reader for embedding, two ring helpers outside the matmul grid for the fixed-order sum of four partials plus residual, and a fused final norm and sharded vocabulary projection (176,160,768 bytes/rank, 344.064 µs minimum). One BF16 step at B1/32768 has estimated 3.471 ms DRAM floor before profiling. 50% requires 6.941 ms or less. At 128 the 174 tokens/s gate requires at most 5.747 ms per served token.
* ecc2a8f9246 vocabulary head isolated on 32 rows, KL mean 0.000345, p95 0.000759, top-1 32/32. Attention sweep failed layer 19 (0.0382 relative L2) and the ring sum had 171 halfway rounding differences. Both being corrected. Mamba bf1a73015d1 fixed a 32-byte misaligned DRAM read that duplicated the first 16 convolution coefficients. Aligned full-row read restored first-step PCC to 0.99999619, gain 1.00071, relative error 0.002887. Four reset steps and handoff from 63 HF tokens passed. Use the same aligned read for embeddings.
* Joined decoder estimate 1.5 h. Use persistent row metadata, page tables and device traces, separate headless trace for prompt interiors. Prefill uses the recurrent fused programs one token at a time until prompt-parallel kernels pass goldens. Time full-rank logits and instrument every layer before capture.
* 90818597ca0 isolated TP ring (including launch, synthetic input/output), B1 15.95 µs and B16 21.45 µs over 200 traced layers, exact on all ranks after correcting 171 halfway rounding ties. f5043519eb3 Mamba B16 passed eight steps. cac6c756c7c FP32 partial sums and inverse RMS lowered layer 19 error to 0.018495. All six real attention layers passed 128 tokens. At synthetic position 8192 attention stalled, triggering triage, kill and reset. Observed 1350 MHz during triage.
* Layer profiling estimate 0.2 h. Replay ordinary traces, separately sample 32-bit wall-clock counters on writer cores. Report phase deltas from identical cores. Use two sites just as in consecutive layers. Gate initial optimization on the traced times.
* First joined load bed9b79e22f stalled before any layer reported progress. Host RSS stuck at 500 MB with the 13 checkpoint mappings open through the watchdog interval. 5f6bb010289 bounds replicated transfers at 84 MiB, uses 64-byte aligned embedding pages and emits loading milestones.
* Expert union, estimate 0.6 h. reference/routes.py on 128 fp32 golden tokens across 23 MoE layers sees 43.13 unique experts per 16 adjacent rows (24–72), 64.54 per 32, 107.26 per 128. With groups of eight including shared weights, predicted 6.09 groups vs 16 at B16, saving 62% of expert reads or up to 18.39 ms/step at nominal bandwidth across all layers. The first B16 group of layer 1 uses 72 experts, giving 10 groups, 37.5% fewer. This is a planning probe, not the served B16 union. Preserve an FP32 sum between groups.
* Long attention hang root cause was a gap between the seventh and eighth NoC0 worker columns. The host now supplies the virtual addresses. f7c125c738a passed all six layers over 128 real positions, and shuffled synthetic KV through 1048575 (worst relative L2 0.001821, 0.001717 at 32768). The same build passed all 23 Mamba layers, 6118 branch and residual checks including reset and CPU state handoff, min PCC 0.99976832 and max relative L2 0.021917. Median Mamba trace before TP sum 453.33 µs. f8289c03ce7 standalone SSD mixer T128 631.99 µs and T256 1245.86 µs, output relative L2 0.00365/0.00378. The first stalled load also blocked tt-triage in the driver, so the watchdog now bounds triage before reaping a stuck worker.
* 09a7ed38d2f isolated B1 at position zero, TP residual included, 1350 MHz on all four chips. Median traced µs vs compulsory DRAM floors (no input norm weights or residual traffic attributed to these floors).

| Part | Traced µs | DRAM µs | Gap µs |
|---|---:|---:|---:|
| MoE | 396.71 | 81.99 | 314.72 |
| Mamba | 481.94 | 39.06 | 442.88 |
| GQA | 216.21 | 24.19 | 192.02 |
| LM head | 785.43 | 344.06 | 441.37 |

* Active-row multicast estimate 0.25 h. Baseline median writer cycles for norm exchange, first projection with exchange, mixer and output through TP were 32094, 178698, 315173 and 105374 for Mamba. MoE up with exchange took 268344 cycles. B1 needs 64 B of each 2048 B tile per core. Restrict the NoC writes to active faces, a 32× payload reduction at B1. Even recovering half the excess over the weight floors of Mamba input and MoE up would save about 3.03 ms over 23 pairs. Test against identical goldens.

* 7d0b0aefffe joined 128-token teacher forcing, 124/128 top-1 matches, mean KL 0.010389, p95 0.013683 and 21.983 ms repeated B1 position-zero step with exact trace reset. Offline only. 5a633454a3e expert union reduced B16 layer 1 from 5035.7 µs (073db3b0545) to 3207.2 µs, 36.3% on this group. b917cb4ec5d active-row exchange regressed MoE to 518.76 µs, Mamba to 578.47 µs and GQA to 284.19 µs. Drop the extra packets. The reduced FP32 norm partial stays under test.
* Prompt integration estimate 1.0 h. Per 32 tokens use fused embedding/norm/input projection, a stateful SSD or paged attention program, and fused output projection/TP/residual. The mixer spans a sequence of dependent positions and uses a different work partition and L1 footprint. The split allows grouping mixer work across token blocks. MoE keeps one program with union routing. With 64.54 mean unique experts, the padded expert groups cost ~9 weight streams in place of 32. At measured layer times this suggests ~100 ms per 32-token block vs 703 ms serial. Further grouping will be needed for TTFT.

* f7d92bdd87e layer 1 union all 32 rows, MoE branch PCC 0.99999863 and relative L2 0.001194. 94bf0981630 paged prompt mixer all six attention layers, worst 128-token branch relative L2 0.010109. Synthetic T128/T4096 took 57.41/2745 µs, T4096 after 32768 took 40842 µs. 073db3b0545 standalone traced device sampler vs FP64 matched all B1/B16 greedy and full-vocabulary top-p checks. Blocking step times in µs were 90/788 greedy and 653/9327 at temperature 1, top-p 0.95.
* Official GPQA Diamond anonymous dataset access returned HTTP 401, restricted dataset. No authorized local CSV found. No retries via other routes. GPQA-10 and 198 pending, gate missed absent a measured score.
* Direct reads estimate 0.3 h. 26ab627b79b Mamba direct reads passed staggered B16 cache updates and cut B1 isolated mixer cycles from 304k to 35k. Its 84 readers fetched 32 active tiles in 4708 cycles. Extrapolate ~12.4k cycles per 84-column exchange and ~17.7k per 120-column MoE, plus barriers. Even 40k recovered across 52 layers saves 1.54 ms. Compare writer stamps and replay. Keep same producer lifetimes through a second barrier.
* 99cc6e4345b shared two-site ring passed exact TP across 200 alternating layers, B1/B16/B32 16.10/21.31/31.37 µs including test IO. Earlier snapshots cd19cbb174c and d4f23cf26ea failed import while the new pool class was pending. Joined 99cc6e4345b prompt took 304.77, 308.82, 300.16, 297.88 ms at T128, including transfer of all 32 final logits. 9.3× vs 128 position-zero decode steps. All 128 teacher-forced positions mean KL 0.006239 p95 0.019258, 124/128 matches. Last 32 with handoff at 96 mean KL 0.001655, p95 0.006594, 31/32. Four resets exact. Enable for every full block, keep short tails on recurrent programs until the partially filled tile has a validated state update. 752e4ea084e isolated Mamba SSD direct reads cut T128 from 632 to 145.89 µs and T256 from 1246 to 270.91 µs.
* Sweep estimate 0.7 h. Initial sizing with synthetic paged history and measured active experts, separately verify accuracy with a full prompt. At 1M, use reserved append pages after the full cache in the probe only. vLLM admissions remain capped at the specified maximum including the completion.
* 3abba96fe29 vLLM with on-device sampling and trace allocation tracking failed before serving the first request. Trace tracker caught a live generic-op cache buffer (1730) created after the headless trace and before replay. Estimate 0.15 h. Compile the superset including LM head, sampler and every bucket before capture. Use a private Mamba slot and an extra KV page for prompt warmup. Enable union routing at B>1 based on layer timing and joined B32 checks. Check batch invariance separately.

* 261d172ecd6 direct activation pulls B1 position zero. Traced MoE 263.98 µs, Mamba 160.45 µs, GQA 148.35 µs and head 911.37 µs. Combined savings vs 09a7ed38d2f about 10.7 ms, including Mamba mixer improvement. Full head norm exchange regressed to 222540 cycles vs ~36k. Restore one multicast per seven-tile stripe when all rows are needed.
* Weight bursts estimate 0.25 h. MoE critical up and down intervals 157136/85080 cycles vs 54432/54432 at peak. Mamba first projection and exchange 85895 vs 36742. Increase the number of outstanding reads before a fence from 4/5 to 12/15, two full groups buffered. Recovering half of these MoE and Mamba gaps would save 1.56 ms per step. Also expect ~0.14 ms from undoing the full head exchange regression.

* Prompt tails estimate 0.25 h. 7581b8c92c3 isolated Mamba at 16 lengths, including tails around face and tile boundaries, exact state and valid outputs under two distinct paddings. 1825ec5a843 GQA partial lengths passed with cache checks. Metadata now carries valid row count so a partial tile can update the two caches without padding tokens entering either one. Average serial tail cost before the direct-read change was 15.5 × 21.98 = 341 ms vs 76 ms per whole block. A single-token warmup may cost more but fixed partitions improve repeated session consistency.
* 1825ec5a843 TP sampler B16 nucleus 2.431 ms vs 9.327 ms (6.896 ms gain vs estimated 6.7), greedy 0.337 vs 0.788. Sparse and empty buckets also matched. B1 nucleus 0.650 and greedy 0.083 ms. 42/42 task containers preflighted. Tau3 fixture completed three local domains. No task grades inferred.

* Prefix reuse estimate 0.5 h for model integration. Save only aligned prompt boundaries to keep SSD and attention grouping fixed. Mamba snapshot per rank 23 × (524288 + 9216) = 12270592 bytes, 1.46 GiB for 128 entries, 24 µs per snapshot at peak. Saves at least one prompt page of computation per hit. Keep the default zero until serving can coordinate eviction with KV block ownership and cold-vs-reused outputs have passed.

### First full decoder sweep

06091bead75. Traced through LM head, no sampler. The timing fixture physically replicates a populated KV block 8192 times, sharing this prefix at B16. Each user has a private append page. Mamba state evolves on repeated steps at the same position. Three observations with two replays each, median step and mean floor based on the 23 device-recorded expert unions at the end of each sample. Preliminary sizing only. The fixture includes route logging overhead and compiled some program variants after trace capture. Repeat after warming all variants.

| B | KV tokens | Experts per layer | Floor ms | Step ms | DRAM |
|---|---:|---:|---:|---:|---:|
| 1 | 4096 | 6 | 3.299 | 11.683 | 28.23% |
| 1 | 32768 | 6 | 3.471 | 12.159 | 28.54% |
| 1 | 131072 | 6 | 4.060 | 13.790 | 29.45% |
| 1 | 1048576 | 6 | 9.565 | 28.191 | 33.93% |
| 16 | 4096 | 40.70 | 12.071 | 51.921 | 23.25% |
| 16 | 32768 | 40.49 | 14.776 | 58.328 | 25.33% |
| 16 | 131072 | 40.88 | 24.304 | 81.884 | 29.68% |
| 16 | 1048576 | 40.83 | 112.371 | 301.720 | 37.24% |

* Parallel normalization estimate 0.4 h. 261d172ecd6 median B1 writer 0→2 takes 46–50k cycles. Keep FP32 squared partials on 12 workers. Send those to all 84 workers to apply gamma in parallel instead of 7 serial iterations, keep the inverse RMS in destination registers and exchange normalized columns directly. Saving 15k cycles per layer would recover 0.58 ms. Extra read of each input tile costs ~0.34 µs at peak.

* a5f2b6bce90 server started with trace tracking, 39.62 s warmup. Correct 2+2 and native weather tool call with thinking on. First live 128/128 (5 measured trials) **84.81 tokens/s/user and total, 284.19 ms TTFT**, 0/635 decode steps sampled on host, no preemptions. Both speed thresholds missed. The 3.275 ms baseline DRAM floor limits arithmetic alone to ~305 steps/s. Need at least 6.04 ms off the served 11.79 ms step.
* Shared expert overlap estimate 0.35 h. Schedule both 15-tile shared slices before routing on 30 workers and move the router to four other workers. Prefetch the shared down projection separately and consume it last, preserving the sum order. 10.32 MB or 20.16 µs per layer becomes independent of the routing decision. Potential 0.46 ms gain across 23 layers, plus eliminating the 20-worker second wave and B1 row repack. Test against the new norm baseline.

* a5f2b6bce90 first API trial ended with 10/22 passes. The engine stopped on an invalid sampler parameter after receiving the plugin's top-p zero sentinel for greedy top-k=1. Identical seed zero under mixed requests also produced distinct outputs. Diagnose each test separately against the final build.
* Deterministic MoE estimate 0.5 h. Existing B1 scores determined addition order, B16 union scheduling determined a different order and added FP32 partials in groups of eight. Sort expert IDs after selection and restore the accumulator before multiplying each new group. Compare every BF16 partial on every rank between an active batch and independent requests. Expect little time change, one copy into DST replaces copy plus add.
* ffbc7c94080 with parallel normalization (and sparse Mamba pull, alternating attention state buffers) MoE 246.02 µs, Mamba 134.30 µs, GQA 138.17 µs and head 852.05 µs. Median MoE normalization cycles 25560 vs 46413 in 261d172ecd6. Await separate ablation of longer weight bursts.
* 2969c9ae5ad joined prompt replay under the allocation tracker passed. Full prompt time ~306 ms, unchanged teacher-forced metrics. Tail lengths 1, 2, 7, 16, 31, 33, 65, 97 and 127 exercised. Handoff to recurrent steps, KL 0.001480 mean and 0.004032 p95 over 32 positions, 31/32 matches.
* DRAM layout probe estimate 0.15 h. Compare K-major, output-column-major and expert-major reads, 1 to 4 tiles per packet on the exact per-worker projection shapes. 90 routed columns and 84 K tiles at 2 KiB take 30.24 µs minimum. The 84 × 90 down weights take the same. At 300 vs 400 GB/s these two differ by 25.8 µs per MoE, a 0.59 ms opportunity per step. Check if larger bursts or a checkpoint repack pay.
* f4182fbdcfd early shared expert with deterministic ordering B1 227.92 µs vs 246.02 µs, 0.416 ms saved across 23 layers. The critical up interval fell 164751→129543 cycles and down 76473→52793. Normalization and routing increased from 49562 to 91501 cycles under parallel DRAM traffic. Mamba 134.52 and GQA 138.73 µs.
* RMS invariance estimate 0.2 h. Same hidden vectors in different tile rows gave 1304 distinct Mamba branch values over four ranks, 392 positions and 2688 output channels. Verify each layer-zero input replicated to all 32 rows, then compare after replacing row-dependent reductions.
* e983c0f48f7 longer weight bursts 261.81 µs E, 156.05 M, 152.07 GQA, 769.95 head. Against 261d172ecd6 this recovered 0.27 ms including head, below the 1.70 ms estimate. Other Mamba changes included. 2969c9ae5ad B1 early shared expert 227.46 µs before sorting.
* 36e17092431 B16-only diagnostic with 128-token prefix reuse. 4224/4225 hits and all 24 greedy tokens equal a cold prefill. First token 9196.34 ms cold and 55.34 ms warm. Sixteen concurrent copies diverged at the second generated token. This predates fixed expert accumulation and fixed RMS ordering.
* Grouped prefill estimate 1.5 h. Golden trajectory with 6-slice packed waves, 30.96 waves and 128.70 active slices per layer, vs 4 × (64.54+2) separate expert reads. Expected 29.84 ms weight floor for all 23 layers vs ~62 ms, excluding routers. Process each set of up to 32 distinct tokens on 90 up and 84 down workers, restoring FP32 sums before the next FMAs. Align expert order with the small-block path. Use one program for normalization, gate, packing, both matmuls, and accumulation. Stage the final residual separately until multi-block TP is available.
* Joined invariance diagnostic estimate 0.25 h. Compare per-layer outputs after a shared 129-token prompt, independent pages and slot IDs, solo vs padded vs fully occupied, and mixed token values with a reversed slot map. The greedy parameter fix passed the top-k=1 check in 36e17092431. 12/13 non-penalty checks passed in this diagnostic, with seed reproducibility still failing.
* 2a9a4fc1b1c first projection showed no different values across 32 rows for 128 inputs even before the row-order fix. 3048187156e internal Mamba normalization restored B1 vs B16 exactness on all 392 staggered positions, preserving B1 state and output over 128 steps. 64baacd2596 GQA all 16 users bit-exact vs solo at 0, 896, 4096 and 32768 with noncontiguous page tables.
* 64a72638204 NoC1 burst/layout probe, GB/s baseline vs best among all layouts. 90 routed up columns 234.23 vs 237.49, down 219.58 vs 228.04, Mamba in 219.89 vs 223.18, vocabulary-sized 244.23 vs 249.85. The repack bound is small. The earlier 401 GB/s result used ReaderConfigDescriptor which selects NoC0 here. NoC selection estimate 0.2 h. Swapping reader and writer networks could recover 2.61 ms on 1.5 GB at 235 vs 398 GB/s, before accounting for different L1 contention. Reverse multicast corners for NoC1.
* Mamba prefetch estimate 0.15 h. Each worker actually consumes at most two projected columns, leaving 79 tiles unused. Reclaim those slots and grow the input weight stream from 24 to all 84 K tiles. With the measured 220 GB/s projection stream and ~30 µs norm interval, this can overlap at most 30 µs per layer or 0.69 ms per step. Check NoC0 and NoC1.
* d88d2d81a38 → f4182fbdcfd T32 SDPA mixer after 131072 cached tokens 13.55→2.72 ms and at the end of 1M 107.88→20.99 ms per layer. T128 13.58→10.48 and 108.01→83.28 ms. Worst sampled long relative L2 0.001794. The 1M result is for the last block only.
* b7ee00d23be 128-row grouped MoE matched four B32 calls on every row and rank. Global branch error vs fp32 0.004284, worst individual row 0.10570. Check corrected scores and selected experts on that row. Time 6.228 ms per layer. Median worker cycles 397053 for norm and routing, 95229 scheduling, 251140 first wave, 7554001 remaining waves, 4321 final write.
* Packed wave buffering estimate 0.25 h. Reuse the 90-tile L1 activation buffer for the up input and down input at disjoint times. Increase up and down weight windows from 24/30 tiles to 84/90. At 230 GB/s, one 90-column wave takes ~135 µs DRAM vs 186 µs measured, an overlap opportunity up to ~1.58 ms per layer at 31 waves. Measure both sizes with the same activation alias.
* 606ad8a75d8 all 131072 logits equal for a 129-token prompt followed by one step solo, padded, copied across 16 users, and in a staggered batch with different page and slot assignments. Each intermediate residual also matched.
* Two-network DRAM probe estimate 0.15 h. Split the seven 12-tile K segments across two NoCs in each worker, and compare with splitting columns. Going from 235 to 450 GB/s would save 3.05 ms for 1.5 GB of weights. Even at 400 GB/s, an additional 50 GB/s is worth 0.42 ms. Test the routed, Mamba and head shapes, and short vs many waves.
* Activation exchange estimate 0.2 h. 84 × 100 peer pulls requiring two 32-byte requests each could use one 544-byte request or a compact 64-byte row. A ~30 µs normalization tail also includes FP32 scale computation. Halving the tail across 53 sites would recover ~0.8 ms. Measure isolated pulls, direct writes, multicasts and single-packet alternatives including the 16- and 32-row cases.
* b3248b2d70a layer 1, B16 union vs solo, all 172032 BF16 partials identical. Branch relative L2 vs fp32 0.001056.
* 57a89c1e378 initial served adapter comparison, T32 prompt, BF16 weights. Short 124/128 matches, mean KL 0.004766, p95 0.01626. Agent chat cold 472/479 matches, worst p95 0.137. Splitting at token 255 yielded 474/479, worst p95 0.114 and maximum logit change 7.875. At 32768 cold and unaligned resume both matched 355/358. Cold KL mean/p95 by bucket 0.003103/0.000756, 0.001301/0.000062, 0.003906/0.001130. Resume 0.003926/0.000775, 0.000427/0.000055, 0.001927/0.001235, maximum logit change 4.008. Diagnose sensitivity and test shipping aligned cache separately.
* Projection prefetch estimate 0.2 h. Use the 84-column input buffer and expert exchange space at different times. Buffer all 84 K weights for the routed and shared up projection, 90 routed and 30 shared for down. At 220 GB/s the extra 60 down weights per worker allow ~47 µs more overlap in each MoE. The 40-column attention input gets room for 60 more weights per worker (~22 µs). LM head gains 60 tiles of overlap with normalization. Maximum gain ~1.27 ms.
* 3889d169879 NoC0 read rates on the actual layouts are 384.63 GB/s routed up, 365.91 down, 382.41 Mamba input and 383.00 head. Corresponding single-layer traces 145.51 µs MoE, 93.43 Mamba, 139.69 GQA and 708.36 head at B1 position 0. Estimated gain over f4182fbdcfd, 2.98 ms per step, excluding changes to attention. Use NoC0 for weights and NoC1 for peer activation traffic. Verify end-to-end.
* a2d66577452 Mamba 125.53 µs vs 134.52 on NoC1, 0.21 ms recovered vs maximum 0.69 ms. d6abb321ef4 SDPA T128 at 1M improved 83.28→34.42 ms per layer. This is one block at the end of the prompt.
* Active head estimate 0.15 h. B1 head spends 103172 cycles (~76 µs) finalizing norm and reading 84 full tiles. The 84 single-row payloads need only 5376 B, and the active-only path used in Mamba takes 22675 cycles. Expect 60 µs. Check active logits for both decode shapes against full 32-row prefill.
* Active rows estimate 0.2 h. Skip 30/32 SFPU face iterations for B1 binary operations where possible (2 iterations on each of two faces vs 8 on each of four). On 3889d169879 the 7 RMS squares and 6 adds are within a 7k cycle tail, the second 11 sums, scale and activation gather take 24k, router matmul and sigmoid another 9600. Recovering 4k cycles per layer across 53 projections would save 0.16 ms. Compare active rows bit for bit.
* b3248b2d70a first T128 trace + 128-token restore passed. 31/32 top-1 matches on the last 32, KL 0.001081 mean and 0.004055 p95. Warm 159.51–186.72 ms with save vs 306 ms for T32 calls. Use this path for aligned whole pages by default. Recheck on NoC0.
* FP32 residual estimate 0.6 h. CPU control rounding residuals alone reproduced p95 KL 0.044 and 0.104 in the sensitive sections of the agent trajectory. Stock HF vs streamed FP32 matched all 479 top tokens. Retain FP32 sums between layers and through normalization before BF16 matrix multiplications. Three reads and one write of a full extra BF16 tile on each of 84 workers across 52 layers add ~35.8 MB of traffic, 70 µs per decode at peak. Check unaligned and aligned prefill, batch invariance and first-token overhead before choosing the default.
* 2a9bfb67d2c at NoC1, full weight windows cut T128 MoE from 6.219 to 3.884 ms with identical outputs vs four union calls. Row 94 picked 114 instead of 80 at the fp32 cutoff, margin 0.0000877. 4 of 128 routes differed from fp32, 0 vs CPU with BF16 input and normalized row. Schedule on 23 golden layers averaged 30.96 waves of up to six slices, 128.70 slices read vs 109.26 unique. Grouping the two shared slices separately would reduce to 28.83 waves.
* c147e62b34e dedicating 4/7 of workers to NoC0 reads and 3/7 to NoC1 improved 90 routed columns 385→463 GB/s, six down slices 373→461, Mamba in 381→460 and head stream 396→485. Splitting each column's K tiles 4/7 and 3/7 yielded 461, 454, 453, 478 GB/s. Try the worker split in a fused program so each reader still has a dedicated network. Estimate 0.4 h. Potential 0.68 ms on 1.5 GB at 385 vs 466 GB/s, subject to contention from peer pulls on both sides.
* 74bf7760273 activation exchange, 84 producers and consumers with two barriers. NoC0/1 paired 32-byte pulls 9.51/9.72 µs, one 544-byte pull 19.19/8.99 µs. No reliable B1 gain. For 2048 bytes a pull took 57.80/72.62 µs vs 24.12/34.99 for a direct write to each peer and 114.99/119.90 multicast. The T128 prompt does this twice per wave. Test direct writes.
* 61f136bc244 NoC0 with full columns, B1 position-zero times in µs. E 140.19, M 82.77, GQA 93.52, head 673.66. The GQA mixer also changed. Enable full columns for the reduction in all four. At the last producer the fastest rank spent 0.37–0.39 µs publishing, 1.24–1.44 waiting, ~2.67 reading and ~1.19 adding and storing. Other ranks waited 5–23 µs due to skew.
* 19b11b65167 head identical vs full for all 131072 B1 and 2097152 B16 logits. T128 grouped E under NoC0 with full wave buffers 3.870 ms vs 5.003. Enable the buffers and let the scheduler reuse up-projection input space until it releases wave zero. Direct-write experiment estimate 0.3 h. The two exchanges take ~111k cycles in wave zero. Reducing transfer time by 25 µs per exchange across 32 waves would save 1.6 ms per layer. Pairing shared slices could save another two exchanges of each kind, up to 0.24 ms.
* 03899de0d50 B1 active SFPU vs full, exact E/M/GQA/head, 138.06/82.47/93.54/625.07 µs. The head also included the active-row gather. Estimated savings of all four vs 61f136bc244 total 0.105 ms. Enable active rows for B1.
* 38b2df9d47d B1 synthetic history, 5 samples of 12 unsampled steps, trace allocation tracking. 32768 6.653 ms vs 3.471 ms, 52.17%. 128 6.221 ms vs 3.275 ms, 52.64%. DRAM criterion reached in this trial. Need to confirm on final setup. Weight scale and accuracy unchanged by the NoC swap. This trial used grouped prefill, before enabling the longer B1 expert window.
* T1024 expert estimate 1.5 h. Eight 128-token executions of E cost ~31 ms at the new window size. Pack the 8192 assignments by expert and then into 32-token tiles, six tiles concurrently over 90 workers. The assignment count bounds tile count between 256 and 382 at two shared and six routed per token. At 5.161 MB per tile that gives a DRAM floor 2.58–3.85 ms per E before weight reuse. Input packing, output scatter and continuous FP32 accumulation are on the critical path. Test vs 8 fixed 128-row calls.
* e4345295df4 FP32 residuals T128 last 32 rows, mean KL 0.000705 and p95 0.002800, 31/32 matches. Aligned snapshot restore exact. Warm ~136 ms before enabling prompt buffers and direct writes. The B1 device comparison for the chat and 32K fixtures will decide.
* 31ed3e7147d mixed dedicated NoCs vs 61f136bc244. E 139.77 vs 140.19 µs, M 96.92 vs 82.77, attention 112.90 vs 93.52, head 539.45 vs 625.07 after active rows. Use mixed readers only on head. A standalone attention profile at 19b11b65167 failed with NameError after passing the numerical checks. The profile function had relied on CLI globals. Pass options explicitly.
* 978b520bfb0 direct sends cut grouped E1 from 3.870 to 2.663 ms, with paired shared slices 2.497 ms. E3 2.520 and E20 2.243 ms. Every active output bit on all four ranks matched four B32 runs. Row 1 of E20 had a routing cutoff margin 0.00000381, one selection changed. Enable direct sends and pairing.
* 1024-token orchestration estimate 0.4 h. Use eight distinct reserved KV pages and permit one Mamba snapshot on an interior 128 boundary. At 5252ae1d168 T1024 with embedding Mamba projection pair 3.31 ms, GQA pair 3.27 and E reduce 0.71 ms. Before mixer computation and experts this gives ~112 ms total. Compare complete latency to eight 128-row calls, including a resume at offset 896.
* 6bebca19eaf TP published via three peer reads and local face copy B1 ~14.47 µs vs 16.10 µs, exact on all ranks. B1 greedy 60.16 µs, nucleus 422.79 µs after distributing vocabulary across TP. The earlier dual-DM sampler 3d75c9c7bb3 failed the greedy test, 1293 vs 1048, and was reverted.
* a0488d6c856 T1024 SDPA bit-exact vs eight T128 blocks including KV. At offsets 0, 32768, 131072, final 1M block, 1.012, 10.009, 35.637, 274.432 ms per layer. Slurm socket timeout after a clean job and during subsequent preflight at ~03:11 UTC, no reset. Same allocation confirmed running again at 03:12:16.
* Physical sweep estimate 0.4 h for implementation and short validation. Use one growing prompt with 1024-token calls, save its prefix state at each checkpoint, give each request a separate last input page and real following token. Restore recurrent state before each timed step. Compare the complete logits from the separate instrumented routing call against each timed call. Extra space for the measurement only, 16 final prompt pages in addition to the 16 private append pages. At 1M the extra append is probe-only. Add 352 useful SSD tile products per 32 rows and Mamba layer, 416 executed including redundant local interaction products.
* e4345295df4 via cached adapter, FP32 residuals, per-trajectory aggregate KL mean/p95, top-1. Reasoning 0.009021/0.017089, 124/128. Chat 0.015198/0.019542, 471/479. At 32768 0.002312/0.000826, 353/358. Aligned cold vs restored maximum logit delta 0.0 at both 384 and 32640, two physical hits. The logit-only comparison uses host readback throughout (1919/1919 steps).
* b392c8fde44 E1 1024-token FP32-input projection matched eight separate T128 calls bit for bit. Median 9.749 ms across 320 assignment tiles at a 3.226 ms floor. Identical-input stress 8.090 ms across 256 tiles. First-wave cycles 56436 to pack inputs, 12404 until all activations ready, 48462 exchanging activations, 88082 on six ordered down projections with gather and scatter. RMS/router 1.29 ms, scheduling 0.35 ms.
* Vocabulary projection estimate 0.3 h. On split NoCs, median worker ~416k cycles after normalization and maximum 650k. 1024 output columns leave a final wave of 24. Try 94 (84 in the final wave), 86 (78) and 64 workers. Also reorder each worker's 84 K tiles to span all eight banks and increase read window to two columns. 176 MB at 485 GB/s is 363 µs. Maximum recoverable 176 µs from 539.45 µs. Verify all output bits.
* Scheduler reliability estimate 0.08 h. Repeated slurm_load_jobs socket timeouts at 03:17 affected clean post-checks and prevented queued launches. Retry exactly the same squeue check on socket timeout only. An allocation change or a denial stops the job immediately. The board lock, open-handle check and reset rules are unchanged.
* Two readers per B1 expert worker estimate 0.35 h. Between routing and activation exchange, the BRISC can read the last 36 of 84 up weights and optionally 15 or 30 of 90 down weights. The earlier split-stream K probe suggests 461 GB/s up and 454 down vs 385 and 373 with a single reader. Upper bound (15.48 MB per projection) ~14 µs per layer or 0.32 ms per step. Check whether the extra traffic blocks the exchange.
* Whole-stack golden replay estimate 0.25 h. At every boundary replace the joined residual with the corresponding CPU golden cast to its configured type. Run T128 prefill and then 128 individual tokens through all fused layers. Measure both the residual and the branch relative to each input using the same isolated-layer checks.

### Cached adapter accuracy trials

Full weights in BF16 on device, FP32 reference from original checkpoint, HiFi4, FP32 accumulation. Both variants use the grouped prefill and traced recurrent decoder through CachedCascadeForCausalLM. Each restored run matches its cold run bit for bit over all vocabulary logits. The replay requests logits directly, so all 1919 decode steps per variant have host readback. The first 128 positions combine reasoning and Python. The 512- and 32768-token contexts use multi-turn Python tool interactions. Tool output predictions are excluded. KL is in nats. Cache hits cover 384 and 32640 tokens.

| Residual and commit | Positions | Scored | KL mean | KL p95 | Top-1 |
|---|---:|---:|---:|---:|---:|
| FP32 e4345295df4 | 0–127 | 128 | 0.009021 | 0.017089 | 96.88% |
| FP32 e4345295df4 | 511–638 | 110 | 0.022813 | 0.082106 | 95.45% |
| FP32 e4345295df4 | 639–766 | 128 | 0.002090 | 0.000813 | 100.00% |
| FP32 e4345295df4 | 767–894 | 112 | 0.039271 | 0.078265 | 97.32% |
| FP32 e4345295df4 | 895–1022 | 128 | 0.000815 | 0.001068 | 100.00% |
| FP32 e4345295df4 | 1023–1023 | 1 | 0.000197 | 0.000197 | 100.00% |
| FP32 e4345295df4 | 32767–32894 | 128 | 0.002084 | 0.000479 | 97.66% |
| FP32 e4345295df4 | 32895–33022 | 112 | 0.002270 | 0.000031 | 100.00% |
| FP32 e4345295df4 | 33023–33140 | 118 | 0.002600 | 0.001032 | 98.31% |
| BF16 72748bd7944 | 0–127 | 128 | 0.004766 | 0.016257 | 96.88% |
| BF16 72748bd7944 | 511–638 | 110 | 0.034316 | 0.136974 | 97.27% |
| BF16 72748bd7944 | 639–766 | 128 | 0.002969 | 0.001090 | 99.22% |
| BF16 72748bd7944 | 767–894 | 112 | 0.040554 | 0.134979 | 97.32% |
| BF16 72748bd7944 | 895–1022 | 128 | 0.000661 | 0.001085 | 100.00% |
| BF16 72748bd7944 | 1023–1023 | 1 | 0.000124 | 0.000124 | 100.00% |
| BF16 72748bd7944 | 32767–32894 | 128 | 0.003103 | 0.000756 | 98.44% |
| BF16 72748bd7944 | 32895–33022 | 112 | 0.001301 | 0.000062 | 100.00% |
| BF16 72748bd7944 | 33023–33140 | 118 | 0.003906 | 0.001130 | 99.15% |

FP32 residuals improve p95 in the two sensitive agent buckets. In aggregate the BF16 trial matched 124/128, 472/479 and 355/358 vs 124/128, 471/479 and 353/358 with FP32 residuals. Long top-1 and p95 remain inside the measured short range. Compare speed on both and check maximum context before finalizing precision.
* 9bac52b8a51 joined FP32 T1024 test stopped at B1 decode warmup under TT_THROW. Static CB end 1219584 exceeded live buffer base 1204160 by 15424 B with sampler and collective present. Estimate 0.1 h. Alias the 40-tile QKV gather with the 84-tile normalized input after all QKV producers finish. Reclaims 81920 B without reducing the weight window. Verify with full buffers.
* BFP8_B head estimate 0.3 h. A TP shard has 86016 tiles. With exponents included it would shrink from 176.16 MB to 93.59 MB, DRAM floor 344.06 to 182.78 µs. At 350 GB/s expected gain ~0.236 ms. CPU head-only control using original hidden states gave short KL 0.000232 mean and 0.000710 p95, 127/128. Agentic 0.000021 and 0.000124, 479/479. Check the combined path before selecting this precision. All trials use the original source weights.
* 72b9be2ee74 changed LM head from K-major to column-major tiles. All logits bitwise identical across both layouts × 84 and 168 tile windows × 64, 86, 94, 96 and 100 workers at B1 and B16. K-major B1 534.71 µs, contiguous K B1 376.27 and B16 385.94 µs with 64 workers and a 168-tile window. B1 DRAM 91.44%. Keep contiguous K and 64 readers. In the same trial E1 B1 136.45 µs baseline, 125.09 µs with BRISC reading 36 trailing weights, 126.03 µs adding 15 down weights and 128.36 µs adding 30. The first split saved 0.261 ms vs 0.32 ms theoretical across 23 layers. Residual matched the non-split, full-arithmetic version exactly.
* Joint optimized decode estimate 0.25 h. Relative to 38b2df9d47d expect ~0.51 ms improvement from the new head layout, trailing expert reads, three TP reads, and deeper weight windows. Test all original golden inputs and repeat 32768 using an actual prefix.
* Packed MoE ablation estimate 0.25 h. E1 per 128 rows 2.497 ms vs ~1.28 ms DRAM. E1 at 1024 mixed rows 9.749 ms vs 3.226 ms. Time the unchanged prologue, scheduling and CB protocol with combinations of weight reads, activation payloads, FMAs and local permutation removed. Compare the full probe against the shipping program bitwise. Never use the omitted-payload runs for model metrics.
* 44713fc3bc2 resolved the attention buffer overlap. Joined FP32 T1024 including interior save took 420.68–433.96 ms versus 640.49–650.50 ms for eight 128-row chunks. Exact logits for both decompositions and the cache restart.
* 72748bd7944 server trial stopped in warmup with 58560 B L1 overlap, before requests. This revision predates the 81920 B QKV alias fix. Recheck server on the new join.
* Expert BFP8_B estimate 0.6 h. For each of up and down, 23 layers × 8 slices × 1260 tiles × 960 B savings reduces B1 compulsory traffic by 222.57 MB or 0.435 ms. At T128 with 127 expert slices and 23 layers, ~6.90 ms reduction per side at 512 GB/s before overlap. Test both separately, together, and combined with head rounding. CPU controls at b24810649ee support a trial. The all-rounded agentic KL mean/p95 was 0.006031/0.016711 with 475/479 top-1 matches versus BF16 0.008979/0.010257 and 475/479. Recompute actual floors when changing precision.
* T128 two-hop exchange estimate 0.2 h. Direct NoC1 writes to 84 peers need 14.45 MB and 34.99 µs. On a single 32 B/cycle ingress the receive floor is 3.98 µs at 1350 MHz. Replicating a row then multicasting contiguous blocks of 10 tiles down the columns should cut bisection traffic, with a second synchronization. A 15 µs saving twice per wave across 31 waves × 23 layers is worth up to 21.4 ms before overlap. Probe both axes with multicast or unicast.
* 4a44cfa2e4e expert ablations, median ms on layer 1. Full probe bitwise equal to production. T128/T1024 baseline 2.4954/9.6175, no weight reads 2.4428/7.5164, no inter-worker activation payloads 2.1121/6.1578, no FMAs 2.2704/9.1344, no local permutations 2.3440/9.0289. Removing both weight and activation movement 0.7957/3.9965, then also FMAs 0.5658/3.5116, all four 0.4422/2.1585. Savings are non-additive because transfers overlap. The isolated weight reduction has little impact at T128 until the activation path improves.
* Prompt routing pipeline estimate 0.3 h. T128/T1024 prologue before scheduling took 224618/1746122 cycles (0.166/1.293 ms), 3.83/29.75 ms across 23 layers. Map 12 partial norms and 4 gate columns to otherwise idle workers, gather only the two FP32 row faces at each of 32 top-k workers and overlap top-k and gate matmul with next block normalization. At two barriers vs four per block and half the old time, expected 1.9/14.9 ms gain. Compare each rank to existing fixed-order unions and eight calls to T128.

### Joined real-prefix trial

4a44cfa2e4e with FP32 residuals and T1024 enabled, BF16 weights. A single trajectory grows to 32768. Snapshot before each endpoint’s last 128 tokens, then branch the last page to independent physical pages for B16. The instrumented trace and all five measured traces agree bitwise at every endpoint, including after restoring the unbranched prefix. Each measurement is a single blocking traced step through logits. No sampler in these timings. Use the separate server measurements for requests. At 32768, the change vs the earlier synthetic 6.653 ms is −0.665 ms, including a different test fixture.

| Batch | Cached tokens | ms | DRAM floor ms | Utilization |
|---|---|---|---|---|
| 1 | 4096 | 5.650 | 3.299 | 58.38% |
| 16 | 4096 | 34.186 | 15.639 | 45.75% |
| 1 | 32768 | 5.988 | 3.471 | 57.96% |
| 16 | 32768 | 38.471 | 17.726 | 46.08% |

Prefill including host logits took 84.25 ms at 128, 1.653 s at 4096 (41.90 ms FPU, 2.54%) and 13.958 s at 32768 (410.87 ms FPU, 2.94%). Long chunks include a logit read each 1024 tokens. The expected gain from joining the new T128 Mamba and attention projections alone is ~7.5 ms. Stage timing estimate 0.35 h. Measure wall-clock counters between programs and an empty series for dispatch overhead, and check logits against the uninstrumented path before interpreting timings.

* 4a44cfa2e4e layer-by-layer, all 128 tokens. Each of the 52 programs in both modes was given the FP32 golden input, with persistent state. All ranks equal. Worst prompt/decode relative branch errors for Mamba 0.009653/0.008875, attention 0.019172/0.019172, experts 0.023990/0.023990. Worst branch correlation 0.999714 in layer 22. Largest full residual relative errors Mamba 0.003354/0.003323, attention 0.009500/0.009500 and experts 0.009373/0.009373. All 208 branch and residual checks passed.
* B16 six-slice scheduling estimate 0.35 h. 4096 tokens, 34.19 ms vs 15.64 ms DRAM. With eight slices the first 20 workers read 168 up tiles in 24-tile windows while the other 80 read only 84. At six slices, all 90 active workers read 84 and the 84 down workers each read 90. With a complete window for each and direct producer writes, aim for 25% of the 18.55 ms total gap (4.64 ms). Compare all ranks to the original eight-slice pull schedule including zero, partial and full rows of valid inputs.

* 4a44cfa2e4e served trial, T1024 enabled, BF16 residuals, 1:12 scheduling, default thinking. Five fresh 128/128 requests mean 173.5267 tokens/s per user and total, 100.129 ms to first token, 0/635 decode steps sampled by host, no preemptions. Ratios 50.01% and 28.16% relative to theoretical floors. Prefix hit 42.59 ms vs 1795.68 ms cold and identical 24-token responses including all 16 concurrent copies. The extra host-side first-token sampler includes vocabulary sorting. A 60-row CPU probe took median 10.32 ms with 4 threads. Target device sampling to remove this delay.
* Ordered expert scheduling estimate 0.25 h. CPU probe on all short goldens, always pair shared reads. Greedy pack issued 128.70 slices and 28.83 waves. Placing up to 32 rows of an expert together in the first eligible wave reduced this to ~118.52 slices and 28.39 waves. At 512 GB/s the expected BF16 weight floor gain is 2.36 ms at T128 before accounting for the extra planning pass. Delaying only the spill without backfilling would take 32.39 waves. Preserve per-token order and fall back to the original bounded plan if 63 routed waves are exhausted.
* Packed-weight cross-check estimate 0.15 h, part of the 0.6 h precision probe. Up and down separately and together, compare each rank's partial against an independent CPU rounding implementation feeding BF16 weights into the same kernel. Compare the resulting branch to the full-precision golden as a separate check. Reordering BF16 expert columns is low priority. On 3889d169879 the best contiguous vs current stream rates for down were 379.63 vs 375.48 GB/s, up 384.36 vs 384.99 GB/s. At B1 the down difference would save only ~14 µs for all 23 layers.

* Two-hop integration estimate 0.15 h. Test horizontal and vertical broadcasts in a live wave with DRAM traffic, for both projections at 128 and for down at 1024. From 4a44cfa2e4e, completely removing these payloads would save 8.82 ms across all layers at 128. Test every active output on all four chips against independent smaller waves before choosing an exchange strategy.

* Prompt counters estimate 0.2 h. Measure unique routed expert IDs and executed expert slices in the normal order, summed phase times and independent 1024-token suffix latency at each eligible start. At maximum length time the final 1024 positions because an additional token would exceed the checkpoint limit. Collect counts in a separate marked replay, require equal logits, and leave all counters off for serving.

* 4a44cfa2e4e API 22/22 passing with request-only thinking override, elapsed 497.18 s. Thinking, final answer and native tool call passed with the server default. No API failures on this build. Full trial including API, chats, prefix checks and points sampled 7447/15083 decode steps on the host. Tier FUNCTIONAL, missing COMPLETE on first-token time and the explicit 174 tokens/s gate by 0.4733 tokens/s.
* Shutdown estimate 0.15 h. API parent exited 0 but logged a forced EngineCore kill at 03:49:39 with a zero-second shutdown timeout. The following 3687fad2eb7 precision job failed before loading weights. At 03:50:06 device 3 timed out opening Ethernet 22-25. The runner reset after TT_THROW with allocation and board-user checks. Detect this specific forced worker exit even if the outer command returns 0. Add a grace period on subsequent serving builds and require clean worker shutdown.
* Stage accounting estimate 0.15 h. Use one worker per chip to record intervals between successive program submissions, subtract the median of sixteen back-to-back markers per chip, then average the four ranks. Preserve the independent blocking time for end-to-end numbers. Group decode bytes by complete fused program and prompt work by stage. A TP-only reduction has zero matrix work. Attribute its full time to the gap from the FPU floor.

* Device recovery complete. 39131b09905 SSD passed after the checked reset. 07547ca6941 transfer µs on 84 workers, 2048 B apiece. NoC1 direct 34.997, two multicasts 30.132, direct row plus column multicast 24.618, multicast row plus direct column 30.342. NoC0 direct 24.255 vs 24.103 best. Check mode 4 before using it in the model.
* 3687fad2eb7 BFP8_B vocabulary measured 213.03 µs at B1, 225.88 µs at B16 with 64 workers and depth 168, identical across layouts and worker counts. B1 gain 163.24 µs vs 236 µs estimate. B16 isolated output KL mean/p95 0.000679/0.001311, 15/16 top-1. This is an opt-in speed experiment pending end-to-end accuracy.
* e8f9d1c1a56 pipelined expert routing reduced E1 128-row latency from 2.4954 to 2.4756 ms and 1024-row latency from 9.6175 to 9.3060 ms. T1024 repeated-row stress 7.7972 ms. Equivalent to ~0.46/7.16 ms gain across 23 layers vs 1.9/14.9 ms estimated. T128 exact vs four T32, T1024 exact vs eight baseline T128 for all ranks. Adopt both the pipeline and 1024-row chunking. The latter was already enabled during 4a44cfa2e4e served trials.
* 2964e051829 B1 device stochastic sampler 151–153 µs vs ~423 µs. One-candidate nucleus 80.26 µs, B16 1.396–1.518 ms vs 2.49–2.63 ms. The first pass now includes histogram generation and each bin goes to its reducing worker. Combined with reducing replicated receive space this frees 48 KiB per sampler core.

* Normalization traffic estimate 0.15 h. The T1024 pipeline still spends 1.308 million cycles in routing and RMS, 40.86k per block, vs 5376 cycles minimum for an 84-tile gate column. The row inverse depends only on column zero. Test the two left faces (2048 B) and gather/scatter of the 32 FP32 values (128 B) vs 4096 B multicast. A 20% reduction here would save 4.46 ms per 1024 tokens across all layers. Require unchanged top-k and per-rank outputs.

### Program measurements at eb063953bdc

FP32 residual stream and T1024 enabled. Independent unmarked timed calls and marked probes with identical logits. T128 74.732 ms vs 84.250 ms (9.52 ms gain vs 7.5 ms predicted), T4096 1.352 s and 3029.7 tokens/s at 3.10% FPU, T32768 11.576 s and 2830.6 tokens/s at 3.55% FPU. The T128 tile floor is 1.304 ms, 1.75%. B1/B16 decode including physical KV at 4096 took 5.663/34.077 ms (58.24/45.89%) and at 32768 5.992/36.903 ms (57.92/48.04%). Stage markers below show individual final chunks for longer prompts. The marked sum excludes host copies and synchronization. It is independent of the end-to-end values. The 54.23 ms routed program total at T128 and 27.65 ms at B16 32768 are the largest gaps.

#### Prefill 128 starting at 0

| Program family | Measured µs | FPU floor µs | Gap µs |
|---|---:|---:|---:|
| MAMBA.input | 3256.50 | 269.78 | 2986.72 |
| MAMBA.mixer | 3091.31 | 13.96 | 3077.35 |
| MAMBA.output | 3747.32 | 106.58 | 3640.74 |
| ATTENTION.input | 541.10 | 34.75 | 506.34 |
| ATTENTION.mixer | 451.69 | 1.65 | 450.04 |
| ATTENTION.output | 927.52 | 27.80 | 899.72 |
| MOE.expert | 54225.88 | 812.66 | 53413.22 |
| MOE.reduce | 2302.73 | 0.00 | 2302.73 |
| vocabulary | 403.88 | 37.07 | 366.81 |
| Total | 68947.94 | 1304.26 | 67643.68 |

Mean marker interval 0.909 µs.

#### Prefill 1024 starting at 3072

| Program family | Measured µs | FPU floor µs | Gap µs |
|---|---:|---:|---:|
| MAMBA.input | 23587.07 | 2158.22 | 21428.85 |
| MAMBA.mixer | 21265.86 | 111.65 | 21154.20 |
| MAMBA.output | 27837.89 | 852.63 | 26985.26 |
| ATTENTION.input | 4005.61 | 278.03 | 3727.58 |
| ATTENTION.mixer | 13815.66 | 595.78 | 13219.88 |
| ATTENTION.output | 7177.76 | 222.43 | 6955.34 |
| MOE.expert | 219217.53 | 6501.30 | 212716.23 |
| MOE.reduce | 17537.16 | 0.00 | 17537.16 |
| vocabulary | 406.15 | 37.07 | 369.08 |
| Total | 334850.68 | 10757.12 | 324093.56 |

Mean marker interval 0.909 µs.

#### Decode B1 after 4096

| Program family | Measured µs | DRAM floor µs | Gap µs |
|---|---:|---:|---:|
| MAMBA.decode | 1765.18 | 898.82 | 866.36 |
| ATTENTION.decode | 674.32 | 169.79 | 504.53 |
| MOE.decode | 2784.23 | 1885.90 | 898.33 |
| vocabulary | 365.68 | 344.07 | 21.61 |
| Total | 5589.41 | 3298.58 | 2290.83 |

Mean marker interval 0.901 µs.

#### Decode B16 after 4096

| Program family | Measured µs | DRAM floor µs | Gap µs |
|---|---:|---:|---:|
| MAMBA.decode | 3594.64 | 1258.46 | 2336.17 |
| ATTENTION.decode | 1545.60 | 538.43 | 1007.17 |
| MOE.decode | 28408.75 | 13498.06 | 14910.70 |
| vocabulary | 370.79 | 344.07 | 26.71 |
| Total | 33919.78 | 15639.03 | 18280.76 |

Mean marker interval 0.900 µs.

#### Prefill 1024 starting at 31744

| Program family | Measured µs | FPU floor µs | Gap µs |
|---|---:|---:|---:|
| MAMBA.input | 23561.69 | 2158.22 | 21403.47 |
| MAMBA.mixer | 21243.40 | 111.65 | 21131.74 |
| MAMBA.output | 28006.16 | 852.63 | 27153.53 |
| ATTENTION.input | 4010.56 | 278.03 | 3732.53 |
| ATTENTION.mixer | 58223.22 | 5340.85 | 52882.36 |
| ATTENTION.output | 7128.28 | 222.43 | 6905.86 |
| MOE.expert | 218851.71 | 6501.30 | 212350.41 |
| MOE.reduce | 17594.59 | 0.00 | 17594.59 |
| vocabulary | 405.13 | 37.07 | 368.05 |
| Total | 379024.74 | 15502.19 | 363522.55 |

Mean marker interval 0.916 µs.

#### Decode B1 after 32768

| Program family | Measured µs | DRAM floor µs | Gap µs |
|---|---:|---:|---:|
| MAMBA.decode | 1761.20 | 898.82 | 862.39 |
| ATTENTION.decode | 1008.93 | 341.82 | 667.11 |
| MOE.decode | 2780.30 | 1885.90 | 894.40 |
| vocabulary | 365.36 | 344.07 | 21.29 |
| Total | 5915.80 | 3470.61 | 2445.19 |

Mean marker interval 0.904 µs.

#### Decode B16 after 32768

| Program family | Measured µs | DRAM floor µs | Gap µs |
|---|---:|---:|---:|
| MAMBA.decode | 3610.02 | 1258.46 | 2351.55 |
| ATTENTION.decode | 5095.13 | 3290.94 | 1804.19 |
| MOE.decode | 27652.29 | 12832.78 | 14819.52 |
| vocabulary | 372.71 | 344.07 | 28.63 |
| Total | 36730.15 | 17726.26 | 19003.90 |

Mean marker interval 0.901 µs.

* 6ab0b8a5390 tested six-slice schedules on layers 1 and 22. Traced B16 µs 1434/1152 baseline, 1146/904 with full windows and pulls, 1059/829 with direct writes. Five valid rows 847/695 down to 590/511. All-zero batch regressed 258/260 to 273/274, a case without usable decode results. B32 2438/2068 down to 1477/1225. All output bits matched on all ranks including after repeated traces. Adopt direct writes in batched expert programs, estimated 7.55 ms B16 gain at 32768 (27% of 27.65 ms), greater than the initial 4.64 ms aim. Check the joined layer, caches and concurrent responses.
* be89bf34c3b long GQA on separate K and V NoCs. At 1048576 cached tokens, per layer B1 2169→1385 µs and B16 33060→21160 µs. Error against fp32 at position 1048575 relative L2 0.001776 and every B4/B8/B16 row matches B1 exactly. B16 after 32768 1112→858 µs. Use split for long batches, leaving B1 32768 unsplit at ~176 µs.

* a96dcedd84c exact T128 across all ranks vs four independent T32 calls. Layers 1/8/22/51 active slices 143/127/130/138 → 133/120/117/131. Median layer ms 2.474/2.393/2.339/2.430 → 2.368/2.280/2.245/2.331. Mean time saving times 23 layers is 2.36 ms, matching the predicted 2.36 ms. Enable bounded whole-slice placement for 128 rows.

* ecea95d6b9d expert compression, layer 1. BF16, packed up, packed down, packed both respectively, µs per call excluding TP. B1 122.38/107.46/108.00/92.79. B16 1597/1386/1335/1127, prior eight-slice program. T128 2494/2479/2482/2458. Every rank exactly matched BF16 weights rounded by the CPU block-float simulator. Biggest relative error vs original full-precision reference was 0.00297. The two-sided B1 saving is ~0.68 ms across layers, less than the 0.87 ms reduction in DRAM floor. The T128 saving is only 0.83 ms, since weight reads overlap with activations. First combined adapter trial uses compressed up and vocabulary with FP32 residuals, based on the CPU comparisons.
* T128 sparse activation exchange estimate 0.35 h. Each wave currently sends a full 2048 B tile per producer/consumer pair twice. With 1024 active row assignments across ~119 slices, a mean of just 8.6 rows per tile is needed. Send nonzero-gate spans within each 16-row face, clearing the destination when full down products would consume stale rows. Probe input only, gated activations only, or both. With no activation transfers the measured BF16 gain limit is ~8.8 ms for 23 layers, or ~38 ms if weight reads also become negligible. Target half the BF16 opportunity.

* Four-way router estimate 0.25 h. B1 72b9be2ee74 norm 5069 cycles, activation exchange 25022, gate projection and score transfer 8549, expert selection 11114, two projections through activation exchange 88963, remaining down 8331 and TP plus output 9728. The gate sends 16 KiB total to one worker, which examines 128 scores. Each gate worker can keep its best six locally and send 96 B. Merge four 6-element lists, maintaining strictly increasing index within any ties. If selection and communication shrink by 5000 cycles, the step gains ~85 µs across 23 layers. Verify raw route IDs, weights and all rank outputs including tied scores.

* Agent suffixes estimate 0.5 h. A 97–127-token suffix uses four T32 traces, each with a separate set of expert reads. On the golden fixture there are 4 × (64.54 + 2) slices per layer vs ~119 with a grouped page. The difference in BF16 weight floors alone is ~34 ms across layers. Probe one partially occupied page at an aligned position. Select the actual last tile before projecting logits and exclude padding from routing, attention KV, SSD carry and convolution history. Compare all vocabulary logits before and after continuing with decode, including session restores. Keep this off until all components agree.

* 4a44cfa2e4e short SWE-bench Pro, fixed two tasks, harness 5b9ae84c0ce. Both audited passes, Wilson 95% 34.24–100%. OpenLibrary 59/59, Vuls 60/60 tests, no fetched fixes. 271.695 s wall with 20174 generated tokens over 71 thinking replies, 161.59 tokens/s/user during decode and 74.25 total tokens/s over wall time. Mean first token 697.05 ms. Reused 1480192 of 1554849 input tokens, no preemptions, 0/20174 sampled on host. EngineCore forced kill during server shutdown triggered board recovery. New launcher allows 60 s graceful shutdown.
* Expert overlap estimate 0.3 h. Use separate L1 activation windows and prepare the following input while computing down, issue the FP32 read during up and remove two barriers. At 84 and ~65 HiFi4 K tiles with 64 cycles/tile and 27 waves, raw up and down work takes ~0.19 ms per layer. Recovering one quarter of this through overlap would save ~1.1 ms for 128 tokens. Check exact order vs the 32-row program.

* Ring exchange estimate 0.25 h. After replicating a tile within each row, move up to ten consecutive tiles per hop through each column, avoiding crossing traffic. The 9-hop receive floor at 1350 MHz, 32 B/cycle and 20480 B per hop is 4.27 µs before handshakes, vs 24.62 µs for row unicast and column multicast. Probe an additional 5 µs saving per exchange, worth up to 6.2 ms per 128-row prompt before overlap. The previous overlap estimate was corrected from 256 to 64 HiFi4 cycles per tile before measurement.

* f28423ab0b5 measured 128-token layer 1. Row replication and column multicast reduced 2.476 to 2.291 ms. Splitting DRAM and column traffic across NoCs on a 4:3 pattern reduced that to 1.863, or 1.771 ms with whole-expert placement (vs 2.368). The latter projects to 13.7 ms per 128-token prompt including improved weight throughput. Two-sided BFP8_B on a single read network with whole-expert placement took 1.840 ms. T1024 direct sends vs column multicast 9.306→8.637 ms or 7.797→7.247 for identical rows, ~15.4 ms saving per 1024 tokens. Matched each rank bit-for-bit against smaller chunks. Use column multicasts and the split on T128, column multicasts on T1024, and test the joined setup.
* Additional splits estimate 0.15 h. Take the 4:3 split from T128 to the B16 and T1024 programs. If throughput rose by the same 19% at B16 and T1024 on the part limited by DRAM, from 12.83 ms and ~74 ms of compulsory reads respectively, a further 2–3 ms and 12–15 ms might be recoverable.

* 0e2092eba29 reducing the RMS payload from four to two faces or the 32 individual column-zero values took 2.517/2.485 ms at T128 and 9.618/9.416 ms at T1024 vs 2.476 and 9.306 baseline. Additional packet costs exceeded the traffic savings. Drop both.
* Prompt row transfers estimate 0.25 h. On 4a44cfa2e4e eliminating local movement saved 0.151/0.589 ms per expert layer at 128/1024. Cache the same-worker and packet size registers during row transfers. At T1024 give six separate tiles to the six up transfers then stagger their destinations, eliminating per-tile flushes. If one quarter of the local movement cost can be recovered this saves ~0.87/3.39 ms per prompt.

### Accuracy requirements for speed changes

Use the original BF16 weights and FP32 residuals on e4345295df4 as the best-precision control. Freeze the following bounds in reference/bounds.py before evaluating compressed-weight replays. This estimates 0.15 h for each replay with the short, agent and long fixtures and an additional 0.5 h for the maximum. Round control KL ceilings up modestly, keep top-1 within one percentage point of controls and require every restored vocabulary row to match its cold run. Long positions must stay within two points of short top-1. These tests supplement per-layer and served checks.

| Fixture | Minimum top-1 | Maximum mean KL | Maximum p95 KL |
|---|---:|---:|---:|
| Short | 96% | .010 | .020 |
| Agent | 97.5% | .016 | .020 |
| 32768 | 97.5% | .004 | .002 |
| 1048576 | 96% | .016 | .020 |

An additional per-bucket p95 ceiling of .085 applies, based on the worst control bucket .082106, including predictions within the assistant role marker. See reference/README.md for CPU rounding controls.

* Replays against the criteria in 3ffd0e81b56. e4345295df4 passed short, agent and 32768. 72748bd7944 failed agent mean .018333 and worst bucket p95 .136974 with BF16 residuals. b9dbda30537 compressed expert up matrices and head with FP32 residuals. Short mean/p95 .004140/.009670, 124/128. Agent .015783/.021603, 472/479, worst bucket p95 .167860. Long .004337/.001198, 355/358. Restores were exact. Drop up compression because of agent p95 and long mean KL. Use original BF16 experts and FP32 residuals by default. Test the head alone in the same way. CPU rounding of the residual or input RMS on its own also reproduced elevated errors at assistant role markers, see the reference notes.
* 49076b6eb01 sparse input / activation / both, exact T128 E1/E8 at 2.239/2.151, 2.233/2.189, 2.165/2.066 ms. Maximum observed gain with both ~4.8 ms across 23 layers on one read network. Keep the faster two-network dense default at 1.771 ms E1.
* a21ea23df9e B1 router E1/22/51. Cycles for gate plus selection 19902/19565/20240→16670/16279/16836, total layer excluding TP 116.26/116.16/116.76→113.58/113.90/114.07 µs. Matched routes, weights and outputs including all-equal ties. Enable on B1 for ~58.5 µs expected over 23 layers vs 85 predicted.
* 48fb555de5c prompt attention valid-row test passed 18 cases. Full KV including untouched positions and active output match T32 for all ranks. Cases cover starts through 32768, row-count boundaries and disabled metadata.

* 48fb555de5c joined partial prompt. All 24 batch-one suffix cases at positions 0 and 128 (session restore) gave zero maximum error over all logits at the final prompt token and three following decode steps. At the observed crossover of 33 rows, cold 56.07→48.27 ms and restored 58.88→48.94. At 127 rows cold 137.96→73.03 and restored 137.89→73.53. Enable from 33 through 127 for page-aligned suffixes. CASCADE_TAIL_MIN=128 selects the separate T32 calls for control comparisons.
* B1 gather retirement estimate 0.2 h. CB50 keeps one normalized column throughout the program and B1 expert CB6 keeps both up outputs at different offsets from the final down result. Drop the post-read grid rendezvous on these immutable tiles. At 0.8–1.5 µs per barrier, an upper estimate of 60–114 µs per step. Keep the local read completion and every barrier protecting aliased or recycled storage.

* CPU check of merging shared experts into the remaining whole-expert waves, 0.05 h estimated. A row can only receive shared contributions when every routed contribution is complete. Filling complete 32-token cohorts reduced 28.391 to 27.565 waves at 118.522 slices on average. At 16 rows minimum, waves fell to 26.739 but slices rose to 120.348. The complete groups can save ~0.6 ms across the stack before counting the additional scheduling pass.
* Mixed network relay estimate 0.25 h. The 4:3 read pattern helped T128 expert projection by 428 µs but cannot forward using the local NoC direction along a ring since it changes with worker. Keep whole columns or rows on one network, either 6:4 or 5:5. At 133 slices the DRAM floor is 1.34 ms vs E1 1.77 ms, so recovering one fifth of the gap saves ~2 ms for T128.

* b603d6351a9 overlapping expert transfers. E1/8 T128 unicast 2.129/2.050 ms, split unicast 1.887/1.807 ms, column multicast 2.101/1.970, split column multicast 1.746/1.625. Outputs exact. Best E1 gain vs corresponding dense 1.771 was 25 µs per layer, or 0.57 ms across 23. Check L1 space before adoption.
* Decode attribution estimate 0.2 h. Capture writer clocks at each boundary on every active worker per layer of the instrumented trace. Use differences of last-worker times per chip, then average the four chips and sum each family. Compare logits to the uninstrumented calls which supply the end-to-end numbers. The intervals show when work completes, including stalls. Weight reads overlap those intervals.

* fbe70b8f78e 84 workers at 2048 B on NoC0/1. Direct writes 24.12/35.04 µs, row unicast then column multicast 24.14/24.33, adjacent column ring 9.89/10.54, reverse 27.36/27.82, adjacent row ring 10.15/10.70. In T128 E1/E8 with a single read network, 2.034/1.879 ms or 2.023/1.863 with overlap. Every bit matched the smaller programs. Single-network relay loses to dual-network multicast at E1 (1.771). Probe whole-column splits before choosing.
* b796f1e7f6a batched expert split. B16 E1 1063→905 µs and E22 828→709 µs, five valid rows 595→512 and 512→441, all zero 274→247 and 277→248, full T32 1476→1228 and 1227→1027. Exact on all ranks before and after repeated traces. Enable the 4:3 split on batched experts. The observed 14–15% B16 improvement implies ~3 ms over 23 layers.
* First archive hits exposed a Shape slice error in weight_cache.py:115 on b796f1e7f6a. The cached tensor type and shape check raised TypeError before inference. No score or timing from affected loads. Convert to a Python tuple before checking dimensions. Repeat the long prompt layer studies, joined context and server trials after the fix.

* c57a960995b validates tuple(host.shape)[-2:] after converting the shape. The prior failure also affected 708883668e9 and 76ac20c4e90 (server startup and logit replay). Resubmitted from the fixed revision, canceling two still-queued layer probes bound to older revisions. The first archive hit succeeded, followed by cold writes for the remaining expert layers.
* Served prompt floor replay estimate 0.15 h. For the same five measured seeds, capture expert unions and executed slices per layer on all ranks, compare logits to uninstrumented calls, and compute the TTFT floor from unique weight bytes and the decode floor. Keep the separate BF16-equivalent tier convention unchanged.

* Down-projection compression estimate 0.3 h. Before combining these measurements, recheck the BF16 emulation of block-float weights in test_precision.py without a snapshot path. The new archive cache must never substitute original weights for this control. Test the new mixed networks and 32K cached adapter replay. E1 previously saved 14.38 µs on the down matrix alone, up to 0.33 ms across layers, and the associated T128 DRAM floor reduction is ~6.4 ms at 119 slices. With compressed head, the 32768 decode floor would be ~2.875 ms and the target step at most 5.75 ms. Retain only if the accuracy and served checks hold.

### Physical prefix at c57a960995b

All original weights, FP32 residuals, grouped 1024, dual Mamba input, row relay and split expert reads. TT trace allocation tracking enabled. First archive creation including load 96.19 s. Recorded 1343–1350 MHz while active. Use the 1350 MHz peak for the FPU floor. All observed logits matched their respective unmarked traces exactly.

| Prompt | Seconds including logits | FPU floor ms | FPU utilization |
|---|---:|---:|---:|
| 128 | .056837 | 1.304 | 2.29% |
| 4096 | 1.176837 | 41.90 | 3.56% |
| 32768 | 10.353671 | 410.87 | 3.97% |

| Batch | Previous tokens | ms per decode | DRAM floor ms | Utilization |
|---:|---:|---:|---:|---:|
| 1 | 4096 | 5.4762 | 3.2986 | 60.23% |
| 16 | 4096 | 22.6850 | 15.6390 | 68.94% |
| 1 | 32768 | 5.8225 | 3.4706 | 59.61% |
| 16 | 32768 | 25.7124 | 17.7263 | 68.94% |

Versus eb063953bdc, T128 programs 68.95→48.84 ms (20.11 ms saved), of which expert programs 54.23→36.57 ms. The remaining difference to end-to-end timing includes host logit readout. At 32768 B1 improves 0.169 ms and B16 11.19 ms. In the instrumented call each stage is timed to its last active worker on each chip. DRAM traffic is charged once to the stage consuming each tensor. A negative difference shows overlapping weight reads started earlier. The unmarked end-to-end numbers above determine utilization.

#### Prefill 128 starting at 0

| Program family | Measured µs | FPU floor µs | Gap µs |
|---|---:|---:|---:|
| MAMBA.input | 1914.02 | 269.78 | 1644.24 |
| MAMBA.mixer | 2866.49 | 13.96 | 2852.54 |
| MAMBA.output | 2868.97 | 106.58 | 2762.39 |
| ATTENTION.input | 420.36 | 34.75 | 385.61 |
| ATTENTION.mixer | 452.11 | 1.65 | 450.46 |
| ATTENTION.output | 743.94 | 27.80 | 716.13 |
| MOE.expert | 36565.61 | 812.66 | 35752.95 |
| MOE.reduce | 2601.25 | 0.00 | 2601.25 |
| vocabulary | 404.56 | 37.07 | 367.48 |
| Total | 48837.31 | 1304.26 | 47533.06 |

Mean marker interval 0.907 µs.
Weight and prior-state floor 26.757 ms, 28.702 ms with repeated slice reads.
Expert workers spent 2459.3 µs on normalization and routing, 1995.6 µs on scheduling, 2293.0 µs on the first wave, 29495.7 µs on remaining waves and 38.4 µs on output.

#### Writer stages at B1 after 32768

| Stage | Time µs | DRAM charged µs | Difference µs |
|---|---:|---:|---:|
| MAMBA norm and gather | 854.88 | 0.25 | 854.63 |
| MAMBA input | 132.63 | 625.97 | -493.34 |
| MAMBA mixer | 400.96 | 25.30 | 375.66 |
| MAMBA output | 41.36 | 247.30 | -205.94 |
| MAMBA TP and residual | 145.99 | 0.00 | 145.99 |
| ATTENTION norm and gather | 205.86 | 0.06 | 205.80 |
| ATTENTION input | 151.89 | 80.64 | 71.25 |
| ATTENTION mixer | 588.81 | 196.61 | 392.20 |
| ATTENTION output | 11.07 | 64.51 | -53.44 |
| ATTENTION TP and residual | 38.54 | 0.00 | 38.54 |
| MOE norm and gather | 549.77 | 0.24 | 549.53 |
| MOE selection | 284.45 | 30.93 | 253.52 |
| MOE expert projections | 1723.74 | 1854.72 | -130.98 |
| MOE TP and residual | 139.61 | 0.00 | 139.61 |
| head norm and gather | 17.62 | 0.01 | 17.61 |
| Vocabulary projection | 346.82 | 344.06 | 2.75 |
| Total | 5634.01 | 3470.61 | 2163.40 |

TP and residual include 17.98 µs to publish, 171.16 µs waiting, 63.02 µs to read contributions and 71.98 µs to add and store.

#### Decode B1 after 32768

| Program family | Measured µs | DRAM floor µs | Gap µs |
|---|---:|---:|---:|
| MAMBA.decode | 1622.91 | 898.82 | 724.10 |
| ATTENTION.decode | 1010.02 | 341.82 | 668.20 |
| MOE.decode | 2732.40 | 1885.90 | 846.50 |
| vocabulary | 365.64 | 344.07 | 21.57 |
| Total | 5730.98 | 3470.61 | 2260.37 |

Mean marker interval 0.900 µs.

#### Writer stages at B16 after 32768

| Stage | Time µs | DRAM charged µs | Difference µs |
|---|---:|---:|---:|
| MAMBA norm and gather | 1597.71 | 0.41 | 1597.30 |
| MAMBA input | 137.58 | 625.97 | -488.39 |
| MAMBA mixer | 1411.34 | 384.79 | 1026.55 |
| MAMBA output | 41.34 | 247.30 | -205.96 |
| MAMBA TP and residual | 386.41 | 0.00 | 386.41 |
| ATTENTION norm and gather | 321.50 | 0.06 | 321.43 |
| ATTENTION input | 112.43 | 80.64 | 31.79 |
| ATTENTION mixer | 4499.28 | 3145.73 | 1353.55 |
| ATTENTION output | 11.08 | 64.51 | -53.43 |
| ATTENTION TP and residual | 121.86 | 0.00 | 121.86 |
| MOE norm and gather | 532.35 | 0.24 | 532.11 |
| MOE selection | 878.02 | 30.93 | 847.09 |
| MOE expert projections | 14578.52 | 12801.60 | 1776.92 |
| MOE TP and residual | 400.07 | 0.00 | 400.07 |
| head norm and gather | 38.06 | 0.01 | 38.05 |
| Vocabulary projection | 335.23 | 344.06 | -8.84 |
| Total | 25402.77 | 17726.26 | 7676.51 |

TP and residual include 22.72 µs to publish, 679.19 µs waiting, 136.91 µs to read contributions and 69.51 µs to add and store.

#### Decode B16 after 32768

| Program family | Measured µs | DRAM floor µs | Gap µs |
|---|---:|---:|---:|
| MAMBA.decode | 3620.93 | 1258.46 | 2362.46 |
| ATTENTION.decode | 5094.11 | 3290.94 | 1803.16 |
| MOE.decode | 16424.23 | 12832.78 | 3591.45 |
| vocabulary | 374.54 | 344.07 | 30.47 |
| Total | 25513.81 | 17726.26 | 7787.55 |

Mean marker interval 0.914 µs.

* B16 decode transfer estimate 0.2 h. Normalization through column delivery costs 1.59 ms in the 23 Mamba layers and 0.32 ms in the six attention layers. The NoC1 84-column probe took 32.81 µs pulling 1024 B, but only 10.54 µs sending complete tiles via the ring. Saving half the difference on 29 layers would be 0.32 ms, before the extra GQA projection exchange. Keep only exact rank outputs.

* c57a960995b additional T128 network study. E1/E8 ms using the 4:3 multicast mix 1.760/1.667, alternating whole columns 6:4 2.035/1.961 or 5:5 2.231/2.116. Vertical ring 1.757/1.636 or 1.896/1.765, horizontal 1.740/1.606 or 1.740/1.647. A horizontal 6:4 ring promises ~0.94 ms. Stateful local moves with original 4:3 mix 1.758/1.661. T1024 mixed network E1 6.231 ms vs 8.637 on one read network. With local moves alone 6.230 ms, with moves and staggered tiles 5.883 ms. Identical-row stress 5.236/5.294/4.994 ms. Enable mixed networks with staggered staging at T1024, estimated joined saving 63.3 ms per chunk, well beyond the ~15 ms predicted. Per-rank checks exact. The final B1 standalone control stopped at the vocabulary layer because profile_layer incorrectly passed 32-row metadata to a head expecting 128 rows when metadata is present. Correct the caller and rerun the comparison.
* c57a960995b compressed head only. Full cache hit 9.84 s. Short 125/128 mean/p95 .009097/.017883, agent 470/479 .015265/.018327, long 352/358 .002409/.000966. Cold equals cached. Agent 511–638 p95 .097893 exceeds .085, reject. Its top errors involve common token IDs and control delimiters. Retain one 64-worker wave of 32-token output tiles at the beginning of each shard at original precision, covering 2048 tokens per rank. Compared to full head compression, the extra 64 × 84 × 960 bytes on a chip cost at least 10.08 µs. Compared to original weights, the 15 remaining waves in BFP8_B could save ~151 µs. Estimate 0.45 h. A CPU splice of full and quantized logits gives short 124/128, agent 471/479, long 353/358 with worst p95 .082110. Require exact hardware replay vs those spliced logits.

* Parallel T1024 plan estimate 0.3 h. Of the 5.883 ms for E1 at c57a960995b, 475313 cycles (352 µs) are in a single-worker histogram, prefix sum, permutation and plan broadcast. Across 23 layers that is 8.10 ms per 1024. Produce ordered lists from 16 histograms and one dense shared list, then have each worker emit 384 disjoint gate entries. Target 4 ms across layers if half the latency is recovered. Require equal outputs for all ranks, real rows mixed with perturbations, and the maximally skewed identical-row case.

* 81e775dbd9e original/up/down/both expert compression times per E1 without TP in µs. B1 119.697/105.554/104.604/90.156, B16 973.988/799.111/763.189/580.940, T128 1770.275/1554.276/1505.906/1399.519. Each rank exactly matched CPU rounding. Down plus compressed head gave 122/128 (.006131/.019333), 474/479 (.014149/.016521), 354/358 (.002290/.001170) for short, agent, long top-1 (mean/p95 KL). Restores exact. Reject on short top-1 95.31% and agent 767–894 p95 .207346. Keep original experts.
* c57a960995b server diagnostic with device prefill, original weights and FP32 residuals. Default thinking and tool passed. 184.373 tokens/s, TTFT 56.034832 ms. Tier COMPLETE but explicit latency gate missed. Five requests, 0/635 host decode, zero preemption. Prompt adapter 48.676 ms, HTTP 2.587 ms, queue .035 ms, engine 1.501 ms, scheduling remainder 3.236 ms. Cold vs warm 4225 at 1238.07 vs 30.05 ms with exact outputs. Follow up on queue depth.
* b603d6351a9 T128 overlap with split reads plus column multicast E1/8 1.746/1.625 ms vs 1.760/1.667 control. fbe70b8f78e vertical relay without split 2.023/1.863 with overlap. Savings alone marginal given 90 additional activation tiles.
* Four-way prompt routing estimate 0.45 h. Current 151346 cycles per 128 rows for E8 (~112 µs per layer or 2.58 ms total, ~20.6 ms per 1024). Four independent RMS groups in parallel, distribute inverse scales once to 84 workers, route all four blocks across 16 gate workers. At 4.0 µs per normalized input over the NoC, ~6 µs per gate multiply and ~20 µs for 4-row normalization, target 55–70 µs after barriers and selection. Recheck exact TP partials, routes, and per-layer timing.

* c57a960995b 16-user mixed load. Existing users at least 45.40 tokens/s for simultaneous starts, 32768 arrival TTFT 31.892 s (21.687 until a free slot). Staggered at least 30.19 tokens/s overall and 9.55 tokens/s while interleaved, arrival 23.978 s (10.894 until a free slot). No preemptions, 0/1158 and 0/1031 host steps, 0/3280 entire diagnostic. Try 3 decode steps per prompt chunk in place of 4, estimated 0.66 s saved at ~7.49 tokens/s worst overlap. Limit queued chunks to two to avoid uncontrolled delay when another request arrives.
* 153e00cdcb4 early gather retirement E1, M0, A5 and head in µs. 122.545→120.240, 72.815→72.554, 89.530→89.613 and 386.355→386.413. Expected combined gain 58.5 µs. Focus on B1 experts.
* B16 final expert wave estimate 0.3 h. The six-slice schedule rounds the expert count up to a multiple of six and reads a valid expert with gate zero for padding. At an expected excess of 2.5 slices, up to 2.5 × 1260 × 4096 × 23 bytes or 0.58 ms of DRAM floor can be avoided. Also probe 6:4 horizontal relays over half tiles in B16 and full tiles in T32. Single-network ring cost ~10 µs vs 32.81 µs for pulls, direct sends already faster than pulls. Recovering 2 µs per wave over ~10 waves per layer would save 0.46 ms before overlap.

* 3b38f6eebf7 mixed vocabulary replay, 100.02 s job elapsed. Short 124/128, mean/p95 .009184/.017259. Agent 471/479, .015119/.019562. Long 353/358, .002313/.000826. All 252182528 logit values, including cache restores at 384 and 32640, matched splices of two independent uniform-precision runs. Top-1 unchanged on all three fixtures, worst bucket p95 .082110 within .085. All 1919 teacher-forced decode steps requested logits on host. Select mixed head for joined validation with full BF16 experts, FP32 residual and B1 expert early gather retirement. Revert to original head with CASCADE_BFP8_HEAD=0 if a longer check fails. Expect ~0.21 ms B1 saving together vs c57a960995b. Estimate 0.3 h including the joined replay.

* T1024 down projection reuse estimate 0.35 h. A 320-slice E1 with ~128 routed experts plus two shared weights rereads the down matrix 190 times. (320−130) × 15 × 84 × 2048 B = 490 MB or 958 µs at peak per layer. However the first wave spends 57591 cycles (42.7 µs vs 30.2 µs DRAM) gathering prefixes, doing the down projections and restoring rows. Expect overlap and selection effects to limit savings. Keep each 15-tile column until the last chunk for an expert, and prepare the next prefix during the current multiply where consecutive tiles are guaranteed disjoint. Target 10% of the down phase, ~5.2 ms across 23 layers. Require exact rank data for real and single-token-repeat batches.
* 0eaf2b46165 combined prefill passed 1024 vs eight 128 blocks and exact state restore at 896, FP32 residuals ~213.6 vs 389.4 ms. All 24 partially filled pages with three-token decode continuations passed. At n=33 after prefix, T32 50.97 ms, T128 38.08 ms. At n=128, 116.07 vs 52.83 ms. BF16 residual control also exact between chunk sizes.

* 23d1a05cac9 B16 normalized columns by vertical relay. M0 155.338→143.872 µs and A5 121.502→100.996 µs. M0 gather 75039→41490 cycles but the next stage waited longer for projection weights (8072→27764). Total expected saving across layers 0.387 ms vs 0.32 predicted. Both gave exact rank outputs vs pulls.
* 5a4e2207126 T1024 parallel schedule. E1 schedule 475313→71864 cycles, total 5.883→5.578 ms, projected 7.02 ms per 1024 vs target 4. Identical-row 4.994→4.696 ms. With horizontal relay and 6:4 read split also enabled 5.324 and 4.443 ms respectively, exact rank partials. Use this network for large expert prompts along with the 16-worker scheduler for 1024.
* cd2f06728d0 four-way router including the explicit CB57 FP32 unpack. E1/E8 at T128 1.706/1.612 ms on 4:3 multicast and 1.693/1.560 on horizontal 6:4 relays. Prologue on relays 60.1/63.1 µs, about 49 µs saved per layer vs target 42–57 µs. All choices matched BF16-rounded CPU scores, every rank matched four reference unions. T1024 E1 prologue 1034122→513386 cycles, total 5.578→5.179 ms (identical-row stress 4.696→4.283), on 4:3 multicast. Both exact vs eight T128 calls. Enable four-way and retain the faster network.
* e6961297de4 six real and eleven synthetic attention cases exact vs 40647b3448e, including last position. B1 at 128/4096/32768/131072/1048576 in µs 92.994/118.648/175.046/311.493/1380.562→83.777/109.537/161.595/290.349/1448.533. B16 138.014/260.984/857.065/2805.262/21125.736→128.138/245.136/853.364/2808.004/21489.768. Keep investigating the long-context regression.
* 0c7490ce795 E1/22 µs. Cutting the last group to its active size gave B16 904.8/706.9→873.3/669.0, T32 1228.1/1031.6→1205.6/1024.4, 5 valid rows 511.3/441.9→502.1/401.9 and all zero 250.9/250.2→207.6/206.1. Direct sends with 6:4 row split at B16 863.8/656.5, five rows 492.8/393.5, zero 191.3/189.4. The 6:4 relays took 871.7/663.0, 498.5/397.9 and 194.8/192.7. T32 preferred 4:3. All exact on every chip before and after timing. Enable direct sends, trimmed final groups and B16 row split for projected 1.05 ms gain per B16 step. Drop the additional relays.

### Integrated validation at d6654d01b53

Measure joined timing, then compare every raw logit of both cached and cold responses with 3b38f6eebf7. Use the prompt sampling mask on the serving adapter to elide intermediate vocabulary work. Repeat all individual layer and batch checks. Estimate 0.3 h for the integrated jobs, then ~0.5 h live validation. This commit freezes a candidate for service trials with four-way gate, parallel buckets, mixed vocabulary, B16 trimmed union and relays. No changes to the plugin or platform. Further optimizations below apply to later versions only.

* 32c3951a36c T1024 retaining down weights. E1/8 in ms 5.312/5.406→4.739/4.986, with overlapping gathers 4.555/4.777. Repeated rows 4.435/4.436→4.262/4.257→3.979/3.998. All rank data identical vs 128-row groups. Expected ~15.9 ms per 1024 at the full-model level vs 5.2 predicted. Enable both after d6654d01b53. Verify again with four-way routing and the full KV pool.

* Whole prefill attribution estimate 0.3 h development and 1.0 h device at 1M, including controls. Existing growing sweep reads vocabulary logits for every 1024 rows and attributes the last chunk. At ~8 ms per head plus host delivery, that adds ~0.25 s per 32768. Add an independent cold sweep with the normal headless interiors, only one readout and progress boundaries every 16384 tokens. Time all programs on a separate pass and compare every 1024th vocabulary row to the original sweep exactly, summing only the final head. Keep the original per-chunk evidence.

### Measured program times at d6654d01b53

The 1×4 mesh used FP32 residuals, original BF16 experts and a mixed vocabulary projection averaging 1148 bytes per tile. Timings on the physical reference prefix include no host sampling. The separate marked runs agree exactly with their unmarked outputs. Trace allocation tracking enabled. Three independent one-step samples per batch and decode context after restoring the exact state. Prompt throughput below includes a logit read at each 1024 boundary. FPU floor at 1350 MHz and 64 cycles per HiFi4 matrix tile on 110 cores per chip.

| Batch | Context | DRAM floor ms | Measured ms | Utilization |
|---:|---:|---:|---:|---:|
| 1 | 4096 | 3.1474 | 5.2222 | 60.27% |
| 16 | 4096 | 15.4878 | 22.0157 | 70.35% |
| 1 | 32768 | 3.3194 | 5.5389 | 59.93% |
| 16 | 32768 | 17.5751 | 24.9168 | 70.53% |

| Prompt | Elapsed s | FPU floor s | Utilization |
|---:|---:|---:|---:|
| 128 | .050822 | .001304 | 2.57% |
| 4096 | .806101 | .041900 | 5.20% |
| 32768 | 7.005061 | .410865 | 5.87% |

B1 at 32768 improved by 0.284 ms vs c57a960995b, a little above the 0.21 ms estimate for vocabulary and expert gathers alone. B16 improved 0.796 ms. Measured B16 expert time including communication at 32768 fell by just 0.045 ms, much less than projected from E1/22 alone. Check whether traffic to and from helpers or smaller unions limit the gain. At 128 the marker estimate fell from 48.84 to 45.12 ms. At 32768 prompt time fell by 3.349 s.

#### Prefill 128 starting at 0

| Program family | Measured µs | FPU floor µs | Gap µs |
|---|---:|---:|---:|
| MAMBA.input | 1909.03 | 269.78 | 1639.26 |
| MAMBA.mixer | 2089.98 | 13.96 | 2076.03 |
| MAMBA.output | 2356.77 | 106.58 | 2250.19 |
| ATTENTION.input | 419.05 | 34.75 | 384.29 |
| ATTENTION.mixer | 479.11 | 1.65 | 477.46 |
| ATTENTION.output | 612.50 | 27.80 | 584.69 |
| MOE.expert | 34986.45 | 812.66 | 34173.78 |
| MOE.reduce | 2017.29 | 0.00 | 2017.29 |
| vocabulary | 250.09 | 37.07 | 213.02 |
| Total | 45120.26 | 1304.26 | 43816.00 |

Mean marker interval 0.904 µs.
Weight and prior-state floor 26.605 ms, 28.551 ms with repeated slice reads.
Expert workers spent 1424.3 µs on normalization and routing, 1998.9 µs on scheduling, 2232.9 µs on the first wave, 29107.1 µs on remaining waves and 38.4 µs on output.

#### Prefill 1024 starting at 3072

| Program family | Measured µs | FPU floor µs | Gap µs |
|---|---:|---:|---:|
| MAMBA.input | 12874.21 | 2158.22 | 10715.99 |
| MAMBA.mixer | 15063.73 | 111.65 | 14952.07 |
| MAMBA.output | 17382.13 | 852.63 | 16529.50 |
| ATTENTION.input | 3152.81 | 278.03 | 2874.78 |
| ATTENTION.mixer | 13144.06 | 595.78 | 12548.28 |
| ATTENTION.output | 4501.78 | 222.43 | 4279.36 |
| MOE.expert | 113754.60 | 6501.30 | 107253.29 |
| MOE.reduce | 13694.28 | 0.00 | 13694.28 |
| vocabulary | 250.26 | 37.07 | 213.19 |
| Total | 193817.86 | 10757.12 | 183060.74 |

Mean marker interval 0.906 µs.
Weight and prior-state floor 29.974 ms, 75.506 ms with repeated slice reads.
Expert workers spent 8920.1 µs on normalization and routing, 1203.4 µs on scheduling, 2183.9 µs on the first wave, 100886.0 µs on remaining waves and 259.1 µs on output.

#### Writer stages at B1 after 4096

| Stage | Time µs | DRAM charged µs | Difference µs |
|---|---:|---:|---:|
| MAMBA norm and gather | 855.74 | 0.25 | 855.49 |
| MAMBA input | 132.50 | 625.97 | -493.47 |
| MAMBA mixer | 399.79 | 25.30 | 374.49 |
| MAMBA output | 41.37 | 247.30 | -205.93 |
| MAMBA TP and residual | 146.69 | 0.00 | 146.69 |
| ATTENTION norm and gather | 139.39 | 0.06 | 139.33 |
| ATTENTION input | 106.15 | 80.64 | 25.51 |
| ATTENTION mixer | 309.10 | 24.58 | 284.53 |
| ATTENTION output | 10.85 | 64.51 | -53.66 |
| ATTENTION TP and residual | 38.70 | 0.00 | 38.70 |
| MOE norm and gather | 517.35 | 0.24 | 517.11 |
| MOE selection | 279.17 | 30.93 | 248.23 |
| MOE expert projections | 1724.74 | 1854.72 | -129.98 |
| MOE TP and residual | 139.81 | 0.00 | 139.81 |
| head norm and gather | 17.22 | 0.01 | 17.21 |
| Vocabulary projection | 194.94 | 192.86 | 2.08 |
| Total | 5053.52 | 3147.38 | 1906.14 |

TP and residual include 17.82 µs to publish, 172.28 µs waiting, 62.77 µs to read contributions and 72.33 µs to add and store.

#### Decode B1 after 4096

| Program family | Measured µs | DRAM floor µs | Gap µs |
|---|---:|---:|---:|
| MAMBA.decode | 1622.89 | 898.82 | 724.08 |
| ATTENTION.decode | 615.22 | 169.79 | 445.43 |
| MOE.decode | 2695.67 | 1885.90 | 809.77 |
| vocabulary | 213.31 | 192.87 | 20.44 |
| Total | 5147.10 | 3147.38 | 1999.72 |

Mean marker interval 0.901 µs.

#### Writer stages at B16 after 4096

| Stage | Time µs | DRAM charged µs | Difference µs |
|---|---:|---:|---:|
| MAMBA norm and gather | 1011.21 | 0.41 | 1010.80 |
| MAMBA input | 337.74 | 625.97 | -288.23 |
| MAMBA mixer | 1436.70 | 384.79 | 1051.91 |
| MAMBA output | 41.26 | 247.30 | -206.03 |
| MAMBA TP and residual | 357.39 | 0.00 | 357.39 |
| ATTENTION norm and gather | 181.80 | 0.06 | 181.74 |
| ATTENTION input | 137.56 | 80.64 | 56.92 |
| ATTENTION mixer | 847.30 | 393.22 | 454.08 |
| ATTENTION output | 11.17 | 64.51 | -53.34 |
| ATTENTION TP and residual | 91.73 | 0.00 | 91.73 |
| MOE norm and gather | 895.61 | 0.24 | 895.37 |
| MOE selection | 890.40 | 30.93 | 859.46 |
| MOE expert projections | 14816.78 | 13466.88 | 1349.90 |
| MOE TP and residual | 533.57 | 0.00 | 533.57 |
| head norm and gather | 44.51 | 0.01 | 44.50 |
| Vocabulary projection | 174.16 | 192.86 | -18.71 |
| Total | 21808.90 | 15487.83 | 6321.07 |

TP and residual include 22.91 µs to publish, 750.01 µs waiting, 136.14 µs to read contributions and 73.64 µs to add and store.

#### Decode B16 after 4096

| Program family | Measured µs | DRAM floor µs | Gap µs |
|---|---:|---:|---:|
| MAMBA.decode | 3231.36 | 1258.46 | 1972.89 |
| ATTENTION.decode | 1297.93 | 538.43 | 759.50 |
| MOE.decode | 17170.31 | 13498.06 | 3672.25 |
| vocabulary | 219.95 | 192.87 | 27.08 |
| Total | 21919.55 | 15487.83 | 6431.72 |

Mean marker interval 0.901 µs.

#### Prefill 1024 starting at 31744

| Program family | Measured µs | FPU floor µs | Gap µs |
|---|---:|---:|---:|
| MAMBA.input | 12857.84 | 2158.22 | 10699.62 |
| MAMBA.mixer | 15060.28 | 111.65 | 14948.63 |
| MAMBA.output | 17390.70 | 852.63 | 16538.07 |
| ATTENTION.input | 3153.55 | 278.03 | 2875.51 |
| ATTENTION.mixer | 49471.41 | 5340.85 | 44130.56 |
| ATTENTION.output | 4528.97 | 222.43 | 4306.55 |
| MOE.expert | 113479.12 | 6501.30 | 106977.82 |
| MOE.reduce | 13682.28 | 0.00 | 13682.28 |
| vocabulary | 248.50 | 37.07 | 211.43 |
| Total | 229872.65 | 15502.19 | 214370.46 |

Mean marker interval 0.906 µs.
Weight and prior-state floor 29.803 ms, 75.496 ms with repeated slice reads.
Expert workers spent 8905.7 µs on normalization and routing, 1203.4 µs on scheduling, 2182.1 µs on the first wave, 100667.7 µs on remaining waves and 258.8 µs on output.

#### Writer stages at B1 after 32768

| Stage | Time µs | DRAM charged µs | Difference µs |
|---|---:|---:|---:|
| MAMBA norm and gather | 854.69 | 0.25 | 854.44 |
| MAMBA input | 132.46 | 625.97 | -493.51 |
| MAMBA mixer | 399.73 | 25.30 | 374.43 |
| MAMBA output | 41.35 | 247.30 | -205.95 |
| MAMBA TP and residual | 144.76 | 0.00 | 144.76 |
| ATTENTION norm and gather | 208.92 | 0.06 | 208.86 |
| ATTENTION input | 148.86 | 80.64 | 68.22 |
| ATTENTION mixer | 507.19 | 196.61 | 310.59 |
| ATTENTION output | 10.82 | 64.51 | -53.69 |
| ATTENTION TP and residual | 41.01 | 0.00 | 41.01 |
| MOE norm and gather | 515.98 | 0.24 | 515.74 |
| MOE selection | 281.24 | 30.93 | 250.31 |
| MOE expert projections | 1723.40 | 1854.72 | -131.32 |
| MOE TP and residual | 133.51 | 0.00 | 133.51 |
| head norm and gather | 17.31 | 0.01 | 17.30 |
| Vocabulary projection | 193.38 | 192.86 | 0.51 |
| Total | 5354.61 | 3319.41 | 2035.20 |

TP and residual include 17.86 µs to publish, 166.32 µs waiting, 62.73 µs to read contributions and 72.36 µs to add and store.

#### Decode B1 after 32768

| Program family | Measured µs | DRAM floor µs | Gap µs |
|---|---:|---:|---:|
| MAMBA.decode | 1619.65 | 898.82 | 720.84 |
| ATTENTION.decode | 927.88 | 341.82 | 586.06 |
| MOE.decode | 2688.77 | 1885.90 | 802.87 |
| vocabulary | 211.89 | 192.87 | 19.01 |
| Total | 5448.19 | 3319.41 | 2128.78 |

Mean marker interval 0.902 µs.

#### Writer stages at B16 after 32768

| Stage | Time µs | DRAM charged µs | Difference µs |
|---|---:|---:|---:|
| MAMBA norm and gather | 1005.37 | 0.41 | 1004.96 |
| MAMBA input | 341.97 | 625.97 | -284.00 |
| MAMBA mixer | 1430.81 | 384.79 | 1046.02 |
| MAMBA output | 41.29 | 247.30 | -206.01 |
| MAMBA TP and residual | 369.66 | 0.00 | 369.66 |
| ATTENTION norm and gather | 163.49 | 0.06 | 163.43 |
| ATTENTION input | 120.25 | 80.64 | 39.61 |
| ATTENTION mixer | 4388.90 | 3145.73 | 1243.17 |
| ATTENTION output | 11.17 | 64.51 | -53.34 |
| ATTENTION TP and residual | 194.86 | 0.00 | 194.86 |
| MOE norm and gather | 889.84 | 0.24 | 889.60 |
| MOE selection | 852.01 | 30.93 | 821.08 |
| MOE expert projections | 14114.16 | 12801.60 | 1312.56 |
| MOE TP and residual | 489.26 | 0.00 | 489.26 |
| head norm and gather | 41.74 | 0.01 | 41.73 |
| Vocabulary projection | 176.81 | 192.86 | -16.06 |
| Total | 24631.60 | 17575.06 | 7056.54 |

TP and residual include 22.89 µs to publish, 821.67 µs waiting, 135.74 µs to read contributions and 73.48 µs to add and store.

#### Decode B16 after 32768

| Program family | Measured µs | DRAM floor µs | Gap µs |
|---|---:|---:|---:|
| MAMBA.decode | 3236.14 | 1258.46 | 1977.68 |
| ATTENTION.decode | 4908.52 | 3290.94 | 1617.58 |
| MOE.decode | 16379.28 | 12832.78 | 3546.50 |
| vocabulary | 219.85 | 192.87 | 26.97 |
| Total | 24743.79 | 17575.06 | 7168.73 |

Mean marker interval 0.904 µs.

* d6654d01b53 adapter passed --exact-directory against all 252182528 logits at 3b38f6eebf7, including the two cache restores (33024 restored tokens). PromptCascadeForCausalLM, masks skipping all intermediate heads, on every fixture. Host logits requested for all 1919 teacher-forced decode steps. Integrated context and accuracy job 172.03 s including compilation.
* Contiguous shared tiles estimate 0.3 h. T1024 E1 after down reuse, 320 slices, first wave spent 62368 cycles in packing plus initial reads, and 27162 cycles on the down stage. The two shared experts account for 64 complete dense records. Those 64 records allow direct sends of the input tile and a pair of contiguous 4096-byte moves instead of 192 small local reads per record. With 1/5 of waves dense, a 10 µs reduction for each dense wave saves ~2.3 ms over the 23 expert layers. Additionally the same up projection column is consumed in the next wave at least 52 times, a DRAM opportunity of 52 × 1260 × 2048 bytes or 262 µs per layer. Try keeping such columns in the existing 84-tile CB. The full 6.03 ms per prompt benefit may overlap transfers. Estimate 0.35 h. Neither change enters the frozen service candidate.

* d6654d01b53 128/128 under vLLM. TTFT 51.11/50.54/50.80/50.47/49.97 ms, average 50.579 ms, 44.320 adapter and 6.259 outside. 5.1842 ms inter-token, 192.8944 tokens/s both per user and total. Tier COMPLETE (55.59% decode and 55.74% first token) using the card-equivalent ceilings, explicit speed gate met. Zero preemptions and 0/635 host steps. Hardware step floor 3.12357 ms (60.25%) and dense coverage TTFT estimate 34.508 ms. Replaying the observed unions separately.

* d6654d01b53 exact prefix comparisons. Cold 4225 first token 839.65 ms vs warm 26.46, 16 concurrent and 8 seeded reuses matched, host 0/214. Mixed 16 active plus one incoming 32768-token user with 3:1 interleave. Equal start existing users mean/minimum/aggregate 48.347/47.960/749.626 tokens/s, arrival TTFT 27.494 s including 20.571 s waiting for a slot, then 189.017 tokens/s. Staggered existing 36.912/36.079/557.118, arrival TTFT 18.906 s including 10.027 s waiting, then 43.605 tokens/s. During the overlap existing minimum 10.700 tokens/s. Host 0/1156 and 0/1029 with no preemption. Keep 3:1 for margin over 5 tokens/s. B16 full mean period 20.2283 ms, submission .0567 ms, gap .0033 ms and 1015/1017 overlapped. Bounding depth reduced the last outstanding interval from 9.426 to .510 s.
* Intermediate prompts estimate 0.6 h. On the 71-turn short SWE sample at 4a44cfa2e4e, 74657 of 1554849 input tokens were new after prefix reuse. Suffix quartiles 410, 633, 1379. Decomposing into current buckets gives 41×1024, 273×128 and 15×32 or 21.21 s with representative 210/45/21 ms costs. With 512 and 256 available, the respective 1024/512/256/128/32 counts become 41/27/35/95/15. At 116 and 69 ms per new group expect 2.46 s off that prefill time. Keep only groups that save time, with exact outputs including snapshot restores.
* B16 TP routing and gather estimate 0.5 h. Revisit the gap between E1/22 probes and 23 deployed expert layers. At d6654d01b53, step 1→2 at C32768 spans 689 µs over the 23 layers vs 329 at c57a960995b. 6:4 whole rows may contend when all 100 workers pull 84 columns. A 10 µs relay on each layer could recover 0.23–0.36 ms. Selection plus schedule is 852 µs, of which 597 µs follows sigmoid publication. Have a single worker broadcast the assembled 5120-byte gate table instead of sixteen competing grid multicasts. Probe also the four-way selection that saved 3k cycles per E1 at B1, across 16 independent tokens. Aim to cut 0.15–0.25 ms. Compare all 23 layers with TP, including residuals, on full and sparse requests.

* d6654d01b53 passed all 22 API tests, 430.89 s pytest, 431.261 s including phase wrapper. n, max_tokens, stop two each, seed, echo, nonuniform seed, logprobs one each, greedy deterministic three and penalty nine. No failures or waivers. 8888/13947 steps (63.73%) used host sampling in this suite, including penalty and logprob requests. Chat with thinking and tools passed separately. The upstream template provides enable_thinking, so only the suite requests disable it.
* Operating instructions and loader alignment estimate 0.15 h. The vLLM wrapper accepted CASCADE_CHECKPOINT but the weight loader still globbed a revision prefix in the default location. Honor the explicitly selected directory for the model as well and pin the entire revision by default. No change to the snapshot used for measurements. Keep the allocation-specific job runner separate from the model interface.

* B1 activation exchange estimate 0.35 h. Normalization and distribution in E layers cost 516 µs of 2.65 ms, much more than the 64 bytes × 84 sources / 32 bytes per cycle × 23 layers / 1350 MHz = 2.9 µs ideal receive time alone. Avoid repeated NoC state setup on the second 32-byte face, use single-packet reads, and group reads by worker row to amortize address calculations. At 15 cycles saved per packet on 168+240 face reads across 23 layers, about 0.104 ms are recoverable. Also test the immutable CB50 retirement on M and attention where the post-read rendezvous is still present.

* Pipeline estimate 0.4 h. T1024 uses 84 cores each gathering 8192 BF16 rows across 54 waves at E1. For an up projection the hardware executes at least 84 × 64 cycles of HiFi4 math per active core. Hiding 80% of the 4.0 µs compute span by gathering the next wave in the existing six-tile staging area saves 0.17 ms per E layer or 3.9 ms per 1024. Probe separate deferred read completion and overlapping the initial FP32 prefix lookup. Add accumulated timestamps for all waves, since first-wave timing includes filling the reader queues.

* B1 joined comparison estimate 0.15 h. Check all logits from 128 teacher-forced decode positions for each issue pattern, with the same reserve for sampling and the full TP pool. Profile the no-retirement change separately, 29 layers at one 1 µs barrier each for ~0.029 ms potential saving on M and attention. Keep the post-projection rendezvous on re-used memory.

* d6654d01b53 served probe. All ten staggered requests agreed with solo and with an independent generator, 26720 generated IDs including two 10400-token continuations. Reuse after 29952 cached tokens, cold prefill and uninterrupted generation agreed for 192 IDs. Probe took 313.837 s, host 0/37491, complete validation job 1189.172 s through the cold comparisons. All 54711 submitted steps had corresponding completions. The 243 prompt start and end events also paired. Exposed per-step gaps in ms were .0123 chat, .0050 point with warmup, .1408 cache, .0335 mixed, 14.7138 API, .0013 greedy probe.
* T128 schedule estimate 0.45 h. The serial schedule consumes 1.999 ms across 23 layers. CPU simulation on short goldens gives 28.391 waves per layer with one scheduler, 29.478 with two independent contiguous ranges of IDs, 30.870 with four and 33.261 with eight. All read 118.522 slices, preserving the order of contributions to every row. At 10 µs extra transfer cost per wave, predict a net gain near 0.5 ms after parallelizing the assignment over two to four workers, allowing 10–15 µs per layer for extra communication. Eight is unlikely to improve. Keep the original bounded path for overflow and leave the device settings unchanged for the evals.

* Independent quantization estimate 0.75 h. Uniform BFP8 expert projections failed the declared KL or agreement limits. Test whether local sensitivity can predict a safe subset with no access to evaluation prompts, scores or accuracy fixtures during selection. Use one new synthetic technical conversation. Rank each of 46 matrices (23 layers × up/down) by the p95 relative error it induces alone at its residual output. Try the lowest quarter (11 matrices) in a single adapter replay, keeping the gate BF16. Ideal saving 11 × 8 × 1260 × 960 / 512 GB/s = 208 µs at B1, or 3.08 ms on the 118.5-slice T128 profile. Projection probe ratios suggest 0.16 ms and 2.7 ms. Enforce all existing bounds, including cache, served comparisons and independent SWE accuracy before choosing. This probe is separate from the evaluation build.


### Layer and trajectory audit at d6654d01b53

The standalone 128-token test replaces each incoming residual with its CPU golden, retains recurrent and KV history, and includes the TP sum. Checks require PCC above 0.999 and relative L2 below 0.03 for both branch and residual. The worst layer and gain refer to the largest relative branch error. The separate batch replay compares every layer and logit with the corresponding solo row.

| Pass | Family | Layers | Min residual PCC | Max residual rel L2 | Min branch PCC | Max branch rel L2 | Worst branch layer | Worst branch gain |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| prompt | MAMBA | 23 | 0.9999939 | 0.0033536 | 0.9999534 | 0.0096531 | 21 | 1.0000743 |
| prompt | MOE | 23 | 0.9999568 | 0.0093734 | 0.9997141 | 0.0239900 | 22 | 0.9995975 |
| prompt | ATTENTION | 6 | 0.9999567 | 0.0095004 | 0.9998167 | 0.0191723 | 19 | 1.0000632 |
| decode | MAMBA | 23 | 0.9999946 | 0.0033228 | 0.9999614 | 0.0088748 | 28 | 1.0005597 |
| decode | MOE | 23 | 0.9999568 | 0.0093734 | 0.9997141 | 0.0239900 | 22 | 0.9995975 |
| decode | ATTENTION | 6 | 0.9999567 | 0.0095003 | 0.9998168 | 0.0191723 | 19 | 1.0000629 |

On the vLLM adapter the scoring mask excludes tool outputs. Positions refer to the logit predicting the next token. All three overall and bucket checks passed. Short 124/128, agent 471/479 and long 353/358 top-1 agreements. Each cached replay matched cold prefill for every logit.

| Input | Positions | Scored | Top-1 | KL mean | KL p95 |
|---|---|---:|---:|---:|---:|
| short | 0–127 | 128 | 96.875% | 0.0091844 | 0.0172588 |
| agent | 511–638 | 110 | 95.455% | 0.0228089 | 0.0821100 |
| agent | 639–766 | 128 | 100.000% | 0.0020926 | 0.0008127 |
| agent | 767–894 | 112 | 97.321% | 0.0389300 | 0.0782848 |
| agent | 895–1022 | 128 | 100.000% | 0.0008179 | 0.0012444 |
| agent | 1023–1023 | 1 | 100.000% | 0.0001256 | 0.0001256 |
| long | 32767–32894 | 128 | 97.656% | 0.0020873 | 0.0004692 |
| long | 32895–33022 | 112 | 100.000% | 0.0022695 | 0.0000307 |
| long | 33023–33140 | 118 | 98.305% | 0.0025995 | 0.0010319 |

Short SWE-bench Pro, server d6654d01b53 and harness bf5e5444f77. Raw and audited 2/2 (100%, Wilson 95% interval 34.24–100%). OpenLibrary 59/59 tests, Vuls 60/60. Each command matched its recorded tool call, with no fetched fixes. These tasks do not overlap the frozen gate sample. Eval 277.125 s, including tools and verification. Serving rate during active generation 178.49 tokens/s/user and 178.25 total. Wall rate 70.18 both. TTFT 386.55 ms. Host steps 0/19449. All 83 prompt samples used the device. No preemption, 2132096 cached out of 2224292 input IDs, each of 92196 new tokens computed once. Prefill accounted for 28.084 of 136.658 active seconds. Mean exposed decode gap .00379 ms. A separate replay will hold every prompt and target token fixed for the precision comparison.

* Short d6654d01b53 layer and batch validation took 134.04 s. Compared with solo, the one-active padded, identical 16-row and three matching rows of a mixed batch all had zero logit differences. CPU calibration fec52d042dc took 231.3 s on 403 independent tokens. The 11 lowest p95 perturbations span 0.0020952–0.0028199 in relative residual L2. Chosen once for an opt-in diagnostic, E1 up, E3 up, E17 up, E31 up, E34 up, E36 up, E38 up, E45 up, E47 up, E49 up, E51 up. All other expert projections and all routing weights stay BF16. aa7bd0e4510 computes the byte counts separately by layer. Verified against the complete earlier d6654d01b53 profile and hand-computed examples for mixed tile sizes. No changes to eligibility or scoring.

* Compact I/O estimate 0.35 h. A 4096-byte FP32 residual tile holds just 128 B for B1. For each of the 51 layers after the embedding, RMS partials and columns, the residual skip and the write back currently move 4 × 84 such tiles. A further 84 BF16 gamma tiles are needed. Limiting these to the active faces saves up to 76.5 MB of bidirectional traffic (0.149 ms at 512 GB/s), some of it concurrent with matrix weights. Probe the combined norm reads, then local skip reuse and finally two face writes to the next layer. Compare all 128 × 131072 logits, including a marked final step.

* d6654d01b53 replay of the five 128-in/128-out served prompts with the run seed and identical IDs, 120.03 s job including trace warmup. Mean 91.087 routed experts/layer. Compulsory weights and inputs 22.82673 ms per prompt at 512 GB/s, 25.62494 ms counting repeated expert slices. FPU 1.30426 ms. Adding 3.12357 ms for the first decode step gives 25.95030 ms mean floor vs 50.57867 ms served, 51.31%. This replaces the provisional dense estimate of 34.508 ms. The inference-server tier still uses its own BF16-equivalent convention. Mean marker times in ms were Mamba 1.913 + 2.093 + 2.367, attention .419 + .479 + .615, experts 32.653 + TP 2.134, vocabulary .250. Inside the expert writer, normalization and routing took 1.417 ms, scheduling 2.001 ms, first wave 2.093 ms, remaining waves 26.792 ms, output .038 ms.
* 8e0f2d06698 Mamba, 135.04 s across 14 variants. All rank and state checks exact. B1 63.067 to 62.066 µs with the SFPU variant. B16 128.019 to 118.575 µs with 24 trailing K tiles, history reads, dt broadcast and horizontal relay. bcbda30547e selects them in the next build. 31713b8c614 GQA job 229.05 s. Prefill passed 24 output and cache checks on all four ranks plus all six layers against fp32. Cold T128 41.58 µs. T1024 at 0, 32768, 131072 and last chunk of 1048576 took 0.993, 7.772, 26.751, 203.497 ms/layer. In the same job paired bank reads improved 1048576 B16 attention 21.651 to 21.181 ms/layer and B1 1.449 to 1.442 ms with bitwise agreement.

* faafdd55e47 T1024, 37.01 s device job. E1/E8 medians (ms) 4.2224/4.4464 baseline, 4.0515/4.2783 contiguous copies, 4.0899/4.2016 retained up columns and 3.9303/4.0425 with both. Single-row repeat stress 3.6634/3.6560 to 2.3701/2.3665. Every result on all four ranks agreed with eight T128 calls before and after tracing. Expected 2.3 + 6.03 ms saving over the 23 layers, E1/E8 extrapolation 8.00 ms after overlap. Select both when a full column fits and recheck the complete model.

* 396eb18106c, 134.06 s including SDPA and full warmup with the device sampler. T256 and T512 passed all 22 full-model cases against T128 grouping, for both cold and 128-token restores, including three following decode rows at each of 256, 257, 383, 384, 512, 545, 700, 768, 1023, 1536 and 1792. Every logit matched. At 256 cold and restored 101.00/120.19 to 81.98/77.04 ms. At 512, 213.19/198.02 to 129.66/112.51. At 768, 281.75/286.41 to 185.39/200.67. Faster in 21 cases, with a single cold 384 sample up from 142.58 to 144.12 ms. Use both intermediate groups, then remeasure on served turns.

* 954eff2c053, 38.01 s for 24 expert calls (23 plus first repeat for alternating mailboxes). Full B16 with 4:3 direct reads 16.3249 ms. Prior default 6:4 direct 16.8009. Horizontal relay 16.3752, plus centralized publication 15.9301, with four-way selection instead 16.3856, both 15.9371, both and active rows 15.9198. This last choice improved five nonzero rows from 10.1935 to 9.2295 ms, and all zeros from 4.6376 to 3.5901. All seven routes through the program agreed exactly on every active row, every layer and every rank for the full, sparse and zero inputs. Keep relay, centralized publication, four-way selection and active-row math. Projected savings for 23 expert layers 0.844 ms at full B16 vs 0.38–0.61 expected.

* Sparse batch estimate 0.4 h. Decode uses buckets 1 and 16. At two or more active requests the 16-row router has been including expert choices of inactive rows when forming the union. Even if those rows are identical, up to six unnecessary routed matrices × 23 × 1260 × 4096 bytes cost 1.39 ms of peak DRAM time per step. Remove those bits while preserving both shared slices and every active route in ascending expert order. Measure B16 with shuffled active slots, including two, five and sixteen users. Require identical active rows. Keep an all-inactive warmup test.

* Gate overlap estimate 0.4 h. T1024 normalization and routing on E1 take ~526k cycles, 390 µs per layer or 8.97 ms total. After publishing a 128-row block to the 16 gate workers, start the next 48 partial norms. Hold the previous scores until 64 selectors have finished both decisions, overlapping one with the four inverses and one with the four scale multiplies. At 4 µs overlapped per selector phase × 7 transitions × 23 layers the opportunity is 1.29 ms per chunk plus up to 0.2 ms in saved barriers. Measure a second schedule concentrating both decisions during scaling, preserving exact rank data.

* Suffix benchmark estimate 0.3 h. Use the new 256 and 512 groups plus 1024 at 4096, 32768, 131072 and the last legal common start 1047552. A suffix cannot begin after a full 1048576 tokens in the shipping API. Restore the exact prior state before every repetition, verify instrumented logits, include final head and host transfer, and charge the actual touched matrices and one read of the cached KV. Use the same 8225-page physical reservation as the next server. The additional 17 pages for concurrent clipped prompts and the null block cost 6.375 MiB/chip. e4cda91ec9f passed 13 CPU scheduler simulations including the prior one-preemption case. Device confirmation is pending.

* Clock sampling estimate 0.1 h. Live sensors during the second served replay were 1343/1337/1350/1343 MHz. Use the 1350 MHz peak for peak-cycle floors. Collect AICLK on all four chips during long prompt measurements, outside the timed regions. This checks the size of the difference between peak and sustained frequency and keeps the independent job watchdog free of device telemetry queries.

* d6654d01b53 paired HTTP replay across the complete short Pro turns. Both used 83 prompt snapshots, 81 restores, 2132096 restored IDs and 19366/19366 host decode steps because the diagnostic forces recorded tokens and captures scores. Each returned all 19449 requested IDs exactly. Rank-local retained vocabulary columns were identical in all 159326208 score comparisons. Against the full BF16 head, mixed top-1 agreement was 19420/19449 (99.8509%), KL mean .000114217, p95 .000623181, max .0243938. OpenLibrary 13979/14004, .000126521/.000825412. Vuls 5441/5445, .000082574/.000159324. Teacher phase 274.503/272.403 s, complete jobs 392.065/385.067 s. Per-token results in /tmp/cascade-api.U0GWmeZt/teacher/d665-per-token.jsonl. Keep mixed for long trials. These figures isolate the head change. The fp32 comparison is separate.
* First long trials estimate 1.8–3.25 h for 30 frozen Pro, 10 Terminal and 20 Tau3 tasks, with 5 h allowed for long agent loops. Pin d6654d01b53 server and bf5e5444f77 harness as in the short Pro trial. GPQA remains unavailable after HTTP 401. Re-run with the final shipping settings after any optimization.
* 07ff07d06ef B1 TP 24 E calls, original 2.8274 ms, single-packet pair 2.8065, shared address state 2.8177, grouped pair 2.8189, grouped with state 2.8284. All exact on all ranks and on empty inputs, 31.01 s job. Only ~20 µs over 23 layers vs ~104 estimated. Check end-to-end before selecting.

* b3822e9eeb5 full B1 comparison, 88.01 s. Per-step median 5.05290 ms, without norm retirement 5.02871, plus single-packet face reads 4.97817, shared NoC state 4.99597, staggered 4.99500, staggered and shared state 5.00681. Each of 16777216 logits on the 128-step recurrent trajectory matched at every setting. Saving 24.19 µs vs 29 predicted on retirement and 50.54 µs across all stages from paired reads. Select simple single-packet reads with no post-read barrier on the immutable normalized columns. Other barrier removals remain disabled.
* First long trial entered the board queue at 05:55:12 after both diagnostic jobs. All 83 initial predictions agreed between the two heads. Of 29 later top-1 differences, 13 had equal control logits, none had a control margin greater than .25. The peak KL position retained the same top prediction.

* b067d65e298 packing overlap, 31.01 s. E1/E8 T1024 control 4.0454/4.2655 ms, early gathering 4.1046/4.2936, deferred completion 4.1129/4.3041, with FP32 prefix also 4.0987/4.2835. Exact across all four ranks and on identical rows. E1 cumulative gather-to-gate 2181488→2069687 cycles but gate-to-output increased 402247→651975. The 3.9 ms saving did not materialize, leave disabled.
* 13e08d40e94 parallel T128 schedule, 26.01 s. E1/8/51 control 1.6946/1.5625/1.6732 ms, two workers 1.6619/1.5571/1.6442 and four workers 1.6498/1.5373/1.6288. Schedule cost E1 114018→50464 cycles. All slices and FP32 restoration passed comparisons. Enable four workers, projected 0.88 ms across 23 layers vs 0.5 predicted.
* The 1048576 CPU fp32 reference completed layer 5 at 05:57:29 UTC without nonfinite rows. First attention time 12669.96 s including the checkpoint. Observed mean seconds Mamba 194.81, MoE 308.87. Remaining 20 Mamba, 21 MoE and 5 attention predict 20.48 h to completion around December 27 at 02:27 UTC. Keep eight CPU threads.

* Down-weight staging estimate 0.3 h. b067d65e298 E1 2181488 cycles from wave start to publication, or 29.93 µs/wave. Six up columns per projection group demand 6 × 1260 × 2048 bytes or 30.24 µs at peak. The reader may be blocked on a third dissimilar down slice while the math workers finish the current wave. Grow the 30-tile down window in 15-tile increments to 90, enough to span all six. If only one in four of 54 wave starts can move forward by 10 µs, that recovers 3.11 ms per 1024 prompt over 23 layers. Check local SRAM headroom with both the full receive pool and sampler before selecting a shipping depth.

* 2ac43adec84 at 05:57:27 UTC stopped before the first prompt after 106.02 s. The final diagnostic was a fatal nanobind error without a Python frame. The wrapper reset the four boards before the next job. Investigation estimate 0.3 h. Distinguish a program warmup failure from exhaustion of the 192 MB diagnostic trace region. This benchmark added four regular traces since d6654d01b53 for 256 and 512 tokens. The suffix probe adds two more marked traces. Record every capture and reserve extra space in this benchmark alone.

* 2ac43adec84 calibrated expert BFP8, 137.04 s device job, rejected. Short 122/128 (.9531), mean/p95 .011103/.021136, fails all three. Agent 475/479, .012856/.021110, worst bucket .185187 vs .085 ceiling. Long 353/358, .001216/.001087 passes. Cropped SWE 474/488, .003682/.012322. Resumed cases match. Use the original BF16 expert weights. Even the 11 lowest local errors do not ensure the model preserves token margins. No speed credit or served trial for this precision.
* Short-row multicast estimate 0.35 h. E1 T1024, b067d65e298 baseline 2181488 cycles to publish inputs in 54 waves including weight stalls. In one wave each of 84 producers sends 6×15×2048 B. Even injection alone costs 4.27 µs at 32 B/cycle and 1350 MHz. Two multicast rectangles per expert reduce this to 0.57 µs, the receivers still require 3.98 µs. If two of the 30 µs per wave were spent issuing packets or waiting on routes that can be shortened, the end-to-end gain is 2.48 ms per 1024. Check routed and dense repeated cases against independent T128 calls on all ranks.

* 8d5a33885e8, padded B16 test, 20.00 s job time. Across all 23 E layers and one extra to close TP ping-pong, all active results exact in shuffled slots. Full 16 took 15.9127→15.8931 ms. At 15, 8, 5, 2, 1 and 0 active rows, saved 0.9111, 1.1519, 1.4458, 1.6200, 1.6442 and 1.4921 ms respectively, close to 1.39 ms peak read time for the six extra slices plus wave overhead. Use in B16 with real decode metadata. Verify complete model on active rows and repeat staggered serving.
* d6654d01b53 adapter SWE replay took 103.02 s. Compare the whole prompt with the matching HTTP request and full precision CPU golden, including every supplied reply token. Expected time 0.1 h to add a reusable check. Compare the separately cropped 2011-token case only with its own reference.

* 4fa67126937 paired reads with compact I/O. 84.02 s. All 16777216 logits exact, but base 5.00347, paired with full input 4.95171, compact variants 5.01221, 4.99919 and 4.98814 ms. The faster E and attention stages did not cover a 61–72 µs Mamba slowdown. Keep off as a global setting and test a combination specific to E and attention, with an observed bound near 65 µs.
* fce56a05cac, 27.00 s. T1024 E1/E8 timing in ms on varied inputs. Default 3.9465/4.0440, first overlap 3.8399/3.9414, second overlap 3.8786/3.9787. Repeated inputs 2.3753/2.3811, 2.2695/2.2648, 2.3142/2.3153. All identical to eight 128-token calls. Choose the first for T1024, estimated saving 2.41 ms per prompt group.
* d6654d01b53 server trial 054804, SWE task 0 turn 8, input 12693 and 488 recorded reply tokens. Prompt IDs and replies matched. Checking against fresh and directly restored adapter calls failed equality at 58249341/63963136 logits. Server matched the cold top choice on 486/488 rows, max absolute logit difference 2.671875. Treat as a serving defect. Inspect whether duplicate hashes in vLLM reuse attention blocks that included decode after the last recurrent snapshot. In this build vLLM BlockPool.get_cached_block returns the first cached copy. Reproduce with replayed physical pages versus only those built entirely by prefill, estimate 0.5 h. The first long benchmark took the device at 06:07:09 UTC. It remains diagnostic and will be repeated after a fix.

* 0ce073d0e78 reconstructs the first nine task-0 requests, with expected page provenance generated by the installed vLLM first-inserted rule. Before turn 8, generated pages appear at logical indices 11, 12, 33, 61, 71, 72. A prefill-only policy yields the same per-request restore positions with no generated pages. Test both hypotheses in the device queue. In parallel build the model-only cache publication guard.
* Per-layer compact I/O estimate 0.15 h. On 4fa67126937 the sum of E and attention for partial reads and output stores fell by 65.15 µs while Mamba regressed 71.80 µs. Repeat with the chosen single-packet reads, disabling compact Mamba access. Verify the 128-step trajectory against full reads. Keep routing overlap for T1024 separately from this decode trial.

* Results audit estimate 0.35 h. Build the measured decode and cold prefill summaries directly from the immutable job outputs. Verify charged bytes against every union, all FPU tile counts, and every measured median. Pair the saved adapter replays with the original fixture tensors, require exact restored logits, and apply the published bounds without retuning. Preserve independent HTTP scores even when a control exposes a failure.
* On d6654d01b53 the multi-turn HTTP mixed head scored 483/488, mean/p95 KL .0006911/.0037162 vs BF16 control 484/488, .0006706/.0035591. Cold adapter after 12693 scored 481/488, .0007684/.0040192. At the separately cropped 2011, 472/488, .0034866/.0126762. Cached equals cold for each direct adapter replay. The HTTP comparison used exactly the original 12693 IDs and all 488 targets. All tool outputs were conditioning context only.

* Results audit through d6654d01b53. The raw B16 32768 rate rounds to 70.53%, corrected from 70.54% in the table above. Other step medians and ratios reproduced. Original and cached replays agree on every saved score in the three bounded fixtures and the two SWE probes.

* Paired up reads estimate 0.5 h. T1024 E1 has 320 records for at most 130 matrices. Existing six-lane retention covers long identical runs, including 52/64 shared records, leaving up to 138 redundant 2.58 MB reads or 695 µs at peak. Match adjacent equal experts that would both load an up column. Two cores split the 84 DRAM tiles evenly and send their 42-tile halves to each other. At 32 B/cycle and 1350 MHz this costs 1.99 µs per sender in NoC traffic vs 5.04 µs saved on each paired matrix at peak DRAM. Overlap traffic with other reads. On 50 pairs/layer saving a net 1.5 µs per pair would recover 1.73 ms per 1024 tokens. Verify input grouping, exact T128 equivalence, trace repeated use and all-equal expert decisions.

* 5ffae393714 split-column reads, 3 variants compiled offline for both data engines. Exhaustive C++ enumeration covered every equal-expert pattern over the prior and current waves up to 12 records with tails, 4095 configurations per variant. No asymmetric transfers. Device timing queued.
* Expert TP fusion estimate 0.9 h. d6654d01b53 E reduction including residual takes 2.017 ms at T128 and 13.682 ms at T1024. Keep 32-bit residual input and final output. Remove the two BF16 partial traversals, 23×2×2688×2 bytes per row. At 512 GB/s this represents 62 µs and 495 µs respectively plus 23 dispatches at ~0.90 µs apiece. Actual overlap and fabric launch savings unknown. T1024 estimate 439 BF16 tiles per core (899072 bytes) including expert and reduction FIFOs, no extra TP inbox. First fuse the existing four-row exchange on the same cores after E accumulation. Keep the original accumulation order, narrow each partial to BF16 before summation, test against a separately timed post program.

* Expert TP 07a31716c5a. Offline compilation succeeded at 128 and 1024. Device queue contains two-/six-slice staging at ae082b60c3b, a marked 131072 sweep at 713e9e17892, row multicast at 238c8661388, the nine-turn reproducer at 0ce073d0e78, B1 selective transfers at 0302988f421, paired columns at 5ffae393714, and expert TP across all four sizes at 07a31716c5a. No unmeasured variant enters the shipping path.
* Long trial d6654d01b53, bf5e5444f77 harness, started model at 06:07:09, first six Pro tasks at 06:08:51. Monitoring overlaps ongoing engineering. Count wall time once. CPU replay of the pinned scheduler showed 2828/16657 page hits originating in decode. 408416b37a5 introduces a model-local scheduler with prompt-only publication, keeping 16657 prompt pages, identical starts on all 83 requests and zero decoded pages. Verify on device. The final maximum-length served sweep is estimated at 4.4 h for 18 near-limit prompts plus the shorter lengths. Reserve at least 6.5 h for that sweep alone.

* At 06:29 UTC the Pro trial had six tasks in flight, three complete of which two passed, ~242k tokens generated, no host sampling over 45639 decode steps. A long reasoning response crossed 128 intervening prefill admissions, and the next OpenLibrary request missed 54016 reusable IDs of a 54080-token prompt. Check the actual cache policy and possible savings. At 0.21–0.28 s per 1024 cold tokens, the one miss alone costs 11–15 s. CPU analysis estimate 0.2 h. Requests are logged without server token IDs in this harness revision, so check re-rendered lengths against reported usage before simulating admissions.

* Snapshot simulation at 06:30:59 UTC. The first 391 completed Pro requests were sorted by arrival. Re-rendered prompt lengths agreed with all 391 usage records. An admission-order simulation with 128 LRU slots matched all 391 reported cache counts, 13273472/13898423 IDs. The 54080-token request lasted 573.11 s and the subsequent 75987-token request hit zero. Evicting an already extended snapshot first recovered 54016 tokens (422 pages), 13327488 hits, equal to the simulated unlimited-history upper bound. This estimate assumes attention blocks are present. Measure actual savings on the repeat rather than crediting these to throughput.

* 13a6138670b uses the 128 original slots, protects all pending hits via weak references, and prefers to evict already extended prompts. A second missed prefix appeared after a 39027-token completion. Estimate 0.1 h to check actual reservation and restore behavior against bounded and unlimited simulations, with request lifetimes derived from the log. Keep a byte-exact model of saved and restored IDs independent of the policy.

* 07:00:06 UTC, 666 completed Pro requests, 40622602 input IDs. All lengths and all 666 actual LRU cache counts reproduced, 39446912 hit IDs. Candidate 13a6138670b recovered both task-1 misses of 54016 and 77440 IDs in the CPU replay, reducing submitted tokens from 1175690 to 1044234 (11.18%). Its 39578368 hit IDs equal the simulated unlimited case. Restored prefix plus new suffix reproduced every input ID. Arrival order in an intermediate log excludes requests yet to finish. The test models just snapshot admissions and lifetime with all matching KV assumed present.

* Active Pro tasks reached 103k and 114k output tokens as of 07:07 UTC. At ~187 output tokens/s and projected 75k–100k outputs per task, estimate 3.4–4.5 h for SWE30 alone. Six concurrent Pro agents continue unchanged. Reserve another complete pass for the final model. The 1048576 CPU golden reached layer 11 at 06:22 UTC and is computing the second full attention layer.

* SWE-bench Pro V1, server d6654d01b53 and evaluator bf5e5444f77. Six tasks in flight. Raw 16/30 and audited 16/30 (53.333%, Wilson 95% interval 36.142–69.768%), −6.067 percentage points vs card 59.4%. Meets 13/30 on this trial only. Small/medium/large splits 4/5, 11/18 and 1/7. No fetched fixes credited. Verifier wall included, 13852.155 s (3.848 h), 2580 completions, 2115645 generated tokens, 152.730 tokens/s wall total, 31.711 active per user, 1015.47 ms mean TTFT. 0/446910 host decode steps. No preemptions or caps. 216993920 of 221083703 input IDs reused. See evals/README.md for audit and setup. The trial predates the prompt-only cache publication fix. Re-run on final build regardless of meeting this threshold. Terminal began 10:00:10 UTC with four users.
* Layer 12 of the maximum fp32 reference completed near 09:59:33 UTC. The second attention pass took 13027.89 s (~3.62 h). The projected remaining four attention passes at that rate account for 14.48 h plus the remaining 35 recurrent and expert layers.

* Snapshot audit over all 2580 requests took 321 s on one CPU, overlapping verification and Terminal. All 221083703 prompt IDs accounted for by length, and every LRU hit count reproduced. Four missed prefixes were 54016, 77440, 104576 and 111872 tokens. Replay with 13a6138670b and 128 slots achieved the unlimited simulation's 217341824 total hits (3741879 fresh tokens, 8.51% fewer than measured). Every restored sequence was checked against the corresponding input. This simulation does not include device time or KV evictions.

* Terminal-Bench 2.1, d6654d01b53 with bf5e5444f77, four concurrent agents. 5/10, Wilson 95% interval 23.66–76.34%, vs 85.3% on card. Medium 5/8, hard 0/2. Above the 3/10 count on the diagnostic build. Tasks 1, 5 and 7 submitted passing fixes. Tasks 0 and 3 passed verification of work present at the deadline under the Harbor timeout policy. Tasks 2, 4, 6, 8, 9 timed out without the required output file. Slow responses under four-way concurrency are a plausible contributor to the gap to card. For the repeat, use one active agent at a time and retain every original deadline. No waiver or retry. Planning time 3.73 h, sum of all agent and verifier timeouts 7.17 h plus setup. b851078bbc0 also cancels an outstanding request on the agent disconnect, tested on loopback, and reconciles prompt and generation counts against server metrics.
* Terminal 3649.395 s, 534176 output IDs by server counters, 146.37 total and 36.59 per slot wall tokens/s, 44.25 active per user, TTFT 1043.99 ms. No preemptions and 0/173367 host decode. 11948672/12581847 IDs cached. 633175 prefilled. The initial harness lost replies on six closed sockets plus a final outstanding worker. Client-visible 405138 complete IDs (111.02 total and 27.75 per slot wall), 129038 fewer than the server-side counter. Tau3 started 11:01:02 UTC.

* Tau3 diagnostic. All first 18 tasks to finish ended in harness errors after empty user or agent responses, including a stop after one token with no content. The simulated user used greedy sampling and the agent used the card settings. Both roles lose their own thinking history when the harness reverses roles. A greedy user in task 8 also reached 65536 generated tokens with a repeated suffix and no final text. Estimate 0.6 h to verify on failures and controls with CPU fp32 logits and run a controlled probe using only the same role’s own prior messages after exact transcript matching. Preserve the full template, task and verifier defaults. Finish the unmodified trial and keep any error count separate from the score.

* First Tau3 trial, server d6654d01b53 with bf5e5444f77. Cascade 3 served the agent, the simulated user and the judge. No score on the report-only 20 tasks vs 72.9% card. All 20 ended in harness errors after stock retries, 59 one-token stops, 15 reasoning-only stops, six reasoning-only caps, 80 failed attempts in total. 3488.615 s, 676 calls, 601971 outputs. 172.55 total and 28.76 per slot wall tokens/s, 65.19 active per user, mean TTFT 210.58 ms. 0/285158 host steps, 3881600/4188145 cached, zero preemptions. Server and client counts agree. The harness reported incomplete explicitly, then the server shut down. Treat the trial as invalid, never as a pass.
* CPU fp32 diagnostic bb220050476. For the greedy simulated-user stop on request 10, fp32 assigned ID 1784 probability .309609, EOS 11 probability .223754, rank 2, logit gap .324760. Returning its own prior reasoning to that same simulated user moved the EOS probability to 2.733e−11 (rank 2719). With no such history the longest repeated answer re-tokenizes to the reported 65536 IDs including a 520-ID period repeating continuously over the last 62112. Original IDs are unavailable for this response. The diagnostic is based on re-tokenized text.

### Long trial accounting on d6654d01b53

These are pre-release observations. The server used its standard thinking template with async decode and the mixed vocabulary. The three-suite job ran for 21146.013 s. Server exit 0, harness exit 1 for incomplete Tau3. Measurements come from the three accounting.json files in snapshot 20261226-060709-d6654d01b53. Agent wall time includes tools and tests. Prompt time is the union of submitted prefill intervals. Active time counts overlapping prompt and decode intervals once.

| Suite | Wall s | Active s | Prefill s | Decode s | Overlap s | Prefill share | Host gap ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Pro | 13852.155 | 13252.915 | 1410.797 | 12517.671 | 675.553 | 10.13% | .07265 |
| Terminal | 3649.395 | 3631.713 | 190.069 | 3558.421 | 116.776 | 5.07% | .01627 |
| Tau3 | 3488.615 | 3470.978 | 90.424 | 3412.090 | 31.537 | 2.58% | .01324 |

| Suite | Tokens/s per active user | Active total | Wall total | Wall per slot | TTFT ms | Host prompt draws | Host decode steps |
|---|---:|---:|---:|---:|---:|---:|---:|
| Pro | 31.71 | 168.375 | 152.730 | 25.455 | 1015.47 | 0/2580 | 0/446910 |
| Terminal | 44.25 | 149.925 | 146.37 | 36.59 | 1043.99 | 0/258 | 0/173367 |
| Tau3 | 65.19 | 176.031 | 172.55 | 28.76 | 210.58 | 0/676 | 0/285158 |

Prefill share divides prefill time by the sum of prefill and decode times. 3939/605/224 chunk records in the three suites matched 4089783/633175/306545 submitted prompt tokens with zero redundant or missing chunks. Terminal throughput includes tokens generated on disconnected requests. Four live clients and one detached request were active over 10611 steps. The final counter differed by two steps from event timing at cutoff. All results include the reported limitations of this harness.

* ae082b60c3b down read-ahead, all exact, 33.01 s. Depths 30/45/60/75/90 in BF16 tiles. E1 3.9374/3.9602/4.0345/4.0852/4.0882 ms, E8 4.0395/3.9967/4.0074/4.0109/4.0187. Repeated input ranges 2.3699–2.3805 and 2.3706–2.3753 ms. At 45, two-layer mean saving 10.25 µs (0.24 ms projected per 1024 tokens vs 3.11 ms estimate). E1 regresses at every larger depth, and 90 consumes 122880 additional bytes per worker. Keep the 30-tile window to accommodate TP and the sampler.
* b364b45487c SDPA ablation, 58.01 s. Last T1024 at 1M, per-layer baseline 203.576 ms, resident KV 203.476, read-only 89.859, empty 2.417. Removing exponential work saves 58.112, previous numerator 38.251, centering 17.949, QK/PV 11.667/12.406 before a 6.591 ms filler correction, max 8.328, rescale factor 6.632 and sum packs 2.353. Prioritize computation and full-grid use. Seven scheduling waves could reach ~178 ms (12.5% saving) holding KV layout and reductions fixed.

* 713e9e17892 diagnostic, five-step medians. B1/B16 at 4096 5.1353/20.9162 ms, 32768 5.4375/23.8293 ms (61.047/73.754%), 131072 6.2165/34.2310 ms. Exact restored 256/512/1024-token prompt suffixes at all three offsets. Same executable and clock, unmarked uninterrupted second pass 0.6657/5.8372/30.6116 s at 4096/32768/131072. Larger trace region cleared the previous startup failure, with no direct failure message tying it to trace capacity.

* 238c8661388 row multicast, 29.01 s, all exact. T1024 E1/E8 3.9340/4.0476 ms direct, 6.8280/7.0604 multicast, 6.8638/7.0827 interleaved multicast. Repeated input 2.3710/2.3691 → 4.9220/4.9244 and 4.9342/4.9149. Drop both, despite ~7.5× lower source traffic. 713e9e17892 completed the full marked replay in a 272.07 s job with all chunk outputs exact.
* Expert profiling estimate 0.2 h. At 131072, a restored 1024-token suffix runs 23 expert wavesets in 90.0 ms, of which 77.55 ms after the first wave. The repeated-read weight floor (whole suffix) exceeds the compulsory floor by 15.82 ms, while even E1 with identical decisions spends 2.37 ms on 256 records, of which 2441496 cycles are after wave one. Re-isolate reads, row gathering, activation traffic and math with the new tile retention and overlapped gate active. Preserve the CB protocol for retained columns in the no-math control.

* 0ce073d0e78 hardware reproduction 159.03 s. Reusing generated KV pages by first insertion exactly reproduced d6654d01b53 HTTP logits for all nine requests. Differences vs cold first appeared at turn 2, pages 11 and 12. Across nine requests 130081891 BF16 values and three top IDs differed, including 58249341 values and two IDs at turn 8, maximum absolute 2.671875. Publishing only pages wholly computed from prompts restored all nine to exact cold results. Check 408416b37a5 through HTTP on the next build.
* B1 router and shared read depth estimate 0.2 h. Current dual reader has 48 leading slots and 36 trailing, but the pre-routing shared and gate columns must stream all 84 through the 48. Until norm completes (21.45 µs per E at 713e9e17892), no consumption. Gating plus publication then cost 12.56 µs per E. Another 36 slots cost 73728 B per worker. Moving 34×36×2048 B forward would hide up to 4.896 µs by peak bandwidth before contention, ~113 µs per step. Compare all 23 layers plus one extra TP site with 48, 60, 72 and 84 slots.
* 0302988f421, 63.02 s. On identical 128-token B1 recurrence with only E and attention changed, control 4.92359 ms, face reads 4.87592, reuse for skip 4.86147, also active-face output 4.85297, two-packet variant 4.86567. All 16777216 logits identical to control. Marked E sum 2658.27→2608.14 µs, attention 419.49→402.46 µs. Select compact mode 3 for these two families on B1 with TP, 70.62 µs saved vs 65.15 expected, pending served verification.

* 5ffae393714 column pairing took 38.01 s. E1/E8 T1024 control 3.8263/3.9412 ms, fixed 42-tile pairing 3.8967/4.0076, variable pairing 3.8868/4.0031, 14-tile bursts 3.7609/3.8804. Repeated control 2.2609/2.2585 and bursts 2.2722/2.2748 ms. All exact, projected 1.45 ms saving on nonconstant prompts vs 1.73 expected. Check width dependence and TP interaction before enabling it.
* 07a31716c5a expert TP job, 10 s. The split-NoC descriptor reused the activation variable as a grid index. AttributeError at the new TP shape lookup before the first fused call. Rename the loop index and verify fused reduction both with the original inbox and with worker pairs. Combine with the column trial on the same inputs to isolate the two effects. Estimate 0.25 h.

* Shared prompt tail estimate 0.55 h. Four final waves use exactly experts 128 and 129 for disjoint sets of 32 consecutive rows. Read both up and down once, hold the same CB fronts through all four projections and align a would-be wrap with a 15-tile skip. Six fewer matrix pairs at 1260 tiles per side, 2048 B per tile, save 30.966 MB per layer or 1.391 ms on a 128-token prefill at 512 GB/s. Also test one local packet per contiguous tile vs 64 face fragments. Compare against original outputs across TP ranks, including the partial-page path.

* 64938068204 shared columns, offline JIT syntax checks passed on both data engines and all compute kernels with and without TP on worker mailboxes. Device comparisons cover 1, 32, 33, 64, 65, 96, 97 and 128 rows at three layers, including the plan read counts. Syntax checks do not validate firmware or placement.
* Integration estimate 0.35 h. Record one program for expert plus TP on fused lengths, two on control lengths. Keep output traffic and all routing counters in the profile. Exercise all grouped lengths, partial tails, cached state, per-rank output agreement, ordinary and instrumented captures, prefix equals cold and adapter equivalence before using gains.

* 8480d3df57f adds the in-program TP switch to Prompt for individually selected grouped lengths and checks the event count against each traced configuration. Defaults stay separate for the comparison. The same report reader must reproduce previous trial tables. 64938068204 and c9245ccd693 are waiting for the serialized mesh.
* Audit estimate 0.25 h. Reconcile the actual duration of every immutable device snapshot with the task accounting. Keep failures and resets in the record, count concurrent work once and distinguish device time from the elapsed hours for design, deployment, testing and analysis.
* First ledger, through the last completed trial before 12:13:18 UTC. [Device jobs](DEVICE_JOBS.md) sums 224 nonoverlapping commands, 9.9474 h of device jobs within 10.56 h elapsed. 35 commands had nonzero status, including interrupted diagnostics and the incomplete Tau3 suite. Two reset notices under the current runner format, two earlier signal terminations and eight other TT error markers under older formats. The empty archive at 01:43:41 has no measurement and the first actual invocation of 5a44ebaba03 started 7 s later. The profile reader at 8480d3df57f reproduced all 713e9e17892 trial tables byte for byte.

* Precomputed row offsets estimate 0.35 h. At 1024 rows, each of 84 workers moves 8192 rows at least three times for BF16 gather and FP32 gather/scatter. The aligned shared tail already skips 2048 of those rows. Moving five address instructions per remaining row into the distributed planner could save ~92160 cycles per worker or 1.57 ms per prompt across 23 layers at single issue. Store tile offsets in the existing 16-bit field. Additional trial with one documented NoC issued-count increment per list in place of two per row, up to another 36864 increments per worker. Compare with the baseline at both ordinary and constant routing.

* faf09880cfa row offsets compiled offline in each mode. Maximum BF16 address 64992 B, second face plus final 32 B stays within 65536 B. The start-of-tile and last-row predicates still identify exactly a consecutive 32-row list. New device comparison queued under all three modes.
* Two-wave scheduling study estimate 0.2 h. First bound the saving from pairing two records of a single expert on one worker across two successive up projections. Retain the same down order by storing two local results, one extra BF16 tile per worker. Compare read counts with the existing adjacent-pair traffic and with the ideal one-load-per-expert allocation on the varied prompt layer fixture. This can remove the exchange of 42 weights per matched reader and may change how much DRAM is read.
* CPU bounds from reference/wave_cost.py, 2.5 s. Golden first 128 rows per E with seven independently perturbed repeats. 7318 records, 5644 up columns with six-lane retention, 3936 after adjacent pairing, 2719 distinct, predicting 28.446/19.837/13.704 ms of up reads respectively. Two-wave local reuse would need at least 4665 cold columns, 3598 with optimistic carry-in. Its 1.70 ms best DRAM saving vs pairing and 1.13 ms of pair payload at ideal injection assume no extra work to reorder the results back into exact FP32 sequence. The current 8.61 ms change in estimated DRAM moved two measured layers by just 1.45 ms projected, so expect only ~0.29 ms further DRAM gain vs ~160 ms per chunk. Deprioritize this two-wave form. Four-wave cold/optimistic bounds 3460/3009, still above distinct count.

* Intermediate B2/4/8 decode estimate 0.65 h. d6654d01b53 Pro spent 12517.671 s on 446910 decode steps, 28.01 ms mean during six-client evaluation. Two live Tau clients are generating ~127 tokens/s combined on the 16-row trace (~15.75 ms). Full B16 Mamba takes 3.05 ms vs 1.58 ms at B1. Even if expert data and attention traffic are unchanged by removing padding, recovering half the Mamba difference could save ~0.74 ms per step, 327 s over Pro. Smaller TP packets reduce traffic from 1024 B per worker to 128/256/512 B. Probe deterministic logits and sampled IDs against the B16 trace in a real prefix, including idle lanes and nonsequential slots. Keep B1 and B16 as direct measurement points.
* Extend the occupancy study to B6. The first Pro run had 310056/446910 steps at five or six active users. Six rows fit two per Mamba slice and the attention kernel keeps the same virtual 96-leaf tree. Run the same B16 six-slice router with exact 320-byte-per-row multicast and metadata filtering at 2/4/6/8. Keep the full 16 physical states available for asynchronous slot ownership. Test 4096 and 32768, 12 sampled steps and one measured layer trace, against the same input and table on B16.

* d10672609f5 intermediate traces waiting. Hardware-independent controls at 0aac1e2fd86 passed slot and seed checks. Measured first-trial steady submission periods from step_timing.bin, requiring three consecutive steps with constant active rows, no reload and no prefill. Pro medians in ms at 1…6 users 6.421/22.583/20.923/24.922/30.163/29.585. Terminal at 1…5 6.711/24.410/23.749/20.855/28.549. Tau at 1…6 5.611/16.251/16.620/17.039/17.022/17.978. Workloads and context lengths differ. These identify high-cost runs, not matched estimates of bucket gains. The history diagnostic has 78 of 80 responses with two requests still generating. No premature cap.

* d6654d01b53 server, cd695eb4414 history diagnostic completed 80/80 requests in 1301.276 s. On previously observed natural-stop failures, valid user responses went from 0/14 to 13/14 at T0 and 2/14 to 14/14 at T1 with the speaker’s own prior reasoning restored. Agent T1 rose from 2/11 to 11/11. For the two previously capped user replies at T1 with retained history, one produced 1355 tokens and succeeded, one still hit 65536. CPU fp32 for the native 15117-token agent prompt itself ranked EOS first with probability .475333. With same-role history the 15514-token prompt reduced EOS probability to 7.79e-6, rank 22. Use bfe285b6d44 for new Tau trials from turn one. No change to the limits, task set or judge. These diagnostic rates are not task scores.
* e73883c7051 seven SDPA waves at T1024, 23.00 s. Final block at 1M 203.576→178.146 ms per attention mixer (12.49%, vs 12.5% projected), 23.494 ms at 131072 and .948 ms cold. All four ranks and K/V contents bit-identical to independent T128 across the checked offsets through 32768. At full context the combined gain projects to 152.58 ms on the final block. Validate again including persistent allocations.
* 06b94e1bf0c output projection pipeline with early paired receivers, 35.01 s. Standalone T1024 M 677.852→519.293 µs and attention 679.118→519.041 µs, 4.61 ms projected across 23+6 layers, ahead of joining the Mamba scan and projection (~0.51 ms projected gain). Also improves both at T256 and T512. 2d8d2dd08d1 selects worker pairs and the early two-row publication. Match this selection in the grouped E trial. Decode sender comparison on the same revision, 55.01 s, B1 2.8095→2.8078 and full B16 15.8708→15.8595 ms at best across 24 E layers, leaving transport unchanged.

* 3c5edba8789 depth probe, 17.00 s, exact B1 all 23 E layers plus one. 48/60/72/84 slots measured 2.7768/2.7646/2.7670/2.7996 ms, empty 2.7631/2.7536/2.7666/2.7556 ms. Extra 12 slots save ~12 µs vs 113 estimated for 36. More hurts, keep the existing 48 until a complete trace favors a larger window.
* b48c946e697 attribution, 13.01 s. T128/T1024 E1 ms, uncut 1.6552/3.8301, no up reads 1.2085/3.3051, no down reads 1.2359/3.5439, no expert reads .9731/3.2373, no interworker payloads 1.6300/2.8427, no matrix products 1.6400/3.4792, no packing or scatter 1.6414/3.6848. Cumulative no reads and no interworker payloads .6531/2.1718, also no matrix products .4716/1.8228, also no local movement .3340/.8088. Full program before and after the diagnostic identical. Removing either BF16 or FP32 local rearrangement alone gave 3.7832 or 3.7291 ms. Stage costs overlap.
* Local activation groups estimate 0.4 h. Removing both interworker transfers at T1024 saves ~22.71 ms across 23 layers. The initial gather and product sequence goes 2573509→1759226 cycles, ~603 µs per E. Instead of crossing the grid 15 times per packed input tile, send to one owner in each of three groups of five and replicate locally. A sender issues 18 packets across the grid vs 90. Each receiving worker forwards at most 4×17×2048 B, 3.22 µs at ideal 32 B/cycle. A 20% saving of the exposed input time would remove 2.77 ms per 1024. Compare direct, ring and 15-worker delivery, including repeated inputs and tails.

* c9245ccd693, 94.03 s. Fused expert reduction with worker-pair mailboxes and early publication, measured ms per layer E1/E8, control includes BF16 partial plus standalone reduction. T128 1.73425/1.62403→1.72837/1.62220. T256 2.24466/2.16138→2.22909/2.13285, T512 2.77925/2.85649→2.74636/2.81667, T1024 4.29778/4.34525→4.21294/4.27207 including paired up reads with 14-tile bursts above 128. At T1024 fusion alone 4.29839/4.34947→4.27055/4.32199. All expert residuals exactly equal on every rank and trace repetition under both receiver layouts. Projected combined savings at T128/256/512/1024 0.089/0.507/0.836/1.817 ms. Enable on FP32 residuals and share BF16 columns at T256 and larger. Keep diagnostic opt-outs for measuring the change. The three local relay variants also passed offline syntax checks with batched row counters.

* 64938068204 T128 shared tail, 20.01 s. E1 control/reuse/contiguous/both 1.66016/1.64786/1.64531/1.63316 ms. E8 1.55460/1.54336/1.54543/1.53035. E51 1.63976/1.62703/1.62717/1.61715. Six fewer reads of each up/down matrix per layer, 133→127/120→114/131→125. Saved .566 ms projected combined vs the traffic change of 1.391 ms at peak. All 24 layer-length combinations and all ranks matched, including 1, 32, 33, 64, 65, 96, 97 and 128 valid rows. Select both.
* d6654d01b53 reference diagnostic, ten Tau3 prompts. Cold and restored adapter scores exactly equal on every prompt for both device head formats, and every logit in the BF16 portion of the vocabulary matched. Native simulated-user request 10 gave EOS 11 probability .33851 on mixed and .33859 on BF16 vs .22375 on CPU, KL .147993 and .147923. Another user prompt (record 5) KL .156573. On request 10 with reasoning, p(EOS) 3.03e-11, KL .00000184. These are individual prompt endpoints. Investigate upstream arithmetic on the native prompts independently of the template fix.
* faf09880cfa long prompt address table, 36.01 s. With 14-tile paired up bursts at T1024 E1/E8 ms, control 3.7464/3.8576, precomputed offsets 3.7184/3.8162, also manual packet count 3.7221/3.7922, also unrolled by four 3.7184/3.7876. Identical-row controls 2.2673/2.2693 vs 2.2690/2.2654 for the unrolled case. All 16 rank comparisons against eight T128 runs exact. Enable all three on the tested 1024 width, ~1.13 ms saving vs 1.57 expected. The first grouped TP integration at 33c22b0785f is the control before this and the shared-tail change.

* 99f877bc091 includes both short and long prompt changes. In d10672609f5 the intermediate graph comparison is warming all five sizes. Record signed differences to 16-row execution and only retain narrower sizes that improve timings and agree on every active logit and sample. Actual server adoption still requires adapter, mixed-load and API checks.

* d10672609f5 bucket comparison took 178.04 s. All 119275520 active logits and 840 T1 p=.95 samples matched B16 exactly at 4096 and 32768, including the 13th logit-only step at each occupancy. Each run restored the same prefix before varying the final page. Narrower traces reduced Mamba time by 553–910 µs (vs ~740 µs estimated), attention by 231–463 µs at 4096 and 1005–2425 µs at 32768. Weight the measured differences by the observed first Pro occupancy histogram, holding context constant, for a projected 480 s at 4096, 1023 s at 32768. Actual wall time depends on positions, concurrency and generated lengths.

| Users | Trace | 4096 B16 ms | New ms | 32768 B16 ms | New ms |
|---:|---:|---:|---:|---:|---:|
|2|2|9.2408|7.7466|11.8536|8.2996|
|3|4|10.4883|9.0948|13.2062|9.9887|
|4|4|11.6196|10.2520|14.2201|11.2460|
|5|6|12.7706|11.6342|15.2310|12.9628|
|6|6|13.9374|12.9065|16.2881|14.1073|
|7|8|15.0348|14.2723|17.0380|15.3991|
|8|8|15.8570|15.1250|17.9506|16.4748|

* 0aac1e2fd86 sampler, 45.01 s. Exact active rows on all ranks at 1/2/4/6/8/16. Full stochastic B4 440.17→388.40 µs, B6 712.67→407.61, B8 762.70→454.40, B16 835.09→777.16. 09f411a34fe selects narrow sampling and per-row lookup, all six buckets and 256000000 trace bytes. ba9e9df5bb5 attention, 78.01 s, bitwise matched solo at all measured widths, including 5 live users on B6. B6 4096/32768/131072 layer times vs padded B16 196.658/634.358/1966.191→148.457/400.301/1099.604 µs. 92b0ad03c1b Mamba intermediate and prefill probes, 196.05 s, exact outputs and state. B2 mask 25→57 gains .540 µs, B4 304→57 gains 2.911 µs, B8 368→376 gains 3.040 µs. Keep measured 368 at B6 until a direct comparison.

* ce940c4b019 long input relay, 37.01 s. E1/E8 ms direct 3.7503/3.8553, three groups of five with local fanout 3.8251/3.9282, ring within each group 3.3604/3.4690, single owner fanout 4.0695/4.2231. Repeated inputs direct 2.2642/2.2655 vs ring 1.9679/1.9662. Matched all ranks. Adopt ring for T1024, projected 8.93 ms vs expected 2.77 ms. At 1350 MHz the individual hops transfer 17 BF16 tiles per worker or less. Across four hops, 136 KiB peak sent per worker. Half-rows use a consistent NoC direction.
* acad736487e selects split SSD normalization with timestep gathering and lookahead. At 92b0ad03c1b T128 92.231→74.232, T1024 669.566→527.977 µs, exact states. Integrated test estimate .1 h for the five adapter fixtures, batch and layer checks, .4 h for server tests after JIT caching, .12 h for short Pro. A prefix replay comparison at both head precisions adds ~.23 h. Preserve the previous logits, samples and fp32 bounds. The scheduler change is intended to eliminate decode pages from prefix hits on replay.

* 33c22b0785f initial joint prompt probe, 161.03 s including cold JIT. One-pass 4096 prefill 631.94 ms (FPU 41.90 ms, 6.63%). B1/16 after 4096 5.0465/20.9983 ms, 62.37/73.76%. All restored suffixes exact. Initial T128 samples 79.82/78.05/73.38/74.00/73.43/48.71 ms, instrumented sum 41.16 ms. Recheck after settling. This snapshot predates relay, shared tails, new SSD and intermediate buckets. db4ecd5fea7 pinned for joint fp32 and server validation.
* Union prefetch estimate 0.45 h. B16 E sum 16.248 ms vs 13.498 ms compulsory read time. Both shared experts are known before routing. Move both up and down reads before the schedule is ready, and overlap their activation transport with selection. The two 15-tile slices per layer cost 23 × 2 × 1260 × 4096 / 512 GB/s = 463.68 µs. Expect ~0.32 ms saving with a residual cost for the final shared matmuls. Keep FP32 accumulation in ascending order. Test with 1–16 live requests, including holes and empty capture.

* db4ecd5fea7 replay of the five d6654 adapter fixtures. Exact across 508559360 logits including cached cases. In particular all 488 SWE-full cold targets see unchanged logits with 12693 input tokens. The HTTP response must now agree with this cold result.
* RMS dispatch estimate 0.35 h. 33c22b0785f B1 after 4096 norm and gather measured 804.57/95.11/457.21/14.65 µs for Mamba/attention/experts/head including overlapped reads. The 12 inverse inputs use just the first column. At B1 a 1-vector visit suffices instead of 4 per intermediate add and 16 for rsqrt. Copying three terms per SFPU call eliminates 7 of the 11 add dispatches on this path, plus 10 of 13 on the first seven squares. At 50 cycles per dispatch this is 667 ns per layer across 53 layers, plus 15 fewer reciprocal vectors at ~30 cycles each. Target a net 30 µs per step allowing for weight overlap. Require unchanged recurrent logits and all layer checks.

### Joint trial db4ecd5fea7

253.07 s for accuracy, layer and batch tests. Solo, padded solo, 16 full and 3 mixed rows were all bit-identical. Adapter accuracy matched d6654 before and after history restoration. Short, agent, long top-1 counts were 124/128, 471/479 and 353/358. The two independent SWE lengths were 472/488 and 481/488.

| Pass | Family | Layers | Min residual PCC | Max residual rel L2 | Min branch PCC | Max branch rel L2 | Worst branch layer | Worst branch gain |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| prompt | MAMBA | 23 | 0.9999939 | 0.0033536 | 0.9999534 | 0.0096531 | 21 | 1.0000743 |
| prompt | MOE | 23 | 0.9999568 | 0.0093734 | 0.9997141 | 0.0239900 | 22 | 0.9995975 |
| prompt | ATTENTION | 6 | 0.9999567 | 0.0095004 | 0.9998167 | 0.0191723 | 19 | 1.0000632 |
| decode | MAMBA | 23 | 0.9999946 | 0.0033228 | 0.9999614 | 0.0088748 | 28 | 1.0005597 |
| decode | MOE | 23 | 0.9999568 | 0.0093734 | 0.9997141 | 0.0239900 | 22 | 0.9995975 |
| decode | ATTENTION | 6 | 0.9999567 | 0.0095003 | 0.9998168 | 0.0191723 | 19 | 1.0000629 |

* Last prompt row conversion, estimate .1 h. The direct host logits path was joining all 32 output rows before converting them to FP32 and returning one row. Full-width storage 16 MiB vs 512 KiB. On 60 comparisons of four BF16 shards of [32,32768], CPU only, six threads median/p95 in ms 2.845/5.284→.021/.038, one thread 7.551/10.291→.026/.140. Move row selection ahead of host concatenation. Still read the same four device outputs. The device sampler is unaffected. Keep full-row checks in the independent comparison. Target ~2 ms improvement for direct prompt calls under CPU load.

* 0824990a2a4 started 13:08:59 UTC. Compare 24 TP programs (23 layers, plus first on the opposite mailbox) with 0–16 active rows in shuffled positions. The control schedule groups both shared projections with routed choices. New variants compute them during gate selection on workers 64–93, with different publication points. The early down inputs occupy a separate buffer until the routed sum is complete. The overlap requires 120 KiB additional L1.

* 0824990a2a4, 18.00 s then automatic reset on TT_THROW. Baseline ran. First new program rejected before execution. Static CB end 1238016 was 34048 bytes above the resident TP allocation at 1203968. Reduce the down read window 90→60 and the up result FIFO 8→2, saving 73728 bytes. Include the sampler’s 16384-byte shard and counters in the next probe, leaving >22 KiB of margin. Estimate .1 h plus queue time.

* Automatic recovery of all four devices completed, first subsequent job started 13:11:00 UTC. a1d54f58267 queued with the smaller windows. db4ecd5fea7 server uses the same mixed head, full context and thinking default as d6654. Tests include all 22 request-only thinking overrides in the API suite. GPQA-10 and Diamond remain blocked by the original HTTP 401. Short Pro follows the server validation. Test the same prefix history with mixed and BF16 vocabulary projections on a frozen teacher sequence after Pro.

* Decode expert ablations, estimate 0.3 h. At 33c22b0785f B1 C4096, E time 2621.45 µs including norm and gather 457.21, selection 286.21, expert projections 1707.44, TP residual 135.85. The known expert pair and gate read floor is 494.61 µs, and the six routed experts 1391.04 µs. Even perfect overlap within the first or second interval could recover up to 248.81 or 316.40 µs. Seek a repeatable ≥3 µs/layer reduction before optimizing an individual interval. Run the same 24 TP layers on golden inputs, preserve CB protocol and paired fabric operations, compare full controls before and after. Any cut output is discarded.

* db4ecd5fea7, started 13:11:00 UTC, first workload 13:14:40 after cold JIT. On 1×4, 38,404,096 prefill trace bytes, 47,448,064 cumulative with host-logit decode and 56,492,032 with device decode at 1/2/4/6/8/16. Exact template and cache tests passed. 4225-token prompt 632.98 ms cold, 31.20 ms warm. 25 hits for 88192 IDs, 0/214 host steps.
* 128/128 means 189.8882 tokens/s/user and total (5.26626 ms vs 3.12357 ms mandatory DRAM), 54.4012 ms TTFT. COMPLETE using the prescribed BF16-equivalent ceilings, 54.72% decode and 51.83% first token. 0/635 host decode steps and no preemptions. Individual first-token ms 51.245/56.474/61.248/50.993/52.045. Mean adapter 43.634, scheduling 4.486, queue .050, engine 2.366 and HTTP 3.866. Median inter-submit periods 5.001–5.064 ms vs previous 5.149–5.157, but maximum gap between submits 21.765 ms vs 9.846. Concurrent CPU controls and the max reference used ~12 logical CPUs of 16 on the 8-core host. Recheck the same seed with lighter CPU load. Retain these observations.
* Mixed load 52.690 s. 16 active users, one new prompt of 32768, existing per-user mean/min/aggregate 51.908/51.337/804.239 tokens/s. New user 24.295 s first token including 19.152 s to a free slot, 188.666 tokens/s. Staggered existing 39.655/38.738/597.353, new 17.292 s including 10.133 s until a slot, 44.828 tokens/s. During overlap no active user below 12.149/13.131 tokens/s respectively vs target 5. No preemptions and 0/1156, 0/1029 host steps. A 2:1 policy may improve TTFT at high load, pending analysis.

* db4ecd5fea7 API suite passed all 22, no failures to classify. Pytest 495.81 s, wrapper 496.679 s, 8889/13949 host steps (63.725%). The different request parameters in the suite trigger CPU sampling. Thinking off in those test requests only. Staggered and concurrent deterministic probe started 13:23:59.
* Keep 3:1 interleave. At 19.4 ms per decode and 31 bursts before a staggered new prefill finishes, 2:1 saves at most .601 s from 17.292 s and reduces estimated overlap rate 13.13→9.61 tokens/s. At 131072 prior tokens a measured 323.76 ms chunk plus observed 16 ms host overhead and conservative 34.23 ms steps give 4.90 tokens/s at 2:1 vs 6.78 at 3:1. Historical Pro time movable by shifting one decode past each eligible chunk is 77.68 s out of 13852.16 and that decode still needs to run. No change. aef94a32529 adds a client seed option for matched prompts on a later server.

* db4ecd5fea7 probe 238.261 s, 0/37491 host. All 26720 greedy IDs identical across the previous server, staggered run, solo and the independent generator. All 192 continuation tokens identical with reused and cold history. Concurrent wall time 162.367→92.900 s, 97.175 tokens/s/user and 303.281 total. 9350 two-user decode periods improved from 14.473→7.663 ms for ~63.67 s of the 69.47 s saved. Overall server job including JIT and the separate generator 1352.296 s. Host 8889/54713, all in the API suite. The smaller traces materially improved concurrent speed despite single-request jitter. Keep them. SWE2 queued at 13:33:33 with harness a4140bf052e.

* aa975edf27e 128 recurrent rows at B1, 76.02 s. Control 4.84073 ms/step, reduced inverse width 4.82939, also sum three terms per SFPU call 4.82935, also group square terms 4.82281. All 16777216 logits matched at every setting. Marked expert sum 2605.44→2589.21 µs. Mamba 1566.14→1579.44, attention 399.19→404.19 and vocabulary 212.13→211.66. Adopt the grouped version only on the single-user expert path, projected 16.23 µs vs 30 µs target.
* 5c53853508c 93.02 s. Returning just the requested prompt row matched the full read exactly on 6 repetitions. Cold and restored 256 agreed. T128 ms 389.18 (including lazy trace setup), 55.99/51.04/51.32/53.83/52.84. This probe uses the short golden, a different prompt from the 33c22b0785f timing. The paired CPU conversion numbers above isolate the change. Device sampling does not call this conversion.

* a1d54f58267, 159.04 s, 164 configurations with resident TP and sampler memory including an empty trace at each width. All active residuals on all ranks matched the reference. With 24 expert calls (23 layers plus the other TP site on E1), baseline and earliest publication times ms at full width B2 4.9992→4.5605, B4 7.0847→6.7296, B6 8.8538→8.6073, B8 10.8163→10.6105, B16 15.8869→15.4799. Averaged over 1..B live users the early schedule saves .4357/.3909/.3516/.3089/.3892 ms respectively vs the target .32 ms. Later publications saved .3271/.3094 at B16. Enable early publication for every tested BF16 union size. Recheck against the full model including sampled output before final adoption.

* b0b950db478 B1, 14.00 s. Cut experiments over 24 expert TP calls, nearest ms with runtime cut branches. Uncut 2.77883, no shared up 2.72632, no shared down 2.61116, neither 2.59198. No routed up 2.03180, no routed down 2.15538, neither 1.46199. All expert reads removed 1.28341. Fixed expert IDs without selection 2.77425, also no initial gather 2.72677. No intermediate transfers 2.77961, also dropping routed reads 1.28253, dropping all reads, gather and selection .84937. Restored 2.77711. Controls exact to uninstrumented program. The first norm interval fell from 14005 to 5801 cycles when omitting shared down. The router itself saved only 4.58 µs across the 24 calls with the chosen fixed list.
* Shared transfer scheduling estimate .35 h. A 30-tile read window per worker on the 54 readers that have no early up projection can flood NoC0 ahead of the 12×7 residual tile reads. The first RMS sum reaches peers ~6.08 µs earlier without shared down, 140 µs per step. Compare staggered starts and splitting the two 15-tile slices across both processors. The second slice alone occupies 2.58 MB, a 10.1 µs minimum on NoC1 vs 9.35 µs observed while scaling and gathering the normalized columns. Target 50–80 µs net per step, preserving the 128 then 129 final accumulation order.

### First 12 hours and error investigations

* Details and controls in [reference](reference/README.md) at d2dd9319c5d. In earlier Tau3 user response 10, replacing only the selected expert sets in FP32 by measured TT sets produced p(EOS) .34003 vs .33850 TT. The router agreed with CPU on the same TT inputs. The first of four last-token changes was layer 36, margin .000973 between choices 6 and 7. Feeding CPU the TT residual after layer 10 followed by CPU layers left a positive 1784 minus EOS margin .23066. After Mamba 11, it became −.03259. Substituting only its input projection gave +.14885, only rounded SSD inputs +.15272, the two together −.10449. These controls locate a joint rounding effect, amplified at later near-tied routing boundaries. No evidence of a sampler or cache error on this replay. Keep FP32 residuals, BF16 expert weights and the same accuracy checks.
* A capped 65536-token prior response repeated a 520-token passage for the last 62112 retokenized IDs. db2f9759948 CPU check took 4845.22 s. FP32 chose 127/128 at the first occurrence, 128/128 at the first repeat, 128/128 near the end with mean probability .99999577 for those final repeated tokens. Supports continuation of an established loop. Does not determine how it started. Check the same task after preserving private reasoning.
* The short Pro run on db4ecd5fea7 with a4140bf052e acquired the boards at 13:41:56. Profile the same teacher sequence across two vocabularies, then run all 20 Tau3 tasks again. Estimate .75–1.5 h for Tau3, depending on the duration and number of capped reasoning turns.

* Short Pro db4ecd5fea7 and a4140bf052e, 472.107 s device job including JIT, 289.061 s evaluation. 2/2 raw and audited (Wilson 95% 34.24–100%), OpenLibrary 59/59 tests, Vuls 60/60. No retrieved solution, dependency install, length stop, repetition or text warning. TTFT 254.748 ms, 185.852 tokens/s/user and 185.617 total during generation, 88.376 wall. 0/25546 host decode steps, 0/96 host prompt samples. Cached 2199168/2285976 IDs (96.20%), all 86808 misses computed once, no preemptions. Active interval totals 20.227 s prefill, 137.034 s decode, exposed gap .002982 ms over 25450 steps, 131.800 s idle. Audit and accounting in snapshot 20261226-134156-db4ecd5fea7/swe2. The new run generated different trajectories. Use the frozen original 83 prompts and 19449 model IDs for paired accuracy comparisons.

* 0b21472cc21, 31.01 s. Exact TP output at all 23 layers, first and last site. 24-call ms on natural inputs / zeros. Original 2.7578/2.7454, hold both shared reads until partial norms 2.6671/2.6619, hold the second only 2.6993/2.6801, send second from opposite processor 2.8111/2.7943, also hold the first 2.7086/2.6963. Alternating worker networks 4:3 2.5484/2.5525. First 60 on NoC0 then rest NoC1 2.4802/2.4756, first 72 2.6184/2.5999. Holding both shared reads on workers 30..83 until norm, and first 60 primary readers on NoC0, 2.4588/2.4689. The first RMS interval improved 12197→4924 cycles, projections 84748→75226. Projected recurrent saving 286.5 µs at 23 layers, exceeding the expected 50–80 µs. Validate the gain with actual token and recurrence dependencies.
* Network assignment estimate .25 h. After routing the first 60 workers send 60×(48+90) + 30×36 = 9360 tiles to NoC0 out of 15120 or 61.9%. Around 56 gives 59.2%. An even split near the measured 60:40 link balance could recover ~2 µs per layer or up to 46 µs per step. Vary the contiguous cut and the spatial pattern. Use all 23 expert sites, 21 repetitions, nonzero then zero inputs.

* T128 split expert estimate .55 h. In five 33c22b0785f replays of d6654 served prompts, 135/149/134/133/147 routed slices in addition to each distinct expert were issued because a 32-row wave overflowed. Mean 139.6 across 23 layers, 1.407 ms minimum extra reads of up and down matrices. Keep the last column resident whenever the same expert begins the next wave. Assign the first column of the next wave to the producer that already owns it and forward its activation to the correct logical column. Retain the down column by withholding its last FIFO retirement. Expected .5–.9 ms net depending on imbalance. Compare both directions independently and together, with full and truncated pages and measured read counts. Keep the same gate, packed rows and down accumulation order.

* db4ecd5fea7 mixed HTTP replay, job 434.08 s, 255.277 s test. All 19449 recorded target IDs across 83 prompts validated in order. Diagnostic teacher forcing uses 19366/19366 host steps. On task 0 turn 8 all 63963136 logits match cold and restored adapters exactly, compared with 58249341 differences before the fix. Top-1 481/488 (98.566%) vs fp32, mean KL .000768415, p95 .00401925. The result validates the prompt-only cache publication fix through the complete server. The serving speed measurements continue to use the device sampler.

* 2f27a3dce1a, 35.01 s. B1 24-call natural ms for contiguous primary worker cuts 48/50/52/54/56/58/60/62/64 with deferral 2.5544/2.4903/2.4740/2.4485/2.4529/2.4501/2.4600/2.4767/2.4560 vs original 2.7551. Second set, contiguous 45/60/65/70 2.6258/2.4558/2.4937/2.5277. Spatial patterns 4:3, columns 6:4, columns 5:5, rows 6:4, rows 5:5 respectively 2.5165/2.5819/2.7819/2.4444/2.7115 vs 2.7509. Best full-row assignment gained 11.4 µs over 60-primary here vs up to 46 µs estimate. All 24 rank results identical. Test best two and 60 on the recurrent path.
* b40b88fe58a, 27.01 s, all outputs exact before and after capture. 128 natural rows with shared reuse, E1/E8/E51 ms 1.63610/1.53211/1.61844→1.63986/1.53732/1.61600 with both routed reuse directions. No savings in slice reads on these three layers. The scheduler assigns whole 32-token pieces to the earliest eligible wave, so repeats need not be consecutive. Identical-row stress reduced both reads 26→23/17/23 but times .63498/.71644/.62142→.62980/.71191/.62487. Leave off.
* db4ecd5fea7 paired control with the entire vocabulary BF16, 434.06 s job, test 256.402 s. Teacher draws on host 83 prefill and 19366/19366 decode, no replayed computation, identical cache hits. Across the 19449 model IDs BF16 and mixed agreed 19420 times (99.851%), mean KL .00010915, p95 .00053037, max .030984. 14 of 29 disagreements were ties in BF16, maximum BF16 margin .25. All 159326208 values in the 2048 retained columns per rank matched exactly. On 488 fp32 targets, BF16 482/488, mean/p95 KL .00074916/.00367399 vs mixed 481/488, .00076841/.00401925. The teacher replay audit verified all 16657 restored pages came from prompt processing (2132096/2224292 cached IDs, 81 hits), as did all 17181 pages of the live SWE2 run.

### Recovery and recurrent expert placement

* Planned session restart at 14:14:33 UTC. The previous job exited cleanly at 14:14:32. No job log or device launch in the next snapshot. Slurm allocation, all four firmware versions, host memory, disk and idle nodes rechecked. No reset indicated. The 1048576-token CPU reference resumed from the checkpoint after layer 19, reporting layer 20 and 351 scored rows at 14:17. No duplicate reference. Requeued the network test, Tau3 and sampler. The user confirmed that GPQA access is available through the normal Hugging Face library. Test that path without inspecting credentials, retaining the original seeded selection.
* 18a07db7675, .01250 h on device. Every one of 16777216 logits identical across all seven recurrent 128-step runs. Median ms 4.83457 baseline. With immediate / deferred shared reads, six complete rows on NoC0 gave 4.55959/4.57421, contiguous cuts at 54 and 60 gave 4.58281/4.56014 and 4.59168/4.56385. Adopt complete rows with immediate shared reads at B1. This avoids an additional semaphore and saved .27498 ms vs .2865 estimated. The marked step's expert total fell 2591.1→2293.3 µs. Verify with all five completed fp32 fixtures, every batch, the served workloads and the fixed comparison prompts. Estimate .42 h validation before short evals.

* f501db147e7 accessed GPQA Diamond using datasets with its ordinary saved-login handling. All ten previously selected record IDs matched. Both 10 and 198 prompt sets frozen before running the first question. Test the latest integrated version 65950df9335 with GPQA-10 and short Pro, then fill in the previously inaccessible GPQA-10 for db4ecd5fea7, d6654d01b53 and 4a44cfa2e4e with the original trial settings. Estimate .25 h per short GPQA including JIT, refine after first smoke.
* Long expert row packing estimate .4 h. ce940c4b019 E1 T1024 with five-worker ring spent 1609584 cycles preparing and sending the up inputs vs 811620 for the dense 256-record stress. At 320 records the difference after normalizing record counts is 594059 cycles, .440 ms per layer. The previous writer overlap trial was slower. Put the 6144 irregular BF16 rows per worker on the weight reader with its own NoC and fill six staging slots before up weights, after up weights, or one wave early before down weights. At 25% hidden, target 2.53 ms per T1024. Preserve FP32 update and record order. Check two layers against eight T128 pieces on all ranks, including identical routing.

* Expert activation exchange estimate .3 h. At E1 T1024 the second exchange took 656230 cycles for 54 waves, 9.00 µs per wave. The initial scatter sends ten 2048 B tiles and the nine ring hops forward at most nine each, 4.31 µs minimum at 32 B/cycle single injection. Two five-worker rings need 20 initial sends and up to 4×18 forwarded tiles for a similar 4.36 µs but save five hop barriers. Target .7 µs/wave or .87 ms over 23 layers at 1024, .95 ms over the two exchanges per wave at 128. Keep completion barriers before signaling. Try caching the neighbor and packet length on the writer, unroll three transfers, then split the ring. Check eight live lengths at T128 and both routing extremes at T1024.

* Served traffic instrumentation estimate .4 h. Packetize each of 23 routed union counts at its producer. Four bytes per layer on the same completion barrier, and 1472 B extra on the existing asynchronous ID readback per decode. At 512 GB/s the device payload adds .003 µs and no extra kernel. Check against full independent per-token routing records at B16. Opt in for diagnostics only pending measurement of wall cost. Count KV reads by the sum of active contexts and state by active users. A low utilization at a long position could be due to many short requests sharing a bucket. Use actual active rows, including the tails of the 16-user sweep and engine speculation.
* Tau3 trial started at 14:20:43 on db4ecd5fea7. First seven completions include five passes, a verifier miss and one empty agent answer on retail/18, with matched history. Preserve transcript and classify the latter separately. The CPU reference resumed at layer 20, took 297.18/182.72 s for 20/21. Estimated completion 03:16 UTC December 27. The CPU scheduler tests admit the 16 near-limit requests serially and peak at two with 131072-token prompts. Estimate 3.72–4.00 h on the full served grid, reserve 4.4 h including setup.

* Evidence tools estimate .22 h. 8bb7acd9a02 checked 104 isolated layers from db4ecd5fea7 plus the 713e9e17892 timing trial. The cold T128 summary now takes its own marker when five distinct served prompts follow. Group markers by benchmark too, since the final T1024 at 1047552 is both the end of a full trajectory and a separate restored-suffix trial. Cross-check restored timing keys and report every restored stage. Measured 0.083 h to this point including the union logger, accounting and tests after 14:26. CPU union check of B1 and a three-live B4 matched direct roofline calculations for both, 7.607623 ms combined. Reload tests passed padding, signed seeds, new ownership, cancellation and compaction.

* Post-attention precision trial estimate .4 h. The independent local perturbation ranking did not predict the effect on later routing. Try a structural constraint instead. Only change layers 43/45/47/49/51 after the last attention, so all KV stays identical. Use BFP8_B up and down, FP32 skip, same mixed head. Saves 5 × 8 × 1260 × 2 × 960 = 96768000 B or .189 ms per B1 step. At a 91-expert prompt, ~2.20 ms of read floor at T128. Earlier E1 savings predict .148 ms decode and 1.85 ms first token before overlap. Restore the exact prefix and check every original fp32 bound without ranking candidates on evaluation data. This remains a diagnostic until accuracy at both long positions, all layer tests and a served advantage are demonstrated. Precision changes that fail any bound are rejected.

* 6a097d70506 cross-checks the gate table. Component tests read 22 distinct passes and 189.88818 tokens/s on db4ecd5fea7, re-scored and verified 2/2 audited Pro short, and independently recovered .61046823 utilization from the real B1 32768 sample on 713e9e17892. A final table requires a single commit across the clean device, validation, serving and evaluator logs. Estimate .15 h, actual .025 h including hooks.
* At 14:35 UTC in the report-only Tau3 trial, the stock text runner used deterministic trial seeds, including the identical seed on malformed-message retries. First residual error retail/18 stopped after one generated ID with the entire preceding conversation restored. First four attempts generated the same sequence at seed 44973. Retail/64 was a stock miss. On a long farewell another simulated user stopped inside apparent reasoning at ID 93 after 46 restored user turns. Keep the unchanged retry protocol and use 95c28b2c010 to record raw IDs on the next run. CPU checks of these first two malformed answers in progress.

### Second Tau3 trial and first full physical grid

* Tau3 db4ecd5fea7 with a4140bf052e at 14:17:53 UTC. Six clients. Cascade 3 served both agent and simulated user, with the same model as greedy judge. The card reports 72.9% and does not name the user. All 20 fixed tasks attempted, 9 passed, 8 missed and 3 incomplete, so the stock harness did not produce a score. Diagnostics only, Wilson 95% intervals. Counting incomplete as misses gives 9/20, 45.0% (25.82–65.79%). Among completed tasks, 9/17, 52.94% (30.96–73.83%). No gate. Server exit 0, evaluator exit 1 after 2218.549 s for the three invalid trials. Actual .616 h board vs .75–1.5 h estimate.
* 2028.616 s evaluation. 550514 generated IDs, active 78.103 tokens/s/user, 310.765 total. Wall 45.229 per slot and 271.374 total. Mean first token 242.39 ms. Cached 24712960/25753318 (95.96%). All 1040358 uncached tokens submitted once. No preemptions. 0/202080 host decode steps and 0/1651 host final prompt samples. Active intervals 259.200 s prefill (12.87% summed share), 1754.388 s decode with 46.765 s overlap, 61.794 s idle. Exposed host gap .05888 ms per step. All 41396 eligible same-speaker histories restored. Stock retries reproduced identical sequences on tasks 7, 10 and 18. No HTTP errors or length stops. Two other conversations exhausted the 200-step budget.
* Retail/18, turn 105, FP32 gave EOS .59791 vs close-thought .32343. Turn 101 had no visible thought. FP32 assigned the closing marker .11180 as runner-up, in the nucleus. Two-thread CPU cost 568.79 s. Retail/87 after 46 user turns, the final thought re-tokenizes to 92 IDs plus one stop for a 93-ID reply. At the candidate position 14943, FP32 gives close-thought .94671 and EOS .05198. Both are inside top-p .95. This supports the plausibility of stopping but does not prove the exact ID path. Last incomplete telecom case under investigation. The next harness retains exact prompt and reply IDs for this check, with stock seed handling, retry counts and deadlines.
* Physical sweep estimate .65 h. The independent 128/4096/32768/131072/1048576 prompts include just one vocabulary read each. A separate pass checks every 1024-token endpoint independently and sums all per-program clocks. Expected full-prompt time ~650 s for each of three passes. Include token-by-token real-route decode at 1 and 16 and 256/512/1024 restored suffixes with repeated end-page restoration, plus five recorded served prompts. Use db4ecd5fea7 for this first full trial, then repeat on the shipping build. Maximum context on the server always includes output tokens.

* db4ecd5fea7 physical job started at 14:55:50. At 32768, all 138 routed experts summed over the 23 layers, 1699537920 B, 3.3194 ms DRAM vs 5.4114 ms measured or 61.34%. With 16 users, 1224 routed experts, 8998429440 B, 17.5751 ms vs 23.8351 or 73.74%. Five served 128/128 client replays, seed 1798290881678920142, measured 90.4261 distinct experts per layer. Compulsory reads 22.6735 ms, 24.1553 ms including duplicate slices. TTFT floor 25.7971 ms vs mean 54.4012 ms (47.42%), decode 3.12357 ms vs 5.26626 (59.31%). Independently, the tier convention yields COMPLETE as above. No use of the all-experts estimate for that measured point.

* Mamba network placement estimate .25 h. db4ecd5fea7 B1 after 32768, 126.14+675.26+132.64 µs on the normalization and first projection over 23 blocks, vs 625.97 µs input weight floor. First 48 of 84 K tiles via NoC0 plus the state and output reads gives ~70% of these bytes on NoC0. Reassign some workers so the complete input/state/output mix is closer to the measured 60:40. At 5.505 MB output weights, 383→450 GB/s would save 2.14 µs per layer or 49 µs in isolation, but its observed tail is only 41.245 µs total. Vary the split of the 84 K tiles themselves too. Target 50 µs net. Require bitwise equality on the same 128 recurrent steps.

* Contiguous ring packets estimate .24 h. Group the 90 tiles into ten adjacent nine-tile ranges, rotate the first scatter by worker and forward each range intact. At nine tiles per sender, 9 hops × 8 fewer issue sequences × 8 instructions ≈ .43 µs at single issue before extra packetization. With about 1200 exchanges at either width, target .5 ms at T128 or T1024. Try fixed ranges and balanced ranges for the smaller widths. Also test two rings of five workers. The new addresses are used only to exchange full BF16 tiles and preserve the original reduction order. Compare every output to the original interleaved ring at all four shared tail sizes plus T1024 homogeneous and natural inputs.

* The first physical pass reached 1048576 tokens at 15:10 UTC. db4ecd5fea7 measured 698.571 s with a vocabulary projection at every chunk for exact checks. B1 after the full maximum, 9.4143 ms DRAM vs 13.1038 ms or 71.84%. B16 after a shared prefix with final private pages, 112.2299 vs 140.8793 ms or 79.66%. The last 1024 tokens cost 1203.33 ms, 1068.29 in attention mixers, matching the standalone 178.146 ms x 6 within .06%. The newer 65950df9335 is expected to save about 108 ms on this final chunk by overlapping QK and exponentials.
* Shared expert group estimate .40 h. Each of the last four T128 waves issues an 84- and a 30-tile ring exchange including all 100 workers, though only 30 need the former. At 9 and ~6 µs each there is a 60 µs exchange budget per layer. At ideal L1 bandwidth 32 B/cycle, receiving 4 × 84 tiles takes 15.93 µs, sending 84 × 4 from each of 30 intermediate workers takes another 15.93 µs. Buffer their four adjacent outputs in 8 KiB per worker, pull one or two at a time and skip the multiply by unit gates. Try rotating direct input pulls or sends. Expected .30–.55 ms over 23 layers, extrapolating 13–24 µs saving per layer. Compare every rank to the original at eight valid lengths. Use the pre-existing late tail scatter on incomplete pages, discarding unused rows.

* Early output projection estimate .25 h. On 5cc78879f88 T128 each Mamba post spends ~8844 clocks or 6.55 µs projecting four rows then 83k cycles on TP delivery. Publish tiles on CB6 as soon as their 32 K tiles are consumed. Preserve the 4-row contiguous buffer layout, use a cumulative wait for each partial group and defer every CB6 retirement through the transfer of the last row. Three quarters of 6.55 µs on 29 layers is .143 ms overlap at best. Expect .08–.12 ms with individual or paired publication. Keep the existing deeper projection pipeline from T256 on. Check all four ranks with FP32 residuals, including the first embedding residual.

* db4ecd5fea7 cold with one final vocabulary projection, final output matched the corresponding endpoint in the growing trajectory. 4096/32768/131072/1048576 tokens took .583464/4.952606/26.107926/683.407674 s, FPU utilization 7.18/8.30/10.28/14.52%. Original T128 wall including logit copy 64.048 ms, but marked kernels total 42.419 ms. Investigate that ~21.63 ms difference with a synchronized timer just before logit inspection. Estimate .12 h. Preserve inclusive times, charge the queue and input upload to the device measurement, check all 131072 output values and report both intervals. This is independent of the sampled HTTP measurement.
* Five 128/128 clients on db4ecd5fea7, wall start to adapter invocation 6.922/9.222/11.885/6.569/7.780 ms, adapter to first SSE token after forward completion 2.093/2.290/2.123/2.819/2.076 ms. Mean adapter 43.634, HTTP total 54.401. The request at 61.248 also had the largest time to adapter and longest measured adapter time. Concurrent CPU reference activity. Inspect using the same point seed with no unrelated load from this run on the shipping trial.

### Full physical trial and second integrated replay

* [Every stage at every endpoint, db4ecd5fea7](measurements/db4ecd5fea7.md), 20261226-145550-db4ecd5fea7. The third pass validated every 1024-token endpoint, all 1024 chunks matched, and the job exited cleanly at 15:34:37 UTC after 2326.382 s or .646 h against .65 h estimated. The maximum-context prompt spent 550.844 s in attention mixers, 461.992 s above the FPU floor. Expert layers cost 87.262 s, 80.605 s above. Attention and expert improvements remain the highest-value long and short prefill changes respectively. At 1048576 the decode comparison includes physical KV and a guard write for the one extra diagnostic token. No extension of server context. Performance trajectories and reference-accuracy trajectories are separate.
* On the last incomplete Tau3 task, telecom, record 1231 with 32031 prompt IDs and 178 retokenized thought IDs, FP32 predicted ID 13 with probability .941389 and EOS (11) with .058528. Both lie in the nucleus. No conclusive causal evidence without the sampled token IDs. Keep stock handling of invalid replies, unchanged sampler and the diagnostic logging in 95c28b2c010.
* Candidate 65950df9335 adapter replay started at 15:34:37 UTC. Estimate .07 h for comparison with the five saved d6654d01b53 fixtures, per-layer and batch tests, .03 h for live intermediate buckets. Also queued 85c7df926ca contiguous relays, 4ba23e660ea shared groups and 637bf7b8f26 output projection granularity. Non-device compiler checks passed both shared group widths and both projection granules.

* 65950df9335, snapshot 20261226-153437, 205.036 s or .0570 h. Exact match to all 508559360 saved logits, cold and restored. Short 124/128 mean/p95 KL .0091844/.0172588, agent 471/479 .0151186/.0195624, 32768 353/358 .0023132/.0008259. Diagnostic Pro cropped and full turn 472/488 and 481/488. All bounds met. All 104 prompt/decode layer checks, worst branch PCC .9997141 and relative L2 .0239900 (E22), worst residual PCC .9999567 (attention). Active and padded batch comparisons passed.
* 20261226-153802-65950df9335 bucket comparison 154.026 s or .0428 h. All 119275520 logits and 840 seeded draws matched at 4096 and 32768. At 32768, for 2 through 8 live users, B16 median ms 9.099/10.708/11.982/13.378/14.522/15.602/16.577 vs 7.740/9.585/10.932/12.499/13.686/14.982/16.005 in the smallest of widths 2/4/6/8. Savings .572–1.359 ms. All seven 4096 comparisons also faster, .543–1.332 ms. Keep all widths.
* Served suite 20261226-154037-65950df9335 estimate .4 h. Compare the five 128/128 requests at the same prompt seed 1798290881678920142, then verify cold and cached sequences, mixed deadlines, all API parameters and staggered equivalence. Use this point for a matching route replay in a shorter physical comparison. Expect at least .27 ms per B1 decode from MoE scheduling. No additional acceleration assumed for the 128-token prompt. The long-prompt model savings measured at 1M from row overlap imply ~54 s per whole prompt before other improvements. Estimate .07 h to validate the 131072-token prefix including JIT and summing every program again.

### First served validation of 65950df9335

* 20261226-154037, 1065.156 s or .296 h against .4 h estimate. Exact prompt seed. HTTP first token 44.436 ms average, min/max 43.776/45.121. 212.911 tokens/s per user and total. 4.696793 ms per generated token after first vs 3.12357 DRAM, 66.50%. Same prompt IDs and identical arithmetic, observed reductions 54.401→44.436 ms and 5.266→4.697 ms compared with db4ecd5fea7. The adapter averaged 41.062 vs 43.634 ms with the CPU reference active both times. The other 7.393 ms of TTFT reduction came from outside the adapter. Under the separate COMPLETE convention 61.36% of 346.9904 tokens/s, 63.45% relative to 28.1946 ms, both above 50%. All 635 measured decode steps on device.
* Warm cache test 4225 tokens took 21.281 ms vs cold 608.769 ms to first token, 16 concurrent repetitions and all eight independent seeded extensions passed, host 0/216. Mixed waves with 16 active users at the instant of submission, originally equal / staggered durations. Original per-user decode 52.218/42.667 tokens/s, aggregate 812.444/643.276, lowest 51.740/41.660. Incoming cold 32768 TTFT 24.041/15.994 s includes admission wait 19.119/9.281 s measured up to first finish. During admission only a few tokens remained for original clients in the equal test. Across all who were still active the minimum was 15.09/14.00 tokens/s respectively while the prefill was pending. No preemptions, host decode 0/2185. The 17th user waits for an active slot under the 16-user shipping limit.
* 22/22 API tests passed in 365.68 s. No failures to classify. Thinking disabled on each API test request only. Host decode 8890/13955. Chat, cache, point, mixed and probe combined used 0/40766 host steps including warmup. Default thinking on the server. The staggered trial matched all 26720 greedy IDs against prior build, solo and independent generator, plus the two 192-ID extensions. The full event check recorded 46 host and 186 device prompt draws, 127 intermediate events, 144578 tokens computed, none recomputed and 150400 restored.
* The first GPQA-10 and short Pro trial began at 15:58:22. Same build and ordinary shipping launch, harness f501db147e7. Estimate .25 h + .15 h. Launch all ten GPQA prompts concurrently. Keep the frozen shuffled options, default thinking, one reply each and 65536-token completion cap. Follow with the two Pro tasks in the same server.

### Short evals on 65950df9335 and transfer probes

* Snapshot 20261226-155822, 981.208 s or .273 h with server startup vs .4 estimated. gates.validate_suite independently verified both audited counts and task sets. Details in [the harness audit](evals/README.md). API and speed point used the same candidate, thinking disabled only on API parameter requests.
* GPQA-10, 9/10 with 95% Wilson interval 59.58–98.21%. All natural stops with valid answer lines, one wrong option. No score flags or preemptions. First token .565157 s, 95.516 tokens/s/user, 330.766 active total, 330.277 wall. 172795 generated IDs, 1959 fresh inputs. 0/63136 decode steps on host over 523.181 s. The gate remains unmeasured at 198 questions. No decision on an optimization from short scores. Extrapolating 17279.5 tokens per answer to 198, expect 3.42M generated. At 14 slots and 450–670 active tokens/s, budget 1.5–2.4 h including startup and tail. Use the exact same grader, sampling, prompt hashes and 65536 cap, with all 198 questions in fixed seeded order.
* Short Pro 2/2 raw and audited, 95% Wilson 34.24–100%. Both verified independently in fresh containers. OpenLibrary 59/59, Vuls 60/60. No external fix retrieval. The former changed its own expected data while debugging then restored it. Its submitted patch changed the parser only. First token .265815 s, 195.545 tokens/s/user and 195.408 active total, 102.966 wall, 27932 generated IDs. 2393088/2482067 prompt IDs cached. Host decode 0/27932. No preemptions over 271.274 s.

* 166391ec561, 34.007 s. Exact T1024 vs eight T128 pieces on all four ranks. E1/E8 in ms for original, reader prepares before up, after up, and one step ahead. With varied rows 3.31344/3.39195, 3.33771/3.34374, 3.55411/3.58629, 3.23876/3.31052. Identical rows 1.96098/1.96083, 1.98693/1.97033, 1.97324/1.97397, 1.97567/1.97993. First exchange across all waves with the one-step lead dropped from 1612790 to 1456897 clocks in E1 and 1528392 to 1395396 in E8. Projects to 1.80 ms saved per T1024 for varied rows vs 2.53 estimated.
* 09f75e38f89, 52.012 s. Horizontal relay trials with the same data, plus T128 and seven truncated lengths. T1024 E1/E8 original 3.31642/3.39348 ms, cached packet state 3.30310/3.37757, unroll three 3.30169/3.37147, split into two rings 3.52251/3.60466. Unrolling saves .422 ms vs .87 expected. T128 E1/E8/E51 1.63369/1.52875/1.61010 to 1.62765/1.52120/1.60928, projected .110 ms vs .95 expected, both half-rings slower here as well. All exact. Keep the ten-worker ring. Compare with contiguous transfers before choosing a candidate.
* Joint T1024 experiment estimate .12 h. The gains from packing on the reader and using stateful packets add to 2.22 ms over 23 layers if independent. Compare with and without the packet change on five distinct layers, including the shared-heavy stress. Then measure the complete model.

* d8af9ab2355, 126.021 s. At 4096 with real state, B1 4.70469 ms vs 3.14738 floor, 66.90%. B16 20.50353 vs 15.48783 ms or 75.54%. Every union count from the asynchronous layout matched full route traces on all four ranks on four passes with 16 active rows. Estimate .28 h for an instrumented server sweep through 131072 and both mixed waves. The extra readback is diagnostic. Validate the live-row and total KV counts and report submission overhead against the same prompt seed.
* dc8a1160b03 started at 16:20:42. Test BFP8_B on expert projections only beyond the last KV-producing layer. Require every full-sequence and bucket limit.

* dc8a1160b03, .0595 h device. Short 124/128 KL mean/p95 .0074504/.0169680, agent 470/479 .0154208/.0195590, 32768 354/358 .0024776/.0007621. Worst position bucket p95 .0772614 vs .085 limit. Top-1 changes 0, −1, +1. Cropped/full Pro 473/488 and 481/488, .0035450/.0128009 and .0007795/.0038069. Cold and cache exact, 104 layers passed along with batch checks. The tail change is provisionally eligible for further tests. A precision change needs a new same-precision greedy control, plus a cross-precision teacher comparison and independent fp32 checks. Retain the BF16 expert control until maximum-context accuracy and the actual served gain are known.
* Overlap last five expert pairs on B2–16, estimate .22 h. Those five pairs are ready before routing but their smaller block format still takes a separate path. At BFP8_B, 5 × 2 × 1260 × 2 × 1088 bytes or 53.55 µs in total could be overlapped. Expect 30 µs. Reuse the active-row shared schedule with separate BF16 router weights, BFP8_B up and down buffers, explicit format changes and exactly the existing multiply-add order. Test all 23 expert sites, including full, partial, shuffled and completely empty batches. Recheck the original shared path. In parallel, 65950df9335 issued the archived HTTP trajectory at 16:24:17.

* 20261226-162417-65950df9335 exact HTTP teacher diagnostic, 427.070 s. Complete 83-turn comparison, 246.240 s across 19449 positions including 19366 forced host decode steps. Zero differences vs db4ecd5fea7 in all 131072 columns of every logit row. Of those, 63963136 through the full Pro turn matched the adapter, top 481/488, mean/p95 KL .000768415/.00401925 against fp32. Original BF16 vocabulary paired replay started at 16:31:24. Interim 198-question trial queued with 65950df9335 and harness d3996274d7d after the real-prefix comparisons.
* Served evidence estimate .22 h. Combine the five warm point observations, the schedule for 1 and 16 clients and both mixed waves. At near-limit lengths input plus requested output exceeds the configured maximum. Record the rejection condition at the requested length, the legal 1048448+128 alternative and the single-user 1048575+1 endpoint. Validate both aggregate rates and live row counts from the actual logs. Use the per-layer tile sizes emitted with the physical sweep for both mixed precision choices.

* serving.grid verified both past point and mixed runs. The same five-point aggregation reproduces 189.888 and 212.911 tokens/s with zero host steps among 635 each. On db4ecd5fea7 matching route replay, 90.4261 experts/layer, 22.674 ms weight floor plus 3.124 ms decode vs 54.401 ms observed. On 65950df9335, 43.776–45.121 ms individual TTFT. Synchronized and staggered arrivals respectively waited 19.119 and 9.281 s for a slot then 4.922 and 6.713 s. Minimum existing user rates from slot release to new first token were 15.090 and 14.002 tokens/s. No host samples in 1156 and 1029 steps.

* Expert ring completion estimate .26 h. The 166391ec561 final sync segment for 43 dense waves cost 59940 cycles, ~1.033 µs/wave. Two more rendezvous per wave separate completed ring receives from the local up and down matmuls. At 54 waves × 23 layers the potential saving from these is ~2.56 ms per T1024 or .95 ms for 20 waves at T128. Expect half, allowing for inter-worker skew and DRAM overlap. Each hop is acknowledged before signaling. The last received count proves local completion. Keep the barriers between aliased up and down input lifetimes, between semaphore reuses and before reading newly scattered data. Check each direction separately and together, including short final waves, repeated tokens and both ends of the layer list.

* 20261226-163124-65950df9335 original BF16 vocabulary control, 426.098 s. On 19449 forced HTTP IDs, 19420 top-1 winners agree with the mixed vocabulary. 14 of the 29 differences are ties, largest winning margin .25 in the control. Mean/p95/max KL .00010915/.00053037/.03098437, and all 2048 protected columns per rank are identical. On the 488 model-written Pro turn positions vs original fp32, BF16 top-1 482/488 and KL .00074916/.00367399. Mixed top-1 481/488 and KL .00076842/.00401925. Both within bounds. No change in the decision to retain the mixed head.
* f0d5b1d131a queued the two ring waits together and separately. The shared storage between CB2 and CB5 rules out removing the two product retirement barriers.

* b3b280dd4f4 recurrent placement, 65.015 s, all 13 configurations agreed on all 16777216 logits. Control 4.53458 ms. At 0/12/24/36 input K tiles on writer, ms with 4:3 interleaved reader assignment 4.51666/4.50905/4.52929/4.56498, contiguous 48 workers 4.59306/4.58678/4.58658/4.64362, contiguous 60 workers 4.51508/4.51238/4.51934/4.55049. Use 4:3 and 12 tiles on B1 for integration. Marked Mamba 1569.66→1535.39 µs. Net 25.53 µs vs 50 expected.

* ab1dfa2d42f packed independent prompts, 126.025 s. All 9,175,040 logits and 1,120,059,392 bytes of state matched serial prefill including seeded continuations. T128 B2/B4/B8 86.602/173.761/346.385→63.700/90.700/135.316 ms. Include in the next server trial.
* 85c7df926ca, 50.012 s, exact, reject contiguous ring packets. E1/8 at T128 1.63077/1.52639 ms baseline, nine tiles 1.64837/1.56778, balanced 1.63613/1.55814, two half rings 1.76104/1.75051. T1024 3.31478/3.39140, 3.36256/3.44789, 3.36735/3.44910, 3.65252/3.73120. No .5 ms saving.
* 4ba23e660ea, 23.004 s, exact. Grouping the shared projections and pulling their activations hurt E1/8/51 from 1.63205/1.52962/1.61059 to 1.72517/1.61483/1.69605 ms, pairing those pulls 1.73933/1.62664/1.71473, pushing the input 1.68651/1.57747/1.66466. All slower on identical tokens too. Reject, ~1.2 ms slower at best vs .30–.55 ms expected gain.
* 637bf7b8f26, 19.003 s, exact. T128 Mamba output µs default 94.699, one tile as soon as ready 87.448, two 90.059, four again 95.381. With embedding 94.050/87.909/89.801/93.945. Attention output 94.853/87.308/89.686/94.700. Projected 23×7.251+6×7.545 = 212 µs vs 80–120 expected, exceeding isolated compute overlap. One tile default for T128. Keep the grouped pipeline for longer lengths.
* Try independent expert row lists on T128. Estimate .45 h. Four scheduler workers need ~31 waves to fit the union of activated rows in 32 slots at each wave. Separate ascending lists pack ~90 routed experts plus 8 shared records and any overflows into ~17 waves. At 60 µs/wave from T1024 and ~115 µs startup, predict 1.135 ms/layer vs ~1.58. DRAM limits this to at least .927 ms for 92 experts, assuming perfect reuse. Target 5–9 ms overall. Test each shortened tail including 1 token with untouched rows required to remain equal as well. Use only if exact, including accumulation order and TP.

### Physical prefixes on 65950df9335

* 7d83c6734a6 queued the independent row grouping experiment. The original T128 and all three alternative transfers will run on eight live lengths and two input distributions. Separate histogram lists honor the final page boundary and keep empty workers in every synchronization.
* Physical sweep at 20261226-164526. The actual 128/128 prompts from 20261226-154037 yielded 25.7971 ms first-token floor, 58.05% of observed. At B1 32768, 65.56% of peak from 1699537920 bytes in 5.0632 ms vs 5.4114 ms before. No precision change in this comparison.

* [Full development sweep at 65950df9335](measurements/65950df9335.md), 236.042 s. Measured with real prefixes through 131072. B1/16 5.0632/23.4368 ms at 32768 vs 5.4114/23.8351 earlier. The 23 expert programs at B1 fell 2623.46→2306.39 µs. At the same batch and length, attention costs 908.42 µs vs a 341.82 µs floor. T131072 improved 26.108→24.817 s, 10.82% FPU utilization. The default temperature and top-p sampling settings did not change.
* QKV placement estimate .35 h. With 4096 cached at B1, norm, gather and QKV take 93.72 + 130.30 µs, rising to 113.43 + 229.50 at 32768. Compulsory input read time across six layers is 80.64 µs. Up to 56 workers without a QKV column start pulling KV immediately, contending with just 40 workers reading QKV. Shard the 84 K tiles like the Mamba projection, and vary the fraction of workers per network. Expect to recover a third of the 118.91 µs context-dependent increase, ~40 µs at 32768, and 15 µs at short contexts. Check the same TP outputs at six lengths through 131072. Preserve page coverage, append ordering and the attention reduction tree.

* 7fd98f9d714 queued the 12 paired QKV schedules on contexts 127, 4096, 32767, 32768, 65536, 131072 with identical random physical pages. The shared input weight macro is now DUAL_INPUT_K and disabled for attention outside the study.
* 20261226-164922-db4ecd5fea7 with f501db147e7. The missing short GPQA now completed. Validated independently by gates.validate_suite. 9/10 (95% Wilson 59.58–98.21%), 207089 generated tokens from 1959 prompt tokens, 591.819 s (775.192 with startup). 86.047 t/s/user, 350.399 active total, 349.920 wall throughput, .490941 s TTFT. 0/56259 host steps, zero preemptions. No effect on selection.
* 2942d830be5, 33.007 s. Exact results on every chip and after repeated trace across five layers, two routing distributions and three schedules vs eight individual calls. Median per layer averaged across E1, E8, E22, E43 and E51 scaled to 23 layers, ms for varied / identical rows. Original 76.171/45.078, prepare next input wave on reader 74.269/45.474, also packet state reuse and unroll three 73.999/45.123. Gain 2.172 ms on varied rows vs 2.22 expected. Regresses .045 ms for all identical rows. Use both together at T1024 and packet setting 2 on T128 pending the complete replay. Leave 256 and 512 alone until measured.

* 845e86d6bb7, 89.016 s. The production exponential passed a 409600-value test with maximum relative error 7.4352e-8 and no BF16 differences. A separate degree-five experiment failed the original 1e-6 check at .195168 with 394652 BF16 changes. It is disabled. Device closed normally. Subsequent variants need independent trials with the original checks. d8af9ab2355 began its routed HTTP sweep at 17:04:20.
* T1024 input scatter estimate .38 h. E1, 54 waves, all first exchanges 1456897 cycles (20.0 µs/wave), all up waits 404665 (5.55 µs/wave). Each source sends 18×2048 B to half-row owners before the four local hops. A 32 B/cycle sender spends at least 1,152 cycles on this first phase, then all cores wait for a grid barrier. Stage each worker's incoming 17 or fewer tiles in the retired 12 FP32 tile RMS buffer while up or down runs, using the product retirement barrier to also cover this scatter. The first local copy of 17 tiles overlaps four hops. Aim to hide 1.5–2.5 µs/wave, ~2–3 ms per 1024. No added L1 storage. Compare five layers, two token distributions, marked and unmarked output on every chip.

* ea4a751e02a queued both early-scatter schedules. For a check of the final build and settings, estimate .15 h. Save the effective vLLM switches and model adapter at server startup and explicitly check for model overrides, separately from result measurements. The profiler counters need to be the same for served speed and evaluations. Checkpoint, chat options, token cap, mesh and server class will come from the actual launch. No work in the request path.

* 78dbfde33a9. The CPU-only argument test parsed the exact launch command and rejected a deliberate model override. All future gate launches require identical server arguments, class, mesh and event counters. The check keeps the original pass marks.
* Served timing verification estimate .12 h. In the running 131072-token trial, HTTP delivered 128 IDs at 112 distinct times, with 620.1 ms in the apparent decode interval vs 751.8 ms at the server. This would overstate generation speed if interpreted as device performance. Preserve the raw HTTP client gate definition. Report engine counters alongside every point, counting duplicate ID timestamps, and total throughput over client wall time including prefill.

### Serving diagnostic d8af9ab2355

* [HTTP, vLLM and routed traffic](measurements/d8af9ab2355.md) with 23 measured expert counts and live KV totals per step, .219 h including startup vs .28 h estimate. No preemptions. No host sampling in 5309 measured steps or 127 warmup or 2185 mixed steps. All dispatched counts agree with delivered intervals. The diagnostic point was 212.477 t/s and 47.985 ms, vs 212.911 t/s and 44.436 ms on 65950df9335. Adapter 41.537 vs 41.062 ms. Mixed synchronized/staggered minimum for incumbent users while the prompt was running was 15.246/14.191 t/s. The extra readback is unnecessary for generation and stays off in ordinary runs.
* B16 offered at length 128/4096/32768/131072 had peak concurrent decoders 16/11/2/1. Mean engine queue times .176/5.091/40.718/193.955 s. B1 at 131072, vLLM generation 168.937 t/s vs 204.797 apparent HTTP with 16 coalesced IDs. vLLM includes the full prompt IDs in the first event. The tokenizer alone took 85.244 ms to start a 131072-token decode on a CPU replay. Do not clip tokenizer input, a <.35% total prompt gain with a risk of text changes. A 1M streamed client loopback spent 1515 ms scanning partial lines vs 6 ms using HTTP chunks. Preserve every response and the client clock and fix the client's redundant scanning. Keep reporting both times.
* Candidate integration estimate .30 h before the accuracy and served trials. Known wins vs 65950df9335 are 25.5 µs B1 Mamba, ~.21 ms T128 output and ~2.17 ms at T1024 for expert transfers. The sampler modes and TP settings need independent and joint checks. Measure one combined set with the same numerical settings before considering the post-attention BFP8_B change.

* 2469fe42a4a, 204.035 s. Joint sampler and TP readback trial exact across 160169984 active logits and 4992 draws on every chip. B1/2/4/6/8/16 paired savings in µs were 26/107/203/155/191/265 at 4096 and 37/123/207/158/155/279 at 32768. Include readback and fast sampling, dropping group maxima at B1/2/4 following the isolated draw study. See [serving](serving/README.md) for the breakdown.
* 32447b0de75, 142.029 s. The single-packet path saved .925 µs on a recurrent step, ~21.3 µs across Mamba. Dual input projection setting 7 saved 7.913/8.527 µs for Mamba/attention at T128, 71.678/78.572 at T1024. Projected .23 ms and 2.12 ms. Exact in isolation. See [reference](reference/README.md).
* 7e453b5b89d isolated shared expert reads, 121.022 s, all outputs exact. All compressed B6 5.3946→5.4974 ms, B16 9.2899→9.5204 ms over 24 expert programs. With five compressed layers B16 14.4135→14.1514, but 19 programs in that comparison use BF16 weights. The BF16 optimization is already on. The all-compressed trial isolates the incremental cost more closely, about 48 µs lost over five layers vs 30 µs expected saving. Leave compressed shared prefetch off. The diagnostic union counter requires shared prefetch and stays off in the shipping configuration.
* Integrated BF16-expert candidate 4fd3de21cf2. Set CASCADE_PACK_PROMPTS=1, CASCADE_TP_READBACK=1, CASCADE_FAST_SAMPLER=1, CASCADE_MAMBA_PACKET=1 and CASCADE_PROMPT_DUAL=7. Same seed 1798290881678920142 for warm points. Expect ~.08 ms saved B1 vs 65950df9335 and ~.55 ms TTFT excluding any concurrency benefit. Estimate .075 h adapter accuracy and isolated layers, .43 h HTTP validation including API, .40 h short evals and .12 h replay. No untested optimization enters this cut. The dual-projection and grouped transfer changes still require exact end-to-end tests.

### First GPQA Diamond and BF16 control

* 20261226-172516-7e453b5b89d BF16 experts, 159.027 s or .0442 h. At 4096, B1 4.7023 ms (66.93%), B16 20.5078 (75.52%). At 32768, B1 5.0162 (66.17%), B16 23.2736 (75.51%). Standalone 128/4096/32768 with final logits .046098/.542292/4.722551 s or 2.83/7.73/8.70% FPU utilization. This is the matching precision control for the five-layer BFP8_B trial. It precedes the combined 4fd3de21cf2 trial.
* 20261226-172756-65950df9335 with harness d3996274d7d started at 17:27:56. Estimate 1.5–2.4 h for the full 198-question default reasoning run including startup. The 14 concurrent clients allow the 65536-token per-problem output cap without shrinking the context of the server. Keep the scored list fixed, do not stop on intermediate accuracy. The release run will use the selected final build with the same task order.

* **Missed**. 20261226-172756-65950df9335, 152/198 (76.77%, 95% Wilson 70.41–82.11) vs 84.8% on the card. Seven fewer than the required 159. Nine capped with no final answer, three other answer-format failures, 34 wrong matching choices. Verification retained every task and the same answer order. One capped response flagged for repetition, four other responses for review. Keep the cap, prompt and grader fixed pending evidence of a difference from the card. Do not select speed or precision by task outcomes. Audit and quantitative fp32 diagnosis estimate .55 h plus the reference calculation.
* 5382.087 s including startup, 5190.967 s measured wall, 2994400 generated IDs, 48163 uncached inputs, no replay or preemption. Host samples 0/244265 steps. TTFT .185684 s, 44.263 t/s/user and 579.412 active total, 576.848 including waits. The job used 14 clients at temperature 1, top-p .95 and default thinking. The card does not specify the GPQA wrapper, answer extraction, prompt or output budget. See [the eval records](evals/README.md) for remaining differences.
* The #143 user prompt contains a Unicode line separator, which broke an ad hoc text scanner. Evaluation already uses physical JSON lines. 31f2bf93cf1 and e0faf4824fe fixed secondary readers with tests for all three non-LF Unicode separators. The other post-run defect affected gates.validate_suite with flags. In-memory tuples had been serialized to arrays. 1179e17b150 emits lists in memory and on disk, retaining all flags. Recomputed the identical full saved object from all 198 task records, with all original checks.
* At 18:19 UTC the resumed CPU calculation saved layer 26. Through layer 32 at 18:48. Two quadratic attention layers remain.

* f0d5b1d131a, 71.022 s all exact. T128 E1/8/51 ms originally 1.63272/1.52793/1.60900, no extra up/down local waits 1.62806/1.52117/1.60556. Projected .114 ms. T1024 E1/8/22/43/51 originally 3.23975/3.30929/3.17492/3.20850/3.21535, both local completions 3.14155/3.20675/3.07697/3.10459/3.12656. ~2.26 ms model gain vs 1.28 expected, promising enough for inclusion in the next integrated prompts. Preserve both product retirement barriers.
* 7d83c6734a6 failed to compile at 18:58:56, 9.003 s. The new single-page independent packing had a four-block layout in the dataflow program but the compute variant only supported 8/16/32. No alternative output was produced. TT_THROW triggered allocation and open-device checks, reset and the 60 s delay in job.py. Estimate .09 h to introduce an explicit single-page mode in both compute and dataflow with additional shape requirements. Run the original eight lengths and homogeneous comparison unmodified.

### Diamond follow-up protocol and precision comparison

The 65536-token cap was a harness choice. [The card](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B/blob/382ac0c782af4bf77e1648df08cbfd219b99dcf1/README.md) omits the cap. [NVIDIA's Cascade 2 paper, Appendix A, p. 21](https://arxiv.org/pdf/2603.19220#page=21) uses 128K on GPQA at the same temperature and top-p. This is a predecessor and leaves uncertainty about the exact setup. Given this evidence and nine truncations, use 131072 output IDs per question on the next protocol, seven clients to allow the full budget and the prompt per client. Apply to all 198 and the matching ten-task subset on the final system. No selection by score, no change to the answers, permutations, task list, parsing, seeds or checks. The earlier 152/198 remains a miss. Estimate 2.4–3.4 h. Older queued short controls use 65536.

At 19:01:35, 3fcd0c531f7 started a CPU precision diagnostic on reconstructed text for the four-ID repetition at index 16164 of #95 and the reasoning close at 54002 of #31. Estimate 1.5–2.5 h plus .13 h adapter. Reconstructed text roundtrips. Token count differs by one on #95, so use as a diagnostic on the specified IDs, with no claim of reproducing the original random draws. Record raw IDs going forward. The U+2028 separator noted above was in question 143's input. Its prompt digest matched.

* 7fd98f9d714, 44.010 s. All 78 paired traces and stamped attention outputs agree across TP. At positions 127/4096/32767/32768/65536/131072 the second control (µs/layer) gave 71.810/99.589/150.917/151.061/205.239/275.501. Using 60 contiguous readers and 24 of 84 K tiles on the opposite NoC gave 68.192/94.491/140.961/141.831/186.282/264.355. Projected gains 21.7/30.6/59.7/55.4/113.7/66.9 µs vs 15 short and 40 at 32768 expected. Interleaving the reader assignments regressed at every length. Use 60:40 for the next joint trial. Keep explicit controls in the test.
* Follow-up splitting estimate .14 h. The 40 input projection workers have assignment 40:0. There are 96 KV workers at 60:36, with the leading 40 on the same read network. Sweep the transition around 40, 50 and 60, compare 70 and 80. The 18.96 µs/layer benefit at 65536 vs 9.23 at 32768 suggests scope to reduce long-page imbalance. Target another 2–5 µs per layer at 32768, 5–10 at longer lengths. Include the final one-million position on this run.
* 16ceb039dc5. Padded prompt groups passed 22,937,600 logit and 5,600,296,960 cache byte comparisons. B3/B5/B6/B7 estimated savings for a group in ms 15.57/−1.95/17.54/61.04. Enable for B3, B6 and B7 only in the joint trial.

* 085a6dc37ff selected 60:40 readers with 24 late K tiles for single-user attention and removed the two redundant barriers after exchange at 128 and 1024. Sweep queued at fixed placement across seven contexts.
* Down-projection overlap estimate .39 h. E1 T1024 with local ring completion took 998898 cycles on down and 322141 on the last barrier over 54 waves and 320 records. The 43-wave identical-row control took 364302 and 105401 cycles. The difference after scaling by record count is 733910 cycles or 12.50 ms across all experts. Currently two consecutive slices overlap gathering only within a single expert. For two unrelated sets of 24 out of 1024 rows the chance of no intersection is ~56%. If half of the 130 expert switches are disjoint, at ~1300 cycles per early gather the opportunity is 1.44 ms. Preparing the first accumulation tile during each up product could save another 1.20 ms. Test independently and together, maintaining the accumulator order and checking original output bits for every row. Keep current and following prefix only, no additional L1 allocation.

* c8e02fb852c offline SFPI passed three configurations. 400000 host comparisons of the actual compiled intersection predicate over ordered lists 1–32 long from domains 128/256/512/1024, both directions, agreed with independent set intersections. Queued all four variants at T1024.
* Router ranking estimate .60 h. At E1 the T1024 normalization and routing took 375997 clocks per layer. Each lane scores 128 experts for 16 rows. The current insertion shifts key, ID and weight, and converts both score and bias. Measured across the original 2944 correction values, the largest difference within a layer is .0800. A positive Q24 sigmoid plus that relative correction fits in 25 bits. Append seven bits of descending tie priority, prepack the correction into an unused row, and sort six unsigned keys in registers. Recover raw scores by exact subtraction. At five saved instructions per candidate and 16 × 128 candidates, the maximum from this part alone is .174 ms across 23 layers. Removing spills and dependent moves could save 20% of ranking at T1024, .65–1.28 ms. At B16 target 2 µs per layer (.046 ms) of the .587 ms selection. Test ties and full-range scores against the old integer routine. Require every rank to match through projection.

* Packed ranking host validation. Compiled the device function for the host with the original Q24 conversion. Both the one-tile four-way merge and four-tile scalar route passed 110592 cases with all 23 checkpoint bias vectors and four synthetic ones. Compared six IDs in strict order and six uncorrected Q24 values to stable sorting. Included zero, one, .5, grouped ties, random exponents and uniform values. The new priority row is distinct from the original correction row. SFPI compiled the three prompt schedules and both split ranking variants. The formatter sorted imports and wrapped a comprehension during the first commit check.

### Development run queue, 19:24 UTC

* 20261226-190416-d6654d01b53 with harness f501db147e7, first fixed ten-task GPQA for this previous serving build. 8/10, Wilson 95% 49.02–94.33%. 1181.36 s all-in and 1056.14 s eval, temperature 1, top-p .95, ten users, 65536 output cap, 1959 uncached prompt and 223704 generated IDs. Mean TTFT .50315 s, active per user 60.991 t/s, total active 211.974, wall throughput 211.813. Host 0/65538 decode steps, no preemptions. Independent gate validation recomputed all results. The earlier queued control at 4a44cfa2e4e also keeps the old harness for comparability.
* As of 19:24 the CPU max-context reference remains on attention layer 33. The 4fd3de21cf2 exact comparison against five available fixtures is queued ahead of the matching compressed-expert sweep. ecc4466a4eb has a separate paired test of compact ranking with no precision changes. Prepare a joint serving candidate after these results and the length-specific scheduling trials. Estimate .5 h integration and .95–1.5 h validation on device, including the short eval pair.

* ea4a751e02a, 36.006 s. T1024 E1/8/22/43/51 natural, all 120 rank results bit identical including homogeneous stress, unmarked traces agree. Over 23 layers the five-sample estimate in ms fell 73.907→69.773 by scattering each future wave's inputs before the current up projection completed, 69.957 while doing down. For E1, first transfer + up 1873631→1629141 cycles, and all waves in the homogeneous case 1.98015→1.75468 ms. Projected 4.135 ms vs 2–3 expected. Select the earlier staging for combined trials with local completion.
* Joint prompt test estimate .32 h. 65950df9335 at cache position 32768 spent 48.288/63.653 ms in 256/512 expert programs vs a whole-model weight floor of 28.741/29.427. A 12% gain comparable to the T1024 sequence of local relays, offsets, reader overlap and staging would give 5.79/7.64 ms. Test these lengths and T1024 with the same five expert indices as above. Test the T128 joint candidate under all eight tail lengths, natural, repeated and mixed precision. At T128 the 17 expected waves offer an additional 1.30 ms if the 4.135 ms T1024 saving scales by 17/54. Isolate ranking in all four widths. Do not combine clocks across different precision runs.

* 0105a236663 461.116 s. With TP readback and optimized sampling, residual handoff through worker L1 exactly matched all 160169984 logits and 4992 sampled IDs and a separate 96-step persistent trace. B1 C32768 5.03812→4.93083 ms, B6 12.89256→12.71465, B16 21.74964→21.61520. Use mode 1 for joint validation. Unused rows need no transfer, the full-row mode lost time. The observer reads DRAM in layer-only checks, requiring exact joined comparisons as a separate check. 6aac47bfbe8 offsets in attention prefill reduced 1M last-block time from 155.275→147.087 ms per attention program with exact arithmetic, 49.13 ms for all six. Integrated as ac02ec19264.
* Traffic instrumentation estimate .24 h plus .07 h device. d8af9ab2355 served 212.48 t/s with route counters vs 212.91 without, a .2% delta across independent trials. The counters extend the existing asynchronous read by 1472 bytes, without new host copies of logits or synchronizations. Enable these in the profiler for the final speed and eval runs to measure the true per-step DRAM floor, including staggered batches. The prior diagnostic only covers the path reading shared matrices before routing. Add a separate checked count for experts in the combined schedule. Its final two shared slices are unconditional and must be excluded from routed counts. Check every count against the measured router IDs for the actual precision in the physical prefix run. Keep the same flags for every final served measurement.

### Paired compression and integrated BF16 checks

* 20261226-193842-4fd3de21cf2. Exact all 508559360 logits over five fixtures, nine cold and restored sequences. Top-1 124/128 short, 471/479 agent and 353/358 long, worst bucket KL p95 .0821100. 240.059 s including per-layer and batch checks vs .075 h expected. Both prefill and decode passed all 52 layer fixtures, as did solo, padded, full and mixed batch cases. Retain projection setting 7, packet reads, grouped prompt support, TP readback and the optimized sampler for the following tests. Await HTTP and short evals.

| Pass | Family | Layers | Residual PCC min | Residual rel. L2 max | Branch PCC min | Branch rel. L2 max | Worst branch layer | Branch gain there |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| prompt | MAMBA | 23 | 0.9999939 | 0.0033536 | 0.9999534 | 0.0096531 | 21 | 1.0000743 |
| prompt | MOE | 23 | 0.9999568 | 0.0093734 | 0.9997141 | 0.0239900 | 22 | 0.9995975 |
| prompt | ATTENTION | 6 | 0.9999567 | 0.0095004 | 0.9998167 | 0.0191723 | 19 | 1.0000632 |
| decode | MAMBA | 23 | 0.9999946 | 0.0033228 | 0.9999614 | 0.0088748 | 28 | 1.0005597 |
| decode | MOE | 23 | 0.9999568 | 0.0093734 | 0.9997141 | 0.0239900 | 22 | 0.9995975 |
| decode | ATTENTION | 6 | 0.9999567 | 0.0095003 | 0.9998168 | 0.0191723 | 19 | 1.0000629 |

* [7e453b5b89d paired physical measurements](measurements/7e453b5b89d.md). 20261226-194243, 170.032 s with BFP8_B up and down only at 43/45/47/49/51. B1 at 4096 4.7023→4.5570 ms, at 32768 5.0162→4.8903 ms, gains .1453/.1259 vs .148 estimated. B16 20.5078→18.9866 and 23.2736→21.8797 ms. 32768 B1 bytes on each rank fell by 96768000 and utilization fell from 66.17% to 64.01%. The smaller read floor explains the drop in utilization despite faster steps. Prefill in seconds 128 .046098→.043481, 4096 .542292→.535091, 32768 4.722551→4.653047. Keep for served validation against same-precision controls. At maximum context the accuracy requirement still applies.
* 24bf08ffbbd physical comparison queued with L1 handoff mode 1 and all five 4fd3de21cf2 switches plus CASCADE_PACK_PADDING=3,6,7 and CASCADE_PROFILE_DECODE=1. Expect up to .08 ms in earlier changes plus .055 ms for QKV plus .107 ms for handoff relative to 4.8903 at B1 C32768, before counter overhead. Estimate .07 h. T128 and T1024 independent expert trials in the queue separately.

* 732b1832829, 25.007 s. Independent T128 token lists passed all 48 length/layer/distribution checks on every rank. E1/8/51 varied ms 1.63298/1.53026/1.61288→1.75604/1.52630/1.71599 with local relay and reader gather, slower by 1.70 ms projected overall vs 5–9 ms expected saving. Identical rows 0.62471/0.71915/0.61928→0.39793/0.39770/0.39748. At E1 the new approach read 131 vs 127 up matrices with varied rows but 16 vs 26 on the identical input. The assumption about occupancy was wrong for this fixture. Keep the original pending combined measurements.
* 085a6dc37ff, 46.008 s. 98 exact QKV comparisons including 1048575. Us/layer at 127/4096/32767/32768/65536/131072/1048575 for 60 readers and 24 late tiles 68.694/94.679/141.315/141.911/186.258/263.902/1382.208. With 50 readers 68.265/94.018/142.771/143.123/184.019/260.851/1374.910. Best at 32768 is 60 with 12 late, 140.731, 1.18 µs better than 60 with 24 vs 2–5 expected. Pick 50 with 24 for the integrated trial, best in three positions and gain in five. At 1M the best split is 70, 1367.862, 7.05 µs difference from 50. Keep a single trace by batch across all lengths.
* T128 full prompt comparison estimate .24 h plus .05 h device. Check the original five seeded point prompts, 13 natural 128-row spans and nine tails through 23 expert routes. The varied E1 occupied 125 experts vs fewer than 100 at the served point. The measured range is a projected 1.70 ms slowdown at high occupancy to a 5.9 ms gain with six experts, plus the new early scatter. Need to establish what fraction can be reclaimed at real occupancy. Compare control, compact rank alone, also independent lists and also staging, against device output for every valid logit of the last tile.

* c8e02fb852c, 47.010 s. Overlap of disjoint rows passed exact checks. Estimated 23-layer ms from natural E1/8/22/43/51, control 71.8265, read first prefix early 70.4035, also checking adjacent lists alone 72.4417, both 71.1719. Repeated input 42.9073/42.6734/43.7513/43.4211. Keep only first prefix reads for joint testing. Their 1.423 ms gain compares to 1.20 expected. Disjoint detection lost .615 ms vs 1.44 ms gain hoped for.
* ecc4466a4eb, 146.031 s. All raw routes and outputs matched, also on equal gates. T1024 estimated ms 71.6895→71.1097 natural, 42.9830→42.2834 repeated, vs .65–1.28 gain expected. Split B1 E1/22/51 µs 104.988/104.344/104.659→103.163/103.084/103.143. Estimate .035 ms total B1. At 24 calls, full B2/4/6/8/16 savings µs −12.9/−1.8/8.9/3.8/24.7. Across nonempty cases median −6.85/0/6.25/9.95/−3.2, below the .046 ms target. Leave decode on the original ranking above B1. Include the new keys in single-user and prefill trials only.
* Joint estimate .12 h plus .04 h device. The first prefix read and the 17 incoming input tiles can contend on the same writer. Test both together at T256, T512, T1024. The incremental opportunity estimates are .60/.90/1.42 ms. Require all projections and their traces to agree with independent T128 references. Use the 50:50 QKV split and optimized B1 ranking for the next cut.

* Longer partial blocks estimate .30 h for expert checks, .04 h device. At 1023 valid inputs, 512 + 256 + 128 + 128 calls avoid just one row, yet at suffix 32768 the three shorter widths each reread 26–29 ms of expert and projection weights. Reusing the T1024 program at the end of a prompt can avoid three extra dispatches and most of those duplicate matrix reads. The mixed traces project 46.9 s potential on Pro30, 5.1 on Terminal, 30.0 on Tau, 2.5 on GPQA198 across all widths. Verify exact independent T128 controls, with zero expert output for every invalid row, including after replay with a larger active count, and check that only the valid rows contribute to counts. The current parallel histogram already reads metadata when PARTIAL_PAGE is defined. Add a compile-time guard for the combination with dynamic lengths and keep the optimization off pending qualification.

* 20261226-194958-4a44cfa2e4e, historical GPQA-10 with harness f501db147e7. Shell completed 1148.325 s, eval 985.976 s. Diagnostic 9/10, Wilson 59.58–98.21. 157497 generated IDs, 1.6979 s TTFT, 43.903 t/s/user, 159.737 t/s total over eval wall, 0/52862 host steps. The old server had a zero-second shutdown timeout. Job log lines 1775–6 show a forced EngineCore termination despite the parent process returning zero. The wrapper rejected it and recorded reset notice line 1792. Allocation and device checks, guarded reset of 0–3 and wait completed before 20:10:50. Subsequent job opened the mesh normally. This snapshot fails the clean-exit check. 390da5d3e22 already selected 60 s for shutdown in later builds. See [evals](evals/README.md) for answer and audit details.
* 593dbd9d5c1 queued grouped tail verification. Candidate selection will preserve the original single-page path unless a joint trial improves the actual prompt traces. Compare all timing results with the same output shape, cache policy and precision. No release decision based on an abbreviated eval.

* 30ebb80dcd1, 19.010 s. Joint schedule failed on E8, 128 rows, mode 2. The independent arrangement was exact without staging. With staging and both final waits omitted, 2596 of 1376256 values differed. Largest .00198364 on rank 2 row 20. The fast ring workers can send the next input into CB7 before a remote worker finishes copying its segment to CB2. The original staged test retained the all-worker wait. The original ring completion test did no concurrent scatter. Neither combination had been a shipping default. The Python assertion closed devices cleanly. Do not use the results of earlier queued staging probes for selection.
* Correctness repair estimate .25 h plus .14 h device. Alternate retired CB7 and resized bias scratch CB11, each holding at least 17 BF16 tiles. There is always a grid rendezvous after each up product and another after down, both before reusing either staging slot two waves later. The alternative is to wait for all workers before scattering. Fewer waits were worth 2.26 ms for two waits, so protecting the fast path with 20 KiB of extra L1 could still save ~1.1 ms per 1024. Compare all original masks, windows and distributions including the failing case, whole-model prompts and shortened multi-page inputs on the repaired revision. Require the projected technical gain to survive in the joint test.

### Profiled tail trial

* [Physical prefix through 32768](measurements/24bf08ffbbd.md) at 24bf08ffbbd. 20261226-201605 took 235.076 s. Profiled the same BFP8_B tail as 7e453b5b89d. Both routed counters match all independently logged IDs, all ranks on every timed repeat. B1 4096/32768 4.3720/4.6724 ms, 67.67/67.00%. B16 18.8106/21.6888 ms, 74.32/74.65%. B1 gain .2179 ms at 32768 vs .242 predicted. Of 1.5420 ms over ideal, the layer programs account for .5505 Mamba, .4631 attention, .4612 experts and .0191 vocabulary. Remaining .0482 ms includes unmarked submission and timing variance. Standalone 128/4096/32768 prefill .042787/.507023/4.418435 s, 3.05/8.26/9.30% of the FPU peak. The experimental scatter was off, so the earlier staging defect does not affect these values.
* 96068529dcf offline compile passed first and second staging strategies, single-page and long cases. The original 30ebb80dcd1 schedule, adjacent prefix experiment and shortened variable-length programs are now queued on this version. Jobs already queued on the older programs are additional diagnostics only. Exact equality remains required for every output.
* The CPU teacher for GPQA #95 completed in 4704.43 seconds, including its repeated segment of 49371 retokenized IDs. #31 and the 1M reference remain in progress.

### Served controls and mixed scheduling

* 4fd3de21cf2 at 20:35:28. Chat, cache, shared prompt pages, cold/seeded repeats, and both mixed waves passed. The 22 API tests passed in 396.22 s with request-only thinking disable, no failures or waivers. 8890 of 13945 API decode steps used host sampling. Chat 0/112, point 0/762 including warmup, cache 0/212, packed 0/868 and mixed 0/2185. Mixed and staggered 54.014/43.078 t/s per original user over the wave, total 847.958/654.757. Minimum while admitting 32768 more tokens 15.428/14.315. Incoming TTFT 23.308/15.694 s including queue for a free slot 18.529/9.128 s. The incoming requests decoded at 221.051/47.250 t/s. Probe still running.
* Point 211.604 t/s versus 212.911 at 65950df9335, mean 51.352 ms versus 44.436. COMPLETE. The expected .08 ms and .55 ms gains did not materialize end to end. HTTP TTFT 57.906/49.692/49.270/51.581/48.313 ms. The mean server first token was 48.014 ms of which 45.989 in prefill and 41.869 in adapter. Adapter time increased .807 ms. The rest of the change occurred outside the adapter. Mean step 4.726 ms. Retain these measurements including the slow first sample, and compare the next default build as a whole. The host ran two CPU references with 8 and 2 threads at lower priority alongside vLLM on eight physical cores. The traffic for the same BF16 weights and the same five cold prompts at 65950df9335 gave TTFT floor 25.797 ms.
* 4fd63d77aeb, 387.092 and 393.107 s all-in. In a one-decoder queue with a much longer pending prefill, allow up to 12 steps between chunks for a short remaining reply. B4 32768 rate 25.425→72.249 per user, wall 21.173→20.917 s. B2 131072 32.690→90.770 and 48.591→48.305. Staggered incumbent 617-token prefix and 157 output 18.415→61.643 with incoming TTFT 8.461→8.233 s. 1369 sampled IDs identical. Mixed incumbent minimum 14.271→14.207. Host sampling 0/3379 and 0/3495, no preemption or recomputation. Selected in f198440ad9c. Padding seven packed clients to eight cut observed adapter time from ~190 ms to ~130 ms across the mixed controls.
* 7e2a8ac21ca. Dual input projection with 28 tiles per wave in place of 21, setting 15 on the 81-column Mamba path and 7 on 40-column attention. T1024 454.455→404.624 and 415.280→373.418 µs per layer. T128 71.728→64.998 and 59.081→55.569 µs. Exact, integrate b546ea91d54. a0586a133f2 attention tree 12 schedules, exact, B1 32768 µs 153.216→137.109 and B16 818.031→794.599. Adopt the 62197793e89 setting.
* GPQA #95, reconstructed FP32 teacher. The first 64 tokens of the repetition all match top-1. Final 128 observed IDs all top-1 with mean probability .99998595, highest EOS probability 4.53e-8. All 256 observed IDs in the two windows were in the nucleus. Strong evidence for continuing the loop given the reconstructed history. The one-token length discrepancy prevents establishing the original sampled path.

* 4fd3de21cf2, 1153.233 s or .320 h including JIT, full server shutdown, independent generator reload and probe, vs .43 h expected. All ten staggered requests matched the solo generator and the earlier same-precision control for 26720 IDs. Session extension, continuous decode and new cold run agreed. 0/37491 probe host steps. Serving audit verified all 55575 steps. First token 7.245 ms before adapter + 41.880 exposed adapter events + 2.227 return. Mean decode event period 4.680 ms vs HTTP 4.726. Only five exposed gaps across 630 interior intervals. Exact integer IDs and live mixed throughput justify retaining the batched paths. Short pair and the archived teacher replay remain queued at the same revision.
* Adopt the readback, active L1 residuals, sampler, packed prompt groups and packet reads in code. The 4fd3de21cf2 HTTP trial used packing with no padding. Use the exact 16ceb039dc5 and 4fd63d77aeb results to select padding for 3, 6 and 7 clients. Seven clients went from 189.95–191.19 to 130.05–130.32 ms in the served mixed checks. Keep BF16 experts as precision control until serving has also been measured for the five compressed layers. Use the new width-specific projection schedule from b546ea91d54. Estimate .15 h setup and .08 h for joined accuracy, .40 h served, .55 h GPQA-10 and both short Pro tasks with the new output budget, .13 h for the 83-turn teacher. The target vs 211.6 t/s is roughly 232 t/s from .218 ms integrated gains, .126 ms compression and .095 ms attention, before interactions. The prior HTTP variation is several ms larger than the expected ~2.6 ms prompt improvement, so compare the prefill and total on the same five client cases.

* At 21:00:27 UTC, 923dcef3f6f rejected before replay, 46.010 s. Six resident program-cache buffers, two apiece from the other three modes, were loaded after the first capture. The allocation check is enabled on every case. Precompile all four before capture, as the normal generator does, then interleave timing in rotating order. Estimate .05 h and .03 h device. 5ab874710e9 across all layers, exact with RMS multicast but slower by 607 µs at B1 and 553 at B16 with 32768 cached. Keep original scalar pulls.

### Local release of grouped expert tiles

* Pre-fix ac29ac04559 at T256 E1 returned 53932 differing values of 344064 at the first comparison, maximum .00140381 at row 94. 593dbd9d5c1 at 191 active rows differed on 10943 of 513408, maximum .000320435 at row 94. 8.003 and 9.002 s. Both use the same unprotected cross-row scratch space as 30ebb80dcd1. Keep the full trace and partial-page exactness checks for 96068529dcf.
* Estimate .30 h plus .07 h device. The long T1024 path spends up to 322141 cycles on the final rendezvous over 54 waves. That is 5.49 ms across 23 layers including skew. Only the previous neighbor in the five-worker ring and the local owner write into the retired space. Notify the neighbor as soon as the last local down result is copied. Wait for a single matching permission from the next worker before sending. Each wave still has the full up retirement barrier. It protects the two input staging windows and guarantees at most one outstanding permission. Keep the global retirement for the final wave, before starting TP. At one microsecond per replaced global barrier with .2 µs peer cost this would gain .98 ms at T1024 plus possible reduction of skew. Reject on any deviation from T128 or from the first marked pass.

### Joined expert schedules

* 96068529dcf at 21:02:05 and 21:04:49 UTC. 164.037 + 63.023 s. The corrected input staging passed all T128 comparisons, including 1, 32, 33, 64, 65, 96, 97 and 128 live rows. Both precisions, both routing distributions, 3 layers, four schedules. T256, T512, T1024, 5 layers, two distributions and 17 combinations of length and schedule, all ranks exact against independent T128 pieces, then exact in trace. Timings are estimates over 23 layers from the mean of 3 or 5 independent medians. Each cell is varied / repeated in ms.

| Length | Control | Local relays and gathering | Plus early scatter | Plus packed rank | Rank repeat, separate job | Plus early first prefix |
|---|---|---|---|---|---|---|
| 256 | 46.698 / 16.757 | 40.943 / 14.643 | 40.857 / 13.618 | 40.587 / 13.412 | 40.635 / 13.378 | 40.437 / 13.321 |
| 512 | 58.815 / 29.829 | 50.421 / 25.207 | 49.335 / 23.075 | 48.766 / 22.660 | 48.843 / 22.663 | 48.491 / 22.538 |
| 1024 | 71.756 / 42.929 | Already in control | 68.860 / 39.106 | 68.312 / 38.508 | 68.240 / 38.529 | 67.694 / 38.231 |

* Keep all four changes on multipage prompt lengths. Aggregate gains of 6.26/10.32/4.06 ms. Early first prefix alone saved .198/.353/.547 vs .60/.90/1.42 projected. On single-page lengths BF16 36.445/14.105 original to 37.586/8.077 with separate lists, staging and packed rank. Tail precision analog 31.905/13.550 to 33.295/7.825. Exactly one of the three sampled layers uses mixed weights here. Await full-layer timings before selecting single-page defaults.
* Set profiling counters on in the default launcher to match qualification settings. The timing and union files contain monotonic timestamps, step, bucket, count and traffic fields. At the 4fd3de21cf2 solo rate and four asynchronous 16-byte timing events plus one 31-byte union per step, estimated 72 MB/h. The earlier estimate of .2% throughput cost is preferable to testing a different server configuration. Estimate .10 h setup. 7de4c0acb06 offline compile passed, peer release remains experimental.

### Single-user router publication

* 4fd3de21cf2 short control suite started 21:07:07 UTC, original 65536 output budget. 5ada16060fa queued a second long-tail integration test to include the protected multi-page scatter, stacked with device sampling and union counters. Estimate .07 h on device.
* B1 C32768, 24bf08ffbbd expert programs took 2158.11 µs vs 1696.90 DRAM, with 292.67 µs attributed to selection and shared weight prefetch in parallel. Replace one ~1 µs grid barrier with four atomic arrivals to the merge worker and retain the publication barrier. Then hand off raw Q24 values and a common denominator so each column calculates the original BF16 gate during its routed up read. At 30–60 cycles per division and BF16 conversion this takes ~3–6 µs off the serial path across layers. Arrival target .015–.020 ms. Estimate .32 h implementation and .07 h device. Require exact logged IDs and gates, including ties, unmarked replay results and logits across the recurrent trajectory.

### Control evaluation and pending device comparisons

* 4fd3de21cf2, 20261226-210707, fixed GPQA-10 at the old 65536 output limit with ten clients. 8/10, 95% Wilson 49.02–94.33. One cap at index 8. TTFT .572500 s, 97.450 tokens/s/user, 342.476 over 575.802 s wall. 197198 generated and 1959 uncached input tokens. 0/65538 sampled on host. No preemptions. Both Pro tasks in the same job. Wait for clean shutdown and recompute scores before including this snapshot.
* 53141b4aaa8 Mamba checks exact through 15/9/13/20 valid lengths at T128/256/512/1024 for both control and decay sharing, including snapshots at interior positions. 25575d328f9 attention passed 31 partial multi-page lengths and 18 single-page tails. The later unity probe hit a noncontiguous host view, changed to reshape in ba47f063f2c. The isolated 1M attention 1024-row measurement was 155.298→146.925 vs repeat 155.260 ms, under separate test. No change to attention precision from this result.
* 5b52e78ad9d passed offline SFPI compilation of both gate optimizations plus route logging, all five RISC images. Queued the tie test and 128-step comparisons in a single immutable job.

### Counted prompt trial

* 4fd3de21cf2 short job closed normally at 21:24:14 UTC after 1027.235 s. Independent recomputation from all task records agrees. GPQA-10 active total 342.946 t/s. The other miss was a normal stop at 50185 output tokens. Short Pro 2/2, Wilson 34.24–100%. All 82 tool trajectories matched. Verifiers 59/59 and 60/60. No fetched fix. 25090 output, 1996849 input, .26428 s first token, 200.945 per user and 200.867 total while active, 102.252 over 245.374 s wall. Host 0/25090.
* CPU FP32 replay on Diamond #31 finished in 3658.51 s. Of 128 observed IDs near the answer, 112 were top-1 given the reconstructed reasoning, 102/128 near the closing delimiter. All are inside the .95 nucleus. The final wrong option has probability .999999309 under FP32 on that history, correct .0000003702. This supports the observed choice conditional on the reasoning. It cannot identify divergence earlier in generation. Both windows have exact text, no raw token trace on that earlier harness.
* 8fc1d5bce63 at 21:24:14. 182.032 s, all 20316160 logits exact for 31 lengths, 4127916032 cache bytes, 186 seeded draws, 393216 packed logits, 8 headless continuations, cold and restored. After 128 cached, new lengths 161, 289, 641 and 1023 went from 67.035/87.015/138.878/222.855 to 55.346/73.609/102.897/122.626 ms. At full 1024, headless 121.302→121.323 ms. Use minima 161, 289, 641. Constrain partial snapshots to completed pages. Packed clients retain independent metadata. Still require combined grouped-expert verification on 5ada16060fa before the server trial.
* 453885c0d85, 80.017 s, all four full-model traces exact after precompilation. Mean of per-prompt medians in ms, 8 interleaved repeats per mode.

| Text | Count | Ordinary | Packed ranking | Independent lists | Independent with staging |
|---|---:|---:|---:|---:|---:|
| Point prompts | 5 | 36.482 | 36.356 | 35.510 | 35.034 |
| Natural full pages | 13 | 38.244 | 38.111 | 38.922 | 38.557 |
| Partial natural pages | 9 | 33.175 | 33.045 | 34.814 | 34.590 |

* Keep packed ranking with ordinary single-page grouping for all requests. It improves all three groups consistently. The late staging option regressed the common partial and natural cases, despite faster point prompts. Enable dynamic metadata across all four participating operators. Estimated .08 h integration. No changes to the template, flags or precision from this selection.

### Grouped and recurrent selection

* 7de4c0acb06, 61.013 s or .0169 h device. All ranks exact. Neighbor-only retirement over 23 expert layers, T256 40.3714→40.3783, T512 48.3924→48.4298, T1024 67.4811→67.5591 ms on varied prompts. Repeated rows 13.316→12.934, 22.443→21.937, 38.274→37.079. No .98 ms gain on varied text. Leave off.
* 96068529dcf, 31.007 s. All 186 grouped expert cases matched the independent 128-row passes. E1/22/51, 14/21/27 lengths through 256/512/1024, including the 191-live-row failure. Outputs agree on all four devices, invalid rows are zero, counters agree. 5ada16060fa, 176.034 s. Earlier full test repeated with new multi-page kernels, all exact. 31 lengths, 20316160 logits, 4127916032 cache bytes. P128 restored plus 161/289/641/1023 rows 67.086→49.382, 79.918→65.783, 127.811→100.056, 204.937→118.073 ms. Full T256/T512/T1024 52.602/73.824/117.947 versus 59.627/84.752/122.354 on the previous schedule. Realized gains 7.025/10.928/4.407 ms vs 6.26/10.32/4.06 projected. Headless T1024 116.919→116.905 static vs counted.
* 5b52e78ad9d, 98.021 s. B1 router IDs, gates, ties and full trajectory of 16777216 logits exact. Median ms over the recurrent trajectory, 4.20104 control, 4.20059 four-way atomic, 4.20349 parallel scaling, 4.20447 both. The first option decreased E1/22/51 isolated time by .310/.345/.688 µs and marked recurrent expert time by 7.88 µs but fell short of .015–.020 ms and gained only .45 µs end to end. Keep both off.
* aee2e164c29. Enable packed inverse-RMS values on prompt input projections. Exact on every rank. At T1024 Mamba 402.354→384.451 and attention 372.761→351.088 µs per layer. Projected .542 ms/T1024. T128 embedded Mamba 104.923→101.299, other Mamba 65.361→65.151, attention 55.535→52.812 µs, .025 ms prompt. Reduces L1 usage by 44 KiB. No change to arithmetic. Retain current attention until its independent checks complete.
* New integrated trial. Use five post-attention BFP8_B expert layers with the current mixed vocabulary, all other defaults at this commit. Control is dc8a1160b03 for same-precision logits, 4fd3de21cf2 for BF16 expert HTTP. Require all cold and restored logits, per-layer FP32 checks, exact batch and cache tests before the short server evals. Time estimates as above, plus .08 h physical prefix measurements through 32768. Expected B1 C32768 ~4.58 ms from 4.672 with the attention tree. Expected HTTP first token around 48 ms and decode 225–232 tokens/s vs 51.35 ms and 211.6.

* f3f04f4502a new serving candidate pinned 21:38 UTC. Estimate .13 h including setup for a separate precision test. Earlier one-sided BFP8_B did not meet the bounds. Paired BFP8_B with FP32 residuals and the mixed vocabulary has only isolated timing and CPU sensitivity evidence. Test every expert projection compressed, with no data-dependent layer selection. The additional B1 reduction vs tail is 18 × 8 × 1260 × 2 × 960 bytes, .6804 ms at 512 GB/s. E1/22/51 in 5b52e78ad9d imply ~.56 ms in layer time. For B16 C32768 at the measured 1224 routed experts, uniform activity projects 4.70 ms less weight traffic and the 7e453b5b89d all-compressed program took 9.29 ms vs ~14.15 for the mixed trial. Test on every reference trajectory through 32768, including cached and full Pro, against the original unchanged acceptance checks. Drop if any bound fails. No effect on the current serving defaults.

### HTTP teacher control and batched router

* 4fd3de21cf2, 20261226-213726. HTTP diagnostic 244.511 s within 410.060 s job, 19366/19366 forced decode steps on host. 83 turns, 19449 positions and 2549219328 logit values exactly equal to served 65950df9335 including all signed zeros. 63963136 values also exactly equal to the adapter on the 488-token full Pro fixture. FP32 481/488, KL .000768415 mean and .00401925 p95.
* Estimate .32 h and .06 h device. In B16 each of the four routers distributes 4096 bytes to 100 destinations, 1638400 B total, whereas the 64 readers together need 8192 B. Per-destination 16 KiB receive floor .379 µs at 32 B/cycle, vs 128 bytes with point-to-point transfers. Four writers each have to send 2048 bytes in short packets. Compare this against multicasting only the active face rows. Also replace either or both grid synchronizations with a targeted ready signal from each producer to its selector or merge worker, preserving the final gate and TP barriers. Two 1 µs barriers and ~.33 µs payload difference give ~54 µs across 23 layers before skew, target .025–.04 ms. Test exact TP and all active rows for 16 and 6 clients first, then the faster options in the other buckets. No change to the current server.

### Debug and shipping trace agreement

* f3f04f4502a, 20261226-215600, 265.051 s (.0736 h). All 508559360 logits match dc8a1160b03. Cold and cached short, agent, 32768 and cropped/full Pro checks passed including declared bounds. The 104 layer checks completed. The final standalone batch test stopped at the second prefill. Eight program-cache buffers after the first trace, IDs 2541 through 2632, each 13 apart. Inspecting every layer in Model._forward disables L1 handoff to make intermediate outputs visible in DRAM. The test had warmed only ordinary decode with handoff, and compiled the inspected path after the first prompt replay. Estimate .08 h repair, .08 h device. Explicitly warm both decode paths first, keep trace tracking enabled, and verify the shipped trace against every observed active logit after reloading the same independent prefixes. Repeat the whole integrated job on a fresh snapshot.
* The previously queued 96068529dcf page comparison also reached its known allocation-check failure in 43.010 s at 21:53:56. The clean comparison with all four paths precompiled is 453885c0d85 above.
* 65950df9335 GPQA CPU window checks, 123.021 s. #95 loop and ending TT vs FP32 top 128/128 each, mean KL .00010684 and .000000446. #31 closing and ending 124/128 and 125/128, mean KL .004351 and .001892. TT assigns .999999278 to the same final wrong option. One observed ID at 54203 falls outside the TT nucleus, ahead-of-token mass .95631/.95545 vs .93773 in FP32. Original IDs unavailable, Chunked SSD prompt replay instead of the original full decode. Use the raw-ID harness for new diagnostics. No change to the sampler.

### Expert precision boundary

* af8b8cf9b18, 166.029 s. Reject compression of all expert matrices. Short 122/128, KL .0088075/.0210336 exceeds .020 p95, agreement below 96%. Agent 473/479, .0139401/.0247817, p95 in rows 767–894 is .1222029 vs .085. Long 356/358, .0022228/.0008331. Diagnostic Pro cropped/full 477/488 and 482/488. Cold and cached were exactly equal. No separate server with these weights.
* One further structural trial, .14 h expected. Keep the first five of the six KV caches identical to BF16. In the block after attention 33, compress E34, 36, 38 and 40 in addition to the existing post-42 set. This is the next natural boundary after the isolated five-layer case, without choosing matrices from any accuracy or eval result. Four additional pairs represent .1512 ms compulsory B1 traffic and about 1.04 ms on B16 at 32768 assuming uniform activity over layers with 1224 total routed experts. Project .10–.12 ms on B1, .9–1.2 ms on B16 and 2 ms T128 from the earlier five-layer trial. This explicitly tests the effect of changing one KV cache on the recurrent path. Retain only after all bounds, per-layer, serving and maximum-position checks. The ongoing c6f141e3fee trial keeps the five-layer choice.
* 8ceae291431 380.079 s. Packed peer RMS reads exact across 160169984 logits and 4992 rank IDs. B1/6/16 continuous gains 2.72/19.39/17.11 µs at 32768, all under .2%. 6b609a38941 12.002 s. TP receive inboxes 11612160 FP32 outputs exact, B16 ~20.67 µs step improvement but 5.46–19.16 µs regressions on smaller groups. Leave both off.

* 592596d4c46 measured .0306 h including JIT. The 24-layer control includes one repeated first layer to close the TP ping-pong. B16 baseline 15.4943 ms, score rows only 15.3762, with only score readiness 15.2886, only merge readiness 15.2952, both 15.2439. B6 equivalent 8.5483/8.4307/8.3847/8.4213/8.3311. Active-row multicast without/with targeted merge B16 15.4905/15.4358, B6 8.6265/8.5600. All outputs matched on four chips. Keep testing point-to-point plus both signals. Savings at full B16/6 .2504/.2172 ms vs ~.04 ms expected. Median at all nonzero occupancies .2140/.2259, wins at all 22 tested. The two intervals between the initial gather and schedule completion dropped from 35382 to 23561 median E1 clocks at B16, including the shared activation exchange. Payload arithmetic understated the effect of skew and competition for the network.
* Full comparison estimate .17 h CPU and .18 h device. Preserve the serving sampler and the weight formats including the five BFP8_B layers. Require exact logits, sampled IDs and union counts after 13 matched inputs and an additional 96 recurrent steps, contexts 4096 and 32768. Check independent padded occupancies for B2/4/8 as well. Target .15–.21 ms on live traffic. If both formats do not benefit, retain only the verified improvements.

### Grouped expert RMS

* Estimate .23 h implementation and verification, .07 h device. Prompt projection reported a 4026-cycle saving per inverse with contiguous FP32 sums. In the expert program, each group of 128 tokens writes 48 × 4096 bytes of independent partial norms and broadcasts another 4 × 4096 bytes to each worker. The consumers only need 32 entries per tile. Reuse the projection kernel's packed reduction on all 12 contributions and multicast the first 128 bytes of each inverse. The 48 KiB gathered by each of four workers has a 1.14 µs transfer floor vs .036 packed, before packing and expansion. With 184 groups per T1024, expect .3–.55 ms overall or .04–.07 ms per page. Test across both formats of paired expert weights and shortened last blocks. No new allocations, no changes in inverse precision, digit order or accumulation order.

### Earlier projection issue on grouped prompts

* Estimate .42 h including analysis, .09 h device. Measured E1 input relay and remaining up at T1024 with early scatter cost 1629141 clocks for 54 waves. Give the first 16 or 32 K tiles to all 15 projection workers during the previous down projection. Use a separate BF16 prefix and start computing once the down retirement barrier completes, while the remaining 68 or 52 tiles take four horizontal hops. Retain the original ascending K order. Matmul work that can now overlap is 1024 or 2048 FPU cycles, ~.94/1.88 ms per T1024 for 23 layers at 54 waves. Also remove at least 3 or 6 tiles per hop from the relays, ~.35/.71 ms of payload at 32 B/cycle. Scatter moved later previously cost .184 ms. Probe row multicast into the full and half rows vs direct sends, targeting 1–2 ms gain at T1024, before trying integration.
* 44aac2aac37 FP32 stripe variant compiled all five roles offline at three schedules. Its full prompt test is in the device queue.

### Integrated precision checks and qualification plan

* c6f141e3fee 20261226-221410 passed in 273.075 s, .0759 h. All 508559360 logits equal to dc8a1160b03, cold and restored. Top-1, mean KL and p95 against FP32. Short 124/128, .0074504/.0169680. Agent 470/479, .0154208/.0195590, maximum bucket p95 .0772614. Long 354/358, .0024776/.0007621. Pro cropped 473/488, .0035450/.0128009 and full 481/488, .0007795/.0038069. All 104 layer checks passed. Replaying every active logit on the unobserved serving trace matches the observed path exactly in all four batch cases, including distinct tokens in the reversed mixed batch. The profiler check remains enabled.
* 11b2e7e2a35 341.06 s. B1 gather 58.358→57.866 µs or ~.011 ms across all layers, B16 118.469→120.640–122.886. SSD T1024 373.19→373.47 or 387.64 µs. Exact, keep preceding defaults. f891a3616a1 195.05 s. Integrated grouped SDPA maximum checks exact for all 31 joined cases. At 1048576 T1024 single layer 146.999→127.055→146.987 ms, continued long-prefix control required.
* Estimate .18 h for a repeatable single-commit qualification driver. Keep the pilot scripts' snapshot and watchdog safeguards. Reject model overrides, link real point inputs to physical route replay, keep raw task and readiness diagnostics, validate exact trajectories where there is a same-precision control. Budget estimate .6 h adapter including maximum, .45 h API and probe, .6 h short tasks, .12 h HTTP replay, 2.5–4 h full Diamond, 3 h Pro, 3 h Terminal, 1 h Tau, 4 h served sweep, .65 h physical. Target qualification by Dec 27 10 UTC, leaving ~27.7 h budget or ≥9 h margin. Keep GPQA early and preserve full candidate output, seed, protocol and checks.

* 31d6b2ae708 20261226-221844 185.041 s. Reject the nine-layer expert format. Agent 473/479 mean .0125838, p95 .0223680 above .020 and bucket 767–894 .0888765 above .085. Short 123/128 .0072182/.0182709, long 354/358 .0022424/.0006714. Pro cropped 476/488 .0034037/.0122986, full 480/488 .0008522/.0042071. The command stopped at the accuracy check as intended. No serving or speed trial for this format.
* Added [qualify.sh](qualify.sh), documented in the model README. This runs the same frozen jobs as development with one revision recorded in the output directory and no model overrides. Subsequent reporting edits do not change which version was measured.

### Full-decoder targeted transfers and next-row packing

* cf0c37e8cd6 20261226-222149, 304.054 s. Targeted vs control exactly equal over 156762112 active logits and 4888 sampled rank IDs, all 23 route counts per step and rank, and after 96 additional uninterrupted traces. For B2/4/6/8/16 the 96-step improvements in µs at 4096 were 147.95/146.54/149.60/149.00/188.33 and at 32768 149.28/145.87/153.88/147.22/185.91. On varying tokens, 12 paired steps per case, median B2/4/6/8/16 gain at 32768 149.77/134.73/144.98/126.92/168.47 µs, 5 of 6 and 15 of 16 at 4096 146.09/188.69. This includes BFP8_B after attention 42 and full temperature/top-p sampling. Wait for the remaining BF16 occupancy sweep.
* Estimate .26 h plus .05 h on device. One page uses about 31 waves per layer. Each performs three arrangements of up to 32 rows on each of 84 cores, issuing a pair of packets for each row. At 20–35 issue cycles per packet, one arrangement costs .95–1.66 µs. Input packing for the next wave could overlap the current up product (at least 3.98 µs). Reuse CB22 after the initial scatter barrier. Also precompute tile offsets centrally during scheduling, and try a single packet configuration per local copy. Target .5–1 ms on T128. Test both partial and full pages, ordinary and repeated tokens, all four rank outputs. Gate even small gains on the integrated measurements.

### Page weights and partial norms

* 44aac2aac37 176.030 s. Exact on all traces, 128-token and shortened pages 36.0391→36.0000 ms (25/27 improvements). T256 49.0652→49.0118, T512 70.5016→70.3704, T1024 113.988→113.889 (8/8 at each size). The T1024 gain .099 ms falls short of .3–.55. Local column packing and the previous router overlap limit savings. Use the common packed-inverse routine in the next combined trial. Each comparison retains 8 samples per variant per input, reports the mean of medians.
* 0fc855b2559 61.014 s. Reject early launch. 23-layer T1024 estimates using E1/8/22/43/51 medians. Original varied/repeated 67.670/38.486 ms, 16 multicast 75.166/54.218, 32 multicast 97.103/74.090, 16 direct 72.283/45.973, 32 direct 78.889/49.518. All rank results exact, controls include eight individual T128 calls. Replicating even a partial input outweighs the 1–2 ms of potential overlap. Keep the earlier scatter with the activation relay.
* 22:30 UTC. CPU reference checkpoint at layer 33 complete after 13525.31 s of attention. Estimated completion around 03:25 UTC Dec 27. The fixed-point prefill maximum comparison has the same fp32 error at reported precision as the unity-corrected path and preserves decode bits. Keep the latter isolated.
* Estimate .25 h plus .04 h device. T128 uses about 31 waves and 119 slices across 100 workers per layer, of which 27 waves are routed. The busiest 15 projection workers read 28 × 84 up and ~113 × 15 down tiles vs ~3390 tiles per worker if perfectly distributed across 84 workers doing down and 100 doing up. If individual worker throughput limits completion, up to ~16% of 26.13 ms on later waves could be recovered. Test cyclic placement across 90 and 100 workers, then a dedicated first 15 on workers 84–98 while rotating the rest. Expect .5–1.5 ms on a full page. Require exact logits, all original rows and unchanged tile counts.

### Server checks with compressed post-attention experts

* 20261226-223628 at c6f141e3fee, tail setting as in adapter test, other options unchanged. API and 128/128 through the actual HTTP scheduler, mixed and packed traffic, determinism and equality to the isolated adapter. Estimate .43 h with warmed JIT, plus .1 h for the newly compiled traces. Use the original five distinct cold 128/128 prompts. Keep all first-token observations.
* c5686da7d82 Mamba prefix check. T1024 372.782→373.513 µs, exact. Leave disabled. Layer 35 of the maximum FP32 reference completed at elapsed 30113.43 s since resume. d5aa0167332 and 505dc3aee95 driver tests passed bash syntax, unknown workload, override, inconsistent revision and absent-record rejection. A missing record first caused a secondary lookup with no parent directory. It now returns before any lookup. Test directories are under /tmp/casc-qualification-test.*.

* c6f141e3fee partial validation. All 22 API tests passed, pytest 406.55 s, 9325/13935 decode steps on host. Chat, point including warmup, cache, packed, mixed had 0 of 112, 762, 216, 864, 2185. Warm 128/128 measured TTFTs 43.465/42.904/43.318/44.502/43.874 ms. Mean 43.6125 ms, client rate 229.644 t/s single-user and total, 4.3546 ms/step. COMPLETE. Previous comparable BF16 expert build 4fd3de21cf2 211.604 t/s and 51.352 ms. These builds also differ in their kernels and scheduler. T128 mixed group original users 59.726 t/s/user and 938.722 total, staggered 47.701 and 726.333. Across active users while new work admits, minimum 17.376 and 15.606. Incoming cold 32768 21.090 s (16.788 s queue) and 14.388 s (8.365 s queue), then 216.606 and 53.368 t/s. Await the probe and clean exit.
* Estimate .15 h. Physical profiling reads every expert pair's actual format. Standalone served summary defaults still assume all experts are BF16. That would overcharge 96768000 bytes/step at B1 on the five-layer trial and could overstate throughput as a fraction of hardware peak. Record the actual sizes at model initialization, use them for standalone summaries, and check that the full qualification's raw and served estimates agree. No added decoding or prefill work. Retain the uncompressed roofline as an explicit reference.

### Combined expert defaults

* c6f141e3fee 20261226-223628 completed 1245.249 s including JIT and independent reload. Probe 204.314 s, host 0/37491, all 26720 generated IDs from ten independent requests reproduced on the single-request generator. 53802 delivered including the continuations. The phase checks matched 865837312 KV positions, 150400 restored and 150722 computed input tokens, no preemptions or recompute. Probe and API succeeded with clean shutdown. Its frozen companion short GPQA and Pro run uses the same server and evaluator revision at the same settings.
* cf0c37e8cd6 20261226-225714 119.023 s. The remaining 14 nonempty occupancies all improved. Over 24 TP calls, B2/4/8 control 4.5536/6.7510/10.6154 ms and targeted 4.3272/6.5399/10.3838, with exact results. Medians over all active counts improved .2126/.1943/.2175 ms. Choose targeted score sends with both completion signals in all batched traces.
* Choose BFP8_B up and down in the five expert layers after the last attention block, retaining BF16 expert matrices through E40 and the mixed vocabulary. This was the fastest paired format that passed the available adapter and served checks. It leaves all six KV inputs at the same precision as the BF16 expert control. The maximum reference, short tasks and HTTP trajectory still have to pass. Use 44aac2aac37 packing for FP32 multiblock inverse RMS. Extra same-precision qualification estimate .10 h. Require exact logits against dc8a1160b03 across both cold and restored trajectories and full per-layer and batch checks.
* 8b286b3b79d offline measurement check. The physical profile at 24bf08ffbbd returned 1602769920 B per chip at B1 32768 vs 1699537920 with BF16 experts. Malformed dictionary, absent marker, 22-layer list and invalid expert or head sizes rejected. Preserve the actual tile record for all subsequent runs.

* c5f9b28c76b 20261226-230218 17.006 s and c2c26850215 20261226-230235 17.005 s both completed the first full page and stopped before the first replay on 97 active rows. Allocation tracker reported six live program-cache buffers 73/80, 92/99, 111/118. The test compiled marked and plain variants for three additional modes with the first trace already live. Estimate .05 h repair and .07 h device. Precompile both marked and plain for all four modes before any capture and keep all assertions and allocation tracking. These scripts now use the same selected expert defaults as 3c78af28823. No timing retained from the partial runs.

### Five-layer expert trial, short evaluations

* 20261226-230622-c6f141e3fee. Server and harness both c6f141e3fee. GPQA-10 from the frozen list with 131072 cap and 7 concurrent requests, Pro short from the original two pinned tasks, same API and weight settings as in 20261226-223628. Estimate .45–.70 h total. No selection by short scores.
* 9aa1e408a00 20261226-225913 confirmed fixed-peak attention over the full 16K prefix, 1220722688 KV bytes and model logits exact. 34 joined tails including 255/511/1023 beyond 16K produced 22282240 identical logits, all five full-cache checks passed, also snapshot restore, packed prompts and sampling. One 16K pair 2.0292→2.0358 s. Enable ae77756d18c for the extended context run, based on exactness and the measured single-layer improvements at 131072 and 1048576.

* 20261226-230622-c6f141e3fee. Clean 951.210 s. Both suites independently audited and regraded by gates.validate_suite. No preemptions or prompt replays. All 1959 GPQA prompt IDs equal to stock, all 148074 generated IDs decoded and usage checked, no caps or repeated endings. One ordinary incorrect choice after 49541 IDs. Both local Pro patches clean. 101 commands matched executed trajectories, flagged URL was an XML namespace. OpenLibrary 59/59 checks and Vuls 60/60. 2340608/2429306 Pro prompt tokens served from cache. These two tests use the frozen short lists, with no extrapolation to the gates.

| Short test | Score | Wilson 95% | Card | Eval wall s | Mean TTFT ms | Active t/s/user | Active total t/s | Total t/s with waits | Host steps |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| Diamond | 9/10 | 59.58–98.21% | 84.8% | 383.820 | 242.31 | 104.166 | 386.349 | 385.790 | 0/49544 |
| Pro | 2/2 | 34.24–100% | 59.4% | 290.951 | 194.61 | 220.488 | 220.432 | 91.885 | 0/26734 |

* First use of qualify.sh on 3c78af28823. Adapter, all 104 layer and active row checks passed in 279.048 s. All 508559360 logit values exactly equal to dc8a1160b03. Short 124/128 .0074504/.0169680, agent 470/479 .0154208/.0195590 and long 354/358 .0024776/.0007621. Recorded B1 step floors from loaded weights 2.93457 ms at 128, 2.95838 at 4096, 3.13041 at 32768, 3.72023 at 131072, 9.22526 at 1048576. This is a combined adapter trial. Include following fixed-peak and link changes before the next serving trial.
* 578de16505f placement benchmark 14.004 s. The test accidentally used a scalar routing order as the attention row index after the Mamba checks. This sent one residual row where the benchmark required 128, PCC .909. The isolated test now distinguishes the routing setting from the permutation and guards the residual shape before upload. Repeat at 292d50393cf.

### Single-page measurements

* 9dbf460089f exact all 4×3×8×6 configurations on every rank including all padded inputs, persistent and instrumented. 102.021 s, .0283 h device. Means of E1/8/51 medians scaled to 23 layers in ms below, both formats included. Rotation among 90 or 100 workers or reserving 15 cores without down columns for the first slice did not save .5–1.5 ms. Reject all three. Preparing the next tile during up and encoding its row offsets helped repeated inputs .489 ms, more than varied inputs .188 ms. Most of the latter comes from E51. A weighted estimate from 18 BF16 and 5 BFP8_B layers is .144 ms. End-to-end comparison estimate .08 h across all 27 mixed and partial pages, at original weights and chosen precision.

| Work | Control | Early | Offsets | Both |
|---|---:|---:|---:|---:|
| Varied | 31.6645 | 31.5180 | 31.6242 | 31.4761 |
| Varied, packet reuse | 31.6203 | 31.5196 | 31.5927 | 31.5638 |
| Repeated | 13.3738 | 12.9318 | 13.2800 | 12.8844 |
| Repeated, packet reuse | 13.2580 | 12.8836 | 13.2134 | 12.8546 |

| Work | Control | Rotate 90 | Rotate 100 | Reserve first |
|---|---:|---:|---:|---:|
| Varied | 31.6826 | 31.8890 | 31.8815 | 32.1417 |
| Repeated | 13.3335 | 13.5555 | 13.5940 | 13.3762 |

### HTTP teacher and page selection

* c6f141e3fee 20261226-233811. Job elapsed 527.098 s, replay 244.531 s with 19366/19366 forced steps sampled on the host. Same 83 turns and 19449 positions as 4fd3de21cf2. Top-1 matches BF16 expert control on 19401/19449. 29 of 48 differences tied, largest control margin .25 logit, mean/p95 KL against this control .0001791/.0013115. Against the CPU FP32 full-turn trajectory, positions 12692–13179 top-1 481/488, KL .0007795/.0038069. Every one of those 63963136 HTTP logits equals cold and restored adapter output.
* de32a199e32 80.010 s. Full TP4 trace of all 52 layers with the post-attention expert format. Five modes bitwise equal across all 27 prompts. Mean of the per-prompt median times (8 repetitions per mode, ms). Final column uses both changes plus configuring a single packet length once per copy loop. It beat the control 27/27 and both changes without packet reuse 22/27, saving .4401 ms on the 128-in point, .3035 on other full pages, .0977 on partial pages. Choose this on the single-page path. Longer prompts retain independent row lists.

| Prompt | Count | Control | Next gather | Row offsets | Both | Both and packet reuse |
|---|---:|---:|---:|---:|---:|---:|
| Point | 5 | 36.2688 | 35.9167 | 36.2141 | 35.8666 | 35.8287 |
| Natural | 13 | 38.0570 | 37.8040 | 38.0255 | 37.7789 | 37.7535 |
| Partial | 9 | 32.9941 | 32.9128 | 32.9753 | 32.9102 | 32.8964 |
| All | 27 | 36.0382 | 35.8241 | 36.0067 | 35.8018 | 35.7780 |

* 7d495cba25f 35.007 s. A designated output rank per row gathers peer BF16 inputs, reduces with the original local FP32 accumulation order and broadcasts the FP32 result. Measured T1024 direct 481.75→348.41 µs, Mamba output 516.73→386.90, GQA output 518.27→387.42. T128 direct 70.90→53.44, Mamba 87.48→79.44 and GQA 87.95→79.64. Verify packed and regular full-model traces including experts before selection.

### Matched profile and eval traffic

* c6f141e3fee. Estimate .08 h device for a measured-prefix trial through 32768 with the same five input sequences as HTTP. Test how much of 43.612 ms is explained by device prefill, and compare union-dependent B16 demand. Estimate .15 h analysis to sum every device step's compulsory reads using actual occupied slots, histories and distinct experts in each eval. Compare with server decode intervals including exposed host gaps. This is a lower bound on executed traffic. The registered 50% gate continues to use only the requested B1 physical case.

* 10482f91275, .034 h analysis through the first check. The earlier c6f141e3fee short runs used the same loaded expert sizes as 24bf08ffbbd. Over 49544 GPQA steps, 148074 active rows at mean KV 15341.7 and 15.39 distinct routed experts/layer/step, compulsory reads 5.2115 ms vs 7.7353 observed, 67.373%. Pro 26734 solo rows at 25155.2, 3.0847 vs 4.5194, 68.255%. No missing rows. The physical replay will supply an independent check of storage.

### Expert read depth

* Estimate .18 h plus .11 h device. An 84-tile up column is issued as seven batches of 12, each ending with a NoC read barrier. Both precisions already have room for the entire column. Compare 7, 14, 21, 28 and 42 against 12, leaving the paired-column split and compute untouched. T128 over 23 layers has ~700 waves and several ms of exposed expert time above the read floor. Assuming 200 unhidden cycles per barrier and three fewer per wave gives .31 ms. A less bursty 7 may beat larger windows if stragglers dominate, as in the paired reader. Test T1024 as well, where many pairs already split across two readers. Keep only with exact full-model logits, multiple input distributions and an improvement at the served point.

* 5cf2b2527e6 compiled all five roles offline in three configurations. T128 and T1024 full-trace tests queued.
* 296a33e7a88, 314.062 s. The rank-owned reduction matched 27000832 logits and 7840415744 saved state bytes for 14 regular lengths with three followups and 30 packed clients with four followups. T128 39.176→38.612 ms, T256 52.181→50.628, T512 73.155→69.935, T1024 116.537→109.864 and T2048 235.205→221.922. 804af7c03c0 additional credit and partial send gains up to .057 and .051 ms for 128 and 1024, within repeat variation. Use mode 2 at 5e05d6cf561.

### Instrumented memory layout

* 20261227-000359-c6f141e3fee, 180.033 s then reset and delay. During timing warmup in Timeline.with_expert_counts the grouped MoE static CB end at 1187968 overlapped the live allocation at 1187328 by 640 bytes. No valid measured prefix on this trial. The served and adapter programs already passed without the timing CB. CB36 used an entire 2048-byte tile for 32 raw uint32s. The last attention counter is at word 31 and the program copies exactly 128 bytes out of it. Allocate those 128 bytes, freeing 1920 bytes while keeping all counters. No change to uninstrumented launches. Estimate .06 h plus .10 h device through 32768. Compare new physical profile against the same inputs as c6f141e3fee, with a separate commit label.

* 20261227-001804-eb55bea889d clean, 221.045 s. Static CB fix retains all stage clocks including attention and MoE writer statistics. [Physical results and attribution](measurements/eb55bea889d.md). B1 32768 4.5515 ms vs 3.1304 read, 68.777%. Mamba, attention, experts and head measured 1453.28, 715.12, 2129.99 and 211.79 µs with gaps of 554.47, 373.29, 433.09 and 18.92 µs. B16 21.3570 ms at 75.81%, 1224 distinct routed experts summed over all layers. T32768 3.952397 s vs .410865 FPU, 10.40%. At the earlier five 128/128 seeds the mean TTFT floor is 23.20955 ms. Since the profiler changed commit this is separately labeled. The tile sizes match 24bf08ffbbd on all 23 layers of each projection and the loaded head.
* 5cf2b2527e6 T128 105.015 s. Mean of medians over 27 inputs at 12, 7, 14, 21, 28, 42 tiles 35.7957, 35.8524, 35.9528, 36.6528, 37.2375 and 38.1957 ms. Seven won 14/18 full inputs by .0092 ms on average but lost all nine partials by .1884 ms. No .31 ms opportunity realized. Keep 12 for T128. Full-model outputs exactly equal.
* ecfb169a396 199.035 s. The single-barrier SSD mode 8 reduced layer 0 from 58.328 to 52.921 µs at 128, 103.295 to 94.400 at 256, 193.391 to 177.478 at 512, and 373.211 to 343.548 at 1024. Expected .682 ms per 1024. Counted inputs and prefix saves exact, default in d0dcd297223.
* 12aea6fffbf combined full-DST QK/PV and direct stack passed exact controls on all 6 attention layers, 21 B16 packs vs solo, and B2/4/6/8 including sparse rows. Controls before and after the variant at 32768 B1 129.27→124.89→128.87 µs, B16 793.00→739.16→788.51. At 1048576 B1 1359.98→1289.13→1356.64, B16 19568.84→18726.22→19484.90. Expected 6-layer savings .415 and 4.804 ms at maximum. Default in 0bd0b4e4cda.

* 5cf2b2527e6 T1024 101.019 s. Same six expert read windows, means over eight full and partial input traces 113.7776, 114.6526, 113.8890, 114.9364, 116.1326 and 117.8008 ms. Only a repeated-input trace benefited from seven. Exact logits, keep 12.
* 1028544ad45, 488.085 s. Owner cutoff 40 with register products passed 160169984 logits, 4992 sampled rank IDs, all 23 MoE route counts and the endpoints of 96 consecutive traces. At 4096 persistent B1/2/4/6/8/16 saved 10.24/10.86/8.25/12.15/27.71/443.44 µs, at 32768 11.40/13.31/5.65/15.02/28.20/446.77. At full occupancy B16 19.78132→19.33455 ms at 32768 on the joint inputs. Use both settings. These timings have different expert populations from the physical prefixes.
* A 5% end-to-end gain at maximum context would require 25.5 s based on 398 s projected for attention plus 113 s other work. Final T1024 attention would need 8.3 ms off each mixer at linear scaling. All 768 worker assignments already use 770 available slots over seven waves. Prior resident KV probe saved .142 ms, leaving MATH and SFPU as the bottleneck. Hiding three PV segments plus two scaling instructions could remove 15.4 ms, but the additional five-tile state pack costs at least 9 ms at 32 B/cycle before synchronization or format changes. Estimated net below 5 ms. Do not change arithmetic to get those gains.

### Integrated default selection

* Freeze the full-precision source, same five compressed expert layers, same mixed vocabulary head, fixed-peak prefill, full-DST decode, single-barrier SSD, Mamba register and owner choices, rank-owned FP32 prompt reduction and single-page packing. Use no overrides. Against eb55bea889d, expect .035 ms B1 and .75 ms B16 improvement at 32768 from final GQA and Mamba, ~.7 ms T1024 from SSD. Exact comparisons against dc8a1160b03 adapter and c6f141e3fee HTTP IDs. Allow .15 h adapter, .48 h API and server controls, .32 h short evals and .18 h replay. Independent server jobs for long evals in case of simulator failure. The CPU maximum fixture is still running. Reserve .45 h for the near-limit cold and restored comparison. Keep at least 23 h available for full qualification and investigations.

* a92c409a7b6 20261227-003550, 279.053 s. All 508559360 adapter logits equal to dc8a1160b03 including cold and cached cases. Top-1, mean and p95 KL respectively short 124/128 .0074504 .0169680, agent 470/479 .0154208 .0195590, long 354/358 .0024776 .0007621. Full Pro turn 481/488 .0007795 .0038069. Worst agent bucket p95 .0772614. All 104 layer checks passed, largest decode relative residual .0095003, and active rows passed.
* 20261227-004029 partial, server used the same loaded formats as the adapter and verified launch settings without external model flags. Point 231.139 t/s, 42.482 ms to first token, 36.300 ms in the adapter, step 4.3264 ms of which 2.9346 is the decode read floor. COMPLETE at 66.61% throughput and 66.37% inverse latency. Host 0/635 scored. Sixteen simultaneous originals averaged 59.079 t/s/user, additional 32K prompt 21.019 s to first token including 16.992 s waiting until the first original finished. Staggered 49.869 t/s, 13.729 s including 8.094 s. Minimum surviving client during prompt admission 18.014/16.682 t/s, target 5. Scheduled a matched 32768 physical profile for the same revision and its actual point prompts (.07 h estimate).
* d0dcd297223 218.04 s. Ten B16 Mamba windows matched state and output with 128-byte clock storage. Before TP 118.803→103.599 µs. A separate SSD release mode 11 sent 8/16 readout tiles early. At T128 52.891→52.655 µs, estimated .005 ms aggregate. T1024 343.683→313.087 µs or .704 ms per 1024 tokens, .57% measured 32768 prompt time assuming full transfer. Exact on T128 and T1024 only. Leave off pending integration.
* becf7444117. Exponential reconstruction at 21 vs 22 operations, raw boundary results exact on all four chips at 409600 values, 40/40 attention tests exact. Last T1024 mixer control 127.028 and 127.341 ms, early and late 125.489/125.533. Projected ~5 s per 1048576-token prompt, ~1%. Leave off on this build, no gain on decode.

* 20261227-004029-a92c409a7b6 validation finished after 1112.159 s. All 22 tests passed in 359.55 s with thinking disabled on the test requests alone. [Each case and sampling counters](measurements/a92c409a7b6-api.md). No failures to classify. Probe 198.332 s. 26720 IDs matched c6f141e3fee, solo, staggered and independent generator. Reused continuation equaled full prefill. API 9665/13947 host-sampled steps, all other phases 0/41635.
* 20261227-005902-a92c409a7b6 224.038 s. B1 C32768 4.5102 ms, 69.407%, B16 20.5642 ms, 78.73%. Against the preceding build .0413 and .7928 ms faster vs .035 and .75 expected. T32768 3.924763 s vs 3.952397, .027634 s saved vs .022 s projected. Five actual 128-token prompts averaged 90.4174 distinct experts per layer. Read floor 20.275 ms vs 1.304 FPU, plus 2.935 ms decode floor, 23.210 ms or 54.63% of measured TTFT. Decode step 67.83% of the measured-format ceiling.
* 20261227-010246-a92c409a7b6. Short runs use the committed 131072-token budget for Diamond and the original two Pro tasks. No change to seeds, task lists, scoring or launch settings. Estimate .32 h including server warmup. Queue the full Diamond run after teacher replay if the same-precision served checks hold. Earlier demand 2994400 generated IDs, at 385–500 t/s and 10% extra generation this takes 1.83–2.38 h plus startup. Running this while the CPU reference finishes leaves room for investigation and the other long tests.

* a92c409a7b6 short evals, 954.205 s job elapsed including startup (.2651 h). [Candidate measurements](measurements/a92c409a7b6.md) cover matched point and floors, per-family attribution, adapter buckets, activity, cache reuse and eval DRAM. Independent grading matched 10/10 Diamond (Wilson 95% 72.25–100%, card 84.8%) and audited 2/2 Pro (34.24–100%, card 59.4%). All ten stops were normal. OpenLibrary 59/59 and Vuls 60/60 required tests passed. The network review found the Debian Go toolchain installation but no fetched fixes. See [evals](evals/README.md) for version, setup and audit details.
* Diamond wall 356.669 s, TTFT 239.26 ms, 109.448 t/s/user, 397.694 active total, 397.072 wall. Pro wall 312.264 s, 212.01 ms, 218.053 user, 218.045 active total and 125.615 wall. Host steps 0/44461 and 0/39225 respectively. No preemption or excess prompt work. At measured live rows and expert assignments decode sustained 68.235% and 69.075% of DRAM peak. The independent performance check found matching elapsed intervals, formats, launches, tasks and scores.
* 20261227-011841-a92c409a7b6. Keep the original 83-turn teacher plan for a direct check against c6f141e3fee. Compare every output column over 19449 positions and all directly aligned FP32 predictions from the selected full turn.

### Full Diamond and long-context qualification

* 20261227-011841-a92c409a7b6 clean, job 506.080 s, teacher forcing 230.480 s, 19366/19366 host steps by design. Every one of 2549219328 logits over 19449 fixed IDs and 83 turns was bit-identical to c6f141e3fee. On the 488 CPU-aligned rows all 63963136 logits equal cold and restored adapter output. Top-1 481/488 (98.566%), mean KL .0007795023, p95 .0038068541. This uses an isolated teacher driver. The benchmark server does its normal draws.
* Use a92c409a7b6 for the long suites, the full served and physical sweeps and the remaining maximum-context test. The short trials passed with the preselected prompts and unchanged scoring. GPQA Diamond uses all 198 items in their original permutation, seven clients with a 131072 output budget, thinking on, temperature 1.0 and top-p .95. No adaptive item selection or score-based early stop. Estimated 2–2.6 h with startup. Investigate failure modes and the difference from the card before deciding whether any implementation change is justified. A speedup cannot be chosen on a score fluctuation.

* CPU maximum fixture completed 03:07:41 UTC Dec 27. Pre-restart logged layer time 43620.65 s and resumed elapsed 46233.75 s, 24.960 h combined excluding lost work between the last original save and the planned restart. The checkpoint preserved through layer 19. Resumed layer 20 and completed through 51, final attention 12403.4 s. Confirmed 1048576 input IDs, finite FP32 scores for all 131072 entries on positions 1048191–1048575, 351/385 rows selected by the fixed mask. Accuracy job queued behind Diamond at 193/198 returned, same adapter and precision as short runs. Estimate .30 h device. The cold path executes all 1048192 prefill tokens and 384 teacher-forced steps. The second request must register a physical prefix hit and reproduce every logit.

### Diamond gate on a92c409a7b6

* **Missed, 156/198 vs 159 required.** Wilson 95% interval 72.57–83.91%, card 84.8%, difference −6.01 points. 20261227-012758-a92c409a7b6, original task manifest and grader, verified launch and loaded projection formats. The full server and evaluator used identical commits. 6375.320 s including startup, 6113.647 s eval wall vs prior 2–2.6 h estimate. 135 passed both this and the 65536 trial, 25 failed both, 21 newly passed, 17 newly missed. An uncontrolled score comparison cannot separate sampling variation, output length and precision.
* Each prompt and ID sequence verified. 197 normal stops, 40 valid wrong answers, one capped reasoning loop (#26, period 46 from generated position 34352), and one response giving the correct letter in prose without the required separate answer line (#173). Preserve both misses. The non-English spans on #8 and #66 were confined to reasoning, also seen in the previous trial. No grader correction. 146/170 for responses up to 32768 IDs, 10/28 over that. The source card omits Diamond prompt, answer extraction, seed, attempt averaging, token budget and harness. No evidence of an extra system prompt. The [eval notes](evals/README.md) include the prompt policy and difficulty breakdown.
* Begin exact-ID diagnosis. Estimate .6–.95 h CPU, .25 h TT for #26 around the start of the loop and ordinary ending windows on three incorrect tasks, each with a similar-length correct control. In parallel, test head fidelity and device sampling against FP32 scores and a high-precision oracle (.32 h CPU). This diagnoses the committed build. Keep the original tests unless an independently justified model improvement earns a new qualification.

| Eval | Slots | Wall s | Generated | TTFT ms | Active t/s/user | Active t/s | Wall t/s/slot | Wall t/s | Host/steps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| gpqa198 | 7 | 6113.65 | 3098641 | 102.83 | 75.798 | 508.096 | 72.406 | 506.840 | 0/483974 |

Active user rate uses inter-token intervals. Active aggregate divides their count by the union of server decode intervals plus exposed gaps. Wall rates count all generated tokens including first tokens.

| Eval | Prompt | Cache hits | Submitted | Excess | Replayed | Preemptions | Prefill s | Prefill share | Idle s | Gap µs/pair |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| gpqa198 | 48163 | 0 | 48163 | 0 | 0 | 0 | 11.149 | 0.183% | 5.493 | 1.924 |

Prefill share uses observed prefill and decode intervals. Idle is time outside either interval. The gap counts positive delays from a decode result becoming ready to the next submission starting, averaged over adjacent decode pairs including overlaps. Excess is submitted prompt tokens minus cache misses.

| Eval | Routed steps | Live rows | Avg KV/row | Experts/layer | Read floor ms | Step ms | DRAM | Live rows/s ceiling |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| gpqa198 | 483974 | 3098640 | 22971.5 | 30.19 | 8.9857 | 12.6001 | 71.314% | 712.52 |

KV length is weighted by live rows. Expert count averages distinct routed experts per layer and step. The ceiling counts all dispatched live rows, including asynchronous steps whose output is discarded. Read floors use the loaded projection formats. Only fully observed periods get a DRAM percentage.

### Maximum context accuracy defect

* a92c409a7b6 20261227-031414. Missed. Elapsed 614.075 s, normal runtime close and nonzero check status. Cold and physically restored logits (1048064 hit) matched exactly. Against FP32 306/351, 87.179% vs 96% minimum, mean KL .0440984 vs .016 and p95 .2015232 vs .020. The first three buckets had 112/128/110 selected positions at 83.929/89.844/87.273%, p95 .177059/.232646/.186370 vs .085. Final one position 100%, KL .010844. Keep 1048576, pause other long evals. Use a full BF16 expert and head control (.20 h), a per-layer capture of last 16384 TT states, all KV and suffix prefill QKV/mixer (.40 h), and independent residuals from FP32 layer 42 and layers 0–5 (estimate .75–1.5 h). Preserve the old maximum logits to check instrumentation.
* The original 1023×1024, 512, 128 and 384 decode sequence passed an independent host replay of every input, table, slot, valid length and selected logit index. The first index was 1048191 as required. Maximum-position FP32 logits rounded to BF16 alone give .000246 mean KL. Checkpoints through the final attention layer permit suffix isolation. Test the cause before changing the production code.

* a92c409a7b6 uncompressed BF16 experts and BF16 head, 20261227-032439, 679.154 s or .189 h. 303/351, mean KL .0435284, p95 .1968456. Cold and restored equal. Missed even without BFP8_B, so casting the compressed weights back to BF16 does not resolve the defect. On the default run all 196 rows with an FP32 winner margin of at least one logit agreed, all 45 disagreements were in the remaining 155. The disagreement rows have mean FP32 winner probability .2566 and mean KL .126656. The 306 agreement rows have mean KL .031959. All are retained in the scoring mask.
* 6a485950161. Check that capturing intermediate states preserves logits at the already verified 32768 (.08 h) before the maximum run. The first saved boundary is at 1032192 and the last at 1048576. Include KV from all six attention layers. 6d433e08702 estimate .08 h per variant. Force all 1048576 post-42 FP32 states through layers 43 to 51 on TT with the selected and uncompressed expert matrices. This isolates late production layers independently of error accumulated by the first 43.
* ca4e0c5056d diagnostic. On 607 independent reference hidden rows the mixed head with BF16 logits gave mean pre-truncation KL .00011304 and T1 p=.95 mean total variation .002902. Full BF16 .00009289/.002738. Subtracting a global 20 before the final pack then restoring it in FP32 projects .00003251/.001246, leaving the top-p input shifted uniformly. The Q40 arithmetic alone accounts for ~.0000053 mean total variation, no observed bias in 8388608 CPU draws. Opt-in probe only. Expected cost 2–15 µs per decode. This cannot explain the larger maximum-context error.
* 6a485950161, 180.058 s. The instrumentation created eight persistent program buffers after capture, which allocation tracking caught before the first replay. Warm the DRAM-residual observer while slots are invalid before preparing adapter traces. Tracking stays enabled. Retry on both lengths after checking the 32768 logit equality.
* 6d433e08702, final nine layers only, shipped trial precision. 84.02 s. An FP32 input after layer 42 for every position gave 337/351 (96.01%) and .001742/.005399 KL. This is a diagnostic, with no change to the full model score. Layer 42 or earlier accounts for most of the divergence. Test the same intervention on the first five layers at the original positions with the same 351-token mask, estimated .25 h per full run. Compare to the complete model and the final nine. Only the CPU reference creates the injected residuals. Never use them in service.
* 8df9c01ca0f 20261227-034023, 290.08 s. Zero logit delta over 50,462,720 entries on the 32K control with capture, all coordinates and all 52 residuals available. 6d433e08702 20261227-034514 uncompressed tail with injected FP32, 342/351 and KL .0008812/.0019208. Full model uncompressed was still outside the bounds. Queue the paired isolated head test (108b606573e, .08 h) after the full capture.
* 32K control. Restore device Mamba states, propagate individual blocks in FP32 on the TT inputs and compare branch changes. Worst layer decode error relative to its update .00877 over 23 recurrent layers. For 20 of 23 expert layers the largest local branch error was at a row where BF16 rounding after input normalization changed top-six membership, 99 of 8832 rows overall. Peak single-row error .49815. Test an opt-in second component only on the route projection, estimate .4 h. Reuse the same weights and transmit a BF16 remainder to four gate workers per tile, then accumulate both FMAs in FP32, within the same layer launch. Incremental FPU work per gate worker 84 HiFi4 tiles × 64 cycles at 1.35 GHz = 3.98 µs in the critical path without overlap, .092 ms over 23 layers at B1. Four workers per row read an extra 84 × 64 B at B1, a receiver floor of .124 µs on a 32 B/cycle port. At T1024 eight such groups each add .672 MiB per row-tile group of four selectors, ×4 for four rows of tiles, about 172032 B extra per receiving worker. Check top-six, FP32 agreement and speed before any adoption. Independent controls use the exact captured K/V and carries before the last 1024 inputs with CPU FP32 thereafter to separate historical and local drift.
* Precision of gates. 3493f370e11 (estimate .4 h, .05 h through SFPI compilation including the descriptor) plus ea01e21ff7d (.02 h to build the probe, .07 h estimated on the board) test the new projection. Both sides of every gate share the same constant weights. SFPI passed B1, B16 and T1024. On CPU fda46f27af4 adding the BF16 remainder after the upper part cut 99/8832 disagreements to zero in the 32768 control. Compare actual device routes on the same 1024 positions including prefill, B16, B1 and T128 with the most sensitive rows first. Unmodified checks still decide acceptance.
* 32bfdacf6c2, long control. Reconstruct the last 1024 rows with all FP32 blocks after restoring the observed history. Condition the first 384 of 1408 captured positions on per-layer TT inputs to initialize the carry. Keep TT K/V before the 1024 boundary. Recompute K/V after that. This produced 354/358 matches, KL .001798/.000295 in 162 s (.045 h, estimate .06). The final hidden state differed from TT by relative L2 .08793. The same match count as TT alone can mask substantial internal changes.
* Entropy diagnostic (.01 h). Over the pinned scoring masks, FP32 mean top-token probabilities were .60272 short, .95093 agent, .96188 long and .61235 maximum. Mean entropy in nats 1.6474/.1836/.1127/1.5956, fraction of top-two margins below 1 logit .4141/.0522/.0475/.4416. RMS difference after removing each row's vocabulary mean .15047/.26557/.21560/.37109. The maximum trajectory is much less predictable than the 32768 control. At 1048576 correlation of per-row KL in the compressed and original-weight TT trials was .9960, compared with .0820 between the compressed model and the injected post-42 trial. This supports looking upstream of 42.
* GPQA cohort. Seven CPU controls, estimated .6 h, completed in 36.12 min. Task 26 had one of the 896 observations outside the FP32 top-p set, 29 tokens before the repeated sequence. FP32 already predicts 125/128 of the sampled IDs. Verify pre-sampling probabilities with a6ffecbc913, estimated .25 h. Further variants will use the same evaluation questions and grading.
* 8df9c01ca0f suffix at 1048576, 20261227-034657. Exact for all 50462720 logits, 844.18 s (.2345 h). All 201326592 bytes of the first 32768 K,V entries match the shorter control across six layers. All 16000 observed prefill K,V rows agree with projected replicas. The fitted gate experiment uses the observed residuals for measurement only. Relative hidden error at the first five layers compared with independent FP32, prompt then decode, was .00209/.00204, .00799/.00456, .00606/.00416, .01344/.01979 and .01003/.01250. Prompt median errors remain small, but an individual prompt row at layer 3 differs by 86.25% of its hidden norm. Separate local gate changes from inherited input error using independently recomputed top-six sets for all 16384 rows (.04 h).
* 497fd681bbe 16000 prompt rows. At layer 1, changing the gate input precision alone would change 87 top-six sets. Using TT residuals and exact FP32 routing changes 268. Combining TT inputs and BF16 norm changes 298. Those rows account for 87.82% of branch squared error. Layer 3 gave 121 / 504 / 521 and 90.81%. On 384 decode rows those counts were 3 / 4 / 5 at layer 1, 3 / 9 / 8 at layer 3. Gate precision alone cannot fix all upstream changes. A scratch CPU command initially lacked TT_METAL_HOME. Ran with explicit checkpoint directory. Elapsed .01 h. At L5 the last 3712 prompt rows had .01298 relative error, then at L42 .10248 on the last 16000. On 384 decode rows .01178 then .09706 respectively. The K-only correction bound on the final 16384 rows was negligible. Details in tt/ATTENTION.md.
* 108b606573e 65.01 s (.0181 h). On the actual head and sampler subtracting 20 before the pack reduced mean TV at top-p .95 on 128 short rows .008949→.004502 and 479 agent rows .001343→.000379. Paired B1 head medians changed by −.06 and +.33 µs. Include in trials with the gate correction. ea01e21ff7d 72.04 s (.020 h). On layers 38,47,1,22, correcting the normalized inputs reduced route errors from 40 to 7 in 4096 positions and from 37 to 3 in 512 rows with narrow margins represented first. Both versions preserved exact decisions and partials for the same rows at T1024/T128/B16/B1. Paired B1 cost 7.71–8.59 µs per layer. T1024 overhead 99–156 µs, T128 2–21 µs. Trial the two changes together against all trajectories. Estimate .12 h for short through 32768, .22 h at 1048576. Preceded by a6ffecbc913 GPQA cohort and 94a88c3df0c early intervention.
* Estimate .12 h for CPU decomposition of expert error on fixed top-six sets. Separate the error induced by the normalized input, gated activation, route scale and TP partials. Seven FP32 and rounded variants share the same weights and are compared to the full-precision contraction at the same inputs. Restore only the precision supported by this bound. Independent Mamba and collective probes target the upstream branch error.
* 0a0847934f8 (52.57 s CPU, .015 h plus .03 h preparation), decomposition on the 384 final decode rows of 1,3,6,13,22,38 from the 8df9c01ca0f maximum capture. Fixed FP32 assignments and inputs. Observed range of relative branch L2 error from BF16 rounding the normalized input .000656–.001636, gated activation .001267–.001549, gate coefficient .000539–.001186, partial before summing ranks .001391–.001601. With all these roundings .002327–.002942. With paired components and FP32 scale and partials, .0000021–.0000033 in the CPU approximation that omits accumulation error. Weight rounding is outside this control.
* Opt-in CASCADE_WIDE_EXPERT. Budget .65 h development and .16 h hardware, first try the early layers. Stay in the same layer program. Supply a second BF16 component of normalization and of the routed activation to the up/down matmuls. Add both products in Dst before continuing to the next K tile. For the 16-bit stored gate replace BF16 by a biased fixed-point encoding with quantum 1/8192. The same code 0x3f80 still means unity for shared experts. For additional precision test a36e63d7167 TP partials separately with daed7b7dc59, estimate .12 h. B1 extra math critical path 84 up + 120 down HiFi4 tiles × 64 cycles / 1.35 GHz = 9.67 µs per layer without overlap, plus routing. At T128 about 30 waves each adding 84 + 90 tiles, .247 ms per layer. Extra multicast payload of 30 × (84+90) × 2048 bytes per worker per page gives a further .247 ms at 32 bytes/cycle if serialized. The cost may preclude full-model use. Start with layers where a small upstream change affects the largest number of subsequent routing decisions.
* 32bfdacf6c2 conditional FP32 replay at maximum context, 463.71 s, plus 360.32 s for the independent local branch estimates. 310/351 mean/p95 KL .039256/.178768 vs 306 and .044098/.201523 on the device. The recurrent boundary was propagated from the device state 16384 positions before the end using independent device inputs through position 1047551. Use the stored TT KV pages before the last 1024, then recompute all 52 blocks entirely in FP32. Relative to the exact saved post-42 residual, the reconstructed suffix has .090606 relative error vs .097570 on the adapter. Error in the history dominates. Start recovering layers 5–18 beyond the independent full post-4 states, estimated 8.1 h CPU, .08 h active. Full SDPA itself took ~3.5 h per attention layer in the first run. Preserve both the separate right-aligned L5 check and the original FP32 teacher. TT experiments remain independent.
* e53017fe8e9 and 9457b61ed9c, approximately .13 h to first paired test including 25 offline SFPI objects, hardware timing and accuracy pending. Precision probes use the original BF16 expert matrices. Also queued cbbb7171941 to inspect the FP32 Mamba decode path against the isolated goldens.

### Exact GPQA replay and maximum-context intervention

a6ffecbc913 froze the a92c409a7b6 runtime for this measurement. Job 20261227-040320 ran 952.22 s (.2645 h), using original stream token IDs including reasoning. Replay each prompt in 1024-token chunks and teacher-force all generated inputs to the requested window, 128 rows apiece. Each row uses the same history for the device and CPU. This conditional comparison checks likelihoods along a trajectory. It cannot predict whether a new sampled trajectory would solve the problem.

| Task | Window | TT vs FP32 top 1 /128 | Mean KL | p95 KL | FP32 top 1 vs selected /128 | Device top 1 vs selected /128 |
|---|---|---:|---:|---:|---:|---:|
| 120 | final | 127 | .002853 | .009766 | 99 | 99 |
| 25 | final | 127 | .001658 | .007258 | 117 | 116 |
| 38 | final | 125 | .002105 | .009549 | 97 | 96 |
| 47 | final | 127 | .002792 | .012222 | 112 | 113 |
| 162 | final | 124 | .001553 | .006389 | 121 | 121 |
| 168 | final | 126 | .001147 | .006907 | 125 | 125 |
| 26 | loop onset | 128 | .000853 | .002699 | 125 | 125 |

Across these 896 positions the builds agree on 884, mean KL .00185166, p95 .00906471 and maximum .06917694. In all six completed responses both models rank the emitted letter first, including the three wrong answers. FP32 probabilities for those six letters are at least .999989. The same holds for every final stop with probability ≥.99975.

In question 26, 29 positions before the exact repetition, the most probable token 94019 has p=.959468 in FP32 versus .943465 on TT. The selected token 114751 has p=.037550 versus .053227. With top-p .95, only TT includes that draw. The logit margin 3.24071 vs 2.875 differs by .36571. The repeated sequence itself has identical top choices on both paths. This evidence favors reducing numerical drift before sampling. It neither justifies changing the nucleus cutoff nor establishes causality for the loop. Keep the original score, seeds and cap.

### Verify intermediate precision on live rows

* Estimate .08 h to capture all uncorrected sigmoid outputs in the selector, before score bias and elimination, .05 h hardware. The 7/4096 remaining differences on the 32768 capture with two BF16 activation components warrant separating the scalar sigmoid and projection arithmetic from the small sixth-to-seventh margins. Replay the fixed-point selection on CPU and check bitwise identical IDs and replica scores. The instrumented descriptor is restricted to prompt diagnostics.
* 351c4dc022a adds the prompt half of the Mamba trial, including the SSD prefix, post-convolution projection and carry. Compare on 32, 117, 128, 256, 401 and 1024 rows with the full FP32 TP partials. Estimate .12 h board time. See the reference and kernel notes for individual estimates.
* 94a88c3df0c, 20261227-041913, 599.14 s (.1664 h). Feed every FP32 teacher output through layer 4 directly into layer 5, keeping the original full length, tail, page geometry and scoring positions. The 47 device layers then yielded **297/351, .075477/.392504 mean/p95 KL**, worse than the full graph. Centered logit RMS .45774 vs .37109. Per-position correlations with the original run were .618 for KL, .772 for centered RMS and .380 for whether the winning token differed. By comparison, changing only the storage of late expert and output matrices gave .996/.995/.939. Precision in the first five alone does not explain or resolve the miss. Test precision throughout, and inspect intermediate interventions from 367a0cdc3c8 as the CPU states become available. Each later intervention costs at most .17 h at the measured early timing. The post-0 intervention cannot test the middle layers independently so is lower priority.
* e82689a39e5 and 367a0cdc3c8 .03 h development including detecting and correcting a CPU PyTorch stable-sort dimension requirement before hardware. Pair with T1024 in the same 32768 control and layers 38,47,1,22.
* Combined probe plan. Compare against the .016/.020 mean/p95 maximum-context limits with the original full trajectory, no injected states. Test full history precision if the individual paths are safe. With 23 expert layers the added gate work costs .177–.198 ms per decode at the isolated timing. The two expert projection corrections add 204 HiFi4 tile products per critical worker at B1, 9.67 µs per layer of arithmetic if uninterrupted, plus movement and synchronization. TP and Mamba bounds appear in the component notes. The 231.14 token/s candidate has 1.42 ms per step and 13.52 ms TTFT headroom to the served gates. Estimate .12 h/short comparison, .25 h/maximum run, .16 h to examine failing stages, then re-evaluate using real timings.

* ea01e21ff7d, 20261227-042913, 71.02 s plus automatic reset after TT_THROW. The new grouped gate paired with the resident cross-chip slab enlarged static CB16 for every worker. Warmup caught an overlap from 1203968 to 1235072, 31104 bytes. No trajectory measurements. Keep the allocation check. Reuse the worker slab above 128 KiB for CB60, leaving the expert accumulator at the actual row depth. In the two-component expert path, stage low gathered tiles at +315392, keep normalized rows at +65536 for the gather, and reuse them only after the last wave barrier when CB16 becomes ready for TP. Workers x0..9 hold the low inputs. Link helpers use column 10. The generic cache needs explicit offset flags. Estimate .08 h fix and .12 h rerun. The already queued probe on the earlier commit may also encounter the allocation guard.
* b5b0e7e7a41 .033 h through commit. Rerun the combined routing/centering experiment and check the compensated expert program with FP32 partials in the new layout. 367a0cdc3c8, 20261227-043453 (8.01 s) the score diagnostic tripped the unsplit-gate assertion because the generic default for decode is split. The grouped branch already ignores the decode-only switch. Select unsplit explicitly in this diagnostic. Estimate .018 h change, .03 h hardware.
* daed7b7dc59, 20261227-043207 (6.00 s). The FP32 TP probe produced 3828 different coordinates of 10752 with maximum absolute error .00390625 on B1. The test uses eight nonzero products per rank and exact binary32 sums. Keep the check and inspect partial products before communication with 84597e6084e (.02 h). In parallel, permit isolated diagnostics only.
* 9457b61ed9c, 20261227-043214, .0175 h. The earlier wide expert probe ran unchanged before the slab revision. All three layers matched bitwise across T1024, T128, T32, B16 and B1 in each precision, including selected IDs, chip replicas and replay. No static clash here. The memory growth for the pure gate on the 128-row prompt had been much larger because the CB16 extension was from 4 to 42 tiles. Relative L2 of branch errors in matched T1024 rows went .002321→.001416 (layer 1), .002614→.001553 (3), .002839→.001644 (22). ID misses 6→2, 2→2, 13→2. The remaining error is close to that predicted for the BF16 TP partial alone. Measured B1 cost +21.28/+23.4/+19.55 µs per layer including the new gate. T128 +353/+418/+518 µs, T1024 +2640/+2671/+2629 µs. B16 +104/+112/+82 µs. Expect +.49 ms B1, +9.9 ms T128 if applied uniformly over all 23 expert layers in place of BF16, ignoring the extra weight cost of removing tail compression.
* cbbb7171941, 20261227-043317 .0039 h. Isolated Mamba 32-step B1/B16 identical. Branch error at 0/2/4 .0002644/.0004360/.0000655. 351c4dc022a, 20261227-043331 .0225 h. All six lengths 32–1024 passed, including partial prompts and resumed decode. T128 median input/scan/post 529/154/234 µs at layer 0, 479/156/230 at layer 2. T1024 3554/1134/4838 and 3528/1133/5103. Test the staged sender and post optimizations in 86d2dd075e7 (.09 h hardware estimate).
* b5b0e7e7a41, router-plus-centering comparison 20261227-043501, .0614 h. L1 repaired, exact cached results. Short 124/128, .009208/.022817 KL. Agent 475/479, .015505/.023574, peak bucket p95 .134029. Long 356/358, .004116/.000228. All three missed at least one limit so decline this pair as a build on its own. No maximum run on this weaker configuration. The original default remains unchanged.
* b5b0e7e7a41, 20261227-043843, 68.02 s. With full TP precision the same cross-width test passed, T1024 layer 1 branch relative error on matched rows .001853→.0001745, B1 .001400→.000203, additional 20.43 µs per decode. Try all uncompressed experts, precise Mamba and FP32 partials with bb7772f6831 against the adapter tests.
* Probe budget .24 h development and .08 h board. At T1024 the 54-wave first expert cost 6.00 ms vs 3.37 ms. At T128 the original trial added 353–518 µs per expert, using two consecutive 10-hop horizontal exchanges in each direction. Two independent packets share a hop acknowledgment and a readiness counter without changing the arithmetic or payload. On one 84-column exchange 9 hops and one barrier can be saved. With 30–31 waves, 2 exchanges and 80–180 cycles per acknowledgment, the bound at 1350 MHz is ~32–74 µs per T128 layer before barrier savings. Also test retiring consecutive high/low columns together and reusing the two shared expert weights and next input gather during that retirement. For T1024, restore the 5-worker local ring for 15-column assignments. It changes the producer traffic per full wave from 6×15×2×2048 = 368640 bytes to 73728 plus local hops (≤278528). The critical byte bound is small, but it cuts 144 initial packets per source and concentrates the remaining hops between neighbors. Measure with schedule toggles and assert identical outputs for the same inputs in both precision paths.
* cd7170ac885, ~.023 h through first commit of the paired hops, additional .01 h preparing measurements. Exercise options 0 (control), 1 (two packets per hop), 3 (also signal completion at the ring and circulate inputs on half rows, keep the shared weights resident at 128), 7 (also overlap the prefix and pack the next 128-row input).
* 86d2dd075e7, 70.02 s. Identical values and saved states in the isolated Mamba timing comparisons on layer 2. B1 124.74→77.03 µs and B16 232.61→208.08. T128 input/scan/post 483/155/237→99/100/175 µs, T1024 3526/1137/5087→630/572/893. Use those schedules for the maximum precision trial (state 3, relay 11, scan 2, return 1). Estimate .27 h at maximum length. Same arithmetic as the isolated comparison.
* 84597e6084e, 20261227-044101, 9.01 s. Original strict synthetic projection assertion still fails on real arithmetic, including 957 differences per 2688 columns in the first signed experiment. The emulator independently inferred from the earlier probe then matched 677376/677376 signs, subsets of products, rank and residual outputs. First pair of terms share a 16-column face, aligning the high products changes each of two ranks by 2/1024 at column 18. Transfer and skip were exact on the observed terms. Check across widths with d9e7debd631. This is separate from the failed ideal FP32 arithmetic test.
* bb7772f6831 score tap, 20261227-044111, 11.02 s, stopped at the exact dtype check because TT IDs are int32 and CPU sort returns int64. 9a83da2e651 widens captured int32 to int64 losslessly, keeping zero tolerance and the dtype check (.017 h through commit). Rerun estimate .03 h.

### Trace adverse KL positions

* bb7772f6831, 20261227-044122, 198.05 s. Combined expert and recurrent precision, FP32 cross-chip partials and centered logits. Cached matches cold. Short 125/128, .005992/.006955. Agent 473/479, .010075/.011340 **missed** because the 112 selected positions in 767–894 have p95 .172923. Long 355/358, .006687/.000330 **missed** mean. At position 32840, KL 2.08056 contributes 87% of the total despite the same top choice (FP32 p=.363 vs TT .974). Five largest terms contribute 96.59% at long and 74.11% on agent. Use the 12 highest-KL positions per fixture for layer error analysis. No change to the scored sets. Estimate .10 h implementation, .50 h two CPU regenerations at low priority under load, .22 h for the two device captures.
* d9e7debd631, 20261227-044440, 28.01 s. Zero differences in 85542912 tests of captured projections against the alignment model on 11 widths including both residual signs and formats. Arithmetic vs the unrounded FP32 projection differed in 33697648 entries, maximum .0078125. cd7170ac885, 20261227-044509, 24.02 s. The new relay assertion ran before the line exchange default was selected. Relocate the same assertion after resolution (.02 h). Trial again.
* 9a83da2e651, 20261227-044533, 26.01 s. All 128-way gate vectors replicated exactly and the CPU integer selection recovered every device top-six. On 4096 positions with compensated inputs the simulated split plus FP32 dot has zero misses. The device changed seven sets, each on FP32 sixth–seventh margins ≤.00009156. Mean absolute sigmoid deviation from the full FP32 gate on the same inputs .00005528, .00005373, .00001506, .00003471 (38,47,1,22), versus .00027427, .00025728, .00007208, .00016527 before compensation. Assess the arithmetic gap against the measured FPU rounding and alternatives.

### Gate alignment and two-component weight test

Model the high product on the first 24 unfiltered positions of each of the 1024-row gate captures 1,22,38. Clear all but 6 and 4 mantissa bits in the activation and weight respectively. Round that product to a common quantum 2^(maximum sum of input exponents − 10) before completing the dot. Group sizes K2/K4/K8/K16 have approximate correlation .36/.65/>.999/.66 with the observed signed error of the original dual activation gate. The K8 prediction left RMS .00000075/.00000143/.00000215 vs .00002028/.00004818/.00007218 raw. The evidence favors a group of eight within the 16-column face. The 8-tap sparse transport case could not distinguish these sizes since its only close pair is at 0 and 1. This explains most sigmoid error without changing the nonlinear function. Estimate .08 h CPU analysis, .045 h observed total including scripting.

Rerun the K8 model on 16 unfiltered positions in layers 1,22,38,47. Predicted RMS 19.72/47.13/74.23/73.27 ×10⁻⁶ with the current split. Use 5 activation and 4 weight fraction bits on a shared grid per eight lanes, then represent remainders separately. Predicted 1.22/2.40/4.79/4.04 ×10⁻⁶ under an idealized final correction. Test all four terms on the device. Keep original gate weights exactly recoverable and retain the same top-six. No offset fitted to fixtures. The additional 688128 weight bytes per chip per layer have a 1.344 µs B1 DRAM floor. Two extra products every 84 K tiles cost a further 7.96 µs of full-tile HiFi4 arithmetic per selector with ideal overlap. Re-streaming both planes in T1024 costs up to 44.04 MB on 16 workers per layer, .086 ms at peak. Estimate .25 h implementation, .10 h performance and score probes before any integration.

* 64f0b24aa2f paired gate, .03 h implementation to commit. A concurrent git index lock temporarily blocked the first commit. It cleared by itself, no files removed. 25 offline SFPI builds succeeded for B1, B16, T32, T128 and T1024, including the paired relay branches. bdbe22296fb reference/gate_alignment.py independently reproducible CPU control (.03 h including script and replay) matched measured original RMS and K8 predictions above within rounding. 77.04 s to regenerate CPU L0 at 33152 while other CPU controls run. f0cba85d626, the 1024-row trajectory regenerated through all 52 layers in 298.27 s, exactly matching all 513 final logit rows including excluded positions.
* **bb7772f6831 maximum trial**, 20261227-044559, 770.21 s (.214 h). All expert weights BF16 with high and low activation products, high precision Mamba, faster Mamba staging, FP32 TP partials and centered logit pack, attention unchanged. The original cold and resumed logits agreed. 309/351, 88.034%, KL .0682513/.3232261. Missed despite 3 more top choices agreeing than on a92c409a7b6. Buckets 112/128/110/1 selected with top-1 85.714/88.281/90.000/100%, KL p95 .266837/.324514/.293761/.002077. Keep this a diagnostic. The paired trigger and upstream gate precision tests are independent of this maximum run.
* Queue estimates .08 h per Mamba grid split including identity and bitwise checks, .07 h for both attention operands at 19 and 33, .04 h paired transport comparison plus .05 h on next-group staging, .18 h for expert transfers with two new gate planes. The supplemental query correction work estimate is .12 h board including the 1M post-4 teacher. The CPU-only estimate for 26 rows changes layer-5 update relative error .001396→.0002482, post .000648→.0001152. Extra compute bound from the second score product is 86.7 ms over six layers for a last full 1M T1024 chunk and ~44 s for complete 1M. Actual SFPU and SDPA arithmetic is outside that estimate.

* a2ffd30a2af 114.02 s. Shared-grid Mamba operand split at 3 bits, K16, decreased branch error T128 from .000280/.000566/.000862 to .000176/.000404/.000771, B1 .000271/.000432/.000463 to .000100/.000162/.000267 at layers 0/2/32. Exact B1 vs B16. K8 comparison in progress.
* 967256a833b 69.01 s. Exact cross-width K,V and output for attention at layers 19 and 33. Double component QKV projection input plus double component O input reduced T1024 post error .027527→.010531 and .002073→.001744. Layer 19 cost +23 µs B1 and +120.5 µs T128 vs control on the same TP. Measure the extra Q projection component for scores and the K8 split.
* 983f03c3b35 66.02 s. Exact same layer outputs at T128/T1024 for the paired hops, local circulation and overlapped prefix. T128 2021→1814/2096→1858/1897→1646 µs, T1024 6000→4921/6078→5014/5991→4939 µs (layers 1,3,22). Schedule 7 won all six. Keep for wide experts pending adapter check. 281f2cbc966 27.01 s. BF16 TP control matched all 85542912 emulator comparisons, absolute error vs real sums up to .350586 vs .0078125 with FP32 partials. BF16→FP32 per projection 36.50→37.33 µs B1, 43.02→51.53 B16, 78.00→96.25 T128, 389.03→499.74 T1024.
* f4ae88f323a (.05 h planned, .034 h actual). Extend the storage record, read from the instantiated model. The primary prefill floor stays based on useful model work. The supplemental table counts extra operand products by layer, including four per compensated SSD contraction. DRAM increases at B1 by 16038912 bytes if all gate weights use two planes and the recurrent history of the convolution uses FP32, 19218432 at B16. Tested accounting for both widths, SSD/attention/projection factors, prior descriptors and invalid descriptors without a device. Trial31a combines the measured schedules and both attention operand improvements with K16 recurrent alignment at three bits (.10 h estimate).
* bb7772f6831, 20261227-050328, .0859 h. With all layer residuals captured, logits remained exact across 67239936 entries of the agent comparison. The leading 12 KL terms comprised 91.7% of total divergence. At the leading error (position 784), relative residual L2 went .0004→.0014 at layer 5 and .0014→.0105 at layer 12. On the device inputs FP32 ranking would first change at layer 13 (margin .00058) and 14 sets changed in all. Relative error .140 at 22 and .792 at 51. At 785 and 787 residual error also jumped at layer 12, from .0017/.0027 to .0095/.0133. Decompose inherited Q and KV differences and quantization on the full 1024 positions (.06 h estimate).

* 2df5dde784c, .02 h to run including setup. On the 12 leading agent KL terms, mean attention branch L2 errors .00315/.01981/.04217 at layers 5/12/19. With the same incoming TT residuals and all projections recomputed in FP32 these are .00084/.01054/.03511. At 12 on exact inputs, rounded BF16 K,V alone cost .01175, device K alone .01687, device V alone .00767. Both device caches plus fresh FP32 Q on the device input .01930. Including approximated Q rounding .01936. This motivates retaining the lower K bits even though the earlier five-position control was less sensitive.
* 7faa5f8f6d3, .024 h. K8 on layers 0/2/32 improved T128 projection error .0000772/.0001066/.0001244→.0000703/.0000965/.0001084 and branch .0001721/.0003959/.0007493. B1=B16 branch errors .0000920/.0001546/.0002307. L2 T128 elapsed 361.78 µs vs 360.29 before grid alignment.
* 64f0b24aa2f, 30.01 s. 4096 router decisions at 38/47/1/22, 40 top-six differences with BF16 input, 7 with a low activation, zero with two weight planes as well. Last two alternatives RMS sigmoid errors 73.88→1.67, 79.36→2.02, 19.47→.73, 46.97→1.29 parts per million respectively. 898e64a031f, .013 h, all ranks and partial checks passed. Starting TP transfers earlier gave T1024 +11.77/−.03/−11.73/+1.44 µs savings on 0/5/1/22 and inconsistent smaller batches. Leave disabled.
* Trial31b estimate .09 h. Apply K8 across the recurrent projections, mode 4 including Q and paired gate planes to the preceding full compensation probe. Measure allocated DRAM after KV creation to budget additional precision. Two BF16 key planes across two layers add about .54 GB per chip, or .033 ms B1 peak read time at 32K. Keep all token slots.
* 844b32ebbd6, .044 h. All checked attention widths T1024 through B1 at layers 19 and 33 were exact across widths and all three precision modes independently. Final T1024 mode 4 vs mode 2 at layer 19, Q relative .001664→.0000706, post .010531→.009907. Layer 33 .001708→.0001135 and .001744→.001701. At layer 5 with exact 1M input, suffix post .0007993→.0002840 and measured SDPA 129.2→137.3 ms.
* Estimate .10 h board for 32768 real prefix sweep with stage marks. Before timing, use a92c409a7b6 prompt expert measured 31.62 ms and paired relay T128 probes 1.65–1.86 ms ×23. Predict 6–11 ms additional in this part, plus the heavier gating. Previous served first-token margin 13.52 ms. Decode allowance 1.42 ms total additional.
* Storage accounting .03 h estimate, .019 h actual plus hooks. Include a separate 256 bytes per cached token per split layer per rank and one additional QK contraction, preserving the useful FPU denominator. Recover this traffic from the sum of the observed KV positions at each asynchronous step, including heterogeneous lengths. Checked 0–6 layers at both batch sizes with 0,128,32768,1048576 prior tokens and confirmed malformed plane counts fail.

* f4ae88f323a, 20261227-051402, 197.06 s. Trial31a (K16, 3-bit alignment on Mamba projections and split attention projection inputs, single gate weight plane) cold=cached. Short 126/128 KL .001420/.005590, long 353/358 .001910/.000223, agent 477/479 .008777/.009081. Agent bucket 767–894 p95 .086433 missed .085. Not eligible.
* Estimate .23 h implementation, .09 h device. With 7 schedule, T128 1.65–1.86 ms and T1024 4.92–5.01 per expert. The 84-column input scatter in the T128 loop distributes 10 pairs of 2048 B per worker per wave, .948 µs of injection at peak plus a grid rendezvous (~1 µs observed in earlier probes). At 28 waves and 23 layers target .8 ms saved by sending during down, allowing .6 µs for copying the local portion. At T1024 scatter 6 slices ×3 destinations ×2 tiles before a half-row ring, at least 1.71 µs injection plus gather and rendezvous. Hide 5 µs ×54 waves ×23 layers or 6.21 ms by staging during the up product. Use only retired norm and bias scratch. Test both read and write processors for packing. Require bitwise equality across all widths and TP ranks.
* Paired activation staging .04 h coding before commit, 20 offline SFPI builds passed across a T128 and three T1024 variants. During T128 down projections scatter 18 BF16 tiles at most to each worker's retired CB7, which holds 24. During T1024 retain up to 17 high tiles there and 17 low in CB11. The up-time scatter waits for both windows to be retired everywhere. The down-time alternative reuses the intervening barrier. No extra model operation.
* e458f01a029 extended K experiment .05 h board standalone. On the 12 leading agent positions, CPU conditional estimate for isolated BF16 K vs BF16 V vs split Q,K with BF16 V at L12 .011758/.000731/.000729, L19 .011057/.000616/.000617. At 26/33/42 projected post error .001411/.001551/.001446→.000412/.000336/.000335. Test all six if DRAM allows, since layer 5 contributes the earliest change and can affect the longest chain. Added 1.62 GB/chip at full cache, .0983 ms/step compulsory reads at 32K and .0867 s peak extra FPU for the final 1024 at 1M. Estimate .1 h on short through 32K, .3 h maximum.
* a4a54f0df77, 74.03 s. Fixed FP32 projected operands, FP32 post, T1024 L0/2/32 branch error .002095/.004006/.007249 standard, .000165/.000379/.000814 compensated, .000102/.000218/.000607 with mask 3, .000064/.000134/.000226 with mask 7. At 128 tokens the latter costs 113.3 µs vs 89.7–111.5 compensated, T1024 731 vs 602 µs. Carry resplit uses no additional FPU multiplies or DRAM. Decode already uses FP32 state updates.
* bb7772f6831, 20261227-051834, .084 h. Observed 1408 positions of the 32K trajectory with all projected KV. Logits exact vs original. Waiting on the full CPU run for per-layer comparison. 64f0b24aa2f, 65.01 s. With FP32 TP and paired gate correction, layers 1,3,22 T1024 selected sets changed vs FP32 on 0 rows (6/2/13 with uncorrected projection), branch errors on matched decisions .001853/.002118/.002341→.000111/.000152/.000237. B1 paired gate with high and low activations 153.37/153.65/152.78 µs vs 123.75/121.47/121.37. Exact across widths.
* f6275a5155d after 1052800 KV slots at 20261227-052441 reported 21862647296 allocated and 12124049408 contiguous bytes free per rank. Enough for all six extended key buffers. Trial31c uses this and the SSD mask 7 above with split planes in the router, FP32 TP and the fast paired relay. Keep mode 7 until all staged variants prove exact.

* Variable precision route coefficient .13 h estimated, .033 h preparation through compile and .10 h estimated device. Test using the sign bit as a range tag, Q15 for the lower 63/64 and Q13 in the upper tail. Use the high precision rounding once, at the final grid (retain the existing Q14 denominator). The zero-fill sentinel and shared unit code are unchanged. Exhaustive CPU check of all 163841 Q16 inputs in [0,2.5] passed monotonicity, half-step and finite normal storage. For 1024 positions each at layers 1,22,38,47 using 64f0b24aa2f observed gate scores and fixed IDs, the projected RMS errors vs full scale in ppm were 36.53→9.33, 35.81→9.83, 36.40→9.24, 36.18→9.96. The exact denominator could only further reduce these to 8.92/9.45/8.99/9.70 ppm. No additional memory or matmul products. Probe 4 and 5 activation grid fraction bits at the same gate and projection precision. All 25 offline kernels compiled.

* f6275a5155d, 20261227-052441, 189.04 s (.0525 h). Cold=restored for the K8 build with paired gate weights and full width activation correction. Short 125/128 .003625/.016525, agent 475/479 .004302/.008616 with bucket maximum .046066, 32K 355/358 .001966/.000182. All within the unchanged bounds. Check integrated speed and the impact of carrying additional key precision.
* Expert decode face reduction estimate .15 h and .045 h board. The 336 HiFi4 multiplies for a two-plane weight × input gate cost 15.93 µs at 64 cycles per 32×32 tile at 1350 MHz. B1 waits on this gate to load most of the expert weights. Input height 16 or 8 reduces the corresponding issue floor to 7.96 or 3.98 µs according to the native Blackhole LLK replay loop length. Up/down products add a possible 9.67/14.51 µs reduction before overlap. Expect about 8–12 µs per expert or .18–.28 ms per step. Keep the normal physical spacing of weights and activation pages. Check exactly against the same 32-row products down to B1.

* cddc2024ed9, 20261227-052751, 241.05 s (.067 h). [K8 integrated stage timing](measurements/cddc2024ed9.md). At 4096 and 32768 B1 5.5839 and 5.8050 ms (56.93 and 57.72% of read peak). B16 25.1389 and 27.3856 ms. At B1 32768 the 2.4543 ms gap includes .8012 ms recurrent, .5374 attention, 1.0661 expert and .02 vocabulary. Within expert, .5160 ms selection for .06185 ms of gates. Half-height activation tiles target selection and active-operand math. T128 prefill .056031 s, T4096 .796476, T32768 6.529497. T128 corrected experts 40.17 ms, up 8.55 ms vs predicted 6–11. Useful FPU floor 1.304 ms, 2.625 ms including precision work. Compulsory weight floor 26.616 ms. Most time is spent loading and exchanging expert waves and wide projection input columns, not on useful arithmetic. The extra 2.67 ms of Mamba and attention post time vs a92c409a7b6 is the other target.
* 80ed7a4eafb variable gate range implementation to commit .042 h. 4000371cfda native tile pilot .035 h through commit. Both use separate controls in the queue.

* 1c1c7332195, 23.01 s. Worker relay mode 3 at recurrent 0 saved 59.71/118.68/224.36/369.26 µs at 128/256/512/1024, at attention 5 saved 61.49/121.02/204.54/367.08. Exact all peers and repetitions. Select 3 for a combined speed test, ~1.74 ms potential T128 saving. e458f01a029, 68.01 s. At attention 19 T1024 with split K post .009907→.002807, K .001689→.0000496 and mix .01374→.00239. Attention 12 post .002412. All join and width checks passed. At 5 with 1M teacher, post .000284→.000268. Terminal T1024 SDPA 137.26→175.03 ms vs +34.06 ms read floor for 65 query groups reading the extra plane. Test adjacent worker sharing.
* 9411711cd91 152.03 s. Bitwise exact per rank, per trace and across widths from 1 to 1024. Means of 1/3/22 with schedules 7/15/23/31 in µs at T1024 5123/4895/4699/4538, T512 3197/2961/2864/2870, T256 2477/2261/2126/2213 and T128 1801/1763/1773/1866. At T128 the three alternatives use identical code, mean saving near zero vs .8 ms per prompt estimated. For T1024 choose 31, 13.45 ms estimated savings per prompt vs 6.21 expected. For T256/512 choose 23.
* Early B1 routing estimate .16 h development and .05 h device. The new paired schedule measured 449.62 µs/layer set for MoE normalization/gather at B1, 150.91 µs more than the a92c409a7b6 control. Stream the first six or twelve tile pairs to the four router workers and test an early merge signal. At 22.4 µs per layer for selection, overlapping 70% of the additional gather would save .106 ms/step. A signed loop bound failed the first offline compile. Make the tile count unsigned. 15 offline checks passed.
* 5d6dc37f56d (20261227-053556, .051 h), K8 on all dense projections, high/low inputs and gate weights with paired expert exchanges, mask 7 on SSD and split K at all six attention layers. Per-chip contiguous free 10505375744 bytes at the full pool size. Short 127/128 .0005944/.0023452, agent 473/479 .0043671/.0080142 (highest p95 of any bucket .0293962), 32K 355/358 .0017593/.0001803. Cold=restored. Maximum capture queued at same commit and settings without relaxing any bound.
* 44b5207a971 paired B1 gate overlap .04 h through commit. Additional probe budgets .05 h board to vary SSD operand precision while matching all output tiles to the same precision, .04 h for B16 carry layout, .05 h for fused attention column gathering and V reader, .04 h for two workers sharing the same K/V and .01 h for asynchronous projection reads. At B16, recurrent mixer 109.17 vs 17.02 µs minimum per layer, target .58–.92 ms per step by coalescing 16K norm reads. At T1024 terminal 1M a paired query traversal would reduce per-layer DRAM from 102.2 to 58 ms. Target 10–30 ms per layer after handshakes.
* 80ed7a4eafb, 20261227-054101 64.03 s. Fixed paired weights, 5 bits on the first normalized component. New route encoding with all widths exact, central branch error L1/3/22 at T1024 .000111/.000152/.000237→.000098/.000142/.000232. B1 .000128/.000088/.000224→.000068/.000085/.000217. 4000371cfda, 53.01 s. At L1 B16 847.35→840.20 µs with 16-row product descriptors. B1 153.36→145.36 µs, exact against width 32. The 8-row operand pilot then failed with all 2688 output entries different, max absolute .03589. IDs matched but error .2939 vs .000128. Its partial-face arithmetic took 145.70 µs. Drop the 8-row path, which projects no further saving. Do not use this mode.
* Extend the candidate 16-row descriptors to dense projections. Tiled operands with unchanged page stride. At B1 the 23 compensated Mamba layers issue 232 products per critical column, attention 232 each, vocab 84×11. Reducing the four phases from 64 to 32 total cycles gives .181 ms upper saving before contention with weights. Expect half of it when overlapped. Estimate .11 h work and .16 h board for 4096 and 32768 real history, sampled IDs and all exposed logits checked after 13 single steps and 96 further enqueued steps, including active rows in mixed batches. B1 streaming experiment is independent.
* f0cba85d626, 3343.01 s (.929 h) on CPU to replay the original 33152 tokens and save every suffix layer. Matched all 385 original FP32 output rows exactly. bb7772f6831 observed trajectory, .003 h analysis. Twelve largest terms represent 99.7% of total KL. Nine of these first crossed 1% residual L2 at layer 12. At 32840 (KL 2.08056) L12 relative error .021, first inherited route change at 38 on .00157 gate margin, 7 total changes, .4093 at L51. Check the full histories for attention causes. Rerun the same verified CPU function retaining the entire prompt, .95 h CPU estimate, 18.9 GB.
* 06dda5a8eee 120.03 s. Bitwise schedule checks including both SSD operands, mixed outputs and final states. Median T128 113.08→109.08 µs with option 1, T1024 733.18→702.28. Using four fraction bits for the paired grid gave T1024 post errors .000058/.000119/.000173 vs .000064/.000134/.000226. 274856acfe3, 61.02 s. All 13 B16 windows exact. Window 27, 201.02→175.71 µs/layer or .58 ms projected. a47b1cb6139 25.01 s all peers exact, projection prefetch 1 saves 11.84/13.16 µs on T1024 M0/A5 vs the 32.26 upper bound.
* d2c5f5b6238, 70.01 s. B1 GQA gather 3 at 128 prefix 103.69→95.42 µs, 32K 181.24→180.03, 1M 1967.86→1969.23. B16 gather 2 at prefix 641 took 143.05 µs vs 154.27. V reader moved to writer on final T1024 174.24→151.98 ms. ce154dd3d8d 53.01 s, neighboring workers sharing input 174.67→153.98 ms on that point. Both within the estimated range. Probe all batch widths and inactive positions to select a safe policy.
* 7c64c83d232, .038 h through commit. Full sampled check queued. Estimate .03 h board for compact TP receivers and multiple packet headers, 10–35 µs per B1 step and 60–200 µs at B16 based on the message counts.
* Static embedding experiment. RMSNorm and the input linear of layer 0 see only the token embedding. Precompute their exact FP32 composition for all 131072 tokens. Keep the original embeddings for the residual. No prefix, generated token, task, gold or prompt information enters the conversion. Fused decoder and prompt scan can gather projected columns from DRAM and skip the entire first normalization and projection. One-time additional 1358954496 bytes/rank, vs 10505375744 measured free. At B1, 10368 bytes read instead of 13934592 input weights and 5376 gain bytes, .0272 ms reduction at peak, plus less synchronization. T1024 projected read 10.62 MB in place of 13.93 MB fixed weights and a full write and reload of the projected tensor. Expect at most .6 ms saved on 1024, plus lower first-layer error on every prefix. Estimate .1 h offline conversion and .56 h integration with .13 h layer and adapter probes.
* 76ffb1d83c2 conversion took 96.806 s plus independent validation across all 16 shards, with zero relative error on each sample, combined .053 agent h through validation. Direct reads integration .04 h through offline compilation, both readers, decode writer and three TRISCs compiled. CF input 4-byte FP32, one pair of 64-byte reads per token and projection column. Address by real token page even for segmented 128-token clients. Revised traffic charges both embedding reads, skips the first gain and projection, and includes row reads in stage prompt bytes. The model-equivalent prefill floor still counts the original matrix work. The split arithmetic estimate removes its duplicate passes.
* 63587776c45 integrated in .10 h including hooks, tests queued. Extend fp32 trajectory decomposition (.06 h estimate plus .02 h CPU) to all observed suffix queries and the actual full K,V pages, including K low components. Isolate inherited Q given reference keys, K versus V given teacher queries, then replace the device prefix and suffix independently. The exact model projection of the inherited residual is available only where the residual was observed.
* 5d6dc37f56d maximum length, 20261227-054629, .245 h, all positions, cold then exact 1048064-token restoration. Top-1 329/351 (93.732%), mean .0145508, p95 .0654243, highest bucket p95 .0662802. Top-1 and global p95 miss. Same capture and 16384 trailing residuals, .34 h board estimated. 7997da72cee trajectory extension .052 h through CPU T1024 control with exact verification and all six replay tolerances met.
* 87488522d3f 47.01 s. Paired packet saved .461/.679 µs per layer B1/B2, 24/35 µs per step, exact on all ranks including 85542912 aligned control elements. B4/6/8/16 packet savings .082/−.031/.101/−.137 µs. Use the narrow widths. Keep 8225 shared KV pages, 8 guards and 128 prefix slots. Replaying concurrent reservations yielded peaks of 7066/8192 pages for Pro and 3840/8192 for GPQA. No observed preemption to address with more pages.
* 80ed7a4eafb at 060157 .019 h. New route encoding with 4-bit high activation instead of 5. Matched expert errors at L1/3/22 T1024 .000078/.000109/.000178 vs .000098/.000142/.000232 with 5. B1 .000050/.000083/.000163. Zero selection errors at all sizes. Test four bits in the integrated path.
* Dense paired weights .19 h implementation estimate, .09 h board isolated then .06 h adapter. Original matrix stored without loss as two BF16 matrices on the K8 grid, leading four weight bits and exact remainder. All four cross terms enter an FP32 accumulator. First eight short rows and every 37th output up to 96 channels, initial product alignment model from gate_alignment. Relative input projection error in ppm L2/4/5/12/19 unpaired at three bits 83/101/96/106/99. Paired with five activation bits 14/16/19/29/36. CPU estimate 9.14 s. Initial shape check rejected an unpadded 2576-channel test input, correct 2592 with pack_in and all sampled matrices round-tripped exactly in 5.88 s. Estimate incremental peak at T128, 2×84×113×4×64 cycles/110 workers/1350 MHz = .0327 ms per M layer and .0209 per attention layer before overlap. B1 decode reads the previous weight set. Extra device storage 38.88 MB per M layer and 24.77 MB per attention layer if both projections are paired.
* b4fb0b3bd92 .047 h implementation. All 15 RISC-V targets for M input, QKV, post compiled offline once the actual relay and stripe defines were set. Two earlier offline flag sets lacked STRIPED. One projection pair stored for grouped prompts, original weights for decode.
* 44b5207a971, 060307, pipeline zero exact on 16 vs 32-row up and down descriptors at L1 B1,2,4,6,8,16. B1 152.89→147.83 µs. First opt-in schedule stalled. Static diagnosis in writer.cpp, prefetch fills and publishes every one of the 84 slots in CB60. The ordinary ROUTER_LO path immediately attempts to reserve the same entire buffer again before the expert exchange. No consumer releases CB60 in that interval. Leave watchdog triage enabled. Suppress only the duplicate gather under prefetch, keep the normal path, do a fixed-width control before integrated steps. Estimate .06 h work plus .04 h on device.
* Value planes estimated .04 h accounting, .05 h board. Count one extra read per prior value and one additional PV product per low V. 28 K/V width combinations checked with an independent byte count at 32768 and product count at 128. All rejected if low V count exceeds low K count. Maintain the synthetic fixture's 12–18 primary tensors and additionally check one residual value per tagged K,V pair. The release sweep uses real prefill.
* 44b5207a971 watchdog at 060307, exit −9 after 454.82 s. All 400 CB60 records showed size 120, pushed 84, popped 0, occupancy 84. Only 36 slots free for the second 84-tile reserve. Unclean exit triggered allocation check and reset on nodes 0–3 with cooling wait. Fixed in 83e9cb56464. Non-experimental paths never entered the duplicate producer.
* 26d2f0ca6c1 .027 h with accounting tests. Original one-million-token capture, FP32 replay from layer 42 through 51, 9797.75 s CPU elapsed including early layers, reproduced the terminal logits exactly. Original adapter decode suffix 384 rows, residual error .097057 at L42 and .145095 at 51. Only 3 to 7 routing changes per layer from BF16 norm alone, 204 to 241 from inherited residual changes at each of the last five expert layers. Combined FP32 routing on rounded inputs predicted 206 to 242 changed rows which account for 77.68–88.96% of branch error energy. Precise build comparison queued.
* Paired 128-row routing estimate .1 h work and .07 h board, upper gain from 28→20 rounds at fixed bytes. Paired staging occupies 31.91 ms in the steady waves at a 25.34 ms approximate compulsory expert byte floor for 107.3 experts/layer plus shared. Reducing 8 rounds of the non-memory component projects 1.88 ms. Compare same 27 prompts and eight order-rotated repetitions as earlier BF16 activation packing. The earlier separate schedules lost 1.1 ms full-input but gained 6.0 ms on partials before the second activation and relay changes. Independent buckets read up to six experts per round and use distinct worker inputs even for one-page requests.
* 27a88f788aa .027 h through commit, full trace probe queued. Head isolated in 163fd529543 on the exact post-51 inputs. Uniform BF16 and mixed with 20 subtracted before the BF16 pack both gave 350/351, centered mixed KL mean/p95 .00004671/.00029539. All-BF16 center 20 .00001892/.00010651. Full BF16 would add 77414400 bytes/rank per token, .1512 ms of peak time for this small difference. Keep mixed. Uncentered BF16 gave 342/351. CPU arithmetic isolates the packing effect and ignores the device product alignment.
* Proposed exact ratio arithmetic. With fixed top-six on the 1024 final observed inputs per expert layer, restoring the discarded ten denominator bits with an extra integer division reduces mean route weight relative error from 21.75 to 20.98 ppm across 23 layers (1.62 s CPU computation). Best single layer gain 1.61 ppm. Drop. Estimate .09 h including sampled up and down estimates under the verified K8 first-phase rounding model. The Q14 denominator alone is smaller than the remaining coefficient resolution. No expert IDs are changed in the estimation.
* 7c64c83d232, 061225, .063 h. B1 4096 half expert operands matched 1703936 logits and 52 IDs. Median 5638.40→5464.65 µs, persistent 5581.32→5406.61. Adding half recurrent operands mismatched 105130/131072, max 1.5. The half-height descriptor was absent from the alias of the low input operand. ce7c05e7c2c corrected the alias, passed on an isolated recurrent block on B1 and B16 including inactive slots, 65.01 s. B1 77.72→76.33 and gather 2 to 74.57, B16 175.88→171.11 µs, no saving from alternative gathers at 16. Verify all layers before enabling. cf89e8255c1 141.03 s exact for all active widths with paged attention. 5fb083873a1 selects 3 up to B8, 2 on B16, balanced savings 6–13 µs per attention layer.
* 672814df8dc .04 h implementation plus 7.47 s CPU. First 8 occupied rows of the most popular expert at L1,3,6,22,38,47. Estimate per projection with the layer's real normalized inputs, weights and gate, first 464 hidden channels on one rank, varying the high activation grid. Mean relative L2 ppm at 2/3/4/5 bits up 85.8/71.0/83.1/108.0, down 83.1/52.8/52.8/61.1. A 4-bit grid for the weight with both remainder terms and 5-bit activation grid projects 9.6 up and 10.3 down. Three-bit single weight test queued. Use early up projections for a paired weight pilot. Up projection errors can be amplified by the subsequent squaring.
* Paired up estimate .25 h implementation, .04 h through initial offline checks. CPU lossless test recovered all 130 slices on expert blocks 1 and 3 from original weights, including zero padding, 29.31 s. All ten offline compile targets passed. T128 with 109.3 active slices ×1260 extra tiles ×2048 /512 GB/s costs at least .551 ms per layer. T1024 loses retained columns for repeated experts in the provisional stream schedule. Keep two 335462400-byte supplementary planes on each rank per participating layer. Decode and T32 continue to use one weight operand. Count the extra projection and duplicate reads in the prompt breakdown. Estimate .05 h on device.
* Exact 33152-token CPU history verified 385 logits rows, 1877.771 s, .522 h. 7997da72cee .006 h for the attention split. On bb7772f6831’s 12 largest scored KL rows L12’s mean relative output error .029731 became .003864 restoring KV, .029517 retaining only TT K and .001380 retaining only TT V. Restoring the earlier prefix alone gave .004196 vs .029145 restoring the suffix. The same source position 18012 appeared in all 12 largest score changes. Use it to identify the kind of error to target, with whole-prompt diagnostics. Estimate .08 h including 33152 rows at all layers on 5d6dc37f56d’s settings.
* Scan 1f6b57a43d9 passed all 96 cases (.032 h), including schedule and padding invariance. At T1024 keeping five bits on the high carry reduces relative error from 51.3/120.6/50.3 ppm to 7.0/27.9/14.2 ppm on L0/2/32 at four high bits on the paired inputs. Post residual 55.3/114.3/159.7 ppm vs trial31c 63.5/134.4/225.8. Cost +3 µs at T128 and +29 µs at T1024 per layer. Check B1, TTFT and 1M as a package.
* 63587776c45 loaded 52 layers in 8.82 s then stopped on first folded part during mesh upload at 100% main thread, no file I/O. Canceled dependent queue entries for the page and carry pilots before device access. Estimate .045 h to split each 84934656-byte rank transfer into four 21233664-byte transfers with unchanged page layout. This only affects upload and runtime argument indices, with identical FLOP and read floors. Add progress before and after first host conversion.
* 63587776c45 watch timed out. Triage did not complete within 40 s, process killed at 332.04 s, board users and allocation checked, reset all four, waited 60 s. 2eae6342a94 segment implementation .034 h. The short capture will use the entire 33152 residual history on all layers, with an expected footprint of ~20 GiB. This reuses the tested suffix observer.
* Compact expert projection estimate .16 h build + .05 h board. Use paired BFP8_B instead of BF16 planes, with the low term computed after rounding the high term across groups of 16 adjacent output columns. Effective 2176 instead of 4096 bytes per tile vs 2048 for single BF16. T128 compulsory .0344 ms extra over single, saving .516 ms/layer over double BF16 at 109.3 slices. Keep BF16 originals in decode. Estimate across layers 1,3,6,22,38,47 on eight rows of the most frequent expert and 93 output channels. First phase model with the validated BFP8_B quantizer gives mean relative errors in ppm of 27.33/23.58/83.61 at 4/5/6 high bits for weights with 5 activation bits. BF16 planes at 4 bits 9.61, single BF16 at 3 activation bits 71.04. CPU estimate elapsed 4.06 s. Pick 5 bits. Cross-compile passed for both schedule families on all five RISCs.
* 99a21b007b4 implementation .044 h, with lossless recomposition before rounding the residual plane on 260 slices (18.12 s). Device pilot pending. Source diagnostic estimate .045 h. Compute full-history branch and residual relative errors, rank each implicated source, and recompute the FP32 router on both inputs. A changed set here measures sensitivity to preceding layers independently of rounding by the router. No driver, score or prompt changes.
