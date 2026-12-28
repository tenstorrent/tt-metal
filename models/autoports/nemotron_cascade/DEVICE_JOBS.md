# Device jobs

571 completed wrappers, 90 nonzero exits, 11 reset notices, 57.1812 h inside the job command.

Each UTC stamp and commit identify the archived snapshot. Times include loading, compilation, testing and subprocess teardown. Queue waits, archiving and the recovery period after an unclean exit are outside this interval. The work-item hours in [REPORT.md](REPORT.md) include concurrent CPU and device work, so these hours must not be added to them.

The exit code is the command status before the runner checks for forced engine termination. A zero exit alone does not certify any gate. Early wrappers did not log resets. Signal and TT error mark evidence in those logs, without inferring a reset. The label lists recognized entry points only, so compound shell commands can have the same label.

| Started UTC | Commit | Entry | Hours | Exit | Recovery evidence |
|---|---|---|---:|---:|---|
| 20261226-014341 | 5a44ebaba03 | no job log | — | — | — |
| 20261226-014348 | 5a44ebaba03 | tt.probe | 0.00111 | 1 | TT error |
| 20261226-014535 | db6e4230748 | tt.probe | 0.00111 | 0 | — |
| 20261226-014543 | 05da1b3d4e9 | serving.smoke | 0.01195 | 0 | — |
| 20261226-014741 | a34c3acd5d1 | tt.layer | 0.00111 | 1 | — |
| 20261226-014835 | 6170783f846 | serving.smoke | 0.00945 | 0 | — |
| 20261226-014910 | 0d0f9ac2ff2 | tt.layer | 0.00139 | 0 | — |
| 20261226-015047 | 6dd5c4640e8 | tt.test_attention | 0.00111 | 1 | — |
| 20261226-015106 | 3f68d91aab2 | tt.test_mamba | 0.00111 | 1 | — |
| 20261226-015119 | c3a9175f656 | tt.test_attention | 0.00167 | 1 | TT error |
| 20261226-015308 | 96b60aae0af | tt.test_mamba | 0.00139 | 1 | — |
| 20261226-015313 | 96b60aae0af | tt.test_attention | 0.00139 | 0 | — |
| 20261226-015319 | 96b60aae0af | tt.test_moe | 0.00167 | 0 | — |
| 20261226-015332 | 6b0dcfbb26d | tt.collective | 0.00278 | 1 | TT error |
| 20261226-015524 | ecc2a8f9246 | tt.test_attention | 0.00139 | 1 | — |
| 20261226-015530 | ecc2a8f9246 | tt.test_mamba | 0.00139 | 1 | — |
| 20261226-015535 | ecc2a8f9246 | tt.collective | 0.00083 | 1 | — |
| 20261226-015538 | ecc2a8f9246 | tt.test_terminal | 0.00111 | 0 | — |
| 20261226-015613 | bf1a73015d1 | tt.test_mamba | 0.00194 | 0 | — |
| 20261226-015652 | 90818597ca0 | tt.collective | 0.00194 | 0 | — |
| 20261226-015706 | f5043519eb3 | tt.test_mamba | 0.00139 | 0 | — |
| 20261226-015717 | cac6c756c7c | tt.test_attention | 0.02942 | -9 | signal |
| 20261226-020046 | bed9b79e22f | tt.test_model | 0.06768 | -9 | signal |
| 20261226-020632 | f7c125c738a | tt.test_mamba | 0.00945 | 0 | — |
| 20261226-020707 | f7c125c738a | tt.test_attention | 0.00472 | 0 | — |
| 20261226-020724 | 09a7ed38d2f | tt.profile_layer | 0.00806 | 0 | — |
| 20261226-020753 | f8289c03ce7 | tt.test_mamba_prefill | 0.00361 | 0 | — |
| 20261226-020806 | 7d0b0aefffe | tt.test_model | 0.02250 | 0 | — |
| 20261226-020928 | 5a633454a3e | tt.sampler | 0.00306 | 1 | — |
| 20261226-020939 | 5a633454a3e | tt.profile_layer | 0.00417 | 0 | — |
| 20261226-020954 | b917cb4ec5d | tt.test_attention | 0.00528 | 0 | — |
| 20261226-021013 | b917cb4ec5d | tt.test_mamba_prefill | 0.00695 | 0 | — |
| 20261226-021039 | b917cb4ec5d | tt.test_mamba | 0.00389 | 0 | — |
| 20261226-021053 | b917cb4ec5d | tt.test_mamba | 0.00306 | 0 | — |
| 20261226-021104 | b917cb4ec5d | tt.profile_layer | 0.00806 | 0 | — |
| 20261226-021133 | 073db3b0545 | tt.sampler | 0.00250 | 0 | — |
| 20261226-021143 | 073db3b0545 | tt.profile_layer | 0.00389 | 0 | — |
| 20261226-021157 | 073db3b0545 | tt.test_attention_prefill | 0.00194 | 1 | TT error |
| 20261226-021347 | 26ab627b79b | tt.test_attention_prefill | 0.00361 | 1 | — |
| 20261226-021401 | 26ab627b79b | tt.test_mamba | 0.00389 | 0 | — |
| 20261226-021415 | 26ab627b79b | tt.test_mamba | 0.00278 | 0 | — |
| 20261226-021450 | 94bf0981630 | tt.test_attention_prefill | 0.00361 | 0 | — |
| 20261226-021504 | f7d92bdd87e | tt.test_moe | 0.00250 | 0 | — |
| 20261226-021532 | 752e4ea084e | tt.test_mamba_prefill | 0.00389 | 0 | — |
| 20261226-021625 | cd19cbb174c | tt.test_prompt | 0.00083 | 1 | — |
| 20261226-021704 | d4f23cf26ea | tt.profile_layer | 0.00083 | 1 | — |
| 20261226-021720 | 99cc6e4345b | tt.collective | 0.00278 | 0 | — |
| 20261226-021730 | 99cc6e4345b | tt.test_prompt | 0.02695 | 0 | — |
| 20261226-021908 | 1821269a0b7 | tt.profile_layer | 0.00556 | 0 | — |
| 20261226-021928 | 3abba96fe29 | serving.serve | 0.03446 | 1 | — |
| 20261226-022133 | 261d172ecd6 | tt.test_mamba | 0.00306 | 0 | — |
| 20261226-022144 | 261d172ecd6 | tt.profile_layer | 0.00778 | 0 | — |
| 20261226-022213 | d8fbc8028b7 | tt.profile_layer | 0.00722 | 0 | — |
| 20261226-022239 | 7581b8c92c3 | tt.test_mamba_prefill | 0.00556 | 0 | — |
| 20261226-022259 | 1825ec5a843 | tt.sampler | 0.00250 | 0 | — |
| 20261226-022308 | 1825ec5a843 | tt.test_attention_prefill | 0.00194 | 0 | — |
| 20261226-022316 | 5554661e1f2 | tt.profile_layer | 0.00917 | 0 | — |
| 20261226-022349 | 06091bead75 | tt.sweep | 0.03195 | 0 | — |
| 20261226-022544 | e8d87ddd4dc | tt.test_mamba | 0.00417 | 0 | — |
| 20261226-022559 | 6c654d53740 | tt.test_mamba | 0.00278 | 0 | — |
| 20261226-022610 | a5f2b6bce90 | serving.serve | 0.04445 | 1 | — |
| 20261226-022850 | ffbc7c94080 | tt.profile_layer | 0.00806 | 0 | — |
| 20261226-022919 | ffbc7c94080 | tt.test_attention | 0.00306 | 0 | — |
| 20261226-022930 | ffbc7c94080 | tt.profile_layer | 0.00750 | 0 | — |
| 20261226-022958 | 2969c9ae5ad | tt.test_attention | 0.00333 | 0 | — |
| 20261226-023010 | 2969c9ae5ad | tt.test_prompt | 0.02778 | 0 | — |
| 20261226-023150 | 2ae23e02c5c | tt.test_mamba_prefill | 0.00445 | 0 | — |
| 20261226-023206 | 2ae23e02c5c | tt.test_mamba | 0.00361 | 0 | — |
| 20261226-023220 | f4182fbdcfd | tt.test_mamba | 0.00278 | 0 | — |
| 20261226-023230 | f4182fbdcfd | tt.profile_layer | 0.00750 | 0 | — |
| 20261226-023257 | e983c0f48f7 | tt.profile_layer | 0.00778 | 0 | — |
| 20261226-023325 | d88d2d81a38 | tt.test_attention_prefill | 0.00972 | 0 | — |
| 20261226-023401 | 2969c9ae5ad | tt.profile_layer | 0.00278 | 0 | — |
| 20261226-023411 | 2969c9ae5ad | tt.profile_layer | 0.00861 | 0 | — |
| 20261226-023442 | ff5a1b12012 | tt.test_attention | 0.00806 | 0 | — |
| 20261226-023511 | 36e17092431 | tt.sampler | 0.00278 | 0 | — |
| 20261226-023522 | 36e17092431 | serving.serve | 0.10640 | 0 | — |
| 20261226-024145 | 2ae23e02c5c | tt.test_moe | 0.01195 | 1 | TT error |
| 20261226-024411 | f4182fbdcfd | tt.test_attention_prefill | 0.00556 | 0 | — |
| 20261226-024431 | f4182fbdcfd | tt.test_mamba | 0.00222 | 0 | — |
| 20261226-024439 | f4182fbdcfd | tt.test_mamba | 0.00333 | 0 | — |
| 20261226-024452 | 2a9a4fc1b1c | tt.test_rows | 0.00167 | 0 | — |
| 20261226-024458 | 64a72638204 | tt.streams | 0.00194 | 0 | — |
| 20261226-024505 | 3048187156e | tt.test_mamba | 0.00361 | 0 | — |
| 20261226-024518 | 3048187156e | tt.test_mamba | 0.00333 | 0 | — |
| 20261226-024531 | 3048187156e | tt.test_rows | 0.00167 | 0 | — |
| 20261226-024537 | 64baacd2596 | tt.test_attention | 0.01806 | 0 | — |
| 20261226-024642 | 93f5dc614ae | tt.test_attention | 0.01778 | 0 | — |
| 20261226-024746 | 3eceb0fa72f | tt.sampler | 0.00222 | 1 | — |
| 20261226-024755 | b7ee00d23be | tt.test_grouped | 0.00306 | 0 | — |
| 20261226-024806 | 66c9153146c | tt.test_prompt_projection | 0.00389 | 0 | — |
| 20261226-024820 | 606ad8a75d8 | tt.test_batch | 0.02917 | 0 | — |
| 20261226-025005 | 57a89c1e378 | reference.compare | 0.08334 | 0 | — |
| 20261226-025506 | b3248b2d70a | tt.test_moe | 0.00306 | 0 | — |
| 20261226-025517 | afe87a25b4c | tt.test_attention_prefill | 0.00667 | 0 | — |
| 20261226-025541 | 3889d169879 | tt.streams, tt.profile_layer | 0.01084 | 0 | — |
| 20261226-025621 | d6abb321ef4 | tt.test_attention_prefill | 0.00445 | 0 | — |
| 20261226-025637 | a2d66577452 | tt.profile_layer | 0.00333 | 0 | — |
| 20261226-025649 | 796ff14e0be | tt.test_attention | 0.01167 | 0 | — |
| 20261226-025732 | 3aab5a7f670 | tt.test_prompt_projection | 0.00417 | 0 | — |
| 20261226-025747 | b3248b2d70a | tt.test_wide | 0.03391 | 0 | — |
| 20261226-025949 | 3aab5a7f670 | tt.test_prompt_projection | 0.00445 | 0 | — |
| 20261226-030006 | 3d75c9c7bb3 | tt.sampler | 0.00139 | 1 | — |
| 20261226-030011 | 018aeec8946 | tt.test_attention | 0.01167 | 0 | — |
| 20261226-030053 | 018aeec8946 | tt.test_prompt_projection | 0.00556 | 0 | — |
| 20261226-030114 | 018aeec8946 | tt.test_prompt_projection | 0.00556 | 0 | — |
| 20261226-030134 | 2a9bfb67d2c | tt.test_grouped | 0.00473 | 0 | — |
| 20261226-030151 | f251c5f6784 | tt.test_attention | 0.01946 | 0 | — |
| 20261226-030302 | c147e62b34e | tt.dual | 0.00389 | 0 | — |
| 20261226-030316 | 74bf7760273 | tt.exchange | 0.00195 | 0 | — |
| 20261226-030324 | 61f136bc244 | tt.profile_layer | 0.00889 | 0 | — |
| 20261226-030356 | 19b11b65167 | tt.test_terminal, tt.test_grouped | 0.00722 | 0 | — |
| 20261226-030422 | 03899de0d50 | tt.profile_layer | 0.01084 | 0 | — |
| 20261226-030501 | 38b2df9d47d | tt.sweep | 0.03056 | 0 | — |
| 20261226-030652 | e4345295df4 | tt.test_wide | 0.03029 | 0 | — |
| 20261226-030841 | e4345295df4 | tt.test_prompt_projection | 0.00556 | 0 | — |
| 20261226-030901 | 19b11b65167 | tt.test_attention | 0.00472 | 1 | — |
| 20261226-030919 | 5252ae1d168 | tt.test_prompt_projection | 0.00445 | 0 | — |
| 20261226-030935 | 31ed3e7147d | tt.profile_layer | 0.00834 | 0 | — |
| 20261226-031005 | 978b520bfb0 | tt.test_grouped | 0.00778 | 0 | — |
| 20261226-031034 | 6bebca19eaf | tt.collective, tt.sampler | 0.00500 | 0 | — |
| 20261226-031052 | a0488d6c856 | tt.test_attention_prefill | 0.00611 | 0 | — |
| 20261226-031216 | e4345295df4 | reference.compare | 0.05392 | 0 | — |
| 20261226-031530 | b392c8fde44 | tt.test_long_group | 0.00472 | 0 | — |
| 20261226-031548 | 19b11b65167 | tt.profile_layer | 0.00806 | 0 | — |
| 20261226-031617 | 19b11b65167 | tt.profile_layer | 0.00861 | 0 | — |
| 20261226-031800 | 72748bd7944 | reference.compare | 0.04557 | 0 | — |
| 20261226-032056 | 9bac52b8a51 | tt.test_bulk | 0.02335 | 1 | TT error |
| 20261226-032507 | 35d307170c3 | tt.test_mamba | 0.00722 | 0 | — |
| 20261226-032533 | 72b9be2ee74 | tt.test_head, tt.profile_layer | 0.01306 | 0 | — |
| 20261226-032620 | 44713fc3bc2 | tt.test_bulk | 0.03695 | 0 | — |
| 20261226-032833 | 72748bd7944 | serving.validate | 0.03390 | 1 | TT error |
| 20261226-033219 | 868fae303a3 | tt.test_attention | 0.01056 | 0 | — |
| 20261226-033257 | 27264b28d91 | tt.test_prompt_projection | 0.00834 | 0 | — |
| 20261226-033327 | b92fb278f3f | serving.check_reload, tt.sampler | 0.00611 | 0 | — |
| 20261226-033350 | 4a44cfa2e4e | tt.profile_experts | 0.00445 | 0 | — |
| 20261226-033406 | 4a44cfa2e4e | tt.context_sweep | 0.04779 | 0 | — |
| 20261226-033658 | 4a44cfa2e4e | tt.test_layers | 0.02945 | 0 | — |
| 20261226-033845 | 4a44cfa2e4e | serving.validate | 0.18308 | 0 | — |
| 20261226-034944 | 3687fad2eb7 | tt.test_grouped | 0.01195 | 1 | TT error |
| 20261226-035210 | 39131b09905 | tt.test_mamba_prefill | 0.00556 | 0 | — |
| 20261226-035230 | 07547ca6941 | tt.exchange | 0.00139 | 0 | — |
| 20261226-035235 | 2964e051829 | serving.check_reload, tt.sampler | 0.00583 | 0 | — |
| 20261226-035257 | 3687fad2eb7 | tt.test_head | 0.00278 | 0 | — |
| 20261226-035307 | e8f9d1c1a56 | tt.test_grouped, tt.test_long_group | 0.00695 | 0 | — |
| 20261226-035332 | eb063953bdc | tt.context_sweep | 0.04279 | 0 | — |
| 20261226-035606 | be89bf34c3b | tt.test_attention | 0.02223 | 0 | — |
| 20261226-035727 | 6ab0b8a5390 | tt.test_six | 0.00556 | 0 | — |
| 20261226-035747 | a96dcedd84c | tt.test_grouped | 0.01028 | 0 | — |
| 20261226-035824 | ecea95d6b9d | tt.test_precision | 0.01028 | 0 | — |
| 20261226-035901 | ec73ab913bb | serving.check_prefill | 0.03639 | 0 | — |
| 20261226-040113 | 4a44cfa2e4e | evals.serve_eval | 0.11863 | 0 | reset notice |
| 20261226-041003 | f54f6f82a67 | tt.test_weight_cache, tt.test_prompt_projection, tt.test_mamba_prefill, tt.test_mamba | 0.03778 | 0 | — |
| 20261226-041219 | f28423ab0b5 | tt.test_grouped, tt.test_long_group | 0.01500 | 0 | — |
| 20261226-041313 | ec73ab913bb | tt.sampler | 0.00306 | 0 | — |
| 20261226-041325 | 0e2092eba29 | tt.test_grouped, tt.test_long_group | 0.01139 | 0 | — |
| 20261226-041406 | b9dbda30537 | reference.compare | 0.04056 | 0 | — |
| 20261226-041632 | 49076b6eb01 | tt.test_grouped | 0.01445 | 0 | — |
| 20261226-041724 | a21ea23df9e | tt.test_router | 0.00472 | 0 | — |
| 20261226-041742 | 48fb555de5c | tt.test_attention_prefill | 0.00250 | 0 | — |
| 20261226-041751 | 48fb555de5c | tt.test_tail | 0.03417 | 0 | — |
| 20261226-041954 | 031b478b396 | tt.sampler | 0.00306 | 0 | — |
| 20261226-042005 | c6156cac860 | tt.test_mamba_prefill, tt.test_prompt_projection, tt.test_mamba | 0.02862 | 0 | — |
| 20261226-042149 | b603d6351a9 | tt.test_grouped | 0.01334 | 0 | — |
| 20261226-042237 | fbe70b8f78e | tt.exchange, tt.test_grouped | 0.00833 | 0 | — |
| 20261226-042307 | b796f1e7f6a | tt.test_six, tt.test_long_group | 0.00583 | 1 | — |
| 20261226-042328 | b796f1e7f6a | tt.context_sweep | 0.00139 | 1 | — |
| 20261226-042334 | 76ac20c4e90 | serving.validate | 0.00833 | 1 | — |
| 20261226-042404 | 708883668e9 | tt.test_grouped, tt.test_long_group | 0.00111 | 1 | — |
| 20261226-042408 | 76ac20c4e90 | reference.compare | 0.00333 | 1 | — |
| 20261226-042420 | 40647b3448e | tt.test_attention, tt.test_attention_prefill | 0.05390 | 0 | — |
| 20261226-042735 | c57a960995b | tt.context_sweep | 0.05863 | 0 | — |
| 20261226-043106 | c57a960995b | reference.compare | 0.02723 | 0 | — |
| 20261226-043244 | c57a960995b | tt.test_grouped, tt.test_long_group, tt.profile_layer | 0.02195 | 1 | — |
| 20261226-043403 | c57a960995b | tt.test_weight_cache, tt.test_prompt_projection, tt.test_mamba_prefill | 0.03473 | 0 | — |
| 20261226-043609 | e9a9bc7931b | tt.sampler | 0.00306 | 0 | — |
| 20261226-043620 | 76fe9bbaec3 | tt.test_attention_prefill, tt.test_attention | 0.02834 | 0 | — |
| 20261226-043802 | 81e775dbd9e | tt.test_precision, reference.compare | 0.04640 | 0 | — |
| 20261226-044049 | c57a960995b | serving.validate | 0.05445 | 0 | — |
| 20261226-044406 | e9b367ca60c | serving.check_events | 0.00361 | 0 | — |
| 20261226-044419 | 153e00cdcb4 | tt.profile_layer | 0.01639 | 0 | — |
| 20261226-044518 | 3b38f6eebf7 | reference.compare, reference.mixed_head, reference.bounds | 0.02778 | 0 | — |
| 20261226-044658 | 0eaf2b46165 | tt.test_bulk, tt.test_tail | 0.05112 | 0 | — |
| 20261226-045003 | 23d1a05cac9 | tt.profile_layer | 0.01167 | 0 | — |
| 20261226-045045 | 5a4e2207126 | tt.test_long_group | 0.00472 | 0 | — |
| 20261226-045102 | e6961297de4 | tt.test_attention | 0.04751 | 0 | — |
| 20261226-045353 | cd2f06728d0 | tt.test_grouped, tt.test_long_group | 0.00722 | 0 | — |
| 20261226-045420 | 0c7490ce795 | tt.test_six | 0.00417 | 0 | — |
| 20261226-045435 | d73048ca887 | tt.test_prompt_projection | 0.02223 | 0 | — |
| 20261226-045555 | 32c3951a36c | tt.test_long_group | 0.00750 | 0 | — |
| 20261226-045622 | 01e1bf7efb9 | tt.test_attention_prefill | 0.03500 | 0 | — |
| 20261226-045829 | d6654d01b53 | tt.context_sweep, reference.compare, reference.bounds | 0.04779 | 0 | — |
| 20261226-050121 | d6654d01b53 | serving.validate | 0.33033 | 0 | — |
| 20261226-052110 | d6654d01b53 | evals.serve_eval | 0.10891 | 0 | — |
| 20261226-052743 | d6654d01b53 | tt.test_layers, tt.test_batch | 0.03723 | 0 | — |
| 20261226-052957 | 8e0f2d06698 | tt.test_mamba | 0.03751 | 0 | — |
| 20261226-053212 | 31713b8c614 | tt.test_attention_prefill, tt.test_attention | 0.06363 | 0 | — |
| 20261226-053602 | d6654d01b53 | tt.context_sweep | 0.03334 | 0 | — |
| 20261226-053802 | faafdd55e47 | tt.test_long_group | 0.01028 | 0 | — |
| 20261226-053839 | 396eb18106c | tt.test_attention_prefill, tt.test_intermediate | 0.03724 | 0 | — |
| 20261226-054054 | 954eff2c053 | tt.test_union_tp | 0.01056 | 0 | — |
| 20261226-054132 | d6654d01b53 | serving.validate | 0.10891 | 0 | — |
| 20261226-054804 | d6654d01b53 | serving.validate | 0.10696 | 0 | — |
| 20261226-055430 | 07ff07d06ef | tt.test_union_tp | 0.00861 | 0 | — |
| 20261226-055501 | b3822e9eeb5 | tt.test_pair_read | 0.02445 | 0 | — |
| 20261226-055629 | b067d65e298 | tt.test_long_group | 0.00861 | 0 | — |
| 20261226-055700 | 13e08d40e94 | tt.test_grouped | 0.00722 | 0 | — |
| 20261226-055727 | 2ac43adec84 | tt.context_sweep | 0.02945 | -6 | reset notice |
| 20261226-060056 | 2ac43adec84 | reference.compare | 0.03807 | 0 | — |
| 20261226-060313 | d6654d01b53 | reference.compare | 0.02862 | 0 | — |
| 20261226-060457 | 8d5a33885e8 | tt.test_union_tp | 0.00556 | 0 | — |
| 20261226-060517 | 4fa67126937 | tt.test_pair_read | 0.02334 | 0 | — |
| 20261226-060642 | fce56a05cac | tt.test_long_group | 0.00750 | 0 | — |
| 20261226-060709 | d6654d01b53 | evals.serve_eval | 5.87389 | 1 | — |
| 20261226-115935 | 5cc78879f88 | tt.test_prompt_projection | 0.01695 | 0 | — |
| 20261226-120036 | 728074a8fa1 | tt.test_scan_post | 0.02028 | 0 | — |
| 20261226-120150 | b364b45487c | tt.profile_attention_prefill | 0.01611 | 0 | — |
| 20261226-120248 | ae082b60c3b | tt.test_long_group | 0.00917 | 0 | — |
| 20261226-120321 | 713e9e17892 | tt.context_sweep | 0.07557 | 0 | — |
| 20261226-120753 | 238c8661388 | tt.test_long_group | 0.00806 | 0 | — |
| 20261226-120823 | 0ce073d0e78 | reference.prefix_pages | 0.04418 | 0 | — |
| 20261226-121102 | 0302988f421 | tt.test_pair_read | 0.01751 | 0 | — |
| 20261226-121205 | 5ffae393714 | tt.test_long_group | 0.01056 | 0 | — |
| 20261226-121244 | 07a31716c5a | tt.test_group_tp | 0.00278 | 1 | — |
| 20261226-121254 | 5e9ab388976 | tt.test_prompt_projection | 0.00667 | 0 | — |
| 20261226-121318 | d6654d01b53 | evals.tau_probe | 0.36147 | 0 | — |
| 20261226-123500 | 06b94e1bf0c | tt.test_prompt_projection | 0.00972 | 0 | — |
| 20261226-123535 | 06b94e1bf0c | tt.test_union_tp, tt.sampler | 0.01528 | 0 | — |
| 20261226-123630 | e73883c7051 | tt.test_attention_prefill | 0.00639 | 0 | — |
| 20261226-123653 | 6f91b0d91b2 | tt.test_mamba_prefill, tt.test_scan_post | 0.05946 | 0 | — |
| 20261226-124028 | b48c946e697 | tt.profile_experts | 0.00361 | 0 | — |
| 20261226-124041 | 3c5edba8789 | tt.test_union_tp | 0.00472 | 0 | — |
| 20261226-124058 | c9245ccd693 | tt.test_group_tp | 0.02612 | 0 | — |
| 20261226-124233 | d6654d01b53 | reference.compare | 0.03556 | 0 | — |
| 20261226-124441 | 64938068204 | tt.test_shared_tail | 0.00556 | 0 | — |
| 20261226-124501 | faf09880cfa | tt.test_long_group | 0.01000 | 0 | — |
| 20261226-124537 | d10672609f5 | tt.test_buckets | 0.04945 | 0 | — |
| 20261226-124836 | 0aac1e2fd86 | tt.sampler | 0.01250 | 0 | — |
| 20261226-124921 | ba9e9df5bb5 | tt.test_attention_batch | 0.02167 | 0 | — |
| 20261226-125039 | 92b0ad03c1b | tt.test_mamba, tt.test_mamba_prefill | 0.05446 | 0 | — |
| 20261226-125356 | ce940c4b019 | tt.test_long_group | 0.01028 | 0 | — |
| 20261226-125433 | 33c22b0785f | tt.context_sweep | 0.04473 | 0 | — |
| 20261226-125714 | d6654d01b53 | reference.tau_capture | 0.01000 | 0 | — |
| 20261226-125750 | db227f20c59 | tt.test_attention_prefill | 0.02334 | 0 | — |
| 20261226-125915 | db4ecd5fea7 | shell wrapper | 0.07030 | 0 | — |
| 20261226-130328 | acad736487e | tt.test_mamba_prefill | 0.03390 | 0 | — |
| 20261226-130530 | 93be01d89c8 | tt.test_attention_batch | 0.05779 | 0 | — |
| 20261226-130859 | 0824990a2a4 | tt.test_union_tp | 0.00500 | 1 | reset notice |
| 20261226-131100 | db4ecd5fea7 | serving.validate | 0.37564 | 0 | — |
| 20261226-133333 | aa975edf27e | tt.test_pair_read | 0.02112 | 0 | — |
| 20261226-133449 | 5c53853508c | tt.test_wide | 0.02584 | 0 | — |
| 20261226-133622 | 7cbfa63371c | tt.test_attention_exponential | 0.01334 | 0 | — |
| 20261226-133711 | a1d54f58267 | tt.test_union_tp | 0.04418 | 0 | — |
| 20261226-133950 | 22c75a2db4f | tt.test_mamba_prefill | 0.03112 | 0 | — |
| 20261226-134142 | b0b950db478 | tt.test_union_tp | 0.00389 | 0 | — |
| 20261226-134156 | db4ecd5fea7 | evals.serve_eval | 0.13114 | 0 | — |
| 20261226-134949 | ec156f0a4d8 | tt.sampler | 0.00778 | 0 | — |
| 20261226-135017 | 0b22e6d652a | tt.test_attention_batch | 0.02528 | 0 | — |
| 20261226-135148 | 3c66bfd92d7 | tt.sampler | 0.01028 | 0 | — |
| 20261226-135225 | bb115340ec4 | tt.test_mamba_prefill | 0.03501 | 0 | — |
| 20261226-135432 | 0b21472cc21 | tt.test_union_tp | 0.00861 | 0 | — |
| 20261226-135503 | 79f73597e89 | tt.sampler | 0.00972 | 0 | — |
| 20261226-135538 | db4ecd5fea7 | serving.validate | 0.12058 | 0 | — |
| 20261226-140253 | 80ca778c29f | tt.test_mamba_prefill | 0.02695 | 0 | — |
| 20261226-140430 | 2f27a3dce1a | tt.test_union_tp | 0.00972 | 0 | — |
| 20261226-140505 | db4ecd5fea7 | serving.validate | 0.12057 | 0 | — |
| 20261226-141219 | b40b88fe58a | tt.test_shared_tail | 0.00750 | 0 | — |
| 20261226-141247 | 8c7162783fd | tt.test_attention | 0.02945 | 0 | — |
| 20261226-141433 | 0ddb50ce072 | no job log | — | — | — |
| 20261226-141708 | 18a07db7675 | tt.test_pair_read | 0.01250 | 0 | — |
| 20261226-141753 | db4ecd5fea7 | evals.serve_eval | 0.61626 | 1 | — |
| 20261226-145452 | 0ddb50ce072 | tt.sampler | 0.01612 | 0 | — |
| 20261226-145550 | db4ecd5fea7 | tt.context_sweep | 0.64622 | 0 | — |
| 20261226-153437 | 65950df9335 | shell wrapper | 0.05695 | 0 | — |
| 20261226-153802 | 65950df9335 | tt.test_buckets | 0.04278 | 0 | — |
| 20261226-154037 | 65950df9335 | serving.validate | 0.29588 | 0 | — |
| 20261226-155822 | 65950df9335 | evals.serve_eval | 0.27256 | 0 | — |
| 20261226-161444 | 8f3b252b6ac | tt.test_prompt_projection | 0.02695 | 0 | — |
| 20261226-161621 | f28ef7c8bd1 | tt.test_attention_exponential | 0.00972 | 0 | — |
| 20261226-161656 | 166391ec561 | tt.test_long_group | 0.00945 | 0 | — |
| 20261226-161730 | 09f75e38f89 | tt.test_shared_tail, tt.test_long_group | 0.01445 | 0 | — |
| 20261226-161823 | d8af9ab2355 | tt.context_sweep | 0.03501 | 0 | — |
| 20261226-162029 | 82f641adc7e | tt.collective | 0.00361 | 0 | — |
| 20261226-162042 | dc8a1160b03 | shell wrapper | 0.05945 | 0 | — |
| 20261226-162417 | 65950df9335 | serving.validate | 0.11863 | 0 | — |
| 20261226-163124 | 65950df9335 | serving.validate | 0.11836 | 0 | — |
| 20261226-163830 | 83d7cc81585 | tt.sampler | 0.03639 | 0 | — |
| 20261226-164041 | b3b280dd4f4 | tt.test_pair_read | 0.01806 | 0 | — |
| 20261226-164147 | ab1dfa2d42f | tt.test_packed | 0.03501 | 0 | — |
| 20261226-164353 | 85c7df926ca | tt.test_shared_tail, tt.test_long_group | 0.01389 | 0 | — |
| 20261226-164443 | 4ba23e660ea | tt.test_shared_tail | 0.00639 | 0 | — |
| 20261226-164507 | 637bf7b8f26 | tt.test_prompt_projection | 0.00528 | 0 | — |
| 20261226-164526 | 65950df9335 | tt.context_sweep | 0.06557 | 0 | — |
| 20261226-164922 | db4ecd5fea7 | evals.serve_eval | 0.21533 | 0 | — |
| 20261226-170218 | 2942d830be5 | tt.test_long_group | 0.00917 | 0 | — |
| 20261226-170251 | 845e86d6bb7 | tt.test_attention_prefill, tt.profile_attention_prefill, tt.test_attention_poly, tt.test_attention_exponential | 0.02473 | 1 | — |
| 20261226-170420 | d8af9ab2355 | serving.validate | 0.21892 | 0 | — |
| 20261226-171728 | 2469fe42a4a | tt.test_joint_decode | 0.05668 | 0 | — |
| 20261226-172053 | 32447b0de75 | tt.test_prompt_projection, tt.test_mamba | 0.03945 | 0 | — |
| 20261226-172315 | 7e453b5b89d | tt.test_union_tp | 0.03362 | 0 | — |
| 20261226-172516 | 7e453b5b89d | tt.context_sweep | 0.04417 | 0 | — |
| 20261226-172756 | 65950df9335 | evals.serve_eval | 1.49502 | 0 | — |
| 20261226-185738 | f0d5b1d131a | tt.test_shared_tail, tt.test_long_group | 0.01973 | 0 | — |
| 20261226-185849 | 7d83c6734a6 | tt.test_shared_tail | 0.00250 | 1 | reset notice |
| 20261226-190041 | 16ceb039dc5 | tt.test_packed | 0.04723 | 0 | — |
| 20261226-190332 | 7fd98f9d714 | tt.test_qkv_split | 0.01223 | 0 | — |
| 20261226-190416 | d6654d01b53 | evals.serve_eval | 0.32815 | 0 | — |
| 20261226-192358 | 6aac47bfbe8 | tt.test_attention_exponential | 0.02667 | 1 | — |
| 20261226-192534 | ea4a751e02a | tt.test_long_group | 0.01000 | 0 | — |
| 20261226-192610 | 0105a236663 | tt.test_joint_decode | 0.12809 | 0 | — |
| 20261226-193352 | fc9def41875 | tt.test_prompt_projection, tt.test_mamba, tt.test_mamba_prefill | 0.08057 | 0 | — |
| 20261226-193842 | 4fd3de21cf2 | shell wrapper | 0.06668 | 0 | — |
| 20261226-194243 | 7e453b5b89d | tt.context_sweep | 0.04723 | 0 | — |
| 20261226-194533 | 732b1832829 | tt.test_shared_tail | 0.00695 | 0 | — |
| 20261226-194558 | 085a6dc37ff | tt.test_qkv_split | 0.01278 | 0 | — |
| 20261226-194645 | c8e02fb852c | tt.test_long_group | 0.01306 | 0 | — |
| 20261226-194732 | ecc4466a4eb | shell wrapper | 0.04056 | 0 | — |
| 20261226-194958 | 4a44cfa2e4e | evals.serve_eval | 0.31898 | 0 | reset notice |
| 20261226-201050 | a0586a133f2 | tt.test_attention | 0.08224 | 0 | — |
| 20261226-201546 | 30ebb80dcd1 | shell wrapper | 0.00528 | 1 | — |
| 20261226-201605 | 24bf08ffbbd | tt.context_sweep | 0.06530 | 0 | — |
| 20261226-202001 | 7e2a8ac21ca | tt.test_prompt_projection | 0.04057 | 0 | — |
| 20261226-202227 | 4fd63d77aeb | serving.validate | 0.10753 | 0 | — |
| 20261226-202854 | 4fd63d77aeb | serving.validate | 0.10920 | 0 | — |
| 20261226-203528 | 4fd3de21cf2 | serving.validate | 0.32034 | 0 | — |
| 20261226-205441 | 5ab874710e9 | tt.test_joint_decode | 0.08335 | 0 | — |
| 20261226-205942 | 923dcef3f6f | tt.test_page_schedules | 0.01278 | 1 | — |
| 20261226-210028 | 22a367286e7 | tt.collective | 0.00556 | 0 | — |
| 20261226-210048 | ac29ac04559 | shell wrapper | 0.00222 | 1 | — |
| 20261226-210056 | 593dbd9d5c1 | tt.test_group_tails | 0.00250 | 1 | — |
| 20261226-210106 | 25575d328f9 | tt.test_attention_prefill, tt.test_attention_exponential, tt.test_attention_unity, tt.test_attention_poly | 0.01639 | 1 | — |
| 20261226-210205 | 96068529dcf | shell wrapper | 0.04557 | 0 | — |
| 20261226-210449 | 96068529dcf | shell wrapper | 0.01751 | 0 | — |
| 20261226-210552 | 53141b4aaa8 | tt.test_prompt_projection, tt.test_mamba_prefill | 0.02056 | 0 | — |
| 20261226-210707 | 4fd3de21cf2 | evals.serve_eval | 0.28534 | 0 | — |
| 20261226-212414 | 8fc1d5bce63 | tt.test_long_tails | 0.05056 | 0 | — |
| 20261226-212717 | 453885c0d85 | tt.test_page_schedules | 0.02223 | 0 | — |
| 20261226-212837 | ba47f063f2c | tt.test_attention_exponential, tt.test_attention_unity, tt.test_attention_poly | 0.02056 | 1 | — |
| 20261226-212951 | 7de4c0acb06 | shell wrapper | 0.01695 | 0 | — |
| 20261226-213052 | 96068529dcf | tt.test_group_tails | 0.00861 | 0 | — |
| 20261226-213124 | 5ada16060fa | tt.test_long_tails | 0.04890 | 0 | — |
| 20261226-213420 | aee2e164c29 | tt.test_prompt_projection | 0.02445 | 0 | — |
| 20261226-213548 | 5b52e78ad9d | shell wrapper | 0.02723 | 0 | — |
| 20261226-213726 | 4fd3de21cf2 | serving.validate | 0.11391 | 0 | — |
| 20261226-214417 | 8ceae291431 | tt.test_joint_decode | 0.10558 | 0 | — |
| 20261226-215037 | c63c2dd3bdf | tt.test_attention_unity, tt.test_attention_poly | 0.04334 | 0 | — |
| 20261226-215313 | 96068529dcf | tt.test_page_schedules | 0.01195 | 1 | — |
| 20261226-215356 | 65950df9335 | reference.compare | 0.03417 | 0 | — |
| 20261226-215600 | f3f04f4502a | shell wrapper | 0.07363 | 1 | — |
| 20261226-220025 | af8b8cf9b18 | shell wrapper | 0.04612 | 1 | — |
| 20261226-220311 | 6b609a38941 | tt.collective | 0.00333 | 0 | — |
| 20261226-220324 | 592596d4c46 | shell wrapper | 0.03056 | 0 | — |
| 20261226-220514 | f891a3616a1 | tt.test_attention_exponential, tt.test_attention_prefill, tt.test_long_tails | 0.05418 | 0 | — |
| 20261226-220829 | 11b2e7e2a35 | tt.test_prompt_projection, tt.test_mamba, tt.test_mamba_prefill | 0.09474 | 0 | — |
| 20261226-221410 | c6f141e3fee | shell wrapper | 0.07585 | 0 | — |
| 20261226-221844 | 31d6b2ae708 | shell wrapper | 0.05140 | 1 | — |
| 20261226-222149 | cf0c37e8cd6 | tt.test_joint_decode | 0.08446 | 0 | — |
| 20261226-222653 | de446a08bca | tt.test_attention_consistent, tt.test_attention_prefill, tt.test_attention | 0.04112 | 0 | — |
| 20261226-222922 | 44aac2aac37 | tt.test_page_schedules | 0.04890 | 0 | — |
| 20261226-223218 | 0fc855b2559 | shell wrapper | 0.01695 | 0 | — |
| 20261226-223319 | c5686da7d82 | tt.test_prompt_projection, tt.test_mamba_prefill | 0.05251 | 0 | — |
| 20261226-223628 | c6f141e3fee | serving.validate | 0.34590 | 0 | — |
| 20261226-225714 | cf0c37e8cd6 | shell wrapper | 0.03306 | 0 | — |
| 20261226-225913 | 9aa1e408a00 | tt.test_long_tails | 0.05112 | 0 | — |
| 20261226-230218 | c5f9b28c76b | shell wrapper | 0.00472 | 1 | — |
| 20261226-230235 | c2c26850215 | shell wrapper | 0.00472 | 1 | — |
| 20261226-230252 | 18839678421 | tt.test_prompt_projection, tt.test_mamba | 0.04334 | 0 | — |
| 20261226-230528 | ae67310ba9e | tt.test_prompt_projection | 0.01472 | 0 | — |
| 20261226-230622 | c6f141e3fee | evals.serve_eval | 0.26423 | 0 | — |
| 20261226-232213 | 578de16505f | tt.test_prompt_projection | 0.00389 | 1 | — |
| 20261226-232227 | 3c78af28823 | shell wrapper | 0.07751 | 0 | — |
| 20261226-232707 | 9aa1e408a00 | tt.test_attention | 0.05695 | 0 | — |
| 20261226-233032 | 9dbf460089f | shell wrapper | 0.02834 | 0 | — |
| 20261226-233214 | 27f1c649759 | tt.test_prompt_links | 0.02195 | 0 | — |
| 20261226-233333 | 84651e16921 | tt.test_prompt_projection, tt.test_mamba_prefill | 0.06723 | 0 | — |
| 20261226-233736 | 7d495cba25f | tt.test_prompt_projection | 0.00972 | 0 | — |
| 20261226-233811 | c6f141e3fee | serving.validate | 0.14642 | 0 | — |
| 20261226-234658 | 292d50393cf | tt.test_prompt_projection | 0.01278 | 0 | — |
| 20261226-234745 | 9aa1e408a00 | tt.test_attention | 0.06863 | 0 | — |
| 20261226-235152 | de32a199e32 | tt.test_page_schedules | 0.02223 | 0 | — |
| 20261226-235312 | c13d082c840 | tt.test_prompt_links | 0.02056 | 0 | — |
| 20261226-235426 | 2a689be3480 | tt.test_prompt_projection, tt.test_mamba | 0.02278 | 0 | — |
| 20261226-235549 | 8b5a3e3bc42 | tt.test_prompt_links | 0.02223 | 0 | — |
| 20261226-235709 | 296a33e7a88 | tt.test_prompt_owner | 0.08724 | 0 | — |
| 20261227-000223 | 804af7c03c0 | tt.test_prompt_links | 0.02667 | 0 | — |
| 20261227-000359 | c6f141e3fee | tt.context_sweep | 0.05001 | 1 | reset notice |
| 20261227-000843 | 923f97a2596 | tt.test_attention_scale | 0.00194 | 1 | — |
| 20261227-000850 | ecfb169a396 | tt.test_prompt_projection, tt.test_mamba_prefill | 0.05529 | 0 | — |
| 20261227-001209 | 5cf2b2527e6 | tt.test_page_schedules | 0.02917 | 0 | — |
| 20261227-001354 | 12aea6fffbf | tt.test_attention, tt.test_attention_batch | 0.06918 | 0 | — |
| 20261227-001804 | eb55bea889d | tt.context_sweep | 0.06140 | 0 | — |
| 20261227-002145 | 1028544ad45 | tt.test_prompt_projection, tt.test_mamba, tt.test_mamba_joint | 0.13558 | 0 | — |
| 20261227-002953 | 5cf2b2527e6 | tt.test_page_schedules | 0.02806 | 0 | — |
| 20261227-003135 | becf7444117 | tt.test_attention_scale | 0.01028 | 0 | — |
| 20261227-003212 | d0dcd297223 | tt.test_prompt_projection, tt.test_mamba, tt.test_mamba_prefill | 0.06057 | 0 | — |
| 20261227-003550 | a92c409a7b6 | shell wrapper | 0.07751 | 0 | — |
| 20261227-004029 | a92c409a7b6 | serving.validate | 0.30893 | 0 | — |
| 20261227-005902 | a92c409a7b6 | tt.context_sweep | 0.06223 | 0 | — |
| 20261227-010246 | a92c409a7b6 | evals.serve_eval | 0.26506 | 0 | — |
| 20261227-011841 | a92c409a7b6 | serving.validate | 0.14058 | 0 | — |
| 20261227-012758 | a92c409a7b6 | evals.serve_eval | 1.77092 | 0 | — |
| 20261227-031414 | a92c409a7b6 | shell wrapper | 0.17058 | 1 | — |
| 20261227-032439 | a92c409a7b6 | shell wrapper | 0.18865 | 1 | — |
| 20261227-033558 | 6a485950161 | tt.max_suffix | 0.05002 | 1 | — |
| 20261227-033859 | 6d433e08702 | tt.max_tail | 0.02334 | 0 | — |
| 20261227-034023 | 8df9c01ca0f | tt.max_suffix | 0.08058 | 0 | — |
| 20261227-034514 | 6d433e08702 | tt.max_tail | 0.02869 | 0 | — |
| 20261227-034657 | 8df9c01ca0f | tt.max_suffix | 0.23449 | 0 | — |
| 20261227-040102 | 108b606573e | tt.test_logit_center | 0.01806 | 0 | — |
| 20261227-040208 | ea01e21ff7d | tt.test_router_precision | 0.02001 | 0 | — |
| 20261227-040320 | a6ffecbc913 | reference.gpqa_cohort | 0.26451 | 0 | — |
| 20261227-041913 | 94a88c3df0c | tt.max_tail | 0.16643 | 0 | — |
| 20261227-042913 | ea01e21ff7d | shell wrapper | 0.01973 | 1 | reset notice |
| 20261227-043207 | daed7b7dc59 | tt.test_tp_partials | 0.00167 | 1 | — |
| 20261227-043214 | 9457b61ed9c | tt.test_wide_expert | 0.01752 | 0 | — |
| 20261227-043317 | cbbb7171941 | tt.test_wide_mamba | 0.00389 | 0 | — |
| 20261227-043331 | 351c4dc022a | tt.test_wide_prompt | 0.02250 | 0 | — |
| 20261227-043453 | 367a0cdc3c8 | tt.test_gate_scores | 0.00222 | 1 | — |
| 20261227-043501 | b5b0e7e7a41 | shell wrapper | 0.06140 | 1 | — |
| 20261227-043843 | b5b0e7e7a41 | tt.test_wide_expert | 0.01889 | 0 | — |
| 20261227-043951 | 86d2dd075e7 | tt.test_wide_schedule | 0.01945 | 0 | — |
| 20261227-044101 | 84597e6084e | tt.test_tp_terms | 0.00250 | 1 | — |
| 20261227-044111 | bb7772f6831 | tt.test_gate_scores | 0.00306 | 1 | — |
| 20261227-044122 | bb7772f6831 | shell wrapper | 0.05501 | 1 | — |
| 20261227-044440 | d9e7debd631 | tt.test_tp_alignment | 0.00778 | 0 | — |
| 20261227-044509 | cd7170ac885 | tt.test_wide_expert | 0.00667 | 1 | — |
| 20261227-044533 | 9a83da2e651 | tt.test_gate_scores | 0.00722 | 0 | — |
| 20261227-044559 | bb7772f6831 | shell wrapper | 0.21395 | 1 | — |
| 20261227-045850 | a2ffd30a2af | tt.test_face_split | 0.03167 | 0 | — |
| 20261227-050045 | 967256a833b | tt.test_attention_precision | 0.01917 | 0 | — |
| 20261227-050154 | 983f03c3b35 | tt.test_wide_expert | 0.01834 | 0 | — |
| 20261227-050300 | 281f2cbc966 | tt.test_tp_alignment | 0.00750 | 0 | — |
| 20261227-050328 | bb7772f6831 | tt.max_suffix | 0.08587 | 0 | — |
| 20261227-050837 | 7faa5f8f6d3 | tt.test_face_split | 0.02389 | 0 | — |
| 20261227-051004 | 898e64a031f | tt.test_prompt_links | 0.01306 | 0 | — |
| 20261227-051051 | 64f0b24aa2f | tt.test_gate_scores | 0.00834 | 0 | — |
| 20261227-051121 | 844b32ebbd6 | tt.test_attention_precision | 0.04445 | 0 | — |
| 20261227-051402 | f4ae88f323a | shell wrapper | 0.05474 | 1 | — |
| 20261227-051719 | a4a54f0df77 | tt.test_scan_face | 0.02056 | 0 | — |
| 20261227-051834 | bb7772f6831 | tt.max_suffix | 0.08391 | 0 | — |
| 20261227-052336 | 64f0b24aa2f | tt.test_wide_expert | 0.01806 | 0 | — |
| 20261227-052441 | f6275a5155d | shell wrapper | 0.05251 | 0 | — |
| 20261227-052751 | cddc2024ed9 | tt.context_sweep | 0.06696 | 0 | — |
| 20261227-053152 | 1c1c7332195 | tt.test_prompt_links | 0.00639 | 0 | — |
| 20261227-053216 | e458f01a029 | tt.test_attention_precision | 0.01889 | 0 | — |
| 20261227-053324 | 9411711cd91 | tt.test_wide_expert | 0.04223 | 0 | — |
| 20261227-053556 | 5d6dc37f56d | shell wrapper | 0.05112 | 0 | — |
| 20261227-053901 | 06dda5a8eee | tt.test_scan_face | 0.03334 | 0 | — |
| 20261227-054101 | 80ed7a4eafb | tt.test_wide_expert | 0.01779 | 0 | — |
| 20261227-054205 | 4000371cfda | tt.test_wide_expert | 0.01472 | 1 | — |
| 20261227-054259 | d2c5f5b6238 | tt.test_attention_precision | 0.01945 | 0 | — |
| 20261227-054409 | a47b1cb6139 | tt.test_prompt_links | 0.00695 | 0 | — |
| 20261227-054435 | 274856acfe3 | tt.test_wide_schedule | 0.01695 | 0 | — |
| 20261227-054536 | ce154dd3d8d | tt.test_attention_precision | 0.01473 | 0 | — |
| 20261227-054629 | 5d6dc37f56d | shell wrapper | 0.24450 | 1 | — |
| 20261227-060110 | 87488522d3f | tt.test_tp_alignment | 0.01306 | 0 | — |
| 20261227-060157 | 80ed7a4eafb | tt.test_wide_expert | 0.01917 | 0 | — |
| 20261227-060307 | 44b5207a971 | tt.test_wide_expert | 0.12634 | -9 | reset notice |
| 20261227-061225 | 7c64c83d232 | tt.test_rows_joint | 0.06307 | 1 | — |
| 20261227-061613 | cf89e8255c1 | tt.test_attention_precision | 0.03917 | 0 | — |
| 20261227-061834 | ce7c05e7c2c | tt.test_wide_schedule | 0.01806 | 0 | — |
| 20261227-061939 | e8cce12f3ea | tt.test_attention_precision | 0.03501 | 0 | — |
| 20261227-062146 | 1f6b57a43d9 | tt.test_scan_face | 0.03223 | 0 | — |
| 20261227-062342 | 63587776c45 | shell wrapper | 0.09223 | -9 | reset notice |
| 20261227-063057 | 5d6dc37f56d | tt.max_suffix | 0.24309 | -6 | reset notice |
| 20261227-064716 | e31a67d400b | tt.test_attention_precision | 0.02417 | 0 | — |
| 20261227-064843 | 83e9cb56464 | tt.test_wide_expert | 0.01445 | 0 | — |
| 20261227-064935 | aa6c74bae36 | tt.test_attention_precision | 0.03584 | 0 | — |
| 20261227-065144 | 672814df8dc | tt.test_wide_expert | 0.01500 | 0 | — |
| 20261227-065239 | 5fb083873a1 | tt.test_rows_joint | 0.07168 | 0 | — |
| 20261227-065657 | 4ab5657b06c | tt.test_wide_expert | 0.01750 | 0 | — |
| 20261227-065800 | 2eae6342a94 | shell wrapper | 0.06084 | 0 | — |
| 20261227-070140 | e2e2fc27d4e | tt.test_scan_face | 0.03028 | 0 | — |
| 20261227-070329 | 99a21b007b4 | tt.test_wide_expert | 0.01667 | 0 | — |
| 20261227-070429 | 4e38efda017 | tt.test_scan_face | 0.04223 | 0 | — |
| 20261227-070701 | ab8a0157dc3 | tt.test_attention_streams | 0.01445 | 0 | — |
| 20261227-070754 | 4052874b1ec | tt.max_suffix | 0.06473 | 0 | — |
| 20261227-071147 | aa6c74bae36 | tt.test_attention_precision | 0.01361 | 0 | — |
| 20261227-071236 | aa6c74bae36 | tt.test_attention_precision | 0.01111 | 0 | — |
| 20261227-071317 | 0aeb4a3b377 | tt.test_rows_joint | 0.11585 | 0 | — |
| 20261227-072014 | 2eae6342a94 | shell wrapper | 0.04556 | 0 | — |
| 20261227-072258 | 2eae6342a94 | tt.test_page_schedules | 0.03112 | 0 | — |
| 20261227-072451 | e6b7ec2c96f | shell wrapper | 0.05140 | 0 | — |
| 20261227-072756 | ab8a0157dc3 | tt.test_attention_streams | 0.01695 | 0 | — |
| 20261227-072857 | 3ecd51c4c74 | tt.test_attention_streams | 0.01139 | 0 | — |
| 20261227-072938 | 2eae6342a94 | tt.test_max_scan | 0.03501 | 0 | — |
| 20261227-073145 | e6b7ec2c96f | shell wrapper | 0.28142 | 1 | — |
| 20261227-074838 | 3ecd51c4c74 | shell wrapper | 0.05751 | 0 | — |
| 20261227-075205 | 626492e9586 | tt.test_wide_expert | 0.01639 | 0 | — |
| 20261227-075305 | c42cd1f8fa5 | shell wrapper | 0.05807 | 0 | — |
| 20261227-075634 | 3d13e5aaa13 | tt.test_attention_streams | 0.02361 | 0 | — |
| 20261227-075759 | b725d88bfaf | tt.test_wide_expert | 0.03668 | 0 | — |
| 20261227-080011 | 2882b1d29ae | tt.test_wide_schedule | 0.01111 | 0 | — |
| 20261227-080052 | 53c5624d17f | tt.test_attention_streams | 0.01723 | 0 | — |
| 20261227-080154 | 3e7237b5135 | shell wrapper | 0.29699 | 1 | — |
| 20261227-081943 | 3ecd51c4c74 | tt.context_sweep | 0.07307 | 0 | — |
| 20261227-082407 | 58aba1f5eb3 | shell wrapper | 0.28477 | 1 | — |
| 20261227-084112 | a23d6fa9cbd | tt.test_attention_precision | 0.01945 | 0 | — |
| 20261227-084223 | c42cd1f8fa5 | serving.validate | 0.17978 | -9 | reset notice |
| 20261227-085453 | 22cb79d1d35 | tt.test_max_scan | 0.01195 | 0 | — |
| 20261227-085536 | 5f4f930b56f | tt.test_wide_expert | 0.01222 | 1 | — |
| 20261227-085620 | 5f4f930b56f | tt.test_wide_expert | 0.02640 | 0 | — |
| 20261227-085756 | a6bdf7a225e | shell wrapper | 0.05029 | 0 | — |
| 20261227-090057 | 536d8ac1794 | tt.test_wide_expert | 0.01278 | 0 | — |
| 20261227-090143 | 7dc4aa8c940 | tt.test_attention_precision | 0.03167 | 0 | — |
| 20261227-090338 | 8e63e0fbf96 | shell wrapper | 0.01167 | 1 | — |
| 20261227-090420 | 7b2806be14a | shell wrapper | 0.33144 | 1 | — |
| 20261227-092413 | a8b50a9548b | shell wrapper | 0.07501 | 0 | — |
| 20261227-092844 | 01ee66405df | tt.test_wide_expert | 0.02751 | 0 | — |
| 20261227-093023 | 869d0dd5bfc | tt.test_shared_prefill | 0.05585 | 1 | — |
| 20261227-093345 | d3880361621 | tt.sampler | 0.00500 | 0 | — |
| 20261227-093403 | 4f22cdcc908 | serving.validate | 0.09058 | 0 | — |
| 20261227-093929 | cad92264d55 | tt.test_wide_expert, tt.test_route_codec | 0.01028 | 1 | — |
| 20261227-094007 | dad5497894e | tt.test_shared_prefill | 0.05780 | 0 | — |
| 20261227-094335 | 8e63e0fbf96 | shell wrapper | 0.03001 | 0 | — |
| 20261227-094523 | 5842fe2fc5e | tt.test_attention_precision | 0.00695 | 1 | — |
| 20261227-094548 | fd43eef50f5 | tt.test_decode_pairs | 0.04779 | 0 | — |
| 20261227-094841 | 02e4ceaec5e | tt.test_decode_pairs | 0.02834 | 0 | — |
| 20261227-095023 | 551c6f99b62 | shell wrapper | 0.02362 | 0 | — |
| 20261227-095148 | 09f963af848 | tt.test_attention_precision | 0.01889 | 0 | — |
| 20261227-095256 | 47e7faec2e0 | tt.test_attention_precision | 0.00583 | 1 | — |
| 20261227-095318 | 8e6d1a0e208 | tt.test_decode_trajectory | 0.37285 | 0 | — |
| 20261227-101540 | fcb24b950d2 | tt.test_attention_precision | 0.02001 | 0 | — |
| 20261227-101652 | 8ed01796649 | tt.test_decode_trajectory | 0.40620 | 0 | — |
| 20261227-104115 | 6f093d1eade | serving.validate | 0.09058 | 1 | — |
| 20261227-104847 | d243425baba | serving.validate | 0.10031 | 0 | — |
| 20261227-105449 | 269cf256a5a | tt.max_suffix | 0.33119 | 0 | — |
| 20261227-111441 | 269cf256a5a | shell wrapper | 0.07947 | 0 | — |
| 20261227-111928 | 6cab75afaf1 | tt.test_decode_trajectory | 0.37400 | 0 | — |
| 20261227-114154 | 0c211871b4b | shell wrapper | 0.05002 | 0 | — |
| 20261227-114455 | 269cf256a5a | tt.context_sweep | 0.09253 | 0 | — |
| 20261227-115028 | c0183382287 | tt.test_decode_trajectory | 0.35758 | 0 | — |
| 20261227-121156 | 102582005ec | shell wrapper | 0.03001 | 0 | — |
| 20261227-121349 | 9ee67950f63 | tt.test_decode_trajectory | 0.36035 | 0 | — |
| 20261227-123625 | 6b99aafd2d2 | shell wrapper | 0.11114 | 0 | — |
| 20261227-124306 | 6b99aafd2d2 | tt.test_shared_prefill | 0.05724 | 0 | — |
| 20261227-124633 | 6b99aafd2d2 | shell wrapper | 0.31062 | 1 | — |
| 20261227-130516 | 6b99aafd2d2 | serving.validate | 0.37760 | 0 | — |
| 20261227-132756 | 6b99aafd2d2 | evals.serve_eval | 0.29645 | 0 | — |
| 20261227-134545 | 6b99aafd2d2 | serving.validate | 0.17198 | 0 | — |
| 20261227-135605 | 6b99aafd2d2 | evals.serve_eval | 2.79782 | 0 | — |
| 20261227-164357 | 6b99aafd2d2 | reference.gpqa_stream, reference.gpqa_cohort | 0.12586 | 0 | — |
| 20261227-165131 | 6b99aafd2d2 | evals.serve_eval | 3.42179 | 0 | — |
| 20261227-201650 | 6b99aafd2d2 | evals.serve_eval | 2.40965 | 0 | — |
| 20261227-224132 | 6b99aafd2d2 | evals.serve_eval | 0.47954 | 1 | — |
| 20261227-231030 | 6b99aafd2d2 | serving.validate | 5.19472 | 0 | — |
| 20261228-042212 | 6b99aafd2d2 | tt.context_sweep | 0.93769 | 0 | — |
| 20261228-051939 | 6b99aafd2d2 | tt.max_suffix | 0.34954 | 0 | — |
| 20261228-054041 | 67292d76fec | reference.max_device_history | 0.10949 | 0 | — |
| 20261228-054733 | b0678d09342 | reference.tau_turns | 0.09114 | 0 | — |
| 20261228-071339 | 9789ee87519 | reference.max_device_history | 0.17396 | 0 | — |
| 20261228-074311 | 6b99aafd2d2 | evals.serve_eval | 0.55104 | 1 | — |
| 20261228-081616 | 8862ef3a92d | reference.max_intrinsic | 0.04946 | 0 | — |
| 20261228-081914 | 6b99aafd2d2 | reference.compare | 0.76211 | 0 | — |
| 20261228-090458 | d8628b8bd25 | reference.tau_turns | 0.06392 | 0 | — |
| 20261228-090849 | 96374c524e8 | reference.max_paths | 0.44428 | 0 | — |
| 20261228-093528 | c930581f81d | reference.max_device_history | 0.12837 | 0 | — |
| 20261228-094311 | b286d6e5698 | reference.max_progressive | 0.33035 | 0 | — |
| 20261228-100301 | ea0027febaa | reference.max_pair_budget | 0.08308 | 0 | — |
| 20261228-100800 | 971beb7fbe6 | reference.max_device_history | 0.17754 | 0 | — |
| 20261228-101840 | 855a5caa1a9 | reference.max_progressive | 0.33868 | 0 | — |
| 20261228-103859 | 65e46942c08 | reference.max_pair_budget | 0.07390 | 0 | — |
| 20261228-104326 | adedce72dbc | reference.max_pair_budget | 0.34785 | 0 | — |
| 20261228-110418 | a70e40a46cf | reference.max_progressive | 0.34869 | 0 | — |
| 20261228-112514 | 8382fb99926 | reference.max_progressive | 0.37202 | 0 | — |
| 20261228-114734 | cc84f52fd53 | reference.max_pair_budget | 0.37425 | 0 | — |
| 20261228-121002 | 6b99aafd2d2 | evals.serve_eval | 0.49230 | 1 | — |
| 20261228-123935 | 816408b6f71 | reference.max_progressive | 0.33395 | 0 | — |
| 20261228-125937 | f569507d9c1 | reference.max_progressive | 0.32283 | 0 | — |
| 20261228-131900 | deb718cadf9 | reference.tau_turns | 0.03639 | 0 | — |
| 20261228-132111 | 6b99aafd2d2 | serving.validate | 0.05918 | 0 | — |
| 20261228-132444 | 56e18aebb6a | reference.max_device_history | 0.08974 | 0 | — |
| 20261228-133007 | 6b99aafd2d2 | tt.context_sweep | 0.04723 | 0 | — |
