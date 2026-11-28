#!/bin/bash
# run golden chunk $1 (ids_$1.txt) into out_$1 and check it against the regression baseline
cd /data/malimpic/evalruns/2026_11_27/1147_malimpic_2026_11_23_1317_run1_all_gather_rms_norm/clones/all_gather_rms_norm_reiterate_73e2c368790d_run1/tt-metal
G=ttnn/ttnn/operations/all_gather_rms_norm/perf_experiments/coordinator_round2_p2/golden
B=/data/malimpic/evalruns/2026_11_27/1147_malimpic_2026_11_23_1317_run1_all_gather_rms_norm/results/all_gather_rms_norm_reiterate_73e2c368790d/run_1/refinements/regression_baseline
mapfile -t ids < $G/ids_$1.txt
rm -rf $G/out_$1
eval/eval_test_runner.sh --precompile "${ids[0]}" $G/out_$1 "${ids[@]:1}" > $G/log_$1.txt 2>&1
source python_env/bin/activate
python3 -m eval.regression $B $G/out_$1 --only-present 2>&1 | tail -4
grep -E "passed|failed" $G/out_$1/golden_results.txt 2>/dev/null | tail -2
