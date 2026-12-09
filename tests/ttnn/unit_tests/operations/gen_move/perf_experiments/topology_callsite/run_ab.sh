#!/bin/bash
# run_ab.sh: bench of record (bench_cases_topo.py copy), 3 rounds x {gen, cand, stock} x cases, order rotated per round.
cd /localdev/pmilojevic/campaign/bh-qb-15/slots/chip0; source python_env/bin/activate; export TT_METAL_HOME=$PWD
D=tests/ttnn/unit_tests/operations/gen_move/perf_experiments/topology_callsite
orders=("gen cand stock" "stock cand gen" "cand gen stock")
for r in 1 2 3; do
  for c in c1_half c1_full; do
    for impl in ${orders[$((r-1))]}; do
      L=$D/logs/r${r}_${c}_${impl}.log
      BENCH_IMPL=$impl BENCH_CASES=$c scripts/run_safe_pytest.sh $D/bench_cases_topo.py::test_bench > $L 2>&1
      echo "r$r $c $impl rc=$? $(grep -aE '^BENCH_HOST' $L | tail -1 | sed 's/(host.*//') $(grep -aoE 'programs_per_launch=[0-9None]+' $L | tail -1) $(grep -ac '^BENCH_OK' $L)ok"
    done
  done
done
