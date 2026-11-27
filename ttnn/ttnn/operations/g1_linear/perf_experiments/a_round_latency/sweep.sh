#!/bin/bash
# usage: sweep.sh "<G1_KNOBS>" [test file]  -> one run of test_prefill128 + test_bank_family + test_flux_linear_2; prints per-case ns
cd /localdev/avelickov/2026_11_27/1656_avelickov_g1-matmul-ops/clones/g1_linear_run1/tt-metal
source python_env/bin/activate
T=ttnn/ttnn/operations/g1_linear/perf_experiments/a_round_latency/${2:-test_fork_bench.py}
out=$(G1_KNOBS="$1" timeout 1800 scripts/run_safe_pytest.sh --run-all --profile --no-py-zones "$T::test_prefill128" "$T::test_bank_family" "$T::test_flux_linear_2" -s --import-mode=prepend 2>&1)
echo "$out" > /tmp/arl_sweep_last.log
echo "$out" | python3 -c "
import sys,re
inj=None; acc=None
for l in sys.stdin:
    if l.startswith('ARL injectors'): inj=l.split(':',1)[1].strip()
    if l.startswith('ACC'): acc=l.strip()
    m=re.search(r'perf summary .*min=(\d+)ns',l)
    if m and acc:
        print(f'{acc:60s} ns={m.group(1)} inj={inj}'); inj=None; acc=None
"
echo "$out" | grep -cE "PASSED" | sed 's/^/passed: /'
