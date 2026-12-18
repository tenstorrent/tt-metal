cd "$(dirname "$0")"
echo "=== ring"; python ccl_probe.py ring ar_dram,ar_l1,rs,ag,rs_ag,ara_12,ara_24,ara_12_one,ara_24_one
echo "=== line c"; python ccl_probe.py line ag,rs_ag,ara_12,ara_24,ara_12_one,ara_24_one
echo "=== dsm"; python dsm_probe.py
echo "=== ds ccl"; python -m pytest -x -s -q /home/ttuser/bringup-nemochonk-claude/tt-metal/models/demos/deepseek_v3_b1/tests/unit_tests/test_ccl_all_reduce.py::test_ccl_all_reduce
echo "=== links2"; LINKS=2 python ccl_probe.py ring ar_dram,rs_ag,ara_12_one
