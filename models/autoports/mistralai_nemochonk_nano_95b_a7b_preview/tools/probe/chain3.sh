cd "$(dirname "$0")"
J=../devjob.sh
bash $J aiclk2 400 200 -- python aiclk_probe.py
bash $J dsm 500 250 -- python dsm_probe.py
bash $J ds_ccl_test 600 300 -- python -m pytest -x -s -q /home/ttuser/bringup-nemochonk-claude/tt-metal/models/demos/deepseek_v3_b1/tests/unit_tests/test_ccl_all_reduce.py::test_ccl_all_reduce
