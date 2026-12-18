cd "$(dirname "$0")"
J=../devjob.sh
bash $J ccl_ring_a 500 200 -- python ccl_probe.py ring ar_dram,ar_l1,rs,ag,rs_ag
bash $J ccl_line_c 500 200 -- python ccl_probe.py line ag,rs_ag,ara_12,ara_24,ara_12_one,ara_24_one
bash $J ccl_ring_c 500 200 -- python ccl_probe.py ring ara_12,ara_24,ara_12_one,ara_24_one
LINKS=2 bash $J ccl_ring_b 500 200 -- python ccl_probe.py ring ar_dram,rs_ag,ara_12_one
