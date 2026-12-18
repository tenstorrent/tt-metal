cd "$(dirname "$0")"
J=../devjob.sh
bash $J aiclk 400 200 -- python aiclk_probe.py
bash $J ccl_line_a 500 200 -- python ccl_probe.py line ar_dram,ar_l1,rs,ag,rs_ag
LINKS=2 bash $J ccl_line_b 500 200 -- python ccl_probe.py line ar_dram,ar_l1,rs_ag
bash $J ccl_line_c 500 200 -- python ccl_probe.py line ara_12,ara_24,ara_12_one,ara_24_one
bash $J ccl_ring_a 500 200 -- python ccl_probe.py ring ar_dram,ar_l1,rs,ag,rs_ag
LINKS=2 bash $J ccl_ring_b 500 200 -- python ccl_probe.py ring ar_dram,ar_l1,rs_ag
bash $J ccl_ring_c 500 200 -- python ccl_probe.py ring ara_12,ara_24,ara_12_one,ara_24_one
