# Perf tournament 4 (conv2d-009 focus) — shared measurement tools

- `prof.sh <case_id>...` — profiled run (golden runner, chip $CHIP) of the given LOOSE_CASES ids; prints
  `DEVICE KERNEL DURATION [ns]` per case. `PROBE=<pytest node prefix>` swaps the probe test
  (default: test_gen_conv2d_perf_guard.py::test_perf_probe). Device zones land in
  generated/profiler/.logs/profile_log_device.csv.
- `zones.py` — per-zone p50/max/min over cores (per-core total of each zone).
- `percore.py z1,z2,...` — per-core table, sorted by the first zone (sum over the 3 TRISCs for compute zones).
- `ablation.patch` — temporary payload stubs (TT_GEN_CONV2D_ABL=WRITE,FILL,UNT,TIL,MM); applied, measured,
  reverted — never part of the op. Use with PROBE=tests/ttnn/unit_tests/operations/gen_conv2d/probes/test_abl_probe.py::test_abl
  (swallows the expected accuracy failure so the profiler report is still written).
- Gotcha: "Source location hashes are colliding" at device close = two zone source lines hashed equal after
  line shifts; move the zone by a line.
