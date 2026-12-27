# Ethernet counter probes

Read-only scripts; see `docs/performance_counters/eth_counters.md` section 6. Each states in its docstring what it must show.

- `eth_idle_drift.py`: a system with active ethernet links, nothing running (a single card has none). Queue registers readable and monotonic, idle rate, refresh of the firmware L1 block, firmware queue copies against the registers.
- `eth_validate.py`: any multi-chip system, slow dispatch, the all-connected-chips ethernet unit test with `TT_METAL_PROFILE_ETH_COUNTERS` off and on.

Run each only on a system nothing else has open: they refuse to start when any card is in use, because exalens and the unit test open every card. The scripts never write a device register; `eth_validate.py` runs a unit test that writes the L1 of its own ethernet cores like any test.
