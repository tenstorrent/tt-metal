# Changelog: relu2_expert_ffn

## Phase 0 — Core implementation

- **SUPPORTED**: dtype [bfloat16], weight_dtype [bfloat8_b], x_layout [ROW_MAJOR], fp32_dest_acc_en [False], geometry [mappable]. EXCLUSIONS: none.
- **Scheme**: one generic-op dispatch for all 16 experts. I-split weight-stationary: 14 groups × 8 compute cores each hold their expert's W1[:, 2 cols] and W2[16 rows, 6 cols] slices in L1 (read once per expert, prefetched one expert ahead); 8 prep cores read row-major x, tilize, multicast each [4×8]-tile block (rotating `ttnn.Mcast`); `a` gathered within each 8-core group (rotating `ttnn.Mcast`), mm2 partials reduce-scattered 14-way to owner cores (TileSum). Offsets/counts read on device only.
- **Accuracy**: PCC 0.9996, relative RMS 0.029 (limit 0.995 / 0.06) on model shapes.
- **Golden**: 8 / 8 pass (supported_pass 8).
- **Perf (device ns)**: typical 1600 rows 1 790 000 (target 1 333 000); hot 4000 rows 2 620 000 (target 2 933 000).
- **Issues**: rotating-sender `ttnn.Mcast` needs rectangular receiver groups (mcast.cpp:85-89) → gather groups are rows of 8 + 4×2 blocks and the x multicast covers the full compute+prep rectangle; `matmul_block` spill/reload under 16-bit DEST never reconfigures the packer to a bf8 out CB → mm1 uses packer L1 accumulation.
- **Tests added**: `test_relu2_expert_ffn.py` (acceptance, 4 cases), `test_relu2_expert_ffn_precision_baseline.py`, `test_relu2_expert_ffn_perf.py` (profiling bench).
