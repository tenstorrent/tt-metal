# Breadcrumbs: nemochonk_flash_422b_a24b_preview

## C.linear_dense.attn_norm (2026-12-18)

- `tt/norm.py:TtWideRead`: wide-residual read + RMSNorm. The stream mix runs in fp32 on the chip's [640, 3 x 1408]
  residual slice (typecast, slice per stream, multiply by the fp32 scalar sigmoid(read_logit_s), add). It is cast to
  bf16, all_gathered over axis 1 to [640, 5632], and normalised with `ttnn.rms_norm` (eps from config, HiFi4 + fp32
  acc). The output is identical on the 4 TP chips of an SP row.
- The norm weight is a TILE [1, 1, 1, 5632] bf16 tensor. With a ROW_MAJOR [1, 1, 176, 32] gamma, rms_norm stays on
  its whole-row kernel, which needs 1.65 MB of L1 and fails at H = 5632. TILE gamma enables the streaming
  large-tensor kernel.
- `tt/layout.py`: the harness boundary. `residual_to_device` maps the reference [T*3, H] layout to per-chip
  [1, 1, 640, 3 x 1408] (SP rows by (p / 640) % 8, stream-major column blocks). `full_row_to_host` reads TP column 0's
  copy back in chunk order.
- `bringup/hooks.py:_READS` also maps ffn_norm and shortcut_norm to the same module, with the FFN prefix taken from
  `block_sublayer_indices`. Those mappings are untested until their own tasks.
- Settings: `NORM_FIDELITY` (HiFi4) and `NORM_FP32_ACC` (True), both listed in MAX_PRECISION.
- Gate: pcc 0.999996, rel vs CPU 0.0025 (limit 0.0067), auto_margin_min 2.71, 12 ttnn ops, host FLOPs 0.
- Re-run: `bfw job check --task C.linear_dense.attn_norm --gate-only`.
