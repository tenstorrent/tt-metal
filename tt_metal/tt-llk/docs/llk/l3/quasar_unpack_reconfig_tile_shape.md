# Quasar unpack reconfig with a tile-shape change (design note, draft)

Status: proposal for discussion with the LLK owners. Nothing here is implemented.

## Today

- `llk_unpack_reconfig_data_format_src{a,b}` on Quasar (`tt_metal/hw/ckernels/quasar/metal/llk_api/llk_unpack_common_api.h`) only accept `p_dim_stride_target::IGNORE`; any other value hits the `static_assert` "Quasar unpack reconfig does not support stride/tile-dimension changes".
- They call `_llk_unpack_reconfig_data_format_src_` (`tt_llk_quasar/llk_lib/llk_unpack_common.h`), which rewrites only the unpacker gasket output format (`THCON_UNPACKER<N>_REG0_OUT_DATA_FORMAT`).
- On WH/BH, `FACE_ROW_MAJOR` also reprograms the THCON face/row strides and tile dims, because there the tile shape lives in unpacker config registers.

## Why Quasar is different

On Quasar the L1 layout of an operand (face column/row dims, faces per tile, data format) lives in its buffer descriptor, built by `construct_buf_desc(TensorShape, ...)` (`tt_llk_quasar/common/inc/ckernel_buf_desc.h`) and selected per UNPACR through `buf_desc_id`. The unpack MOPs are also programmed per `TensorShape` in each op's `_init_` (for example `_llk_unpack_unary_operand_init_(buf_desc_id, tensor_shape, num_tiles)`).

So "change the tile shape between ops" is not a register write next to the format change. It means one of:

1. **Re-run the op init with the new `TensorShape`.** That already happens: every Quasar unpack `_init_` takes a `TensorShape` and rebuilds the MOP; the buffer descriptor for the new operand carries its own dims. A reconfig would then only need the format change it does today.
2. **Reprogram the buffer descriptor in place** for an existing `buf_desc_id` (new y_dim/z_dim), for kernels that reuse one descriptor across operands of different shapes.
3. **Accept `FACE_ROW_MAJOR` as a no-op on Quasar** in the llk_api (documented), when the following op init is guaranteed to reprogram the shape.

## Questions for the LLK owners

- Is option 1 the intended model (shape owned by buffer descriptor + op init), making `dim_stride_target` meaningless on Quasar? If so, relax the `static_assert` to a documented no-op (option 3) so shared compute-API code compiles unchanged.
- Are there kernels that reuse one `buf_desc_id` for operands with different face dims (option 2)? None were found in the Quasar test kernels.
- Any stall requirement when a descriptor changes while an UNPACR using it may still be in flight?

## Callers today

Only `tt_metal/hw/inc/api/compute/experimental/2_0/hadamard.h` passes `FACE_ROW_MAJOR`, and it is not built for Quasar. No Quasar production kernel needs a tile-shape reconfig today.
