# Nano three-stream wide residual

Experimental, decode-specific programs for replicated BF16 tensors with logical
shapes `streams=[3,3072]`, `update=[1,3072]`, and `norm_weight=[1,3072]`.
The Python entry points are in `ttnn/ttnn/operations/nano_residual.py` and use
`generic_op`, so no existing C++ registration or build files are changed.

- `prepare_read_factors` and `prepare_write_factors` evaluate the logits offline.
- `read` and `NanoResidualPrograms.read` use a fused three-stream mix followed by
  the optimized TTNN RMSNorm primitive. The free `read` function additionally
  copies the normalized result into its caller-owned output tensor.
- `write` and `NanoResidualPrograms.write` compute all three updated streams in
  place across worker cores. Programs are prebuilt for fixed tensor addresses.

## L1 layout

The mix originally retained all 96 BF16 mixed tiles in CB7 before copying them to
its output. That consumed 212,992 bytes of static CB space, ending at 309,248
bytes from the 96,256-byte CB base, and overlapped a resident L1 allocation at
288,512 bytes. The compute kernel now streams each mixed tile directly to the
writer, eliminating the 196,608-byte retained activation.

The remaining static layouts are:

| Program | Static CB bytes | Region end from the 96,256-byte base |
| --- | ---: | ---: |
| Three-stream mix | 16,384 | 112,640 |
| Three-stream write | 14,336 | 110,592 |

The focused regression test reserves L1 down to the reported 288,512-byte
frontier and checks both programs numerically. The original slow, fully custom
RMSNorm implementation was removed so every residual program exposed here uses
the bounded layouts above. The standard TTNN RMSNorm and unrelated CCL programs
have their own independent L1 requirements.
