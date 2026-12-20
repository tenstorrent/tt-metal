# Nano three-stream wide residual

Experimental, decode-specific programs for replicated BF16 tensors with logical
shapes `streams=[3,3072]`, `update=[1,3072]`, and `norm_weight=[1,3072]`.
The Python entry points are in `ttnn/ttnn/operations/nano_residual.py` and use
`generic_op`, so no existing C++ registration or build files are changed.

- `prepare_read_factors` and `prepare_write_factors` evaluate the logits offline.
- `read` is a fully fused single-core mix + RMSNorm program with a caller-owned
  output. Its scalar RISC variance pass is correct but is not the fastest path.
- `NanoResidualPrograms.read` is the preferred hybrid: a fused three-stream mix
  into a fixed-address buffer, followed by the optimized TTNN RMSNorm primitive.
- `write` and `NanoResidualPrograms.write` compute all three updated streams in
  place across worker cores. Programs are prebuilt for fixed tensor addresses.

The tests include randomized-logit host references, single-device and replicated
TP4 correctness checks, and chained-TTNN comparisons. The preferred hybrid exists
because the fully custom RMS reduction was about 240 us on the target QuietBox,
while the hybrid completed the complete read in about 100 us in the same setup.
