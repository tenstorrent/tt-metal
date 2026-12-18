# Indexer normalization

01:49 UTC, estimate 0.35 h. Fuse key LayerNorm into cache insertion. Reading and writing the 128-wide key as a separate stage would cost 512 bytes per token, 0.001 µs at nominal DRAM rate plus one dispatch. Repeating each BF16 vector eight times in L1 lets a full 32×32 scalar reduction compute the same moments without masking. Read only the first 1024 repeated gamma and beta values of the decoder's [4,3072] parameter table. The 3072-wide query input follows the same arithmetic on three tiles, reading and writing 12 KiB total per token (0.024 µs) if it requires its own stage. Use FP32 accumulation, centered variance and epsilon 1e-6 on both.

3c4be5ac3ca, 0.09 h elapsed. On 257 rows of layer 5 with BF16-rounded inputs, all four ranks reproduced the FP32 LayerNorm outputs to 0.00213 query and 0.00207 key relative L2 error, and replayed the same attention output.
