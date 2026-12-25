# CPU reference

The reference and block graph interface derive from the Flash bring-up prototype at `74cccfd2f14`. Device storage follows the K3.1 single-owner slabs. The CPU reference keeps independent, unpadded tensors.

* Checkpoint loading validates the native 92-sublayer pattern and maps it to 52 decoder blocks. Dense expert materialization is opt-in. MXFP4 weights are unpacked on demand and router bias retains FP32.
* Each graph boundary stores token-major residual streams as [tokens × 3, 5632]. The shortcut MoE reads the block input. The shared expert reads the post-attention FFN norm. The per-component probes are internal to one MoE.
* DSA stores keys and values [length, 256] and index keys [length, 128]. GDP stores the three oldest-first convolution rows [28160, 3] and a [40, 64, 128] carry in value-major order. The device scan transposes this carry.
* The golden recorder verifies every component against an isolated replay seeded with the same pre-state. A comparison checks record hashes and compares terminal layer outputs, cache contents and last-token logits. These checks establish internal consistency.
* The optional storage diagnostic models power-of-two scaled E4M3FN groups of 128, using the cache conventions in Mistral's vLLM fork at `16916ca8d880`. It leaves the GEMM arithmetic unchanged. Independent native FP8 parity is still required. The optional Transformers adapter requires trusted local modeling files absent from the consolidated snapshot.
