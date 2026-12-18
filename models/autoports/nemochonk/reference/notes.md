# NemoChonk Nano CPU reference log

The reference uses the snapshot named in the run spec. No Transformers model implementation or config.json ships with it. I implemented the fp32 equations in PyTorch based on params.json, the consolidated safetensors and [Mistral's model source at 16916ca8](https://github.com/mistral/Mistral5-NemoChonk-Preview/tree/16916ca8d880553d3fa46e40715654c1b6d2f2c3/vllm/models/mistral/mistral_large5/nvidia). The fp32 baseline upcasts BF16 directly, unpacks the already quantized MXFP4 routed expert weights and avoids deployment-time requantization of activations, weights, indexer or KV cache. The scope is text inference with no speculative draft head.

|Attempt on Dec 18 UTC|Estimate (agent h)|Actual (agent h)|Result|
|---|---:|---:|---|
|01:12:20 inspect checkpoint, reconcile equations|0.15|0.04|72 sublayers with three residual streams. GDP uses 3 updates after each decay. Shortcut MoE reads the block input. DSA selects up to 2048 causal tokens.|
|01:14:50 implement CPU reference, validate and generate short data|0.6|pending|Using 8 CPU threads.|

Short generation finished at 01:17:41 in 20.18 s (0.0056 h CPU wall, implementation plus generation 0.05 agent h). Native helpers vs direct PyTorch were bit-identical on E2M1 unpacking and within 1.2e-7 max absolute difference on a 100-token GDP state. The short logits predict 65.90% of the 481 available non-tool observed next tokens, NLL 2.016 nats per token. This is a smoke test against a fixed text, not a TT accuracy measurement.

Estimated 32768 + 512-token fp32 generation is 0.3 h CPU wall (roughly 400 TFLOP projection work at 0.6 TFLOP/s, plus irregular indexing and recurrence). Trace capture is disabled to avoid writing ~240 GiB. Started 01:17:55 UTC.
