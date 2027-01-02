# Alpamayo 2 Edge

## Platforms:
    Blackhole (P100)

## Introduction
[Alpamayo 2 Edge](https://huggingface.co/nvidia/Alpamayo2-Edge) on one Blackhole P100. From 22 frames of six cameras, a navigation instruction and the ego history, the model writes a short chain-of-causation (CoT) text and predicts 64 waypoints over 6.4 s.

The whole forward runs on the device as three traces:

| Trace | Runs |
|---|---|
| Prefill | SigLIP2 vision tower and projector, the 28-layer Cosmos3 Edge LM over the prompt, the first CoT token; with a CoT draft, the draft's tokens and their check |
| Decode step | one CoT token through the LM, the next token sampled on the device |
| Flow | the 28-layer action expert over the LM cache, 5 Euler steps (the checkpoint's config runs 10) |

The host prepares the inputs with the official package, reads each sampled token back to stop at the end of the CoT, and converts the actions to a trajectory.

A stream of prompts runs faster with two options of `run`. `frame_keys` keeps the image tokens of the frames already seen on the device, so the prefill encodes only the new frames. `cot_draft`, such as the previous prompt's CoT, is decoded in the prefill and checked against the tokens the decode steps would draw: the tokens it gets right need no decode step, and the CoT stays the one drawn without a draft.

## Prerequisites

- [TT-Metalium / TT-NN](https://github.com/tenstorrent/tt-metal/blob/main/INSTALLING.md) installed from this repository.
- The weights (OpenMDW-1.1 license, about 5 GB), at the revision every entry point loads:

  ```bash
  export HF_HOME=/path/to/hf_data
  python -c 'from huggingface_hub import snapshot_download; snapshot_download("nvidia/Alpamayo2-Edge", revision="b92b6aa326bd3e2235db28f248ad5a30b5890e64")'
  export HF_HUB_OFFLINE=1
  ```

  `ALPAMAYO_REVISION=<commit or branch>` loads another revision; the numbers below are for this one.
- For the tests and `--synthetic`: the [official capture](#the-official-capture), set with `ALPAMAYO_CAPTURE`.

## Demo

The synthetic sample needs no images: 22 uniform-noise frames, a straight 10 m/s history and "Continue straight.", read from the official capture.

```bash
python models/experimental/alpamayo2_edge/demo/demo.py --synthetic --seed 0
```

It prints the CoT `<NOMINAL>` followed by the trajectory anchor, and a nearly straight path of 62.6 m.

For your own input: 22 RGB frames of one size named `cam{id}_{t_ms}.png`, 5 each from cameras 1 and 6 (front, telephoto) and 3 each from cameras 0, 2, 3 and 5. Prepare them in the capture environment, then run the demo:

```bash
$VENV_DIR/alpamayo-official/bin/python -m models.experimental.alpamayo2_edge.validation.prepare_inputs \
    --frames /path/to/frames --nav "Continue straight." --out inputs.pt
python models/experimental/alpamayo2_edge/demo/demo.py --inputs inputs.pt --seed 0
```

`prepare_inputs` assumes a straight 10 m/s history; `--ego-history history.npz` (`xyz` [20, 3], `rot` [20, 3, 3]) gives a real one. Waypoints are in meters, in the ego frame, 0.1 s apart.

The demo times a 10 Hz stream with frame keys: past the first tick each tick encodes 6 new frames, one per camera, and reuses the rest from the frame store. It reports `--runs` ticks (default 3) after three warmup ticks.

## Performance

One tick of a stream on the synthetic sample, P100, from Tracy: each stage's span from its first kernel to its last. With `frame_keys` the vision tower encodes only the tick's new frames, one per camera; the previous tick's CoT is the `cot_draft`.

| Vision | LM prefill, with the draft | Flow | Forward, draft kept |
|---|---|---|---|
| 17 ms | 42 ms | 24 ms | **83 ms** |

The forward's 83 ms span includes the gaps between kernels; its kernels alone run 80.3 ms of device time.

When the draft is wrong, the prefill still yields the CoT up to and including its first wrong token, drawn anew; each later CoT token takes one decode step, 5.4 ms of wall time when the steps replay back to back from their trace.

## Testing

```bash
export ALPAMAYO_CAPTURE=/path/to/official-capture
pytest models/experimental/alpamayo2_edge/tests
```

Without the capture, the tests that need it skip. `ALPAMAYO_NUM_LAYERS=N` builds every stack with N layers for fast iteration; the capture has goldens for N = 1.

| File | Checks against the official model |
|---|---|
| `pcc/test_vision.py` | vision block, projector, the tower at 16:9 and 4:3 |
| `pcc/test_text.py` | prefill and 128-step decode: logits and K/V rows |
| `pcc/test_token_sampler.py` | device sampling: only tokens the official sampler keeps, seeds, settings, the CoT cap |
| `pcc/test_expert.py` | expert mask and positions, action in-proj, velocity at each flow step, the 10-step flow |
| `e2e/test_e2e.py` | the whole model with a forced 128-token CoT; a free-running smoke run |
| `e2e/test_frame_store.py` | a stream with frame keys against the same prompts encoded whole |
| `e2e/test_cot_draft.py` | whole, wrong and empty CoT drafts against the same prompt without a draft, sampled and greedy |
| `perf/test_e2e_perf.py` | wall time of single prompts and of a stream, with and without a draft |

The teacher-forced tests force the same CoT and flow noise through both models, so the outputs differ only by the TT numerics. The block tests also run on seeded random weights (`-k random`).

### The official capture

The golden outputs come from the official model, run once on the CPU in its own Python 3.12 environment:

```bash
# 1. The environment. uv has to search every index: the torch CPU index lacks some current versions.
uv venv --python 3.12 $VENV_DIR/alpamayo-official
uv pip install --python $VENV_DIR/alpamayo-official/bin/python --index-strategy unsafe-best-match \
    -r models/experimental/alpamayo2_edge/requirements-capture.txt \
    --override models/experimental/alpamayo2_edge/requirements-capture-overrides.txt

# 2. The capture (1.7 GB).
$VENV_DIR/alpamayo-official/bin/python -m models.experimental.alpamayo2_edge.validation.capture_official \
    --out /path/to/official-capture
```

The tests accept only the capture whose `manifest.json` matches `MANIFEST_SHA256` in `validation/cases.py`. The manifest records the Python, torch and transformers versions, so another environment can produce a different capture; if the TT tests pass against it, update the pin.

### Measured accuracy

Full depth, checkpoint weights, default low precision, PCC against the official model:

| Output | PCC |
|---|---|
| Vision tower + projector, 16:9 / 4:3 | 98.19 % / 97.56 % |
| LM prefill logits | 98.76 % |
| Decode logits, 128 forced steps with TT image tokens, min / mean | 93.06 % / 97.83 % |
| Decode argmax agreement, official / TT image tokens | 82.0 % / 78.1 % |
| Action expert, 10-step flow over the official cache | 99.57 % |
| End-to-end actions | 99.24 % |
| End-to-end trajectory, max error at 6.4 s | 38 cm |

The expert row isolates the expert: it attends over the official model's cache. The end-to-end rows run the whole TT model with the official CoT forced.

## Project Structure

```
models/experimental/alpamayo2_edge/
├── common/          # config, weight loading, the inputs file, host-side parts of the model
├── demo/            # demo.py
├── tests/           # pcc/, e2e/, perf/ and host tests
├── tt/              # TTNN implementation; model.py is the entry point
├── validation/      # official-model scripts: capture, input preparation, the test inputs
└── requirements-capture*.txt  # the Python 3.12 environment for validation/
```

## Model Structure

The official model at full depth, as `print(model)` shows it, with the repeated layers folded.

```
Alpamayo2Edge(
  (vlm): Cosmos3EdgeForConditionalGeneration(
    (model): Cosmos3EdgeModel(
      (visual): Cosmos3EdgeVisionModel(
        (embeddings): Cosmos3EdgeVisionEmbeddings(
          (patch_embedding): Linear(in_features=768, out_features=1152, bias=True)
          (position_embedding): Embedding(256, 1152)
        )
        (encoder): Cosmos3EdgeEncoder(
          (layers): ModuleList(
            (0-26): 27 x Cosmos3EdgeVisionEncoderLayer(
              (layer_norm1): LayerNorm((1152,), eps=1e-06, elementwise_affine=True)
              (self_attn): Cosmos3EdgeVisionAttention(
                (k_proj): Linear(in_features=1152, out_features=1152, bias=True)
                (v_proj): Linear(in_features=1152, out_features=1152, bias=True)
                (q_proj): Linear(in_features=1152, out_features=1152, bias=True)
                (out_proj): Linear(in_features=1152, out_features=1152, bias=True)
              )
              (layer_norm2): LayerNorm((1152,), eps=1e-06, elementwise_affine=True)
              (mlp): Cosmos3EdgeMLP(
                (activation_fn): GELUTanh()
                (fc1): Linear(in_features=1152, out_features=4304, bias=True)
                (fc2): Linear(in_features=4304, out_features=1152, bias=True)
              )
            )
          )
        )
        (post_layernorm): LayerNorm((1152,), eps=1e-06, elementwise_affine=True)
      )
      (projector): Cosmos3EdgePatchMerger(
        (norm): LayerNorm((1152,), eps=1e-06, elementwise_affine=True)
        (linear_fc1): Linear(in_features=4608, out_features=11520, bias=True)
        (act_fn): GELU(approximate='none')
        (linear_fc2): Linear(in_features=11520, out_features=2048, bias=True)
      )
      (language_model): Cosmos3EdgeTextModel(
        (embed_tokens): Embedding(135168, 2048, padding_idx=0)
        (layers): ModuleList(
          (0-27): 28 x Cosmos3EdgeTextDecoderLayer(
            (self_attn): Cosmos3EdgeTextAttention(
              (q_proj): Linear(in_features=2048, out_features=2048, bias=False)
              (k_proj): Linear(in_features=2048, out_features=1024, bias=False)
              (v_proj): Linear(in_features=2048, out_features=1024, bias=False)
              (o_proj): Linear(in_features=2048, out_features=2048, bias=False)
            )
            (mlp): Cosmos3EdgeTextMLP(
              (activation_fn): ReLUSquaredActivation()
              (fc1): Linear(in_features=2048, out_features=9216, bias=False)
              (fc2): Linear(in_features=9216, out_features=2048, bias=False)
            )
            (input_layernorm): Cosmos3EdgeTextRMSNorm((2048,), eps=1e-05)
            (post_attention_layernorm): Cosmos3EdgeTextRMSNorm((2048,), eps=1e-05)
          )
        )
        (norm): Cosmos3EdgeTextRMSNorm((2048,), eps=1e-05)
        (rotary_emb): Cosmos3EdgeTextRotaryEmbedding()
      )
    )
    (lm_head): Linear(in_features=2048, out_features=135168, bias=False)
  )
  (expert): ExpertModel(
    (expert): Cosmos3EdgeTextModel(
      (layers): ModuleList(
        (0-27): 28 x Cosmos3EdgeTextDecoderLayer(
          (self_attn): Cosmos3EdgeTextAttention(
            (q_proj): Linear(in_features=512, out_features=2048, bias=False)
            (k_proj): Linear(in_features=512, out_features=1024, bias=False)
            (v_proj): Linear(in_features=512, out_features=1024, bias=False)
            (o_proj): Linear(in_features=2048, out_features=512, bias=False)
          )
          (mlp): Cosmos3EdgeTextMLP(
            (activation_fn): ReLUSquaredActivation()
            (fc1): Linear(in_features=512, out_features=3840, bias=False)
            (fc2): Linear(in_features=3840, out_features=512, bias=False)
          )
          (input_layernorm): Cosmos3EdgeTextRMSNorm((512,), eps=1e-05)
          (post_attention_layernorm): Cosmos3EdgeTextRMSNorm((512,), eps=1e-05)
        )
      )
      (norm): Cosmos3EdgeTextRMSNorm((512,), eps=1e-05)
      (rotary_emb): Cosmos3EdgeTextRotaryEmbedding()
    )
    (action_space): UnicycleAccelCurvatureCourseActionSpace()
    (diffusion): FlowMatching()
    (action_in_proj): PerWaypointActionInProjV2(
      (sinus): ModuleList(
        (0-1): 2 x FourierEncoderV2()
      )
      (timestep_fourier_encoder): FourierEncoderV2()
      (encoder): MLPEncoder(
        (trunk): Sequential(
          (0): Linear(in_features=60, out_features=512, bias=True)
          (1): SiLU()
          (2): RMSNorm()
          (3): Linear(in_features=512, out_features=512, bias=True)
          (4): SiLU()
          (5): RMSNorm()
          (6): Linear(in_features=512, out_features=512, bias=True)
        )
      )
      (norm): LayerNorm((512,), eps=1e-05, elementwise_affine=True)
    )
    (action_out_proj): Linear(in_features=512, out_features=2, bias=True)
  )
)
```

## Details

- Entry point: `Alpamayo2EdgeTT.from_pretrained(device)` in `tt/model.py`; `run(inputs, seed=..., frame_keys=..., cot_draft=...)` runs one prompt and `infer(inputs, ...)` returns only its prediction. Use it as a context manager, so its traces are freed.
- Batch 1, one trajectory per prompt.
- Precision: `LOW_PRECISION` by default (`tt/model_config.py`):

  | | Weights | Matmuls |
  |---|---|---|
  | Vision tower, prefill | bf8 | LoFi, bf16 accumulation |
  | Decode step, vocabulary head | bf4 | LoFi, fp32 accumulation (the vocabulary head HiFi2) |
  | Action expert | bf4 (action projections bf8) | LoFi, bf16 accumulation (action projections HiFi2, fp32) |

  The KV cache and the vision activations are bf8, other activations bf16, the flow's actions fp32. `ALPAMAYO_PRECISION` takes a preset (`low`, `full`) and then knobs: `vision_act`, `kv` (bf16, bf8); `decode_w`, `lm_head_w`, `expert_w` (bf8, bf4); `vision_fid`, `prefill_fid`, `decode_fid`, `expert_fid` (hifi2, lofi); `vision_acc`, `prefill_acc`, `decode_acc`, `expert_acc` (fp32, bf16). For example `ALPAMAYO_PRECISION=full,decode_w=bf4`.

### Known limits

- A sampled CoT is capped at 8 tokens (`COT_CAP`); at the cap the device draws the trajectory anchor. The official model allows 256.
- The device samples from the 32 most likely tokens with its own generator: a seed repeats its CoT on the device, but not the official model's CoT.
- A prompt with other frame sizes captures every trace again. Vision attention is tuned for the 16:9 sample's frames; other sizes use default configs.
- Validated on synthetic inputs only: noise frames and a straight history.
