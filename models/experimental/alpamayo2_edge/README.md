# Alpamayo 2 Edge

## Platforms:
    Blackhole (P100)

## Introduction
Functional bring-up of NVIDIA [Alpamayo 2 Edge](https://huggingface.co/nvidia/Alpamayo2-Edge) on one
Blackhole P100. The model takes 22 frames from six cameras, a navigation instruction and the ego
history. It writes a short chain-of-causation (CoT) text and predicts 64 future waypoints (6.4 s).

On the device:

- The SigLIP2 vision tower (27 blocks) and patch-merger projector, composed from tt_dit vision modules.
- The 28-layer Cosmos3 Edge LM: prefill and token-by-token CoT decode with a KV cache.
- The 28-layer action expert, which attends over the LM cache, and the action in/out projections.

On the host: input preparation, token sampling, the Fourier features and the Euler update of the
10-step flow, and the conversion of actions to a trajectory.

## Prerequisites

- Cloned [tt-metal repository](https://github.com/tenstorrent/tt-metal) for source code
- Installed: [TT-Metalium™ / TT-NN™](https://github.com/tenstorrent/tt-metal/blob/main/INSTALLING.md)
- Download the weights (OpenMDW-1.1 license, about 5 GB):

  ```bash
  export HF_HOME=/path/to/hf_data
  python -c 'from huggingface_hub import snapshot_download; snapshot_download("nvidia/Alpamayo2-Edge", revision="b92b6aa326bd3e2235db28f248ad5a30b5890e64")'
  ```

  Every entry point loads this revision (`common/config.py` `MODEL_REVISION`); all numbers in this README were
  measured on it. After the download, set `HF_HUB_OFFLINE=1`. To try another revision, set
  `ALPAMAYO_REVISION=<commit or branch>`.

## Demo

A smoke run needs no images: `--synthetic` runs the tests' input, 22 seeded uniform-noise frames, a straight 10 m/s
history and "Continue straight.". It reads that input from the official capture (`ALPAMAYO_CAPTURE`), which you
generate once (1.7 GB, see [The official capture](#the-official-capture)); the directory name is your choice.

```bash
cd $TT_METAL_HOME
ALPAMAYO_CAPTURE=/path/to/official-capture-20261201 HF_HOME=/path/to/hf_data HF_HUB_OFFLINE=1 \
    python models/experimental/alpamayo2_edge/demo/demo.py --synthetic --seed 0
```

Your own input runs in two steps:

1. **Prepare** the input with the official package, in the Python 3.12 capture environment (install it as in
   [The official capture](#the-official-capture); `$VENV_DIR` is the directory that holds it). It writes the
   prompt, image patches, history tokens and M-RoPE positions to one file.
2. **Run** that file on the device with the demo.

Put 22 RGB frames of one size in a directory, named `cam{id}_{t_ms}.png`, where `t_ms` is the capture time in
milliseconds (only times relative to the latest frame matter). Use images you are allowed to use; none ship with
this package.

| Camera id | Position | Frames |
|---|---|---|
| 0 | front left | 3 |
| 1 | front | 5 |
| 2 | front right | 3 |
| 3 | rear left | 3 |
| 5 | rear right | 3 |
| 6 | front telephoto | 5 |

```bash
cd $TT_METAL_HOME
HF_HOME=/path/to/hf_data HF_HUB_OFFLINE=1 $VENV_DIR/alpamayo-official/bin/python \
    -m models.experimental.alpamayo2_edge.validation.prepare_inputs \
    --frames /path/to/frames --nav "Continue straight." --out inputs.pt
HF_HOME=/path/to/hf_data HF_HUB_OFFLINE=1 python models/experimental/alpamayo2_edge/demo/demo.py \
    --inputs inputs.pt --seed 0
```

`prepare_inputs` writes a straight 10 m/s ego history by default (`--speed`); for a real history, pass it
`--ego-history history.npz` with `xyz` [20, 3] and `rot` [20, 3, 3]. The demo prints the CoT and the 64 xyz
waypoints: meters, in the ego frame at the latest frame, 0.1 s apart. `--runs` sets the number of timed runs
after the untimed warmup run (default 3).

On 22 uniform-noise frames, with `--seed 0` and "Continue straight.", the demo prints the CoT
`<NOMINAL>\n<|traj_future_start|>`. That is the same CoT the official model samples on the same input. The
predicted path runs nearly straight for 62.6 m.

## Performance

The demo's synthetic smoke run (`--synthetic --seed 0`, full depth, P100), after one untimed warmup run: the
whole `infer` (vision, prefill, the 6-token CoT, the 10-step flow and the trajectory) takes 1666 ms on average
over 3 runs (p50 1664 ms, 0.60 FPS).

Not optimized yet. With a long CoT the decode dominates. Full depth, warm, one sample, teacher-forced 128-token
CoT, on an idle host: vision 0.43 s, CoT 7.16 s, flow 0.66 s, 8.3 s in total. Decode runs untraced, at about 55 ms
per step including the logits readback and host sampling.

## Testing

### What you need

| | Where | Set with |
|---|---|---|
| Checkpoint | the Hugging Face cache, see [Prerequisites](#prerequisites) | `HF_HOME` |
| Official capture (the golden outputs, 1.7 GB) | generated once, see [The official capture](#the-official-capture) | `ALPAMAYO_CAPTURE` |

Without the capture, the tests that need it skip.

### Running

Run the block tests together and the end-to-end tests one at a time; each run takes 2 to 5 minutes at full depth.

```sh
export HF_HOME=/path/to/hf_data HF_HUB_OFFLINE=1 ALPAMAYO_CAPTURE=/path/to/official-capture-20261201
pytest models/experimental/alpamayo2_edge/tests --ignore=models/experimental/alpamayo2_edge/tests/e2e
pytest "models/experimental/alpamayo2_edge/tests/e2e/test_e2e.py::test_e2e_teacher_forced"
```

### What is tested

Every block and end-to-end PCC test compares the TT output with the official model's output on the same input
(the KV-cache tests in `pcc/test_text.py` check the cache against host tensors instead, and the two-anchor e2e
test compares TT runs with each other). The gates are a PCC of at least 0.99; the action path also needs a
concordance correlation (CCC) of 0.99, and the trajectory a position error below 0.12 m (see
[Measured accuracy](#measured-accuracy)).

| File | Checks |
|---|---|
| `pcc/test_vision.py` | vision block 0, the projector, the tower at 16:9 and 4:3 |
| `pcc/test_text.py` | LM ReLU² FFN, layer 0, prefill logits and K/V; the KV cache's host load, repeat and size checks |
| `pcc/test_decode.py` | 128-step teacher-forced decode: the logits and the K/V rows it writes |
| `pcc/test_expert.py` | expert attention mask, layer 0, the 28-layer stack |
| `pcc/test_action.py` | action in-proj, the velocity at each of the 10 flow steps, the 10-step flow |
| `e2e/test_e2e.py` | the full pipeline: teacher-forced, free-running, two samples, two samples with anchors in different cache tiles |
| `test_official_ports.py` | host code ported from the official package: CoT sampling, Fourier features, Euler steps, expert positions, the action decoder |
| `test_generate_host.py` | the CoT loop's stop logic, padding after the anchor, argument checks, cache sizing and sampling, with a scripted LM |
| `test_config.py`, `test_inputs.py`, `test_samples.py`, `test_forced_cot.py`, `test_random_checkpoint.py` | config, the inputs file, the frame reader, the forced CoT, the random-weight checkpoint |

The teacher-forced tests force the same 128-token CoT (127 tokens of driving text, then the trajectory anchor) and
the same flow noise through both models, so the outputs differ only by the TT numerics. The input is a synthetic
16:9 sample: 22 uniform-noise frames and a straight 10 m/s history (3256 prompt tokens). The two-anchor test compares
TT with TT instead: row 0 anchors after 40 tokens of driving text and decodes past its anchor while row 1 reaches its
own, and each row must match a one-sample run of its own CoT and noise.

The block tests in `tests/pcc/` also run on seeded random weights of the checkpoint's shapes, which exposes numerics
problems the trained weights can hide; `-k checkpoint` or `-k random` selects one set. Four tests run on the
checkpoint only: the two KV-cache tests and the expert mask, which do not depend on the weights, and the 10-step
flow, which is chaotic on random weights.

### The official capture

The golden outputs come from the official NVlabs model, run once on the CPU in its own Python 3.12 environment
(`requirements-capture.txt`). `validation/capture_official.py` runs it on the test inputs and writes the outputs
with their checksums; the tests and the demo accept only this exact capture, pinned by the SHA256 of its
`manifest.json` (`MANIFEST_SHA256` in `validation/cases.py`). The manifest records the Python, torch and
transformers versions, so a capture made in a different environment can fail the pin; check that the TT tests
pass against it and update the pin on purpose. Generating it takes about 45 minutes on a CPU host:

```sh
uv venv --python 3.12 $VENV_DIR/alpamayo-official
# The torch CPU index lacks some dependencies' current versions, so uv has to look on every index.
uv pip install --python $VENV_DIR/alpamayo-official/bin/python --index-strategy unsafe-best-match \
    -r models/experimental/alpamayo2_edge/requirements-capture.txt \
    --override models/experimental/alpamayo2_edge/requirements-capture-overrides.txt
HF_HOME=/path/to/hf_data HF_HUB_OFFLINE=1 $VENV_DIR/alpamayo-official/bin/python \
    -m models.experimental.alpamayo2_edge.validation.capture_official --out /path/to/official-capture-20261201
```

### Reduced layer count

`ALPAMAYO_NUM_LAYERS=N` builds the vision tower, the LM and the expert with N layers each, for fast iteration. The
capture has golden outputs for N = 1. Results are only claimed at full depth (27/28/28); at reduced depth the tests
that pin a full-depth result skip.

### Measured accuracy

Full depth, PCC against the official model's fp32 outputs.

| Block | Test | PCC |
|---|---|---|
| Vision block 0 | random input, two windows | 99.9984 % |
| Projector | random input | 99.9987 % |
| Vision tower + projector, 16:9 cameras | the 16:9 synthetic sample, 11568 patches | 99.9152 % |
| Vision tower + projector, 4:3 cameras | 11904 patches | 99.8806 % |
| LM ReLU² FFN / layer 0 (S = 3256) | | 99.9989 % / 99.9997 % |
| LM prefill, last-token logits | official vision embeddings | 99.9777 % (argmax equal) |
| LM prefill K/V, layers 0 and 27 | | ≥ 99.9865 % |
| Teacher-forced decode logits, 128 steps | official vision embeddings | min 99.7554 %, mean 99.9490 % |
| Teacher-forced decode K/V, layers 0 and 27, each of the 128 rows | official vision embeddings | ≥ 99.9367 % (anchor row ≥ 99.9936 %) |
| Expert layer 0 / layer-0 update alone | official prefix cache | 99.9997 % / 99.8095 % |
| Expert, 28 layers | official prefix cache | 99.8884 % |
| Action in-proj / velocity at each of the 10 steps | in-proj: seeded features; velocity: official prefix cache | 99.9996 % / ≥ 99.9984 % |
| Actions after 10 Euler steps | official prefix cache | 99.9850 % (xyz error ≤ 4.67 cm) |
| **End to end**, vision embeddings | TT path throughout | 99.9152 % |
| End to end, decode logits, 128 steps (step 0 is the prefill's last logits) | | min 99.7599 %, mean 99.9485 % |
| End to end, actions | | 99.9646 % |
| **End to end, xyz** | | 99.999977 % |
| Two samples (B = 2), xyz per sample | own noise per sample | 99.999976 % / 99.999998 % |
| Two anchors (B = 2), actions per row against its one-sample TT run | TT against TT | 99.9956 % / 99.9535 % |

Forward motion dominates the xyz PCC, so it barely separates trajectories; the position error below is the
meaningful trajectory metric.

**Trajectory position error.** The max Euclidean error over the 64 waypoints, against the official model
with the same CoT and noise, always occurs at the last waypoint:

| Run | Max error |
|---|---|
| End to end, B = 1 | 5.63 cm |
| End to end, B = 2, samples 0 / 1 | 5.77 cm / 1.62 cm |
| Expert + flow only, over the official prefix | 4.67 cm |
| Two anchors, each row against its one-sample TT run, rows 0 / 1 | 3.24 mm / 3.15 mm |

The end-to-end tests against the official model assert a max error below **0.12 m**: about twice the 5.77 cm worst
error in the table, rounded up. The two-anchor test asserts **1 cm**, about three times its 3.24 mm; an expert
mask that lets row 0 attend to its text past the anchor moves that row 8.1 cm.

**Decode quality** on the 128-step teacher-forced run, end to end. KL is KL(softmax(official / 0.6) ‖
softmax(tt / 0.6)), averaged over the steps.

| argmax agreement | decode logits PCC min / mean | KL mean / max (nats) |
|---|---|---|
| 95.3 % (6 of 128 steps differ) | 99.7599 % / 99.9485 % | 3.07e-3 / 3.26e-2 |

Most differing steps are near-ties in the official model. Free-running CoTs can therefore drift from the official
ones; sampling at temperature 0.6 makes the CoT stochastic anyway.

## Project Structure

```
models/experimental/alpamayo2_edge/
├── common/                     # Config, weight loading, the inputs file format, host-side math of the model
├── demo/                       # demo.py
├── tests/                      # Host tests; e2e/, pcc/ and some host tests replay the official capture
├── tt/                         # TTNN implementation; model_config.py holds the weight dtypes and fidelities
├── validation/                 # Official-model scripts (capture, input preparation) and the shared test inputs
├── requirements-capture.txt    # The Python 3.12 environment for validation/
└── requirements-capture-overrides.txt  # Its torch version, over the official package's pin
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
- Entry point for the model is `Alpamayo2EdgeTT` in `models/experimental/alpamayo2_edge/tt/model.py`;
  `Alpamayo2EdgeTT.from_pretrained` loads the checkpoint and `infer` runs one prompt.
- Batch size: 1 per prompt; `infer(num_samples=N)` samples N trajectories of one prompt.
- Input: 22 frames from six cameras, a navigation instruction and 20 ego poses 0.1 s apart.
- Output: a chain-of-causation text and 64 xyz waypoints 0.1 s apart (6.4 s), in the ego frame at the latest frame.

The model's configuration, as `common/config.py` reads it from the checkpoint's `config.json` at the pinned
revision; the 2 action channels and 10 Euler steps are `common/config.py` defaults, and the 16x16 position grid
comes from the position table's shape:

| Part | Configuration |
|---|---|
| Vision tower (SigLIP2) | 27 layers, hidden 1152, 16 heads, MLP 4304 (`gelu_pytorch_tanh`), patch 16, 2x2 patch merge, 16x16 position grid, LayerNorm eps 1e-6 |
| Projector (patch merger) | 4 merged patches (4608) → 11520 → 2048 |
| Language model (Cosmos3 Edge) | 28 layers, hidden 2048, 16 query / 8 KV heads of 128, ReLU² MLP 9216, vocabulary 135168, RMSNorm eps 1e-5, M-RoPE θ 1e8 with sections (24, 20, 20) |
| Action expert | 28 layers, hidden 512, 16 query / 8 KV heads of 128, MLP 3840, non-causal over the LM cache, same RoPE as the LM |
| Action | 64 waypoints 0.1 s apart, 2 action channels (acceleration, curvature), 10 Euler flow steps, in-proj with 20 Fourier features per channel (max frequency 100) and a 512-wide trunk, no classifier-free guidance |

### Known limits

- **Batch:** B = 1 is tested end to end, plus a two-sample smoke test (cache repeat, two-row decode,
  two-row expert). The decode takes at most 32 rows (`nlp_create_qkv_heads_decode`), and below 8 or a multiple of
  8 (the core layout of tt_dit's decode attention). One prompt per call.
- **Host round trips:** one logits readback per decode step, and two transfers per flow step for the
  Fourier features and the velocity.
- **Decode is untraced.** No performance work has been done yet.
- **Validation inputs are synthetic only:** uniform-noise frames and a straight history. Driving quality (minADE)
  is not measured.
- **Weights:** bf16 in the vision tower, the projector, the expert and the action projections; bf8 in the LM
  (the tt_dit encoder default). `tt/model_config.py` holds the choices the port can change.
