# Task 1446: HyperFlow Flash, the authors' settings beside what we run (read 12-07, before any render)

Sources read (as data, nothing executed from them on blx04):
- Model card: https://huggingface.co/VideoRebirthAI/hyperflow-h3-flash (repo commit 6834923e1a9c, last change 2026-11-14;
  README.md sha256 a8431c5c9c31...6766, copy in /home/smarton/fasth3/data/t1446/card/).
- Authors' code: https://github.com/Video-Rebirth/hyperflow-h3-flash at dc67ea77de77 (package `hyperflow_h3_flash` 1.0.0):
  the official Diffusers MiniMax-H3 modular pipeline with two blocks swapped (`FlashSetTimestepsStep`,
  `FlashLoopDenoiser`) and the transformer class `HyperFlowH3FlashTransformer3DModel`.
  The 8-step repository Video-Rebirth/hyperflow (1dd2f342aba5) holds no Flash code.
- The author's tt-metal branch pshah/hyperflow-flash at 4bf18ea1f153
  (`models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3_flash.py`): what the device twin of arm A runs.

## Files (sha256)

| file | sha256 |
| --- | --- |
| HF fl2va_bf16/config.json | c2bf235def9d93533087ed8decebe6664bcb26fc98c5a944fd0e5338cb67f968 |
| HF fl2va_bf16 shard 1 of 6 | 2ecbdc09128a86d2764478e1aeea4551bb97b418370cfdc58fd61273d814ba9b |
| shard 2 | 5eab76f555488d4cd0a61f32a3bcfce34c7a777a739a641e97ca52e02f190350 |
| shard 3 | 1f7e46fbefdd9fbc6fcbdb54f36c9776d4642220107ffb3c6e3cd387fb0e163e |
| shard 4 | f3084fd43a292377243e0bf14e606af7ec243935083f98c7cfb8a46bdf3f8495 |
| shard 5 | e94b4b44531fff80440eb728dd5e800961cbea2a82d389b6dc688ac82261658c |
| shard 6 | ead01b7b1c4785caa7cd1bd10d329afa8bab0c6ca0ee3dd8f55d47f7c6f5e7e8 |
| shard index json | 43e7e17c9c303087297b8bcaf027fa66ca86da94ec91c9ecaa038600a76d8ef4 |
| HF fl2va_bf16/hyperflow_h3_flash_transformer.py | e03d07005cacd8d662625678aeadd85746ed301b5354ca92b40d0d7aa9e7d8d8 |
| HF fl2va_bf16/hyperflow_h3_flash_int8.py (not on blx04, not run) | ad4ca921ebdc71d54780e8f36e6a4a0ddbf29e415b037a828141ea955e1cc049 |
| package transformer.py | 0c9e6c34c4cf5170a03c41bbff61923fb82bd1fb4ab85cd48f4032d196685449 |
| package blocks.py | 9baef991e7e162c970a8f47b2e1e28d8a273db19b37d9ac70587a8822051112c |
| package schedule.py | 6dc16c0dae327643c96c97470de9a694a9b3d92b7058f65919ca28dc246dceca |
| package pipeline.py | 36063711e0017a98b6019ef497e2413209251fb864fdc7006fbb4e1d95532c81 |
| package int8.py | ad4ca921ebdc71d54780e8f36e6a4a0ddbf29e415b037a828141ea955e1cc049 |
| our driver tt-project/t1446/ref1446.py | d7de1484fcd12961358f68de8113e3d0dfa21259aefb8f606718d761dac8dc97 |

The first nine equal blx04's copy from task 1444 (/home/smarton/fasth3/data/flash/fl2va_bf16). The MiniMax-H3 parts
(VAE, audio VAE, schedulers, tokenizer, processor; 21 files) are checked against `bean/SHA256SUMS.h3-parts`.
The HF transformer file equals the package's transformer.py except for one import name.

## Settings

| setting | card and authors' package | author's tt-metal branch (device twin A) | this CPU reference |
| --- | --- | --- | --- |
| forwards | 6 by default (4 and 8 offered) | 6 by default (4 and 8 offered) | 6 |
| sigma grid, 6 | 1.0, 0.825217, 0.471725, 0.147401, 0.049626, 0.015517, 0.0 | the same seven numbers | the package's own |
| grids, 4 and 8 | 4: 1.0, 0.681872, 0.205019, 0.036496, 0.0; 8: 1.0, 0.931506, 0.839236, 0.703462, 0.5, 0.296538, 0.160764, 0.068494, 0.0 | the same | not rendered |
| shift | video 12.0, audio 3.0, s*shift/(1+(shift-1)*s) | 12.0 and 3.0 | the package's own |
| sampler | Euler step of the official scheduler; endpoint r = 1 - next sigma | the same | the package's own |
| guidance | none (one forward a step) | none | none |
| time conditioning | emb(t) + 0.25 * (emb(r) - emb(t)) | the same, computed on the host | the package's own |
| start-picture rows | held at level 0.999, r = t | 0.999 | the package's own |
| transformer | 47 live blocks of 50 (6, 21, 22 dropped), 102 low-rank linears | the same weights, low-rank pairs folded into dense, dropped blocks removed | the package's class as shipped |
| weights | INT8 convrot (`fl2va_int8_convrot`), run in bf16 on a GPU; "For generation, use INT8 or GGUF" | fl2va_bf16 | fl2va_bf16, in float32 |
| size, length | 1344x768; 124 to 362 frames (5.2 to 15 s) at 24 fps | any | 1344x768, 107 frames (4 s) |
| attention | "auto" on GPU | ours on the device | dense, torch's own, in query-row chunks (same values) |
| text encoder | Qwen3-VL-32B-Instruct, bf16 or FP8, cut to the layer used | ours | the float32 text state of task 1420 for the same prompt |
| VAE | MiniMax-H3 video and audio VAE | ours on the device | the official ones, float32 |

## Differences, each with its reason

1. Weights: the authors generate with INT8 and say the BF16 folders "hold the transformers before INT8 quantization"
   and are for re-quantizing. The device runs fl2va_bf16, so the reference runs the same folder, in float32 (CPU has no
   fast bf16). How the authors' INT8 output differs from this is not measured here.
2. Length: 107 frames is below the authors' 124-frame floor; the package lifts a short request to 124 unless told not
   to. The user's order sets 4 s (message id 3556), so the floor is lifted (`--lift-min-duration`). How Flash behaves
   below its stated range is not known from the authors.
3. Attention: dense scaled-dot-product in float32 in 32 chunks of query rows, to fit memory; values are the same as one call.
4. Text: the float32 text state from task 1420 (same prompt, same encoder weights), not the bf16 encoder run again.
5. The tt-metal branch changes the form of the weights (folded low-rank pairs, removed blocks, host time embedding),
   not their values; that is what the pair of device clip A against this reference tests.
6. Weights reach each box by a fetch of the public files on the box with no token (`HF_HUB_DISABLE_IMPLICIT_TOKEN=1`,
   an empty environment), each file checked against the sha256 lists above before anything reads it. Not an ssh copy
   from blx04 as the spec says: that link carried about 0.5 MB/s, 27 GB would have taken about 15 h. Small files
   (code, noise, prompt, picture) go from blx04 by rsync with a sha256 manifest.
7. Loader options left at the authors' defaults (rank padded to multiples of 8, feed-forward in token slices): same values.

## Start noise

`draw_request_latents` is byte for byte the same on the author's branch, ltx-rt 74d30a3909cd and the ltx-rt tip
(source sha256 fd40c5ec396d...ff76), so the noise of task 1420 for 107 frames, 1344x768, one start picture is the
noise the device twin's code draws. sha256 of the three tensors together:

| seed | video | audio | condition | combined |
| --- | --- | --- | --- | --- |
| 42 | 3ebc9959f0f2...767f | bb0049736757...84c0 | a447b82385f2...5ea1 | a8c833f07df9...1a07 |
| 43 | b6bf2bf027f9...c05c | 95aa470226dc...4e4e | ed08307d6325...e53f | b700229e9f95...2c81 |
| 44 | 5c0f495aef45...6cb5 | 52374fc7a302...b49f | b636a49d4d2b...44e5 | 09bc2db75738...23ba |

Full values: /home/smarton/fasth3/data/t1420/noise-s<seed>/noise.json. The render's log says "equal" for condition,
video and audio against the authors' own draw (seeds 44 and 42 so far). To compare with task 1445's record of its
twins when that exists; if they differ, the reference is rendered again from the twins' noise.
