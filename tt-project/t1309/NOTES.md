# t1309: is commit 07d96d4d2f21 the whole cause of the refused 647,534,592 B buffer?

Read from git and code only (2026-12-04, about 13:35 PST). No device job, no edit under models/, no push.

## Verdict: W (whole cause, by the code)

The refused buffer is the padded input of a first-level conv of the 17-frame video encoder in float32:
128 ch x 19 x 258 x 258 x 4 B = 647,534,592 B (80,941,824 B a bank, 8 banks).
On a tree without the commit both encoders are bfloat16, the same buffer is 323,767,296 B
(40,470,912 B a bank), and no encoder buffer of 647,534,592 B exists.

The f202 record (same failure on 9cf21b09f31b, "80.9 MB per bank") does not fit the code of that tree.
Asked sulphur for the exact byte count of the refused buffer in its logs (note below). Three ways the record
could still hold, each settled by that byte count:
- the refused size there is another buffer (in bfloat16 the first conv's padded input is 80,941,824 B in
  total, the same digits as the float32 per-bank share; the 128-channel one is 323,767,296 B);
- the tree on f202 was not plain 9cf21b09f31b, or the VAE was built by code that passes no dtype
  (class default float32, vae_minimax_h3.py:303);
- the refused buffer is outside the encoder.

## Ancestry (`git merge-base --is-ancestor 07d96d4d2f21 <tree>`)

| tree | has the commit |
| --- | --- |
| 9cf21b09f31b | no (rc 1) |
| 3159993419c8 | no (rc 1) |
| 68ead95632ea | yes (rc 0) |
| f08d45a1ebf1 (origin/ltx-rt tip) | yes (rc 0) |

07d96d4d2f21 changes one line of `models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3.py`:
`dtype=ttnn.bfloat16,` becomes
`dtype=ttnn.bfloat16 if os.environ.get("H3_VAE_ENCODER_BF16") == "1" else ttnn.float32,`.

## Dtype of each encoder per tree

Paths: P = models/tt_dit/pipelines/minimax_h3/pipeline_minimax_h3.py,
V = models/tt_dit/models/vae/minimax_h3/vae_minimax_h3.py, E = .../encoder_minimax_h3.py,
C = .../conv_minimax_h3.py.

| tree | picture encoder | 17-frame video encoder | set by |
| --- | --- | --- | --- |
| 9cf21b09f31b | bfloat16 | bfloat16 | P:1165 `dtype=ttnn.bfloat16,` |
| 3159993419c8 | bfloat16 | bfloat16 | P:1218 `dtype=ttnn.bfloat16,` |
| 68ead95632ea | float32 (bfloat16 with H3_VAE_ENCODER_BF16=1) | same | P:1237 |
| f08d45a1ebf1 | float32 (bfloat16 with H3_VAE_ENCODER_BF16=1) | same | P:1237 |

- Both encoders take the VAE's one dtype: `_make_encoder` passes `dtype=self.dtype` (V:411 without the
  commit, V:413 with it); the two are built at V:382-385 / V:384-387. No tree has a per-encoder dtype.
- The pipeline is the only non-test builder of `MiniMaxH3Vae` (git grep at 9cf21b09f31b); no other switch or
  assignment changes the dtype there. The class default is float32 (V:303 / V:305).
- Input cast in `_run_encoder_units`: the uint8 upload is cast to the VAE's dtype
  (`ttnn.typecast(x_device, self.dtype)`, V:696 / V:694), then channel-padded from 3 to 32.
- One (clip, tile) unit per device: `wave_size = mesh_device.get_num_devices()` (V:642 / V:640),
  `ShardTensorToMesh(dim=0)` (V:693 / V:691); the norm asserts B == 1. No batch of 2 on a device.
- Cache folder name (`_encoder_subfolder`, V:439-444 / V:441-446): the dtype is named only when it is not
  float32. The prefix `vae_encoder_t17_h256_w256_taps3` says nothing about dtype; the full name does:
  `..._taps3_pxnorm` is float32, `..._taps3_pxnorm_bfloat16` is bfloat16.
- V, E and C are byte-identical between 9cf21b09f31b and 3159993419c8. C is identical on all four trees.
  The conv3d op differs between 9cf21b09f31b and the tip by include paths only.

## Sizes: 17-frame encoder, one 17x256x256 tile, one unit per device (computed, not measured)

Conv path (C:334-361): reflect pad of H then W (two `ttnn.concat` copies), then the causal pad of 2 frames
(`ttnn.concat` of a cached zeros block and the padded tensor), then `ttnn.experimental.conv3d` with no padding
of its own. The op allocates only its output on DRAM (conv3d_device_operation.cpp:491); its vol2col lives in
L1 circular buffers, not in a DRAM buffer. The norm runs in the activation dtype on same-size tensors.

| buffer | T,H,W,C | bfloat16 B (trees without the commit) | float32 B (trees with it, default) |
| --- | --- | --- | --- |
| upload, uint8 | 17,256,256,3 | 3,342,336 | 3,342,336 |
| cast to dtype | 17,256,256,3 | 6,684,672 | 13,369,344 |
| channel pad to 32 | 17,256,256,32 | 71,303,168 | 142,606,336 |
| conv_in pad H | 17,258,256,32 | 71,860,224 | 143,720,448 |
| conv_in pad H+W | 17,258,258,32 | 72,421,632 | 144,843,264 |
| conv_in padded input | 19,258,258,32 | 80,941,824 | 161,883,648 |
| conv_in output; each first-level norm tensor and conv output | 17,256,256,128 | 285,212,672 | 570,425,344 |
| first-level conv pad H (4 convs) | 17,258,256,128 | 287,440,896 | 574,881,792 |
| first-level conv pad H+W (4 convs) | 17,258,258,128 | 289,686,528 | 579,373,056 |
| first-level zeros block (cached) | 2,258,258,128 | 34,080,768 | 68,161,536 |
| **first-level conv padded input (4 convs: conv1, conv2 of 2 resnets)** | 19,258,258,128 | 323,767,296 | **647,534,592** |
| first downsample pad H+W | 17,257,257,128 | 287,445,248 | 574,890,496 |
| first downsample padded input | 19,257,257,128 | 321,262,336 | 642,524,672 |
| first downsample output | 17,128,128,128 | 71,303,168 | 142,606,336 |
| second-level conv padded input, 128 ch | 19,130,130,128 | 82,201,600 | 164,403,200 |
| second-level conv padded input, 256 ch | 19,130,130,256 | 164,403,200 | 328,806,400 |
| second downsample padded input | 19,129,129,256 | 161,883,648 | 323,767,296 |

- float32: four buffers of 647,534,592 B per unit, all the same kind (the causal-pad concat output that feeds
  conv1 and conv2 of the two first-level resnets).
- bfloat16: none. The largest is 323,767,296 B. A 256-channel tensor at 19x258x258 (which would be
  647,534,592 B in bfloat16) does not exist: 256 channels start after the first downsample, at 128x128.

## Beside the verdict

- Encoder weights that stay loaded (computed from channel counts, not measured): 17-frame encoder
  180,414,000 conv parameters = 360,828,000 B in bfloat16, 721,656,000 B in float32; picture encoder
  60,606,000 = 121,212,000 B against 242,424,000 B. The commit adds 482,040,000 B a device = 60.3 MB a bank
  (45.1 MB of it the 17-frame encoder).
- Sulphur's fix (b) (only the 17-frame encoder in bfloat16) alone removes the refused request on the tip: yes
  by the sizes. The request becomes 323,767,296 B = 40.5 MB a bank, under the 79.6 MB largest free block that
  task #1308 (tt-project/t1308/NOTES.md) read at the first failure, and the live activations halve too. It
  does not cover the later 880,803,840 B request at denoise set-up (task #1308's fix (c)).

## Note to sulphur

`ttp note --reply ef60d327d9e3daa5`: filed as **6efb92539ab1d8bf** (1194 characters stored, sha256
255d6b251471). Status at 13:36 PST 12-04: delivered (sulphur's daemon read it from this machine's inbox).
Check: `tt-project/harness/bin/ttp note --status 6efb92539ab1d8bf`. No answer yet at hand-off.

## Not checked

- Sulphur's logs of jobs 11777, 11827, 11828 and 40885, and what tree and environment f202 ran (asked by note).
- Nothing was run on a device: all sizes are computed from shapes in the code.
- Which tensors are live at the moment of the refused request (the sum in a bank), and the denoise set-up
  failure: #1308's read, not repeated here.
- Encoder levels after the second downsample (all smaller) are not tabled.
