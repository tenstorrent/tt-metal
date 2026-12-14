# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""The FLUX.2 32-channel KL autoencoder on the FLUX 3 Klein mesh: Flux2VaeDecoder splits the image's rows over one
mesh axis and its columns over the other, and so does the reference encoder. Neither splits channels: a channel split
ends its convs in reduce-scatters, which build programs per image size. One instance of each serves every shape."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch

import ttnn

from ...layers.conv2d import configure_conv2d
from ...parallel.config import Flux2VaeParallelConfig
from ...parallel.manager import CCLManager
from ...utils import cache, tensor
from .vae import ImagePadding, _norm_forward, flat_to_row_major, warm_zero_padding, zero_padding
from .vae_flux2 import Flux2VaeDecoder, Flux2VaeEncoder

SUBFOLDER = "vae"
VAE_WEIGHTS = "diffusion_pytorch_model.safetensors"
SCALE = 8
PATCH = 2
LATENT_CHANNELS = 128
BLOCK_OUT_CHANNELS = (128, 256, 512, 512)
Z_CHANNELS = 32
# References the pipeline's warm-up encodes (width, height): 4 MP reaches the mid-block SDPA's second program, rows that
# do not split over the devices take the padded path, and the smallest reference (1 x 2 latent pixels per device at the
# mid block) builds the programs its blocks take, which larger references do not
WARM_REFERENCES = ((2048, 2048), (1024, 1008), (64, 64))

# Larger encoder GroupNorm blocks (e.g. 95 rows for a 1600x912 reference) collide with the pipeline's resident L1.
GROUP_NORM_MAX_BLOCK_ROWS = 64
# Decoder conv DRAM slices by mesh shape and per-device input (h, w, in, out); conv2d picks the others' slicing
DECODER_SLICE_PARAMS = {mesh_shape: {(130, 258, 512, 512): 2} for mesh_shape in ((4, 8), (4, 2))}
# (in, out) channels of the decoder's 3 x 3 convs per level, from the image's resolution to the latent's
DECODER_CONVS_PER_LEVEL = (
    ((256, 256), (256, 128), (128, 128), (128, 3)),
    ((512, 512), (512, 256), (256, 256)),
    ((512, 512),),
    ((32, 512), (512, 512)),
)
# Decoder convs with their own activation rows per core, by per-device input (h, w, in, out); the others take 64
DECODER_CONV_ACT_BLOCK_H = {(130, 258, 512, 512): 128}
# Decoder convs whose double-buffered program clashes with the resident DiT's L1
DECODER_SINGLE_BUFFER_CONVS = frozenset({(130, 258, 256, 128)})
# Full-K weights plus the activation block a core can hold next to the resident DiT
CONV_FULL_K_L1_BYTES = 1_350_000
# Per-device input pixels from which a conv whose full-K weights do not fit runs as output-channel slices that do
OUT_CHANNEL_SPLIT_MIN_PIXELS = 100_000
# The same with a reordered precision on 11 worker columns: 1024's 258 x 258 per-device convs on a (2, 2) mesh (256 ->
# 256 and 512 -> 256, block-sharded at 11-21 % FPU) run as height-sharded slices. QuietBox 2 decode 1024 0.135 ->
# 0.108 s, 2048 0.447 -> 0.432 s
REORDERED_OUT_CHANNEL_SPLIT_MIN_PIXELS_BY_GRID_X = {11: 60_000}
# The decoder's convs with precision "reduced": HiFi2 (conv2d's default is HiFi4), fp32 dest accumulation kept. One pass
# at the end of a request, so its rounding is not carried through the denoising steps
REDUCED_PRECISION_CONV_COMPUTE_CONFIG = ttnn.WormholeComputeKernelConfig(
    math_fidelity=ttnn.MathFidelity.HiFi2,
    math_approx_mode=False,
    fp32_dest_acc_en=True,
    packer_l1_acc=False,
)


def _full_k_fits(cin: int, cout: int) -> bool:
    return 2 * 9 * cin * (cout + 64) <= CONV_FULL_K_L1_BYTES


def decoder_conv_params(
    sizes, h_factor: int, w_factor: int, split_min_pixels: int = OUT_CHANNEL_SPLIT_MIN_PIXELS
) -> tuple[dict[tuple[int, int, int, int], dict], dict[tuple[int, int, int, int], int]]:
    """Conv2dConfig fields and output-channel slices of the decoder's convs at square outputs of each size, by
    per-device input: 64 activation rows per core (DECODER_CONV_ACT_BLOCK_H has the exceptions), double-buffered
    activations and weights, and the full inner dimension height-sharded where a conv's full-K weights fit in L1.
    Where they do not, inputs of at least `split_min_pixels` run as output-channel slices whose weights fit, smaller
    ones block-shard."""
    configs, splits = {}, {}
    for size in sizes:
        h = w = size
        for level in DECODER_CONVS_PER_LEVEL:
            local_h = h // h_factor + 2 if h_factor > 1 else h
            local_w = w // w_factor + 2 if w_factor > 1 else w
            for cin, cout in level:
                shape = (local_h, local_w, cin, cout)
                fits = _full_k_fits(cin, cout)
                parts = 1
                if not fits and local_h * local_w >= split_min_pixels:
                    parts = next(
                        (
                            n
                            for n in (2, 4, 8, 16)
                            if cout % n == 0 and cout // n >= 32 and _full_k_fits(cin, cout // n)
                        ),
                        1,
                    )
                full_k = fits or parts > 1
                double_buffer = shape not in DECODER_SINGLE_BUFFER_CONVS
                configs[shape] = {
                    "act_block_h_override": DECODER_CONV_ACT_BLOCK_H.get(shape, 64),
                    "enable_act_double_buffer": double_buffer,
                    "enable_weights_double_buffer": double_buffer,
                    "full_inner_dim": full_k,
                    "shard_layout": (
                        ttnn.TensorMemoryLayout.HEIGHT_SHARDED if full_k else ttnn.TensorMemoryLayout.BLOCK_SHARDED
                    ),
                }
                if parts > 1:
                    splits[shape] = parts
            h, w = h // 2, w // 2
    return configs, splits


class KleinVaeDecoder(Flux2VaeDecoder):
    """Flux2VaeDecoder with conv2d's own slicing: Klein decodes only its served sizes, which the pipeline's warm-up
    decodes, so the per-size programs are all built there."""

    fixed_slice_hw_per_level = None


class ReferenceVaeEncoder(Flux2VaeEncoder):
    """Flux2VaeEncoder on an image extended below and to the right with zeros to split over the H and W axes:
    `ImagePadding` per level keeps the extension zero for every conv and out of the group norms' statistics, as
    Flux2VaeDecoder does."""

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        warm_zero_padding(self._ctx)

    def padded_size(self, height: int, width: int) -> tuple[int, int]:
        """(`height`, `width`) rounded up to whole latent rows and columns on every device."""
        h, w = SCALE * self._ctx.h_factor, SCALE * self._ctx.w_factor
        return -(-height // h) * h, -(-width // w) * w

    def forward_padded(self, x: ttnn.Tensor, padding: list[ImagePadding] | None) -> ttnn.Tensor:
        """Flux2VaeEncoder.forward with `padding` per level, from the image's resolution to the latent's, on `x`, whose
        padding is zero."""
        _, h, w, _ = x.shape
        hw = (h, w)
        x = self.conv_in.forward(x, hw)
        for level, block in enumerate(self.down_blocks):
            pad = padding[level] if padding is not None else None
            for resnet in block.resnets:
                x = resnet.forward(x, hw, pad)
            if block.downsampler is not None:
                x = block.downsampler.forward(zero_padding(x, pad), hw)
            hw = block.output_hw(hw)
        pad = padding[-1] if padding is not None else None
        x = self.mid_block.forward(x, hw, pad)
        x = _norm_forward(self.conv_norm_out, zero_padding(x, pad), pad)
        return self.conv_out.forward(zero_padding(x, pad), hw)


class Flux3KleinVae:
    def __init__(
        self,
        snapshot: str | os.PathLike,
        *,
        device: ttnn.MeshDevice,
        ccl_manager: CCLManager,
        dit_ccl_manager: CCLManager,
        dit_sp_axis: int,
        sizes: tuple[int, ...],
        tp_axis: int = 0,
        h_axis: int = 1,
        precision: str = "exact",
    ) -> None:
        """``precision`` is the pipeline's (transformer_block_flux3_klein.PRECISION_MODES)."""
        self._snapshot = Path(snapshot)
        self._device = device
        self._ccl = ccl_manager
        self._dit_ccl = dit_ccl_manager
        self._dit_sp_axis = dit_sp_axis
        self.h_axis = h_axis
        self.w_axis = tp_axis
        model_name = f"flux3_klein_vae_{cache.checkpoint_id(self._snapshot / SUBFOLDER / VAE_WEIGHTS)}"
        mesh_shape = tuple(device.shape)
        common = {
            "block_out_channels": BLOCK_OUT_CHANNELS,
            "layers_per_block": 2,
            "z_channels": Z_CHANNELS,
            "device": device,
            "ccl_manager": ccl_manager,
        }
        torch_vae = None

        def state_dict():
            nonlocal torch_vae
            if torch_vae is None:
                from diffusers.models.autoencoders.autoencoder_kl_flux2 import AutoencoderKLFlux2

                torch_vae = AutoencoderKLFlux2.from_pretrained(str(self._snapshot), subfolder=SUBFOLDER)
            return torch_vae.state_dict()

        def load(module, parallel_config, subfolder: str):
            cache.load_model(
                module,
                model_name=model_name,
                subfolder=subfolder,
                parallel_config=parallel_config,
                mesh_shape=mesh_shape,
                mesh_device=device,
                get_torch_state_dict=state_dict,
            )
            return module

        parallel = Flux2VaeParallelConfig.from_axes(device, tp_axis=None, h_axis=h_axis, w_axis=tp_axis)
        self._decoder = KleinVaeDecoder(parallel_config=parallel, use_conv3d=False, **common)
        split_min_pixels = OUT_CHANNEL_SPLIT_MIN_PIXELS
        if precision != "exact":
            grid_x = device.compute_with_storage_grid_size().x
            split_min_pixels = REORDERED_OUT_CHANNEL_SPLIT_MIN_PIXELS_BY_GRID_X.get(grid_x, split_min_pixels)
        conv_configs, conv_splits = decoder_conv_params(
            sizes, self._decoder._ctx.h_factor, self._decoder._ctx.w_factor, split_min_pixels
        )
        configure_conv2d(
            self._decoder,
            slice_params=DECODER_SLICE_PARAMS,
            conv_config_params={mesh_shape: conv_configs},
            out_channel_split_params={mesh_shape: conv_splits},
            compute_config=REDUCED_PRECISION_CONV_COMPUTE_CONFIG if precision == "reduced" else None,
        )
        # Their own cache subfolders: a cache of B's earlier decoder ("vae") or encoders has other parameter names
        load(self._decoder, parallel, "vae_decoder")
        self._decoder.warm_sdpa((size, size) for size in sizes)

        self._encoder = ReferenceVaeEncoder(
            parallel_config=parallel, group_norm_max_block_rows=GROUP_NORM_MAX_BLOCK_ROWS, **common
        )
        load(self._encoder, parallel, "vae_encoder")

        # The latent normalization from the decoder's copy, so a cached load reads no torch weights
        replicated = (None,)
        self._bn_mean = tensor.to_torch(self._decoder.bn_running_mean.data, mesh_axes=replicated).float()
        var = tensor.to_torch(self._decoder.bn_running_var.data, mesh_axes=replicated).float()
        self._bn_std = torch.sqrt(var + self._decoder.bn_eps)
        # The latent normalization undone on the device, on the fp32 latent state
        self._bn_device = tuple(
            tensor.from_torch(t.reshape(1, 1, -1), device=device, dtype=ttnn.float32, mesh_axes=[None] * 3)
            for t in (self._bn_std, self._bn_mean)
        )

    def decode(self, state: ttnn.Tensor, *, size: int) -> ttnn.Tensor:
        """Decode the SP-sharded fp32 latent state of a size x size image to a [1, size, size, 3] image with its rows
        sharded over `h_axis` and its columns over `w_axis` (the decoder's fused GroupNorm takes a batch of 1)."""
        h = w = size // (SCALE * PATCH)
        h_factor, w_factor = (int(self._device.shape[axis]) for axis in (self.h_axis, self.w_axis))
        if h % h_factor or w * PATCH % w_factor:
            raise ValueError(
                f"the {h} x {w} latent patches of {size} do not split over the {h_factor} x {w_factor} devices"
            )
        decoder = self._decoder
        std, mean = self._bn_device

        unnormalized = ttnn.multiply(state, std)
        ttnn.add_(unnormalized, mean)
        z = ttnn.typecast(unnormalized, ttnn.bfloat16)
        ttnn.deallocate(unnormalized)
        gathered = self._dit_ccl.all_gather(z, dim=1, mesh_axis=self._dit_sp_axis, use_hyperparams=True)
        ttnn.deallocate(z)
        rows = ttnn.to_layout(gathered, ttnn.ROW_MAJOR_LAYOUT)
        ttnn.deallocate(gathered)
        if rows.shape[1] != h * w:
            sliced = ttnn.slice(rows, [0, 0, 0], [1, h * w, LATENT_CHANNELS])
            ttnn.deallocate(rows)
            rows = sliced
        n = rows.shape[0]
        parted = ttnn.mesh_partition(rows, dim=1, cluster_axis=self.h_axis, memory_config=rows.memory_config())
        ttnn.deallocate(rows)
        # Undo the 2x2 patchify: [n, (h / h_factor) * w, C * P * P] -> [n, H / h_factor, W, C], row major
        local_h = parted.shape[1] // w
        z = ttnn.permute(ttnn.reshape(parted, (n, local_h, w, -1, PATCH, PATCH)), (0, 1, 4, 2, 5, 3))
        ttnn.deallocate(parted)
        unpatched = ttnn.reshape(z, (n, local_h * PATCH, w * PATCH, -1))
        z = ttnn.mesh_partition(unpatched, dim=2, cluster_axis=self.w_axis, memory_config=unpatched.memory_config())
        ttnn.deallocate(unpatched)
        out = decoder.forward(z, traced=False)
        local_hw = decoder.output_hw((z.shape[1], z.shape[2]))
        ttnn.deallocate(z)
        image = flat_to_row_major(out, local_hw, runtime_shapes=decoder.runtime_shapes)
        ttnn.deallocate(out)
        return image

    def encode(self, image) -> torch.Tensor:
        """`[h * w, 128]` bf16 latent tokens of a PIL image (sides multiples of 16): the encoder gives the latent mean,
        then the 2x2 patchify and the BatchNorm on the host, as pipeline_flux2.py does."""
        width, height = image.size
        if height % SCALE or width % SCALE:
            raise ValueError(f"reference sides must be multiples of {SCALE}, got {width}x{height}")
        encoder = self._encoder
        padded_h, padded_w = encoder.padded_size(height, width)
        x = torch.zeros(1, padded_h, padded_w, 3, dtype=torch.bfloat16)
        x[0, :height, :width] = torch.from_numpy(np.asarray(image)).float() / 127.5 - 1.0
        # Laid out on the host: from_torch onto the device would build programs per image size
        host = tensor.from_torch(
            x,
            device=self._device,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            dtype=ttnn.bfloat16,
            mesh_axes=[None, self.h_axis, self.w_axis, None],
            on_host=True,
        )
        x = ttnn.to_device(host, self._device)
        # The encoder shares the decoder's split, so its padding at each level is the decoder's at the mirrored one
        masks = self._decoder.padding_masks(height=height // SCALE, width=width // SCALE)
        ratio = self._decoder.padded_to_real_ratio(height=height // SCALE, width=width // SCALE)
        padding = None if masks is None else [ImagePadding(mask, ratio) for mask in reversed(masks)]
        out = encoder.forward_padded(x, padding)
        local_hw = encoder.output_hw((x.shape[1], x.shape[2]))
        ttnn.deallocate(x)
        for level in padding or ():
            ttnn.deallocate(level.mask)
        local = flat_to_row_major(out, local_hw, runtime_shapes=encoder.runtime_shapes)
        ttnn.deallocate(out)
        mean = tensor.to_torch(local, mesh_axes=[None, self.h_axis, self.w_axis, None]).float()
        ttnn.deallocate(local)
        mean = mean[:, : height // SCALE, : width // SCALE]
        b, h, w, c = mean.shape
        tokens = (
            mean.reshape(b, h // PATCH, PATCH, w // PATCH, PATCH, c).permute(0, 1, 3, 5, 2, 4).flatten(3).flatten(1, 2)
        )
        return ((tokens[0] - self._bn_mean) / self._bn_std).to(torch.bfloat16).contiguous()

    def deallocate_weights(self) -> None:
        for t in self._bn_device:
            ttnn.deallocate(t)
        self._decoder.deallocate_weights()
        self._encoder.deallocate_weights()
