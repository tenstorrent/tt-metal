# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""The FLUX.2 32-channel KL autoencoder on the FLUX 3 Klein mesh: Flux2VaeDecoder H-partitioned over one mesh
axis and tensor-parallel over the other, Flux2VaeEncoder tensor-parallel and replicated. One instance of each
serves every shape (a Conv2d keeps its prepared weights per input shape); their conv slicing is set per instance."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch

import ttnn

from ...parallel.config import Flux2VaeParallelConfig
from ...parallel.manager import CCLManager
from ...utils import cache, tensor
from .vae import flat_to_row_major
from .vae_flux2 import Flux2VaeDecoder, Flux2VaeEncoder

SUBFOLDER = "vae"
VAE_WEIGHTS = "diffusion_pytorch_model.safetensors"
SCALE = 8
PATCH = 2
LATENT_CHANNELS = 128
BLOCK_OUT_CHANNELS = (128, 256, 512, 512)
Z_CHANNELS = 32

# Larger encoder GroupNorm blocks (e.g. 95 rows for a 1600x912 reference) collide with the pipeline's resident L1.
GROUP_NORM_MAX_BLOCK_ROWS = 64


class Flux3KleinVae:
    def __init__(
        self,
        snapshot: str | os.PathLike,
        *,
        device: ttnn.MeshDevice,
        ccl_manager: CCLManager,
        dit_ccl_manager: CCLManager,
        dit_sp_axis: int,
        tp_axis: int = 0,
        h_axis: int = 1,
    ) -> None:
        self._snapshot = Path(snapshot)
        self._device = device
        self._ccl = ccl_manager
        self._dit_ccl = dit_ccl_manager
        self._dit_sp_axis = dit_sp_axis
        self._h_axis = h_axis
        self._decoder_h_factor = int(device.shape[h_axis])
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

        decoder_parallel = Flux2VaeParallelConfig.from_axes(device, tp_axis=tp_axis, h_axis=h_axis, w_axis=None)
        self._decoder = Flux2VaeDecoder(
            parallel_config=decoder_parallel, use_conv3d=False, local_query_attention=True, **common
        )
        load(self._decoder, decoder_parallel, SUBFOLDER)

        encoder_parallel = Flux2VaeParallelConfig.from_axes(device, tp_axis=tp_axis, h_axis=None, w_axis=None)
        self._encoder = Flux2VaeEncoder(
            parallel_config=encoder_parallel, group_norm_max_block_rows=GROUP_NORM_MAX_BLOCK_ROWS, **common
        )
        load(self._encoder, encoder_parallel, "vae_encoder_main")

        state = state_dict()
        self._bn_mean = state["bn.running_mean"].float()
        self._bn_std = torch.sqrt(state["bn.running_var"].float() + torch_vae.config.batch_norm_eps)

    def decode(self, state: ttnn.Tensor, *, size: int) -> ttnn.Tensor:
        """Decode the SP-sharded fp32 latent state of a size x size image to a replicated [1, size, size, 3] image."""
        tokens = (size // (SCALE * PATCH)) ** 2
        side = size // SCALE
        decoder = self._decoder

        # The decoder undoes the patchify on the host and uploads the latent
        # split over its H axis, extended with zeros where the rows do not split
        # evenly; the masks keep that padding zero.
        latents = tensor.to_torch(state, mesh_axes=(None, self._dit_sp_axis, None))[:, :tokens]
        z = decoder.preprocess_and_unpatchify(latents, height=side, width=side)
        masks = decoder.padding_masks(height=side, width=side)
        out = decoder.forward(z, masks, decoder.padded_to_real_ratio(height=side, width=side), traced=False)
        local_hw = decoder.output_hw((z.shape[1], z.shape[2]))
        ttnn.deallocate(z)

        # The output is flat, [1, 1, H * W, 3] per device, split over the H axis
        # in whole image rows, so gathering the flat tensor stacks the rows in
        # order.
        if self._decoder_h_factor > 1:
            gathered = self._ccl.all_gather(out, dim=2, mesh_axis=self._h_axis, use_hyperparams=True)
            ttnn.deallocate(out)
            out = gathered
        image = flat_to_row_major(out, (local_hw[0] * self._decoder_h_factor, local_hw[1]))
        ttnn.deallocate(out)
        if image.shape[1] != size:
            cropped = ttnn.slice(image, [0, 0, 0, 0], [1, size, size, image.shape[-1]])
            ttnn.deallocate(image)
            image = cropped
        return image

    def encode(self, image) -> torch.Tensor:
        """`[h * w, 128]` bf16 latent tokens of a PIL image (sides multiples of 16): Flux2VaeEncoder gives the latent mean,
        then the 2x2 patchify and the BatchNorm on the host, as pipeline_flux2.py does."""
        x = torch.from_numpy(np.asarray(image)).float() / 127.5 - 1.0
        x = tensor.from_torch(
            x[None].contiguous(),
            device=self._device,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            dtype=ttnn.bfloat16,
            mesh_axes=[None, None, None, None],
        )
        out = self._encoder.forward(x)
        # The encoder's output is flat, [1, 1, h * w, C], and replicated, as the
        # encoder splits only the channels.
        h, w = self._encoder.output_hw((x.shape[1], x.shape[2]))
        ttnn.deallocate(x)
        mean = tensor.to_torch(out).float()
        ttnn.deallocate(out)
        b, c = mean.shape[0], mean.shape[-1]
        mean = mean.reshape(b, h, w, c)
        tokens = (
            mean.reshape(b, h // PATCH, PATCH, w // PATCH, PATCH, c).permute(0, 1, 3, 5, 2, 4).flatten(3).flatten(1, 2)
        )
        return ((tokens[0] - self._bn_mean) / self._bn_std).to(torch.bfloat16).contiguous()

    def deallocate_weights(self) -> None:
        self._decoder.deallocate_weights()
        self._encoder.deallocate_weights()
