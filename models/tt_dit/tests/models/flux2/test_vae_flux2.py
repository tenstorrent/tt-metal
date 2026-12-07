# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0


import diffusers.models.autoencoders.autoencoder_kl_flux2 as reference
import pytest
import torch

import ttnn

from ....models.vae.vae import flat_to_row_major
from ....models.vae.vae_flux2 import Flux2VaeDecoder, Flux2VaeEncoder
from ....parallel.config import Flux2VaeParallelConfig
from ....parallel.manager import CCLManager
from ....utils import tensor
from ....utils.check import assert_quality
from .device_params import line_params_flux2, single_device_params_flux2

_LAYERS_PER_BLOCK = 1  # pruned from pretrained (2) to keep host run fast


def _load_pruned_torch_model() -> reference.AutoencoderKLFlux2:
    """Load the pretrained VAE and truncate each up_block to _LAYERS_PER_BLOCK resnets.

    The mid_block is left intact — it already uses num_layers=1 (2 resnets, 1 attention)
    matching TT's VaeMidBlock default, regardless of layers_per_block.
    """
    model = reference.AutoencoderKLFlux2.from_pretrained("black-forest-labs/FLUX.2-dev", subfolder="vae")
    assert isinstance(model, reference.AutoencoderKLFlux2)
    model.eval()
    keep = _LAYERS_PER_BLOCK + 1
    for up_block in model.decoder.up_blocks:
        up_block.resnets = torch.nn.ModuleList(list(up_block.resnets)[:keep])
    return model


def _torch_decode_reference(torch_model: reference.AutoencoderKLFlux2, inp: torch.Tensor) -> torch.Tensor:
    """Apply BN inv-normalize, unpatchify, then run the torch decoder.

    inp: [B, C*p^2, H_t, W_t] patchified latent.
    Returns [B, 3, H, W] (NCHW) for comparison with the TT output permuted to NCHW.
    """
    p = 2  # _PATCH_SIZE
    z_channels = torch_model.config.latent_channels
    bn_eps = torch_model.bn.eps
    s = (torch_model.bn.running_var + bn_eps).sqrt()  # [C*p^2]
    m = torch_model.bn.running_mean  # [C*p^2]
    # Matches TT _inv_normalize: z * sqrt(var + eps) + mean
    inp_norm = inp * s.view(1, -1, 1, 1) + m.view(1, -1, 1, 1)

    # Unpatchify: [B, C*p^2, H_t, W_t] -> [B, C, H_lat, W_lat]
    B, _, h_t, w_t = inp_norm.shape
    z = inp_norm.reshape(B, z_channels, p, p, h_t, w_t)
    z = z.permute(0, 1, 4, 2, 5, 3).contiguous()
    z = z.reshape(B, z_channels, h_t * p, w_t * p)

    with torch.no_grad():
        return torch_model.decode(z).sample  # [B, 3, H, W]


def prep_data(inp: torch.Tensor, tt_model: Flux2VaeDecoder) -> ttnn.Tensor:
    # inp is the [B, C*p^2, H_t, W_t] patchified latent in torch. It is turned
    # into the patchified tokens [B, H_t*W_t, C*p^2] that
    # preprocess_and_unpatchify accepts on the host.
    inp_flat = inp.permute(0, 2, 3, 1).flatten(1, 2)
    p = Flux2VaeDecoder._PATCH_SIZE
    return tt_model.preprocess_and_unpatchify(inp_flat, height=inp.shape[2] * p, width=inp.shape[3] * p)


@pytest.mark.parametrize(
    "mesh_device, device_params",
    [
        [(1, 1), single_device_params_flux2],
        [(2, 2), line_params_flux2],
        [(1, 8), line_params_flux2],
        [(2, 4), line_params_flux2],
        [(4, 8), line_params_flux2],
    ],
    ids=["1x1", "2x2", "1x8", "2x4", "4x8"],
    indirect=["mesh_device", "device_params"],
)
@pytest.mark.parametrize(
    ("batch_size", "height", "width"),
    # 1088x1184 gives 34 x 74 latent pixels per device on 2x4, not whole tiles
    # for the group norm. 272x1024 has 34 latent rows, which the decoder pads
    # to 36 on 4 devices and to 40 (15%) on 8, and 1056x1024's 132 rows pad to
    # 136 on 8. 272x1040's 130 latent columns pad to 132 on 4, so on 4x8 both
    # axes pad.
    [
        (1, 1024, 1024),
        (1, 1024, 1184),
        (1, 1056, 1024),
        (1, 1088, 1184),
        (2, 1024, 1184),
        (1, 272, 1024),
        (1, 272, 1040),
    ],
    ids=["1024", "1024x1184", "1056x1024", "1088x1184", "batch2_1024x1184", "272x1024", "272x1040"],
)
# The VAE splits rows over mesh axis 1, and channels (tp_h) or columns (h_w)
# over axis 0.
@pytest.mark.parametrize("split", ["tp_h", "h_w"])
@pytest.mark.parametrize("use_conv3d", [False, True], ids=["conv2d", "conv3d"])
def test_vae_flux2_decoder(
    *,
    mesh_device: ttnn.Device,
    batch_size: int,
    height: int,
    width: int,
    split: str,
    use_conv3d: bool,
) -> None:
    torch.manual_seed(0)

    if batch_size > 1 and mesh_device.get_num_devices() > 1:
        pytest.skip("dit_fused_distributed_groupnorm takes one image (N == 1)")

    tp_axis = 0 if split == "tp_h" else None
    h_axis = 1
    w_axis = 0 if split == "h_w" else None

    torch_model = _load_pruned_torch_model()

    ccl_manager = CCLManager(mesh_device, topology=ttnn.Topology.Linear)
    vae_parallel_config = Flux2VaeParallelConfig.from_axes(mesh_device, tp_axis=tp_axis, h_axis=h_axis, w_axis=w_axis)

    z_channels = torch_model.config.latent_channels
    patch_size = 2
    vae_scale_factor = 8

    tt_model = Flux2VaeDecoder(
        out_channels=torch_model.config.out_channels,
        block_out_channels=list(torch_model.config.block_out_channels),
        layers_per_block=_LAYERS_PER_BLOCK,
        z_channels=z_channels,
        device=mesh_device,
        parallel_config=vae_parallel_config,
        ccl_manager=ccl_manager,
        use_conv3d=use_conv3d,
    )
    tt_model.load_torch_state_dict(torch_model.state_dict())

    f = vae_scale_factor * patch_size
    inp = torch.randn(batch_size, z_channels * patch_size**2, height // f, width // f)

    torch_output = _torch_decode_reference(torch_model, inp)  # [B, 3, H, W]

    # Latent rows or columns that do not split over the devices are padded,
    # and the masks and the ratio keep the padding out of the convs and the
    # group norms.
    tt_inp = prep_data(inp, tt_model)
    latent_hw = {"height": inp.shape[2] * patch_size, "width": inp.shape[3] * patch_size}
    tt_out = tt_model.forward(tt_inp, tt_model.padding_masks(**latent_hw), tt_model.padded_to_real_ratio(**latent_hw))
    ttnn.synchronize_device(mesh_device)

    # The output stays split over the H and W axes.
    h_mesh_axis = vae_parallel_config.h_parallel.mesh_axis if vae_parallel_config.h_parallel is not None else None
    w_mesh_axis = vae_parallel_config.w_parallel.mesh_axis if vae_parallel_config.w_parallel is not None else None
    tt_out = flat_to_row_major(tt_out, tt_model.output_hw((tt_inp.shape[1], tt_inp.shape[2])))
    tt_out_torch = tensor.to_torch(tt_out, mesh_axes=[None, h_mesh_axis, w_mesh_axis, None]).permute(0, 3, 1, 2)
    tt_out_torch = tt_out_torch[:, :, :height, :width]
    assert_quality(torch_output, tt_out_torch, pcc=0.9978, relative_rmse=0.034)


@pytest.mark.parametrize(
    "mesh_device, device_params",
    [[(4, 8), line_params_flux2]],
    ids=["4x8"],
    indirect=["mesh_device", "device_params"],
)
@pytest.mark.parametrize("use_conv3d", [False, True], ids=["conv2d", "conv3d"])
def test_vae_flux2_decoder_new_sizes_compile_nothing(*, mesh_device: ttnn.Device, use_conv3d: bool) -> None:
    """After one decode, decodes at new sizes add no program-cache entry, on either conv path. The second size
    pads its latent rows over the devices. The weights are random: the outputs are checked against the reference
    decoder with the same weights, at a tolerance random weights meet on the conv2d path."""
    torch.manual_seed(0)
    torch_model = reference.AutoencoderKLFlux2(layers_per_block=_LAYERS_PER_BLOCK).eval()
    with torch.no_grad():
        torch_model.bn.running_mean.normal_(0, 0.5)
        torch_model.bn.running_var.uniform_(0.5, 2.0)

    ccl_manager = CCLManager(mesh_device, topology=ttnn.Topology.Linear)
    vae_parallel_config = Flux2VaeParallelConfig.from_axes(mesh_device, tp_axis=0, h_axis=1)
    tt_model = Flux2VaeDecoder(
        out_channels=torch_model.config.out_channels,
        block_out_channels=list(torch_model.config.block_out_channels),
        layers_per_block=_LAYERS_PER_BLOCK,
        z_channels=torch_model.config.latent_channels,
        device=mesh_device,
        parallel_config=vae_parallel_config,
        ccl_manager=ccl_manager,
        use_conv3d=use_conv3d,
    )
    tt_model.load_torch_state_dict(torch_model.state_dict())

    h_mesh_axis = vae_parallel_config.h_parallel.mesh_axis
    f = 16  # VAE scale 8 times patch size 2
    for i, (height, width) in enumerate([(1024, 1024), (720, 1280), (2048, 1088)]):
        inp = torch.randn(1, torch_model.config.latent_channels * 4, height // f, width // f)
        torch_output = _torch_decode_reference(torch_model, inp)

        entries = mesh_device.num_program_cache_entries()
        tt_inp = prep_data(inp, tt_model)
        latent_hw = {"height": inp.shape[2] * 2, "width": inp.shape[3] * 2}
        tt_out = tt_model.forward(
            tt_inp, tt_model.padding_masks(**latent_hw), tt_model.padded_to_real_ratio(**latent_hw)
        )
        tt_out = flat_to_row_major(
            tt_out, tt_model.output_hw((tt_inp.shape[1], tt_inp.shape[2])), runtime_shapes=tt_model.runtime_shapes
        )
        ttnn.synchronize_device(mesh_device)
        growth = mesh_device.num_program_cache_entries() - entries
        if i > 0:
            assert growth == 0, f"{height}x{width}: {growth} program-cache entries added"

        tt_out_torch = tensor.to_torch(tt_out, mesh_axes=[None, h_mesh_axis, None, None]).permute(0, 3, 1, 2)
        tt_out_torch = tt_out_torch[:, :, :height, :width]
        assert_quality(torch_output, tt_out_torch, pcc=0.998, relative_rmse=0.06)


@pytest.mark.parametrize(
    "mesh_device, device_params",
    [
        [(2, 2), line_params_flux2],
        [(2, 4), line_params_flux2],
        [(1, 8), line_params_flux2],
        [(4, 8), line_params_flux2],
    ],
    ids=["2x2", "2x4", "1x8", "4x8"],
    indirect=["mesh_device", "device_params"],
)
@pytest.mark.parametrize(("height", "width"), [(1024, 1024)], ids=["1024"])
@pytest.mark.parametrize(
    ("tp_axis", "h_axis", "w_axis"),
    [(0, 1, None), (None, 1, 0)],
    ids=["tp_h", "h_w"],
)
def test_vae_flux2_encoder(
    *,
    mesh_device: ttnn.MeshDevice,
    height: int,
    width: int,
    tp_axis: int | None,
    h_axis: int,
    w_axis: int | None,
) -> None:
    """Test the encoder with the channels and rows split, and with the rows and
    columns split as the pipeline's presets do. The output is read as the
    pipeline reads it."""
    torch.manual_seed(0)

    torch_model = reference.AutoencoderKLFlux2.from_pretrained("black-forest-labs/FLUX.2-dev", subfolder="vae")
    assert isinstance(torch_model, reference.AutoencoderKLFlux2)
    torch_model.eval()

    ccl_manager = CCLManager(mesh_device, topology=ttnn.Topology.Linear)
    vae_parallel_config = Flux2VaeParallelConfig.from_axes(mesh_device, tp_axis=tp_axis, h_axis=h_axis, w_axis=w_axis)

    tt_model = Flux2VaeEncoder(
        in_channels=torch_model.config.in_channels,
        block_out_channels=list(torch_model.config.block_out_channels),
        layers_per_block=torch_model.config.layers_per_block,
        z_channels=torch_model.config.latent_channels,
        device=mesh_device,
        parallel_config=vae_parallel_config,
        ccl_manager=ccl_manager,
    )
    tt_model.load_torch_state_dict(torch_model.state_dict())

    image = torch.rand(1, 3, height, width) * 2 - 1

    with torch.no_grad():
        torch_output = torch_model.encode(image).latent_dist.mode()  # [B, C, H / 8, W / 8]

    h_mesh_axis = vae_parallel_config.h_parallel.mesh_axis if vae_parallel_config.h_parallel is not None else None
    w_mesh_axis = vae_parallel_config.w_parallel.mesh_axis if vae_parallel_config.w_parallel is not None else None
    tt_image = tensor.from_torch(
        image.permute(0, 2, 3, 1),
        device=mesh_device,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        mesh_axes=[None, h_mesh_axis, w_mesh_axis, None],
    )
    tt_out = tt_model.forward(tt_image)
    ttnn.synchronize_device(mesh_device)

    tt_out = flat_to_row_major(tt_out, tt_model.output_hw((tt_image.shape[1], tt_image.shape[2])))
    tt_out_torch = tensor.fast_device_to_host(
        tt_out, mesh_device, tt_model.output_concat_dims(), ccl_manager=ccl_manager
    ).permute(
        0, 3, 1, 2
    )  # [B, C, H / 8, W / 8]
    assert_quality(torch_output, tt_out_torch, pcc=0.999, relative_rmse=0.03)
