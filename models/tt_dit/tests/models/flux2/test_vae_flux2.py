# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0


import diffusers.models.autoencoders.autoencoder_kl_flux2 as reference
import pytest
import torch

import ttnn

from ....layers.normalization import GroupNorm
from ....models.vae.vae import VaeAttention, VaeContext, _VaeSpatial2dGroupNorm, _VaeSpatialGroupNorm
from ....models.vae.vae_flux2 import Flux2VaeDecoder, Flux2VaeEncoder
from ....parallel.config import Flux2VaeParallelConfig
from ....parallel.manager import CCLManager
from ....utils import tensor
from ....utils.check import assert_quality
from .device_params import line_params_flux2, single_device_params_flux2

_LAYERS_PER_BLOCK = 1  # pruned from pretrained (2) to keep host run fast


def _modules(module):
    yield module
    for _, child in module.named_children():
        yield from _modules(child)


def _record_attention_gathers(monkeypatch, ccl_manager: CCLManager) -> list[tuple[int, tuple]]:
    """(dim, input shape) of every `ccl_manager.all_gather` that runs inside a `VaeAttention.forward`."""
    gathers, inside = [], []
    attention_forward, all_gather = VaeAttention.forward, ccl_manager.all_gather

    def attention(self, x):
        inside.append(self)
        try:
            return attention_forward(self, x)
        finally:
            inside.pop()

    def gather(x, **kwargs):
        if inside:
            gathers.append((kwargs["dim"], tuple(x.shape)))
        return all_gather(x, **kwargs)

    monkeypatch.setattr(VaeAttention, "forward", attention)
    monkeypatch.setattr(ccl_manager, "all_gather", gather)
    return gathers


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


def prep_data(
    vae_parallel_config: Flux2VaeParallelConfig,
    inp: torch.Tensor,
    mesh_device: ttnn.Device,
    tt_model: Flux2VaeDecoder,
) -> ttnn.Tensor:
    # inp: [B, C*p^2, H_t, W_t] patchified latent in torch.
    # Convert to patchified token format [B, H_t*W_t, C*p^2].
    inp_flat = inp.permute(0, 2, 3, 1).flatten(1, 2)

    if vae_parallel_config.h_parallel is not None:
        tt_latents = tensor.from_torch(
            inp_flat,
            device=mesh_device,
            mesh_axes=(None, vae_parallel_config.h_parallel.mesh_axis, None),
        )
    else:
        tt_latents = tensor.from_torch(inp_flat, device=mesh_device)

    p = Flux2VaeDecoder._PATCH_SIZE
    height_for_unp = inp.shape[2] * p
    width_for_unp = inp.shape[3] * p

    tt_latents = tt_model.preprocess_and_unpatchify(
        tt_latents,
        height=height_for_unp,
        width=width_for_unp,
    )

    # W-sharding can only be applied after unpatchify because H and W are interleaved
    # in the patchified token dimension.
    if vae_parallel_config.w_parallel is not None:
        tt_latents = ttnn.mesh_partition(
            tt_latents,
            dim=2,
            cluster_axis=vae_parallel_config.w_parallel.mesh_axis,
            memory_config=tt_latents.memory_config(),
        )

    return tt_latents


@pytest.mark.parametrize(
    "mesh_device, device_params",
    [
        [(1, 1), single_device_params_flux2],
        [(2, 2), line_params_flux2],
        [(1, 8), line_params_flux2],
        [(4, 8), line_params_flux2],
    ],
    ids=["1x1", "2x2", "1x8", "4x8"],
    indirect=["mesh_device", "device_params"],
)
@pytest.mark.parametrize(
    ("batch_size", "height", "width"),
    [(1, 1024, 1024)],
    ids=["1024"],
)
@pytest.mark.parametrize(
    ("tp_axis", "h_axis", "w_axis", "hw_local"),
    [(0, 1, None, False), (None, 1, 0, False), (None, 1, 0, True)],
    ids=["h_tp", "hw", "hw_local"],
)
def test_vae_flux2_decoder(
    *,
    monkeypatch,
    mesh_device: ttnn.Device,
    batch_size: int,
    height: int,
    width: int,
    tp_axis: int | None,
    h_axis: int,
    w_axis: int | None,
    hw_local: bool,
) -> None:
    if w_axis is not None and not hw_local and 1 in tuple(mesh_device.shape):
        pytest.skip("the same configs as h_tp: one of the two axes has a single device")
    torch.manual_seed(0)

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
        use_conv3d=False,
        hw_local=hw_local,
    )
    tt_model.load_torch_state_dict(torch_model.state_dict())

    f = vae_scale_factor * patch_size
    inp = torch.randn(batch_size, z_channels * patch_size**2, height // f, width // f)

    torch_output = _torch_decode_reference(torch_model, inp)  # [B, 3, H, W]

    tt_inp = prep_data(vae_parallel_config, inp, mesh_device, tt_model=tt_model)
    gathers = _record_attention_gathers(monkeypatch, ccl_manager)
    tt_out = tt_model.forward(tt_inp)
    ttnn.synchronize_device(mesh_device)

    if hw_local:
        # Activations stay on their shard: the attention gathers only its K/V rows ([n, 1, rows, c]), once per
        # sharded axis, and its norm only per-group sums; with both axes sharded every GroupNorm is the 2-D one.
        sharded_axes = sum(mesh_device.shape[axis] > 1 for axis in (h_axis, w_axis))
        attentions = [m for m in _modules(tt_model) if isinstance(m, VaeAttention)]
        rows = [shape for dim, shape in gathers if dim == 2]
        assert len(rows) == len(attentions) * sharded_axes and all(shape[1] == 1 for shape in rows), gathers
        assert all(shape[-2] == 1 for dim, shape in gathers if dim != 2), gathers
        if sharded_axes == 2:
            norms = [m for m in _modules(tt_model) if isinstance(m, (GroupNorm, _VaeSpatialGroupNorm))]
            assert not norms and any(isinstance(m, _VaeSpatial2dGroupNorm) for m in _modules(tt_model))

    tt_out_torch = tensor.to_torch(tt_out).permute(0, 3, 1, 2)  # [B, 3, H, W]
    assert_quality(torch_output, tt_out_torch, pcc=0.9978, relative_rmse=0.034)


@pytest.mark.parametrize(
    "mesh_device, device_params",
    [[(2, 2), line_params_flux2], [(4, 8), line_params_flux2]],
    ids=["2x2", "4x8"],
    indirect=True,
)
@pytest.mark.parametrize("hw_local", [False, True], ids=["hw", "hw_local"])
def test_vae_flux2_decoder_sharded_output(*, mesh_device: ttnn.MeshDevice, hw_local: bool) -> None:
    """forward(gather_hw=False) leaves each device its H x W shard of the image forward(gather_hw=True) gathers."""
    torch.manual_seed(0)
    torch_model = _load_pruned_torch_model()
    h_axis, w_axis = 1, 0
    vae_parallel_config = Flux2VaeParallelConfig.from_axes(mesh_device, tp_axis=None, h_axis=h_axis, w_axis=w_axis)
    tt_model = Flux2VaeDecoder(
        out_channels=torch_model.config.out_channels,
        block_out_channels=list(torch_model.config.block_out_channels),
        layers_per_block=_LAYERS_PER_BLOCK,
        z_channels=torch_model.config.latent_channels,
        device=mesh_device,
        parallel_config=vae_parallel_config,
        ccl_manager=CCLManager(mesh_device, topology=ttnn.Topology.Linear),
        use_conv3d=False,
        hw_local=hw_local,
    )
    tt_model.load_torch_state_dict(torch_model.state_dict())
    inp = torch.randn(1, torch_model.config.latent_channels * 4, 1024 // 16, 1024 // 16)

    gathered = tensor.to_torch(
        tt_model.forward(prep_data(vae_parallel_config, inp, mesh_device, tt_model), traced=False)
    )
    sharded = tt_model.forward(
        prep_data(vae_parallel_config, inp, mesh_device, tt_model), traced=False, gather_hw=False
    )

    assert torch.equal(tensor.to_torch(sharded, mesh_axes=[None, h_axis, w_axis, None]), gathered)


@pytest.mark.parametrize(
    "mesh_device, device_params",
    [[(2, 2), line_params_flux2], [(4, 8), line_params_flux2]],
    ids=["2x2", "4x8"],
    indirect=True,
)
@pytest.mark.parametrize("activation_fn", [None, "silu"], ids=["plain", "silu"])
def test_vae_2d_group_norm_low_variance_groups(*, mesh_device: ttnn.MeshDevice, activation_fn: str | None) -> None:
    """Constant, |mean| / std = 64 and 31.5 / 32.5 checkerboard groups next to unit-normal ones match fp32 torch."""
    torch.manual_seed(0)
    h_axis, w_axis = 1, 0
    channels, groups, size = 128, 32, 128
    per_group = channels // groups
    x = torch.randn(1, channels, size, size)
    x[:, :per_group] = 11.0
    x[:, per_group : 2 * per_group] = 32.0 + 0.5 * torch.randn(1, per_group, size, size)
    rows, cols = torch.meshgrid(torch.arange(size), torch.arange(size), indexing="ij")
    x[:, 2 * per_group : 3 * per_group] = torch.where((rows + cols) % 2 == 0, 32.5, 31.5)
    x = x.bfloat16().float()
    weight = torch.full((channels,), 1.1)
    bias = torch.randn(channels) * 0.1
    expected = torch.nn.functional.group_norm(x, groups, weight, bias, eps=1e-6)
    if activation_fn == "silu":
        expected = torch.nn.functional.silu(expected)

    ctx = VaeContext(
        device=mesh_device,
        tp_axis=None,
        ccl_manager=CCLManager(mesh_device, topology=ttnn.Topology.Linear),
        h_mesh_axis=h_axis,
        h_factor=mesh_device.shape[h_axis],
        w_mesh_axis=w_axis,
        w_factor=mesh_device.shape[w_axis],
        hw_local=True,
    )
    norm = _VaeSpatial2dGroupNorm(groups, channels, eps=1e-6, ctx=ctx, activation_fn=activation_fn)
    norm.load_torch_state_dict({"weight": weight, "bias": bias})
    mesh_axes = [None, h_axis, w_axis, None]
    out = norm.forward(tensor.from_torch(x.permute(0, 2, 3, 1), device=mesh_device, mesh_axes=mesh_axes))
    actual = tensor.to_torch(out, mesh_axes=mesh_axes).permute(0, 3, 1, 2).float()

    # bf16 x * gamma + beta gave 64 for the constant group and errors growing with |mean| / std; unshifted tf32
    # stats lose the variance of the last two
    error = [(actual - expected)[:, g * per_group : (g + 1) * per_group].abs().max().item() for g in range(3)]
    assert max(error) < 0.05, f"max error: constant {error[0]}, high-mean {error[1]}, checkerboard {error[2]}"
    assert_quality(expected, actual, pcc=0.9999)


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
def test_vae_flux2_encoder(*, mesh_device: ttnn.MeshDevice, height: int, width: int) -> None:
    torch.manual_seed(0)

    tp_axis = 0
    h_axis = 1 - tp_axis

    torch_model = reference.AutoencoderKLFlux2.from_pretrained("black-forest-labs/FLUX.2-dev", subfolder="vae")
    assert isinstance(torch_model, reference.AutoencoderKLFlux2)
    torch_model.eval()

    ccl_manager = CCLManager(mesh_device, topology=ttnn.Topology.Linear)
    vae_parallel_config = Flux2VaeParallelConfig.from_axes(mesh_device, tp_axis=tp_axis, h_axis=h_axis, w_axis=None)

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
    tt_image = tensor.from_torch(
        image.permute(0, 2, 3, 1),
        device=mesh_device,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        mesh_axes=[None, h_mesh_axis, None, None],
    )
    tt_out = tt_model.forward(tt_image)
    ttnn.synchronize_device(mesh_device)

    tt_out_torch = tensor.to_torch(tt_out).permute(0, 3, 1, 2)  # [B, C, H / 8, W / 8]
    assert_quality(torch_output, tt_out_torch, pcc=0.999, relative_rmse=0.03)
