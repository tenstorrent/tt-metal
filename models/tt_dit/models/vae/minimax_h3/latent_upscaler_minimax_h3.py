# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The learned latent upscaler of the two-pass workflow (the 2D conv file) on the mesh.

The net: conv_in, 12 residual blocks at the input size, one bilinear resize of the 640-channel features, 12 blocks at
the target size, norm, SiLU, conv_out; after every second block a 5-frame conv mixes neighbouring frames. Frames are
spread over mesh axis 1 and rows over mesh axis 0, so a chip holds ``(1, T/8, H/4, W, C)`` and takes only a thin halo
from its neighbours: one row for a 3x3 conv, two frames for the conv over frames. The scale embedding is a constant
of the request's sizes, so it is folded into each block's second norm, and the depthwise and 1x1x1 convs over frames
into one dense 5x1x1 conv.

A clip has 5n+2 latent frames, which rarely split over the mesh columns: its last frame is repeated up to the next
multiple of them, the padding frames are zeroed wherever frames mix (the input of each conv over frames, where the
file's net pads with zeros too) and cropped from the result, so the clip's own frames come out as without padding.

An input height that does not split over the mesh rows (30 rows before 1024x768) stays whole on every chip of a mesh
column up to the resize: its convs pad the rows themselves, its norms count one chip's rows, and the resize gives each
chip its own share of the target's rows. So does a target height that does not split (42 rows, 1536x672), with zero rows
below its last one: the norms neither count nor fill them, so each conv sees the zeros it pads the frame with.

Every buffer read after the call that made it is allocated when the net is built, which the pipeline does before it
captures a trace: a trace's replay may overwrite a buffer allocated after its capture. Nothing in those buffers depends
on the sizes, so one net serves every request; a new scale rewrites the second norms in place.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

import ttnn

from ....layers.module import Module, ModuleList, Parameter
from ....parallel.manager import CCLManager
from ....utils.tensor import local_device_to_torch
from .encoder_minimax_h3 import MiniMaxH3DistributedFrameGroupNorm

CHANNELS = 640
NORM_EPS = 1e-5  # the file's GroupNorm(32, C) default; the H3 VAE's own norms use 1e-6
DTYPE = ttnn.bfloat16
BLOCKING = (64, 128, 1, 8, 4)  # C_in, C_out, T, H, W blocks of a 640 -> 640 conv
FAST_BLOCKING = (128, 128, 1, 4, 8)  # the same conv at the target size
IN_BLOCKING, OUT_BLOCKING = (32, 128, 1, 8, 4), (640, 32, 1, 8, 8)  # conv_in, conv_out
OCTAVES = 16  # of the scale embedding
BLOCKS = 12  # residual blocks a size
LATENT_CHANNELS, PADDED_CHANNELS = 24, 32  # conv3d takes channels in 32s: the latent travels with 8 zero channels
FRAME_AXIS = 2  # of a latent (1, C, T, h, w)
# Every residual block's prefix: (the file's, ours).
BLOCK_KEYS = [(f"resizer.{s}_blocks.{i}.", f"{s}_blocks.{i}.") for s in ("in", "out") for i in range(BLOCKS)]


def bilinear(n_out: int, n_in: int, halo: int = 0) -> torch.Tensor:
    """``F.interpolate(mode="bilinear")`` along one axis as a matrix ``[n_out, n_in + 2 * halo]``.

    With ``halo=1`` the sizes are one chip's share and the columns its rows between one halo row a side. The same
    matrix then serves every chip: the neighbour's row, or the replicated edge row, stands where the clamp would.
    """
    src = ((torch.arange(n_out, dtype=torch.float64) + 0.5) * n_in / n_out - 0.5).clamp(min=-halo) + halo
    low = src.floor().long()
    matrix = torch.zeros(n_out, n_in + 2 * halo, dtype=torch.float64)
    matrix.scatter_add_(1, low[:, None], (1 - (src - low))[:, None])
    matrix.scatter_add_(1, (low + 1).clamp(max=n_in + 2 * halo - 1)[:, None], (src - low)[:, None])
    return matrix.float()


def share_rows(matrix: torch.Tensor, chips: int) -> torch.Tensor:
    """The rows of a resize matrix as `chips` equal shares, zero rows filling the last: ``[chips, rows, n_in]``."""
    return F.pad(matrix, (0, 0, 0, -len(matrix) % chips)).reshape(chips, -1, matrix.shape[1])


def chip_shapes(frames: int, height: int, width: int, size, mesh_shape):
    """A chip's ``(T, H, W)`` at the input and at the target size, and whether the input rows stay whole on a chip.
    Frames that do not fill the mesh columns count as padded up to them (`pad_frames`), and so do the target's rows."""
    rows, cols = mesh_shape
    whole = height % rows != 0 or size[0] % rows != 0
    per_chip = -(-frames // cols)
    low = (per_chip, height if whole else height // rows, width)
    return low, (per_chip, -(-size[0] // rows), size[1]), whole


def pad_frames(latent: torch.Tensor, cols: int):
    """The latent ``(1, C, T, h, w)`` with its last frame repeated up to a multiple of `cols` frames, and which frames
    are the clip's own (None when none was added)."""
    frames = latent.shape[FRAME_AXIS]
    pad = -frames % cols
    if not pad:
        return latent, None
    padded = torch.cat([latent, latent[:, :, -1:].expand(-1, -1, pad, -1, -1)], dim=FRAME_AXIS)
    return padded, torch.arange(frames + pad) < frames


def fold_state(file_state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """The file's weights as this module's state: the two convs over frames as one, the end convs padded to 32
    latent channels. The blocks' second norms are the file's here; ``scale_norms`` gives them a request's scale."""
    sd = {k.removeprefix("upscaler."): v.float() for k, v in file_state.items()}
    names = {"norm1": "in_layers.0", "conv1": "in_layers.2", "norm2": "out_norm", "conv2": "out_layers.2"}
    out = {}
    for theirs, ours in BLOCK_KEYS:
        for name, source in names.items():
            weight = sd[f"{theirs}{source}.weight"]
            out[f"{ours}{name}.weight"] = weight[:, :, None] if weight.ndim == 4 else weight
            out[f"{ours}{name}.bias"] = sd[f"{theirs}{source}.bias"]
    for i, ours in enumerate(("in_temporal.", "out_temporal.")):
        p = f"temporal_blocks.{i}."
        point, depth = sd[p + "pwconv.weight"][:, :, 0, 0, 0], sd[p + "dwconv.weight"][:, 0, :, 0, 0]
        out[ours + "norm.weight"], out[ours + "norm.bias"] = sd[p + "norm.weight"], sd[p + "norm.bias"]
        out[ours + "conv.weight"] = (point[:, :, None] * depth[None])[..., None, None]
        out[ours + "conv.bias"] = point @ sd[p + "dwconv.bias"] + sd[p + "pwconv.bias"]
    pad = PADDED_CHANNELS - LATENT_CHANNELS
    out["conv_in.weight"] = F.pad(sd["resizer.conv_in.weight"], (0, 0, 0, 0, 0, pad))[:, :, None]
    out["conv_in.bias"] = sd["resizer.conv_in.bias"]
    out["norm_out.weight"], out["norm_out.bias"] = sd["resizer.norm_out.weight"], sd["resizer.norm_out.bias"]
    out["conv_out.weight"] = F.pad(sd["resizer.conv_out.weight"], (0, 0, 0, 0, 0, 0, 0, pad))[:, :, None]
    out["conv_out.bias"] = F.pad(sd["resizer.conv_out.bias"], (0, pad))
    return out


def scale_norms(file_state: dict[str, torch.Tensor], scale_h: float, scale_w: float) -> dict[str, torch.Tensor]:
    """Every block's second norm with the scale embedding folded in: the embedding (sin and cos of the two scales
    and of tier - 1 = 0 at 16 octaves, then two linears) only scales and shifts that norm's output."""
    sd = {k.removeprefix("upscaler."): v.float() for k, v in file_state.items()}

    def linear(x, name):
        return F.linear(x, sd[name + ".weight"], sd[name + ".bias"])

    octaves = 2.0 ** torch.arange(OCTAVES)
    emb = torch.cat([fn(s * octaves) for s in (scale_h, scale_w, 0.0) for fn in (torch.sin, torch.cos)])
    emb = F.silu(linear(F.silu(linear(emb, "resizer.embed.linear.0")), "resizer.embed.linear.2"))
    out = {}
    for theirs, ours in BLOCK_KEYS:
        scale, shift = linear(emb, theirs + "emb_layers.1").chunk(2)
        out[ours + "norm2.weight"] = sd[theirs + "out_norm.weight"] * (1 + scale)
        out[ours + "norm2.bias"] = sd[theirs + "out_norm.bias"] * (1 + scale) + shift
    return out


def _halo(ccl_manager, x: ttnn.Tensor, dim: int, mesh_axis: int, pad: int, mode: str) -> ttnn.Tensor:
    """``pad`` slices of dim ``dim`` from each neighbour along ``mesh_axis``; ``mode`` fills the frame's own edge."""
    sems = [ccl_manager.get_np_ping_pong_semaphore(mesh_axis)]
    pads = {"dims": [dim], "pad_left": [pad], "pad_right": [pad], "padding_mode": mode, "axes": [mesh_axis]}
    return ccl_manager.neighbor_pad(x, neighbor_sems=sems, num_links=[1], **pads)


class ZeroPadConv(Module):
    """``conv3d`` with zero padding at the frame's edge and a halo from the neighbour chips inside it.

    Kernel ``(1, 3, 3)`` takes one row from the row neighbours (mesh axis 0); kernel ``(5, 1, 1)`` two frames from
    the column neighbours (mesh axis 1). Columns are whole on a chip, so the conv pads them itself, and so it does
    the rows while ``whole_rows`` is set.
    """

    def __init__(self, c_in, c_out, kernel, *, mesh_device, ccl_manager, blocking=BLOCKING):
        super().__init__()
        self.kernel, self.c_out, self.whole_rows = tuple(kernel), c_out, False
        self.mesh_device, self.ccl_manager = mesh_device, ccl_manager
        blocks = dict(zip(("C_in_block", "C_out_block", "T_out_block", "H_out_block", "W_out_block"), blocking))
        grid = mesh_device.compute_with_storage_grid_size()
        self.config = ttnn.Conv3dConfig(
            weights_dtype=DTYPE, output_layout=ttnn.ROW_MAJOR_LAYOUT, compute_with_storage_grid_size=grid, **blocks
        )
        self.compute = ttnn.init_device_compute_kernel_config(
            mesh_device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi2,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=False,
        )
        rows = math.prod(self.kernel) * c_in
        self.weight = Parameter(total_shape=[rows, c_out], device=mesh_device, pad_value=0, dtype=DTYPE)
        self.bias = Parameter(total_shape=[1, c_out], device=mesh_device, pad_value=0, dtype=DTYPE)

    def _prepare_torch_state(self, state: dict[str, torch.Tensor]) -> None:
        weight = ttnn.from_torch(state["weight"], dtype=DTYPE, pad_value=0)
        prepared = ttnn.experimental.prepare_conv3d_weights(
            weight_tensor=weight, C_in_block=self.config.C_in_block, device=self.mesh_device
        )
        state["weight"] = local_device_to_torch(prepared)
        state["bias"] = state["bias"].reshape(1, -1)

    def forward(self, x: ttnn.Tensor) -> ttnn.Tensor:
        dim, axis, pad = (1, 1, self.kernel[0] // 2) if self.kernel[0] > 1 else (2, 0, self.kernel[1] // 2)
        own_rows = self.kernel[1] // 2 if self.whole_rows else 0
        return ttnn.experimental.conv3d(
            input_tensor=x if own_rows else _halo(self.ccl_manager, x, dim, axis, pad, "zeros"),
            weight_tensor=self.weight.data,
            bias_tensor=self.bias.data,
            config=self.config,
            output_channels=self.c_out,
            kernel_size=self.kernel,
            stride=(1, 1, 1),
            padding=(0, own_rows, self.kernel[2] // 2),
            padding_mode="zeros",
            dtype=DTYPE,
            compute_kernel_config=self.compute,
        )


class FrameNorm(MiniMaxH3DistributedFrameGroupNorm):
    """GroupNorm(32, 640) per frame over the rows of all four chips of a mesh column. Its buffers fit any size:
    ``bind`` sets a chip's (T, H, W) for the calls that follow, over how many chips a frame's rows are spread, how many
    rows the frame has and, where they do not fill the chips, ``own`` ``(1, 1, H * W, 1)``: one for them, else zero."""

    def __init__(self, *, mesh_device, ccl_manager, **_):
        rows = tuple(mesh_device.shape)[0]
        kw = {"mesh_device": mesh_device, "spatial_factor": rows, "cluster_axis": 0, "ccl_manager": ccl_manager}
        super().__init__(CHANNELS, num_frames=1, height=1, width=1, dtype=DTYPE, **kw)
        self.eps = NORM_EPS

    def bind(self, shape, chips, rows, own=None) -> None:
        self.num_frames, self.local_height, self.width = shape
        self.height, self.spatial_factor, self.own = shape[1], chips, own
        self.elements_per_group = CHANNELS // self.num_groups * rows * shape[2]


class Block(Module):
    """One residual block: norm, SiLU, conv 3x3, norm (the scale embedding folded in), SiLU, conv 3x3."""

    def __init__(self, **kw):
        super().__init__()
        self.norm1, self.conv1 = FrameNorm(**kw), ZeroPadConv(CHANNELS, CHANNELS, (1, 3, 3), **kw)
        self.norm2, self.conv2 = FrameNorm(**kw), ZeroPadConv(CHANNELS, CHANNELS, (1, 3, 3), **kw)

    def forward(self, x: ttnn.Tensor) -> ttnn.Tensor:
        h = self.conv1(self.norm1(x, fuse_silu=True))
        return ttnn.add(x, self.conv2(self.norm2(h, fuse_silu=True)))


class Temporal(Module):
    """The conv over frames: norm, SiLU, one dense 5x1x1 conv (the file's depthwise and 1x1x1 convs folded)."""

    def __init__(self, **kw):
        super().__init__()
        self.norm, self.conv = FrameNorm(**kw), ZeroPadConv(CHANNELS, CHANNELS, (5, 1, 1), **kw)

    def forward(self, x: ttnn.Tensor, keep: ttnn.Tensor | None = None) -> ttnn.Tensor:
        return ttnn.add(x, self.conv(self.norm(x, fuse_silu=True, keep=keep)))


class LatentUpscaler(Module):
    """The whole net. ``forward`` takes the normalised latent ``(1, 24, T, h, w)`` on the host and the target
    ``(H, W)`` and returns ``(1, 24, T, H, W)``."""

    def __init__(self, path, *, mesh_device):
        super().__init__()
        self.mesh_device, self._scale = mesh_device, None
        self.ccl_manager = CCLManager(mesh_device=mesh_device, topology=ttnn.Topology.Linear)
        kw = {"mesh_device": mesh_device, "ccl_manager": self.ccl_manager}
        self.conv_in = ZeroPadConv(PADDED_CHANNELS, CHANNELS, (1, 3, 3), blocking=IN_BLOCKING, **kw)
        self.in_blocks = ModuleList(Block(**kw) for _ in range(BLOCKS))
        self.in_temporal = Temporal(**kw)
        self.out_blocks = ModuleList(Block(blocking=FAST_BLOCKING, **kw) for _ in range(BLOCKS))
        self.out_temporal = Temporal(**kw)
        self.norm_out = FrameNorm(**kw)
        self.conv_out = ZeroPadConv(CHANNELS, PADDED_CHANNELS, (1, 3, 3), blocking=OUT_BLOCKING, **kw)
        self.matmul = ttnn.init_device_compute_kernel_config(
            mesh_device.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, packer_l1_acc=False
        )
        state = load_file(path)
        self.load_torch_state_dict(fold_state(state))
        self._scaling = {k: v for k, v in state.items() if "emb" in k or "out_norm" in k}  # what scale_norms reads

    def _a_mesh_row_each(self, value: torch.Tensor) -> ttnn.Tensor:
        """``value[i]`` on every chip of mesh row i."""
        mesh = self.mesh_device
        mapper = ttnn.ShardTensor2dMesh(mesh, dims=(0, None), mesh_shape=tuple(mesh.shape))
        return ttnn.from_torch(
            value.contiguous(), dtype=DTYPE, layout=ttnn.TILE_LAYOUT, device=mesh, mesh_mapper=mapper
        )

    def _replicated(self, value: torch.Tensor, dtype) -> ttnn.Tensor:
        mapper = ttnn.ReplicateTensorToMesh(self.mesh_device)
        return ttnn.from_torch(
            value.contiguous(), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=self.mesh_device, mesh_mapper=mapper
        )

    def _own_rows(self, high, target: int) -> ttnn.Tensor | None:
        """Which of a chip's rows at the target size are the frame's (`FrameNorm`), or None when all of them are."""
        chips, (_, rows, columns) = tuple(self.mesh_device.shape)[0], high
        if rows * chips == target:
            return None
        own = (torch.arange(rows * chips) < target).float().reshape(chips, 1, rows, 1).expand(-1, -1, -1, columns)
        return self._a_mesh_row_each(own.reshape(chips, 1, rows * columns, 1))

    def bind(self, low, high, size, scale, whole) -> None:
        """Set the norms and the input size's convs to a chip's sizes and rows and, at a new scale, write its
        embedding into the second norms' buffers."""
        rows = tuple(self.mesh_device.shape)[0]
        chips = 1 if whole else rows
        # a chip's (T, H, W), the chips a frame's rows are on, the frame's rows and which of a chip's are among them
        low, high = (low, chips, low[1] * chips), (high, rows, size[0], self._own_rows(high, size[0]))
        for bound, blocks, temporal in (
            (low, self.in_blocks, self.in_temporal),
            (high, self.out_blocks, self.out_temporal),
        ):
            for norm in (temporal.norm, *(n for block in blocks for n in (block.norm1, block.norm2))):
                norm.bind(*bound)
        self.norm_out.bind(*high)
        for conv in (self.conv_in, *(c for block in self.in_blocks for c in (block.conv1, block.conv2))):
            conv.whole_rows = whole
        if scale != self._scale:
            for name, value in scale_norms(self._scaling, *scale).items():
                blocks, i, _, field = name.split(".")
                buffer = getattr(getattr(self, blocks)[int(i)].norm2, field).data
                ttnn.copy(self._replicated(value.reshape(1, 1, 1, -1), buffer.get_dtype()), buffer)
            self._scale = scale

    def resize(self, x: ttnn.Tensor, low, high, size, whole) -> ttnn.Tensor:
        """The bilinear resize of the features as two matmuls: over rows (one halo row a side, or all of them
        ``whole`` on the chip, which then takes its own rows of the matrix), then over columns.
        The matrices are sent with each call: kept, they would be buffers allocated after a trace's capture."""
        (t, h, w), (_, rows, columns) = low, high
        if whole:
            chips = tuple(self.mesh_device.shape)[0]
            to_rows = share_rows(bilinear(size[0], h), chips)
            to_rows = self._a_mesh_row_each(to_rows[:, None].expand(-1, t, -1, -1))
        else:
            x = _halo(self.ccl_manager, x, 2, 0, 1, "replicate")
            to_rows = bilinear(rows, h, halo=1)
        passes = ((to_rows, (1, t, x.shape[2], w * CHANNELS)), (bilinear(columns, w), (1, t * rows, w, CHANNELS)))
        for matrix, shape in passes:
            if isinstance(matrix, torch.Tensor):
                matrix = self._replicated(matrix.expand(1, shape[1], *matrix.shape), DTYPE)
            x = ttnn.to_layout(ttnn.reshape(x, shape), ttnn.TILE_LAYOUT)
            x = ttnn.to_layout(ttnn.matmul(matrix, x, compute_kernel_config=self.matmul), ttnn.ROW_MAJOR_LAYOUT)
        return ttnn.reshape(x, (1, t, rows, columns, CHANNELS))

    def _stage(self, x: ttnn.Tensor, blocks, temporal, keep) -> ttnn.Tensor:
        for i, block in enumerate(blocks):
            x = block(x)
            x = temporal(x, keep) if i % 2 == 0 else x
        return x

    def forward(self, latent: torch.Tensor, size) -> torch.Tensor:
        mesh, (rows, cols) = self.mesh_device, tuple(self.mesh_device.shape)
        frames, height, width = latent.shape[2:]
        low, high, whole = chip_shapes(frames, height, width, size, (rows, cols))
        latent, keep = pad_frames(latent, cols)
        if keep is not None:  # sent with each call, as the resize matrices are; a chip takes its own frames' rows
            keep = keep.float().reshape(-1, 1, 1, 1).expand(-1, -1, -1, CHANNELS).contiguous()
            mapper = ttnn.ShardTensor2dMesh(mesh, dims=(None, 0), mesh_shape=(rows, cols))
            keep = ttnn.from_torch(keep, dtype=DTYPE, layout=ttnn.TILE_LAYOUT, device=mesh, mesh_mapper=mapper)
        self.bind(low, high, size, (size[0] / height, size[1] / width), whole)
        x = F.pad(latent[0].permute(1, 2, 3, 0).float(), (0, PADDED_CHANNELS - LATENT_CHANNELS))[None].contiguous()
        # rows over the rows of chips (whole: all of them on each), frames over the columns
        mapper = ttnn.ShardTensor2dMesh(mesh, dims=(None if whole else 2, 1), mesh_shape=(rows, cols))
        x = ttnn.from_torch(x, dtype=DTYPE, device=mesh, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=mapper)
        x = self._stage(self.conv_in(x), self.in_blocks, self.in_temporal, keep)
        x = self._stage(self.resize(x, low, high, size, whole), self.out_blocks, self.out_temporal, keep)
        out = self.conv_out(self.norm_out(x, fuse_silu=True))
        composer = ttnn.ConcatMesh2dToTensor(mesh, mesh_shape=(rows, cols), dims=(2, 1))
        out = ttnn.to_torch(out, mesh_composer=composer)[0, :frames, : size[0], :, :LATENT_CHANNELS]
        return out.permute(3, 0, 1, 2)[None].float()
