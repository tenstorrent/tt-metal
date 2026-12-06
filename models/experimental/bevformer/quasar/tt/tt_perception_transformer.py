# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""TTNN port of the BEV half of BEVFormer's ``PerceptionTransformer``
(``reference/perception_transformer.py``): FPN levels and BEV queries in, the frame's BEV out.

What changes from frame to frame and comes from the host, the cameras' projections, the CAN
bus, the ego shift and the previous BEV's rotation, is prepared by
:meth:`TTPerceptionTransformer.prepare_frame` into a :class:`PerceptionFrame` whose device
buffers are allocated once and refilled in place. It also projects the cameras and queues the
readback of their visible counts, which size the spatial cross-attention's plan: ahead of the
backbone, they are back before the encoder needs them. The plan's sizes follow what the cameras
see, so a traced caller (``tt_bevformer_trace``) refills the frame with
:meth:`TTPerceptionTransformer.refill_frame`, reads the counts between traces and hands the
encoder the plan it builds on the frame's ``cameras``.

The previous BEV's rotation is nearest-neighbour, so it moves whole cells: the host rotates an
image of cell indices with the reference's own ``rotate``, and the device gathers the previous
BEV's rows by them, which picks exactly the cells the reference picks. Cells rotated in from
outside the grid are zeroed by a mask.
"""

from dataclasses import dataclass
from typing import Optional

import torch
import ttnn
from models.experimental.bevformer.quasar.tt.tt_host_fallback import qttnn
from torchvision.transforms.functional import rotate

from models.experimental.bevformer.quasar.model_config import CAN_BUS_DIMS, GRID_DTYPE
from models.experimental.bevformer.quasar.tt.model_preprocessing import bev_grid_length, ego_shift
from models.experimental.bevformer.quasar.tt.tt_common import grid_linear, layer_norm, signpost
from models.experimental.bevformer.quasar.tt.tt_encoder import CameraProjection, TTBEVFormerEncoder


@dataclass
class PerceptionFrame:
    """One frame's host-derived inputs, on device. Refilling it keeps every buffer's shape and
    address.

    Attributes:
        img_metas: The frame's per-sample metas, one per sample of the batch.
        projection: ``(bs, num_cams, 9, width)`` float32, the cameras' projections as rows that
            weigh the encoder's reference grid (``tt_point_sampling_3d_2d.camera_rows``).
        can_bus: ``(bs, 1, CAN_BUS_DIMS)`` bfloat16, the relative CAN bus.
        shift: ``(bs, 1, 1, 2)`` float32 ROW_MAJOR, the ego translation in BEV-grid fractions.
        rotation_index: ``(1, 1, 1, bs * num_query)`` uint32 ROW_MAJOR, the stacked previous-BEV row each
            cell takes.
        rotation_mask: ``(bs, num_query, 1)`` bfloat16, zero where the cell rotated in from
            outside the grid.
        cameras: The encoder's grid projected through ``projection`` and the cameras' visibility. Not
            a buffer: each preparation replaces it with the new frame's tensors.
    """

    img_metas: list
    projection: ttnn.Tensor
    can_bus: ttnn.Tensor
    shift: ttnn.Tensor
    rotation_index: ttnn.Tensor
    rotation_mask: ttnn.Tensor
    cameras: Optional[CameraProjection] = None


@dataclass
class HostFrame:
    """A :class:`PerceptionFrame`'s buffers as ttnn host tensors, by field name, with the metas
    they were derived from."""

    img_metas: list
    tensors: dict


def rotation_gather(img_metas, bev_h, bev_w, rotate_center):
    """Host ``(index, mask)`` for :class:`PerceptionFrame`: sample ``b``'s cell ``q`` takes stacked
    row ``index[..., b * num_query + q]`` of the previous BEV, or zero where ``mask`` is zero."""
    num_query = bev_h * bev_w
    # One-based so the zero ``rotate`` fills in marks outside; float32 holds these indices exactly.
    cells = torch.arange(1, num_query + 1, dtype=torch.float32).view(1, bev_h, bev_w)
    indices, masks = [], []
    for b, meta in enumerate(img_metas):
        source = rotate(cells, float(meta["can_bus"][-1]), center=list(rotate_center)).flatten().long()
        indices.append((source - 1).clamp(min=0) + b * num_query)
        masks.append((source > 0).float())
    return torch.cat(indices).view(1, 1, 1, -1), torch.stack(masks).unsqueeze(-1)


class TTPerceptionTransformer:
    """The encoder and its glue over a ``(bev_h, bev_w)`` grid and FPN levels of ``spatial_shapes``."""

    def __init__(self, params, device, *, bev_h, bev_w, spatial_shapes):
        """``params`` from ``model_preprocessing.create_perception_transformer_parameters``;
        ``spatial_shapes`` the FPN levels as (h, w)."""
        self.params = params
        self.device = device
        self.bev_h, self.bev_w = bev_h, bev_w
        self.embed_dims = params.config.embed_dims
        self.num_cams = params.config.num_cams
        self.rotate_center = params.config.rotate_center
        self.spatial_shapes = [tuple(int(v) for v in shape) for shape in spatial_shapes]
        self.encoder = TTBEVFormerEncoder(
            device,
            params.encoder,
            **vars(params.encoder.config),
            bev_h=bev_h,
            bev_w=bev_w,
            spatial_shapes=self.spatial_shapes,
        )

    def host_frame(self, img_metas) -> "HostFrame":
        """The frame's buffers as ttnn host tensors: host work only, no device calls, so a host
        thread can prepare them ahead of :meth:`refill_frame`."""
        return HostFrame(
            img_metas=img_metas,
            tensors={
                name: ttnn.from_torch(tensor, dtype=dtype, layout=layout)
                for name, (tensor, dtype, layout) in self._host_frame_specs(img_metas).items()
            },
        )

    def _host_frame_specs(self, img_metas):
        can_bus = torch.tensor([[list(map(float, meta["can_bus"]))] for meta in img_metas])
        assert can_bus.shape[-1] == CAN_BUS_DIMS, f"can_bus has {can_bus.shape[-1]} values, expected {CAN_BUS_DIMS}"
        grid_length = bev_grid_length(self.encoder.pc_range, self.bev_h, self.bev_w)
        shift = ego_shift(img_metas, self.bev_h, self.bev_w, grid_length).view(len(img_metas), 1, 1, 2)
        rotation_index, rotation_mask = rotation_gather(img_metas, self.bev_h, self.bev_w, self.rotate_center)
        projection = self.encoder.projection_rows(img_metas)
        return dict(
            # float32: in bfloat16 the projection moves the points by several pixels on average.
            projection=(projection, ttnn.float32, ttnn.TILE_LAYOUT),
            can_bus=(can_bus, ttnn.bfloat16, ttnn.TILE_LAYOUT),
            shift=(shift, GRID_DTYPE, ttnn.ROW_MAJOR_LAYOUT),
            rotation_index=(rotation_index, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT),
            rotation_mask=(rotation_mask, ttnn.bfloat16, ttnn.TILE_LAYOUT),
        )

    def prepare_frame(self, img_metas, frame=None):
        """This frame's :class:`PerceptionFrame` from ``img_metas`` (per sample ``lidar2img``,
        ``img_shape`` and the relative ``can_bus``): :meth:`refill_frame`, then the cameras'
        projection with their counts' readback queued."""
        frame = self.refill_frame(img_metas, frame)
        frame.cameras = self.encoder.project_cameras(img_metas, frame.projection)
        return frame

    def refill_frame(self, img_metas, frame=None, host_frame=None):
        """The frame's host-derived buffers only, without projecting the cameras: ``host_frame``,
        the frame's :meth:`host_frame`, or made here when None. Without ``frame``, a new one; with
        ``frame``, refilled in place for a frame of the same batch size."""
        if host_frame is None:
            host_frame = self.host_frame(img_metas)
        if host_frame.img_metas is not img_metas:
            raise ValueError("host_frame was prepared from other metas than this frame's")
        if frame is None:
            return PerceptionFrame(
                img_metas=img_metas,
                **{name: qttnn.to_device(tensor, self.device) for name, tensor in host_frame.tensors.items()},
            )
        frame.img_metas = img_metas
        for name, tensor in host_frame.tensors.items():
            buffer = getattr(frame, name)
            assert tuple(buffer.shape) == tuple(
                tensor.shape
            ), f"{name}: the frame holds {tuple(buffer.shape)}, not {tuple(tensor.shape)}; prepare a new frame"
            ttnn.copy_host_to_device_tensor(tensor, buffer)
        return frame

    def camera_features(self, mlvl_feats, bs):
        """``mlvl_feats`` per level ``(1, 1, bs * num_cams * h * w, C)``, as the FPN emits them ->
        ``(bs * num_cams, num_keys, C)`` with the camera and level embeddings added."""
        levels = []
        for (h, w), feat, embeds in zip(self.spatial_shapes, mlvl_feats, self.params.level_cams_embeds):
            # TTFPN emits every level bfloat16 and interleaved in DRAM, where the per-camera split
            # is a reshape, free in ROW_MAJOR.
            assert feat.dtype == ttnn.bfloat16 and not feat.is_sharded(), f"{feat.dtype} {feat.memory_config()}"
            feat = qttnn.reshape(
                qttnn.to_layout(feat, ttnn.ROW_MAJOR_LAYOUT),
                (bs, self.num_cams, h * w, self.embed_dims),
            )
            feat = qttnn.add(qttnn.to_layout(feat, ttnn.TILE_LAYOUT), embeds)
            levels.append(qttnn.reshape(feat, (bs * self.num_cams, h * w, self.embed_dims)))
        return qttnn.concat(levels, dim=1)

    def rotate_prev_bev(self, prev_bev, frame):
        """``prev_bev`` ``(bs, num_query, C)`` rotated per sample by the frame's heading change."""
        bs, num_query, embed_dims = prev_bev.shape
        rows = qttnn.reshape(qttnn.to_layout(prev_bev, ttnn.ROW_MAJOR_LAYOUT), (1, 1, bs * num_query, embed_dims))
        rotated = qttnn.embedding(frame.rotation_index, rows, layout=ttnn.TILE_LAYOUT)
        return qttnn.multiply(qttnn.reshape(rotated, (bs, num_query, embed_dims)), frame.rotation_mask)

    def __call__(self, mlvl_feats, bev_queries, bev_pos, frame, prev_bev=None):
        """``mlvl_feats`` the FPN levels (see :meth:`camera_features`); ``bev_queries``
        ``(1, num_query, C)``, shared by the batch; ``bev_pos`` ``(bs, num_query, C)``; ``frame`` from
        :meth:`prepare_frame`; ``prev_bev`` the previous frame's ``(bs, num_query, C)`` BEV or None.
        Returns this frame's BEV, ``(bs, num_query, C)``."""
        signpost(header="TTNN PerceptionTransformer Forward Start")
        bs = len(frame.img_metas)
        mlp = self.params.can_bus_mlp
        can_bus = grid_linear(frame.can_bus, mlp.linear1.weight, bias=mlp.linear1.bias, activation="relu")
        can_bus = grid_linear(can_bus, mlp.linear2.weight, bias=mlp.linear2.bias, activation="relu")
        can_bus = layer_norm(can_bus, mlp.norm)
        bev_queries = qttnn.add(bev_queries, can_bus)
        # The encoder takes the cameras' features batch-first, (bs, num_cams, num_keys, C), as its
        # spatial cross-attention reads them; splitting the leading dim of a TILE tensor is a view.
        value = self.camera_features(mlvl_feats, bs)
        value = qttnn.reshape(value, (bs, self.num_cams, value.shape[1], self.embed_dims))
        shift = None
        if prev_bev is not None:
            # As upstream's encoder: the rotated previous BEV paired with the encoder's input
            # queries, which every layer's self-attention samples, and its points ego-shifted.
            prev_bev = self.rotate_prev_bev(prev_bev, frame)
            prev_bev = qttnn.concat([qttnn.unsqueeze(prev_bev, 1), qttnn.unsqueeze(bev_queries, 1)], dim=1)
            prev_bev = qttnn.reshape(prev_bev, (bs * 2, -1, self.embed_dims))
            shift = frame.shift
        bev_embed = self.encoder(
            bev_queries,
            value=value,
            bev_pos=bev_pos,
            prev_bev=prev_bev,
            shift=shift,
            cameras=frame.cameras,
        )
        ttnn.deallocate(value)
        signpost(header="TTNN PerceptionTransformer Forward End")
        return bev_embed
