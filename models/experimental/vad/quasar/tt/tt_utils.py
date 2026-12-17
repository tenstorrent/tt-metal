# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import ttnn
from models.experimental.vad.quasar.tt.tt_host_fallback import index, qttnn
from models.experimental.vad.quasar.tt.matmul_helpers import linear_flatten_batch


def grouped_softmax(logits, group_size):
    """Softmax over each group of group_size columns of TILE logits (..., num_groups * group_size).

    Each group gets its own row so other groups' logits cannot change its distribution.
    """
    grouped = qttnn.reshape(logits, (-1, group_size), memory_config=ttnn.DRAM_MEMORY_CONFIG)
    # softmax's additive -inf pad mask cannot clear NaN or +inf left in the tile padding.
    grouped = qttnn.fill_implicit_tile_padding(grouped, 0.0)
    weights = qttnn.softmax(grouped, dim=-1, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    return qttnn.reshape(weights, logits.shape)


def heads_packed_offsets(rows, num_heads):
    """Row-major sampling offsets (bs, Q, num_heads * L*P*2) as the fused op reads them: as they are
    when each head's values fill whole alignment units of the buffer, else a page per head."""
    per_head = rows.shape[-1] // num_heads
    in_l1 = rows.memory_config().buffer_type == ttnn.BufferType.L1
    device = rows.device()
    alignment = ttnn.get_l1_alignment(device) if in_l1 else ttnn.get_dram_alignment(device)
    if (per_head * rows.element_size()) % alignment == 0:
        return rows
    return qttnn.reshape(rows, (rows.shape[0], rows.shape[1], num_heads, per_head))


def msda_operands(query, params, num_heads, samples_per_group):
    """The fused op's sampling offsets and attention weights from TILE query (bs, Q, C).

    The offsets stay raw, in feature-map pixels: the op scales them per level and adds them to
    the reference points in float32. The softmax runs over each group of samples_per_group
    attention logits, the (level, point) samples one head reads from one map.
    """
    bs, num_queries, _ = query.shape
    sampling_offsets = linear_flatten_batch(query, params.sampling_offsets.weight, bias=params.sampling_offsets.bias)
    sampling_offsets = heads_packed_offsets(
        qttnn.to_layout(sampling_offsets, ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG), num_heads
    )
    attention_weights = linear_flatten_batch(query, params.attention_weights.weight, bias=params.attention_weights.bias)
    num_samples = attention_weights.shape[-1] // num_heads
    attention_weights = grouped_softmax(attention_weights, samples_per_group)
    attention_weights = qttnn.reshape(
        qttnn.to_layout(attention_weights, ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG),
        (bs, num_queries, num_heads, num_samples),
    )
    return sampling_offsets, attention_weights


def fused_msda(
    value,
    reference_points,
    sampling_offsets,
    attention_weights,
    spatial_shapes_hw,
    reference_mode,
    num_valid_queries_tensor,
):
    """Multi-scale deformable attention as one device op, sampling locations formed in float32.

    value (bs, S, C) is the projected value; reference_points (bs, Q, R, 2) in [0, 1]. Returns
    (bs, Q, C) ROW_MAJOR with the heads concatenated. num_valid_queries_tensor, a (bs,) uint32
    device tensor, gives how many rows of each batch are computed; the rest are left unwritten.
    Given the counts on device, the op passes each core only its index instead of every tile it
    runs, so its runtime args stay within the limit on small grids.
    """
    value = qttnn.to_layout(value, ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    reference_points = qttnn.to_layout(reference_points, ttnn.ROW_MAJOR_LAYOUT)
    if reference_points.dtype != ttnn.float32:
        reference_points = qttnn.typecast(reference_points, ttnn.float32)
    return qttnn.fused_msda_from_offsets(
        value,
        reference_points,
        sampling_offsets,
        attention_weights,
        [(int(h), int(w)) for h, w in spatial_shapes_hw],
        reference_mode=reference_mode,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        num_valid_queries_tensor=num_valid_queries_tensor,
    )


class QueryCounts:
    """fused_msda's (bs,) count tensors for attentions that compute every query, one per shape.

    Built on a module's first forward and reused after it, since creating a uint32 tensor uploads it
    from the host.
    """

    def __init__(self):
        self._counts = {}

    def __call__(self, device, bs, num_queries):
        key = (bs, num_queries)
        if key not in self._counts:
            self._counts[key] = qttnn.full(
                (bs,), num_queries, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device
            )
        return self._counts[key]


def inverse_sigmoid(x, eps: float = 1e-5):
    x = qttnn.to_layout(x, layout=ttnn.TILE_LAYOUT)
    x = qttnn.clamp(x, min=0, max=1)
    x1 = qttnn.clamp(x, min=eps)
    # `1 - x` computed as a scalar reverse-subtract instead of materialising a
    # `ttnn.ones` tensor: ttnn.ones does a host->device fill that is forbidden
    # inside Metal-Trace capture. ttnn.rsub(x, 1.0) == 1.0 - x, device-only.
    x_temp = qttnn.rsub(x, 1.0)
    x2 = qttnn.clamp(x_temp, min=eps)
    return qttnn.log(qttnn.div(x1, x2))


def bbox_xyxy_to_cxcywh(bbox):
    bbox = qttnn.unsqueeze(bbox, 0)
    bbox = qttnn.to_layout(bbox, layout=ttnn.ROW_MAJOR_LAYOUT)
    x1, y1, x2, y2 = qttnn.split(bbox, (1, 1, 1, 1), 2)
    bbox_new = [
        qttnn.div(qttnn.add(x1, x2), 2),
        qttnn.div(qttnn.add(y1, y2), 2),
        qttnn.subtract(x2, x1),
        qttnn.subtract(y2, y1),
    ]
    return qttnn.concat(bbox_new, dim=-1)


def bbox_cxcywh_to_xyxy(bbox):
    cx, cy, w, h = qttnn.split(bbox, (1, 1, 1, 1), dim=-1)

    bbox_new = [
        qttnn.mul(qttnn.subtract(cx, 0.5), w),
        qttnn.mul(qttnn.subtract(cy, 0.5), h),
        qttnn.mul(qttnn.add(cx, 0.5), w),
        qttnn.mul(qttnn.add(cy, 0.5), h),
    ]
    return qttnn.concat(bbox_new, dim=-1)


def tt_denormalize_2d_bbox(bboxes, pc_range):
    bboxes = bbox_cxcywh_to_xyxy(bboxes)

    bboxes_reshaped = qttnn.reshape(bboxes, (bboxes.shape[0], 2, 2))
    bboxes_even = qttnn.add(qttnn.multiply(index(bboxes_reshaped)[..., 0], pc_range[3] - pc_range[0]), pc_range[0])
    bboxex_odd = qttnn.add(qttnn.multiply(index(bboxes_reshaped)[..., 1], pc_range[4] - pc_range[1]), pc_range[1])

    bboxes_combined = qttnn.stack([bboxes_even, bboxex_odd], dim=-1)
    bboxes = qttnn.reshape(bboxes_combined, [bboxes.shape[0], -1])

    return bboxes


def tt_denormalize_2d_pts(pts, pc_range):
    new_pts = pts.clone()
    new_pts_slice1 = index(new_pts)[..., 0:1]
    new_pts_slice2 = index(new_pts)[..., 1:2]
    new_pts_slice1 = qttnn.add(qttnn.multiply(index(pts)[..., 0:1], pc_range[3] - pc_range[0]), pc_range[0])
    new_pts_slice2 = qttnn.add(qttnn.multiply(index(pts)[..., 1:2], pc_range[4] - pc_range[1]), pc_range[1])
    new_pts = qttnn.concat([new_pts_slice1, new_pts_slice2], dim=-1)
    return new_pts
