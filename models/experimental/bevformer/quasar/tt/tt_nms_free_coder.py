# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""TTNN port of BEVFormer's NMS-free box coder, from UniAD's ``TtNMSFreeCoder``
(``models/experimental/uniad/tt/ttnn_nms_free_coder.py``).

The top-k selection, the box decoding, the ``post_center_range`` and ``score_threshold`` tests
and upstream ``BEVFormerHead.get_bboxes``' move of z to the box's bottom face run on device, on
fixed ``(bs, max_num)`` tensors, with the tests as a validity mask. Only dropping the invalid boxes
runs on host (:meth:`TTNMSFreeCoder.compact`): it leaves a data-dependent number
of boxes, and ttnn and trace shapes are fixed. With BEVFormer's configs, which set no score
threshold, it drops none: the head scales the centers into ``pc_range``, inside
``post_center_range``.
"""

import ttnn
from models.experimental.bevformer.quasar.tt.tt_host_fallback import qttnn
from models.experimental.bevformer.quasar.model_config import (
    BOX_CENTER,
    BOX_H,
    BOX_SIZE,
    BOX_VELOCITY,
    BOX_YAW,
    BOX_Z,
    CENTERS_FIRST,
    CODER_SEARCH_ROUNDS,
    CODE_COS,
    CODE_H,
    CODE_SIN,
    CODE_SIZE,
    CODE_VELOCITY,
    CODE_WL,
    CODE_XY,
    CODE_Z,
    MAX_NUM,
    NUM_CLASSES,
    POST_CENTER_RANGE,
    SCORE_DTYPE,
)
from models.experimental.bevformer.quasar.tt.tt_common import (
    activation_memory_config,
    device_constant,
    signpost,
)

# _gather_rows' padded row width, a whole tile.
_GATHER_WIDTH = ttnn.TILE_SIZE
# The search's thresholds per round: one tile row, as the round sums their pass flags along it.
_SEARCH_STEPS = ttnn.TILE_SIZE


def _gather_rows(table, rows, columns=None, compute_kernel_config=None):
    """Each sample's rows ``rows`` ``(bs, 1, 1, k)`` uint32 of the float32 ``table`` ``(bs, n,
    width)``, width at most ``_GATHER_WIDTH``, as ``(bs, k, width)`` float32, exactly.

    ttnn.embedding gathers whole rows in one pass, but only from a bfloat16 table. So the table
    goes as three bfloat16 parts, each the next 8 significant bits of its values, whose float32
    sum is the table again. Rows are padded to ``_GATHER_WIDTH``.

    ``columns``, a ``(_GATHER_WIDTH, W)`` bfloat16 0/1 matrix, rearranges the gathered columns:
    each part is multiplied by it, which with ``compute_kernel_config``'s HiFi4 and fp32
    accumulation copies bfloat16 values exactly, and the rows come out ``(bs, k, W)`` float32.
    Columns moved there need no slicing off a tile boundary, which ttnn runs through ROW_MAJOR."""
    if table.dtype != ttnn.float32:
        raise ValueError(f"the table must be float32, got {table.dtype}")
    bs, n, width = table.shape
    k = rows.shape[-1]
    # Whole tiles both ways, so turning the parts to ROW_MAJOR strips no padding.
    padded_n = -(-n // ttnn.TILE_SIZE) * ttnn.TILE_SIZE
    padded = qttnn.pad(
        qttnn.reshape(table, (bs, 1, n, width)),
        [(0, 0), (0, 0), (0, padded_n - n), (0, _GATHER_WIDTH - width)],
        0.0,
    )
    rows = qttnn.to_layout(rows, ttnn.ROW_MAJOR_LAYOUT)
    samples = []
    for b in range(bs):
        rest = padded if bs == 1 else padded[b : b + 1]
        sample_rows = rows if bs == 1 else rows[b : b + 1]
        out = None
        for i in range(3):
            part = qttnn.typecast(rest, ttnn.bfloat16)
            if i < 2:
                rest = qttnn.subtract(rest, qttnn.typecast(part, ttnn.float32))
            gathered = qttnn.embedding(sample_rows, qttnn.to_layout(part, ttnn.ROW_MAJOR_LAYOUT))
            gathered = qttnn.to_layout(gathered, ttnn.TILE_LAYOUT)
            if columns is None:
                gathered = qttnn.typecast(gathered, ttnn.float32)
            else:
                gathered = qttnn.matmul(
                    gathered,
                    columns,
                    dtype=ttnn.float32,
                    memory_config=ttnn.L1_MEMORY_CONFIG,
                    compute_kernel_config=compute_kernel_config,
                )
            out = gathered if out is None else qttnn.add(out, gathered)
        if columns is None:
            out = out[..., :width]
        samples.append(qttnn.reshape(out, (1, k, out.shape[-1])))
    out = samples[0] if bs == 1 else qttnn.concat(samples, dim=0, memory_config=ttnn.L1_MEMORY_CONFIG)
    return out


class TTNMSFreeCoder:
    """BEVFormer's NMS-free box coder with top-k and decoding on device; the arguments after
    ``device`` are the ones of ``reference.nms_free_coder.NMSFreeCoder`` that decoding reads."""

    def __init__(
        self,
        device,
        post_center_range=POST_CENTER_RANGE,
        max_num=MAX_NUM,
        score_threshold=None,
        num_classes=NUM_CLASSES,
    ):
        self.post_center_range = post_center_range
        # Upstream tests the threshold for truth, so 0.0 applies none.
        self.score_threshold = score_threshold or None
        # Upstream's fallback when no score passes the threshold: it lowers the threshold by 10%
        # at a time and stops at the first one some score reaches, or lets every score pass once
        # it drops below 0.01. The thresholds depend on score_threshold only, so they are
        # computed here, by upstream's own float arithmetic, and the 0.0 that ends them stands
        # for "every score passes", as sigmoid scores are never negative.
        self._fallback = []
        if self.score_threshold is not None:
            threshold = self.score_threshold
            while True:
                threshold *= 0.9
                if threshold < 0.01:
                    break
                self._fallback.append(threshold)
        self._fallback.append(0.0)
        # Uploaded here, so a trace may capture the coder's first call.
        self._fallback_tensor = device_constant(self._fallback, [1, len(self._fallback)], ttnn.float32, device)
        self.max_num = max_num
        self.num_classes = num_classes
        # The search's counts reach num_query * num_classes, which bfloat16 accumulation would
        # round; float32 holds them exactly. The decoding's column moves need it, and HiFi4, too.
        self._count_config = ttnn.init_device_compute_kernel_config(
            device.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True
        )
        # The 0/1 matrix _gather_rows moves the CENTERS_FIRST box code's channels with, row the
        # code channel, column its place: (cx, cy, cz, w, l, h, sin, vx, vy) in the first tile, w,
        # l and h before their exp and sin before the yaw's atan2, and cos in the second tile at
        # the sin's column, so atan2 pairs them element by element over whole tiles.
        codes = [*range(CODE_SIZE)]
        decoded = codes[CODE_XY] + codes[CODE_Z] + codes[CODE_WL] + codes[CODE_H] + codes[CODE_SIN]
        decoded += codes[CODE_VELOCITY]
        tile = ttnn.TILE_SIZE
        width = 2 * tile
        columns = [0.0] * (_GATHER_WIDTH * width)
        for column, code_channel in enumerate(decoded):
            columns[CENTERS_FIRST.index(code_channel) * width + column] = 1.0
        columns[CENTERS_FIRST.index(codes[CODE_COS][0]) * width + tile + BOX_YAW.start] = 1.0
        self._decode_columns = device_constant(columns, [_GATHER_WIDTH, width], ttnn.bfloat16, device)
        self._size_mask, self._yaw_mask = (
            device_constant(
                [float(c in range(channels.start, channels.stop)) for c in range(tile)],
                [1, 1, tile],
                ttnn.float32,
                device,
            )
            for channels in (BOX_SIZE, BOX_YAW)
        )
        # 1 .. _SEARCH_STEPS down dim 1: the search's thresholds, in steps of its bracket.
        self._search_steps = device_constant(
            [float(i) for i in range(1, _SEARCH_STEPS + 1)], [1, _SEARCH_STEPS, 1, 1], SCORE_DTYPE, device
        )
        # _sort_descending's tie order: an element ranks after the equal ones before it.
        padded_k = -(-max_num // ttnn.TILE_SIZE) * ttnn.TILE_SIZE
        self._earlier = device_constant(
            [float(j < i) for i in range(padded_k) for j in range(padded_k)],
            [1, 1, padded_k, padded_k],
            ttnn.float32,
            device,
        )

    def _kth_logit(self, logits):
        """The exact k-th largest of ``logits`` ``(bs, 1, 1, n)``, ``(bs, 1, 1, 1)`` float32. A
        bfloat16 top-k gives it rounded, the pivot, as rounding is monotonic. The k-th logit then
        lies in ``[low, low + 2 * half_width)`` around the pivot, and each round splits that bracket
        into ``_SEARCH_STEPS`` steps and keeps the step holding it. Of the thresholds
        ``low + i * step``, i = 1 .. ``_SEARCH_STEPS``, those with at least k logits at or above
        them come first, as the counts fall while i rises, and ``low`` moves up by their number of
        steps. The last threshold is the bracket's top, which never has k logits."""
        k = self.max_num
        bs = logits.shape[0]
        pivot, _ = qttnn.topk(qttnn.typecast(logits, ttnn.bfloat16), k=k, dim=-1)
        pivot = qttnn.typecast(pivot[..., k - 1 : k], SCORE_DTYPE)
        # Wider than the pivot's bfloat16 rounding step on either side; the floor covers a pivot of 0.
        half_width = qttnn.add(qttnn.multiply(qttnn.abs(pivot), 2.0**-6), 1e-30)
        low = qttnn.subtract(pivot, half_width)
        # The logits as whole tiles, (n / 32, 32), padded with -inf, which no threshold counts, and
        # the thresholds down dim 1: a round's count reduces one such tile block per threshold,
        # and the blocks spread over the cores.
        n = logits.shape[-1]
        tile_area = ttnn.TILE_SIZE * ttnn.TILE_SIZE
        padded_n = -(-n // tile_area) * tile_area
        logits = qttnn.pad(logits, [(0, 0), (0, 0), (0, 0), (0, padded_n - n)], float("-inf"))
        logits = qttnn.reshape(logits, (bs, 1, padded_n // ttnn.TILE_SIZE, ttnn.TILE_SIZE))
        for round_ in range(CODER_SEARCH_ROUNDS):
            # The bracket is 2 * half_width and each round divides it by _SEARCH_STEPS, a power of
            # two, so the steps are exact.
            step = qttnn.multiply(half_width, 2.0 / _SEARCH_STEPS ** (round_ + 1))
            thresholds = qttnn.add(low, qttnn.multiply(step, self._search_steps))
            count = qttnn.sum(
                qttnn.ge(logits, thresholds),
                dim=[-2, -1],
                keepdim=True,
                compute_kernel_config=self._count_config,
            )
            # The counts fall as the thresholds rise, so the thresholds with enough logits come first.
            # Summed along the last dim, one tile row: summing down dim 1 would first fill the
            # padding of every (1, 1) tile there.
            passed = qttnn.reshape(qttnn.ge(count, float(k)), (bs, 1, 1, _SEARCH_STEPS))
            passed = qttnn.sum(passed, dim=-1, keepdim=True, compute_kernel_config=self._count_config)
            low = qttnn.add(low, qttnn.multiply(step, passed))
        return low

    def _sort_descending(self, values, indexes):
        """``values`` ``(bs, 1, 1, k)`` float32 and their ``indexes`` uint32, sorted by value from the
        largest, equal values in their order, exactly, ROW_MAJOR. ttnn.topk ranks float32 on one
        core; here each value's place is the number of values ahead of it, larger or equal and
        earlier, from a k x k comparison, and a scatter moves it there."""
        k = values.shape[-1]
        padded_k = self._earlier.shape[-1]
        # Padded with -inf, which ranks after every value.
        row = qttnn.pad(values, [(0, 0), (0, 0), (0, 0), (0, padded_k - k)], float("-inf"))
        column = qttnn.transpose(row, -2, -1)
        ahead = qttnn.add(qttnn.gt(row, column), qttnn.multiply(qttnn.eq(row, column), self._earlier))
        place = qttnn.sum(ahead, dim=-1, keepdim=True, compute_kernel_config=self._count_config)
        place = qttnn.typecast(qttnn.transpose(place, -2, -1)[..., :k], ttnn.uint32)
        # Scatter takes float32 in ROW_MAJOR only. Every place is written once, so the input it
        # starts from is overwritten whole. The sorted rows stay ROW_MAJOR, which the ops after the
        # sort take; valid() tilizes the scores it compares against thresholds.
        place = qttnn.to_layout(place, ttnn.ROW_MAJOR_LAYOUT)
        return tuple(
            qttnn.scatter(t, -1, place, t)
            for t in (qttnn.to_layout(t, ttnn.ROW_MAJOR_LAYOUT) for t in (values, indexes))
        )

    def topk(self, cls_scores, bbox_preds):
        """``(bs, num_query, num_classes)`` ``SCORE_DTYPE`` logits and ``(bs, num_query, code_size)``
        box predictions, ``TTBEVFormerHead``'s, in ``CENTERS_FIRST`` order, to each sample's top
        ``max_num`` scores, sorted, as device tensors: scores ``(bs, max_num)`` float32, labels
        ``(bs, max_num)`` uint32 and query indexes ``(bs, max_num)`` uint32, all ROW_MAJOR, and
        boxes ``(bs, max_num, 9)`` float32, all in L1 (DRAM on a reduced grid).

        ttnn.topk ranks float32 on a single core, far slower than bfloat16, whose large k takes
        a multi-core route on Blackhole; bfloat16 alone ties many scores. So the logits, which
        rank as their sigmoid scores do, are ranked in three steps:

        1. The exact k-th logit, ``_kth_logit``.
        2. A bfloat16 top-k of the logits minus it: larger logits stay positive, smaller ones
           negative and equal ones zero, so it selects exactly the top-k set; it ties only
           logits equal in float32.
        3. A sort of those k logits, ``_sort_descending``, which carries their indexes along.
        """
        if cls_scores.dtype != SCORE_DTYPE:
            raise ValueError(f"cls_scores must be {SCORE_DTYPE}, got {cls_scores.dtype}")
        bs, num_query, num_classes = cls_scores.shape
        if num_classes != self.num_classes:
            raise ValueError(f"{num_classes} class logits, the coder has {self.num_classes} classes")
        if num_query * num_classes < self.max_num:
            raise ValueError(f"{num_query * num_classes} scores for a top-{self.max_num}")
        signpost(header="TTNN Coder TopK Start")
        # The scores and boxes are tens of KB; in L1 the coder's many small ops, which keep their
        # input's memory, skip DRAM. A reduced grid keeps them in DRAM: the k-th logit search
        # broadcasts the logits over its thresholds, more than such a grid's L1.
        memory_config = activation_memory_config(cls_scores.device())
        cls_scores, bbox_preds = (qttnn.to_memory_config(t, memory_config) for t in (cls_scores, bbox_preds))
        logits = qttnn.reshape(cls_scores, (bs, 1, 1, num_query * num_classes))
        signpost(header="Coder KthLogit Start")
        kth_logit = self._kth_logit(logits)
        signpost(header="Coder KthLogit End")
        signpost(header="Coder Select Start")
        shifted = qttnn.typecast(qttnn.subtract(logits, kth_logit), ttnn.bfloat16)
        _, selected = qttnn.topk(shifted, k=self.max_num, dim=-1)
        # The row gather takes uint32 indexes.
        selected = qttnn.typecast(selected, ttnn.uint32)
        selected_logits = _gather_rows(qttnn.reshape(logits, (bs, num_query * num_classes, 1)), selected)
        signpost(header="Coder Select End")
        signpost(header="Coder Sort Start")
        top_logits, indexes = self._sort_descending(qttnn.reshape(selected_logits, (bs, 1, 1, self.max_num)), selected)
        signpost(header="Coder Sort End")
        signpost(header="Coder Decode Start")
        scores = qttnn.sigmoid(top_logits)
        labels = qttnn.remainder(indexes, num_classes)
        # Integer division, exact for any index; the row gather takes uint32 indexes.
        query_index = qttnn.div(qttnn.typecast(indexes, ttnn.int32), num_classes, rounding_mode="floor")
        query_index = qttnn.typecast(query_index, ttnn.uint32)
        boxes = self._decode(_gather_rows(bbox_preds, query_index, self._decode_columns, self._count_config))
        outputs = tuple(qttnn.reshape(t, (bs, self.max_num)) for t in (scores, labels, query_index)) + (boxes,)
        signpost(header="Coder Decode End")
        signpost(header="TTNN Coder TopK End")
        return outputs

    def _decode(self, gathered):
        """``_gather_rows``' box codes under ``self._decode_columns`` to ``(cx, cy, cz, w, l, h, yaw,
        vx, vy)`` boxes, as the reference's ``denormalize_bbox``: w, l and h from their logs, the yaw
        from its sine and cosine."""
        tile = ttnn.TILE_SIZE
        codes, cos = gathered[..., :tile], gathered[..., tile:]
        # The masks live in DRAM, and a where's output follows its condition's memory by default.
        boxes = qttnn.where(self._size_mask, qttnn.exp(codes), codes, memory_config=ttnn.L1_MEMORY_CONFIG)
        boxes = qttnn.where(self._yaw_mask, qttnn.atan2(codes, cos), boxes, memory_config=ttnn.L1_MEMORY_CONFIG)
        return boxes[..., : BOX_VELOCITY.stop]

    def valid(self, scores, boxes):
        """``(bs, max_num)`` validity of :meth:`topk`'s scores and boxes, 1.0 or 0.0, on device: the
        box center inside ``post_center_range`` and, when set, the score above ``score_threshold``
        or, when no score of the sample is, at or above the fallback threshold."""
        valid = None
        for axis in range(3):
            center = boxes[..., BOX_CENTER.start + axis : BOX_CENTER.start + axis + 1]
            in_range = qttnn.logical_and(
                qttnn.ge(center, self.post_center_range[axis]),
                qttnn.le(center, self.post_center_range[3 + axis]),
            )
            valid = in_range if valid is None else qttnn.logical_and(valid, in_range)
        valid = qttnn.reshape(valid, tuple(valid.shape)[:-1])
        if self.score_threshold is None:
            return valid
        scores = qttnn.to_layout(scores, ttnn.TILE_LAYOUT)
        # The scores are sorted, so some score passes a threshold exactly when the first does.
        top_score = scores[:, 0:1]
        # The first fallback threshold the top score reaches: they decrease, so it is the largest
        # one at or below it; 0.0, every score passing, when none above 0.01 is.
        reached = qttnn.where(qttnn.le(self._fallback_tensor, top_score), self._fallback_tensor, 0.0)
        fallback_threshold = qttnn.max(reached, dim=-1, keepdim=True)
        passes = qttnn.where(
            qttnn.gt(top_score, self.score_threshold),
            qttnn.gt(scores, self.score_threshold),
            qttnn.ge(scores, fallback_threshold),
        )
        return qttnn.logical_and(valid, passes)

    @staticmethod
    def bottom_center(boxes):
        """Boxes with z moved from the box's gravity center to its bottom face, as upstream
        ``BEVFormerHead.get_bboxes`` sets it. On device."""
        bottom = qttnn.subtract(boxes[..., BOX_Z], qttnn.multiply(boxes[..., BOX_H], 0.5))
        return qttnn.concat([boxes[..., : BOX_Z.start], bottom, boxes[..., BOX_Z.stop :]], dim=-1)

    def finalize(self, scores, boxes):
        """:meth:`topk`'s scores and boxes to upstream ``get_bboxes``' boxes and their validity,
        tested before the move, as upstream's coder does."""
        signpost(header="TTNN Coder Finalize Start")
        outputs = self.bottom_center(boxes), self.valid(scores, boxes)
        signpost(header="TTNN Coder Finalize End")
        return outputs

    @staticmethod
    def compact(scores, labels, boxes, valid):
        """:meth:`topk`'s scores and labels, :meth:`topk`'s or :meth:`finalize`'s boxes and
        :meth:`valid`'s mask to one dict of host boxes, scores and labels per sample, the valid
        ones, as
        ``reference.nms_free_coder.NMSFreeCoder.decode`` returns them: the one step whose output
        size depends on the data."""
        scores, labels, boxes, valid = (ttnn.to_torch(t) for t in (scores, labels, boxes, valid))
        return [
            {"bboxes": b.float()[v.bool()], "scores": s.float()[v.bool()], "labels": lab.long()[v.bool()]}
            for s, lab, b, v in zip(scores, labels, boxes, valid)
        ]
