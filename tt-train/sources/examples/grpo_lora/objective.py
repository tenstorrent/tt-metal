# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Exact chain rule across sequence chunks of the frozen vocabulary head on a DP4 x TP4 mesh."""

import numpy as np
import ttml
import ttnn

from .loss import importance_weight
from .trajectory import GROUP, TEMPERATURE, VOCAB, trained_windows


NATIVE = ttml.autograd.PreferredPrecision.NATIVE  # get_value() alone narrows an FP32 tensor to BF16


def upload(array, ids=False, precise=False):
    """Put one host array on the mesh, one data-parallel row per trajectory.

    *precise* keeps a tensor in FP32, which the eltwise ops take and return. The behaviour scores are narrow
    and decide the cutoff: in BF16 a behaviour score of -10.03 rounds to -10 and turns a ratio of 1.03 into 1,
    and a probability gap of 0.300172 into 0.299156, across the cutoff.
    """
    mapper = ttml.mesh().axis_mapper("dp", tdim=0)
    dtype = ttnn.DataType.UINT32 if ids else ttnn.DataType.FLOAT32 if precise else ttnn.DataType.BFLOAT16
    layout = ttnn.Layout.ROW_MAJOR if ids else ttnn.Layout.TILE
    x = ttml.autograd.Tensor.from_numpy(
        np.ascontiguousarray(array, np.uint32 if ids else np.float32), layout, dtype, mapper
    )
    x.set_requires_grad(False)
    return x


def body(model, batch):
    if model.config.tp_strategy.sequence_parallel or model.padded_vocab_size != VOCAB:
        raise ValueError("Expected vocabulary-aligned TP Llama with replicated sequence")
    x = model.tok_emb(upload(batch.ids[:, None, None, :], True))
    for block in model.blocks:
        x = ttml.models.memory_efficient_runner(block, x, None)
    return model.ln_fc(x)


def first_logits(raw, batch, positions):
    """The logits of the first trained position, when this chunk holds it, as one mean magnitude per answer."""
    first = int(batch.mask[0].argmax())
    if not positions.start <= first < positions.stop:
        return None
    offset = first - positions.start
    start = offset // 32 * 32
    local = raw.get_value()
    assert list(local.shape) == [1, 1, positions.stop - positions.start, VOCAB // 4], local.shape
    tile = ttnn.slice(local, [0, 0, start, 0], [1, 1, start + 32, VOCAB // 4])
    device = ttml.autograd.AutoContext.get_instance().get_device()
    host = ttnn.to_torch(tile, mesh_composer=ttnn.concat_mesh_to_tensor_composer(device, 0))
    assert tuple(host.shape) == (16, 1, 32, VOCAB // 4), host.shape
    values = host[:, 0, offset - start, :].float().numpy().reshape(GROUP, VOCAB)
    assert np.isfinite(values).all()
    return np.abs(values).mean(axis=1, dtype=np.float64).tolist()


def head(model, hidden, batch, positions, temperature, denominator):
    targets = upload(batch.targets[:, positions], True)
    old = upload(batch.old[:, None, None, positions], precise=True)
    weights = upload(batch.weights[:, None, None, positions])
    raw = model.fc(hidden)
    magnitude = first_logits(raw, batch, positions)
    logits = raw * (1.0 / temperature)
    nll = ttml.parallel.cross_entropy_loss(logits, targets, ttml.ops.ReduceType.NONE)
    width = positions.stop - positions.start
    nll = ttml.ops.reshape.reshape(nll, [1, 1, 1, width])
    n = nll.get_value()
    # cross_entropy_loss narrows its unreduced output to BF16 (ttml ops/distributed/losses.cpp), so the
    # cutoff and the ratio are taken in FP32 against the FP32 behaviour scores. The weight the device applied
    # then comes back, instead of the host recomputing a mask the device never used. The gradient takes that
    # weight rounded to BF16.
    lp = ttnn.multiply(ttnn.typecast(n, ttnn.DataType.FLOAT32), -1.0)
    applied = importance_weight(lp, old.get_value(NATIVE), ttnn)
    assert applied.dtype == ttnn.DataType.FLOAT32
    factor = ttml.autograd.create_tensor(ttnn.typecast(applied, ttnn.DataType.BFLOAT16), requires_grad=False)
    # The importance ratio is a constant weight here; its score derivative comes from (fixed - nll).
    fixed = ttml.autograd.create_tensor(n, requires_grad=False)
    one = upload(np.ones_like(batch.mask[:, None, None, positions]))
    gain = factor * weights * (one + (fixed - nll))
    objective = ttml.ops.unary.mean(gain) * (-width / denominator)
    return objective, nll, applied, magnitude


def backward(model, batch, *, chunk=128, temperature=TEMPERATURE, denominator=1):
    """Sum this group's policy gradient into the model.

    Returns the loss, the new log probabilities (zero across a window nothing trains in), and the importance weight the device applied to every token,
    which is where an update's rejected and capped token counts come from.
    """
    ctx = ttml.autograd.AutoContext.get_instance()
    try:
        hidden = body(model, batch)
        _, _, width, dim = hidden.shape()
        if width != batch.mask.shape[1]:
            raise ValueError("The hidden states and the batch disagree on the padded length")
        windows = trained_windows(batch.mask, chunk)
        if not windows.any():
            raise ValueError("The group trains on no token")
        blank = np.zeros((GROUP, 1, 1, chunk), np.float32)
        # One dtype per concat: the scores are BF16 and the applied weights FP32.
        no_score, no_weight = upload(blank).get_value(), upload(blank, precise=True).get_value(NATIVE)
        scores, used, losses, grads, magnitude = [], [], [], [], None
        for i in range(0, width, chunk):
            part = ttnn.slice(hidden.get_value(), [0, 0, i, 0], [1, 1, i + chunk, dim])
            if not windows[i // chunk]:
                # Nothing trains here, so the whole window weighs zero: keep its place and skip the head.
                grads.append(ttnn.multiply(part, 0.0))
                scores.append(no_score)
                used.append(no_weight)
                continue
            h = ttml.autograd.create_tensor(part, requires_grad=True)
            loss, nll, applied, first = head(model, h, batch, slice(i, i + chunk), temperature, denominator)
            loss.backward(retain_graph=False)
            grads.append(h.get_grad())
            scores.append(nll.get_value())
            used.append(applied)
            losses.append(loss.get_value())
            magnitude = first if first is not None else magnitude
            del loss, nll, h
        hidden.set_grad(ttnn.concat(grads, dim=2) if len(grads) > 1 else grads[0])
        hidden.backward(retain_graph=False)
        composer = ttml.core.distributed.concat_mesh_to_tensor_composer(ctx.get_device(), 0)

        def gather(parts, name):
            value = ttnn.concat(parts, dim=3) if len(parts) > 1 else parts[0]
            tensor = ttml.autograd.create_tensor(value, requires_grad=False)
            rows = tensor.to_numpy(ttnn.DataType.FLOAT32, composer=composer).reshape(GROUP, -1, width)
            if not np.isfinite(rows).all() or not np.array_equal(rows, np.broadcast_to(rows[:, :1], rows.shape)):
                raise ValueError(f"Nonfinite {name} or TP replica disagreement")
            return rows[:, 0, :]

        local, applied = gather(scores, "NLL"), gather(used, "importance weight")
        total = losses[0]
        for value in losses[1:]:
            total = ttnn.add(total, value)
        scalar = ttml.autograd.create_tensor(total, requires_grad=False)
        loss = scalar.to_numpy(ttnn.DataType.FLOAT32, composer=composer).mean()
        return float(loss), -local.astype(np.float64), applied.astype(np.float64), magnitude
    finally:
        ctx.reset_graph()
