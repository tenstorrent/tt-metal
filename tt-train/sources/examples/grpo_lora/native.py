"""Exact chain rule across sequence chunks of the frozen vocabulary head on a DP4 × TP4 mesh."""
import math
import time

import numpy as np
import ttml
import ttnn

from trajectory import GROUP, TEMPERATURE, VOCAB

EPS = .3            # IPO: drop tokens whose probability moved more than this
MAX_RATIO = 1e4


def upload(array, ids=False):
    mapper = ttml.mesh().axis_mapper('dp', tdim=0)
    dtype = ttnn.DataType.UINT32 if ids else ttnn.DataType.BFLOAT16
    layout = ttnn.Layout.ROW_MAJOR if ids else ttnn.Layout.TILE
    x = ttml.autograd.Tensor.from_numpy(np.ascontiguousarray(array, np.uint32 if ids else np.float32),
                                        layout, dtype, mapper)
    x.set_requires_grad(False)
    return x


def body(model, batch):
    if model.config.tp_strategy.sequence_parallel or model.padded_vocab_size != VOCAB:
        raise ValueError('Expected vocabulary-aligned TP Llama with replicated sequence')
    x = model.tok_emb(upload(batch.ids[:,None,None,:], True))
    for block in model.blocks:
        x = ttml.models.memory_efficient_runner(block, x, None)
    return model.ln_fc(x)


def head(model, hidden, batch, positions, temperature, denominator):
    targets = upload(batch.targets[:,positions], True)
    old = upload(batch.old[:,None,None,positions])
    weights = upload(batch.weights[:,None,None,positions])
    raw=model.fc(hidden)
    first=int(batch.mask[0].argmax())
    if positions.start<=first<positions.stop:
        offset=first-positions.start
        start=offset//32*32
        local=raw.get_value()
        assert list(local.shape)==[1,1,positions.stop-positions.start,VOCAB//4],local.shape
        tile=ttnn.slice(local,[0,0,start,0],[1,1,start+32,VOCAB//4])
        device=ttml.autograd.AutoContext.get_instance().get_device()
        host=ttnn.to_torch(tile,mesh_composer=ttnn.concat_mesh_to_tensor_composer(device,0))
        assert tuple(host.shape)==(16,1,32,VOCAB//4),host.shape
        values=host[:,0,offset-start,:].float().numpy().reshape(GROUP,VOCAB)
        assert np.isfinite(values).all()
        batch.trainer_logit_abs=np.abs(values).mean(axis=1,dtype=np.float64).tolist()
    logits=raw*(1. / temperature)
    nll = ttml.parallel.cross_entropy_loss(logits, targets, ttml.ops.ReduceType.NONE)
    width = positions.stop - positions.start
    nll = ttml.ops.reshape.reshape(nll, [1,1,1,width])
    n, behavior = nll.get_value(), old.get_value()
    lp = ttnn.multiply(n, -1.)
    keep = ttnn.le(ttnn.abs(ttnn.subtract(ttnn.exp(lp), ttnn.exp(behavior))), EPS)
    delta = ttnn.minimum(ttnn.subtract(lp, behavior), math.log(MAX_RATIO))
    factor = ttml.autograd.create_tensor(ttnn.multiply(keep, ttnn.exp(delta)), requires_grad=False)
    # The importance ratio is a constant weight here; its score derivative comes from (fixed - nll).
    fixed = ttml.autograd.create_tensor(n, requires_grad=False)
    one = upload(np.ones_like(batch.mask[:,None,None,positions]))
    gain = factor * weights * (one + (fixed - nll))
    objective = ttml.ops.unary.mean(gain) * (-width / denominator)
    return objective, nll


def backward(model, batch, *, chunk=128, temperature=TEMPERATURE, denominator=1, dense=False, report=None):
    ctx = ttml.autograd.AutoContext.get_instance()
    started = time.monotonic()
    def mark(phase):
        if report is not None:
            report('phase', name=phase, elapsed=time.monotonic()-started)
    try:
        hidden = body(model, batch)
        mark('body_forward_enqueued')
        _, _, width, dim = hidden.shape()
        if width % chunk:
            raise ValueError('Head chunks must divide the padded length')
        scores, losses, grads = [], [], []
        for i in range(0, width, width if dense else chunk):
            end = width if dense else i+chunk
            h = hidden
            if not dense:
                part = ttnn.slice(hidden.get_value(), [0,0,i,0], [1,1,end,dim])
                h = ttml.autograd.create_tensor(part, requires_grad=True)
            loss, nll = head(model, h, batch, slice(i, end), temperature, denominator)
            loss.backward(retain_graph=False)
            if not dense:
                grads.append(h.get_grad())
            scores.append(nll.get_value())
            losses.append(loss.get_value())
            del loss, nll, h
        mark('head_backward_enqueued')
        if not dense:
            hidden.set_grad(ttnn.concat(grads, dim=2) if len(grads)>1 else grads[0])
            hidden.backward(retain_graph=False)
        mark('body_backward_enqueued')
        values = ttnn.concat(scores, dim=3) if len(scores)>1 else scores[0]
        nll = ttml.autograd.create_tensor(values, requires_grad=False)
        composer = ttml.core.distributed.concat_mesh_to_tensor_composer(ctx.get_device(), 0)
        local = nll.to_numpy(ttnn.DataType.FLOAT32, composer=composer).reshape(GROUP,-1,width)
        if not np.isfinite(local).all() or not np.array_equal(local,np.broadcast_to(local[:,:1],local.shape)):
            raise ValueError('Nonfinite NLL or TP replica disagreement')
        total = losses[0]
        for value in losses[1:]:
            total = ttnn.add(total, value)
        scalar = ttml.autograd.create_tensor(total, requires_grad=False)
        loss = scalar.to_numpy(ttnn.DataType.FLOAT32,composer=composer).mean()
        mark('readback_complete')
        return float(loss), -local[:,0,:].astype(np.float64)
    finally:
        ctx.reset_graph()
