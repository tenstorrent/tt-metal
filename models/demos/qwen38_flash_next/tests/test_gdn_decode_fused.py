# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Fused GDN decode op (ttnn.transformer.gdn_decode) against a float64 torch reference on Galaxy (8, 4).

The state starts random and is carried through several decode steps on the device, updated in place;
output and state must match the reference at every step.
q and k go in raw, with a different length per (user, head) and a few edge heads (all zeros, tiny vectors whose
squared norm is near eps, and q and k of very different lengths), so the op's l2 norm and q scaling are checked too.
"""
import pytest
import torch

import ttnn
from models.demos.qwen38_flash_next.tests.galaxy import parametrize_galaxy, pcc
from models.experimental.gated_attention_gated_deltanet.tt.ttnn_delta_rule_ops import (
    L2_NORM_EPS,
    recurrent_gated_delta_rule_decode_reordered_ttnn,
)

H, K, V = 12, 128, 128
SCALE = K**-0.5  # q scale, as in the model (TPGatedDeltaNet.scale)
EPS = L2_NORM_EPS  # l2 norm epsilon, the one value the op and l2_norm_ttnn share
STEPS = 8
# The long parity run, checked every LONG_CHECK_EVERY steps and at its last step.
LONG_STEPS = 128
LONG_CHECK_EVERY = 16
PCC = 0.9999


def _upload(mesh_device, x, memory_config):
    return ttnn.from_torch(
        x,
        dtype=ttnn.float32,
        layout=ttnn.TILE_LAYOUT,
        device=mesh_device,
        memory_config=memory_config,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
    )


def _device0(t):
    return ttnn.to_torch(ttnn.get_device_tensors(t)[0]).double()


def _reference_step(q, k, v, beta, g, h):
    # The op gets raw q and k: l2-normalize both and scale q, as l2_norm_ttnn and the model did before the op.
    q = q * torch.rsqrt((q * q).sum(-1, keepdim=True) + EPS) * SCALE
    k = k * torch.rsqrt((k * k).sum(-1, keepdim=True) + EPS)
    q, k, v, beta, decay = q[:, 0], k[:, 0], v[:, 0], beta[:, 0], g[:, 0].exp()
    delta = v - decay[..., None] * torch.einsum("bhk,bhkv->bhv", k, h)
    qk = (q * k).sum(-1)
    o = decay[..., None] * torch.einsum("bhk,bhkv->bhv", q, h) + (beta * qk)[..., None] * delta
    h = decay[..., None, None] * h + torch.einsum("bhk,bhv->bhkv", k, beta[..., None] * delta)
    return o[:, None], h


# Per-head (q, k) length factors of the heads that test the l2 norm's edges; the other heads get 0.5 .. 3.5.
EDGE_HEADS = {
    0: (0.0, 0.0),  # all zeros: only eps keeps the norm finite
    1: (1e-4, 1e-4),  # q . q and k . k about 1.3e-6, where eps (1e-6) dominates the norm
    2: (1e-2, 1e-2),  # small, above eps
    3: (100.0, 1e-2),  # q much longer than k
    4: (1e-2, 100.0),  # k much longer than q
}
# The nonzero edge heads, checked on their own: the PCC over all heads would hardly see them.
CHECKED_EDGE_HEADS = [1, 2, 3, 4]


def _raw_qk(gen, batch):
    """Raw q and k [batch, 1, H, K]: each (user, head) vector gets its own length, so the op's l2 norm has real work
    to do, and the EDGE_HEADS get fixed lengths at the edges of the norm."""
    q_len = 0.5 + 3 * torch.rand(batch, 1, H, 1, generator=gen)
    k_len = 0.5 + 3 * torch.rand(batch, 1, H, 1, generator=gen)
    for head, (q_factor, k_factor) in EDGE_HEADS.items():
        q_len[:, :, head] = q_factor
        k_len[:, :, head] = k_factor
    q = torch.randn(batch, 1, H, K, generator=gen) * q_len
    k = torch.randn(batch, 1, H, K, generator=gen) * k_len
    return q, k


def _assert_edge_heads(step, name, o, o_ref, h, h_ref):
    """PCC of o [B, 1, H, V] and the state [B, H, K, V] on the nonzero edge heads only."""
    o_pcc = pcc(o[:, :, CHECKED_EDGE_HEADS], o_ref[:, :, CHECKED_EDGE_HEADS])
    h_pcc = pcc(h[:, CHECKED_EDGE_HEADS], h_ref[:, CHECKED_EDGE_HEADS])
    print(f"  edge heads vs {name}: o pcc {o_pcc:.7f}, h pcc {h_pcc:.7f}")
    assert o_pcc >= PCC, f"step {step}: edge-head output PCC vs {name} {o_pcc:.7f} < {PCC}"
    assert h_pcc >= PCC, f"step {step}: edge-head state PCC vs {name} {h_pcc:.7f} < {PCC}"


@torch.no_grad()
@parametrize_galaxy()
@pytest.mark.parametrize("state_memory", ["dram", "l1"])
# The op splits its B * H * Vt units over the cores in contiguous ranges, and makes a head's scalars once, at the
# head's first unit on a core. None of these batches split evenly by head: at 32 most cores start and end inside a
# head and hold parts of several heads; at 7 cores take 2 or 3 units, so every head is split over two cores; at 1
# every core has one unit of a head.
@pytest.mark.parametrize("batch", [32, 7, 1])
def test_gdn_decode_fused_matches_reference(mesh_device, batch, state_memory):
    state_mc = ttnn.DRAM_MEMORY_CONFIG if state_memory == "dram" else ttnn.L1_MEMORY_CONFIG
    gen = torch.Generator().manual_seed(0)
    h_ref = (torch.randn(batch, H, K, V, generator=gen) * 0.1).double()
    h_dev = _upload(mesh_device, h_ref.float(), state_mc)
    h_addr = h_dev.buffer_address()

    for step in range(STEPS):
        q, k = _raw_qk(gen, batch)
        v = torch.randn(batch, 1, H, V, generator=gen)
        beta = torch.rand(batch, 1, H, generator=gen)
        g = -torch.rand(batch, 1, H, generator=gen) * 2

        dev = [_upload(mesh_device, x, ttnn.L1_MEMORY_CONFIG) for x in (q, k, v, beta, g)]
        o_dev = ttnn.transformer.gdn_decode(*dev, h_dev, scale=SCALE, eps=EPS)
        for t in dev:
            ttnn.deallocate(t)
        o_ref, h_ref = _reference_step(q.double(), k.double(), v.double(), beta.double(), g.double(), h_ref)

        o, h = _device0(o_dev), _device0(h_dev)
        ttnn.deallocate(o_dev)
        assert h_dev.buffer_address() == h_addr, "state must be updated in place"
        assert o.shape == (batch, 1, H, V)
        o_pcc, h_pcc = pcc(o, o_ref), pcc(h, h_ref)
        print(
            f"step {step}: o pcc {o_pcc:.7f} max|diff| {(o - o_ref).abs().max():.2e}, "
            f"h pcc {h_pcc:.7f} max|diff| {(h - h_ref).abs().max():.2e}"
        )
        assert o_pcc >= PCC, f"step {step}: output PCC {o_pcc:.7f} < {PCC}"
        assert h_pcc >= PCC, f"step {step}: state PCC {h_pcc:.7f} < {PCC}"
        _assert_edge_heads(step, "fp64", o, o_ref, h, h_ref)


@torch.no_grad()
@parametrize_galaxy()
@pytest.mark.parametrize("batch", [32, 7])
def test_gdn_decode_fused_mask(mesh_device, batch):
    """The op's mask [B, 1, 1] (a decode step of slots.DecodeKeep): a user with mask 0 keeps its state bit for bit,
    with beta and g left as they are (the op does not write its state); the others match the reference. Which users
    are paused changes every step."""
    gen = torch.Generator().manual_seed(2)
    h_ref = (torch.randn(batch, H, K, V, generator=gen) * 0.1).double()
    h_dev = _upload(mesh_device, h_ref.float(), ttnn.DRAM_MEMORY_CONFIG)
    h_addr = h_dev.buffer_address()

    for step in range(STEPS):
        q, k = _raw_qk(gen, batch)
        v = torch.randn(batch, 1, H, V, generator=gen)
        beta = torch.rand(batch, 1, H, generator=gen)
        g = -torch.rand(batch, 1, H, generator=gen) * 2
        take = torch.rand(batch, generator=gen) < 0.5
        take[step % batch] = True  # at least one user takes the step
        mask = take.float()[:, None, None]

        h_before = _device0(h_dev)
        dev = [_upload(mesh_device, x, ttnn.L1_MEMORY_CONFIG) for x in (q, k, v, beta, g)]
        mask_dev = _upload(mesh_device, mask, ttnn.L1_MEMORY_CONFIG)
        o_dev = ttnn.transformer.gdn_decode(*dev, h_dev, scale=SCALE, eps=EPS, mask=mask_dev)
        for t in (*dev, mask_dev):
            ttnn.deallocate(t)
        o_ref, h_next = _reference_step(q.double(), k.double(), v.double(), beta.double(), g.double(), h_ref)
        h_ref = torch.where(take[:, None, None, None], h_next, h_ref)

        o, h = _device0(o_dev), _device0(h_dev)
        ttnn.deallocate(o_dev)
        assert h_dev.buffer_address() == h_addr, "state must be updated in place"
        assert torch.equal(h[~take], h_before[~take]), f"step {step}: a paused user's state changed"
        o_pcc, h_pcc = pcc(o[take], o_ref[take]), pcc(h[take], h_ref[take])
        print(f"step {step}: {int(take.sum())}/{batch} users take it, o pcc {o_pcc:.7f}, h pcc {h_pcc:.7f}")
        assert o_pcc >= PCC, f"step {step}: output PCC {o_pcc:.7f} < {PCC}"
        assert h_pcc >= PCC, f"step {step}: state PCC {h_pcc:.7f} < {PCC}"


def _upload_bf16(mesh_device, x):
    return ttnn.from_torch(
        x,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=mesh_device,
        memory_config=ttnn.L1_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
    )


def _fused_step(q, k, v, beta, g, h):
    """The model's fused decode (TPGatedDeltaNet._recurrence_decode_fused): fp32 typecasts, then the op."""
    q, k, v, beta, g = (ttnn.typecast(t, ttnn.float32) for t in (q, k, v, beta, g))
    o = ttnn.transformer.gdn_decode(q, k, v, beta, g, h, scale=SCALE, eps=EPS)
    for t in (q, k, v, beta, g):
        ttnn.deallocate(t)
    return o, h


def _ttnn_ops_step(mesh_device, q, k, v, beta, g, h):
    """The model's unfused decode: the ttnn op chain, with the l2 norm and q scaling in ttnn."""
    o, new_h = recurrent_gated_delta_rule_decode_reordered_ttnn(
        q, k, v, beta, g, scale=SCALE, initial_state=h, device=mesh_device, high_precision=True
    )
    if new_h.buffer_address() != h.buffer_address():
        ttnn.deallocate(h)
    return o, new_h


@torch.no_grad()
@parametrize_galaxy()
@pytest.mark.parametrize("batch", [32, 1])
@pytest.mark.parametrize("steps", [STEPS, LONG_STEPS], ids=[f"{STEPS}_steps", f"{LONG_STEPS}_steps"])
def test_gdn_decode_fused_matches_ttnn_ops(mesh_device, batch, steps):
    """Numerical parity of the op, with the l2 norm and q scaling inside, against the unfused ttnn op chain
    it replaces, over several decode steps from the same raw bf16 inputs. Both are also checked against the
    float64 reference, to show which one is closer. The long run carries the state through LONG_STEPS steps
    with a new random beta and decay each step, and checks it every LONG_CHECK_EVERY steps and at the end
    (each check copies both states to the host)."""
    gen = torch.Generator().manual_seed(1)
    h0 = torch.randn(batch, H, K, V, generator=gen) * 0.1
    h_ref = h0.double()
    h_fused = _upload(mesh_device, h0, ttnn.L1_MEMORY_CONFIG)
    h_ops = _upload(mesh_device, h0, ttnn.L1_MEMORY_CONFIG)

    for step in range(steps):
        raw = [
            *_raw_qk(gen, batch),
            torch.randn(batch, 1, H, V, generator=gen),
            torch.rand(batch, 1, H, generator=gen),
            -torch.rand(batch, 1, H, generator=gen) * 2,
        ]
        raw = [x.to(torch.bfloat16) for x in raw]  # the reference sees the same rounded inputs as the device
        o_ref, h_ref = _reference_step(*(x.double() for x in raw), h_ref)

        dev = [_upload_bf16(mesh_device, x) for x in raw]
        o_fused_dev, h_fused = _fused_step(*dev, h_fused)
        o_ops_dev, h_ops = _ttnn_ops_step(mesh_device, *dev, h_ops)
        for t in dev:
            ttnn.deallocate(t)
        checked = steps == STEPS or (step + 1) % LONG_CHECK_EVERY == 0 or step + 1 == steps
        if not checked:
            ttnn.deallocate(o_fused_dev)
            ttnn.deallocate(o_ops_dev)
            continue
        o_fused, hf = _device0(o_fused_dev), _device0(h_fused)
        o_ops, ho = _device0(o_ops_dev), _device0(h_ops)
        ttnn.deallocate(o_fused_dev)
        ttnn.deallocate(o_ops_dev)

        o_pcc, h_pcc = pcc(o_fused, o_ops), pcc(hf, ho)
        print(
            f"step {step}: fused vs ttnn ops  o pcc {o_pcc:.7f} max|diff| {(o_fused - o_ops).abs().max():.2e}, "
            f"h pcc {h_pcc:.7f} max|diff| {(hf - ho).abs().max():.2e}\n"
            f"  vs fp64: fused o {(o_fused - o_ref).abs().max():.2e} h {(hf - h_ref).abs().max():.2e}, "
            f"ttnn ops o {(o_ops - o_ref).abs().max():.2e} h {(ho - h_ref).abs().max():.2e}"
        )
        assert o_pcc >= PCC, f"step {step}: fused vs ttnn ops output PCC {o_pcc:.7f} < {PCC}"
        assert h_pcc >= PCC, f"step {step}: fused vs ttnn ops state PCC {h_pcc:.7f} < {PCC}"
        _assert_edge_heads(step, "ttnn ops", o_fused, o_ops, hf, ho)

    ttnn.deallocate(h_fused)
    ttnn.deallocate(h_ops)


NK = 4  # key heads of one chip (Flash-Next: 16 / TP 4); value head j uses key head j // (H // NK)


def _split_qkv(qkv):
    """The model's prep of the conv output qkv [1, B, C] for gdn_decode (TPGatedDeltaNet.forward_decode): q / k / v
    slices, the key heads repeated for the value heads, fp32 -> q, k [B, 1, H, K], v [B, 1, H, V]."""
    batch, kd = qkv.shape[1], NK * K
    q = qkv[0, :, :kd].reshape(batch, NK, K).repeat_interleave(H // NK, dim=1)
    k = qkv[0, :, kd : 2 * kd].reshape(batch, NK, K).repeat_interleave(H // NK, dim=1)
    v = qkv[0, :, 2 * kd :].reshape(batch, H, V)
    return [t[:, None].float() for t in (q, k, v)]


@torch.no_grad()
@parametrize_galaxy()
@pytest.mark.parametrize("batch", [4, 32])  # the users of one mesh row (Galaxy 8x4), a full tile row
def test_gdn_decode_qkv_matches_gdn_decode(mesh_device, batch):
    """gdn_decode_qkv (q, k, v read straight from the conv output [1, B, C] bf16) against gdn_decode on the same
    q, k, v prepared as the model does (slices, head repeat, fp32): bf16 -> fp32 is exact and the compute is the same,
    so o and the state must match bit for bit, with and without paused users (mask)."""
    gen = torch.Generator().manual_seed(3)
    h0 = torch.randn(batch, H, K, V, generator=gen) * 0.1
    h_qkv = _upload(mesh_device, h0, ttnn.DRAM_MEMORY_CONFIG)
    h_split = _upload(mesh_device, h0, ttnn.DRAM_MEMORY_CONFIG)

    for step in range(STEPS):
        qkv = torch.randn(1, batch, 2 * NK * K + H * V, generator=gen).to(torch.bfloat16)
        beta = torch.rand(batch, 1, H, generator=gen)
        g = -torch.rand(batch, 1, H, generator=gen) * 2
        take = torch.rand(batch, generator=gen) < 0.5
        take[step % batch] = True
        mask = None if step == 0 else take.float()[:, None, None]  # step 0: every user, no mask

        gates = [_upload(mesh_device, x, ttnn.L1_MEMORY_CONFIG) for x in (beta, g)]
        mask_dev = None if mask is None else _upload(mesh_device, mask, ttnn.L1_MEMORY_CONFIG)
        qkv_dev = ttnn.from_torch(
            qkv,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=mesh_device,
            memory_config=ttnn.L1_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
        )
        split = [_upload(mesh_device, x, ttnn.L1_MEMORY_CONFIG) for x in _split_qkv(qkv)]

        o_qkv = ttnn.transformer.gdn_decode_qkv(qkv_dev, *gates, h_qkv, scale=SCALE, eps=EPS, mask=mask_dev)
        o_split = ttnn.transformer.gdn_decode(*split, *gates, h_split, scale=SCALE, eps=EPS, mask=mask_dev)
        a, b = _device0(o_qkv), _device0(o_split)
        ha, hb = _device0(h_qkv), _device0(h_split)
        for t in (o_qkv, o_split, qkv_dev, *split, *gates, *([] if mask_dev is None else [mask_dev])):
            ttnn.deallocate(t)

        n = batch if mask is None else int(take.sum())
        print(
            f"step {step}: {n}/{batch} users take it, o max|diff| {(a - b).abs().max():.3e}, "
            f"h max|diff| {(ha - hb).abs().max():.3e}"
        )
        assert a.shape == (batch, 1, H, V)
        assert torch.equal(a, b), f"step {step}: gdn_decode_qkv output differs from gdn_decode's"
        assert torch.equal(ha, hb), f"step {step}: gdn_decode_qkv state differs from gdn_decode's"

    ttnn.deallocate(h_qkv)
    ttnn.deallocate(h_split)


def _upload_bf16(mesh_device, x):
    return ttnn.from_torch(
        x,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=mesh_device,
        memory_config=ttnn.L1_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
    )


@torch.no_grad()
@parametrize_galaxy()
@pytest.mark.parametrize("batch", [4, 32])
def test_gdn_decode_qkv_raw_gates(mesh_device, batch):
    """gdn_decode_qkv with the raw b and a [1, B, H] bf16 (dt_bias, neg_exp_A given: the op makes beta = sigmoid(b)
    and g = neg_exp_A * softplus(a + dt_bias) itself) against gdn_decode_qkv with those gates made in fp32 torch, on
    the same qkv and state, with and without paused users (mask). a + dt_bias spans the negative range the model
    sees (softplus small there) and the positive one."""
    gen = torch.Generator().manual_seed(5)
    h0 = torch.randn(batch, H, K, V, generator=gen) * 0.1
    h_raw = _upload(mesh_device, h0, ttnn.DRAM_MEMORY_CONFIG)
    h_ref = _upload(mesh_device, h0, ttnn.DRAM_MEMORY_CONFIG)
    dt_bias = torch.randn(1, 1, H, generator=gen)
    neg_exp_a = -torch.exp(torch.rand(1, 1, H, generator=gen) * 3 - 1)
    consts = [_upload(mesh_device, x, ttnn.DRAM_MEMORY_CONFIG) for x in (dt_bias, neg_exp_a)]
    hx_prev = h0.double()

    for step in range(STEPS):
        qkv = torch.randn(1, batch, 2 * NK * K + H * V, generator=gen).to(torch.bfloat16)
        a = (torch.randn(1, batch, H, generator=gen) * 4 - 2).to(torch.bfloat16)
        b = (torch.randn(1, batch, H, generator=gen) * 3).to(torch.bfloat16)
        take = torch.rand(batch, generator=gen) < 0.5
        take[step % batch] = True
        mask = None if step == 0 else take.float()[:, None, None]

        # The reference gates in fp32 torch, [B, 1, H] as gdn_decode takes them
        beta = torch.sigmoid(b.float()).reshape(batch, 1, H)
        g = (neg_exp_a * torch.nn.functional.softplus(a.float() + dt_bias)).reshape(batch, 1, H)

        qkv_dev = _upload_bf16(mesh_device, qkv)
        raw = [_upload_bf16(mesh_device, x) for x in (b, a)]
        gates = [_upload(mesh_device, x, ttnn.L1_MEMORY_CONFIG) for x in (beta, g)]
        mask_dev = None if mask is None else _upload(mesh_device, mask, ttnn.L1_MEMORY_CONFIG)

        o_raw = ttnn.transformer.gdn_decode_qkv(
            qkv_dev, *raw, h_raw, scale=SCALE, eps=EPS, mask=mask_dev, dt_bias=consts[0], neg_exp_A=consts[1]
        )
        o_ref = ttnn.transformer.gdn_decode_qkv(qkv_dev, *gates, h_ref, scale=SCALE, eps=EPS, mask=mask_dev)
        x, y = _device0(o_raw), _device0(o_ref)
        hx, hy = _device0(h_raw), _device0(h_ref)
        for t in (o_raw, o_ref, qkv_dev, *raw, *gates, *([] if mask_dev is None else [mask_dev])):
            ttnn.deallocate(t)

        o_pcc, h_pcc = pcc(x, y), pcc(hx, hy)
        print(
            f"step {step}: o PCC {o_pcc:.7f} max|diff| {(x - y).abs().max():.3e}, "
            f"h PCC {h_pcc:.7f} max|diff| {(hx - hy).abs().max():.3e}"
        )
        assert o_pcc >= PCC, f"step {step}: o PCC {o_pcc} < {PCC}"
        assert h_pcc >= PCC, f"step {step}: state PCC {h_pcc} < {PCC}"
        if mask is not None:  # a paused user's state is not written: it stays exactly as before the step
            paused = ~take
            assert torch.equal(hx[paused], hx_prev[paused]), f"step {step}: a paused user's state moved"
        hx_prev = hx

    for t in (h_raw, h_ref, *consts):
        ttnn.deallocate(t)
