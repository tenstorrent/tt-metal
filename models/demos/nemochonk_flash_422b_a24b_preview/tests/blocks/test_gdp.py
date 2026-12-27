# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Feed real Flash activations to K3.1's direct recurrence on the 40 unique head owners."""


import torch

import ttnn
from models.demos.common.prefill.chunk_layout import rotate_chunk_tokens
from models.demos.deepseek_v3_d_p.tests.kda.kda_test_utils import make_actual_start
from models.demos.deepseek_v3_d_p.tests.sparse_mla.perf_cases import chunk_to_device
from models.demos.nemochonk_flash_422b_a24b_preview.reference.model import l2norm
from models.demos.nemochonk_flash_422b_a24b_preview.tests.gdp_reference import local_recurrence, scan_inputs
from models.demos.nemochonk_flash_422b_a24b_preview.tests.layer_state import read_gdp
from models.demos.nemochonk_flash_422b_a24b_preview.tests.mesh import check_block, stage_mesh
from models.demos.nemochonk_flash_422b_a24b_preview.tt.gdp_block import STEPS, FlashGDP, gate_and_norm
from models.demos.nemochonk_flash_422b_a24b_preview.tt.kv_cache import StageState
from models.demos.nemochonk_flash_422b_a24b_preview.tt.stage import FlashStage


@stage_mesh
def test_gdp_owners(mesh_device, device_params, layer_reference):
    mesh = mesh_device
    ref = layer_reference(0)
    stage = FlashStage.build(ref.cfg, 0, forward_chunks=1, users=1)
    owners = torch.full((4, 4, 3), 40)
    for head in range(40):
        owners[stage.layout.head_owner(head)] = head

    def upload(x, dtype):
        return ttnn.from_torch(
            x.contiguous(),
            dtype=dtype,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=(4, 4), dims=(0, 1)),
        )

    def per_head(x):
        chips = torch.stack([ttnn.to_torch(d).reshape(3, -1) for d in ttnn.get_device_tensors(x)])
        assert not chips.reshape(48, -1)[owners.flatten() == 40].count_nonzero()
        return chips.reshape(48, -1)[owners.flatten().argsort()[:40]].float()

    def owner_tensor(x):
        view = torch.cat([x, torch.zeros_like(x[:1])])[owners]
        return ttnn.reshape(upload(view.reshape(4, 4, -1, 64), ttnn.bfloat16), (3, x.shape[1], 64))

    gamma = ref.w[0]["attention.o_norm.weight"].float().reshape(40, 1, 64)
    weight = owner_tensor(gamma)
    rows = 640
    state = ref.new_state(2560)
    expected_state = state.layers[0].rec
    device_state = upload(torch.zeros(4, 4, 3 * 128, 64), ttnn.float32)
    scan = local_recurrence(mesh, rows=rows, heads=3)
    origin = make_actual_start(mesh)
    g = torch.Generator().manual_seed(45)
    for start in range(0, 2560, rows):
        ctx = ref.chunk_context(0, start, rows, state)
        ids = torch.randint(0, ref.cfg["vocab_size"], (rows,), generator=g)
        h = ref.embed_weight()[ids].float().repeat_interleave(3, dim=0)
        x = ref.component(0, "attn_norm")(ctx, h)
        q, k, v, decay, beta = ref.gdp_inputs(ref.w[0], ctx, x)
        expected = ref._delta_product(
            expected_state, l2norm(q, 1e-6) * 128**-0.5, l2norm(k, 1e-6), v, decay.exp(), beta.sigmoid()
        )
        inputs = {}
        for name, packed in scan_inputs(q, k, v, decay, beta).items():
            view = packed.reshape(rows * STEPS, 40, -1).transpose(0, 1)
            view = torch.cat([view, torch.zeros_like(view[:1])])[owners]
            dense = view.transpose(2, 3).reshape(4, 4, rows * STEPS, -1)
            inputs[name] = ttnn.reshape(upload(dense, ttnn.bfloat16), [1, rows * STEPS, dense.shape[-1]])
        result = scan(**inputs, actual_start=origin, initial_state=device_state, beta_logits_column_offset=0)
        device_state = result.final_state
        y = per_head(result.output).reshape(40, rows, STEPS, 64)[:, :, 2].transpose(0, 1)
        carry = per_head(device_state).reshape(40, 128, 64).transpose(1, 2)
        errors = [((a - b).norm() / b.norm()).item() for a, b in [(y, expected), (carry, expected_state)]]
        gate = (
            torch.nn.functional.linear(x, ref.w[0]["attention.wo_gate.weight"].float())
            .reshape(rows, 40, 64)
            .transpose(0, 1)
        )
        local_gate = ttnn.reshape(ttnn.transpose(owner_tensor(gate), 0, 1), (1, rows, 192))
        got = gate_and_norm(result.output, local_gate, weight, eps=ref.eps)
        got = ttnn.transpose(ttnn.reshape(got, (rows, 3, 64)), 0, 1)
        want = expected.transpose(0, 1) * torch.nn.functional.silu(gate)
        want = want * torch.rsqrt(want.square().mean(-1, keepdim=True) + ref.eps) * gamma
        errors.append(((per_head(got).reshape_as(want) - want).norm() / want.norm()).item())
        print("Flash GDP", start, errors)
        assert max(errors) <= 0.02


@stage_mesh
def test_flash_gdp_full(mesh_device, device_params, layer_reference):
    mesh = mesh_device
    ref = layer_reference(0)
    stage = FlashStage.build(ref.cfg, 0, forward_chunks=1, users=2)
    layout = stage.layout
    block = FlashGDP(mesh, ref.w[0], layout, eps=ref.eps)
    slabs = StageState.allocate(mesh, stage)
    state = ref.new_state(9000)
    generator = torch.Generator().manual_seed(45)
    for start, length in ((0, 2560), (2560, 2560), (5120, 672), (5792, 2560), (8352, 1), (0, 2)):
        order = rotate_chunk_tokens(list(range(2560)), start, 4)
        ctx = ref.chunk_context(0, start, length, state)
        ids = torch.randint(0, ref.cfg["vocab_size"], (2560,), generator=generator)
        h = ref.embed_weight()[ids].float().repeat_interleave(3, dim=0)
        x = ref.component(0, "attn_norm")(ctx, h).bfloat16()
        device_x = chunk_to_device(mesh, x[order][None, None], (2, 3))
        y = block.forward_slot(device_x, slabs, layer=0, slot=1, start=start, length=length)
        history, carry = slabs.gdp.read(0, 1, start + length, start + length)[:2]
        actual = (
            ttnn.to_torch(y, mesh_composer=ttnn.ConcatMesh2dToTensor(mesh, mesh_shape=(4, 4), dims=(2, 3)))
            .reshape(2560, -1)
            .float()
        )
        actual = actual[torch.tensor(order).argsort()][:length]
        expected = ref.component(0, "attention")(ctx, x[:length].float())
        rec, conv = read_gdp(layout, history, carry)
        for label, a, b, threshold in (
            ("projection", actual, expected, 0.99),
            ("carry", rec, ctx.state.rec, 0.995),
            ("conv", conv, ctx.state.conv, 0.995),
        ):
            check_block(f"GDP {label} at {start}", a, b, pcc=threshold)
