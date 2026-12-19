# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Compare streamed masks and two groups of reusable local masks on WO and controllers."""

import argparse
import os
from pathlib import Path

import torch

from ..packing import output


def pack_masks(dense):
    tiles = dense.reshape(-1, 32, 32)
    masked = tiles.new_zeros(tiles.shape[0], 8, 32, 32)
    for lane in range(8):
        masked[:, lane, lane::8] = tiles[:, lane::8]
    assert torch.equal(masked.sum(1), tiles)
    return masked.reshape(-1, 32, 32)


def split_input(value, rows):
    high = value.bfloat16()
    low = (value - high.float()).bfloat16()
    if rows == 1:
        wave = torch.cat((high[:16], low[:16]))[None]
    else:
        wave = torch.stack((high, high.roll(7, 0), low, low.roll(7, 0)))
    # Each contraction tile is followed by the corresponding tiles from the other rows.
    return wave.view(rows, 32, 24, 32).permute(2, 0, 1, 3).contiguous().view(24 * rows, 32, 32)


def combine(tensor, rows):
    if rows == 1:
        return tensor[:, 0, :16] + tensor[:, 0, 16:]
    return tensor[:, :2] + tensor[:, 2:]


def program(
    x,
    w,
    out,
    rows,
    depth,
    single,
    local,
    quad,
    *,
    decoder=False,
    block=False,
    fold=False,
    gather=False,
    half=False,
    expansion=None,
    up_rows=None,
    up_vector=False,
    up_block=False,
):
    import ttnn

    from ..layer import buffer, kernel, workers

    coords, cores = workers(24 if depth == 36 else 72)
    compute = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False
    )
    compute.enable_trisc2_rvv = True
    flags = [
        ("INK_MASK_DEPTH", str(depth)),
        ("INK_MASK_ROWS", str(rows)),
        ("INK_MASK_SINGLE", str(int(single))),
        ("INK_MASK_LOCAL", str(int(local))),
        ("INK_MASK_QUAD", str(int(quad))),
    ]
    if decoder:
        assert (rows, depth, single, local, quad) == (1, 24, False, True, True)
        flags.append(("INK_MASK_DECODER", "1"))
        if block:
            flags.append(("INK_WO_MASK_BLOCK", "1"))
    if fold:
        assert (rows, single, local, quad) == (1, False, True, True) and depth in (24, 36)
        assert 1 <= int(fold) <= 4
        flags.append(("INK_MASK_FOLD", str(int(fold))))
        if int(fold) > 1:
            flags.append(("INK_MASK_FOLD_FEW", "1"))
        if gather:
            flags.append(("INK_MASK_FOLD_GATHER", "1"))
    if expansion:
        assert fold and not gather and expansion in ("bits", "rows")
        flags.append((f"INK_MASK_FOLD_{expansion.upper()}", "1"))
    if half:
        assert decoder and depth == 24
        flags.append(("INK_HALF_WO", "1"))
    pages = (72 if depth == 24 else 24) if fold else (72 if decoder else 16)
    arguments = []
    if up_rows is not None:
        assert (rows, depth, single, local, quad) == (1, 2, False, True, False)
        assert 1 <= up_rows <= 16
        flags.append(("INK_CTRL_UP_INPUT", "1"))
        if up_vector:
            flags.append(("INK_CTRL_UP_VECTOR", "1"))
        if up_block:
            flags.append(("INK_CTRL_UP_BLOCK", "1"))
        pages = 36
        arguments = [(c, [up_rows]) for c in coords]
    file = "../controller/local.cpp"
    return ttnn.ProgramDescriptor(
        kernels=[
            kernel(
                file,
                cores,
                [w],
                ttnn.ReaderConfigDescriptor(),
                [(c, [i, w.buffer_address()]) for i, c in enumerate(coords)],
                flags,
            ),
            kernel(
                file,
                cores,
                [x, out],
                ttnn.WriterConfigDescriptor(),
                [(c, [i, x.buffer_address(), out.buffer_address()]) for i, c in enumerate(coords)],
                flags,
            ),
            kernel(file, cores, [], compute, arguments, flags),
        ],
        cbs=[
            buffer(cores, 3 if half else 0, ttnn.bfloat16, rows * depth),
            buffer(cores, 1, ttnn.bfloat16, 16 if depth == 24 else 12),
            buffer(cores, 2, ttnn.bfloat16, pages),
            *([buffer(cores, 11, ttnn.float32, 6)] if fold else []),
            buffer(cores, 16, ttnn.float32, 6 if depth == 2 else rows),
        ],
        semaphores=[],
    )


def check_projection(mesh, name, visit, rows, depth, x, base, full, golden, merged):
    import ttnn

    from ..platform_probe import traced_us

    workers = 24 if depth == 36 else 72
    tiles = 6 if depth == 2 else rows
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([workers * tiles, 32, 32]), ttnn.float32, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
    )
    errors = []

    def read():
        return torch.cat([ttnn.to_torch(t).view(workers, tiles, 32, 32).clone() for t in ttnn.get_device_tensors(out)])

    reference = {}
    for tag in ("ordinary", "expanded", "local", "expanded4", "local4"):
        quad = tag.endswith("4")
        if tiles != 1 and quad:
            continue
        local = tag.startswith("local")
        weights = full if tag.startswith("expanded") else base
        desc = program(x, weights, out, rows, depth, tag == "ordinary", local, quad)

        def launch():
            ttnn.generic_op([x, weights, out], desc)

        print("launch", name, visit, rows, tag, flush=True)
        launch()
        initial = read()
        us = traced_us(mesh, launch, repeats=16)
        actual = read()
        torch.testing.assert_close(initial, actual, atol=0, rtol=0)
        error = float((actual.double() - golden).norm() / golden.norm())
        value = combine(actual, rows) if depth == 24 else actual[:, :, :16] + actual[:, :, 16:]
        final = float((value.double() - merged).norm() / merged.norm())
        print(name, visit, rows, tag, "us", round(us, 3), "term", error, "merged", final, flush=True)
        errors.append((tag, error))
        if local:
            torch.testing.assert_close(actual, reference[quad], atol=0, rtol=0)
            print(name, "exact", visit, rows, tag, actual.numel(), flush=True)
        elif tag.startswith("expanded"):
            reference[quad] = actual
    return errors


def measure(mesh, visit, params, data):
    from ..decoder.weights import put

    values = (data["context"].flatten(1) * data["gate"]).chunk(4, dim=1)
    dense = [output(params, r) for r in range(4)]
    assert all(torch.equal(v.bfloat16().float(), v) for v in dense)
    base = put(mesh, [v.bfloat16() for v in dense], tile=True)
    full = put(mesh, [pack_masks(v.bfloat16()) for v in dense], tile=True)
    errors = []
    for rows in (1, 4):
        packed = [split_input(value, rows) for value in values]
        x = put(mesh, packed, tile=True)
        expected = []
        target = []
        for value, src, w in zip(values, packed, dense, strict=True):
            terms = src.view(24, rows, 32, 32).permute(1, 2, 0, 3).reshape(rows, 32, 768)
            expected.append(torch.einsum("rmk,nkc->nrmc", terms.double(), w.double()))
            fp32 = value[:16] if rows == 1 else torch.stack((value, value.roll(7, 0)))
            target.append(torch.einsum("...k,nkc->n...c", fp32.double(), w.double()))
        golden, merged = torch.cat(expected), torch.cat(target)

        errors.extend(check_projection(mesh, "WO", visit, rows, 24, x, base, full, golden, merged))
    return errors


def controller_inputs(ckpt, params, data):
    """Rebuild the two inputs immediately before each linear projection."""
    from ...reference.model import read_blocks, rms
    from .packing import BRANCHES

    index = data["layer"]
    blocks = data["blocks"].unbind(1)
    q = ckpt.tensor(f"attn_res.attn_queries.{index-1}")
    state = read_blocks((*blocks, data["input"]), q).expand(-1, 3, -1)
    if index % ckpt.config["n_layers_per_attn_res_block"] == 0:
        blocks = (*blocks, data["input"])
    mq = ckpt.tensor(f"attn_res.mlp_queries.{index}")
    mlp = read_blocks((*blocks, data["residual"]), mq)
    states = torch.cat((state, mlp), dim=1)
    eps = ckpt.config["rms_norm_eps"]
    pair = torch.cat((rms(states, eps), rms(data["messages"], eps)), dim=-1)[:16].transpose(0, 1)
    down = torch.stack([params[f"controllers.{branch}.down_weight"] for branch in BRANCHES])
    latent = torch.bmm(pair, down.transpose(1, 2))
    shards = pair.reshape(4, 16, 4, 1152).transpose(1, 2).repeat_interleave(2, dim=1)
    return shards, latent[:, None].expand(-1, 24, -1, -1)


def controller_case(values, weights):
    """Rotate the four branches across ranks with three simultaneous groups per rank."""
    lanes = weights.shape[1]
    high = values.bfloat16()
    terms = torch.cat((high, (values - high.float()).bfloat16()), dim=2)
    expected = torch.einsum("glrk,glckn->glcrn", terms.double(), weights.double())
    merged = torch.einsum("glrk,glckn->glcrn", values.double(), weights.double())

    def rotate(tensor):
        return [tensor.roll(rank, 0)[:3].reshape(lanes * 3, *tensor.shape[2:]) for rank in range(4)]

    inputs = rotate(terms)
    banks = [w.reshape(-1, 32, 32) for w in rotate(weights)]
    return inputs, banks, torch.cat(rotate(expected)), torch.cat(rotate(merged))


def measure_controller(mesh, ckpt, visit, params, data):
    from ..decoder.weights import put
    from .packing import controller_weights

    banks = controller_weights(params).view(4, 576, 32, 32)
    pair, latent = controller_inputs(ckpt, params, data)
    errors = []
    for name, values, weights in (
        ("down", pair, banks[:, :288].reshape(4, 8, 1, 1152, 32)),
        ("up", latent, banks[:, 288:].reshape(4, 24, 6, 64, 32)),
    ):
        inputs, dense, golden, merged = controller_case(values, weights)
        x = put(mesh, inputs, tile=True)
        base = put(mesh, dense, tile=True)
        full = put(mesh, [pack_masks(v) for v in dense], tile=True)
        depth = values.shape[-1] // 32
        errors.extend(check_projection(mesh, name, visit, 1, depth, x, base, full, golden, merged))
    return errors


def main():
    import ttnn

    from ...reference.weights import Checkpoint
    from ...serving.launch import CHECKPOINT
    from ..roofline import VISITS

    parser = argparse.ArgumentParser()
    parser.add_argument("--visits", nargs="+", type=int)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--both", action="store_true", help="Also measure both controller matrices on applicable visits")
    mode.add_argument("--controller", action="store_true", help="Run only the two controller projections")
    args = parser.parse_args()
    visits = args.visits or ([18, 23, 30, 35, 41] if args.controller else [0, 5, 18, 23, 47])
    if args.controller and not all(18 <= v < 42 for v in visits):
        parser.error("Choose visits with controller messages")
    torch.set_num_threads(4)
    ckpt = Checkpoint(CHECKPOINT)
    golden = Path(os.environ["INKLING_LOCAL"]).parent / "reference/artifacts/micro_fp32"
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    mesh = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(1, 4), l1_small_size=24576, trace_region_size=33554432)
    try:
        errors = []
        for visit in visits:
            params = ckpt.layer(VISITS[visit], experts=None)
            data = torch.load(golden / f"layer_{visit:02}.pt", weights_only=True, map_location="cpu", mmap=True)
            if not args.controller:
                errors.extend(measure(mesh, visit, params, data))
            if args.controller or (args.both and 18 <= visit < 42):
                errors.extend(measure_controller(mesh, ckpt, visit, params, data))
        assert all(e < (1e-3 if tag == "ordinary" else 4e-6) for tag, e in errors)
    finally:
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)


if __name__ == "__main__":
    main()
