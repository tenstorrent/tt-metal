# SPDX-License-Identifier: Apache-2.0
"""Standalone Blackhole GLM paired down projection. Run explicitly via scripts/run_safe_pytest.sh."""

import csv
import shutil
import statistics
from pathlib import Path

import torch
import ttnn
import pytest
from models.demos.deepseek_v3_d_p.tests.moe_block import test_moe_block_models as bench
from models.demos.deepseek_v3_d_p.tests.moe_block.block_cases import _bf16_gate, _bf16_experts

EXPERIMENT = Path(__file__).resolve().parent
cases = [bench.BlockCase("glm53", "xy4", 2560, layer=6, weights="random")]


def tap_hidden(tmp_path, marker):
    # Record the existing gathered CB address outside the head arena. Nothing is
    # copied on the timed path. The 2560 layout leaves this buffer intact.
    rel = Path("ttnn/cpp/ttnn/operations/experimental/moe_block/moe_head/device/kernels")
    shutil.copytree(rel, tmp_path / rel)
    for path in (tmp_path / rel).rglob("*.[ch]pp"):
        code = path.read_text().replace('#include "' + str(rel) + "/", '#include "' + str(tmp_path / rel) + "/")
        if path.name == "shared_expert_row_dataflow.cpp":
            key = "const uint32_t destination = get_write_ptr(cb_h_gathered);"
            assert code.count(key) == 1
            code = code.replace(
                key,
                key + f"""
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>({marker})[0]=destination;
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>({marker})[1]=h_gathered_tiles;""",
            )
        path.write_text(code)


def glm(case, mesh):
    # Only the shared expert and router run here. Avoid allocating the 256 routed experts.
    cfg = bench.MODELS[case.model].cfg
    g = torch.Generator().manual_seed(3)
    sd = {
        "gate_weights": _bf16_gate(cfg.NUM_ROUTED_EXPERTS, cfg.EMB_SIZE, g),
        "shared_expert_weights": _bf16_experts(1, cfg.EMB_SIZE, cfg.MOE_INTERMEDIATE_SIZE, g)[0],
        "routed_expert_weights": [],
    }
    return bench._setup(case, mesh, sd=sd)


@pytest.mark.parametrize(
    "case, mesh_device, device_params",
    bench._params(cases),
    indirect=["mesh_device", "device_params"],
)
def test_paired(case, mesh_device, device_params, monkeypatch, tmp_path):
    run = glm(case, mesh_device)
    n = case.chunk
    block = run.ffn._block(n, run.F)
    monkeypatch.setattr(run.ffn, "_routed", lambda *args, **kwargs: (None, None, None))
    weights = run.ffn._weights(block)
    arena = ttnn.allocate_tensor_on_device(block.arena_spec, mesh_device)
    addr = arena.buffer_address()
    timing = ttnn.from_torch(
        torch.zeros((1, 1, 120, 256), dtype=torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh_device,
        memory_config=ttnn.L1_MEMORY_CONFIG,
    )
    marker = timing.buffer_address()
    tap_hidden(tmp_path, marker)
    with monkeypatch.context() as ctx:
        ctx.chdir(tmp_path)
        head = ttnn.experimental.moe_block.moe_head(
            run.x_tt,
            weights.head,
            resources=block.resources,
            dtypes=block.dtypes,
            accumulators=block.accumulators,
            arena=arena,
        )
        ttnn.synchronize_device(mesh_device)
    down = run.ffn._host_sd_weights()["down"]
    dev = mesh_device

    def activation(sp, q, row):
        core = ttnn.CoreCoord(0, row // 2)
        chip = ttnn.MeshCoordinate(sp, q)
        at, count, *_ = ttnn.experimental.reload.read_core_l1(dev, core, marker, 32, chip)
        assert count == 32 and addr <= at and at + count * 2048 <= 1536 * 1024, (
            at,
            count,
            addr,
        )
        val = ttnn.experimental.reload.read_core_l1(dev, core, at, count * 2048, chip)
        a = torch.tensor(val, dtype=torch.long).int().view(torch.bfloat16).reshape(16, 2, 2, 2, 16, 16)
        return a[:, row % 2].permute(1, 3, 0, 2, 4).reshape(32, 512)

    targets = [ttnn.to_torch(y).reshape(160, 6144) for y in ttnn.get_device_tensors(head.shared_expert_output)[:16]]
    activations = [[[activation(sp, q, row) for q in range(4)] for row in range(20)] for sp in range(4)]
    mesh_device.disable_and_clear_program_cache()
    ttnn.deallocate(arena)
    ttnn.deallocate(timing)
    del head, arena, timing
    mesh_device.enable_program_cache()
    ttnn.synchronize_device(mesh_device)
    folder = EXPERIMENT

    def put(t, dtype):
        return ttnn.from_torch(
            torch.stack(t).unsqueeze(1).contiguous(),
            dtype=dtype,
            layout=ttnn.TILE_LAYOUT,
            device=dev,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensorToMesh(dev, dim=0),
        )

    stamp = ttnn.from_torch(
        torch.zeros((1, 1, 120, 256), dtype=torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=dev,
        memory_config=ttnn.L1_MEMORY_CONFIG,
    )
    hlist, wlist, rows = [], [], []
    layouts = []
    # Lay out eight 8-tile K panels per column, striped over the eight DRAM banks.
    for side in range(2):
        permutation = torch.full((64 * 96,), -1, dtype=torch.long)
        pages = {}
        widths = [9] * 10 + [6] if not side else [9] * 8 + [8] * 3
        for x, n in enumerate(widths):
            first = sum(widths[:x])
            for rank in range(8):
                bank = (x + rank) % 8
                page = first * 8 * 8 + bank
                pages[x, rank] = page
                permutation[page : page + n * 8 * 8 : 8] = torch.tensor(
                    [96 * (8 * rank + i) + first + j for i in range(8) for j in range(n)]
                )
        assert permutation.sort().values.tolist() == list(range(6144))

        layouts.append((permutation, pages))
    # Five local rows plus two for the following rank and three for the preceding rank.
    # Even ranks finish the lower 3072 columns, odd ranks the upper 3072.
    for chip in range(16):
        sp, q = divmod(chip, 4)
        side = q % 2
        permutation = layouts[side][0]
        ids = (
            [(5 * q + i) % 20 for i in range(5)]
            + [5 * ((q + 1) % 4) + i for i in range(2)]
            + [5 * ((q - 1) % 4) + i for i in range(2, 5)]
        )
        rows.append(ids)
        hlist.append(torch.cat([activations[sp][t][q] for t in range(20)]))
        dw = down[side * 3072 : (side + 1) * 3072].T.chunk(4, 0)
        ordered = torch.cat([dw[(q + src) % 4] for src in (0, 1, 3, 2)])
        tiles = ordered.reshape(64, 32, 96, 32).transpose(1, 2).reshape(6144, 32, 32)
        wlist.append(tiles[permutation].reshape(64, 96, 32, 32).transpose(1, 2).reshape(2048, 3072))
    hs = put(hlist, ttnn.bfloat16)
    ws = put(wlist, ttnn.bfloat8_b)
    out = put([torch.zeros(160, 6144, dtype=torch.bfloat16)] * 16, ttnn.bfloat16)
    ins = [hs, ws, out]

    ref = torch.stack(targets).bfloat16()
    ahead = 3

    mesh_program = ttnn.MeshProgramDescriptor()
    port_range = ttnn.CoreRange(ttnn.CoreCoord(11, 0), ttnn.CoreCoord(11, 3))
    ports = ttnn.CoreRangeSet([port_range])
    signals = [ttnn.create_global_semaphore(dev, ports, 0) for _ in range(4)]
    sync = [ttnn.get_global_semaphore_address(s) for s in signals]

    # The two neighboring compute groups overlap on exactly five rows.
    # Relay these rows once to supply the opposite rank's hidden slice.
    def relay(q, s):
        target = rows[(q + s) % 4]
        return [(j, target.index(t)) for j, t in enumerate(rows[q % 4]) if t in target]

    for q in range(4):
        assert sorted(j for s in (1, -1) for i, j in relay(q - s, s)) == list(range(10))
        assert [len(relay(q, s)) for s in (1, -1)] == [5, 5]
        assert rows[q][5:7] == rows[(q + 1) % 4][:2]
        assert rows[q][7:] == rows[(q - 1) % 4][2:5]
    for chip in range(16):
        sp, q = divmod(chip, 4)
        side = q % 2
        pages = layouts[side][1]
        cbs, kernels = [], []
        full = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(10, 9)), port_range])
        shared = [("arrived", 9), ("y_ready", 4), ("produced", 7), ("consumed", 8)]
        sem = [ttnn.SemaphoreDescriptor(id=i, core_ranges=full, initial_value=0) for i in range(12)]

        def loc(x, y):
            return dev.worker_core_from_logical_core(ttnn.CoreCoord(x, y))

        groups = (
            [(0, 9, 0, 9, 3, 1), (10, 10, 90, 6, 3, 0)] if side == 0 else [(0, 7, 0, 9, 3, 0), (8, 10, 72, 8, 4, 0)]
        )
        for x0, x1, first, n, width, forward in groups:
            grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x0, 0), ttnn.CoreCoord(x1, 9))])
            named = shared + [
                ("ahead", ahead),
                ("row_done", 0),
                ("turn", 1),
                ("col_done", 2),
                ("rows", 10),
                ("cols", 11),
                ("columns", n),
                ("width", width),
                ("forward", forward),
            ]

            config = ttnn.ComputeConfigDescriptor(
                math_fidelity=ttnn.MathFidelity.HiFi2,
                fp32_dest_acc_en=True,
                dst_full_sync_en=False,
            )
            modes = [ttnn.UnpackToDestMode.Default] * 64
            for i, (name, num, dtype, size) in enumerate(
                [
                    ("h", 192, ttnn.bfloat16, 2048),
                    ("w", 64 * n, ttnn.bfloat8_b, 1088),
                    ("scratch", 2 * n, ttnn.float32, 4096),
                    ("held", 2 * n, ttnn.float32, 4096),
                    ("packed", 2 * n, ttnn.bfloat16, 2048),
                    ("relay", n, ttnn.bfloat16, 2048),
                    ("out", n, ttnn.bfloat16, 2048),
                ]
            ):
                named.append((name, i))
                if name == "scratch":
                    modes[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
                fmt = ttnn.CBFormatDescriptor(buffer_index=i, data_format=dtype, page_size=size)
                if i == 0 and x0:
                    continue
                cbs.append(
                    ttnn.CBDescriptor(
                        total_size=size * num,
                        core_ranges=full if i == 0 else grid,
                        format_descriptors=[fmt],
                    )
                )
            config.unpack_to_dest_mode = modes
            rt = ttnn.RuntimeArgs()
            ct = ttnn.RuntimeArgs()
            for x in range(x0, x1 + 1):
                for y in range(10):
                    # Preserve the original rank-specific summation and BF16 rounding order.
                    d = 0 if y < 5 else (1 if y < 7 else -1)
                    order = sum(
                        ((d + offset) % 4) << (2 * i)
                        for i, offset in enumerate([2, 1, -1, 0] if forward else [2, -1, 1, 0])
                    )
                    ct[x][y] = [sum(i << (2 * (0, 1, 3, 2).index((order >> (2 * i)) & 3)) for i in range(4))]
                    rank = (y + x) % 10
                    rt[x][y] = [t.buffer_address() for t in ins] + [
                        stamp.buffer_address(),
                        y,
                        first + (x - x0) * n,
                        order,
                        x,
                        loc(x, y).y,
                        loc(0, y).x,
                        loc(10, y).x,
                        rank,
                        loc(x, y).x,
                        loc(x, 0).y,
                        loc(x, 9).y,
                        loc(x, (y + 1) % 10).y,
                        pages.get((x, rank), 0),
                        rows[q][y],
                        side,
                        loc(11, 0).x,
                        *[loc(11, p).y for p in range(4)],
                    ]
            ca = sum(
                [list(ttnn.TensorAccessorArgs(t).get_compile_time_args()) for t in ins],
                [],
            )
            row = ttnn.KernelDescriptor(
                kernel_source=str(folder / "row.cpp"),
                core_ranges=grid,
                compile_time_args=ca,
                named_compile_time_args=named,
                runtime_args=rt,
                config=ttnn.DataMovementConfigDescriptor(
                    processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0
                ),
            )
            column = ttnn.KernelDescriptor(
                kernel_source=str(folder / "window.cpp"),
                core_ranges=grid,
                compile_time_args=ca,
                named_compile_time_args=named,
                runtime_args=rt,
                config=ttnn.DataMovementConfigDescriptor(
                    processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_1
                ),
            )
            compute = ttnn.KernelDescriptor(
                kernel_source=str(folder / "pipelined.cpp"),
                core_ranges=grid,
                named_compile_time_args=named,
                runtime_args=ct,
                config=config,
            )

            kernels.extend([row, column, compute])
        # All cores share the first allocation. On ports it holds the outbound output halves.
        # The port-only buffer holds 80 outgoing, 80 received and 40 relayed hidden tiles,
        # followed by up to three incoming 48-tile output segments.
        cbs.insert(
            1,
            ttnn.CBDescriptor(
                total_size=344 * 2048,
                core_ranges=ports,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=7, data_format=ttnn.bfloat16, page_size=2048)],
            ),
        )
        tx, rx = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for p in range(4):
            s = 1 if p < 2 else -1
            rx[11][p] = [t.buffer_address() for t in ins] + [
                stamp.buffer_address(),
                p % 2,
                int(s == 1),
                side,
                *sync[1:],
                *rows[(q + s) % 4],
                *[j for i, j in relay(q - s, s)],
                *[loc(i, i).x for i in range(10)],
                *[loc(i, i).y for i in range(10)],
            ]
            tx[11][p] = [
                stamp.buffer_address(),
                loc(11, p).x,
                loc(11, p).y,
                loc(11, p ^ 2).y,
                int(s == 1),
                *sync,
                *[i for i, j in relay(q, s)],
            ]
        for source, rtargs, proc, noc in [
            ("stage.cpp", rx, ttnn.DataMovementProcessor.RISCV_0, ttnn.NOC.NOC_0),
            ("send.cpp", tx, ttnn.DataMovementProcessor.RISCV_1, ttnn.NOC.NOC_1),
        ]:
            kernels.append(
                ttnn.KernelDescriptor(
                    kernel_source=str(folder / source),
                    core_ranges=ports,
                    compile_time_args=ca,
                    named_compile_time_args=shared + [("wire", 7), ("h", 0)],
                    runtime_args=rtargs,
                    config=ttnn.DataMovementConfigDescriptor(processor=proc, noc=noc),
                )
            )
        prog = ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=sem)
        coord = ttnn.MeshCoordinate(sp, q)
        me = dev.get_fabric_node_id(coord)
        for p in range(4):
            peer = dev.get_fabric_node_id(ttnn.MeshCoordinate(sp, (q + (1 if p < 2 else -1)) % 4))
            fab = ttnn.setup_fabric_connection(dev, me, peer, p % 2, prog, ttnn.CoreCoord(11, p))
            prog.kernels[len(kernels) - 1].runtime_args[11][p].extend([peer.chip_id, int(peer.mesh_id), *fab])
        mesh_program[ttnn.MeshCoordinateRange(coord, coord)] = prog

    def launch():
        return ttnn.generic_op(ins, mesh_program)

    launch()
    ttnn.synchronize_device(dev)
    assert ref.isfinite().all() and ref.count_nonzero() > 0
    poison = ttnn.from_torch(
        torch.full((16, 1, 160, 6144), float("nan"), dtype=torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=dev,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensorToMesh(dev, dim=0),
    )
    ttnn.copy(poison, out)
    ttnn.synchronize_device(dev)
    tid = ttnn.begin_trace_capture(dev, cq_id=0)
    launch()
    ttnn.end_trace_capture(dev, tid, cq_id=0)

    all_stamps = []
    for it in range(10):
        ttnn.copy(poison, out)
        ttnn.synchronize_device(dev)
        ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
        ttnn.synchronize_device(dev)
        converted = torch.empty_like(ref)
        traces = []
        for i, shard in enumerate(ttnn.get_device_tensors(out)):
            converted[i] = ttnn.to_torch(shard).reshape(160, 6144)
            for x in range(12):
                for y in range(10 if x < 11 else 4):
                    ts = ttnn.experimental.reload.read_core_l1(
                        dev,
                        ttnn.CoreCoord(x, y),
                        stamp.buffer_address(),
                        32,
                        ttnn.MeshCoordinate(*divmod(i, 4)),
                    )
                    traces.append(list(ts))
        diff = ref.view(torch.int16) != converted.view(torch.int16)
        print("EXACT", it, int(diff.sum()), diff.numel(), flush=True)
        assert not diff.any()
        all_stamps.append(traces)
    ttnn.release_trace(dev, tid)

    # Time within a chip, from the first input reader to the last write acknowledgment.
    samples = []
    with (tmp_path / "timings.csv").open("w") as out_file:
        report = csv.writer(out_file)
        report.writerow(
            [
                "replay",
                "chip",
                "row",
                "first",
                "last",
                "pack",
                "written",
                "stage",
                "sent",
                "relayed",
                "delivered",
                "closed",
                "returned",
                "total",
            ]
        )
        for rep, traces in enumerate(all_stamps):
            spans = []
            for chip in range(16):
                local = traces[chip * 114 : (chip + 1) * 114]
                ref_tick = local[0][0]
                us = [[((t - ref_tick + 2**31) % 2**32 - 2**31) / 1350 for t in row] for row in local]
                start = min(min(t[0], t[4]) for t in us)
                ends = [max(t[col] for t in us[:110]) - start for col in (2, 7, 6, 1, 3)]
                ends += [max(t[col] for t in us[110:]) - start for col in (1, 5, 6, 2, 7, 3)]
                ends.append(max(ends))
                assert all(0 < v < 1000 for v in ends)
                report.writerow([rep, chip, *ends])
                spans.append(ends[-1])
            samples.append(max(spans))
    print("FABRIC STAGE US", statistics.median(samples), min(samples), max(samples))
