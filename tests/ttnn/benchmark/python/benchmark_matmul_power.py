#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Power, and the clock a chip settles on, for different MVMUL orders of the Blackhole matmul.

    python tests/ttnn/benchmark/python/benchmark_matmul_power.py [--chip N] [--fidelity LoFi|HiFi2|HiFi3|HiFi4]

A 32x32 tile product is 16 MVMULs per fidelity phase. All orders do the same 16, with the same results and cycles:

    nested  the order of main: K half, SrcB row face, SrcA column face, SrcB half. 24 source moves a tile product
    hold    each SrcA face stays for four MVMULs. 18 moves, the fewest possible
    gray    one of SrcA column, SrcB row face, SrcB half changes per MVMUL (a 3-bit Gray code). 18, of the cheapest kinds
    llk     whatever the LLK of this tree records (a control: on main it must match nested)

Measured on the four chips of a QuietBox 2 (p300c, 125 W a chip), change against nested, mean of the chips:

    LoFi bfp8 x bfp4    hold  -4.6% energy  +3.0% speed     gray  -8.3% energy  +5.5% speed
    HiFi2 bf16 x bf16   hold  -5.6% energy  +4.7% speed     gray  -9.8% energy  +8.6% speed

Every core multiplies the same random tiles from its L1 over and over (no DRAM, no NoC). The kernel lets the LLK set up
its matmul, then records another order over the LLK's in the replay buffer, so no LLK file is changed. Two loads:

    energy  a few cores (--energy-cores), meant to stay under the power limit: energy of a tile product above idle
    limit   all cores, meant to reach the power limit: the clock that the firmware settles on, and the speed

Clock and power are the driver's sensors, sampled after --settle seconds of load. The clock is checked against the cores'
own cycle counters. The orders take turns within a round, and are compared with the first order in the same round.

To test an LLK change, apply it and compare its order with the ones here: --orders nested,gray,llk.

To measure other work: `with Sensors(chip) as s: ...`, then `s.mean(t0, t1)` for a window of time.time().
Needs a Blackhole and a tt-kmd with the sensors in /sys/class/tenstorrent. Leave the chip to this script while it runs.
Exit code 1 if an output differs in any bit from that of the first order, or if the sensors contradict the cores.
"""

import argparse
import glob
import hashlib
import json
import os
import subprocess
import sys
import time

FIELDS = ("mhz", "watts", "volts", "celsius")


def sensor_files(chip):
    base = f"/sys/class/tenstorrent/tenstorrent!{chip}"
    hwmon = glob.glob(f"{base}/device/hwmon/hwmon*")
    if not os.path.exists(f"{base}/tt_aiclk") or not hwmon:
        sys.exit(f"No clock or power sensors under {base}: this needs a newer tt-kmd, or another --sensor")
    names = (f"{base}/tt_aiclk", f"{hwmon[0]}/power1_input", f"{hwmon[0]}/in0_input", f"{hwmon[0]}/temp1_input")
    return [open(n, "rb", buffering=0) for n in names]


def read_sensors(files):
    mhz, uw, mv, mc = (int(os.pread(f.fileno(), 32, 0)) for f in files)
    return mhz, uw / 1e6, mv / 1e3, mc / 1e3


class Sensors:
    """Samples a chip's sensors every 5 ms in a process of its own (the firmware refreshes them about every 100 ms)."""

    def __init__(self, chip):
        self.chip, self.rows = chip, []

    def __enter__(self):
        command = [sys.executable, os.path.abspath(__file__), "--sample", str(self.chip)]
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        self.rows.append(self.parse(self.process.stdout.readline()))  # it is running
        return self

    def __exit__(self, *_):
        out, _ = self.process.communicate()  # closes its stdin, which ends it
        self.rows += [self.parse(line) for line in out.splitlines()]

    @staticmethod
    def parse(line):
        return [float(v) for v in line.split()]

    def mean(self, start, end):
        rows = [r[1:] for r in self.rows if start <= r[0] <= end]
        assert rows, "no sensor samples in this window"
        return dict(zip(FIELDS, (sum(c) / len(rows) for c in zip(*rows))))


def sample(chip):
    """The sampling process: prints time and sensors until its stdin closes."""
    import threading

    stop = threading.Event()
    threading.Thread(target=lambda: (sys.stdin.read(), stop.set()), daemon=True).start()
    files, rows = sensor_files(chip), []
    line = lambda: " ".join(f"{v:.4f}" for v in (time.time(), *read_sensors(files)))
    print(line(), flush=True)
    while not stop.wait(0.005):
        rows.append(line())
    print("\n".join(rows), flush=True)


KERNEL = r"""
#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"

#define NESTED 1
#define HOLD 2
#define GRAY 3

constexpr uint32_t CT = get_compile_time_arg_val(0), RT = get_compile_time_arg_val(1), KT = get_compile_time_arg_val(2);

#ifdef TRISC_MATH
namespace order {
using namespace ckernel;

#define SET_MOD(slot, a_incr, a_cr, b_incr, b_cr, d_incr, d_cr)            \
    addr_mod_t{                                                           \
        .srca = {.incr = a_incr, .clr = 0, .cr = a_cr},                   \
        .srcb = {.incr = b_incr, .clr = 0, .cr = b_cr},                   \
        .dest = {.incr = d_incr, .clr = 0, .cr = d_cr}}                   \
        .set(slot)
#define MV(slot, dest_row) TTI_MVMUL(p_setrwc::CLR_NONE, 0, slot, dest_row)

// A tile's last MVMUL, as the LLK's: ADDR_MOD_5 resets the counters and steps the fidelity phase. At LoFi it also
// releases the source that gets a new tile (above LoFi the MOP does).
template <uint32_t DEST_ROW>
inline __attribute__((always_inline)) void last() {
    if constexpr (is_high_fidelity(MATH_FIDELITY)) {
        TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_5, DEST_ROW);
    } else if constexpr (CT >= RT) {
        TTI_MVMUL(p_setrwc::CLR_A, 0, ADDR_MOD_5, DEST_ROW);
    } else {
        TTI_MVMUL(p_setrwc::CLR_B, 0, ADDR_MOD_5, DEST_ROW);
    }
}

// Records an order in place of the LLK's. The LLK's MOP replays these 16 slots once a fidelity phase. Comments: the
// SrcB face (in0) and SrcA face (in1) of each MVMUL. SrcA and SrcB counters wrap at 64 rows.
inline void record() {
    TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::MATH);
#if ORDER == NESTED  // DEST steps by the address mods, as on main
    SET_MOD(ADDR_MOD_0, 0, 0, 8, 0, 8, 0);
    SET_MOD(ADDR_MOD_1, 16, 0, 0, 1, 8, 0);
    SET_MOD(ADDR_MOD_2, 0, 1, 32, 1, 8, 0);
    SET_MOD(ADDR_MOD_4, 32, 1, 48, 1, 0, 1);
    load_replay_buf(ckernel::math::replay_buf_offset, 16, [] {
        MV(ADDR_MOD_0, 0); MV(ADDR_MOD_1, 0);  // B0A0 B0A0
        MV(ADDR_MOD_0, 0); MV(ADDR_MOD_2, 0);  // B0A1 B0A1
        MV(ADDR_MOD_0, 0); MV(ADDR_MOD_1, 0);  // B2A0 B2A0
        MV(ADDR_MOD_0, 0); MV(ADDR_MOD_4, 0);  // B2A1 B2A1
        MV(ADDR_MOD_0, 0); MV(ADDR_MOD_1, 0);  // B1A2 B1A2
        MV(ADDR_MOD_0, 0); MV(ADDR_MOD_2, 0);  // B1A3 B1A3
        MV(ADDR_MOD_0, 0); MV(ADDR_MOD_1, 0);  // B3A2 B3A2
        MV(ADDR_MOD_0, 0); last<0>();          // B3A3 B3A3
    });
#elif ORDER == HOLD  // each MVMUL gives its DEST row
    SET_MOD(ADDR_MOD_0, 0, 0, 8, 0, 0, 0);
    SET_MOD(ADDR_MOD_1, 0, 0, 24, 0, 0, 0);
    SET_MOD(ADDR_MOD_2, 16, 0, 0, 0, 0, 0);
    SET_MOD(ADDR_MOD_4, 16, 0, 48, 0, 0, 0);
    load_replay_buf(ckernel::math::replay_buf_offset, 16, [] {
        MV(ADDR_MOD_0, 0); MV(ADDR_MOD_1, 8); MV(ADDR_MOD_0, 32); MV(ADDR_MOD_2, 40);    // B0A0 B0A0 B2A0 B2A0
        MV(ADDR_MOD_1, 56); MV(ADDR_MOD_0, 16); MV(ADDR_MOD_1, 24); MV(ADDR_MOD_4, 48);  // B2A1 B0A1 B0A1 B2A1
        MV(ADDR_MOD_0, 0); MV(ADDR_MOD_1, 8); MV(ADDR_MOD_0, 32); MV(ADDR_MOD_2, 40);    // B1A2 B1A2 B3A2 B3A2
        MV(ADDR_MOD_1, 56); MV(ADDR_MOD_0, 16); MV(ADDR_MOD_1, 24); last<48>();          // B3A3 B1A3 B1A3 B3A3
    });
#elif ORDER == GRAY  // each MVMUL gives its DEST row
    SET_MOD(ADDR_MOD_0, 16, 0, 0, 0, 0, 0);
    SET_MOD(ADDR_MOD_1, 0, 0, 32, 0, 0, 0);
    SET_MOD(ADDR_MOD_2, 48, 0, 0, 0, 0, 0);
    SET_MOD(ADDR_MOD_3, 32, 0, 8, 0, 0, 0);
    SET_MOD(ADDR_MOD_4, 0, 0, 8, 0, 0, 0);
    load_replay_buf(ckernel::math::replay_buf_offset, 16, [] {
        MV(ADDR_MOD_0, 0); MV(ADDR_MOD_1, 16); MV(ADDR_MOD_2, 48); MV(ADDR_MOD_4, 32);  // B0A0 B0A1 B2A1 B2A0
        MV(ADDR_MOD_0, 40); MV(ADDR_MOD_1, 56); MV(ADDR_MOD_2, 24); MV(ADDR_MOD_3, 8);  // B2A0 B2A1 B0A1 B0A0
        MV(ADDR_MOD_0, 0); MV(ADDR_MOD_1, 16); MV(ADDR_MOD_2, 48); MV(ADDR_MOD_4, 32);  // B1A2 B1A3 B3A3 B3A2
        MV(ADDR_MOD_0, 40); MV(ADDR_MOD_1, 56); MV(ADDR_MOD_2, 24); last<8>();          // B3A2 B3A3 B1A3 B1A2
    });
#endif
}
}  // namespace order
#endif

void kernel_main() {
    const uint32_t blocks = get_arg_val<uint32_t>(0);
    volatile tt_l1_ptr uint32_t* result = (volatile tt_l1_ptr uint32_t*)get_arg_val<uint32_t>(1);
    compute_kernel_hw_startup<SrcOrder::Reverse>(0, 1, 16);
    matmul_block_init(0, 1, 0, CT, RT, KT);
#if ORDER
    MATH((order::record()));
#endif
    cb_reserve_back(16, CT * RT);
#ifdef TRISC_UNPACK
    uint64_t cycles = 0;
    uint32_t then = reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L);
#endif
    for (uint32_t n = 0; n < blocks; n++) {
        tile_regs_acquire();
        for (uint32_t k = 0; k < KT; k++) {
            // matmul_block, without its switch to the throttled sequence when the firmware asks for it: that would
            // record the LLK's order again
            UNPACK((llk_unpack_AB_matmul(0, 1, k, k * CT, CT, RT, KT)));
            MATH((llk_math_matmul<MATH_FIDELITY, 0>(0, CT, RT)));
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t t = 0; t < CT * RT; t++) {
            pack_tile<true>(t, 16, t);  // over the last block's, which was the same
        }
        tile_regs_release();
#ifdef TRISC_UNPACK
        const uint32_t now = reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L);
        cycles += now - then;
        then = now;
#endif
    }
#ifdef TRISC_UNPACK
    result[0] = (uint32_t)cycles;
    result[1] = (uint32_t)(cycles >> 32);
#endif
}
"""

ORDERS = {"llk": 0, "nested": 1, "hold": 2, "gray": 3}
PHASES = {"LoFi": 1, "HiFi2": 2, "HiFi3": 3, "HiFi4": 4}
CT, RT, KT = 4, 2, 16  # a block: 2 x 4 output tiles, 16 tiles of inner dimension
PRODUCTS = CT * RT * KT  # tile products a block


class Load:
    """The matmul loop on some of the cores of a device."""

    def __init__(self, ttnn, device, args):
        import torch

        self.ttnn, self.device, self.args = ttnn, device, args
        grid = device.compute_with_storage_grid_size()
        self.grid = (grid.x, grid.y)
        self.cores = [(x, y) for y in range(grid.y) for x in range(grid.x)]
        torch.manual_seed(0)
        in0, in1 = torch.randn(1, 1, 32 * RT * KT, 32), torch.randn(1, 1, 32 * CT * KT, 32)
        dtypes = {"bfp4": ttnn.bfloat4_b, "bfp8": ttnn.bfloat8_b, "bf16": ttnn.bfloat16}
        self.in0 = self.sharded(in0, dtypes[args.in0])
        self.in1 = self.sharded(in1, dtypes[args.in1])
        self.out = self.sharded(torch.zeros(1, 1, 32 * CT * RT, 32), ttnn.bfloat16)
        self.result = self.sharded(
            torch.zeros(1, 1, 1, 32, dtype=torch.int32), ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT
        )

    def sharded(self, tensor, dtype, layout=None):
        """The same tiles in the L1 of every core."""
        ttnn = self.ttnn
        config = ttnn.create_sharded_memory_config(
            tuple(tensor.shape[-2:]),
            core_grid=self.core_range([(0, 0), (self.grid[0] - 1, self.grid[1] - 1)], corners=True),
            strategy=ttnn.ShardStrategy.HEIGHT,
            use_height_and_width_as_shard_shape=True,
        )
        everywhere = tensor.repeat(1, 1, len(self.cores), 1)
        layout = layout or ttnn.TILE_LAYOUT
        return ttnn.from_torch(everywhere, dtype=dtype, layout=layout, device=self.device, memory_config=config)

    def core_range(self, cores, corners=False):
        ttnn = self.ttnn
        point = lambda c: ttnn.CoreCoord(*c)
        pairs = [cores] if corners else [(c, c) for c in cores]
        return ttnn.CoreRangeSet([ttnn.CoreRange(point(a), point(b)) for a, b in pairs])

    def spread(self, count):
        """`count` cores, evenly over the grid."""
        return [self.cores[int((i + 0.5) * len(self.cores) / count)] for i in range(count)]

    def run(self, order, cores, blocks):
        """Runs `blocks` blocks on each core. Returns the start and end on the host, and the cycles (mean of the cores)."""
        ttnn = self.ttnn
        runtime_args = ttnn.RuntimeArgs()
        for x, y in cores:
            runtime_args[x][y] = [blocks, self.result.buffer_address()]
        kernel = ttnn.KernelDescriptor(
            kernel_source=KERNEL,
            source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
            core_ranges=self.core_range(cores),
            compile_time_args=[CT, RT, KT],
            defines=[("ORDER", str(ORDERS[order]))],
            runtime_args=runtime_args,
            config=ttnn.ComputeConfigDescriptor(
                math_fidelity=getattr(ttnn.MathFidelity, self.args.fidelity), fp32_dest_acc_en=self.args.fp32
            ),
        )
        buffers = [
            ttnn.cb_descriptor_from_sharded_tensor(i, t) for i, t in ((0, self.in0), (1, self.in1), (16, self.out))
        ]
        program = ttnn.ProgramDescriptor(kernels=[kernel], semaphores=[], cbs=buffers)
        start = time.time()
        ttnn.generic_op([self.in0, self.in1, self.result, self.out], program)
        ttnn.synchronize_device(self.device)
        end = time.time()
        words = ttnn.to_torch(self.result).reshape(len(self.cores), 32).tolist()
        index = {c: i for i, c in enumerate(self.cores)}
        cycles = [(words[index[c]][0] & 0xFFFFFFFF) + ((words[index[c]][1] & 0xFFFFFFFF) << 32) for c in cores]
        return start, end, sum(cycles) / len(cycles)

    def output_hash(self, cores):
        out = self.ttnn.to_torch(self.out).float().reshape(len(self.cores), -1)
        index = {c: i for i, c in enumerate(self.cores)}
        return hashlib.sha256(out[[index[c] for c in cores]].contiguous().numpy().tobytes()).hexdigest()[:12]


def measure(load, order, cores, sensor, args):
    """One order on some cores: idle, then --settle seconds of load that do not count, then --seconds that do."""
    _, _, cycles = load.run(order, cores, 2000)  # compiles, and tells how long a block takes
    per_block = cycles / 2000
    blocks = lambda seconds: int(seconds * 1.35e9 / per_block)
    files, waited = sensor_files(sensor), time.time()
    while time.time() - waited < args.max_rest:  # every run starts equally cool: leakage grows with temperature
        time.sleep(0.05)
        if time.time() - waited > 1 and read_sensors(files)[3] <= args.start_celsius:
            break
    with Sensors(sensor) as sensors:
        time.sleep(0.5)
        begin = time.time()
        load.run(order, cores, blocks(args.settle))
        start, end, cycles = load.run(order, cores, blocks(args.seconds))
        time.sleep(0.05)
    idle, loaded = sensors.mean(begin - 0.35, begin - 0.02), sensors.mean(start + 0.1, end - 0.02)
    products = blocks(args.seconds) * PRODUCTS
    per_second = products * len(cores) / (end - start)
    return dict(
        order=order,
        cores=len(cores),
        **loaded,
        idle_watts=idle["watts"],
        start_celsius=idle["celsius"],
        core_mhz=cycles / (end - start) / 1e6,
        cycles_per_product=cycles / products,
        math_percent=100 * 16 * PHASES[args.fidelity] * products / cycles,
        gproducts_per_second=per_second / 1e9,
        nj_per_product=(loaded["watts"] - idle["watts"]) / per_second * 1e9,
        output=load.output_hash(cores),
    )


def report(rows, args):
    """Prints both tables. Returns the problems found."""
    base, problems = args.orders[0], []
    for name, value, better, unit in (
        ("energy", "nj_per_product", "energy", "nJ a product"),
        ("limit", "gproducts_per_second", "speed", "G products/s"),
    ):
        runs = [r for r in rows if r["load"] == name]
        if not runs:
            continue
        print(
            f"\n{name}: {runs[0]['cores']} cores, mean of {args.rounds} rounds, change against {base} (range over rounds)"
        )
        print(f"  {'order':7} {'MHz':>5} {'W':>6} {'V':>6} {'C':>5} {'cycles':>7} {'math':>5} {unit:>13}  {better}")
        for order in args.orders:
            mine = [r for r in runs if r["order"] == order]
            mean = lambda key: sum(r[key] for r in mine) / len(mine)
            change = [
                100 * (r[value] / b[value] - 1)
                for r in mine
                for b in runs
                if (b["order"], b["round"]) == (base, r["round"])
            ]
            text = (
                "" if order == base else f"{sum(change) / len(change):+.1f}% ({min(change):+.1f} to {max(change):+.1f})"
            )
            print(
                f"  {order:7} {mean('mhz'):5.0f} {mean('watts'):6.1f} {mean('volts'):6.3f} {mean('celsius'):5.1f} "
                f"{mean('cycles_per_product'):7.2f} {mean('math_percent'):4.0f}% {mean(value):13.3f}  {text}"
            )
        slow, fast = min(r["mhz"] for r in runs), max(r["mhz"] for r in runs)
        if name == "energy" and fast - slow > 5:
            print("  The clock differs between runs: use fewer --energy-cores, or the energies are not comparable.")
        if name == "limit" and slow > 0.99 * max(r["mhz"] for r in rows) and fast - slow < 5:
            print(
                "  The clock did not move: the chip is not at its power limit here (or at its lowest clock). Compare the watts."
            )
    if (
        len({r["output"] for r in rows if r["load"] == "limit"}) > 1
        or len({r["output"] for r in rows if r["load"] == "energy"}) > 1
    ):
        problems.append("the outputs of the orders differ")
    worst = max(rows, key=lambda r: abs(r["mhz"] / r["core_mhz"] - 1))
    if abs(worst["mhz"] / worst["core_mhz"] - 1) > 0.03:
        problems.append(
            f"the sensors say {worst['mhz']:.0f} MHz and the cores {worst['core_mhz']:.0f}: wrong --sensor, or the clock had not settled"
        )
    print(
        "\noutputs: "
        + ("DIFFERENT" if "the outputs of the orders differ" in problems else "the same bits in every run")
    )
    return problems


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--chip", type=int, default=0, help="the chip to use; the only one this process opens")
    parser.add_argument("--sensor", type=int, help="its number in /sys/class/tenstorrent, if that is not --chip")
    parser.add_argument(
        "--orders", default="nested,hold,gray", help=f"of {','.join(ORDERS)}; the first is the reference"
    )
    parser.add_argument("--loads", default="energy,limit")
    parser.add_argument("--fidelity", default="LoFi", choices=PHASES)
    parser.add_argument("--in0", default="bfp8", choices=("bfp4", "bfp8", "bf16"), help="goes to SrcB")
    parser.add_argument("--in1", default="bfp4", choices=("bfp4", "bfp8", "bf16"), help="goes to SrcA")
    parser.add_argument("--fp32", action="store_true", help="32-bit DEST")
    parser.add_argument("--energy-cores", type=int, default=30)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--settle", type=float, default=1.0, help="seconds of load before measuring")
    parser.add_argument("--seconds", type=float, default=1.0, help="seconds measured")
    parser.add_argument("--max-rest", type=float, default=5.0, help="seconds to wait at most for the chip to cool down")
    parser.add_argument("--json", help="also write every run to this file")
    parser.add_argument("--sample", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.sample is not None:
        return sample(args.sample)
    args.orders, args.loads = args.orders.split(","), args.loads.split(",")
    unknown = set(args.orders) - set(ORDERS) | set(args.loads) - {"energy", "limit"}
    if unknown:
        parser.error(f"unknown: {', '.join(sorted(unknown))}")
    sensor = args.chip if args.sensor is None else args.sensor
    args.start_celsius = read_sensors(sensor_files(sensor))[3] + 3

    os.environ["TT_VISIBLE_DEVICES"] = str(args.chip)
    with open(f"/sys/class/tenstorrent/tenstorrent!{sensor}/tt_card_type") as card:
        if card.read().startswith("p300"):  # one chip of a two-chip board has no mesh descriptor of its own
            root = os.path.abspath(os.path.join(os.path.dirname(__file__), *[".."] * 4))
            path = f"{root}/tt_metal/fabric/mesh_graph_descriptors/p150_mesh_graph_descriptor.textproto"
            os.environ.setdefault("TT_MESH_GRAPH_DESC_PATH", path)
    import ttnn

    device, rows = ttnn.open_device(device_id=0), []
    try:
        if device.arch() != ttnn.device.Arch.BLACKHOLE:
            sys.exit("These orders are for Blackhole")
        load = Load(ttnn, device, args)
        sets = {"energy": load.spread(min(args.energy_cores, len(load.cores))), "limit": load.cores}
        for number in range(args.rounds):
            turn = args.orders if number % 2 == 0 else args.orders[::-1]
            for name in args.loads:
                for order in turn:
                    row = dict(load=name, round=number, **measure(load, order, sets[name], sensor, args))
                    rows.append(row)
                    print(
                        f"round {number + 1} {name:6} {order:7} {row['mhz']:5.0f} MHz (cores: {row['core_mhz']:.0f}) "
                        f"{row['watts']:6.1f} W, idle {row['idle_watts']:.1f} W, from {row['start_celsius']:.1f} C, {row['output']}",
                        flush=True,
                    )
    finally:
        ttnn.close_device(device)
    config = f"{args.fidelity}, {args.in0} x {args.in1}, {32 if args.fp32 else 16}-bit DEST, chip {args.chip}"
    print(f"\n{config}; everything in L1 (DRAM 0%)", end="")
    problems = report(rows, args)
    if args.json:
        with open(args.json, "w") as f:
            json.dump(dict(config=config, args=vars(args), runs=rows), f, indent=1)
    for problem in problems:
        print(f"PROBLEM: {problem}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
