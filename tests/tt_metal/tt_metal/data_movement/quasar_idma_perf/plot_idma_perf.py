#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Plot the Quasar IDMA performance sweeps written by the ``QuasarIdmaPerf.*`` gtests.

Reads the per-gtest CSVs from ``$TT_METAL_HOME/generated/quasar_idma_perf/`` (the ``*_large.csv``
files of the 8 KB .. 64 KB gtests are merged with the <= 4 KB ones by test id) and writes four
figures, each with a CSV of the plotted values next to it:

* ``Quasar IDMA vs NOC Bandwidth``    tests 913/914 vs 920/921: pipelined L1 -> L1 copy bandwidth vs
                                       tile size, IDMA vs NOC loopback, 1 and 6 DM cores.
* ``Quasar IDMA Packet Size Sweep``   tests 915/916: bandwidth for every (tile size, MAX_BYTES_IN_PACKET)
                                       pair, request VC advancing per packet, 1 and 6 DM cores.
* ``Quasar IDMA Optimal Packet Size`` tests 915/916: best packet size per tile size vs no split.
* ``Quasar IDMA vs NOC 2KB Packets`` test 922 vs 913/914/920/921: pipelined bandwidth with MAX_BYTES_IN_PACKET
                                       fixed at 2 KB for every tile size, against the default packet size.
* ``Quasar IDMA vs NOC Serialized``   tests 917/919: one transaction in flight, latency per transaction
                                       and bandwidth, IDMA vs NOC, default and best packet size.

Bandwidth is in bytes per DM (overlay) clock cycle, the clock ``rdcycle`` counts.

Usage::

    python tests/tt_metal/tt_metal/data_movement/quasar_idma_perf/plot_idma_perf.py \\
        [--csv-dir $TT_METAL_HOME/generated/quasar_idma_perf] \\
        [--out-dir tests/tt_metal/tt_metal/data_movement/data/quasar]
"""

import argparse
import csv
import glob
import math
import os
import sys
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

IDMA_SWEEP = {913: 1, 914: 6}  # test id -> DM cores
NOC_SWEEP = {920: 1, 921: 6}
PACKET_SWEEP = {915: 1, 916: 6}
IDMA_SERIALIZED = 917
NOC_SERIALIZED = 919
FIXED_PACKET = 922

IDMA_1_ENGINE = 16  # B/cycle, one IDMA engine
IDMA_8_ENGINES = 128  # B/cycle, all eight IDMA engines

# Colors: categorical slots 1-2 of the validated reference palette; text and chrome inks.
IDMA_COLOR = "#257de0"
NOC_COLOR = "#f47230"
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e5e5e5"
REF = "#9c9c9c"
SEQ_BLUE = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]

plt.rcParams.update(
    {
        "font.size": 10,
        "text.color": TEXT,
        "axes.labelcolor": TEXT,
        "axes.edgecolor": REF,
        "xtick.color": TEXT_2,
        "ytick.color": TEXT_2,
        "axes.titlesize": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
    }
)


def load(csv_dir):
    """{test_id: [point, ...]} from every CSV in csv_dir, merged by test id."""
    by_test = defaultdict(list)
    for path in sorted(glob.glob(os.path.join(csv_dir, "*.csv"))):
        with open(path) as f:
            for row in csv.DictReader(f):
                p = {k: (float(v) if k == "bytes_per_cycle" else int(v)) for k, v in row.items()}
                by_test[p["test_id"]].append(p)
    for pts in by_test.values():
        pts.sort(key=lambda p: (p["tile_size"], p["packet_bytes"]))
    bad = [p for pts in by_test.values() for p in pts if not (p["data_ok"] and p["landed_ok"])]
    if bad:
        print(f"WARNING: {len(bad)} point(s) failed data / landing checks and are plotted anyway", file=sys.stderr)
    return by_test


def size_label(n):
    return f"{n // 1024}K" if n >= 1024 and n % 1024 == 0 else str(n)


def log2_axis(ax, xs, label):
    ax.set_xscale("log", base=2)
    ax.set_xticks(xs)
    ax.set_xticklabels([size_label(x) for x in xs])
    ax.minorticks_off()
    ax.set_xlabel(label)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def engine_limits(ax, xmax):
    for y, text in ((IDMA_8_ENGINES, "8 IDMA engines: 128 B/cycle"), (IDMA_1_ENGINE, "1 IDMA engine: 16 B/cycle")):
        ax.axhline(y, color=REF, linestyle=(0, (4, 3)), linewidth=1)
        ax.text(xmax, y + 2, text, ha="right", va="bottom", fontsize=8, color=TEXT_2)


def bw_ylim(ax):
    """Bandwidth axis from 0 to just above the highest plotted point, and at least past the 128 B/cycle line."""
    top = max((max(line.get_ydata(), default=0) for line in ax.get_lines()), default=0)
    ax.set_ylim(0, max(140, math.ceil(top * 1.08 / 20) * 20))


def end_label(ax, x, y, text, dy=0):
    ax.annotate(text, (x, y), xytext=(6, dy), textcoords="offset points", va="center", fontsize=8.5, color=TEXT)


def write_csv(path, header, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print(f"wrote {path}")


def save(fig, path):
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)
    print(f"wrote {path}")


# ------------------------------------------------------------------------------------------------
def plot_bandwidth(by_test, out):
    name = "Quasar IDMA vs NOC Bandwidth"
    series = []
    for engine, tests, color in (("IDMA", IDMA_SWEEP, IDMA_COLOR), ("NOC", NOC_SWEEP, NOC_COLOR)):
        for test_id, cores in tests.items():
            if test_id in by_test:
                series.append((engine, cores, color, by_test[test_id]))
    if not series:
        return
    fig, ax = plt.subplots(figsize=(11, 6))
    tiles = sorted({p["tile_size"] for *_, pts in series for p in pts})
    for engine, cores, color, pts in series:
        xs = [p["tile_size"] for p in pts]
        ys = [p["bytes_per_cycle"] for p in pts]
        single = cores == 1
        ax.plot(
            xs,
            ys,
            color=color,
            linewidth=2,
            linestyle="-" if single else (0, (5, 2)),
            marker="o" if single else "s",
            markersize=6,
            label=f"{engine}, {cores} DM core{'s' if cores > 1 else ''}",
        )
        end_label(ax, xs[-1], ys[-1], f"{engine} {cores}c: {ys[-1]:.0f}", dy=7 if single else -7)
    engine_limits(ax, tiles[-1])
    log2_axis(ax, tiles, "Tile size (B)")
    ax.set_xlim(tiles[0] / 1.3, tiles[-1] * 2.2)
    bw_ylim(ax)
    ax.set_ylabel("Bandwidth (B / DM cycle)")
    ax.set_title(
        f"{name}\nPipelined L1 -> L1 copy on one Tensix: all tiles issued, then one wait. Both issue through the\n"
        "address generator + command buffer. IDMA: requests spread over the 8 IDMA VCs. NOC: loopback write to own L1",
        loc="left",
    )
    ax.legend(loc="upper left")
    fig.tight_layout()
    save(fig, os.path.join(out, f"{name}.png"))
    write_csv(
        os.path.join(out, f"{name}.csv"),
        ["Engine", "DM Cores", "Tile Size (bytes)", "Tiles per Core", "Cycles", "Bandwidth (bytes/cycle)"],
        [
            [e, c, p["tile_size"], p["num_tiles"], p["cycles"], f"{p['bytes_per_cycle']:.2f}"]
            for e, c, _, pts in series
            for p in pts
        ],
    )


# ------------------------------------------------------------------------------------------------
def best_per_tile(points):
    best = {}
    for p in points:
        t = p["tile_size"]
        if t not in best or p["bytes_per_cycle"] > best[t]["bytes_per_cycle"]:
            best[t] = p
    return best


def plot_packet_heatmaps(by_test, out):
    name = "Quasar IDMA Packet Size Sweep"
    panels = [(cores, by_test[t]) for t, cores in PACKET_SWEEP.items() if t in by_test]
    if not panels:
        return
    cmap = LinearSegmentedColormap.from_list("seq_blue", SEQ_BLUE)
    vmax = max(p["bytes_per_cycle"] for _, pts in panels for p in pts)
    fig, axes = plt.subplots(1, len(panels), figsize=(8.5 * len(panels), 7.4), squeeze=False)
    im = None
    for ax, (cores, pts) in zip(axes[0], panels):
        tiles = sorted({p["tile_size"] for p in pts})
        packets = sorted({p["packet_bytes"] for p in pts})
        grid = [[float("nan")] * len(packets) for _ in tiles]
        for p in pts:
            grid[tiles.index(p["tile_size"])][packets.index(p["packet_bytes"])] = p["bytes_per_cycle"]
        im = ax.imshow(grid, cmap=cmap, vmin=0, vmax=vmax, origin="lower", aspect="auto")
        best = best_per_tile(pts)
        for p in pts:
            i, j = tiles.index(p["tile_size"]), packets.index(p["packet_bytes"])
            v = p["bytes_per_cycle"]
            is_best = best[p["tile_size"]] is p
            ax.text(
                j,
                i,
                f"{v:.0f}",
                ha="center",
                va="center",
                fontsize=8,
                fontweight="bold" if is_best else "normal",
                color="white" if v > 0.55 * vmax else TEXT,
            )
            if is_best:
                ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, edgecolor=TEXT, linewidth=1.6))
        ax.set_xticks(range(len(packets)))
        ax.set_xticklabels([size_label(x) for x in packets])
        ax.set_yticks(range(len(tiles)))
        ax.set_yticklabels([size_label(t) for t in tiles])
        ax.set_xlabel("MAX_BYTES_IN_PACKET (B)")
        ax.set_ylabel("Tile size (B)")
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(f"{cores} DM core{'s' if cores > 1 else ''}", loc="left")
    fig.subplots_adjust(left=0.05, right=0.9, top=0.86, bottom=0.09, wspace=0.12)
    cbar = fig.colorbar(im, cax=fig.add_axes((0.92, 0.09, 0.012, 0.77)))
    cbar.set_label("Bandwidth (B / DM cycle)")
    cbar.outline.set_visible(False)
    fig.suptitle(
        f"{name}\nPipelined IDMA copy, each tile split into MAX_BYTES_IN_PACKET packets, request VC advancing per "
        "packet.\nOutlined = best packet size for the tile size; diagonal = no split (packet = tile)",
        x=0.01,
        ha="left",
        fontsize=11,
    )
    save(fig, os.path.join(out, f"{name}.png"))
    write_csv(
        os.path.join(out, f"{name}.csv"),
        [
            "DM Cores",
            "Tile Size (bytes)",
            "Max Bytes In Packet",
            "Tiles per Core",
            "Cycles",
            "Bandwidth (bytes/cycle)",
        ],
        [
            [c, p["tile_size"], p["packet_bytes"], p["num_tiles"], p["cycles"], f"{p['bytes_per_cycle']:.2f}"]
            for c, pts in panels
            for p in pts
        ],
    )


def plot_optimal(by_test, out):
    name = "Quasar IDMA Optimal Packet Size"
    panels = [(cores, by_test[t]) for t, cores in PACKET_SWEEP.items() if t in by_test]
    if not panels:
        return
    fig, axes = plt.subplots(1, len(panels), figsize=(7.5 * len(panels), 5.8), squeeze=False, sharey=True)
    rows = []
    for ax, (cores, pts) in zip(axes[0], panels):
        best = best_per_tile(pts)
        nosplit = {p["tile_size"]: p for p in pts if p["packet_bytes"] == p["tile_size"]}
        tiles = sorted(best)
        nt = [t for t in tiles if t in nosplit]
        ax.plot(
            nt,
            [nosplit[t]["bytes_per_cycle"] for t in nt],
            color=REF,
            linewidth=2,
            linestyle=(0, (5, 2)),
            marker="s",
            markersize=6,
            label="no split (packet = tile)",
        )
        ys = [best[t]["bytes_per_cycle"] for t in tiles]
        ax.plot(tiles, ys, color=IDMA_COLOR, linewidth=2, marker="o", markersize=6, label="best MAX_BYTES_IN_PACKET")
        for t, y in zip(tiles, ys):
            ax.annotate(
                f"P={size_label(best[t]['packet_bytes'])}",
                (t, y),
                xytext=(0, 8),
                textcoords="offset points",
                ha="center",
                fontsize=7.5,
                color=TEXT_2,
            )
        engine_limits(ax, tiles[-1])
        log2_axis(ax, tiles, "Tile size (B)")
        bw_ylim(ax)
        ax.set_title(f"{cores} DM core{'s' if cores > 1 else ''}", loc="left")
        ax.legend(loc="upper left")
        for t in tiles:
            n = nosplit.get(t)
            nb = n["bytes_per_cycle"] if n else float("nan")
            b = best[t]
            rows.append(
                [
                    cores,
                    t,
                    f"{nb:.2f}",
                    b["packet_bytes"],
                    f"{b['bytes_per_cycle']:.2f}",
                    f"{(b['bytes_per_cycle'] / nb - 1) * 100:+.0f}%" if n and nb > 0 else "",
                ]
            )
    axes[0][0].set_ylabel("Bandwidth (B / DM cycle)")
    fig.suptitle(
        f"{name}\nPipelined IDMA copy: bandwidth at the best packet size (P) per tile size, against not splitting",
        x=0.01,
        ha="left",
        fontsize=11,
    )
    fig.tight_layout()
    save(fig, os.path.join(out, f"{name}.png"))
    write_csv(
        os.path.join(out, f"{name}.csv"),
        [
            "DM Cores",
            "Tile Size (bytes)",
            "No-Split Bandwidth (bytes/cycle)",
            "Best Max Bytes In Packet",
            "Best Bandwidth (bytes/cycle)",
            "Gain",
        ],
        rows,
    )


# ------------------------------------------------------------------------------------------------
def plot_serialized(by_test, out):
    name = "Quasar IDMA vs NOC Serialized"
    series = []
    for engine, test_id, color in (("IDMA", IDMA_SERIALIZED, IDMA_COLOR), ("NOC", NOC_SERIALIZED, NOC_COLOR)):
        pts = by_test.get(test_id)
        if not pts:
            continue
        default = {p["tile_size"]: p for p in pts if p["packet_bytes"] == 0}
        best = best_per_tile([p for p in pts if p["packet_bytes"] != 0])
        series.append((f"{engine}, default packet size", color, "-", "o", default, False))
        series.append((f"{engine}, best MAX_BYTES_IN_PACKET", color, (0, (5, 2)), "s", best, True))
    if not series:
        return
    tiles = sorted({t for *_, d, _ in series for t in d})
    fig, (ax_l, ax_b) = plt.subplots(1, 2, figsize=(16, 6.2))
    for label, color, ls, mk, d, annotate in series:
        xs = [t for t in tiles if t in d]
        lat = [d[t]["cycles"] / d[t]["num_tiles"] for t in xs]
        bw = [d[t]["bytes_per_cycle"] for t in xs]
        ax_l.plot(xs, lat, color=color, linestyle=ls, marker=mk, linewidth=2, markersize=6, label=label)
        ax_b.plot(xs, bw, color=color, linestyle=ls, marker=mk, linewidth=2, markersize=6, label=label)
        if annotate and color == IDMA_COLOR:
            for t, y in zip(xs, bw):
                ax_b.annotate(
                    f"P={size_label(d[t]['packet_bytes'])}",
                    (t, y),
                    xytext=(0, 8),
                    textcoords="offset points",
                    ha="center",
                    fontsize=7.5,
                    color=TEXT_2,
                )
    log2_axis(ax_l, tiles, "Tile size (B)")
    ax_l.set_yscale("log")
    ax_l.set_ylabel("Cycles per transaction (DM cycles, log scale)")
    ax_l.set_title("Latency of one transaction", loc="left")
    ax_l.legend(loc="upper left")
    log2_axis(ax_b, tiles, "Tile size (B)")
    engine_limits(ax_b, tiles[-1])
    bw_ylim(ax_b)
    ax_b.set_ylabel("Bandwidth (B / DM cycle)")
    ax_b.set_title("Bandwidth with one transaction in flight", loc="left")
    fig.suptitle(
        f"{name}\n1 DM core, issue one transaction, wait for its completion, issue the next.\n"
        "Both issue through the address generator + command buffer. IDMA: spin on the IDMA ack. NOC: loopback write, spin on the write ack",
        x=0.01,
        ha="left",
        fontsize=11,
    )
    fig.tight_layout()
    save(fig, os.path.join(out, f"{name}.png"))
    rows = []
    for engine, test_id in (("IDMA", IDMA_SERIALIZED), ("NOC", NOC_SERIALIZED)):
        for p in by_test.get(test_id, []):
            rows.append(
                [
                    engine,
                    p["tile_size"],
                    p["packet_bytes"] or "default",
                    p["num_tiles"],
                    f"{p['cycles'] / p['num_tiles']:.1f}",
                    f"{p['bytes_per_cycle']:.2f}",
                ]
            )
    write_csv(
        os.path.join(out, f"{name}.csv"),
        [
            "Engine",
            "Tile Size (bytes)",
            "Max Bytes In Packet",
            "Transactions",
            "Cycles per Transaction",
            "Bandwidth (bytes/cycle)",
        ],
        rows,
    )


def plot_fixed_packet(by_test, out):
    pts = by_test.get(FIXED_PACKET)
    if not pts:
        return
    packet = pts[0]["packet_bytes"]
    packet_text = f"{packet // 1024} KB" if packet % 1024 == 0 else f"{packet} B"
    name = f"Quasar IDMA vs NOC {packet_text.replace(' ', '')} Packets"
    core_counts = sorted({p["num_threads"] for p in pts})
    fig, axes = plt.subplots(1, len(core_counts), figsize=(8 * len(core_counts), 6), squeeze=False, sharey=True)
    rows = []
    for ax, cores in zip(axes[0], core_counts):
        tiles = sorted({p["tile_size"] for p in pts if p["num_threads"] == cores})
        for engine, use_noc, color, default_tests in (
            ("IDMA", 0, IDMA_COLOR, IDMA_SWEEP),
            ("NOC", 1, NOC_COLOR, NOC_SWEEP),
        ):
            fixed = [p for p in pts if p["num_threads"] == cores and p["use_noc"] == use_noc]
            default_id = next((t for t, c in default_tests.items() if c == cores), None)
            default = {p["tile_size"]: p for p in by_test.get(default_id, [])}
            dx = [p["tile_size"] for p in fixed if p["tile_size"] in default]
            if dx:
                ax.plot(
                    dx,
                    [default[t]["bytes_per_cycle"] for t in dx],
                    color=color,
                    linewidth=1.4,
                    linestyle=(0, (4, 3)),
                    marker="x",
                    markersize=5,
                    alpha=0.7,
                    label=f"{engine}, default packet size",
                )
            xs = [p["tile_size"] for p in fixed]
            ys = [p["bytes_per_cycle"] for p in fixed]
            ax.plot(
                xs, ys, color=color, linewidth=2.2, marker="o", markersize=6, label=f"{engine}, {packet_text} packets"
            )
            end_label(ax, xs[-1], ys[-1], f"{ys[-1]:.0f}")
            for p in fixed:
                d = default.get(p["tile_size"])
                rows.append(
                    [
                        engine,
                        cores,
                        p["tile_size"],
                        packet,
                        p["num_tiles"],
                        p["cycles"],
                        f"{p['bytes_per_cycle']:.2f}",
                        f"{d['bytes_per_cycle']:.2f}" if d else "",
                    ]
                )
        ax.axvline(packet, color=REF, linewidth=1, linestyle=":")
        ax.text(packet * 1.08, 3, f"tiles above {packet_text} are split", fontsize=8, color=TEXT_2)
        engine_limits(ax, tiles[-1])
        log2_axis(ax, tiles, "Tile size (B)")
        ax.set_xlim(tiles[0] / 1.3, tiles[-1] * 1.8)
        bw_ylim(ax)
        ax.set_title(f"{cores} DM core{'s' if cores > 1 else ''}", loc="left")
        ax.legend(loc="upper left")
    axes[0][0].set_ylabel("Bandwidth (B / DM cycle)")
    fig.suptitle(
        f"{name}\nPipelined L1 -> L1 copy with MAX_BYTES_IN_PACKET = {packet_text} for every tile size "
        "(IDMA: request VC advancing per packet), against the default packet size (dashed)",
        x=0.01,
        ha="left",
        fontsize=11,
    )
    fig.tight_layout()
    save(fig, os.path.join(out, f"{name}.png"))
    write_csv(
        os.path.join(out, f"{name}.csv"),
        [
            "Engine",
            "DM Cores",
            "Tile Size (bytes)",
            "Max Bytes In Packet",
            "Tiles per Core",
            "Cycles",
            "Bandwidth (bytes/cycle)",
            "Default-Packet Bandwidth (bytes/cycle)",
        ],
        rows,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    home = os.environ.get("TT_METAL_HOME", ".")
    ap.add_argument("--csv-dir", default=os.path.join(home, "generated", "quasar_idma_perf"))
    ap.add_argument(
        "--out-dir", default=os.path.join("tests", "tt_metal", "tt_metal", "data_movement", "data", "quasar")
    )
    args = ap.parse_args()
    by_test = load(args.csv_dir)
    if not by_test:
        print(f"no CSVs in {args.csv_dir}; run the QuasarIdmaPerf gtests first", file=sys.stderr)
        return 1
    os.makedirs(args.out_dir, exist_ok=True)
    plot_bandwidth(by_test, args.out_dir)
    plot_packet_heatmaps(by_test, args.out_dir)
    plot_optimal(by_test, args.out_dir)
    plot_serialized(by_test, args.out_dir)
    plot_fixed_packet(by_test, args.out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
