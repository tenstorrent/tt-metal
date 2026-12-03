"""Core-balancing options for Ergo's routed experts on one chip (lab). Per-core math (LoFi, 4096 FLOP/cycle, 1.35 GHz,
EFF = measured down efficiency), per-core NoC ingress, L1, against the DRAM floor. Calibrated: v1 (64 up x 2 tiles,
37 down x 7 cols) measured 2124 us at 4x4 T 10240 with the down side ~92% busy.
python3 models/demos/moe_block/lab_ergo/design_balance.py"""
H, I, KB = 8192, 4096, 1.0625  # bfp8 bytes/value (x, h)
CLK, FPC, EFF, DRAM = 1.35e3, 4096, 0.92, 512e3  # MHz, FLOP/cycle/core, efficiency, bytes/us
W4 = 0.5625  # bf4 bytes/value


def us(flop, cores):
    return flop / cores / (FPC * CLK * EFF)


def case(name, T, E_chip, rows_chip):
    up = down = 2 * rows_chip * H * I
    w = E_chip * 2 * H * I * W4
    x = 2 * rows_chip * H * 2
    floor = (w + x) / DRAM
    print(f"\n== {name}: {E_chip} experts, {rows_chip} rows a chip; DRAM floor {floor:.0f} us; "
          f"up = down = {up / 1e9:.0f} GFLOP")
    rows = [
        ("A  v1: 64 up x2 | 37 down x7 (separate)", max(us(up, 64), us(down, 37 * 256 / 259)), "h to 37 cores"),
        ("A' Galaxy (combine keeps 19 cells): 64 up | 32 down x8", max(us(up, 64), us(down, 32)), "h to 32"),
        ("B  uneven up: ~50 up (2-3 tiles) | ~51 down (5-6 cols)", max(us(up, 128 / 3), us(down, 256 / 6)), "h to 51"),
        ("C  up cores also take 1 down col: 64 up(+1) | 37 down x5.2",
         max(us(up, 64) + us(down, 256), us(down, 256 / 5.2)), "h to 101"),
        ("D  unified: every core up + down, 100 cores (ideal split)", us(up + down, 100), "h all-to-all, 100"),
        ("D' unified, quantised: 64 cores x (2 up tiles + 4 down cols)", us(up, 64) + us(down, 64), "h to 64"),
    ]
    for n, t, h in rows:
        print(f"  {n:62} math-bound {t:6.0f} us -> {max(t, floor):6.0f} us with DRAM   ({h})")
    hpc = rows_chip * I * KB / 1e6
    print(f"  h a receiving core: {hpc:.1f} MB a call ({hpc * 1e6 / max(floor, 1) / 1e3:.0f} GB/s at the floor); "
          f"x an up core (full-K broadcast): {rows_chip * H * KB / 1e6:.1f} MB")


case("4x4 T 5120", 5120, 16, 2560)
case("4x4 T 10240", 10240, 16, 5120)
case("8x4 T 10240", 10240, 8, 2560)
