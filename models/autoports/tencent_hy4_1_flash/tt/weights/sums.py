"""The constant that makes the experts' sums of tt/decode16 and tt/spec independent of the grouping (OEX in tt/kernels/u.hpp and s.hpp).

(x + c) - c with c = 1.5 x 2^m rounds x to multiples of 2^(m-23) if |x| < 2^(m-1) (the range), and fp32 sums of such numbers are exact below 2^(m+1).
Beyond the range nothing stops: a positive x is rounded twice as coarsely (still on the grid), a negative one can keep half a grid step, and a sum's
last bit can then depend on the order, that is on which other users' experts share the readers."""

# largest value that any partial sum of a chip's part of an expert layer can take, in any order: fp32 reference, packed weights, 9,656 tokens
# (work/grid/parts.py; DECODE16.md, "Sums that do not depend on the neighbours")
LARGEST = {
    1: 0.04, 2: 0.13, 3: 0.30, 4: 0.37, 5: 0.71, 6: 0.58, 7: 2.42, 8: 6.35, 9: 2.48, 10: 0.92, 11: 0.25, 12: 1.66, 13: 0.56, 14: 0.25, 15: 0.35,
    16: 2.70, 17: 0.60, 18: 1.52, 19: 1.26, 20: 0.61, 21: 1.70, 22: 0.96, 23: 0.61, 24: 1.27, 25: 0.58, 26: 1.19, 27: 0.86, 28: 1.87, 29: 2.99,
    30: 3.38, 31: 4.94, 32: 2.44, 33: 1.33, 34: 3.28, 35: 2.68, 36: 2.44, 37: 1.99, 38: 1.58, 39: 3.64, 40: 2.69, 41: 2.08,
}


def big(layer):
    """T_BIG of a layer: range at least 4 times the largest value found, never below 6.0 (range 2)"""
    m = 2
    while 2.0 ** (m - 1) < 4 * LARGEST.get(layer, 0.0):
        m += 1
    return 1.5 * 2.0**m
