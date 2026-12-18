# SPDX-License-Identifier: Apache-2.0
"""Check panel acknowledgements, CB27 wraps and CB28 progress for projection lookahead."""

from check_tail import Clocks


def pipeline(rows, mode, early_reuse=False):
    tiles = (rows + 31) // 32
    width = 8 if rows > 2048 else 4
    slots = 16 // width
    panels = (tiles + width - 1) // width
    graph = Clocks(96)
    for source in range(16):
        for p in range(panels):
            credit = p - slots - int(early_reuse)
            wait = [(i, "ack", credit) for i in range(16, 56)] if credit >= 0 else []
            graph.step(source, ("fill", p), *wait)
        graph.step(source, ("reuse",), *((i, "ack", panels - 1) for i in range(16, 56)))
    for mover in range(16, 56):
        math = mover + 40
        outputs = 2 if mover < 32 or rows <= 2048 else 64
        lead = bool(mode & (1 if mover < 32 else 2))
        for j in range(tiles):
            if j % width == 0:
                # A gate or latent worker waits on all 16 tilers once per panel.
                graph.step(mover, ("ready", j), *((s, "fill", j // width) for s in range(16)))
            for q in range(4):
                space = [(math, "pop", j - 1, q)] if j else []
                graph.step(mover, ("get", j, q), *space)
                if j:
                    graph.require((math, "pop", j - 1, q), (mover, "get", j, q))
                graph.step(math, ("pop", j, q), (mover, "get", j, q))
            if j % width == width - 1 or j == tiles - 1:
                panel = j // width
                graph.step(mover, ("ack", panel))
                for s in range(16):
                    after = (s, "fill", panel + slots) if panel + slots < panels else (s, "reuse")
                    graph.require((mover, "get", j, 3), after)
            backpressure = [(mover, "write", j - outputs)] if j >= outputs else []
            graph.step(math, ("pack", j), *backpressure)
            if j >= lead:
                graph.step(mover, ("write", j - lead), (math, "pack", j - lead))
        if lead:
            graph.step(mover, ("write", tiles - 1), (math, "pack", tiles - 1))
    return graph.verify()


if __name__ == "__main__":
    total = sum(pipeline(n, m) for n in (512, 513, 2047, 2048, 2049, 4095, 4096) for m in range(4))
    print("Verified projection ring and input reuse pairs", total)
    try:
        pipeline(2049, 3, early_reuse=True)
    except AssertionError:
        print("Caught premature tiler reuse")
    else:
        raise AssertionError("Negative control passed unexpectedly")
