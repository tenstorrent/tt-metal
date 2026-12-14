#!/usr/bin/env python3
"""Task 1851: a local trial patch of agmm_config.py, NOT for ltx-rt.

usage: agmm1851.py <tip agmm_config.py> <out file>

Adds the trial key T1851_AGMM="<k>:<n>:<per_core_M>=<M>,<K>,<N>", read at call time:
- table path: agmm_block_size() returns the key's block in place of AGMM_BLOCK_SIZES[(k, n, per_core_M)];
- pin path: agmm_kwargs() swaps the block sizes of a (k, n) pin, only when the pin's subblock tiles the new block.
A bad value changes nothing (the per-clip record of the blocks used shows whether the key took).
"""
import sys

src, out = sys.argv[1], sys.argv[2]
text = open(src).read()


def once(old, new):
    global text
    assert text.count(old) == 1, (old, text.count(old))
    text = text.replace(old, new)


once(
    "    return AGMM_BLOCK_SIZES[(k, n, best)]\n",
    "    return _t1851_block(k, n, best) or AGMM_BLOCK_SIZES[(k, n, best)]  # T1851 trial key\n",
)
once(
    "    return pin._asdict()\n",
    "    return _t1851_pin(k, n, pin._asdict())  # T1851 trial key\n",
)
once(
    "\ndef agmm_block_size(",
    '''
def _t1851_key():  # task 1851's trial key: (k, n, per_core_M), (M, K, N) or None
    try:
        v = os.environ.get("T1851_AGMM")
        if not v:
            return None
        key, blk = v.split("=")
        key = tuple(int(x) for x in key.split(":"))
        blk = tuple(int(x) for x in blk.split(","))
        return (key, blk) if len(key) == 3 and len(blk) == 3 else None
    except Exception:
        return None


def _t1851_block(k, n, per_core_m):
    kv = _t1851_key()
    return kv[1] if kv and kv[0] == (k, n, per_core_m) else None


def _t1851_pin(k, n, d):
    try:
        kv = _t1851_key()
        if kv and kv[0][:2] == (k, n):
            mb, kb, nb = kv[1]
            mc = d["matmul_config"]
            if mb % mc.subblock_h == 0 and nb % mc.subblock_w == 0:
                d["matmul_config"] = ttnn.MinimalMatmulConfig(
                    M_block_size=mb,
                    K_block_size=kb,
                    N_block_size=nb,
                    subblock_h=mc.subblock_h,
                    subblock_w=mc.subblock_w,
                    compute_with_storage_grid_size=mc.compute_with_storage_grid_size,
                )
    except Exception:
        pass
    return d


def agmm_block_size(''',
)
open(out, "w").write(text)
print("agmm1851: wrote", out)
