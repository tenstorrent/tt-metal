# vsa869.py (task #869): VSA cube-order block masks for ttnn.transformer.sparse_ring_sdpa, torch and numpy only.
# Used by the exabox driver test_t869_vsa.py and by stats869.py on the host.
#
# Layout (the op's own test helper vsa_counts lays the blocks out the same way): the prefix segments in 64-token
# blocks (a ragged tail each), then the video in 4x4x4 cubes, cube-major (t, h, w), one cube a 64-row block; edge
# cubes are ragged (block_counts). Block n sits in shard n // nb, local block n % nb.
# Selection (per head and query cube, the ComfyUI node's rule, comfy_kitchen sol_attn.py:99-102, 215-233):
# k = round(keep * video cubes) video cubes by score with the own cube among them, plus the neighbours in block
# order, plus every prefix block (sinks, outside the budget); prefix query blocks keep every block.
import numpy as np
import torch

BLOCK = 64
CUBE = 4
_SCORES = {}  # the Sol dump's cube scores, computed once a process


def cube_grid(grid):
    return tuple(-(-n // CUBE) for n in grid)


def cube_counts(grid):
    """Tokens per video cube, cube-major."""
    T, H, W = grid
    return [
        min(CUBE, T - t) * min(CUBE, H - h) * min(CUBE, W - w)
        for t in range(0, T, CUBE)
        for h in range(0, H, CUBE)
        for w in range(0, W, CUBE)
    ]


def prefix_blocks(prefix):
    out = []
    for n in prefix:
        out += [BLOCK] * (n // BLOCK) + ([n % BLOCK] if n % BLOCK else [])
    return out


def rows_per_device(grid, prefix, S):
    """Rows a device for this layout: blocks split evenly over S shards."""
    n = len(prefix_blocks(prefix)) + len(cube_counts(grid))
    return -(-n // S) * BLOCK


def cube_coords(grid):
    ct, ch, cw = cube_grid(grid)
    t, h, w = torch.meshgrid(torch.arange(ct), torch.arange(ch), torch.arange(cw), indexing="ij")
    return torch.stack([t.reshape(-1), h.reshape(-1), w.reshape(-1)], 1).float()  # [cubes, 3]


def cube_dist2(grid):
    c = cube_coords(grid)
    return ((c[:, None] - c[None]) ** 2).sum(-1)  # [cubes, cubes]


def overlap(grid, prefix, raster_blocks):
    """[layout blocks, raster blocks] tokens of each cube-layout block that sit in each 64-token block of the raster
    order [prefix | video frame-major (t, h, w)] (the order of a #764 mask dump)."""
    T, H, W = grid
    ct, ch, cw = cube_grid(grid)
    npre_tok, pre = sum(prefix), prefix_blocks(prefix)
    O = torch.zeros(len(pre) + ct * ch * cw, raster_blocks)
    tok, b = 0, 0
    for seg in prefix:
        for i in range(seg):
            O[b + i // BLOCK, (tok + i) // BLOCK] += 1
        tok, b = tok + seg, b + -(-seg // BLOCK)
    t, h, w = torch.meshgrid(torch.arange(T), torch.arange(H), torch.arange(W), indexing="ij")
    r = (npre_tok + t * H * W + h * W + w) // BLOCK
    c = len(pre) + (t // CUBE) * ch * cw + (h // CUBE) * cw + (w // CUBE)
    O.index_put_((c.reshape(-1), r.reshape(-1)), torch.ones(T * H * W), accumulate=True)
    return O


def sol_scores(dump, grid, prefix):
    """Cube-to-cube scores from a Sol block mask in raster order (bool [S, Hm, nb, S * nb]): the number of
    (query token, key token) pairs of the two cubes that the Sol mask keeps. [Hm, cubes, cubes]."""
    S, Hm, nb, _ = dump.shape
    m = torch.as_tensor(dump).permute(1, 0, 2, 3).reshape(Hm, S * nb, S * nb).float()
    O = overlap(grid, prefix, S * nb)[len(prefix_blocks(prefix)) :]
    return torch.einsum("cr,hrs,ds->hcd", O, m, O)


def select(scores, grid, prefix, keep, S, nb, band=1):
    """bool [S, Hm, nb, S * nb] (a dump's layout, in cube order): the fixed-k selection described at the top.
    scores: [Hm, cubes, cubes], higher is kept first."""
    Hm, nc, _ = scores.shape
    npre = len(prefix_blocks(prefix))
    n = npre + nc
    assert n <= S * nb, (n, S, nb)
    k = max(1, min(nc, round(keep * nc)))
    sc = scores.clone()
    idx = torch.arange(nc)
    sc[:, idx, idx] = float("inf")  # the own cube is always among the k
    top = sc.topk(k, dim=-1).indices
    vid = torch.zeros(Hm, nc, nc, dtype=torch.bool).scatter_(2, top, True)
    g = torch.zeros(Hm, S * nb, S * nb, dtype=torch.bool)
    g[:, npre:n, npre:n] = vid
    g[:, :n, :npre] = True  # prefix keys: sinks
    g[:, :npre, :n] = True  # prefix queries: dense
    q = torch.arange(n)
    for d in range(-band, band + 1):  # neighbours in block order
        kk = q + d
        ok = (kk >= 0) & (kk < n)
        g[:, q[ok], kk[ok]] = True
    return g.view(Hm, S, nb, S * nb).permute(1, 0, 2, 3).contiguous()


def build(name, grid, prefix, S, nb, dump=None, keep=0.1, heads=14, seed=0):
    """name: rand (k random cubes: no locality), near (the k nearest cubes in (t, h, w), every head alike: the most
    locality) or sol (the top k by sol_scores of `dump`, with nearer cubes first among equals)."""
    nc = len(cube_counts(grid))
    if name == "rand":
        g = torch.Generator().manual_seed(seed)
        scores = torch.rand(heads, nc, nc, generator=g)
    elif name == "near":
        scores = -cube_dist2(grid)[None]
    elif name == "sol":
        if "sol" not in _SCORES:
            d2 = cube_dist2(grid)
            _SCORES["sol"] = sol_scores(dump, grid, prefix) - 1e-3 * d2[None] / d2.max()
        scores = _SCORES["sol"]
    else:
        raise ValueError(name)
    m = select(scores, grid, prefix, keep, S, nb)
    return m.expand(-1, heads, -1, -1) if m.shape[1] == 1 else m


def sol_subset(real, forced, density, valid, seed=0):
    """A Sol mask thinned to `density` of the valid blocks: the forced blocks (the tau 100 dump) plus a random
    share of the rest of the real mask. Dumps are bool [S, Hm, nb, S * nb]; valid: bool [S * nb] real blocks."""
    real, forced = torch.as_tensor(real).bool(), torch.as_tensor(forced).bool()
    forced = forced & real
    v = valid.view(1, 1, 1, -1)
    rows = real.shape[2] * real.shape[0] * real.shape[1] * int(valid.sum())
    d_real, d_forced = float((real & v).sum()) / rows, float((forced & v).sum()) / rows
    p = min(1.0, max(0.0, (density - d_forced) / max(1e-9, d_real - d_forced)))
    g = torch.Generator().manual_seed(seed)
    return forced | (real & (torch.rand(real.shape, generator=g) < p))


def load_stats(m, S, nb):
    """Row and device load of a dump-layout mask (bool [S, Hm, nb, S * nb]): kept blocks per (head, Q block) row
    (min, mean, max over rows that keep anything) and the heaviest device's kept blocks over the mean device's."""
    m = torch.as_tensor(m)
    rows = m.sum(-1).float()  # [S, Hm, nb]
    live = rows[rows > 0]
    dev = rows.sum((1, 2))
    return {
        "row_kept_min": int(live.min()),
        "row_kept_mean": round(float(live.mean()), 1),
        "row_kept_max": int(live.max()),
        "row_kept_cv": round(float(live.std() / live.mean()), 3),
        "dev_load_max_over_mean": round(float(dev.max() / dev.mean()), 3),
    }


def load_dump(path):
    return np.load(path)["mask"]
