"""Does prefill, and does decode behind it, give the same bits every time? Each is asked alone.

  python tests/test_p_repeat.py text:prompt:step,... [sizes] [fills=6] [tails=8] [steps=52]     (tools/djob.sh)     step: tokens per chunk

1. fills: the whole state (latents, pooled keys, open groups, window rings) is garbage, in turns of two kinds, then the prompt is filled
   and the state read back before any decode step. All fills must agree in every bit that prefill writes; what still is the garbage of
   its own fill was not written. A read that comes before its write sees another garbage each time.
2. tails: the state of the first fill is put back, then decode runs from the prompt's last token on: logits of every step and the state
   behind them. Only decode runs here.
Every fill and tail is named with a checksum, so that history (3 = 4 but not 2) and timing (all different) can be told apart.
One differing bit of a real token fails; tokens behind the prompt's end that share its last group are counted apart."""
import sys, time, zlib
import numpy as np, ttnn, torch
from models.autoports.tencent_hy4_1_flash.ref.goldens import Golden
from models.autoports.tencent_hy4_1_flash.ref.hy_ref import Checkpoint
from models.autoports.tencent_hy4_1_flash.tools.probes.common import mesh
from models.autoports.tencent_hy4_1_flash.tt.backend import OneUser
from models.autoports.tencent_hy4_1_flash.tt.decode.arena import Arena
from models.autoports.tencent_hy4_1_flash.tt.decode.program import M
from models.autoports.tencent_hy4_1_flash.tt.engram import engram as E
from models.autoports.tencent_hy4_1_flash.tt.prefill.prefill import Prefill
from models.autoports.tencent_hy4_1_flash.tt.weights.device import Weights

SIZE, NAMES = 0x15A400, ("latents", "pooled keys", "open group", "ring")
JUNK = [(0x3F803F80, 0x7B7B7B7B, 0x3F803F80, 0x3F803F80), (0xC000C000, 0x7E7E7E7E, 0xC000C000, 0xC000C000)]  # finite numbers


class State:
    def __init__(self, m, d):
        self.m, self.d, self.t = m, d, [*d.pool[:3], d.ring]

    def read(self):
        ttnn.synchronize_device(self.m)
        return [np.stack([ttnn.to_torch(x).numpy().reshape(x.shape[-2], x.shape[-1]).astype(np.uint32, copy=False) for x in ttnn.get_device_tensors(t)]) for t in self.t]

    def write(self, arrays):
        ttnn.synchronize_device(self.m)
        for a, t in zip(arrays, self.t):
            h = ttnn.from_torch(torch.from_numpy(np.ascontiguousarray(a).view(np.int32))[:, None], dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=ttnn.ShardTensorToMesh(self.m, dim=0))
            ttnn.copy_host_to_device_tensor(h, t)
        ttnn.synchronize_device(self.m)

    def junk(self, kind):
        self.write([np.full((4, t.shape[-2], t.shape[-1]), v, np.uint32) for v, t in zip(JUNK[kind], self.t)])

    def pages(self, slot):
        """page numbers of a slot in each tensor: all its blocks in every layer, its open groups, its rings"""
        d, n = self.d, max(len(self.d.dsa), 1)
        blocks = np.unique(d.table[slot][d.table[slot] > 0]).astype(int)
        return [(np.arange(n)[:, None, None] * d.pool_blocks * 16 + blocks[None, :, None] * 16 + np.arange(16)).reshape(-1), (np.arange(n)[:, None] * d.key_pages + blocks).reshape(-1),
                np.arange(n) * 16 + slot, ((np.arange(len(d.swa)) * d.rings + slot)[:, None] * 32 + np.arange(32)).reshape(-1)]  # fmt: skip

    def compare(self, a, ka, b, kb, end, at=None):
        """a, b: states that began as garbage ka, kb -> (differing words of real tokens, of tokens behind the end, lines). at: they
        hold only these pages (pages(0))"""
        real = behind = 0
        lines, d = [], self.d
        col = {int(b): i for i, b in reversed(list(enumerate(d.table[0]))) if b}
        for k, (name, x, y) in enumerate(zip(NAMES, a, b)):
            diff = (x != y) & ~((x == JUNK[ka][k]) & (y == JUNK[kb][k]))
            if not diff.any():
                continue
            for chip, i in np.argwhere(diff.any(-1)):
                w, page = np.flatnonzero(diff[chip, i]), i if at is None else at[k][i]
                if k == 0:
                    layer, rest = divmod(int(page), d.pool_blocks * 16)
                    toks = {col.get(rest // 16, -1) * 256 + rest % 16 * 16 + int(chip) * 4 + int(v) // 8 % 4 for v in w}
                    l = d.dsa[layer]
                elif k == 1:
                    layer, block = divmod(int(page), d.key_pages)
                    toks, l = {col.get(block, -1) * 256}, d.dsa[layer]
                elif k == 2:
                    toks, l = {end - 1}, d.dsa[int(page) // 16]
                else:
                    r = int(page) // 32
                    toks = {int(page) % 32 * 32 + int(v) // 256 % 2 * 16 + int(v) // 8 % 16 for v in w}  # position % 1024
                    toks = {t + (end - 1 - t) // 1024 * 1024 for t in toks}
                    l = d.swa[r // d.rings]
                n = len(w)
                late = all(t >= end for t in toks)
                real, behind = real + n * (not late), behind + n * late
                lines.append((l, k, f"layer {l} {name}, chip {chip}, page {page}: {n} words, tokens {sorted(toks)[:12]}{' behind the end' if late else ''}"))
        return real, behind, [t for _, _, t in sorted(lines)]


def crc(arrays):
    v = 0
    for a in arrays:
        v = zlib.crc32(np.ascontiguousarray(a), v)
    return f"{v:08x}"


def case(m, u, p, text, n, step, fills, tails, steps):
    name, bad = f"{text} {n} by {step}", []
    ids = np.r_[[120002, 120002], np.asarray(Golden(text).tokens[: n + steps + 1])].astype(np.int32)
    st, all_ = State(m, u.d), []
    for f in range(fills):
        st.junk(f % 2)
        for at in range(0, n - 1, step):
            k = min(step, n - 1 - at)
            p.chunk(0, ids[at : at + k + 2], at, k)
        s = st.read()
        if f == 0:
            first = s
            print(f"RES {name}: fill 0 is there, {[f'{(x != JUNK[0][k]).mean():.3f}' for k, x in enumerate(s)]} of the words written", flush=True)
            continue
        real, behind, lines = st.compare(first, 0, s, f % 2, n - 1)
        all_.append(real)
        same = [g for g, o in enumerate(kept) if not st.compare(o, (g + 1) % 2, s, f % 2, n - 1)[0]] if f > 1 else []
        kept = [s] if f == 1 else kept + [s]
        print(f"RES {name}: fill {f} against fill 0: {real} words differ, {behind} of tokens behind the end; equal to the fills {[g + 1 for g in same]}", flush=True)
        for line in lines[:12]:
            print("RES    ", line, flush=True)
    bad += ["fills"] * any(all_)
    kept, out = [], []
    for t in range(tails):
        st.write(first)
        logits = []
        for i in range(n - 1, n - 1 + steps):
            u.force(ids[i : i + 3], i)
            u.step()
            logits.append(u.d.read_logits().copy())
        s = st.read()
        out.append(np.stack(logits))
        if t == 0:
            end = s
            continue
        w = np.flatnonzero((out[0] != out[t]).reshape(steps, -1).any(1))
        real, _, lines = st.compare(end, 0, s, 0, n - 1 + steps)
        bad += ["tails"] * bool(len(w) or real)
        print(f"RES {name}: decode tail {t} against tail 0: {len(w)} of {steps} steps have other logits{f', first at position {n - 1 + w[0]}' if len(w) else ''}; state behind them: {real} words differ", flush=True)
        for line in lines[:4]:
            print("RES    ", line, flush=True)
    print(f"RES {name}: checksums of the tails' logits {[crc([o]) for o in out]}", flush=True)
    print(f"RES SUMMARY {name}: prefill's state in {fills} fills {'DIFFERS' if 'fills' in bad else 'equal'}; decode from one state, {tails} times {steps} steps, {'DIFFERS' if 'tails' in bad else 'equal'}", flush=True)
    return [(name, b) for b in sorted(set(bad))]


def main(cases, sizes, fills, tails, steps):
    ck, tab, bad = Checkpoint(), E.Tables(), []
    with mesh("FABRIC_1D_RING", trace=200_000_000) as m:
        t0 = time.time()
        W = Weights(m, ck)
        arena = Arena(m, max(M.PM_TOP + 4 * M.PM_GEN, SIZE))
        u = OneUser(m, W, tab, bail=300_000_000, pool_blocks=max(n for _, n, _ in cases) // 256 + 24, arena=arena, slots=1)
        u.d.write_table(0, 0, np.arange(1, u.d.pool_blocks - 15))
        p = Prefill(m, ck, W, tab, u.d, arena, sizes)
        print(f"RES loaded in {time.time() - t0:.1f} s", flush=True)
        u.force([120002] * 3, 0)
        u.step()
        ttnn.synchronize_device(m)
        u.capture()
        p.capture()
        print(f"RES captured, {time.time() - t0:.1f} s", flush=True)
        for c in cases:
            bad += case(m, u, p, *c, fills, tails, steps)
        u.close()
    print("RES", "FAIL" if bad else "PASS", bad)
    sys.exit(bool(bad))


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if "=" not in x]
    o = {"fills": 6, "tails": 8, "steps": 52, **{k: int(v) for k, v in (x.split("=") for x in sys.argv[1:] if "=" in x)}}
    main([(t, int(n), int(k)) for t, n, k in (c.split(":") for c in a[0].split(","))], tuple(int(x) for x in a[1].split(",")) if len(a) > 1 else (128, 512, 2048), **o)
