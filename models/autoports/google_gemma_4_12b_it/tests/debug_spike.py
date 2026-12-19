# SPDX-License-Identifier: Apache-2.0
"""Debug tool for device-only KL spikes: teacher-forced decode of one golden text; at the chosen positions the 49
programs run one by one and the residual after every layer is read back (bufs.x on the 16 M cores, bufs.xn on a
column core), plus optionally the layer's K/V cache rows at that position. Saves a .pt for host analysis.

  python -m models.autoports.google_gemma_4_12b_it.tests.debug_spike --text agentic --pos 98 99 100 --out F.pt
"""
import argparse

import torch

import ttnn

from ..tt.core import Gemma4Core
from ..tt.decode_layer import NSL, MBuffers
from ..tt.kv_layout import standalone_layout
from ..tt.l1cfg import device_kwargs
from ..tt.prefill import contiguous_page_tables

G = "/home/ttuser/bringup-gemma4-12b-p150/work/goldens/short"


def retile(t16, th, ntiles):
    """L1 contents read back through a [16,32]-tiled view -> the first ntiles [th,32] tiles, as [th, ntiles*32]."""
    vals = []
    for k in range(t16.shape[1] // 32):
        blk = t16[:16, 32 * k : 32 * k + 32]
        vals.append(torch.cat([blk[:, :16].reshape(-1), blk[:, 16:].reshape(-1)]))
    raw = torch.cat(vals)
    out = torch.zeros(th, ntiles * 32)
    for k in range(ntiles):
        c = raw[k * th * 32 : (k + 1) * th * 32]
        out[:, 32 * k : 32 * k + 16] = c[: th * 16].reshape(th, 16)
        out[:, 32 * k + 16 : 32 * k + 32] = c[th * 16 :].reshape(th, 16)
    return out


def read_x(core, dev, th):
    """Residual x (bf16, after the last program) from the M cores' bufs.x -> [th, 3840] logical order."""
    raw = ttnn.to_torch(core.bufs.x).float()  # [16 * n_column_cores, 256]
    cols = MBuffers.columns(dev)
    idx = {(c.x, c.y): s for s, c in enumerate(cols)}
    out = torch.zeros(th, 3840)
    for o, c in enumerate(core._engine(th).cores):
        b, h = o // 2, o % 2
        s = idx[(c.x, c.y)]
        sl = retile(raw[16 * s : 16 * s + 16], th, NSL)
        for j in range(NSL if h == 0 else 7):
            n = b + 8 * (h * NSL + j)
            out[:, 32 * n : 32 * n + 32] = sl[:, 32 * j : 32 * j + 32]
    return out


def read_xn(core, th):
    xb = retile(ttnn.to_torch(core.bufs.xn).float()[:16], th, 128)
    out = torch.zeros(th, 3840)
    for n in range(120):
        b, jj = n % 8, n // 8
        h = 1 if jj >= NSL else 0
        slot = (2 * b + h) * NSL + (jj - h * NSL)
        out[:, n * 32 : (n + 1) * 32] = xb[:, slot * 32 : (slot + 1) * 32]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", default="agentic")
    ap.add_argument("--pos", type=int, nargs="+", default=[])
    ap.add_argument("--all", action="store_true", help="per-layer readback at every position (x only, bf16)")
    ap.add_argument("--max-steps", type=int, default=100000)
    ap.add_argument("--kv", action="store_true", help="also read every layer's K/V rows at the debug positions")
    ap.add_argument("--kv-layers", type=int, nargs="*", default=[], help="at --pos: these layers' K/V rows 0..pos")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    ids = torch.load(f"{G}/{args.text}/ids.pt").long()
    S = len(ids)
    max_len = 2048 if S <= 2048 else 4096
    dev = ttnn.open_device(device_id=0, **device_kwargs(trace_region_size=64 * 1024 * 1024))
    res = {"text": args.text, "pos": {}}
    try:
        core = Gemma4Core(dev, max_seq_len=max_len, load_prefill=False)
        tables, nb = contiguous_page_tables(1, max_len, standalone_layout(num_blocks=1, max_seq_len=max_len))
        layout = standalone_layout(num_blocks=nb, max_seq_len=max_len)
        kv = core.allocate_kv_cache(layout)
        inp = core.decode_inputs(16)
        for g, grp in enumerate(layout.groups):
            t = torch.zeros(32, grp.table_width, dtype=torch.int32)
            t[:1, : tables[g].shape[1]] = tables[g][:, : grp.table_width]
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(t, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT), inp["page_tables"][g]
            )
        res["tables"] = tables
        res["layer_group"] = layout.layer_group
        out = ttnn.from_torch(
            torch.zeros(1, 1, 32, 262144),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=dev,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        th = 2
        ref = torch.load(f"{G}/{args.text}/logits.pt")["logprobs_fp16"]
        last = min(S - 1, args.max_steps) if args.all else max(args.pos)
        dbg = set(range(last + 1)) if args.all else set(args.pos)
        res["x_all"], res["kl_all"], res["xn_chk"] = {}, {}, {}
        for p in range(last + 1):
            tok = torch.zeros(1, 1, 1, 32, dtype=torch.int32)
            pos = torch.full((32,), -1, dtype=torch.int32)
            tok[0, 0, 0, 0] = int(ids[p])
            pos[0] = p
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(tok, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT), inp["tokens"]
            )
            ttnn.copy_host_to_device_tensor(
                ttnn.from_torch(pos, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT), inp["positions"]
            )
            if p not in dbg:
                core.decode_step(kv, 1, out)
                continue
            key = (th, out.buffer_address())
            if key not in core.programs:
                core.programs[key] = core._build(th, out)
            io = [inp["tokens"], out]
            xs, xns, kvs = [], [], []
            for li, pd in enumerate(core.programs[key]):
                ttnn.generic_op(io, pd)
                ttnn.synchronize_device(dev)
                if li < core.n_layers:
                    xs.append(read_x(core, dev, th)[0].clone())
                    xns.append(read_xn(core, th)[0].clone())
                    if args.kv and p in args.pos:
                        k, v = kv[li]
                        grp = layout.group_of(li)
                        blk = int(tables[layout.layer_group[li]][0, p // grp.block_size])
                        kk = ttnn.to_torch(k).float()[blk, :, p % grp.block_size].clone()
                        vv = ttnn.to_torch(v).float()[blk, :, p % grp.block_size].clone()
                        kvs.append((kk, vv))
                    if li in args.kv_layers and p in args.pos:
                        k, v = kv[li]
                        grp = layout.group_of(li)
                        j = torch.arange(p + 1)
                        blk = tables[layout.layer_group[li]][0, j // grp.block_size].long()
                        kk = ttnn.to_torch(k).float()[blk, :, j % grp.block_size].clone()  # [p+1, H, hd]
                        vv = ttnn.to_torch(v).float()[blk, :, j % grp.block_size].clone()
                        res.setdefault("kv_full", {})[(p, li)] = (kk.bfloat16(), vv.bfloat16())
            lg = ttnn.to_torch(out)[0, 0, 0].float()
            lp = torch.log_softmax(lg, -1)
            rf = ref[p].float()
            kl = (rf.exp() * (rf - lp)).sum().item()
            if p in args.pos or not args.all or kl > 0.5 or p % 100 == 0:
                print(f"pos {p}: KL {kl:.4f} top1 {int(lp.argmax())} ref {int(rf.argmax())}", flush=True)
            if p in args.pos:
                res["pos"][p] = {"x": torch.stack(xs), "xn": torch.stack(xns), "kl": kl, "kv": kvs, "logits": lg.half()}
            if args.all:
                X = torch.stack(xs)
                res["x_all"][p] = X.bfloat16()
                res["kl_all"][p] = kl
                xn = torch.stack(xns)
                xr = X * torch.rsqrt(X.pow(2).mean(-1, keepdim=True) + 1e-6)
                res["xn_chk"][p] = ((xr - xn).norm(dim=-1) / xn.norm(dim=-1)).max().item()
        torch.save(res, args.out)
    finally:
        ttnn.close_device(dev)


if __name__ == "__main__":
    main()
