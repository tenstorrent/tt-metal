"""Combine visualization data (EP4_COMBVIZ, test_ep4_layer.comb_variants): chips.json, each chip's physical NoC layout
(Tensix columns from the cluster descriptor's harvest mask, the DRAM banks' endpoints, the fabric's ethernet cores), and
a JSON per combine variant: every adder's and port's placement, work and stamps, times in us from the chip's earliest
combine stamp, coordinates [x, y] in NOC0 physical coordinates.

Tensix columns: the descriptor's harvest_mask has bit i set when NOC0 column T6_X[i] is fused off (UMD sorts the
fused columns' locations); logical column c is the c-th unharvested column, logical row r NoC row r + 2. The adders and
ports stamp their own NoC node id (NOC0), which with NoC translation is the translated coordinate (x T6_X[c]): kept as
noc0_translated, checked against that."""

import json
import os
import socket

import numpy as np
import torch

import ttnn
from models.demos.ws_expert.noc_flow_model import DRAM, EP_LEGACY, EP_RELOC, H as NOC_H, W as NOC_W

T6_X = (1, 2, 3, 4, 5, 6, 7, 10, 11, 12, 13, 14, 15, 16)
ETH_Y = 1
NOTES = (
    "NoC routing (Blackhole, tt-isa-documentation BlackholeA0/NoC/RoutingPaths.md): NOC0 unicast goes X first then Y, "
    "rightwards (+x) then downwards (+y); NOC1 goes Y first then X, upwards (-y) then leftwards (-x); both wrap at the "
    "edges (17 x 12 torus, x 0..16, y 0..11). Coordinates are NOC0 physical. Tensix x 1-7 and 10-16, rows y 2-11; "
    "ethernet cores row y 1; DRAM columns x 0 and x 9 (3 endpoints a bank). "
    "Adder times: t_start / t_end the compute's first unpack / last pack; t_table_in the reader's run table loaded; "
    "t_reads_done the reader's last O row landed; t_go the writer's start (ports' go and run table in); t_wr_end the "
    "writer's end (its fence written). Wait fields are cycle counters / aiclk: o_read_wait_us (reader blocked on O "
    "reads), cb_space_wait_us (reader waiting for CB space), compute_in_wait_us / compute_out_wait_us, credit_wait_us "
    "(writer waiting for a port slot's credit), row_wait_us (writer waiting for the compute's row). Port times: "
    "t_start / t_end its kernel; idle_us passes that sent nothing, header_us / send_us / credit_us building headers / "
    "issuing sends / crediting adders, space_us waiting for router space, retire_us retiring sends, loop_us the send "
    "loop. rows_by_home: the adder's partial rows (tokens with at least one pair) per home chip column; o_rows_by_home "
    "its O rows (pairs) read; o_banks_read: {bank: O rows read from it}; rows_to_port: {port index: rows}. Port "
    "feeders: the adders that sent it rows (from the run records); feeders_scanned: the adders it scans (a superset). "
    "Not measured (omitted): per-row timing, per-port per-feeder timing, the fabric's hop times and the far chip's "
    "writes into P, the gate counter increments' times. gate true on an adder or port: the gate core (the home "
    "pass's counters) also runs that combine kernel; role 'gate': it runs none. "
    "Cores' noc0_translated: the NoC node id each adder / port stamped (my_x / my_y on NOC0); on Blackhole with NoC "
    "translation it is the translated coordinate (x T6_X[logical x], y logical y + 2), not physical; noc0 is the "
    "physical position from the harvest mask."
)
NOC_USE = {"o_read": 0, "adder_to_port": 1, "adder_local_write": 1, "port_to_eth": 1}
_CACHE = {}


def _u32(t):
    return (ttnn.to_torch(t).to(torch.int64) & 0xFFFFFFFF).numpy()


def _rel(v, ref):
    return ((np.asarray(v, dtype=np.int64) - ref + (1 << 31)) & 0xFFFFFFFF) - (1 << 31)


def _harvesting():
    import yaml

    d = yaml.safe_load(open(ttnn.cluster.serialize_cluster_descriptor()))
    return {int(k): v for k, v in (d.get("harvesting") or {}).items()}


def _bank_table(dev):
    for mod in (ttnn.cluster, getattr(ttnn, "_ttnn", None) and ttnn._ttnn.cluster):
        fn = getattr(mod, "get_dram_bank_table", None) if mod is not None else None
        if fn is not None:
            return fn(dev)
    return None


def _o_bank_counts(lc, runs, smask):
    """[G, 8] O rows a token reads from each DRAM bank (O's pages interleaved over 8 banks), as e4_comb_rd.cpp."""
    base, cnt = runs[:, 0], runs[:, 1]
    out = np.zeros((len(runs), 8), dtype=np.int64)
    for j in range(int(cnt.max()) if len(cnt) else 0):
        ok = cnt > j
        d = base + j
        le = runs[:, 16 + j]
        if lc.oeast:
            pg = (d >> 2) * 8 + 4 + (d & 3)
        elif lc.oside:
            sm = np.array(smask, dtype=np.int64)
            side = (sm[np.clip(le >> 5, 0, 4)] >> (le & 31)) & 1
            pg = (d // 3) * 8 + side * 4 + 1 + d % 3 if lc.oside == 2 else (d >> 2) * 8 + side * 4 + (d & 3)
        else:
            pg = d
        np.add.at(out, (np.nonzero(ok)[0], (pg % 8)[ok]), 1)
    return out


def dump_chips(viz, mesh, lc, res, louts, sides, clk):
    """chips.json; caches the run records' per-token sums for dump_variant."""
    from models.demos.ws_expert import ep4_layer as el
    from models.demos.ws_expert.ws_lane5 import eth_x

    os.makedirs(viz, exist_ok=True)
    R, Cn = tuple(mesh.shape)
    hv = _harvesting()
    g = mesh.compute_with_storage_grid_size()
    topo = res.topology
    plan = el.mb.mesh_plan_uniform(R, Cn, topo["wrap_x"], topo["wrap_y"], 2)
    fm = ttnn.experimental.fabric_mux
    mcfg = fm.Config(
        mesh_device=mesh,
        num_full_size_channels=1,
        num_header_only_channels=0,
        num_buffers_per_full_size_channel=2,
        num_buffers_per_header_only_channel=0,
        full_size_channel_buffer_size_bytes=fm.channel_buffer_size_bytes(mesh),
        base_l1_address=ttnn.get_allocator_base_address(mesh, ttnn.BufferType.L1),
    )
    pcs = res.port_cores()
    runs_all = ttnn.get_device_tensors(louts["runs"])
    G = lc.C * lc.TX
    chips, notes = {}, []
    for r in range(R):
        for c in range(Cn):
            ci = r * Cn + c
            dev = int(mesh.get_device_id(ttnn.MeshCoordinate(r, c)))
            h = hv.get(dev, {})
            hm = int(h.get("harvest_mask", 0))
            cols = [x for i, x in enumerate(T6_X) if not hm >> i & 1]
            l2n = {f"{lx},{ly}": [cols[lx], ly + 2] for ly in range(g.y) for lx in range(g.x)}
            mode, dram = None, []
            tab = _bank_table(dev)
            for b in range(8):
                e = {"bank": b, "noc0": [list(p) for p in DRAM[b]]}
                if tab is not None and int(tab[b]["noc_x"]) in (17, 18):
                    ep0 = (int(tab[b]["noc_y"]) - 12) % 3
                    e["noc0_ep"] = list(DRAM[b][ep0])
                    if EP_LEGACY[b][0] != EP_RELOC[b][0]:
                        mode = "legacy" if ep0 == EP_LEGACY[b][0] else "relocated" if ep0 == EP_RELOC[b][0] else mode
                dram.append(e)
            if mode is not None:
                for b, e in enumerate(dram):
                    e["noc1_ep"] = list(DRAM[b][(EP_LEGACY if mode == "legacy" else EP_RELOC)[b][1]])
            elif ci == 0:
                notes.append("DRAM endpoint view not determined (no bank table): noc0_ep / noc1_ep omitted")
            eth = []
            for (rr, cc, d, li), (x, y, link) in sorted(pcs.items()):
                if (rr, cc) != (r, c):
                    continue
                peer = tuple(plan[(r, c)][d]["peer"])
                ex = eth_x(mesh, mcfg, (r, c), peer, link)
                eth.append(
                    {"noc0": [ex, ETH_Y], "dir": d, "link": li, "fabric_link": link, "peer": list(peer),
                     "port_core": [x, y], "port_core_noc0": l2n[f"{x},{y}"]}
                )
            runs = _u32(runs_all[ci]).reshape(-1, 32)[:G]
            smask = sides[ci] if sides is not None else [0] * 5
            bc = _o_bank_counts(lc, runs, smask)
            cnt = runs[:, 1].astype(np.int64)
            home = np.arange(G) // lc.TX
            _CACHE[ci] = dict(
                cum_bank=np.vstack([np.zeros((1, 8), np.int64), np.cumsum(bc, 0)]),
                cnt=cnt, home=home,
                cum_rows=np.vstack([np.zeros((1, Cn), np.int64), np.cumsum(np.eye(Cn, dtype=np.int64)[home] * (cnt > 0)[:, None], 0)]),
                cum_pairs=np.vstack([np.zeros((1, Cn), np.int64), np.cumsum(np.eye(Cn, dtype=np.int64)[home] * cnt[:, None], 0)]),
                l2n=l2n, cols=cols,
            )
            gx, gy = el.gate_core(mesh)
            chips[f"{r},{c}"] = {
                "device_id": dev,
                "harvest_mask": hm,
                "eth_harvesting_mask": int(h.get("eth_harvesting_mask", 0)),
                "dram_harvesting_mask": int(h.get("dram_harvesting_mask", 0)),
                "tensix_noc0": [[x, y] for y in range(2, NOC_H) for x in cols],
                "logical_to_noc0": l2n,
                "dram": dram,
                "dram_view": mode,
                "eth": eth,
                "o_banks": [b for b in range(8) if bc[:, b].sum() > 0],
                "o_rows_per_bank": [int(v) for v in bc.sum(0)],
                "gate_core": l2n[f"{gx},{gy}"],
            }
    meta = {
        "len": os.environ.get("EP4_LEN", ""),
        "node": socket.gethostname(),
        "aiclk": clk,
        "noc_grid": [NOC_W, NOC_H],
        "mesh": [R, Cn],
        "compute_grid": [g.x, g.y],
        "tx": lc.TX,
        "notes": NOTES + (" " + " ".join(notes) if notes else ""),
        "noc_use": NOC_USE,
    }
    with open(os.path.join(viz, "chips.json"), "w") as f:
        json.dump({"meta": meta, "chips": chips}, f, separators=(",", ":"))


def _name(kn):
    from models.demos.ws_expert.ep4_layer import COMB_NBUF

    nb = "" if kn["nbuf"] == COMB_NBUF else f"_nbuf{kn['nbuf']}"
    tb = "_tbar" if kn.get("tbar") else ""
    return f"aperm{kn['aperm']}_split{kn['split']}{nb}{tb}"


def dump_variant(viz, mesh, lc, ast, pst, clk, per_ms, spec):
    """<aperm>_<split>[_nbuf<n>].json for the combine just run (ep4_layer.LAST_COMBINE its placement; ast / pst its stamps)."""
    from models.demos.ws_expert import ep4_layer as el

    L = el.LAST_COMBINE
    kn, acores, rng, ports = L["knobs"], L["acores"], L["rng"], L["ports"]
    R, Cn = tuple(mesh.shape)
    gate = el.gate_core(mesh)
    us = lambda v: round(float(v) / clk, 2)
    A, P_ = ttnn.get_device_tensors(ast), ttnn.get_device_tensors(pst)
    chips, chk = {}, {"stamped_id_is_translated": 0, "stamped_id_not_translated": 0}
    for r in range(R):
        for c in range(Cn):
            ci = r * Cn + c
            cc = _CACHE[ci]
            l2n = cc["l2n"]
            sa = _u32(A[ci]).reshape(-1, 8 * 64)
            sp = _u32(P_[ci]).reshape(-1, 8 * 64)
            sa = sa[sa[:, 56] != 0]
            sp = sp[sp[:, 56] != 0]
            starts = [sa[:, 0], sa[:, 61], sa[:, 59], sp[:, 0]]
            r0 = int(sa[0, 0])
            ref = r0 + int(min(_rel(s, r0).min() for s in starts if len(s)))
            t = lambda v: round(float(_rel(v, ref)) / clk, 2)
            pidx, alt = L["pidx"][c], L["alt"][c]
            # the port each token's partial goes to (e4_comb_wr.cpp: the alternate port for tokens with bit 1 set)
            G = len(cc["cnt"])
            gg = np.arange(G)
            port_of = np.full(G, -1, np.int64)
            for (h, l), pi in pidx.items():
                m = (cc["home"] == h) & ((gg & 1) == l) & (cc["cnt"] > 0)
                port_of[m] = pi
            for (h, l), pi in alt.items():
                m = (cc["home"] == h) & ((gg & 1) == l) & (cc["cnt"] > 0) & (((gg >> 1) & 1) == 1)
                port_of[m] = pi
            NP = len(ports[(r, c)])
            cum_port = np.vstack(
                [np.zeros((1, NP), np.int64), np.cumsum(np.eye(NP + 1, dtype=np.int64)[port_of][:, :NP], 0)]
            )
            cores, feeders = [], [[] for _ in range(NP)]
            seen = set()
            for row in sa:
                me = int(row[56]) - 1
                lx, ly = acores[me]
                a, nt = rng[me]
                nid = [int(row[57]) & 0xFF, int(row[57]) >> 8]
                pos = l2n[f"{lx},{ly}"]
                chk["stamped_id_is_translated" if nid == [T6_X[lx], ly + 2] else "stamped_id_not_translated"] += 1
                tp = cum_port[a + nt] - cum_port[a]
                for pi in np.nonzero(tp)[0]:
                    feeders[pi].append(me)
                bk = cc["cum_bank"][a + nt] - cc["cum_bank"][a]
                rec = {
                    "noc0": pos, "noc0_translated": nid, "logical": [lx, ly], "role": "adder", "i": me, "range": [a, nt],
                    "rows_by_home": [int(v) for v in cc["cum_rows"][a + nt] - cc["cum_rows"][a]],
                    "o_rows_by_home": [int(v) for v in cc["cum_pairs"][a + nt] - cc["cum_pairs"][a]],
                    "ports_fed": [int(pi) for pi in np.nonzero(tp)[0]],
                    "rows_to_port": {str(int(pi)): int(tp[pi]) for pi in np.nonzero(tp)[0]},
                    "o_banks_read": {str(b): int(bk[b]) for b in range(8) if bk[b]},
                    "t_start": t(row[0]), "t_end": t(row[63]), "t_table_in": t(row[61]), "t_reads_done": t(row[60]),
                    "t_go": t(row[59]), "t_wr_end": t(row[58]), "t_tbar": t(row[55]) if row[55] else None,
                    "o_read_wait_us": us(row[5]), "cb_space_wait_us": us(row[6]),
                    "compute_in_wait_us": us(row[1]), "compute_out_wait_us": us(row[2]),
                    "credit_wait_us": us(row[7]), "row_wait_us": us(row[8]),
                }
                if (lx, ly) == tuple(gate):
                    rec["gate"] = True
                cores.append(rec)
                seen.add((lx, ly))
            pl = ports[(r, c)]
            prs = []
            for row in sp:
                pi = int(row[56]) - 1
                d, li, (x, y), link, peer = pl[pi]
                nid = [int(row[57]) & 0xFF, int(row[57]) >> 8]
                pos = l2n[f"{x},{y}"]
                chk["stamped_id_is_translated" if nid == [T6_X[x], y + 2] else "stamped_id_not_translated"] += 1
                eth = [e for e in _chips_eth(viz, r, c) if e["dir"] == d and e["link"] == li]
                prs.append({
                    "i": pi, "noc0": pos, "noc0_translated": nid, "logical": [x, y],
                    "eth_noc0": eth[0]["noc0"] if eth else None, "dir": d, "link": li, "fabric_link": link,
                    "peer": list(peer), "homes": sorted({h for (h, l), q in pidx.items() if q == pi}),
                    "homes_alt": sorted({h for (h, l), q in alt.items() if q == pi}),
                    "rows": int(row[10]), "t_start": t(row[0]), "t_end": t(row[63]),
                    "idle_us": us(row[15]), "header_us": us(row[19]), "send_us": us(row[20]),
                    "credit_us": us(row[21]), "space_us": us(row[11]), "retire_us": us(row[16]),
                    "loop_us": us(row[12]), "passes": int(row[22]), "router_slots": int(row[17]),
                    "slot_bytes": int(row[18]), "feeders": feeders[pi], "feeders_scanned": L["feed"][c][pi],
                })
                cores.append({"noc0": pos, "noc0_translated": nid, "logical": [x, y], "role": "port", "i": pi,
                              "t_start": t(row[0]), "t_end": t(row[63])})
                if (x, y) == tuple(gate):
                    cores[-1]["gate"] = True
                seen.add((x, y))
            for key, pos in l2n.items():
                lx, ly = map(int, key.split(","))
                if (lx, ly) not in seen:
                    cores.append({"noc0": pos, "logical": [lx, ly], "role": "gate" if (lx, ly) == tuple(gate) else "idle"})
            chips[f"{r},{c}"] = {"combine_us": round(per_ms[ci] * 1e3, 2), "home": c, "cores": cores, "ports": prs}
    out = {"knobs": dict(kn, spec=spec), "check": chk, "chips": chips}
    with open(os.path.join(viz, _name(kn) + ".json"), "w") as f:
        json.dump(out, f, separators=(",", ":"))
    from loguru import logger

    logger.info(f"EP4 combviz {_name(kn)}: {chk}")


def _chips_eth(viz, r, c):
    if "chips" not in _CACHE:
        with open(os.path.join(viz, "chips.json")) as f:
            _CACHE["chips"] = json.load(f)["chips"]
    return _CACHE["chips"][f"{r},{c}"]["eth"]
