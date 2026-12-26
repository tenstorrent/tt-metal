"""line_all_gather as a task graph over every chip of one line (axis 1).

pattern="relay": store-and-forward. Per chip, per direction, per link a port: it sends its own shard's share, then
  relays the shards that arrived from upstream (landed in DRAM, arrival counter every `inc_every` chunks, read back
  from DRAM) — the fabric_all_gather example's scheme.
pattern="mcast": each chip's chunk is a chip-level multicast toward each end; routers drop a copy on every chip they
  pass (stock all_gather's scheme on a line); no worker relay.
Chunk = `chunk_tiles` pages consecutive in one bank (<= max payload). Link l carries every L-th chunk.
"""


def build(g, p, pattern="relay", chunk_tiles=13, inc_every=8):
    hw, c = g.hw, g.cost
    G = p["shape"]["G"]
    H, W = p["shape"]["x_per_chip"]
    page = p["shape"]["page_bytes"]
    tiles = (H // 32) * (W // 32)
    n_chunks = -(-tiles // chunk_tiles)
    L = hw.links
    rd_tiles = max(1, round(chunk_tiles * page / 2048))  # the cost layer prices bf16 (2048 B) tiles
    chip = lambda i: (0, i)
    lands = {i: [] for i in range(G)}
    for i in range(G):
        g.task(f"launch_{i}", c.fabric("launch"))
        g.task(f"open_{i}", c.fabric("open"), f"launch_{i}")
        g.task(f"fence_{i}", c.fabric("barrier", 1), f"open_{i}")
        g.task(f"first_{i}", c.fabric("first_packet"), f"fence_{i}")
    if pattern == "mcast":
        for i in range(G):  # own shard read once, multicast both ways
            for k in range(n_chunks):
                g.task(f"rd_{i}_{k}", c.dram_read(rd_tiles), f"launch_{i}", on=hw.reader(k % L, chip(i)))
        for src in range(G):
            for d, step, dist in (("E", 1, G - 1 - src), ("W", -1, src)):
                for k in range(n_chunks):
                    prev, at = [f"first_{src}", f"rd_{src}_{k}"], src
                    for h in range(dist):
                        tx = g.task(
                            f"tx_{src}_{d}_{k}_{h}",
                            c.link(chunk_tiles * page, payload=chunk_tiles * page),
                            prev,
                            on=hw.link(d, k % L, chip(at)),
                            priority=0 if h else 1,
                        )
                        at += step
                        land = g.task(f"land_{src}_{d}_{k}_{h}", c.fabric("hop"), tx)
                        lands[at].append(g.task(f"wr_{src}_{d}_{k}_{h}", c.dram_write(rd_tiles), land))
                        prev = [land]
        return
    # relay: port (chip at, direction d) sends shards at, at-step, ... (own first) to at+step
    tx_of = {}
    for d, step in (("E", 1), ("W", -1)):
        order = range(G) if step == 1 else range(G - 1, -1, -1)
        for at in order:
            nxt = at + step
            if not 0 <= nxt < G:
                continue
            shards = [at - step * j for j in range(G) if 0 <= at - step * j < G]
            prev_tx = {l: f"first_{at}" for l in range(L)}
            for s in shards:
                for k in range(n_chunks):
                    l = k % L
                    port = l + L * (step < 0)
                    if s == at:
                        rd = g.task(
                            f"rd_{at}_{d}_{k}", c.dram_read(rd_tiles), f"launch_{at}", on=hw.reader(port, chip(at))
                        )
                        needs = [rd, prev_tx[l]]
                    else:
                        # landed in my DRAM from upstream; the counter covers it once the inc_every-th chunk lands
                        kk = min(n_chunks - 1, (k // inc_every + 1) * inc_every - 1)
                        rd = g.task(
                            f"rr_{at}_{d}_{s}_{k}",
                            c.dram_read(rd_tiles),
                            [f"wr_{s}_{d}_{kk}_{at}"],
                            on=hw.reader(port, chip(at)),
                        )
                        needs = [rd, prev_tx[l]]
                    tx = g.task(
                        f"tx_{s}_{d}_{k}_{at}",
                        c.link(chunk_tiles * page, payload=chunk_tiles * page),
                        needs,
                        on=hw.link(d, l, chip(at)),
                    )
                    prev_tx[l] = tx
                    land = g.task(f"land_{s}_{d}_{k}_{nxt}", c.fabric("hop"), tx)
                    lands[nxt].append(g.task(f"wr_{s}_{d}_{k}_{nxt}", c.dram_write(rd_tiles), land))
