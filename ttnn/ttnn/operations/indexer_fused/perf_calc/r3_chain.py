"""One row's k / w reduce chain on the Kimi S640 ring (chips 0..3, FIN on chip 2; FWD chain 0 -> 1 -> 2, BWD 3 -> 2).

The k / w partial matmuls are paced by the [wk | wp] multicast, not by compute: their end times are taken from the
zone profile (assumed). early_k_relay=1 lets the relay chip's k relay run before its w partial."""


def build(g, p, early_k_relay=0, kmm_us=16.5, wmm_us=4.8):
    hw, c = g.hw, g.cost
    S2, R, F, S1 = (0, 0), (0, 1), (0, 2), (0, 3)

    def hop(name, nbytes, needs, src, d="E"):
        post = g.task(f"{name}_pull", c.noc(nbytes, "far"), needs)  # writer post + port pull
        tx = g.task(f"{name}_tx", c.link(nbytes), post, on=hw.link(d, 0, chip=src))
        return g.task(f"{name}_land", c.fabric("hop"), tx)

    kmm, wmm = {}, {}
    for ch in (S2, R, F, S1):
        kmm[ch] = g.task(
            f"kmm{ch[1]}", c.assumed(kmm_us, "k partial, paced by the wk multicast (zones)"), on=hw.compute(0, chip=ch)
        )
    for ch in (S2, F, S1):
        wmm[ch] = g.task(
            f"wmm{ch[1]}",
            c.assumed(wmm_us, "w partial, paced by the wp multicast (zones)"),
            kmm[ch],
            on=hw.compute(0, chip=ch),
        )
    k_s2 = hop("k_s2", 8192, kmm[S2], S2)
    k_s1 = hop("k_s1", 8192, kmm[S1], S1, "W")
    if early_k_relay:
        krel = g.task("krel", c.compute("add", 4), [kmm[R], k_s2], on=hw.compute(0, chip=R), priority=0)
        wmm[R] = g.task("wmm1", c.assumed(wmm_us, "w partial (zones)"), [kmm[R], krel], on=hw.compute(0, chip=R))
    else:
        wmm[R] = g.task("wmm1", c.assumed(wmm_us, "w partial (zones)"), kmm[R], on=hw.compute(0, chip=R))
        krel = g.task("krel", c.compute("add", 4), [wmm[R], k_s2], on=hw.compute(0, chip=R))
    k_r = hop("k_r", 8192, krel, R)
    w_s2 = hop("w_s2", 2048, wmm[S2], S2)
    w_s1 = hop("w_s1", 2048, wmm[S1], S1, "W")
    wrel = g.task("wrel", c.compute("add", 1), [wmm[R], krel, w_s2], on=hw.compute(0, chip=R))
    w_r = hop("w_r", 2048, wrel, R)
    on = hw.compute(0, chip=F)
    x = g.task("kfin", c.compute("add", 8), [wmm[F], k_r, k_s1], on=on)
    for i, (op, n) in enumerate(
        [
            ("reduce_row", 4),
            ("sub", 4),
            ("square", 4),
            ("reduce_row", 4),
            ("add", 1),
            ("rsqrt", 1),
            ("mul", 4),
            ("mul", 4),
            ("add", 4),
        ]
    ):
        x = g.task(f"ln{i}_{op}", c.compute(op, n, "HiFi2"), x, on=on)
    cache = g.task("cache_wr", c.dram_write(4), x, on=hw.store(0, chip=F))
    wfin = g.task("wfin", c.compute("add", 2), [x, w_r, w_s1], on=on)
    g.task("weights_wr", c.dram_write(1), [wfin, cache], on=hw.store(0, chip=F))
