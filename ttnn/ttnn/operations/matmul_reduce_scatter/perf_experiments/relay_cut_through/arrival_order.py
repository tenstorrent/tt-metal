"""Line step order by the expected arrival time of each step's input (relay cut-through on the middle chips).

Unit = one slice transfer on a link. Forward slice j at chip p: the chain origin (chip 0) sends slices G-1..1 in
that order, so its input arrives at ~ (G-1-j) + p - 1 (+1 for its own hop count), i.e. est = (G-1-j) + p.
Backward slice j at chip p: origin chip G-1 sends 0..G-2, est = j + (G-1-p). Raw sends (chain origins) have no
input: est = their queue index. Steps sorted by (est, hops of the input), stable; per-direction order is preserved
(est is monotonic within a direction), so `my_sends == peer_arr` still holds. The final step stays last.
The ring keeps the stock order (untested here).
TIE: "near" = on a tie, the step whose input has travelled fewer hops first (mirror-symmetric);
     "far"  = the other way round.
"""


def install(pd, tie="near"):
    stock = pd.chip_steps

    def chip_steps(G, p, ring):
        if ring:
            return stock(G, p, ring)
        fwd, bwd, has_f, has_b = pd.chip_schedule(G, p, ring)
        keyed = []
        for i, (j, relay) in enumerate(fwd):
            hops = p if relay else 0
            est = (G - 1 - j) + hops if relay else i
            keyed.append((est, hops, (j, pd.SEND_RELAY if relay else pd.SEND_RAW, pd.FWD)))
        for i, (j, relay) in enumerate(bwd):
            hops = (G - 1 - p) if relay else 0
            est = j + hops if relay else i
            keyed.append((est, hops, (j, pd.SEND_RELAY if relay else pd.SEND_RAW, pd.BWD)))
        sign = 1 if tie == "near" else -1
        keyed.sort(key=lambda t: (t[0], sign * t[1]))
        steps = [t[2] for t in keyed]
        steps.append((p, pd.FINAL, (has_f, has_b)))
        return steps

    pd.chip_steps = chip_steps
    return chip_steps
