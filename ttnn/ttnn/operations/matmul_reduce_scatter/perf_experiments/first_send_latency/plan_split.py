# Variant: force a smaller piece (more rounds) via the plan. FSL_BM / FSL_BN env = piece rows / cols (tiles).
import os, dataclasses


def _install(pd):
    if getattr(pd, "_fsl_wrapped", False):
        return
    orig = pd.make_plan

    def mp(*a, **k):
        p = orig(*a, **k)
        bm = int(os.environ.get("FSL_BM", p.bm))
        bn = int(os.environ.get("FSL_BN", p.bn))
        gx_max = p.gx if p.bn == bn else None
        grid_gx, grid_gy = 11, 10  # p150 grid minus the port column (checked below)
        gy = min(grid_gy, pd._cdiv(p.Ms, bm))
        gx = min(grid_gx, pd._cdiv(p.Ns, bn))
        Rm, Rn = pd._cdiv(p.Ms, gy * bm), pd._cdiv(p.Ns, gx * bn)
        sb_h, sb_w = pd._subblock(bm, bn)
        q = dataclasses.replace(
            p, bm=bm, bn=bn, gx=gx, gy=gy, Rm=Rm, Rn=Rn, sb_h=sb_h, sb_w=sb_w, d_round=min(Rm * Rn, pd.D_ROUND_MAX)
        )
        print(
            f"[fsl plan] bm={bm} bn={bn} gx={gx} gy={gy} Rm={Rm} Rn={Rn} sb=({sb_h},{sb_w}) kb={q.kb} a_res={q.a_res} "
            f"d_round={q.d_round} (orig bm={p.bm} bn={p.bn} gx={p.gx} gy={p.gy})",
            flush=True,
        )
        return q

    pd.make_plan = mp
    pd._fsl_wrapped = True


_install(pd)
