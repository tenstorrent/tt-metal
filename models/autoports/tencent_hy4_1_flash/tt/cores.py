"""Core roles. W cores: 3 readers per DRAM bank on NoC0 and 1 on NoC1, the split that reads 510 GB/s (tools/probes)."""
# the probe's place(3, 1, "same") as [bank][reader] = (x, y); reader 3 reads on NoC1
def _place():
    from models.autoports.tencent_hy4_1_flash.tools.probes.b_dram import place
    out = [[None] * 4 for _ in range(8)]
    n = [0] * 8
    for core, bank, _, noc in place(3, 1, "same"):
        if noc:
            out[bank][3] = core
        else:
            out[bank][n[bank]] = core
            n[bank] += 1
    return out


W = _place()
W_LIST = [W[b][r] for b in range(8) for r in range(4)]
