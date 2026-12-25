"""Core roles. W cores: 4 readers per DRAM bank, placed near the bank for the NoC they read on (tools/probes)."""


def w_cores(n0=2, n1=2):
    """[bank][reader] = ((x, y), noc): n0 readers per bank on NoC0, then n1 on NoC1.

    2 + 2 because a bank divides its rate evenly between the NoCs, not between readers: with 3 + 1 the total is the same,
    but the NoC1 reader runs twice as fast as the others and every stage ends with its slowest core."""
    from models.autoports.tencent_hy4_1_flash.tools.probes.b_dram import place

    p = place(n0, n1, "same")
    return [[(c, n) for noc in (0, 1) for c, b, _, n in p if b == bank and n == noc] for bank in range(8)]
