"""CPU test: the vectorised drafter frontier mask (tt/mtp.draft_mask) equals the per-position loop it replaced (dround 465c53a1d77)."""


def test_draft_mask_matches_loop():
    import torch

    from models.demos.blackhole.deepseek_v41_flash.tt import mtp

    P = 700
    ref = torch.full((P, mtp.L_D), -1e9)
    for f in range(P):
        for sl in range(mtp.RING):
            d = (f - sl) % mtp.RING
            if d <= mtp.WINDOW - 1 and f - d >= 0:
                ref[f, sl] = 0.0
        ref[f, mtp.RING : mtp.RING + mtp.BLOCK] = 0.0
    assert torch.equal(mtp.draft_mask(P), ref)
