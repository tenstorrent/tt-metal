"""Host copy of the device sampler's seed derivation (dec_dm.hpp: seeds) for tests and for the prefill program."""
U = 0xFFFFFFFF


def fmix(h):
    h ^= h >> 16
    h = h * 0x85EBCA6B & U
    h ^= h >> 13
    h = h * 0xC2B2AE35 & U
    return h ^ h >> 16


def seeds(seed, pos):
    """64-bit request seed, position of the token to sample -> the two words sample_best takes"""
    s0 = fmix((seed & U) ^ fmix(pos & U))
    return s0, fmix((seed >> 32 & U) ^ (s0 * 0x9E3779B9 + pos & U))
