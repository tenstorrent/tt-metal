# Probe (measurement, no assertion): which native ttnn.zeros forms launch a device program (2-D topology)
# vs a host write (1-D topology). Pins g6_zeros.NATIVE_PROGRAM_MIN_BYTES (Refinement 3 topology matching).
import ttnn

FORMS = [((1, 1, h, 128), ttnn.bfloat16) for h in (384, 416, 448, 480, 496, 512)]
FORMS += [((1, 1, h, 128), ttnn.float32) for h in (192, 224, 240, 256)]
FORMS += [((1, 1, 511, 100), ttnn.bfloat16), ((1, 1, 500, 128), ttnn.bfloat16), ((1, 1, 512, 120), ttnn.bfloat16)]


def test_native(device):
    for shape, dtype in FORMS:
        t = ttnn.zeros(list(shape), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)
        ttnn.synchronize_device(device)
        n = 1
        for d in shape:
            n *= d
        print(
            f"NATIVE bytes={n * (2 if dtype == ttnn.bfloat16 else 4):8d} {shape} {dtype}: topo={t.tensor_topology().distribution_shape()}"
        )
        ttnn.deallocate(t)
