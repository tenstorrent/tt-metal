# Qwen3.8-Flash-Next on the 32-chip Galaxy simulator

The Flash-Next tests run on the 32-chip Blackhole Galaxy simulator (ttsim `bh_x32`), mesh (8, 4), `FABRIC_2D_TORUS_XY`. Simulator results are correctness evidence only; the simulator's timing says nothing about hardware performance.

## What is here

| File | Purpose |
|---|---|
| `run_sim.sh` | Stages the simulator, sets the environment and runs each selected test in its own process. |
| `blackhole_galaxy_ttsim_v1.10.9.yaml` | Cluster descriptor of the simulated 32-chip Galaxy. |
| `__init__.py` | Simulator-only switches, all gated on `TT_METAL_SIMULATOR` (which only `run_sim.sh` sets). |

## 1. Download the simulator

`run_sim.sh` looks for the 32-chip library at `<tt-metal root>/sim/v1.10.9/libttsim_bh_x32.so`: a `sim/` directory at the root of the checkout, next to `tt_metal/` and `models/`, not this directory. From the tt-metal root:

```bash
for chip in bh bh_x32; do
    curl --fail --location -o sim/v1.10.9/libttsim_${chip}.so --create-dirs \
        https://github.com/tenstorrent/ttsim/releases/download/v1.10.9/libttsim_${chip}.so
done
ls -l sim/v1.10.9/   # libttsim_bh.so  libttsim_bh_x32.so
```

Only `libttsim_bh_x32.so` is used by the runner. The libraries are ignored by git (`*.so`), so they stay in place across checkouts and rebases.

The checkout pins ttsim v1.9.8 (`tt_metal/ttsim-version`), but its 32-chip library aborts on the first fabric transfer of a collective (`UnimplementedFunctionality: eth_txq_regs_wr32`), so the runner uses v1.10.9.

The 32-chip simulator forks a lot of memory; if opening the mesh fails on `fork`, allow overcommit: `sudo sysctl vm.overcommit_memory=1`.

## 2. Run the tests

From the tt-metal root, with tt-metal built and `python_env` active:

```bash
bash models/demos/qwen38_flash_next/sim/run_sim.sh \
    "models/demos/qwen38_flash_next/tests/test_galaxy_gdn_attention.py::test_gdn_2d_tp_matches_hf[blackhole-128-8x4]"
```

Any pytest target works (file, `file::test`, `-k` expressions). Each selected test runs in its own process, because re-opening the simulated mesh in the same process hits the fixed 30 s firmware-init timeout. Each test opens the simulated mesh (~4 min) and takes about 10–30 min; the output marks every test with `=== OK` or `=== FAILED`.

If it stops with `Missing: .../sim/v1.10.9/libttsim_bh_x32.so`, the library is not in the directory above.

### Environment

| Variable | Default | Meaning |
|---|---|---|
| `QWEN38_SIM_VERSION` | `v1.10.9` | ttsim release under `<tt-metal root>/sim/` |
| `QWEN38_SIM_LIB` | `sim/$QWEN38_SIM_VERSION/libttsim_bh_x32.so` | Simulator library stored elsewhere |
| `QWEN38_SIM_YAML` | `blackhole_galaxy_ttsim_v1.10.9.yaml` (this directory) | Simulator cluster descriptor |
| `QWEN38_SIM_TIMEOUT` | `1800` | Per-test timeout, seconds |
| `TT_METAL_FABRIC_ROUTER_SYNC_TIMEOUT_MS` | `600000` | The simulated ethernet handshake is far slower than hardware |

## Simulator-only behaviour

All of it is gated on `TT_METAL_SIMULATOR`; hardware runs are unaffected.

- **Ordered deallocate.** The 32-chip ttsim can return from a TTNN op while its device work is still queued, so a forced free may release a buffer that queued work still reads (silently wrong results). The tests call `install_ordered_deallocate()` (`tests/conftest.py`), which makes every `ttnn.deallocate` synchronize its device first.
- **Packer L1 accumulation off.** ttsim does not model it and aborts on the packer zero-flag setting. Compute kernel configs use `PACKER_L1_ACC` from this package (on for hardware, off under `TT_METAL_SIMULATOR`); new configs must use it instead of `packer_l1_acc=True`.
- **No attention.** The SDPA kernel uses packer L1 accumulation in its softmax row reductions whatever the compute config, so the attention tests need hardware. `test_galaxy_decoder_layer.py` skips its attention layer under `TT_METAL_SIMULATOR`.
