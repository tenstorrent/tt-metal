# walk_delivery_exposure: attributing the split-lines walk's exposed delivery (verdict NULL)

BH p300c, 1350 MHz, 2026-12-03. Shapes from `feature_spec.LOOSE_CASES`: Qwen-Image wo (`M4096_K4096_N4096`, LoFi),
FLUX.2-dev to_out (`M2048_K6144_N3072`, HiFi2), Qwen w_down (`M4096_K12288_N4096`, LoFi). All runs use the fixed user
config (fp32 DEST, packer L1 acc, the case's fidelity).

## Layout

- `op_copy/`: a copy of the op (host + kernels). Kernel includes point at `op_copy/kernels`. With no knobs set it is the
  op as committed (Qwen wo 432.4 us here, against 432.8 for the real op).
- `test_walk_exposure.py`: runs one case through the copy (or the real op with `WDE_OP=real`), checks PCC against
  torch, and prints the plan. `WDE_KNOBS="NAME=VALUE;..."` sets the copy's program-descriptor knobs.
- `run.sh <name> <-k token> "<knobs>"`: runs the test once under the profiler and copies that run's device log
  to `logs/<name>.csv`. The CSVs were deleted to keep the directory small; `logs/run_*.txt` keep each run's result lines.
- `zones.py`, `rounds.py`, `body_by_role.py`: read the device log on the host. They report per-delivery compute
  waits and body times, the line round timeline (reserve, read barrier, send, receive), and body time split by the
  core's injector role.

## Attribution zones and probes (ABLATE_DEFINES, all off by default)

| define | where | what |
|---|---|---|
| `WDE_ZONES` | kwalk, line_stream | `c_wa` / `c_wb`: compute's per-delivery A / B wait. `l_res` / `l_rdb` / `l_snd` / `l_rcv`: the line round's slot reserve, the turn's read barrier, the send, and the receive. `c_thr`: a firmware-throttled matmul pass |
| `GM_ABLATE_DM` | (existing) | operand reads and line deliveries stubbed |
| `GM_ABLATE_A` + `GM_ABLATE_B` | (existing) | operand DRAM reads stubbed; the multicasts still run |
| `WDE_SMALL_MC[_A/_B]` | line_stream | multicast payload cut to 64 B; the handshake is kept |
| `WDE_POLL_ITERS:n`, `WDE_SELF_COPY`, `WDE_SELF_READ` | line_stream, ablated branch | artificial L1 polling / a local NoC copy / a local NoC read during the compute-only walk |

## Candidates (host knobs in `op_copy/*_program_descriptor.py`, all 0 = the op as committed)

| knob -> define | mechanism | result |
|---|---|---|
| `R1A_LINE_SERIAL_HEAD` -> `GM_LINE_SERIAL_HEAD` | in the first H calls only round r's injector issues | flat or worse |
| `R1A_LINE_POLL_BACKOFF` -> `GM_LINE_POLL_BACKOFF` | the receiver acks, then polls its flag every N cycles (`gm_rx::SplitReceiver`) | flat |
| `R1A_LINE_DEFER_START` -> `GM_LINE_DEFER_START` (+ `GM_LINE_DEFER_ONLY_NEXT`) | round 0's non-injectors ack first and issue their startup share D cycles after kernel start. With ONLY_NEXT only round 1 is issued, and as a whole turn | Qwen wo flat, FLUX -0.8 % (noise band), w_down flat |
| `GM_K_HEAD_0..3` (ABLATE_DEFINES) | explicit head-ramp widths | flat |
| `GM_LINE_ACK_DELAY` (+ `_FROM`) | B acks delayed so B's multicast lands after A's | regression (+10 us) |

## Graduation

Nothing graduates: no candidate moved the focus shape outside the noise band. If the coordinator wants
`R1A_LINE_DEFER_START` for FLUX anyway, it needs:

- **Host**: knob `R1A_LINE_DEFER_START = 2000` (cycles). Under `split`, emit `GM_LINE_DEFER_START` and
  `GM_LINE_DEFER_ONLY_NEXT = 1` on the readers and the writer.
- **Kernels**:
  - `line_stream.hpp`: `Stream::share()`, the `defer` branch of `round()` (ack, issue the share inside the round-0 wait
    once the deadline passes, then consume the flag), and `t0_`. Also `LazyRx` / `NoLazyRx`.
  - Reader and writer: under the define, construct `gm_line::LazyRx<gm_rx::SplitReceiver<mc, rt_offset>>` as the line
    receiver. The reader also needs `#include` of `..._rx_split.hpp`.
- **Raw path**: the split ack / poll / consume replaces `ReceiverPipe::receive`. The protocol is unchanged; the
  justification is the same as `rx_split.hpp`'s.
- **L1**: none.
