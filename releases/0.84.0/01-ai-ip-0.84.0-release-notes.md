<!--
AI-IP release notes for v0.83.0 + v0.84.0 (since v0.82.0), the Dec-15 AI-IP release.
v0.83.0 is not a customer AI-IP release (release owner, 2026-12-01). Like v0.81.0 in the
v0.82.0 notes, it is folded into these notes.
Feature set: Jira epic AIIPSW-19 (Dec-15 Release) and its child tickets AIIPSW-41, 46, 101,
142, 143 and 144 (all Done, read 2026-12-15).

Built with gen_01.py from the tt-metal main history.
  release:  v0.84.0, commit c40b7c5b150 (stable, = v0.84.0-rc1). Its tree is main 0c6feb7b42
            (2026-12-01) plus one change to .github/sku_config.yaml.
            v0.83.0 is commit 87f9a228a06: main 5de0b53cf4 (2026-11-23) plus the same file.
  window:   the 1,473 PRs merged to main between the v0.82.0 cut (8b53dfa87b6, 2026-11-03)
            and the v0.84.0 cut (0c6feb7b42, 2026-12-01): 965 up to the v0.83.0 cut and
            508 after it. The GitHub release bodies list each window as one squashed
            "Promote main -> stable" PR (66948, 68047), so the PRs are enumerated here from
            the main history. No PR is only on the stable branch in this window.
  scope:    212 Quasar-related tt-metal PRs: 36 against the Dec-15 features,
            176 supporting. Plus 2 PRs in tt-umd. The other 1261 PRs of the
            window are not Quasar-related and are not listed (29 of them were left out by
            hand, 55 touch Quasar files only in passing).

Selection: a PR is Quasar-related when its title names Quasar, Horizon, Trinity, Saturn,
QSR, the emulators, ATT or the IP variants, or when a meaningful share of its files sits
under a Quasar-specific path (tt_llk_quasar/, ckernels/quasar/, tt-2xx/,
experimental/quasar/, the Quasar model and op-test trees, tests/scripts/quasar/,
impl/emulation/). Repository-wide refactors that touch a few Quasar files in passing are
left out, and so are PRs for Wormhole or Blackhole that only name a shared data format
(INT8, tiny tiles) or a shared model (GPT-OSS on QuietBox 2 or Galaxy).
A PR goes under a feature when its description says it was made for that feature.
Every selected PR is listed once.

Feature mapping by content (decision left open for the release owner):
  - No PR names AIIPSW-41 or AIIPSW-101. The INT8 changes to the Quasar LLK and compute
    API are listed under AIIPSW-41 (Trinity uses the same LLK), and the tiny-tile LLK
    changes under AIIPSW-101 (tiny tiles are the tile shapes of the SSR kernels).
  - No PR in the window was made for AIIPSW-46 (Trinity PDL port).
  - PRs 67305, 67319 and 67471 change both the GPT-OSS and the PDL op tests. They are
    listed once, under AIIPSW-142.

PR titles are reproduced as authored, with formatting-only passes so they render outside
GitHub: leading "#NNNNN:" issue prefixes, leading [bracket] tags and conventional-commit
type prefixes ("feat:", "fix:") removed, Markdown-active characters escaped, first letter
capitalised.
-->

# Quasar, Trinity and Horizon Release Notes - v0.83.0 + v0.84.0

> Combined release notes for **v0.83.0 + v0.84.0**, since **v0.82.0** (the Nov-13 AI-IP release). Delivered for the **Dec-15 AI-IP release**.

## Summary

- **TTNN/Kernel Ops: Quasar GPT-OSS related Kernel Ops** (AIIPSW-142) - 9 PR(s). TTNN kernel ops and tests for the GPT-OSS (gpt-oss-20b) model on Quasar.
- **TTNN/Kernel Ops: Quasar PDL related Kernel Ops** (AIIPSW-143) - 13 PR(s). TTNN kernel ops and tests for the Panoptic-DeepLab (PDL) model on Quasar.
- **TTNN/Kernel Ops: Port PDL Kernel Ops from Quasar to Trinity** (AIIPSW-46) - no PR made only for this port. Trinity uses the Quasar PDL kernel ops from `ttnn/cpp/ttnn/operations/experimental/quasar/`.
- **LLK: Trinity OFT LLK API INT8** (AIIPSW-41) - 9 PR(s). INT8 in the Quasar LLK and compute API, which Trinity uses with its four-row math.
- **LLK: Quasar SSR related LLK features** (AIIPSW-101) - 4 PR(s). Tiny tiles (tile shapes smaller than 32x32) in the Quasar LLK.
- **Fabric: Enable tt-fabric for Horizon** (AIIPSW-144) - 1 PR(s) in tt-metal, 2 in other repositories. Fabric routing over the Horizon NoC crossbar, with flat addresses.
- **Supporting work** - 176 PR(s) in 6 areas. See section 2.
- **Known issues** - 6 open issues, 4 of them on Trinity. See section 3.

## 1. Quasar, Trinity and Horizon changes

### TTNN/Kernel Ops: Quasar GPT-OSS related Kernel Ops (AIIPSW-142)  (9)

TTNN kernel ops and tests for the GPT-OSS (gpt-oss-20b) model on Quasar.

#### Model and op tests

- Gpt-oss Quasar bringup step 1: set up the model on a single Quasar device ([PR 64314](https://github.com/tenstorrent/tt-metal/pull/64314))
- Gpt-oss runs on small Quasar core grids ([PR 67102](https://github.com/tenstorrent/tt-metal/pull/67102))
- Add tt-sim quasar pdl and gpt-oss ops tests (also PDL, AIIPSW-143) ([PR 67305](https://github.com/tenstorrent/tt-metal/pull/67305))
- Add small grid qsr pdl and gpt-oss test cases (also PDL, AIIPSW-143) ([PR 67319](https://github.com/tenstorrent/tt-metal/pull/67319))
- Skip quasar gpt-oss ops tests if don't fit in L1 ([PR 67407](https://github.com/tenstorrent/tt-metal/pull/67407))
- Add MXFP8 env variables to pdl and gpt-oss quasar ops tests (also PDL, AIIPSW-143) ([PR 67471](https://github.com/tenstorrent/tt-metal/pull/67471))
- Gpt-oss demo runs end to end on the Quasar emulator ([PR 67781](https://github.com/tenstorrent/tt-metal/pull/67781))

#### Op fixes found in the GPT-OSS bring-up

- Softmax: Quasar uplift of the attention and general-H factories (#54630) ([PR 59572](https://github.com/tenstorrent/tt-metal/pull/59572))
- Have untilize\_with\_unpadding use Int16 on Quasar when UInt16 is used. ([PR 64567](https://github.com/tenstorrent/tt-metal/pull/64567))

#### Known at the v0.84.0 tag:

- The op tests are in `models/experimental/ops/quasar/tests/gpt_oss_ops/`. The cases marked `emulator` fit the 2-node Quasar emulator.
- Quasar has no block-float formats. Run the op tests with `TTNN_GRAPH_OPS_BF8_AS_BF16=1` (PR 59575), which runs the `bfloat8_b` cases as `bfloat16`.
- The model is in `models/experimental/ops/quasar/gpt_oss/`. The 2-layer gpt-oss-20b demo runs to the end on the Quasar emulator (PR 67781). The emulator models less DRAM than the model needs, so the demo checks only that no hang occurs.
- tt-metal CI runs the GPT-OSS and PDL op tests on the ttsim Quasar simulator (PR 67305).

### TTNN/Kernel Ops: Quasar PDL related Kernel Ops (AIIPSW-143)  (13)

TTNN kernel ops and tests for the Panoptic-DeepLab (PDL) model on Quasar. PRs 67305, 67319 and 67471 also change the PDL op tests; they are listed under AIIPSW-142.

#### Model and op tests

- Copy Panoptic-DeepLab and add its graph-capture op tests ([PR 62106](https://github.com/tenstorrent/tt-metal/pull/62106))
- Panoptic-DeepLab: Quasar bring-up of the model copy and its op tests ([PR 64005](https://github.com/tenstorrent/tt-metal/pull/64005))
- Restrict pickle usage in qsr pdl ([PR 66671](https://github.com/tenstorrent/tt-metal/pull/66671))
- Panoptic-DeepLab: run the model's ops as their Quasar copies ([PR 67279](https://github.com/tenstorrent/tt-metal/pull/67279))

#### Op fixes found in the PDL bring-up

- Quasar pool2d: dummy-pack the fast-tilize view before pushing it ([PR 64001](https://github.com/tenstorrent/tt-metal/pull/64001))
- Quasar pool: fix TILE output by packing full 32x32 untilized tiles ([PR 64332](https://github.com/tenstorrent/tt-metal/pull/64332))
- Quasar conv2d: replace DM self-loop DFBs, fp32 mcast unpack modes ([PR 66151](https://github.com/tenstorrent/tt-metal/pull/66151))
- Quasar matmul: fp32 partials reload through SrcA in Reuse and unified ([PR 67105](https://github.com/tenstorrent/tt-metal/pull/67105))
- Quasar conv2d: weights producer on block-sharded input-only cores ([PR 67268](https://github.com/tenstorrent/tt-metal/pull/67268))
- Quasar conv2d: zero the act block's tile padding for every dtype ([PR 67312](https://github.com/tenstorrent/tt-metal/pull/67312))
- Quasar matmul: reload fp32 partials through UnpackToDest ([PR 67814](https://github.com/tenstorrent/tt-metal/pull/67814))
- Quasar conv2d: run a 1x1 conv on a width-sharded input ([PR 67940](https://github.com/tenstorrent/tt-metal/pull/67940))
- PDL AnyGridOptimiser: keep input-channel slicing ([PR 67941](https://github.com/tenstorrent/tt-metal/pull/67941))

#### Known at the v0.84.0 tag:

- The op tests are in `models/experimental/ops/quasar/tests/panoptic_deeplab_ops/`. Run them on Quasar with `TTNN_GRAPH_OPS_BF8_AS_BF16=1`, as for GPT-OSS.
- The model copy is in `models/experimental/ops/quasar/panoptic_deeplab/`. Its ops run as their Quasar copies (PR 67279).

### TTNN/Kernel Ops: Port PDL Kernel Ops from Quasar to Trinity (AIIPSW-46)  (0)

Trinity uses the Quasar PDL kernel ops from `ttnn/cpp/ttnn/operations/experimental/quasar/` (AIIPSW-143) with the Trinity IP variant. No tt-metal PR in this window was made only for this port.

#### Known at the v0.84.0 tag:

- Trinity has 3 MiB of L1, against 4 MiB on Quasar. tt-metal uses the real L1 size of each IP variant (PR 64015, section 2).
- The PDL op tests pass on the Trinity emulator with `TTNN_GRAPH_OPS_BF8_AS_BF16=1`, in a run on the release commit: 50 passed, the same 50 cases as on Quasar.

### LLK: Trinity OFT LLK API INT8 (AIIPSW-41)  (9)

INT8 and 8-bit integer support in the Quasar LLK and compute API. Trinity uses the same LLK (`tt_llk_quasar`) with the four-row math configuration.

- Quasar port of the single-tile int8 matmul test, at LoFi and HiFi4 ([PR 60438](https://github.com/tenstorrent/tt-metal/pull/60438))
- Enable typecast testing, properly map uint8 ([PR 63781](https://github.com/tenstorrent/tt-metal/pull/63781))
- Wire Quasar quant/requant/dequant through Compute API ([PR 65824](https://github.com/tenstorrent/tt-metal/pull/65824))
- Cover Int8 output in Quasar pack\_untilize tests ([PR 65911](https://github.com/tenstorrent/tt-metal/pull/65911))
- Add mul\_int32\_sm\_shift23 to the Quasar SFPU ([PR 65912](https://github.com/tenstorrent/tt-metal/pull/65912))
- Enable Quasar int8 matmul test ([PR 66454](https://github.com/tenstorrent/tt-metal/pull/66454))
- Add scalar add/sub/div/rsub and int32 add/sub to the Quasar SFPU ([PR 66925](https://github.com/tenstorrent/tt-metal/pull/66925))
- Pack Int8/UInt8 out of a 32-bit Dest on Quasar ([PR 67232](https://github.com/tenstorrent/tt-metal/pull/67232))
- Store 8-bit typecast results as Int32 in a 32-bit Dest on Quasar ([PR 67603](https://github.com/tenstorrent/tt-metal/pull/67603))

#### Known at the v0.84.0 tag:

- The INT8 matmul (LoFi and HiFi4), INT8 and UInt8 pack-untilize and MxInt8 typecast tests of `unit_tests_llk` pass on the Trinity emulator in the release run.
- The OFT op tests (`models/experimental/ops/quasar/tests/oft_ops/`) use no INT8 data.

### LLK: Quasar SSR related LLK features (AIIPSW-101)  (4)

Tiny tiles (tile shapes smaller than 32x32) in the Quasar LLK: unpack tilize, pack untilize, reduce and unpack-to-dest copy for every tile shape.

- Pack untilize refactor with strided path for all tiny tiles ([PR 63381](https://github.com/tenstorrent/tt-metal/pull/63381))
- Support all tile shapes in unpack tilize ([PR 63787](https://github.com/tenstorrent/tt-metal/pull/63787))
- Unpack-to-dest copy for tiny tiles ([PR 63992](https://github.com/tenstorrent/tt-metal/pull/63992))
- Support all tile shapes in reduce col tilize ([PR 64610](https://github.com/tenstorrent/tt-metal/pull/64610))

#### Known at the v0.84.0 tag:

- The seven tiny-tile tests of `unit_tests_llk` (pack untilize and unpack tilize with tiny tiles, also with Int8) pass on the Quasar, Horizon and Trinity emulators in the release run.

### Fabric: Enable tt-fabric for Horizon (AIIPSW-144)  (3)

Horizon presents as several virtual devices that talk over an on-chip NoC crossbar, with no ERISCs or Ethernet links. Fabric on Horizon keeps a routing table of flat addresses and sends each packet with a NoC write; the ATT translates the flat address.

- Add Fabric routing support for Horizon architecture ([PR 63282](https://github.com/tenstorrent/tt-metal/pull/63282))

#### Delivered in other repositories (released separately, referenced here)

- Give horizon\_x2's L1 windows 4 MB slots, so a tile's whole L1 sits behind one base — `tt-umd` ([PR 3766](https://github.com/tenstorrent/tt-umd/pull/3766))
- Give fabric atomic flat addresses on horizon\_x2 — `tt-umd` ([PR 3767](https://github.com/tenstorrent/tt-umd/pull/3767))

#### Known at the v0.84.0 tag:

- The fabric API test is `tests/tt_metal/tt_metal/test_horizon_x2_fabric_unicast_write.cpp`, with the `horizon_x2` mesh graph descriptor. It needs a `horizon_x2` emulator with both chips. It has no emulator result in this release.
- tt-metal v0.84.0 pins tt-umd commit `b991f70`, which includes the tt-umd PRs above.


## 2. Supporting Quasar, Trinity and Horizon work

Quasar, Trinity and Horizon changes in this release that are not tied to a
named Dec-15 feature. They are part of the same delivery and are listed so
every tt-2xx PR in the release can be accounted for.

### LLK (`tt_llk_quasar`, Quasar ckernels and compute API, LLK tests)  (72)

- Add Quasar matmul test sweeping direct indexing (EN\_DI) ([PR 59885](https://github.com/tenstorrent/tt-metal/pull/59885))
- Support num\_tiles \> 1 in Quasar unpack\_reduce ([PR 59889](https://github.com/tenstorrent/tt-metal/pull/59889))
- Reset packer counters and row mask in Quasar strided untilize init ([PR 59890](https://github.com/tenstorrent/tt-metal/pull/59890))
- Quasar LLK typecast tests hang fix. ([PR 60426](https://github.com/tenstorrent/tt-metal/pull/60426))
- Remove L1\_CONGESTION from EVERYWHERE ([PR 60571](https://github.com/tenstorrent/tt-metal/pull/60571))
- : pack block in one MOP launch, enable pack\_block\_contiguous ([PR 62123](https://github.com/tenstorrent/tt-metal/pull/62123))
- Size Quasar reuse\_dest D2A/D2B moves by tile shape ([PR 62267](https://github.com/tenstorrent/tt-metal/pull/62267))
- Rely on exalens to detect chip architect in LLK tests ([PR 62276](https://github.com/tenstorrent/tt-metal/pull/62276))
- Configure ALU data formats in every experimental math init ([PR 62521](https://github.com/tenstorrent/tt-metal/pull/62521))
- Use \_\_builtin\_rvtt\_replay for {TT,TTI}\_REPLAY ([PR 63271](https://github.com/tenstorrent/tt-metal/pull/63271))
- Quasar sfpu op types ([PR 63325](https://github.com/tenstorrent/tt-metal/pull/63325))
- Track the programmed ALU format state instead of which config set is active ([PR 63365](https://github.com/tenstorrent/tt-metal/pull/63365))
- Enable unary broadcast with accumulation to DEST on WH, BH and Quasar ([PR 63369](https://github.com/tenstorrent/tt-metal/pull/63369))
- Update TT/TTI macros anticipating mod/dst/src metadata ([PR 63845](https://github.com/tenstorrent/tt-metal/pull/63845))
- Extend Quasar tt-llk tests for Dest depth, matmul K, reduce and formats ([PR 63906](https://github.com/tenstorrent/tt-metal/pull/63906))
- Packer ReLU threshold follows DST\_ACCUM\_MODE ([PR 63989](https://github.com/tenstorrent/tt-metal/pull/63989))
- SFPU: Int32 two's-complement typecast, Int32 compares, fp32 binary compares and rsub ([PR 63995](https://github.com/tenstorrent/tt-metal/pull/63995))
- Swap Quasar SFPCAST Mod1 names and fix quant negative-zero golden ([PR 64425](https://github.com/tenstorrent/tt-metal/pull/64425))
- Llk tests: raise CSR\_TIMEOUT\_COUNT to the full range on Quasar TRISCs ([PR 64544](https://github.com/tenstorrent/tt-metal/pull/64544))
- Align Blackhole and Quasar matmul perf sweeps ([PR 64893](https://github.com/tenstorrent/tt-metal/pull/64893))
- QSR SFPU isinf/isnan/isfinite: bit-interval predicates, store-side increment ([PR 65363](https://github.com/tenstorrent/tt-metal/pull/65363))
- QSR SFPU i0: two rows per trip, Prgm coefficients ([PR 65364](https://github.com/tenstorrent/tt-metal/pull/65364))
- QSR SFPU heaviside: 7-slot sfpi row ([PR 65365](https://github.com/tenstorrent/tt-metal/pull/65365))
- Pipeline Quasar SFPU activation approximations with replay ([PR 65366](https://github.com/tenstorrent/tt-metal/pull/65366))
- QSR SFPU power\_iterative: walk exponent once per row pair ([PR 65367](https://github.com/tenstorrent/tt-metal/pull/65367))
- QSR SFPU comp ltz/gtz/gez/lez: sign tests as integer compares ([PR 65368](https://github.com/tenstorrent/tt-metal/pull/65368))
- QSR SFPU tiled\_prod: two-element sfpi MUL/LOAD/STORE replay body ([PR 65369](https://github.com/tenstorrent/tt-metal/pull/65369))
- QSR SFPU logsigmoid: sign-flipped polynomial, Prgm coefficients ([PR 65371](https://github.com/tenstorrent/tt-metal/pull/65371))
- QSR SFPU abs\_int32: replay the row body ([PR 65372](https://github.com/tenstorrent/tt-metal/pull/65372))
- QSR SFPU compare kernels: store default then predicated arm ([PR 65373](https://github.com/tenstorrent/tt-metal/pull/65373))
- QSR SFPU identity: unroll 8 enables replay buffer ([PR 65375](https://github.com/tenstorrent/tt-metal/pull/65375))
- QSR SFPU lerp/mac: two Dest rows per iteration ([PR 65376](https://github.com/tenstorrent/tt-metal/pull/65376))
- QSR SFPU bitwise: store-side dest increment, no TTINCRWC ([PR 65378](https://github.com/tenstorrent/tt-metal/pull/65378))
- QSR SFPU bf16 RNE: hoist rounding constants out of row loops ([PR 65379](https://github.com/tenstorrent/tt-metal/pull/65379))
- QSR SFPU hardmish: 0.5 in Prgm0, two-row lockstep ([PR 65380](https://github.com/tenstorrent/tt-metal/pull/65380))
- QSR SFPU hardshrink/threshold: two-row bodies, folded increment ([PR 65381](https://github.com/tenstorrent/tt-metal/pull/65381))
- QSR SFPU atan/asin/acos: 16-bit Dest uses the fp32 bodies ([PR 65382](https://github.com/tenstorrent/tt-metal/pull/65382))
- QSR SFPU fmod: compute on magnitudes, sign once ([PR 65383](https://github.com/tenstorrent/tt-metal/pull/65383))
- QSR SFPU softsign: two-row interleaved reciprocal ([PR 65384](https://github.com/tenstorrent/tt-metal/pull/65384))
- QSR SFPU tan: hoist polynomial constants out of row loop ([PR 65385](https://github.com/tenstorrent/tt-metal/pull/65385))
- QSR SFPU binary: ADD/SUB/MUL two Dest rows per iteration ([PR 65386](https://github.com/tenstorrent/tt-metal/pull/65386))
- QSR SFPU trunc/floor/ceil/frac: hoist the per-element constant load ([PR 65387](https://github.com/tenstorrent/tt-metal/pull/65387))
- Clarify UNPACR\_NOP constants ([PR 65490](https://github.com/tenstorrent/tt-metal/pull/65490))
- Add missing asserts called out by the LLK audit ([PR 65507](https://github.com/tenstorrent/tt-metal/pull/65507))
- Explicit perf-test axes, perf runs the functional test, tile\_dimensions on WH/BH ([PR 65617](https://github.com/tenstorrent/tt-metal/pull/65617))
- Cleanup: static\_cast from void\*, no C-style pointer casts in Quasar ([PR 65777](https://github.com/tenstorrent/tt-metal/pull/65777))
- One argname per axis and flat unbundled axes across WH/BH and Quasar; perf gate and skills follow ([PR 66084](https://github.com/tenstorrent/tt-metal/pull/66084))
- One fixed BFD id per TDMA engine, drop the rotating allocator ([PR 66110](https://github.com/tenstorrent/tt-metal/pull/66110))
- Unbundle Quasar and int4 dequant parameters (1/8) ([PR 66362](https://github.com/tenstorrent/tt-metal/pull/66362))
- One-sided perf columns (5/8) ([PR 66375](https://github.com/tenstorrent/tt-metal/pull/66375))
- Sweep policy alignment (6/8) ([PR 66379](https://github.com/tenstorrent/tt-metal/pull/66379))
- Document tile\_cnt and pack semantics (7/8) ([PR 66381](https://github.com/tenstorrent/tt-metal/pull/66381))
- Axis renames and tile dimensions (3/8) ([PR 66420](https://github.com/tenstorrent/tt-metal/pull/66420))
- Module and CSV schema changes (4/8) ([PR 66421](https://github.com/tenstorrent/tt-metal/pull/66421))
- Fix Quasar pack reconfig test fidelity ([PR 66427](https://github.com/tenstorrent/tt-metal/pull/66427))
- Enable Quasar dropout tests ([PR 66456](https://github.com/tenstorrent/tt-metal/pull/66456))
- Audit: Assert non-zero MOP loops, ban set-stride Src unpack, clean up log/exp ([PR 66458](https://github.com/tenstorrent/tt-metal/pull/66458))
- Add llk\_unpack\_tilize\_uninit for Quasar and wire up tilize\_uninit ([PR 66476](https://github.com/tenstorrent/tt-metal/pull/66476))
- Quasar LLK: read the tile-shape index from TRISC local memory, not the TILE\_SHAPE\_IDX GPR ([PR 66587](https://github.com/tenstorrent/tt-metal/pull/66587))
- Fix matmul test dest init and reset L1 accumulation ([PR 66872](https://github.com/tenstorrent/tt-metal/pull/66872))
- Gate pack-thread SFPU variants and drop dead reverseops.h ([PR 66968](https://github.com/tenstorrent/tt-metal/pull/66968))
- Core unary SFPU compute-API parity: log1p, gelu\_tanh/derivative, quick\_gelu, geglu\_tanh, moe gate, leaky\_relu, int32 negative/relu/clamp ([PR 66969](https://github.com/tenstorrent/tt-metal/pull/66969))
- Quasar dummy\_pack: zero packer counters before PACR\_STRIDE ([PR 66993](https://github.com/tenstorrent/tt-metal/pull/66993))
- Quasar gelu: fewer SFPU constant loads, 1.4-1.5x faster ([PR 67041](https://github.com/tenstorrent/tt-metal/pull/67041))
- Quasar log: fix -inf for tiny inputs, 1.1–1.24x faster SFPU kernel, add Log tests ([PR 67069](https://github.com/tenstorrent/tt-metal/pull/67069))
- Restore unconditional stallwait in unary broadcast math ([PR 67201](https://github.com/tenstorrent/tt-metal/pull/67201))
- Erf: resident coefficients and guard-free Newton ([PR 67376](https://github.com/tenstorrent/tt-metal/pull/67376))
- Mish: drop dead exp/recip guards, keep constants in registers ([PR 67379](https://github.com/tenstorrent/tt-metal/pull/67379))
- Skip partial-iteration binary/copy\_dest SFPU tests on Quasar ([PR 67663](https://github.com/tenstorrent/tt-metal/pull/67663))
- Close small C-infra leftovers ([PR 67667](https://github.com/tenstorrent/tt-metal/pull/67667))
- Unit\_tests\_llk: Wormhole NaN scalar golden, skip FillRows on Quasar ([PR 67711](https://github.com/tenstorrent/tt-metal/pull/67711))
- Use the Blackhole template order for Quasar calculate\_sfpu\_binary ([PR 67817](https://github.com/tenstorrent/tt-metal/pull/67817))

### Kernel Ops (TT-NN `experimental/quasar` ops: matmul, `binary_ng`, conv, pool, MX formats, data movement, and the Quasar model and op tests)  (50)

- Narrow Pack Patches ([PR 60677](https://github.com/tenstorrent/tt-metal/pull/60677))
- Quasar fp32 tilize (61930) ([PR 62109](https://github.com/tenstorrent/tt-metal/pull/62109))
- Quasar Pool Zero Len (61936) ([PR 62113](https://github.com/tenstorrent/tt-metal/pull/62113))
- Quasar MX formats in matmul, reduce and the normalization ops (#62742) ([PR 62751](https://github.com/tenstorrent/tt-metal/pull/62751))
- Padded\_slice: fix Quasar misaligned start on Blackhole, test the pad-row path ([PR 63321](https://github.com/tenstorrent/tt-metal/pull/63321))
- Uplift to Quasar: untilize\_with\_unpadding ([PR 63401](https://github.com/tenstorrent/tt-metal/pull/63401))
- Honor output\_tensor\_end for rank \> 4 inputs in Quasar untilize\_with\_unpadding ([PR 63443](https://github.com/tenstorrent/tt-metal/pull/63443))
- Uplift to Quasar: topk ([PR 63516](https://github.com/tenstorrent/tt-metal/pull/63516))
- Fix transpose RM WH L1 budget: sharded RM factory CBs and L1 output footprint ([PR 63704](https://github.com/tenstorrent/tt-metal/pull/63704))
- Quasar Unified Matmul Fixes (62102) ([PR 63853](https://github.com/tenstorrent/tt-metal/pull/63853))
- Update quasar softmax test ([PR 63963](https://github.com/tenstorrent/tt-metal/pull/63963))
- Binary\_ng: every broadcast type, tensor-scalar, run native, with one batch rule ([PR 64018](https://github.com/tenstorrent/tt-metal/pull/64018))
- Qwen3-VL: fix freed vision outputs on single chip, add P150 ([PR 64281](https://github.com/tenstorrent/tt-metal/pull/64281))
- Quasar Unified Matmul Prefetching ([PR 64309](https://github.com/tenstorrent/tt-metal/pull/64309))
- Padded\_slice: test Quasar pad-row output, not its old rejection ([PR 64312](https://github.com/tenstorrent/tt-metal/pull/64312))
- Qwen3-VL Quasar demo: keep the model's deepstack taps by default ([PR 64363](https://github.com/tenstorrent/tt-metal/pull/64363))
- Fix matmul config selection, bias routing, output shape and guards (#57362 items 6, 7, 9, 10, 12, 13) ([PR 64423](https://github.com/tenstorrent/tt-metal/pull/64423))
- Uplift to Quasar: sparse\_matmul ([PR 64497](https://github.com/tenstorrent/tt-metal/pull/64497))
- Layer\_norm: drop Quasar xfail on wide-row test (#60931 fixed) ([PR 64662](https://github.com/tenstorrent/tt-metal/pull/64662))
- Enable DRAM-prefetcher on Quasar ([PR 65440](https://github.com/tenstorrent/tt-metal/pull/65440))
- Manual\_seed: read only the ids that exist; Quasar tilize: tile-aligned height shards ([PR 65754](https://github.com/tenstorrent/tt-metal/pull/65754))
- Key RM staging slot count in quasar reshape\_view program hash ([PR 66016](https://github.com/tenstorrent/tt-metal/pull/66016))
- MPWI Support For Quasar (#66111) ([PR 66118](https://github.com/tenstorrent/tt-metal/pull/66118))
- Update oft and vad variant qsr ops tests ([PR 66125](https://github.com/tenstorrent/tt-metal/pull/66125))
- Do not use uint32 for quasar in where\_tss ([PR 66127](https://github.com/tenstorrent/tt-metal/pull/66127))
- For qsr binary\_ng fix up atan2 includes ([PR 66128](https://github.com/tenstorrent/tt-metal/pull/66128))
- Fix Quasar accumulation buffer synchronization ([PR 66131](https://github.com/tenstorrent/tt-metal/pull/66131))
- Copy Conv, Pool, KDA And DeepSeek Prefill Ops To Experimental Quasar ([PR 66137](https://github.com/tenstorrent/tt-metal/pull/66137))
- Quasar.slice: fix wrong values and L1 overwrites for ND-sharded row-major inputs ([PR 66161](https://github.com/tenstorrent/tt-metal/pull/66161))
- Quasar sparse\_matmul opts in0/in1 DFBs out of implicit sync ([PR 66243](https://github.com/tenstorrent/tt-metal/pull/66243))
- Quasar binary\_ng: run MX data formats on the native factory ([PR 66369](https://github.com/tenstorrent/tt-metal/pull/66369))
- Add explicit dest borrowing ([PR 66457](https://github.com/tenstorrent/tt-metal/pull/66457))
- Move some ops to experimental quasar versions in oft and vad variant tests ([PR 66462](https://github.com/tenstorrent/tt-metal/pull/66462))
- Quasar binary\_ng: pack integer UINT16 scalars without a float round trip ([PR 66570](https://github.com/tenstorrent/tt-metal/pull/66570))
- Sanitize user input in qualify\_quasar\_binary.py ([PR 66665](https://github.com/tenstorrent/tt-metal/pull/66665))
- Remove weak PRNG use from Quasar Llama sampling ([PR 66681](https://github.com/tenstorrent/tt-metal/pull/66681))
- Require nltk\>=3.10.4 in Qwen VL demo requirements ([PR 66684](https://github.com/tenstorrent/tt-metal/pull/66684))
- Sanitize external input in a python test and remove another python file that still has cycode warnings ([PR 66910](https://github.com/tenstorrent/tt-metal/pull/66910))
- Adjust matmul write barrier usage ([PR 66915](https://github.com/tenstorrent/tt-metal/pull/66915))
- Fix Cache Issues in Quasar Op Copies ([PR 67132](https://github.com/tenstorrent/tt-metal/pull/67132))
- Quasar Deepseek Prefill Metal 2.0 Ports ([PR 67294](https://github.com/tenstorrent/tt-metal/pull/67294))
- Add mx format support to experimental quasar ops ([PR 67474](https://github.com/tenstorrent/tt-metal/pull/67474))
- Add mx format support to some regular ops ([PR 67475](https://github.com/tenstorrent/tt-metal/pull/67475))
- Skip bfloat8\_b/bfloat4\_b cases on Quasar tests ([PR 67549](https://github.com/tenstorrent/tt-metal/pull/67549))
- Fix Quasar Wrong Answers In Cumsum, Intimg And Max Pool With Indices ([PR 67631](https://github.com/tenstorrent/tt-metal/pull/67631))
- Port Quasar Grid Sample And Rotate Copies To Metal 2.0 ([PR 67632](https://github.com/tenstorrent/tt-metal/pull/67632))
- Fix incorrect max pool values ([PR 67723](https://github.com/tenstorrent/tt-metal/pull/67723))
- Quasar Conv Copy OFT Bug Fixes, Add BF8 Alternatives ([PR 67797](https://github.com/tenstorrent/tt-metal/pull/67797))
- Get Quasar Grid Sample And Rotate Working On Quasar ([PR 67869](https://github.com/tenstorrent/tt-metal/pull/67869))
- Concat: Run The Sharded Tiled Width Concat On Quasar ([PR 67976](https://github.com/tenstorrent/tt-metal/pull/67976))

### Runtime: fast dispatch, data movement, DFB, NoC/ATT, firmware, HAL  (22)

- Prevent stale DFB state across device reopen ([PR 60480](https://github.com/tenstorrent/tt-metal/pull/60480))
- Runtime \[Feature\]: GlobalSemaphore for Wormhole,Blackhole and Quasar(host + device) ([PR 60497](https://github.com/tenstorrent/tt-metal/pull/60497))
- Quasar: BLOCKED access pattern on PrefetcherPipe relay DataflowBuffers ([PR 61966](https://github.com/tenstorrent/tt-metal/pull/61966))
- Quasar DFB: finish DFBs in firmware at kernel exit ([PR 62204](https://github.com/tenstorrent/tt-metal/pull/62204))
- Update implicit sync descriptors to be 16bit ([PR 63905](https://github.com/tenstorrent/tt-metal/pull/63905))
- Quasar: enable TRSC3 to consume and produce with DFBs ([PR 64029](https://github.com/tenstorrent/tt-metal/pull/64029))
- Ignore inactive config\_1xx NoC on Quasar \[tt-robot\] ([PR 64042](https://github.com/tenstorrent/tt-metal/pull/64042))
- Reset untracked overlay cmd buf registers between programs ([PR 64276](https://github.com/tenstorrent/tt-metal/pull/64276))
- Quasar TRISC: turn the L1 read cache off by default (#61944) ([PR 64588](https://github.com/tenstorrent/tt-metal/pull/64588))
- Genfiles: emit KERNEL\_BOUND\_DFB\_MASK only for Quasar ([PR 64606](https://github.com/tenstorrent/tt-metal/pull/64606))
- Quasar: fence after noc\_semaphore\_set so a following multicast sends the new value ([PR 64642](https://github.com/tenstorrent/tt-metal/pull/64642))
- - Add getter for noc addr local bits ([PR 65274](https://github.com/tenstorrent/tt-metal/pull/65274))
- Run the Tensor prefetcher on Quasar dispatch engines ([PR 65547](https://github.com/tenstorrent/tt-metal/pull/65547))
- Op signals, CQ fences, traces and CommandLists for the dispatch-engine Tensor prefetcher ([PR 65707](https://github.com/tenstorrent/tt-metal/pull/65707))
- Quasar TRISC: invalidate the L1 read cache when polling a word another core writes ([PR 66087](https://github.com/tenstorrent/tt-metal/pull/66087))
- Stride a caller-supplied page size by the aligned size in the sharded TensorAccessor ([PR 66298](https://github.com/tenstorrent/tt-metal/pull/66298))
- Take NOC packet size into account when setting up DFB thresholds ([PR 66842](https://github.com/tenstorrent/tt-metal/pull/66842))
- Port `unit_tests_dispatch` to the Metal 2.0 host API and run it on Quasar ([PR 66962](https://github.com/tenstorrent/tt-metal/pull/66962))
- Make NoC unit tests run or skip correctly on Quasar ([PR 66963](https://github.com/tenstorrent/tt-metal/pull/66963))
- Use new mcpu option values ([PR 67066](https://github.com/tenstorrent/tt-metal/pull/67066))
- Dispatch Quasar machine-external interrupts by PLIC source ([PR 67167](https://github.com/tenstorrent/tt-metal/pull/67167))
- Port unit\_tests\_context to Metal 2.0 so it runs on Quasar ([PR 67308](https://github.com/tenstorrent/tt-metal/pull/67308))

### Debug tools and profiler (watcher, NoC sanitize, perf counters, device print)  (9)

- Quasar TRISC: retry a skipped mret in the HW error handler ([PR 63403](https://github.com/tenstorrent/tt-metal/pull/63403))
- Quasar watcher: MPSC ring buffer on dispatch engines ([PR 64330](https://github.com/tenstorrent/tt-metal/pull/64330))
- Perf counters: Quasar counts through the host configure path only ([PR 64516](https://github.com/tenstorrent/tt-metal/pull/64516))
- Perf counters: cap Quasar readout select poll at one attempt ([PR 64835](https://github.com/tenstorrent/tt-metal/pull/64835))
- Quasar watcher: skip sync-reg dump on dispatch engines ([PR 64838](https://github.com/tenstorrent/tt-metal/pull/64838))
- Make the Quasar uncached-alias mailbox sanitize test use the alias ([PR 64839](https://github.com/tenstorrent/tt-metal/pull/64839))
- Make the Quasar semaphore hardware-fault assert test repeatable ([PR 66164](https://github.com/tenstorrent/tt-metal/pull/66164))
- Quasar dprint\_tensix\_dest\_reg: no unpack/math rendezvous under unpack-to-dest ([PR 67115](https://github.com/tenstorrent/tt-metal/pull/67115))
- Port NoC debugging tests to the Metal 2.0 API and skip them on Quasar ([PR 67320](https://github.com/tenstorrent/tt-metal/pull/67320))

### IP variants: Trinity, Horizon and Saturn  (4)

- Use each Quasar variant's real L1 size ([PR 64015](https://github.com/tenstorrent/tt-metal/pull/64015))
- Add Saturn header files ([PR 65443](https://github.com/tenstorrent/tt-metal/pull/65443))
- Test\_fold\_c8: upload the fold input to DRAM so the no-strip test fits the smaller Trinity and Horizon L1 ([PR 66139](https://github.com/tenstorrent/tt-metal/pull/66139))
- Quasar: read Saturn's L1 size from its register headers ([PR 66949](https://github.com/tenstorrent/tt-metal/pull/66949))

### Emulation, simulation and CI (tt-emule, ttsim, craq-sim, emulators)  (19)

- Add the Quasar sim ttnn groups to the Merge Gate ([PR 62228](https://github.com/tenstorrent/tt-metal/pull/62228))
- Take ttsim arch from UMD instead of a soc\_descriptor.yaml ([PR 62711](https://github.com/tenstorrent/tt-metal/pull/62711))
- Ttnn: guide and Quasar CI for generic\_op on a ProgramSpec ([PR 63252](https://github.com/tenstorrent/tt-metal/pull/63252))
- Bump the tt-transformers ref to b0d3e98617 (Quasar device names, Qwen3-32B trace region) ([PR 63336](https://github.com/tenstorrent/tt-metal/pull/63336))
- Quasar sim: drop eight stale ttnn sanity skips ([PR 63890](https://github.com/tenstorrent/tt-metal/pull/63890))
- Quasar sim: drop the int4 dequant loops skip fixed in ttsim v1.15.1 ([PR 63896](https://github.com/tenstorrent/tt-metal/pull/63896))
- Release the emulator when a gtest is interrupted or the dispatch context is dead ([PR 64002](https://github.com/tenstorrent/tt-metal/pull/64002))
- Bump ttsim version to v1.16.0 ([PR 64373](https://github.com/tenstorrent/tt-metal/pull/64373))
- Quasar data-movement gtests: drop TT\_METAL\_SIMULATOR skip checks ([PR 64418](https://github.com/tenstorrent/tt-metal/pull/64418))
- Raise Quasar llk test parallelization from 32 to 40 tests in parallel ([PR 64470](https://github.com/tenstorrent/tt-metal/pull/64470))
- Llk tests: list the ttsim gaps the harness works around in TTSIM.md ([PR 64510](https://github.com/tenstorrent/tt-metal/pull/64510))
- Qwen3-VL Quasar: run the full model on craq-sim qsr3a2 ([PR 64514](https://github.com/tenstorrent/tt-metal/pull/64514))
- Ttsim skip list: the real cause for conv3d ([PR 64589](https://github.com/tenstorrent/tt-metal/pull/64589))
- Ttsim skip list: run the timeout-skipped files that fit their groups now ([PR 64728](https://github.com/tenstorrent/tt-metal/pull/64728))
- Emule marshaller: copy kernel array arguments and per-node tensor bindings ([PR 64818](https://github.com/tenstorrent/tt-metal/pull/64818))
- Fix the current DFB tests that fail on the Quasar emulator ([PR 65431](https://github.com/tenstorrent/tt-metal/pull/65431))
- Bump ttsim version to v1.17.0 ([PR 66947](https://github.com/tenstorrent/tt-metal/pull/66947))
- Add sim\_quasar\_xl\_prio and re-enable Quasar ttsim tests in the merge queue ([PR 67523](https://github.com/tenstorrent/tt-metal/pull/67523))
- Add the PR Gate LLK Quasar ttsim groups to the Shadow PR Gate ([PR 67844](https://github.com/tenstorrent/tt-metal/pull/67844))

## 3. Known issues

Open issues in this release. The milestones document ([02-ai-ip-0.84.0-milestones-and-tests.md](02-ai-ip-0.84.0-milestones-and-tests.md#known-issues)) gives the impact and the requirements that each issue affects.

| Issue | Program | Ticket | Status |
| --- | --- | --- | --- |
| The YOLO op suite does not complete with fast dispatch on the Trinity emulator: its first conv2d case stops. With slow dispatch the whole suite passes. | Trinity | RELEASE-121 | Passes with slow dispatch |
| The Qwen3-VL op suite can hang with fast dispatch on the first op after a device open. With slow dispatch it passes. | Horizon, Trinity | RELEASE-152 | Fix in review (after v0.84.0) |
| The LLK transpose-dest tests (`QuasarTransposeWH` Float32 and Int32) do not compile for the Trinity four-row math: a replay length is out of range. | Trinity | RELEASE-153 | Under investigation |
| DM firmware: a NoC transaction ID left by an earlier kernel can make later plain NoC reads end early. The fix (PR 64276) is in v0.84.0 and the test passes on Quasar; on Trinity the test cannot be built yet (RELEASE-153). | Trinity | RELEASE-111 | Fixed in v0.84.0, Trinity not confirmed |
| `test_quasar_adaptive_pool2d` gives wrong data for the 14x14 to 7x7 average and max pools. | Quasar | AIIPSW-146 | Open |
| Two `QuasarDFBPlacementHardwareTest` remapper start-up tests read `{0, 0}` where `{2048, 2}` is expected. | Quasar | AIIPSW-154 | Open |

## 4. Related repositories

Versions that tt-metal v0.84.0 pins or uses.

- **tt-umd** (submodule `tt_metal/third_party/umd`): commit `b991f70` (2026-12-01). This is v0.9.17 plus 113 commits, before v0.9.18. It includes the tt-umd PRs listed in section 1. The v0.82.0 pin was `7b508db`.
- **tt-exalens**: 0.4.1 in `tools/triage/requirements.txt`, 0.4.3 in `tt_metal/tt-llk/tests/requirements.txt`.
- **tt-npe**: not pinned. It is released separately.
- **ttsim**: v1.17.0 (`tt_metal/ttsim-version`).
- **sfpi**: 8.4.0 (`tt_metal/sfpi-version`).
