# AutoDebug: `variable_matmul` releases granular output rows before NoC source reads are drained

## Headline finding

**Audit finding #6 is correct, is reachable, and current `main` is not fixed.**

At local `origin/main` commit `c3bc5740042c7d0101408dc88c82ebacdb45ff65`
(2026-09-08), `write_block_sync_granular()` issues asynchronous writes whose
sources are rows of `cb_out`, pops each row, and performs its only
`noc.async_writes_flushed()` after every row has already been popped
(`matmul_dataflow_common.hpp:280-303`). `pop_front` immediately returns those
pages to the compute producer, while the NoC API provides no implicit source-read
completion in `async_write`. Compute can therefore repack a released CB slot before
the old write has departed L1, creating a write-after-read race and potentially
copying a later output block into an earlier DRAM destination.

The exact sibling bug was fixed for `minimal_matmul` by commit `c64e86282a9`:
that commit moved `async_writes_flushed()` inside the row loop, immediately before
each `pop_front`. The fixed commit is an ancestor of current `main`, and current
`minimal_matmul` retains the correct order
(`ttnn/.../minimal_matmul/.../matmul_dataflow_common.hpp:361-380`), but the
corresponding `tt-train` helper still has its original unsafe order. There is no
later implicit fence that repairs the released source lifetime.

The smallest fix is to move the existing flush immediately before the row pop:

```cpp
        noc.async_writes_flushed();
        cb_out.pop_front(N_block_tiles);
```

and remove the trailing flush after the loop. A full write barrier is unnecessary:
the source row is reusable once the write has departed L1, even though destination
acknowledgment may still be outstanding.

No production source was edited during this investigation. Actual corruption is
timing-dependent and was not run on silicon here; the missing ordering guarantee and
a feasible overwrite schedule follow directly from the checked-in queue contracts.

## Direct observations

### Current order contradicts the fixed sibling

The current `variable_matmul` helper does, for each output row:

```text
wait_front(N_block_tiles)
get_read_ptr()
async_write(row tile 0 ... row tile N-1)
pop_front(N_block_tiles)
...
async_writes_flushed()       // only after all rows were popped
```

The relevant statements are at
`tt-train/sources/ttml/metal/ops/variable_matmul/device/kernels/dataflow/matmul_dataflow_common.hpp:280-303`.
Both data-movement implementations call this helper on their direct-write path:
`dm_in0_sender.cpp:299-311` and `dm_in1_sender_out.cpp:269-281`. Their final
`async_write_barrier()` calls (`dm_in0_sender.cpp:315` and
`dm_in1_sender_out.cpp:285`) execute only after all output blocks have been
consumed and released, so they cannot protect an earlier CB-slot reuse.

Commit `c64e86282a9` changed the same sequence in `minimal_matmul` from
`write -> pop` with one trailing flush to `write -> flush -> pop` on every row.
Current `minimal_matmul` still performs the flush before the pop at
`ttnn/cpp/ttnn/operations/experimental/minimal_matmul/device/kernels/matmul_dataflow_common.hpp:376-380`.
The `variable_matmul` helper was introduced by commit `6cc9292f033` on 2026-06-24;
`git blame` shows that its `pop -> trailing flush` order is unchanged. The sibling
fix landed later, on 2026-07-21, but did not update the tt-train copy.

### The CB/NoC contract requires the opposite order

The kernel API documents `get_read_ptr()` as valid only between `wait_front` and
`pop_front` (`tt_metal/hw/inc/api/dataflow/dataflow_api.h:329-347`). It documents
`cb_pop_front()` as freeing the pages for the producer and implements that by
incrementing acknowledged-page credits and advancing the read pointer immediately
(`dataflow_api.h:225-273`). `CircularBuffer::pop_front()` is only a wrapper around
that operation (`tt_metal/hw/inc/api/dataflow/circular_buffer.h:63-68`).

`Noc::async_write()` passes the local L1 source address to `noc_async_write`
without waiting (`tt_metal/hw/inc/api/dataflow/noc.h:324-395`). In contrast,
`Noc::async_writes_flushed()` is explicitly the blocking operation that waits for
outstanding writes to depart, though not necessarily to receive destination
acknowledgment (`noc.h:677-703`; `dataflow_api.h:1797-1822`). On Blackhole its
underlying sent predicate compares hardware requests-sent against requests-issued
(`tt_metal/hw/inc/internal/tt-1xx/blackhole/noc_nonblocking_api.h:634-643`). That
departure boundary is the minimum point at which the old L1 source can safely be
overwritten.

### The deferred path is already safe

This finding is specifically about `write_block_sync_granular`, not every output
write. Non-final blocks on non-injector writer cores use
`do_deferred_block_write()` (`dm_in0_sender.cpp:205-218` and
`dm_in1_sender_out.cpp:180-193`). That helper waits for the whole output block,
calls `write_block_sync()`, and only then pops the block
(`matmul_dataflow_common.hpp:324-350`). `write_block_sync()` flushes before it
returns (`:236-260`), so the subsequent block pop is ordered correctly.

The direct granular helper is selected for every block on injector writer cores
because `defer_write` is ANDed with `!is_injector_core`; non-injector writers use
it for the final block (`dm_in0_sender.cpp:287-310` and
`dm_in1_sender_out.cpp:257-280`). A final direct write with no subsequent producer
reuse is not itself a corruption mechanism, but injector cores can execute the
unsafe order repeatedly while more blocks remain.

## Concrete reachability and queue ledger

The program factory always assigns output writing to one data-movement role:
in0 when `logical_M_tiles <= N_tiles`, otherwise in1
(`variable_matmul_program_factory.cpp:133-156,292-294`). It compiles both sender
and receiver variants with that output-writer flag (`:296-432`). Compute produces
`cb_out` a row at a time (`kernels/compute/compute.cpp:17-36`) and the factory
allocates exactly two complete output blocks in that CB
(`variable_matmul_program_factory.cpp:168-176,205-217`).

A legal Blackhole case that reaches actual slot reuse is:

| Parameter | Value |
| --- | --- |
| Entry point | `variable_matmul_k_sliced` |
| Stored input / weight | `[64, 32]` / `[32, 2048]` BF16 TILE |
| Offsets | `{0, 32}`, start index 0 |
| Transposes | `transpose_a=false`, `transpose_b=false` |
| Block config | `M=1, K=1, N=8`, subblock `1 x 2` |
| Grid | `2 x 2` |

Lowering gives `M_tiles=2`, `K_tiles=1`, `N_tiles=64`, so
`transpose_core_grid=false`. The per-core work is one M block by four N blocks.
Each output block and each granular row is eight tiles; `cb_out` holds sixteen
tiles, exactly two blocks. The in0 sender cores `(0,0)` and `(0,1)` are both
injectors and output writers. They own N tiles `[0,32)` and therefore call the
granular writer directly for all four output blocks. The x=1 output writers are
non-injectors, so their first three blocks take the already-safe deferred path.
These assignments follow from `variable_matmul_program_factory.cpp:137-176,
192-195,293-314,477-515,576-580`.

For either vulnerable x=0 core, let S0 and S1 be the two eight-tile output-CB
slots and let O0, O1, O2 be successive N-block outputs:

| Step | `cb_out` state | Relevant synchronization |
| --- | --- | --- |
| Compute publishes O0 | S0=O0, S1=free | writer waits successfully |
| Compute publishes O1 | S0=O0, S1=O1 | CB is now full |
| Compute finishes O2 | S0=O0, S1=O1; O2 in intermediate CB | full-block `reserve_back(8)` waits |
| Writer handles O0 | O0 writes are enqueued from S0, then S0 is popped | no flush has occurred |
| Credits wake compute | S0 is free and compute's reserve succeeds | no dependency on NoC writes |
| Compute publishes O2 | S0 is repacked with O2 | may race old O0 source reads |
| Writer finally flushes | waits for enqueued O0 writes to depart | too late to forbid the repack |

This schedule is not blocked by the output writer also being the in0 data mover.
With one K block, the compute kernel retains in0 when advancing across N blocks
(`compute.cpp:345-357`), and the in0 dataflow kernel skips the reused first K
iteration (`dm_in0_sender.cpp:221-225,279-281`). The separate in1 data mover can
continue supplying weights. Compute reserves a full output block only after the
block is ready in the intermediate CB (`compute.cpp:363-369`), so O2 can be
waiting precisely for the credits released by the unsafe pop.

This proves reachability of the source-lifetime race. It does not prove which side
wins on a particular Blackhole execution; that requires silicon timing.

## Why the current tests do not discriminate this bug

`tt-train/tests/ops/variable_matmul_test.cpp` is Blackhole-only
(`:102-114`) and its parity tests compare against fixed `minimal_matmul`, which is
the right kind of oracle. However, its common config is block `2 x 4 x 4` on a
`10 x 10` grid (`:91-98`), and its shapes do not force reuse of a popped output
slot:

| Existing coverage | Maximum output blocks per core | Why it misses finding #6 |
| --- | ---: | --- |
| K-slice parity/cache, M=128 or 176 (`:123-180,430-475`) | 1 | every core fits in the first CB block |
| Row-offset parity/cache, M parent=320, N=64 (`:208-368,477-531`) | 1 at runtime | actual expert M is spread over ten cores |
| Empty expert, block `4 x 8 x 8` (`:370-418`) | 2 | the two-block CB never wraps; K=0 also changes the producer schedule |

Thus the current suite reaches the helper but does not create a third output block
that can reuse the first physical slot. Passing those tests cannot validate the
missing ordering.

## Minimum fix

In `write_block_sync_granular()`, move the existing flush from after the loop to
immediately before the row pop inside the loop, matching current
`minimal_matmul`:

```diff
         }
+        // The NoC must finish reading this L1 row before the CB releases it.
+        noc.async_writes_flushed();
         cb_out.pop_front(N_block_tiles);
     }
-    noc.async_writes_flushed();
```

No host-side change, full write barrier, CB resize, or change to the already-safe
deferred writer is needed. Moving the flush repairs the earliest violated contract
at the same intervention boundary proven by `c64e86282a9`.

## Discriminating Blackhole device regression

Add a Blackhole-only test beside the existing minimal-parity tests in
`tt-train/tests/ops/variable_matmul_test.cpp` using the concrete case above.
`M_block_size=1` is intentional: one granular row is one full output block, so when
the third block reuses S0 there is no extra row-distance that can obscure which
slot is being reused. Four N blocks per vulnerable core provide two wrap/reuse
opportunities per invocation.

Recommended test behavior:

1. Create BF16 TILE input `[64,32]`, weight `[32,2048]`, and UINT32 row-major
   offsets `{0,32}` on a Blackhole device.
2. Use config `{M_block=1, K_block=1, N_block=8, subblock_h=1,
   subblock_w=2, grid={2,2}}` and no transpose.
3. Compute one reference with `minimal_matmul_hifi4(input, weight, config)`.
   That sibling has the corrected per-row ordering and the existing tests already
   establish bit-exact parity as the intended contract.
4. Enable the program cache and run `variable_matmul_k_sliced` repeatedly (start
   with 20 iterations), reading back each result and requiring
   `max_abs_error(result, ref) == 0.0F`. The blocking readback is the completion
   boundary for each comparison.
5. Prefer structured operands: input all ones; for each 256-column N block, make
   every weight value a distinct small exactly representable integer. The expected
   output is then a distinct constant (`32 * block_value`) in each block. Repacking
   O2 into O0's slot produces a large, localized substitution rather than a
   tolerance-sized numerical discrepancy. In this orientation the direct injector
   writers own columns `[0,1024)`, so a pre-fix mismatch is expected there; columns
   `[1024,2048)` are a useful same-run contrast through the deferred writer.

This is more discriminating than merely adding another ordinary parity shape: it
forces four blocks onto a two-block CB, selects the direct injector writer, removes
K-loop input stalls through one-block reuse, and uses exact sibling parity rather
than PCC to distinguish corruption from normal BF16 error.

The race is timing-masked, so no uninstrumented functional test is guaranteed to
fail on every pre-fix run. Before landing the test, validate it on Blackhole against
both old and fixed kernels and tune the repetition count if needed. For a decisive
one-off A/B proof, follow the method documented by `c64e86282a9`: in a temporary,
non-shipping build, overwrite the just-written CB source row between its async
writes and pop. The buggy order should copy poison to DRAM, while the fixed order
must not; use identical perturbation in both builds. The committed regression
should remain the uninstrumented exact-parity guard.

## Claim review and remaining uncertainty

The headline claim is limited to the concrete contract violation and reachable
queue schedule. It does **not** claim that every variable-matmul call corrupts, that
the deferred writer is broken, or that an unmodified Blackhole will fail
deterministically. Those stronger claims are not supported by static inspection.

No Tenstorrent device test, performance measurement, or build was run. Hardware
execution is the remaining check for manifestation frequency and regression-test
stability. Because this investigation changed only this Markdown report, the
C++/CMake build required for a production fix was not applicable here.
