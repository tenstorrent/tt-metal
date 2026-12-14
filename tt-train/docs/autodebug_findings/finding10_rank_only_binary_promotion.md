# AutoDebug: rank-only binary promotion is misread as a reduce-all broadcast

## Headline finding

Audit finding #10 is valid and remains unfixed on freshly fetched `origin/main`
at `3499c7cdcb48a31cdf7ecfc51a9cc75b895bbe3f` (2026-09-08). The focused
source and test files are unchanged between the checked-out branch and that
revision.

`binary_ops::was_broadcasted` treats every rank mismatch as a broadcast, but
`unbroadcast_grad` only collects dimensions whose right-aligned extents differ.
Those decisions disagree when the lower-rank shape differs only by omitted
leading singleton axes. For example:

```
input       [32, 32]
other       [1, 1, 32, 32]
output/grad [1, 1, 32, 32]
aligned     [1, 1, 32, 32]
sum dims    []
```

This is a supported and reachable TTNN binary shape. `was_broadcasted` returns
true solely because the ranks differ, then `unbroadcast_grad` passes the empty
dimension vector to `ttnn::moreh_sum`. An explicit empty vector is implemented
and explicitly tested as **all dimensions**, so the gradient becomes
`[1,1,1,1]`. The final reshape cannot restore the discarded elementwise
information. A rank-1 target
such as `[4]` fails loudly on the different-volume reshape; a tile-compatible
target such as `[32,32]` can take TTNN's legacy permissive view path and expose
the reduction tile as a `[32,32]` gradient. Either result violates the autograd
contract.

The earliest invalid state is the call to `moreh_sum` with an empty vector in
`unbroadcast_grad`, not `moreh_sum` itself. The smallest robust fix is to skip
the reduction when `broadcast_dims.empty()` and reshape the **unreduced**
gradient to the input's rank. The input and gradient have equal logical volume
in precisely this rank-only case. The existing reduction and reshape should be
retained for genuine broadcast dimensions.

## Direct observations

### The shape is accepted and reaches the helper

- `ttnn` binary validation right-aligns different-rank shapes, supplies `1` for
  missing leading axes, and accepts equal extents or an extent of one
  (`ttnn/cpp/ttnn/operations/eltwise/binary_ng/device/binary_ng_device_operation.cpp:427-443`).
- Binary output shape construction uses the larger rank and the same
  right-alignment rules
  (`ttnn/cpp/ttnn/operations/eltwise/binary_ng/device/binary_ng_utils.cpp:875-896`),
  and the device operation uses that shape for the output spec
  (`binary_ng_device_operation.cpp:468-489,543-553`). Thus `[32,32]` with
  `[1,1,32,32]` produces `[1,1,32,32]`, in either operand order.
- `Tensor::backward` initializes the output gradient with `ones_like(value)`
  (`tt-train/sources/ttml/autograd/tensor.cpp:65-77,94-101`). An explicitly set
  gradient is also required to have the exact output shape (`tensor.cpp:117-127`).
  Therefore the gradient entering these binary backward closures has the
  larger output rank.
- `was_broadcasted` returns true immediately on any rank mismatch
  (`tt-train/sources/ttml/ops/binary_ops.cpp:32-39`).
- `unbroadcast_grad` left-pads each shape with implicit ones and only appends an
  axis when the two aligned extents differ (`binary_ops.cpp:54-68`). It therefore
  computes no axes when the shapes differ only by leading singleton rank.
- Tensor creation does not force inputs to rank four. The C++ test utility
  preserves the supplied `Shape` (`tt-train/sources/ttml/core/tt_tensor_utils.cpp:100-142`),
  and the public Python `Tensor.from_numpy` path forwards the NumPy object
  (`tt-train/sources/ttml/nanobind/nb_autograd.cpp:117-145`); its converter
  copies the original rank and every extent into the TT tensor shape
  (`tt-train/sources/ttml/nanobind/nb_util.cpp:369-408` and `:125-162`). Public binary
  named functions and operators expose add/subtract/multiply on those tensors
  (`nb_ops.cpp:85-121`; `nb_autograd.cpp:178-201`), and Python exposes
  `set_requires_grad` (`nb_autograd.cpp:66-87`).

For an input shape `S` of rank `r` and a produced gradient `G` of rank `R > r`,
the exact empty-vector condition is:

```
G == [1] repeated (R-r) times, followed by S
```

The reverse relationship, `input_rank > grad_rank`, is not reachable through
these binary backward paths because the forward result and derivative binary
ops use the maximum operand rank.

### Empty `moreh_sum` dimensions mean reduce all

- `ttnn::moreh_sum` accepts an optional scalar-or-`SmallVector` dimension
  argument (`ttnn/cpp/ttnn/operations/moreh/moreh_sum/moreh_sum.hpp:16-22`).
- `operations::get_dim` expands both `nullopt` and a present empty vector to
  `0..input_rank-1`
  (`ttnn/cpp/ttnn/operations/moreh/moreh_helper_functions.cpp:450-469`). This
  behavior predates the faulty caller and is stable and explicitly
  regression-tested, not ambiguous.
- The Python Moreh sum test explicitly maps both `None` and `[]` to every axis
  (`tests/ttnn/nightly/unit_tests/operations/moreh/test_moreh_sum.py:35-64`) and
  parametrizes `[]` alongside all explicit dimensions (`:161-197`).
- The composite sorts the expanded axes and lowers them to single-axis sums
  from highest to lowest (`ttnn/cpp/ttnn/operations/moreh/moreh_sum/moreh_sum.cpp:13-39`).
  With `keepdim=true`, each primitive sets its reduced logical extent to one
  (`moreh_sum/device/moreh_sum_device_operation.cpp:62-108`). A rank-four input
  and empty vector therefore produce `[1,1,1,1]`.
- `ttml::ttnn_fixed::sum_moreh` only accepts one integer dimension
  (`tt-train/sources/ttml/ttnn_fixed/trivial_ttnn_ops.hpp:18-22` and
  `trivial_ttnn_ops.cpp:92-100`). It has no empty-vector behavior and is not on
  this path: `binary_ops.cpp:70-76` calls `ttnn::moreh_sum` directly.

Changing the global `moreh_sum([])` contract would be a broad and incorrect fix.

### The reshape does not repair the reduction

`unbroadcast_grad` requests `keep_dim=true`, then reshapes the reduced tensor
when ranks differ (`binary_ops.cpp:70-82`). After the bad global reduction, only
one logical value remains.

- For `[1,1,1,4] -> [4]`, the requested logical volume is four while the reduced
  tensor's logical volume is one. Rank-one padding does not satisfy the legacy
  tiled exception, so `ttnn::reshape` reaches the different-volume `TT_FATAL`
  (`ttnn/cpp/ttnn/operations/data_movement/reshape_view/reshape.cpp:625-637`).
- For `[1,1,32,32] -> [32,32]`, both physical shapes can occupy one tile. The
  explicit `tile_tensor_view_reshape_possible` exception permits a
  different-logical-volume view (`reshape.cpp:625-635`). The underlying device
  view constructs a new tensor spec over the same buffer without checking equal
  nonzero logical volume (`ttnn/core/tensor/tensor_ops.cpp:321-325,388-410`). It
  cannot reconstruct the 1024 independently required gradient values; it only
  reinterprets the reduction result and its padding.

The exact visible values in padding lanes are kernel/layout dependent and were
not measured here. That uncertainty does not affect the diagnosis: the only
defined logical result before the view is the global sum, not the required
elementwise gradient.

### Affected operation matrix

The bad helper is reachable for either input of:

| Operation | Backward call sites | Rank-only failure |
| --- | --- | --- |
| `TensorPtr + TensorPtr` | `binary_ops.cpp:109-120` | yes |
| `TensorPtr - TensorPtr` | `binary_ops.cpp:131-143` | yes |
| `TensorPtr * TensorPtr` | `binary_ops.cpp:158-177` | yes; derivative multiplies preserve the output rank |
| `TensorPtr / TensorPtr` | `binary_ops.cpp:201-207` | no call; all detected broadcasting throws intentionally |
| `min` / `max` | `binary_ops.cpp:242-263` | no call to this helper |

The backward closures process both operands unconditionally. In expressions
such as `a->add_grad(unbroadcast_grad(...))`, `unbroadcast_grad` executes
before `Tensor::add_grad` can prune a non-`requires_grad` operand at
`tensor.cpp:35-39`. Consequently, a rank-only constant/non-trainable operand
can still launch the bad reduction, and the rank-one case can abort backward
even though its gradient would ultimately be discarded.

For an all-ones upstream gradient, the correct `[32,32]` gradient for add is
1024 separate ones, not a global total represented as a single logical value.
For the existing multiply test constants (`a=3`, `b=2`), the correct gradients
remain elementwise 2 and 3 after rank removal; global totals 2048 or 3072 are
wrong.

## Earliest inconsistent state and current-main status

The exact audit defect was introduced by:

```
32d7ae6af7623cc7716901d341cd1229e553bb58
[tt-train] Fix ttml binary ops bw broadcasting (#40728)
parent: b570397d336e156cbd222995d7a12e789f5bee72
```

That commit changed rank mismatch handling from `false` to `true`, introduced
the right-aligned `unbroadcast_grad`, unconditionally passed its dimension
vector to `moreh_sum`, and added the final reshape. The behavioral introduction
is established directly by `git show 32d7ae6^..32d7ae6`; blame ancestry for
unchanged declarations and braces within `binary_ops.cpp:36-84` is mixed.

The parent was already incorrect for cross-rank backward, but in a different
way: `was_broadcasted` returned false for rank mismatch, so the larger-rank
gradient went directly to `Tensor::add_grad` and failed its exact-shape check
(`tt-train/sources/ttml/autograd/tensor.cpp:41-46`). Commit `32d7ae6` fixed
genuine cross-rank replication but introduced the empty-vector reduce-all path
for rank-only singleton promotion. It is therefore the earliest inconsistent
state for finding #10, while not the origin of all cross-rank backward defects.

After `git fetch origin main`, `origin/main` is `3499c7cdcb48`. There are no
changes from the previously inspected `c38b4392a01` or from the working tree
in this focused causal set:

- `tt-train/sources/ttml/ops/binary_ops.cpp`
- `tt-train/tests/ops/binary_ops_bw_test.cpp`
- `ttnn/cpp/ttnn/operations/moreh/moreh_sum/`
- `ttnn/cpp/ttnn/operations/moreh/moreh_helper_functions.cpp`
- `ttnn/cpp/ttnn/operations/data_movement/reshape_view/reshape.cpp`

No later mainline commit guards the empty vector, so main is not fixed.

## Smallest robust fix

Preserve `moreh_sum`'s established contract and make the caller distinguish
“no reduction” from “reduce all”. The literal smallest current-call fix is
an early return after building the dimension list:

```cpp
if (broadcast_dims.empty()) {
    return ttnn::reshape(grad, input_shape);
}
```

`unbroadcast_grad` is only called when `was_broadcasted` is true, and a
same-rank mismatch necessarily contributes at least one dimension, so empty
currently implies the rank-only case. A slightly more future-proof equivalent
keeps one common reshape tail:

```cpp
ttnn::Tensor reduced = grad;
if (!broadcast_dims.empty()) {
    reduced = ttnn::moreh_sum(
        grad,
        broadcast_dims,
        /* keep_dim */ true,
        /* output_tensor */ std::nullopt,
        /* memory_config_arg */ std::nullopt,
        core::ComputeKernelConfig::precise());
}

if (input_rank != grad_rank) {
    reduced = ttnn::reshape(reduced, input_shape);
}
```

This is the narrowest safe caller-side intervention boundary:

- it skips device reduction work when no data was replicated;
- it preserves every existing genuine-broadcast reduction;
- it drops only redundant leading singleton axes through an equal-volume view;
- it does not change `moreh_sum`, binary lowering, or `Tensor::add_grad` contracts.

For ordinary interleaved tensors, the no-reduction reshape is an equal-volume
rank-only view. Rank-changing ND-sharded views have additional restrictions in
`ttnn/core/tensor/tensor_ops.cpp:331-353`; current cross-rank handling already
has that broader limitation, and this investigation did not establish support
for every sharded layout.

An alternative is to include every implicit leading axis in `broadcast_dims`
even when its extent is one. That is mathematically correct, but it launches
redundant size-one reductions and is less direct than treating an empty list as
the identity operation at this caller.

## Discriminating device regressions

The requested path `tt-train/tests/ops/binary_ops_test.cpp` no longer exists on
main. The current tests are split, and the regression belongs in
`tt-train/tests/ops/binary_ops_bw_test.cpp`.

Current cross-rank cases are only (`binary_ops_bw_test.cpp:286-290`):

```
[2,1,1,4] vs [4]
[2,1,1,4] vs [1,4]
[2,1,1,4] vs [1,1,4]
```

All three force axis 0 into `broadcast_dims`, so none exercises the empty list.
They also always place the lower-rank operand in `b`, leaving the `a`-side
unbroadcast calls uncovered.

Add these two cases to the parameter source used by the existing Add, Sub, and
Mul backward suites:

```cpp
{{1, 1, 32, 32}, {32, 32}, "Rank4SingletonPrefix_vs_Rank2_NoReduction"},
{{32, 32}, {1, 1, 32, 32}, "Rank2_vs_Rank4SingletonPrefix_NoReduction"},
```

Why these are discriminating:

- both shapes have equal logical volume, so correct backward removes rank only;
- the first exercises the `b`-side helper and the second the `a`-side helper;
- instantiation through all three suites covers add, subtract, and multiply;
- `[32,32]` is deliberately tile-compatible, exercising the silent permissive
  view path rather than passing merely because a reshape throws;
- the existing expected-value checks already require add gradients `1/1`, sub
  gradients `1/-1`, and multiply gradients `2/3`, and their equal-volume ratio
  remains one.

An optional loud companion is `[1,1,1,4]` versus `[4]`; current code should fail
the volume-changing rank-one reshape. It is useful for guarding the host error,
but the `[32,32]` cases are stronger because they prove that a successfully
returned gradient retains every element rather than a global reduction.

## Other confirmed adjacent issue (not finding #10)

The `operator+(TensorPtr, ttnn::Tensor)` and
`operator+(TensorPtr, AutocastTensor)` overloads never call `was_broadcasted` or
`unbroadcast_grad`; their backward lambdas pass the output gradient directly to
`a` (`tt-train/sources/ttml/ops/binary_ops.cpp:89-100`). If the constant/raw
operand expands `a`, forward succeeds under TTNN broadcasting but backward
reaches `Tensor::add_grad` with the output shape and throws its exact-shape
check. Example: differentiable `a=[32,32]` plus constant
`b=[1,1,32,32]`.

This is a separate loud defect, not part of the empty-vector causal chain. The
raw-tensor and Autocast overloads are public through `nb_ops.cpp:88-98`; the
Autocast overload is also a Python `__add__` at `nb_autograd.cpp:178-181`.
It warrants its own broadcast-backward regression and can reuse the corrected
`unbroadcast_grad(a, out->get_grad())` logic.

## Verification and remaining uncertainty

This was an inspection-only investigation. I used `git fetch`, `git show`,
`git diff`, `git log`, `git blame`, `rg`, and numbered source inspection. I did
not edit production source, build C++, or run device tests. The report itself is
the only requested change.

No accelerator run is needed to prove the reachable shape mismatch, empty-list
expansion, all-axis output shape, or invalid reshape/view input; those follow
from host-side shape construction and API contracts. A device regression is
still required to observe target-specific padding values on the permissive
`[32,32]` view and to validate the proposed fix end to end.
