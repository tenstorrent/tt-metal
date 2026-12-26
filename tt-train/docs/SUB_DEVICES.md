# Sub-devices

A split divides the device's Tensix cores into sub-devices, so that work on one can run beside work on another, such
as collectives on a few columns beside compute on the rest. The thread that loads the split picks each op's sub-device
with scopes.

Metal runs programs on different sub-devices at the same time and doesn't order them. By default, the split makes the
queue wait at every switch of sub-device, so the results are those of running in order and nothing overlaps. Loaded
with explicit ordering, it adds no waits, and the code places them where work depends on other work (see
[Ordering work](#ordering-work)).

## Loading a split

```python
ctx = ttml.autograd.AutoContext.get_instance()
device = ctx.get_device()

# For example, sub-device 0 gets every Tensix column but the last two, and sub-device 1 the last two.
grid = device.compute_with_storage_grid_size()
first_columns = ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 3, grid.y - 1))
last_columns = ttnn.CoreRange(ttnn.CoreCoord(grid.x - 2, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))
ctx.load_sub_devices([ttnn.CoreRangeSet([first_columns]), ttnn.CoreRangeSet([last_columns])])
...
ctx.unload_sub_devices()
```

`load_sub_devices` takes one `CoreRangeSet` per sub-device. The sets must not overlap, and with more than one they must
cover every Tensix core: programs can keep circular buffers and semaphores on cores without kernels, and on a core
outside every sub-device, programs on different sub-devices could share them. Loading waits for the device to finish its
work. Only one split can be loaded at a time, and it lasts until `unload_sub_devices` or `close_device`. The device must
not have another sub-device manager loaded, nor hold traces or command lists (see [Unloading](#unloading)). In C++, the
same calls are on `autograd::ctx()`, which alone makes and ends splits.

The sets can have any shape. The example runs compute on sub-device 0 because it starts at core (0, 0): ops that take a
grid size instead of cores, such as matmul's `core_grid`, can run only on such a rectangle (see `current_grid_size`
below).

## Choosing a sub-device

Work runs on sub-device 0 unless a scope says otherwise:

```python
with ttml.core.sub_device(1):
    ...  # runs on the last two columns
```

```cpp
{
    ttml::core::SubDeviceScope scope(tt::tt_metal::SubDeviceId{1});
    ...  // runs on the last two columns
}
```

`ttml.core.sub_device` takes a number or the `ttnn.SubDeviceId` that `current_sub_device` returns. Scopes nest, the
innermost one wins, and they close innermost first. Closing one while a scope opened after it is still open fails the
split: it then refuses work and new scopes until it is unloaded. In Python, leaving the `with` block then raises,
unless an exception is already leaving it. In C++, `close()` throws and the destructor logs the error.

A scope affects only work issued while it is open, so a backward pass runs entirely on the sub-device that is current
when `backward()` is called, even if its forward pass used several. To run it where the forward pass ran, open the same
scope around `backward()`.

## Telling ops where to run

TTNN ops don't know about the split. Given no cores, some run on the whole grid and others on the first sub-device.
Tell them where the current sub-device is with these functions, in `ttml.core` (Python) and `ttml::core` (C++):

| Function | Pass it to | Without a split |
| --- | --- | --- |
| `current_cores(device)` | ops that take `sub_core_grids` | `None` |
| `current_sub_device(device)` | collectives that take `subdevice_id` | `None` |
| `current_grid_size(device)` | ops that take a grid size, such as matmul's `core_grid` | the device's compute grid |

`current_grid_size` works only if the current sub-device is a rectangle starting at core (0, 0), so ops that take only a
grid size can't run on other sub-devices. The three read the innermost scope, so call them where an op is launched,
not in its program factory: the program cache doesn't know the scope.

ttml's own modules and ops don't pass them, so a split refuses some of them.

## Ordering work

A split orders work on different sub-devices as `load_sub_devices`'s `ordering` says:

```python
ctx.load_sub_devices(cores, ordering=ttml.core.SubDeviceOrdering.EXPLICIT)
```

- **In order** (`IN_ORDER`, the default): at every switch of sub-device, the queue waits for the work issued before the
  switch. The results are those of running every op in order, and work on different sub-devices doesn't overlap.
- **Explicit** (`EXPLICIT`): the split adds no waits. `ttml.core.wait_for_sub_device(device, i)` makes later work on the
  queue wait until the work issued so far on sub-device `i` is done; the host doesn't wait. Work left unordered may
  overlap.

In order, `wait_for_sub_device` does nothing, so the same code runs both ways. In C++, the ordering is
`ttml::core::SubDeviceOrdering` and the wait `ttml::core::wait_for_sub_device`.

With explicit ordering, ops on different sub-devices need a wait between them when:

- one writes memory the other reads or writes;
- one frees memory the other is then given. The allocator hands freed memory out again at once, while work on the other
  sub-device may still use it. Memory is also freed out of sight: ops free their temporaries as they return, and
  Python and autograd drop tensors nothing refers to. Keep tensors alive until a wait covers the work that uses them,
  and after an op that may free temporaries, wait for its sub-device before ops on the other one run;
- one uses an L1 tensor on the other sub-device's cores. Interleaved L1 spans every core;
- both use the fabric, as collectives do. A fabric router serves one program at a time, and collectives on one mesh
  axis use the same routers.

A missing wait corrupts data, or hangs the device, without an error. Running the same code in order shows whether the
results change, but only if the race happens in that run, so matching results don't prove the waits are complete.

## What overlaps

With explicit ordering, gathers on the last two columns beside matmuls on the rest:

```python
grid_size = ttml.core.current_grid_size(device)
gathered, products = [], []
for _ in range(8):
    with ttml.core.sub_device(1):
        gathered.append(
            ttnn.all_gather(
                x,
                dim=3,
                cluster_axis=1,
                subdevice_id=ttml.core.current_sub_device(device),
                sub_core_grids=ttml.core.current_cores(device),
            )
        )
    for _ in range(2):
        products.append(ttnn.matmul(a, b, core_grid=ttnn.CoreGrid(x=grid_size.x, y=grid_size.y)))
```

The gathers and the matmuls touch different tensors, so they need no waits. On a Blackhole 1x2 mesh, with `x` of
[1, 1, 2048, 2048] on each device, `a` of [1, 1, 1024, 2048] and `b` of [1, 1, 2048, 2048]:

| | 8 gathers beside 16 matmuls | 16 matmuls in a chain, each output gathered as it appears |
| --- | --- | --- |
| No split, every op on the whole grid | 2.12 ms | 2.18 ms |
| Split in order | 2.33 ms | 2.64 ms |
| Split, ordered explicitly | 1.37 ms | 1.85 ms |

In the chain, each gather reads what the matmul before it wrote, so a wait for sub-device 0 comes before it, but the
next matmul runs while the gather does.

These keep overlap down:

- **A wait covers all the work issued on the sub-device so far,** not only the op the next one depends on. Work that
  flows one way, like the chain above, overlaps well. Work that flows both ways overlaps less.
- **A wait also holds back every command behind it on the queue,** whichever sub-device it is for.
- **A program's first run** waits for every sub-device, because Metal uploads its binaries with a host transfer.
  Loading clears the program cache, so run a step once before timing one.

The split checks where each program runs, which adds host time per program, mostly in Metal's `GetKernelCores`. On a
Blackhole 1x2 mesh with a Ryzen 7 9700X host, at the overlap tests' sizes, a split adds about 3.5 µs per add,
7 µs per matmul and 10 µs per `ttnn.all_gather`, which runs a program per device.

## What a split refuses

Just before each TTNN program from the loading thread is enqueued, the split checks it. It throws, naming the op, if the
program:

- runs kernels outside the current sub-device;
- has no kernels on Tensix cores, so the split can't tell where it would run;
- runs on another device that shares the split's chips, such as a submesh of it: Metal hands the chips' command queues
  between the two only when they quiesce (`quiesce_devices`), which it refuses while sub-devices are loaded.

It also throws if Metal has another sub-device manager loaded over the split's, since the split's sub-devices then name
the other manager's.

With more than one sub-device, the split also refuses work that would escape its order:

- programs and waits on a command queue other than the one the split was loaded on, since waits hold back only that
  queue;
- programs and waits captured into a trace or a command list, since a replay runs its programs without the split
  seeing them;
- programs issued while the stall group leaves out a sub-device. Host transfers wait for a sub-device's work only
  through the stall group, and the split sees only programs, so it can't catch a transfer issued in between: keep the
  default stall group while a split is loaded. `reset_sub_device_stall_group` restores it.

## Threads

The split belongs to the thread that loaded it: only that thread can open and close scopes, wait for sub-devices, or ask
where its work runs. Closing a scope on another thread fails the split, as closing one out of order does. Work from
other threads or outside TTNN ops (such as socket services and command-list replays) isn't checked or ordered, and can
race the loading thread's work.

Another thread may unload the split or close the device, but only while the loading thread makes no ttml or TTNN
calls.

## Unloading

`unload_sub_devices` waits for the device to finish its work, then gives it back its whole grid. It throws while scopes
are open, unless the split failed. If Metal refuses to unload the split, as while a command list is being built, the
split stays loaded and checked, and the call can be retried. `close_device` unloads the split even if scopes are open,
and those scopes then have no effect.

Loading and unloading clear the program cache, because some ops build programs for the loaded sub-devices without
putting them in the cache key. Clearing it would also free the kernels of traces captured before loading, so loading
refuses while the device holds traces. Command lists keep their kernels, but Metal counts them with traces, so release
them too.
