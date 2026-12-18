# Sub-devices

A split divides the device's Tensix cores into sub-devices, so that work on one can run beside work on another, such
as collectives on a few columns beside compute on the rest. The thread that loads the split picks each op's sub-device
with scopes.

Metal runs programs on different sub-devices at the same time and doesn't order them. The split keeps the results the
same as if they ran in order. Before each program, it makes the queue wait for another sub-device's work only if the
two could conflict: one writes memory the other reads or writes, or both use the fabric. Everything else overlaps.

The sub-devices share one command queue unless the split is loaded with one for each (see
[A queue per sub-device](#a-queue-per-sub-device)).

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
cover every Tensix core: programs can keep circular buffers and semaphores on cores without kernels, and the split
couldn't tell which programs share them. Loading waits for the device to finish its work. Only one split can be loaded
at a time, and it lasts until `unload_sub_devices` or `close_device`. The device must not have another sub-device
manager loaded, nor hold traces or command lists (see [Unloading](#unloading)). In C++, the same calls are on
`autograd::ctx()`, which alone makes and ends splits.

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

`ttml.core.sub_device` takes a number or the `ttnn.SubDeviceId` that `current_sub_device` returns. With a queue per
sub-device, a scope also selects its sub-device's command queue. Scopes nest, the innermost one wins, and they close
innermost first. Closing one while a scope opened after it is still open raises, unless an exception is already leaving
the scope, and the split then refuses work and new scopes until it is unloaded. A scope affects only work issued while
it is open, so a backward pass runs entirely on the sub-device that is current when `backward()` is called, even if its
forward pass used several. To run it where the forward pass ran, open the same scope around `backward()`.

## Telling ops where to run

TTNN ops don't know about the split. Given no cores, some run on the whole grid and others on the first sub-device.
Tell them where the current sub-device is with these functions, in `ttml.core` (Python) and `ttml::core` (C++):

| Function | Pass it to | Without a split |
| --- | --- | --- |
| `current_cores(device)` | ops that take `sub_core_grids` | `None` |
| `current_sub_device(device)` | collectives that take `subdevice_id` | `None` |
| `current_grid_size(device)` | ops that take a grid size, such as matmul's `core_grid` | the device's compute grid |

`current_grid_size` works only if the current sub-device is a rectangle starting at core (0, 0), so ops that take only a
grid size can't run on other sub-devices. The three read the
innermost scope, so call them where an op is launched, not in its program factory: the program cache doesn't know the
scope.

ttml's own modules and ops don't pass them yet, so a split refuses some of them.

## What overlaps

Gathers on the last two columns beside matmuls on the rest:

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

The gathers and the matmuls touch different tensors, so the queue never waits. On a Blackhole 1x2 mesh, with `x` of
[1, 1, 2048, 2048] on each device, `a` of [1, 1, 1024, 2048] and `b` of [1, 1, 2048, 2048]:

| | 8 gathers beside 16 matmuls | 16 matmuls in a chain, each output gathered as it appears |
| --- | --- | --- |
| No split, every op on the whole grid | 2.10 ms | 2.19 ms |
| Split, a wait at each switch of sub-device | 2.33 ms | 2.66 ms |
| Split, waits only on conflicts | 1.39 ms | 1.87 ms |

In the chain, each gather reads what the matmul before it wrote, so the queue waits for that matmul, but the next
matmul runs while the gather does.

The split knows what the programs of these TTNN ops touch:

- binary ops such as `ttnn.add` and `ttnn.multiply`;
- `ttnn.matmul`, unless it is given a global circular buffer or prefetcher pipes;
- `ttnn.all_gather`. When its gather dimension is padded to tiles, it runs as several other ops instead, which take no
  cores, so the split refuses them.

Any other op may touch anything, so it waits for all work on the other sub-devices, and their next work waits for it.

These keep overlap down:

- **A wait covers all the work issued on the other sub-device so far,** not only the program the conflict is with. Work
  that flows one way, like the chain above, overlaps well. Work that flows both ways overlaps less.
- **A wait also holds back the commands behind it on the queue,** including those for the waiting program's own
  sub-device.
- **Freed memory.** The allocator can hand out memory that another sub-device's work still uses, and the program that
  gets it waits for that work. To avoid the wait, keep such tensors alive until the queue waits for that sub-device
  anyway. The split forgets what a sub-device's work touched only when the queue waits for it, or at
  `SubDeviceSplit::synchronize` in C++, which waits for the whole device.
- **A program's first run** waits for every sub-device on a shared queue, because Metal uploads its binaries with a
  host transfer. Loading clears the program cache, so run a step once before timing one.
- **Tensors in interleaved L1** span every core, so ops that use them wait for the other sub-devices.
- **Collectives take turns,** since they would share the fabric.

The checks add host time: on Blackhole, about 8 µs per add and 17 µs per matmul on 10x10 cores.

## A queue per sub-device

A queue dispatches in order, and a sub-device runs one program at a time, so on one queue a program for a busy
sub-device holds back every command behind it. Work on two sub-devices then overlaps only when it is issued
interleaved, like the example above. A burst of gathers followed by a burst of matmuls runs one after the other, and so
does most of FSDP's pattern of gathering the next block's weights before computing the current block.

Load the split with a command queue for each sub-device to overlap such stretches:

```python
ttml.open_device_mesh((1, 2), num_command_queues=2)
...
ctx.load_sub_devices(cores, queues=ttml.core.SubDeviceQueues.ONE_PER_SUB_DEVICE)
```

In C++, pass `ttml::core::SubDeviceQueues::OnePerSubDevice` to `load_sub_devices`. Sub-device i then runs on command
queue i, so the device needs a queue for each sub-device, and Metal has at most two. A scope selects its sub-device's
queue for the thread, so TTNN ops and host transfers that name no queue use it. Work outside scopes runs on sub-device 0
and queue 0, so the split loads only from queue 0.

The split orders the queues with events. When the thread switches away from a sub-device, the split records an event
on that sub-device's queue, marking where the work issued to it so far ends. A program that conflicts with that work
makes its own queue wait for the event, and so for nothing the other sub-device was given later. On a shared queue, a
wait covers all the work issued to the other sub-device so far, which is why prefetching doesn't overlap there.

A host transfer on one queue doesn't wait for another queue's work, so the split orders TTNN's host transfers as it
orders programs: a read of what the other sub-device wrote waits for it, and so does a write to memory the other
sub-device still uses, including the binaries Metal uploads for a program's first run. A transfer counts as work of the
sub-device whose queue it runs on, so `ttnn.from_torch(..., cq_id=1)` is ordered as sub-device 1's work.

The split recognizes host transfers by the TTNN functions that make them: `to_device` and `cpu` (behind
`ttnn.from_torch`, `ttnn.to_torch` and `Tensor.to`), `copy_to_device` and `copy_to_host` (behind
`ttnn.copy_host_to_device_tensor` and `ttnn.copy_device_to_host_tensor`). A transfer made any other way, such as a
write straight through Metal's command queue or an experimental TTNN write, isn't ordered.

The same work as above, with `x`, `a` and `b` as there, on a Blackhole 1x2 mesh:

| | One queue | A queue per sub-device | No split |
| --- | --- | --- | --- |
| 8 gathers beside 16 matmuls, interleaved | 1.42 ms | 1.55 ms | 2.10 ms |
| 16 matmuls in a chain, each output gathered | 1.89 ms | 1.78 ms | 2.18 ms |
| 8 gathers, then 16 matmuls | 2.02 ms | 1.68 ms | 2.11 ms |
| 8 blocks, each block's gather issued a block ahead | 2.11 ms | 1.98 ms | 2.42 ms |

A queue per sub-device costs some of what it gains:

- **The device's second queue** makes all work 1 to 4 % slower, with or without a split. The one-queue column was
  measured on a device opened with one queue.
- **Each switch of sub-device** records an event on the queue left behind. Metal stops that queue's prefetcher until
  its work so far is done, so the queue's next program isn't fetched while the current one runs: about 5 µs per
  switch. Interleaved work pays this without gaining anything.
- **Memory bandwidth** is shared: in the burst above, the gathers alone take 1.05 ms and the matmuls 1.16 ms, but
  together 1.68 ms.

So use one queue for work that is interleaved anyway, and a queue each for longer stretches.

## What a split refuses

Just before each TTNN program from the loading thread is enqueued, the split checks it. It throws, naming the op, if the
program:

- runs kernels outside the current sub-device;
- has no kernels on Tensix cores, so the split can't tell where it would run;
- runs on another device that shares the split's chips, such as a submesh of it: Metal hands the chips' command queues
  between the two only when they quiesce (`quiesce_devices`), which it refuses while sub-devices are loaded.

It also throws if Metal has another sub-device manager loaded over the split's, since the split's sub-devices then name
the other manager's.

With more than one sub-device, the split also refuses work that would escape its waits:

- programs on a command queue other than their sub-device's: on a shared queue, the one the split was loaded on, since
  the waits hold back only that queue, and with a queue per sub-device, queue i for sub-device i;
- programs captured into a trace or a command list, since a replay runs its programs without the split seeing them;
- programs and host transfers issued while the stall group leaves out a sub-device. A host transfer waits for its own
  queue's work only through the stall group, and on a shared queue the split orders only programs, so it can't catch
  a transfer issued in between: keep the default stall group while a split is loaded. `reset_sub_device_stall_group`
  restores it.

## Threads

The split belongs to the thread that loaded it: only that thread can open and close scopes or ask where its work runs.
Closing a scope on another thread fails the split, as closing one out of order does. With a queue per sub-device, the
scope's queue then stays selected on the loading thread until that thread unloads the split. Work from other threads
or outside TTNN ops (such as socket services and command-list replays) isn't checked or ordered, and can race the
loading thread's work.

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
