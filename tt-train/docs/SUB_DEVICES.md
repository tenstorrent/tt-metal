# Sub-devices

A split divides the device's Tensix cores into sub-devices, so that work on one runs while work on another does: for
example, collectives on a few columns beside compute on the rest. The thread that loaded the split issues each op to
one sub-device, chosen with scopes.

Metal runs programs on different sub-devices of a command queue at the same time, with nothing to keep them in order.
The split keeps the results those programs would give if they ran one after another. Before each program, it makes the
queue wait for work on another sub-device only if the two could conflict, that is, if one writes memory the other reads
or writes, or both use the fabric. Work that doesn't conflict overlaps.

## Loading a split

```python
ctx = ttml.autograd.AutoContext.get_instance()
device = ctx.get_device()

# Sub-device 0 gets every Tensix column but the last two, and sub-device 1 the last two.
ctx.load_sub_devices(ttml.core.split_last_columns(device, 2))
...
ctx.unload_sub_devices()
```

`load_sub_devices` takes one `CoreRangeSet` per sub-device. The sets must not overlap, and with more than one they must
hold every Tensix core between them: programs can keep circular buffers and semaphores on cores they run no kernels on,
and the split couldn't tell which programs share those. `load_sub_devices` waits for the device to finish its work
before splitting it. Only one split can be loaded at a time, and it lasts until `unload_sub_devices` or
`close_device`. The device must not have a sub-device manager of its own loaded. In C++, the same calls are on
`autograd::ctx()`.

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

Scopes nest, and the innermost one wins. A scope only affects work issued while it is open, so ops called inside a
scope run their backward pass on whichever sub-device is current when `backward()` is called, all of it on that one.
To run it where a forward pass ran, keep `ttml.core.sub_device_id(device)` from the forward pass and open
`ttml.core.sub_device` on it around `backward()`. Without a split, `sub_device_id` returns `None`, so skip the scope
then. A forward pass that used several sub-devices can't have its backward pass follow it: it runs on one of them.

## Telling ops where to run

TTNN ops don't know about the split. Given no cores, some run on the whole grid and others on the first sub-device.
Pass them the placement from these functions, in `ttml.core` (Python) and `ttml::core` (C++):

| Function | Pass it to | Without a split |
| --- | --- | --- |
| `sub_core_grids(device)` | ops that take `sub_core_grids` | `None` |
| `sub_device_id(device)` | collectives that take `subdevice_id` | `None` |
| `compute_grid(device)` | ops that take a grid size, such as matmul's `core_grid` | the device's compute grid |

`compute_grid` works only if the current sub-device is a rectangle starting at core (0, 0).

ttml's own modules and ops don't pass the placement yet, so a split refuses some of them.

## What overlaps

Gathers on the last two columns beside matmuls on the rest:

```python
core_grid = ttml.core.compute_grid(device)
gathered, products = [], []
for _ in range(8):
    with ttml.core.sub_device(1):
        gathered.append(
            ttnn.all_gather(
                x,
                dim=3,
                cluster_axis=1,
                subdevice_id=ttml.core.sub_device_id(device),
                sub_core_grids=ttml.core.sub_core_grids(device),
            )
        )
    for _ in range(2):
        products.append(ttnn.matmul(a, b, core_grid=ttnn.CoreGrid(x=core_grid.x, y=core_grid.y)))
```

The gathers read `x` and write their outputs, and the matmuls read `a` and `b` and write theirs, so nothing conflicts
and the queue never waits. On a Blackhole 1x2 mesh, with `x` of [1, 1, 2048, 2048] on each device, `a` of
[1, 1, 1024, 2048] and `b` of [1, 1, 2048, 2048]:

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
- `ttnn.all_gather`.

The programs of any other op may touch anything, so they wait for all work on the other sub-devices, and that work
then waits for them.

These keep overlap down:

- **A wait covers all the work issued on the other sub-device so far,** not only the program the conflict is with. Work
  that flows one way, like the chain above, overlaps well. Work that flows both ways, such as gathers that wait for
  compute to free a buffer while compute waits for the gathers, overlaps less.
- **A wait also holds back the commands behind it on the queue,** including those for the waiting program's own
  sub-device.
- **Memory freed while another sub-device's work may still use it.** The allocator can hand it out at once, and the
  program that gets it waits for that work. To avoid the wait, keep such a tensor alive until the queue has waited for
  that sub-device anyway. The split forgets what a sub-device's work touched only when the queue waits for it, or, in
  C++, at `SubDeviceSplit::synchronize`, which waits for the whole device.
- **A program's first run** waits for every sub-device: Metal writes its binaries to the device with a host transfer,
  which waits for the whole stall group. Loading clears the program cache, so every program runs for the first time
  after it. Run a step once before timing one.
- **Tensors in interleaved L1** span every core, so ops that use them wait for the other sub-devices.
- **Collectives take turns,** since they would share the fabric.

The checks add about 3 µs of host time to each op.

## What a split refuses

Just before each TTNN program from the loading thread is enqueued, the split checks it. It throws, naming the op, if
the program:

- runs kernels outside the current sub-device;
- has no kernels on Tensix cores, so the split can't tell where it would run.

With more than one sub-device, the waits are all that keeps the sub-devices in order, so the split also refuses
programs it can't order:

- programs on a command queue other than the one the split was loaded on;
- programs captured into a trace or a command list;
- programs issued while the stall group leaves out a sub-device. Host transfers on the split's queue wait for the
  sub-devices in the stall group, so with all of them, those transfers need no other ordering. Restore the default
  with `reset_sub_device_stall_group`.

## Threads

The split belongs to the thread that loaded it. Only that thread can open scopes or get the placement. The split
neither checks nor orders work from other threads, work on other devices (submeshes of the split device included), or
work enqueued outside TTNN ops, such as socket services and command-list replays. That work can race the loading
thread's work.

Another thread may unload the split or close the device, but only while the loading thread makes no ttml or TTNN
calls: no ops, scopes or placement queries.

## Unloading

`unload_sub_devices` waits for the device to finish its work, then gives it back its whole grid. It throws while scopes
are open. `close_device` unloads the split even if scopes are open, and those scopes then have no effect.

Loading and unloading clear the program cache. Some ops build programs for the loaded sub-devices without including
them in the cache key, so a cached program could be for the wrong cores. Clearing it also frees the kernel binaries of
any trace captured before the split was loaded, so release such traces before loading a split; don't replay them
after.
