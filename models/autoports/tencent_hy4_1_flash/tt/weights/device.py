"""The weight image of all layers, the LM head and the embedding on the devices: one copy, used by every program."""
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

import ttnn
from . import image as I
from . import layout as L


class Weights:
    """buf[l]: interleaved DRAM buffer (16 KB pages) per layer, L.HEAD for the LM head; off[l]: offsets inside a bank;
    emb: embedding rows, bf16, one per 6144 B page, on every chip"""

    def __init__(self, m, ck=None):
        self.m, self.ck, self.buf, self.off, self.emb = m, ck, {}, {}, None

    def _host(self, a, sharded):
        mm = ttnn.ShardTensorToMesh(self.m, dim=0) if sharded else ttnn.ReplicateTensorToMesh(self.m)
        return ttnn.from_torch(torch.from_numpy(a), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=mm)

    def _up(self, a, sharded):
        mm = ttnn.ShardTensorToMesh(self.m, dim=0) if sharded else ttnn.ReplicateTensorToMesh(self.m)
        return ttnn.from_torch(torch.from_numpy(a), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.m, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=mm)

    def layers(self, ls, readers=3):
        """loads what is not there yet; files are read ahead by a few threads"""
        ls, t0, wait, opened = [l for l in ls if l not in self.buf], time.time(), 0.0, {}
        if todo := I.ready(ls):
            print(f"weights: the images of layers {todo} are not there and are built first ({I.RECIPE or 'plain'} experts)", flush=True)

        def read(l):
            img, off = I.load(l)
            opened[l] = os.path.dirname(img.filename)
            a = np.fromfile(img.filename, np.int32).reshape(4, 1, -1, I.PAGE // 4)
            return self._host(a, True), a.shape, off  # the host tensor takes 1.9 s per layer on one thread, the transfer 0.1 s

        with ThreadPoolExecutor(readers) as ex:
            todo = [ex.submit(read, l) for l in ls[:readers]]
            for i, l in enumerate(ls):
                t1 = time.time()
                h, shape, self.off[l] = todo[i].result()
                wait += time.time() - t1
                todo[i] = None  # a layer is 2.2 GB
                if i + readers < len(ls):
                    todo.append(ex.submit(read, ls[i + readers]))
                spec = ttnn.TensorSpec(ttnn.Shape([1, *shape[1:]]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, buffer_type=ttnn.BufferType.DRAM)
                self.buf[l] = ttnn.allocate_tensor_on_device(spec, self.m)
                ttnn.copy_host_to_device_tensor(h, self.buf[l])
                ttnn.synchronize_device(self.m)
                del h
                if i % 6 == 5 or i + 1 == len(ls):
                    print(f"weights: {i + 1} of {len(ls)} layers on the devices after {time.time() - t0:.0f} s, {wait:.0f} s of them waiting for the files", flush=True)
        for d in sorted(set(opened.values())):
            print(f"weights: experts {I.RECIPE or 'plain'} (HY41_EXPERTS={I.ASKED or 'not set'}), {sum(v == d for v in opened.values())} images opened in {d}", flush=True)
        return self

    def embedding(self):
        if self.emb is None:
            e = self.ck.raw("model.embed_tokens.weight")  # bf16 in the checkpoint: no conversion
            self.emb = self._up(e.view(torch.int16).numpy().reshape(1, 1, -1, 3072).view(np.int32), False)
        return self.emb
