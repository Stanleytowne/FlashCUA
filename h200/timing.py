"""Diagnostic trace for host steps and device-side graph replay.

Enable only for short diagnostics. Each boundary adds a small kernel.
"""

import ctypes
import os
from pathlib import Path
import time
import torch


class Timeline:
    def __init__(self):
        self.lib = ctypes.CDLL(str(Path(os.environ["FC_HOME"]) / "bin/timing.so"))
        self.lib.stamp.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        self.buf = torch.empty((8192, 3), device="cuda", dtype=torch.int64)
        self.entries = []
        self.active = False
        old = torch.cuda.CUDAGraph.replay
        graphs = {}

        def replay(g, *args, **kwargs):
            if not self.active:
                return old(g, *args, **kwargs)
            idx = graphs.setdefault(id(g), len(graphs))
            self.add("g" + str(idx))
            out = old(g, *args, **kwargs)
            self.add("e")
            return out

        torch.cuda.CUDAGraph.replay = replay

    def begin(self):
        self.active = True
        self.entries.clear()
        self.add("begin")

    def add(self, label):
        n = len(self.entries)
        if n >= self.buf.shape[0]:
            return
        self.entries.append((time.perf_counter_ns(), label))
        err = self.lib.stamp(torch.cuda.current_stream().cuda_stream, self.buf.data_ptr() + 24 * n)
        if err:
            raise RuntimeError(err)

    def end(self, request_id):
        self.active = False
        self.add("done")
        data = self.buf[: len(self.entries)].cpu().tolist()
        t0 = self.entries[0][0]
        g0 = data[0][0]
        rows = [
            (
                label,
                round((stamp - t0) / 1e6, 3),
                round((start - g0) / 1e6, 3),
                round(cycles * 1000 / (end - start)),
            )
            for (stamp, label), (start, end, cycles) in zip(self.entries, data)
        ]
        print("FC: timeline", request_id, rows, flush=True)
