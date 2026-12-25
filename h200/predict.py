"""W4A8 draft predictor. The target head still scores the entire vocabulary."""

import ctypes as ct
import os
from pathlib import Path
import torch
from moe import pack


class Predict:
    def __init__(self, weight, rows):
        n = rows.numel()
        assert weight.ndim == 2 and weight.shape[1] == 2048 and weight.is_cuda
        assert (
            rows.dtype == torch.long
            and rows.device == weight.device
            and rows.shape == (n,)
            and rows.is_contiguous()
        )
        assert n % 128 == 0 and 0 < n <= 262144
        self.rows = rows
        self.refine = os.environ.get("FC_RERANK") == "1"
        if self.refine:
            assert weight.dtype == torch.bfloat16 and weight.is_contiguous()
            self.full = weight
            self.rerank = ct.CDLL(str(Path(os.environ["FC_HOME"]) / "bin/rerank.so"))
            self.rerank.rerank.argtypes = [ct.c_void_p, ct.c_int] + [ct.c_void_p] * 6
            print("FC: BF16 re-ranking of W4 draft candidates", flush=True)
        self.q = torch.empty((n, 1024), dtype=torch.uint8, device=weight.device)
        self.s = torch.empty((n, 64), dtype=torch.float16, device=weight.device)
        for i in range(0, n, 4096):
            w = weight.index_select(0, rows[i : i + 4096])
            q, s = pack(w.unsqueeze(0))
            self.q[i : i + 4096].copy_(q[0])
            self.s[i : i + 4096].copy_(s[0])
        self.lib = ct.CDLL(str(Path(os.environ["FC_HOME"]) / "bin/predict.so"))
        self.lib.predict.argtypes = [ct.c_void_p, ct.c_int, ct.c_int, ct.c_void_p]

    def run(self, x, nr=2, scores=None, inspect=None):
        n = self.rows.numel()
        assert (
            x.shape == (1, 2048)
            and x.is_contiguous()
            and x.dtype == torch.bfloat16
            and x.device == self.rows.device
        )
        if scores is not None:
            assert (
                scores.dtype == torch.float32
                and scores.numel() == n
                and scores.device == x.device
                and scores.is_contiguous()
            )
        ids = x.new_empty((1,), dtype=torch.int64)
        ptrs = (
            x,
            self.q,
            self.s,
            self.rows,
            x.new_empty(2048, dtype=torch.int8),
            x.new_empty(64 * 2, dtype=torch.int32),
            x.new_empty(n, dtype=torch.int64),
            x.new_empty((n + 255) // 256, dtype=torch.int64),
            ids,
            scores,
        )
        args = (ct.c_void_p * len(ptrs))(*(v.data_ptr() if v is not None else 0 for v in ptrs))
        err = self.lib.predict(torch.cuda.current_stream().cuda_stream, n, nr, ct.byref(args))
        if err:
            raise RuntimeError(f"Predict kernel returned {err}")
        if self.refine:
            blocks = (n // nr + 255) // 256
            rc = self.rerank.rerank(
                torch.cuda.current_stream().cuda_stream,
                blocks,
                x.data_ptr(),
                self.full.data_ptr(),
                self.rows.data_ptr(),
                ptrs[7].data_ptr(),
                ptrs[6].data_ptr(),
                ids.data_ptr(),
            )
            if rc:
                raise RuntimeError(f"Reranking returned {rc}")
        if inspect is not None:
            # Interleave low/high nibble lanes to recover the actual q8 inputs.
            quant = ptrs[4].view(64, 2, 4, 4).transpose(1, 2).reshape(64, 32)
            scale = ptrs[5].view(torch.float32).view(64, 2)[:, 0:1]
            inspect.extend((quant, scale))
        return ids
