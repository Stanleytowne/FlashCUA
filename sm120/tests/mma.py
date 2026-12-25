"""Check native NVFP4 fragment order, quadrant mapping and all 16-wide scales."""

import ctypes as C
from pathlib import Path
import os
import torch
from torch import uint8 as u8


def dequant(a, s):
    table = torch.tensor(
        [0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6],
        device=a.device,
    )
    q = torch.stack([a & 15, a >> 4], dim=-1).flatten(-2)
    return (
        table[q.long()].unflatten(-1, (-1, 16))
        * s.view(torch.float8_e4m3fn).float().unsqueeze(-1)
    ).flatten(-2)


def main():
    torch.manual_seed(57)
    torch.backends.cuda.matmul.allow_tf32 = False
    run = C.CDLL(str(Path(os.environ["FC_HOME"]) / "bin/unit.so")).test
    run.argtypes = [C.c_void_p] * 7 + [C.c_int]
    stream = torch.cuda.current_stream().cuda_stream
    for k in [64, 128, 512, 2048]:
        for flat in [True, False]:

            def mat(n):
                a = torch.randint(256, (n, k // 2), device="cuda", dtype=u8)
                s = torch.randint(35, 76, (n, k // 16), device="cuda", dtype=u8)
                if flat:
                    s.fill_(56)
                return a, s

            a, sa = mat(16)
            b, sb = mat(8)
            p = torch.empty((k // 64, 576), device="cuda", dtype=u8)
            d = torch.empty((16, 8), device="cuda")
            assert run(stream, *(x.data_ptr() for x in [a, sa, p, b, sb, d]), k) == 0
            ref = dequant(a, sa) @ dequant(b, sb).T
            diff = float((d - ref).abs().max())
            print(
                k,
                flat,
                "max abs",
                diff,
                "relative",
                float((d - ref).norm() / ref.norm()),
            )
            torch.testing.assert_close(d, ref, rtol=3e-4, atol=0.005)


if __name__ == "__main__":
    main()
