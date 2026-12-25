import torch
import torch.nn.functional as F
from hc import hyper
from bench_skinny import bench


@torch.inference_mode()
def main():
    torch.manual_seed(403)
    torch.set_default_device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    rand = lambda *shape: torch.randn(*shape, dtype=torch.bfloat16)
    down = rand(272, 8192) * 0.02
    up = rand(8192, 256) * 0.04
    norm = rand(8192) * 0.08
    matrices = [(down.clone(), up.clone()) for _ in range(18)]
    for t in (1, 2, 3, 4, 5):
        x, z, s, g, i = rand(t, 8192), rand(t, 2048), rand(t, 2048), rand(t, 1), rand(t, 4)
        block = z.float() + s.float() * g.float().sigmoid()
        residual = (
            x.float().view(t, 4, 2048) + block[:, None, :] * 2 * (i.float() / 4).sigmoid()[:, :, None]
        ).bfloat16()
        rr = residual.float()
        xn = (
            (rr * torch.rsqrt(rr.square().mean(-1, True) + 1e-6)).flatten(1) * (1 + norm.float())
        ).bfloat16()
        q = (xn.float() @ down.float().T).bfloat16()
        low = F.silu(q[:, :256].float() / 4).bfloat16()
        sigmoid = (low.float() @ up.float().T).bfloat16().float().sigmoid()
        ref = (sigmoid * xn.float()).view(t, 4, 2048).mean(1).bfloat16()
        for mode in (0, 1, 2, 3):

            def fn(pair):
                return hyper(x, z, i, s, g, norm, *pair, mode, xn=xn if mode >= 2 else None)

            res, out, new = fn((down, up))
            if mode < 2:
                assert (res - residual.flatten(1)).float().abs().max() < 0.035
            cos = F.cosine_similarity(out.float().flatten(), ref.float().flatten(), dim=0).item()
            diff = (new - q[:, 256:260]).abs().max().item()
            assert cos > 0.9999 and diff < 0.06, (t, cos, diff)
            us = bench(fn, matrices)
            print("t", t, "mode", mode, "cos", round(cos, 7), "max injection error", diff, "us", us)


if __name__ == "__main__":
    main()
