import torch
import torch.nn.functional as F
from hc import Cluster, hyper
from bench_skinny import bench


@torch.inference_mode()
def main():
    torch.manual_seed(287)
    torch.set_default_device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False

    def rand(*sz):
        return torch.randn(*sz, dtype=torch.bfloat16)

    d = rand(272, 8192) * 0.02
    u = rand(8192, 256) * 0.04
    copies = [(d.clone(), u.clone()) for _ in range(18)]
    weights = [Cluster(*z) for z in copies]
    for t in [1, 2, 3, 4, 5, 8]:
        x = rand(t, 8192)
        q = (x.float() @ d.float().T).bfloat16()
        low = F.silu(q[:, :256].float() * 0.25).bfloat16()
        gate = (low.float() @ u.float().T).bfloat16().float().sigmoid()
        out = (x.float() * gate).view(t, 4, 2048).mean(1).bfloat16()
        times = []
        for mode in range(6):
            y, inj, z = weights[0].run(x, mode)
            torch.testing.assert_close(inj, q[:, 256:260], atol=0.05, rtol=0.02)
            torch.testing.assert_close(z, low, atol=0.015, rtol=0.02)
            assert F.cosine_similarity(y.float().flatten(), out.float().flatten(), dim=0) > 0.99998
            times.append(bench(lambda c: c.run(x, mode), weights))
        print("BF16 cluster", t, "us", times, "best", times.index(min(times)), min(times))
        if t <= 5:
            norm = rand(8192)
            print(
                "cooperative",
                t,
                bench(lambda w: hyper(x, None, None, None, None, norm, *w, 3, xn=x), copies),
            )


if __name__ == "__main__":
    main()
