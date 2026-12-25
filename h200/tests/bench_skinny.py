import torch
import statistics
from skinny import Weights, symmetric


def bench(fn, items):
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for item in items:
            _held = fn(item)
    for _ in range(5):
        graph.replay()
    times = []
    for _ in range(8):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(6):
            graph.replay()
        b.record()
        b.synchronize()
        times.append(a.elapsed_time(b) * 1000 / (6 * len(items)))
    return round(statistics.median(times), 2)


@torch.inference_mode()
def main():
    torch.manual_seed(969)
    torch.set_default_device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    for n, k in [(12288, 2048), (9856, 2048), (2048, 4096), (1024, 2048)]:
        w = (torch.randn(n, k) * 0.022).bfloat16()
        q, s = symmetric(w)
        copies = max(8, (120 << 20) // (n * k))
        ws = [Weights(w) for _ in range(copies)]
        full = [w.clone() for _ in range(copies)]
        for t in (1, 3, 4, 5, 8):
            x = torch.randn(t, k, dtype=torch.bfloat16)
            xq, xs = symmetric(x)
            ref = (xq * xs).view(t, k) @ (q * s).view(n, k).T
            original = x.float() @ w.float().T
            cos = lambda a, b: torch.nn.functional.cosine_similarity(
                a.flatten(), b.flatten(), dim=0
            ).item()
            times = []
            for mode in range(6):
                out = ws[0].run(x, mode).float()
                rel = (out - ref).norm() / ref.norm()
                assert rel < 0.004, (n, k, t, rel, out[:2, :4], ref[:2, :4])
                times.append(bench(lambda a: a.run(x, mode), ws))
            bf = bench(lambda a: x @ a.T, full)
            print(
                (n, k, t),
                "cos",
                round(cos(out, original), 7),
                "best",
                times.index(min(times)),
                "us",
                times,
                "bf16",
                bf,
            )


if __name__ == "__main__":
    main()
