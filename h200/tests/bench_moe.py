import statistics
import torch
from moe import Bank, unpack, fake_q
import torch.nn.functional as F


@torch.inference_mode()
def main():
    torch.manual_seed(144)
    torch.set_default_device("cuda")
    E = 256
    gu = torch.randn(E, 1024, 2048, dtype=torch.bfloat16) * 0.03
    down = torch.randn(E, 2048, 512, dtype=torch.bfloat16) * 0.02
    for r in (8, 9):
        bank = Bank(gu, down, r)
        for t in (1, 3, 5, 8):
            x = torch.randn(t, 2048, dtype=torch.bfloat16)
            ids = torch.rand(t, E).topk(r).indices.int()
            p = torch.softmax(torch.randn(t, r), -1)

            def ref(g, u, x, quant):
                a = (g @ x[:, None, :, None]).squeeze(-1)
                gate, value = a.chunk(2, -1)
                inter = F.silu(gate) * value
                z = (u @ (fake_q(inter) if quant else inter).unsqueeze(-1)).squeeze(-1)
                return (z * p.unsqueeze(-1)).sum(1)

            w1 = unpack(bank.w1[ids.flatten()], bank.s1[ids.flatten()]).view(t, r, 1024, 2048)
            w2 = unpack(bank.w2[ids.flatten()], bank.s2[ids.flatten()]).view(t, r, 2048, 512)
            target = ref(w1, w2, fake_q(x), True)
            bf = ref(gu[ids].float(), down[ids].float(), x.float(), False)
            y = bank.run(x, ids, p).float()
            cos = lambda a, b: F.cosine_similarity(a.flatten(), b.flatten(), dim=0).item()
            print(
                "test",
                t,
                r,
                "quant-reference",
                cos(y, target),
                "unquantized",
                cos(y, bf),
                "rel",
                (y - target).norm().item() / target.norm().item(),
            )
            assert cos(y, target) > 0.9998
            for mode in [0, 1, 2, 3]:
                assert torch.equal(bank.run(x, ids, p, mode).float(), y)
            if r != 8:
                continue
            routes = [torch.rand(t, E).topk(r).indices.int() for _ in range(24)]
            for mode in (0, 1, 2, 3):
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    for indices in routes:
                        _held = bank.run(x, indices, p, mode)
                for _ in range(3):
                    graph.replay()
                times = []
                for _ in range(10):
                    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    a.record()
                    for _ in range(4):
                        graph.replay()
                    b.record()
                    b.synchronize()
                    times.append(a.elapsed_time(b) * 1e3 / (len(routes) * 4))
                us = statistics.median(times)
                print(
                    "mode",
                    mode,
                    "t",
                    t,
                    "us",
                    round(us, 2),
                    "GB/s",
                    round(t * r * 3145728 * 0.5625 / us / 1000),
                    "40 layers (ms)",
                    round(us * 0.04, 3),
                )


if __name__ == "__main__":
    main()
