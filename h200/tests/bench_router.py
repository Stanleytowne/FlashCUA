import statistics
import torch
from router import route


@torch.inference_mode()
def main():
    torch.manual_seed(541)
    torch.set_default_device("cuda")
    w = (torch.randn(257, 2048) * 0.025).bfloat16()
    for t in [1, 2, 3, 4, 5, 6, 7, 8, 9]:
        x = torch.randn(t, 2048, dtype=torch.bfloat16)
        ids, p, s, logits = route(x, w, 9)
        ref = (x.float() @ w.float().T).bfloat16()
        expect = logits.float().argsort(dim=-1, descending=True, stable=True)[:, :8]
        exp_p = torch.gather(logits.float(), 1, expect).softmax(dim=-1)
        assert torch.equal(expect.int(), ids[:, :8]) and torch.all(ids[:, 8] == 256)
        torch.testing.assert_close(p[:, :8], exp_p, atol=2e-6, rtol=1e-5)
        torch.testing.assert_close(p[:, 8:], s.float().sigmoid(), atol=2e-6, rtol=1e-5)
        assert (ref - torch.cat([logits, s], 1)).float().abs().max() < 0.02
        z = x.new_zeros((t, 256))
        assert torch.equal(route(x, None, 8, z)[0], torch.arange(8).expand(t, -1))
        weights = [w.clone() for _ in range(72)]
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for wi in weights:
                _held = route(x, wi, 9)
        for _ in range(4):
            graph.replay()
        times = []
        for _ in range(8):
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            for _ in range(5):
                graph.replay()
            b.record()
            b.synchronize()
            times.append(a.elapsed_time(b) * 1000 / 5 / len(weights))
        print(
            "t",
            t,
            "us",
            round(statistics.median(times), 2),
            "match",
            (ref[:, :256] == logits).float().mean().item(),
        )


if __name__ == "__main__":
    main()
