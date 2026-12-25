"""Test all modes on the local model's actual output embedding and random activations."""

import json, os, statistics
from pathlib import Path
import torch
from safetensors import safe_open
from predict import Predict
from moe import unpack, fake_q


def latency(fn):
    for _ in range(3):
        fn()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(32):
            _held = fn()
    for _ in range(3):
        graph.replay()
    values = []
    for _ in range(8):
        a, b = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        a.record()
        for _ in range(4):
            graph.replay()
        b.record()
        b.synchronize()
        values.append(a.elapsed_time(b) * 1000 / 128)
    return round(statistics.median(values), 2)


@torch.inference_mode()
def run():
    torch.manual_seed(8058)
    model = Path(os.environ["FC_HOME"]) / "serving-new"
    index = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    name = next(k for k in index if k.endswith("lm_head.weight"))
    with safe_open(model / index[name], framework="pt", device="cpu") as f:
        w = f.get_tensor(name).cuda()
    print(name, w.shape, w.dtype)
    for n in (32768, 110592, 163840, 248320):
        if n > w.shape[0]:
            continue
        rows = torch.randperm(w.shape[0], device="cuda")[:n].contiguous()
        z = Predict(w, rows)
        x = torch.randn(1, 2048, device="cuda", dtype=torch.bfloat16)
        y = torch.empty(n, device="cuda", dtype=torch.float32)
        # A fused reciprocal may round a half-integer the other way. Check
        # quantization to half a step, then verify every output against its
        # actual quantized input with a strict independent FP32 matvec.
        info = []
        z.run(x, 2, inspect=info)
        quant, scale = info
        real = (quant * scale).view(-1)
        assert torch.all((real.view(64, 32) - x.float().view(64, 32)).abs() <= 0.5001 * scale + 1e-7)
        sim = fake_q(x).view(-1)
        print("activation rounding differences > 1e-6", int(((sim - real).abs() > 1e-6).sum()))
        expected = torch.cat(
            [
                unpack(z.q[i : i + 4096].unsqueeze(0), z.s[i : i + 4096].unsqueeze(0))[0] @ real
                for i in range(0, n, 4096)
            ]
        )
        for nr in (1, 2, 4):
            got = z.run(x, nr, y)
            torch.testing.assert_close(y, expected, atol=5e-5, rtol=0.0005)
            if z.refine:
                # Independently reconstruct the bucket winners, then score with
                # the original matrix and BF16 rounding at the output.
                span = 256 * nr
                padded = torch.nn.functional.pad(y, (0, (-n) % span), value=-torch.inf).view(-1, span)
                cols = padded.argmax(-1)
                candidates = rows[torch.arange(len(cols), device="cuda") * span + cols]
                logits = (w[candidates].float() * x.float()).sum(-1).bfloat16()
                assert got.item() == candidates[logits.argmax()].item()
            else:
                assert got.item() == rows[expected.argmax()].item()
            us = latency(lambda: z.run(x, nr))
            print("predict", n, "nr", nr, "us", us, "GB/s", round(1152 * n / (us * 1000)))
        # Ensure the reduction selects the smallest row on tied scores.
        assert z.run(x.zero_(), 2).item() == rows[0].item()


if __name__ == "__main__":
    run()
