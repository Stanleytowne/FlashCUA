"""Test warp-level paged attention including masked causal positions."""

from paged import launch
import torch

from experts_test import elapsed, rel
from qsa_test import sample


def reference(inputs, options):
    q, k, v, indices, table, req, _ = inputs
    out = torch.zeros_like(q)
    gate = options["output_gate"]
    for i, at in enumerate(options["positions"].tolist()):
        if at < 0 or req[i] != 0:
            continue
        n = at + 1
        blocks = indices[i, : min(n // 4, 512)].long()
        blocks = blocks[blocks >= 0]
        pos = torch.cat(
            (
                (blocks[:, None] * 4 + torch.arange(4, device="cuda")).flatten(),
                torch.arange(n - n % 4, n, device="cuda"),
            )
        )
        if not pos.numel():
            continue
        p = table[0, pos // k.shape[1]]
        off = pos % k.shape[1]
        keys = k[p, off].float()
        vals = v[p, off].float()
        scores = torch.einsum(
            "nad,bad->abn", keys, q[i].float().reshape(2, 8, 256).transpose(0, 1)
        )
        prob = (scores / 16).softmax(-1)
        z = torch.einsum("abn,nad->abd", prob, vals).reshape(16, 256)
        out[i] = (z.bfloat16().float() * gate[i].float().sigmoid()).bfloat16()
    return out


@torch.inference_mode()
def main():
    from vllm.models.qwen4_exp.nvidia.ops import qsa

    torch.manual_seed(146)
    for t, length, ordered, page in [
        (17, 2452, False, 1088),
        (41, 16272, True, 1088),
        (1025, 16384, False, 1088),
        (1526, 2614, False, 1088),
        (1025, 8192, True, 1088),
        (41, 3207, False, 1600),
        (41, 3335, False, 1664),
        (1014, 2614, False, 1600),
        (950, 2614, False, 1664),
        (1025, 16384, False, 1600),
        (1025, 16384, False, 1664),
    ]:
        inputs, opt = sample(t, length, ordered, page)
        q, k, v, ids, table, req, _ = inputs
        k, v = torch.stack((k, v), -2).unbind(-2)
        inputs = (q, k, v, *inputs[3:])
        pos, gate = opt["positions"], opt["output_gate"]
        if t < 100:
            pos[:9] = torch.tensor([-1, 0, 1, 2, 3, 4, 6, 7, 8], device="cuda")
            ids[:9, :] = -1
            ids[:9, :2] = torch.tensor([0, 1], device="cuda")
            req[10] = -1
            ids[11, 2] = -1
            ref = reference(inputs, opt)
        else:
            ref = qsa.qsa_sparse_paged_attention(*inputs, **opt)
        out = torch.empty_like(q)

        def run(warps):
            return launch(q, k, v, ids, table, req, pos, gate, out, warps)

        for w in (1, 2, 4, 11):
            diff = rel(run(w), ref)
            print("warp sparse", t, w, round(diff, 6))
            assert diff < 0.008
            if w == 1:
                standard = out.clone()
            else:
                assert torch.equal(out, standard)
            if t < 100:
                # Exercise nontrivial page/head/query strides.
                partial = torch.empty(t, 20, 256, device=q.device, dtype=q.dtype)
                pair = torch.stack((k, v), dim=-2)
                kk, vv = pair.unbind(-2)
                qq = partial[:, :16]
                qq.copy_(q)
                op = torch.empty_like(partial)[:, :16]
                alt = launch(qq, kk, vv, ids, table, req, pos, gate, op, w)
                assert torch.equal(alt, out)
        if t < 100:
            assert torch.equal(out[0], ref[0]) and torch.equal(out[10], ref[10])
        else:

            def time(f):
                return round(elapsed([f] * 3, repeat=8), 2)

            print(
                "triton, warp us",
                page,
                t,
                length,
                time(lambda: qsa.qsa_sparse_paged_attention(*inputs, **opt)),
                [time(lambda: run(w)) for w in (1, 2, 4, 11)],
            )


if __name__ == "__main__":
    with torch.cuda.stream(torch.cuda.Stream()):
        main()
