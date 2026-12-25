"""Opt-in numerical diagnostics for TP=1, never used in timed or app runs.

Compare each candidate proposal against the verifier distribution at identical
prefixes. The overlap is the conditional acceptance probability for one draft.
This diagnostic does not estimate the speed or full trajectory of a new policy.
Only print aggregate numbers. No text, IDs or individual activations are saved.
"""

import os


def install():
    import torch
    from vllm.v1.worker.gpu.spec_decode.rejection_sampler import RejectionSampler
    from head import quality

    assert os.getenv("FC_MEASURE") == "1" and os.getenv("FC_STEPS") == "1"
    verify = RejectionSampler._verify
    ts = (0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.0, 1.1, 1.20)
    ks = (1, 4, 8, 12, 20, 32, 64, 0)

    @torch.inference_mode()
    def checked(self, logits, draft_logits, *args, **kwargs):
        results = verify(self, logits, draft_logits, *args, **kwargs)
        target, _, taken = results
        k = self.num_speculative_steps
        if (
            draft_logits is None
            or len(target) != k + 1
            or torch.cuda.is_current_stream_capturing()
        ):
            return results
        if not hasattr(self, "fc_sums"):
            print(
                "SM120 comparison grid", ks, ts, draft_logits.values.shape, target.shape
            )
            self.fc_sums = torch.zeros((k, len(ks), len(ts)), device=target.device)
            self.fc_counts = torch.zeros(k, device=target.device)
            self.fc_saturate = torch.zeros(k, device=target.device)
            self.fc_idx = 0
            quality(False)
        self.fc_idx += 1
        # Only prefixes up through the first rejected proposal actually occurred.
        usable = torch.arange(k, device=target.device) < taken[0]
        d = draft_logits.values[0, :k].float()
        p = target[:k].float().softmax(1)
        val, ids = d.topk(max(ks), dim=1)
        p_at = p.gather(1, ids)
        self.fc_saturate.add_(p_at.sum(1) * usable)
        self.fc_counts.add_(usable)
        for i, t in enumerate(ts):
            for j, top in enumerate(ks):
                if top:
                    pr = (val[:, :top] / t).softmax(1)
                    score = torch.minimum(pr, p_at[:, :top]).sum(1)
                else:
                    score = torch.minimum((d / t).softmax(1), p).sum(1)
                self.fc_sums[:, j, i].add_(score * usable)
        if self.fc_idx in (10, 50, 150, 300, 500, 750) or self.fc_idx % 500 == 0:
            n = self.fc_counts.sum().item()
            flat = self.fc_sums.sum(0) / n
            print(
                "SM120 overlap",
                self.fc_idx,
                int(n),
                "coverage",
                round(float(self.fc_saturate.sum()) / n, 6),
            )
            print(
                "SM120 temperatures", [[round(z, 6) for z in v] for v in flat.tolist()]
            )
            by_step = self.fc_sums[:, -1] / self.fc_counts.clamp_min(1)[:, None]
            print(
                "SM120 position", [[round(z, 5) for z in v] for v in by_step.tolist()]
            )
            quality()
        return results

    RejectionSampler._verify = checked
