"""Optional per-row quantization for the large language-model prompt GEMMs.

Small decode matrices continue to use the selected narrow projection. No
training, changes to checkpoint files, token IDs, pixels, or prompt lengths.
"""

import os
import torch


def quant(x, method):
    from vllm import _custom_ops as ops

    if method == "fp8":
        return ops.scaled_fp8_quant(x, use_per_token_if_dynamic=True)
    if method == "int8":
        q, s, z = ops.scaled_int8_quant(x)
        assert z is None
        return q, s
    raise ValueError(method)


class PromptProjection:
    def __init__(self, w, mode):
        assert w.is_contiguous() and w.dtype == torch.bfloat16 and w.is_cuda
        self.mode = mode
        self.weights, self.scales = quant(w, mode)

    def run(self, x):
        from vllm import _custom_ops as ops

        a, s = quant(x.contiguous(), self.mode)
        if self.mode == "int8":
            import prompt_mm

            # SM120's vLLM CUTLASS scaled_mm does not dispatch INT8.
            plan = 0 if self.weights.shape[0] == 2048 else 1
            return prompt_mm.run(a, self.weights, s, self.scales, plan)
        return ops.cutlass_scaled_mm(a, self.weights.T, s, self.scales, x.dtype)


def install():
    from vllm.models.qwen4_exp.nvidia.low_latency_gemm import _Qwen4ExpLowLatencyApply

    orig = _Qwen4ExpLowLatencyApply.apply
    mode = os.environ["FC_PROMPT_LINEAR"]
    shapes = {(12288, 2048), (9856, 2048), (2048, 4096)}
    seen = set()

    def apply(self, layer, x, bias=None):
        key = tuple(layer.weight.shape)
        if key in shapes and x.ndim == 2 and bias is None and x.shape[0] >= 128:
            if not hasattr(layer, "fc_prefill"):
                if torch.cuda.is_current_stream_capturing():
                    raise RuntimeError("missing prompt projection warmup")
                layer.fc_prefill = PromptProjection(layer.weight.data, mode)
                if key not in seen:
                    seen.add(key)
                    print("SM120: prompt linear", mode, key)
            return layer.fc_prefill.run(x)
        return orig(self, layer, x, bias)

    _Qwen4ExpLowLatencyApply.apply = apply
