"""Check CUDA visibility, model compatibility and isolated package paths."""

import os
import torch

assert torch.cuda.device_count() == 1
dev = torch.cuda.get_device_properties(0)
assert str(dev.uuid) == os.environ["CUDA_VISIBLE_DEVICES"][4:], dev
print(dev, torch.__version__)
from transformers import Qwen4MoeConfig
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeForConditionalGeneration

print(Qwen4MoeConfig.from_pretrained(os.path.join(os.environ["FC_HOME"], "serving-new")).architectures)
import vllm

print(vllm.__version__)
from vllm import LLM, SamplingParams
from vllm.models.qwen4_exp.nvidia.model import Qwen4ExpForConditionalGeneration

print(
    "imports",
    Qwen4MoeForConditionalGeneration.__name__,
    LLM.__name__,
    SamplingParams.__name__,
    Qwen4ExpForConditionalGeneration.__name__,
)
print("ready", torch.cuda.mem_get_info())
