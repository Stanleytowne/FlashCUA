"""Opt-in hooks for the isolated Hopper bench, installed before loading weights."""

import os


def install():
    if os.getenv("FC_GREEDY") == "1":
        assert os.getenv("VLLM_GREEDY_VERIFY", "0") == "0"
        from greedy import install_greedy

        install_greedy()
    if os.getenv("FC_DECODE") == "1":
        from decode import install_decode

        install_decode()
        if os.getenv("FC_META") == "1":
            from metadata import install_metadata

            install_metadata()
    if os.getenv("FC_HC") is not None:
        install_hc()
    if os.getenv("FC_DRAFT_ROWS"):
        install_vocab()
    if os.getenv("FC_S8") == "1":
        assert os.getenv("VLLM_Q4_FP8_DENSE", "0") == "0"
        install_skinny()
    if os.getenv("FC_W4") == "1":
        install_moe()


def install_moe():
    import torch
    from vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method import (
        UnquantizedFusedMoEMethod,
    )
    from vllm.models.qwen4_exp.nvidia.model import Qwen4ExpSparseMoeBlock
    from moe import Bank, pack
    from router import route
    from vllm.utils.torch_utils import current_stream

    prev_process = UnquantizedFusedMoEMethod.process_weights_after_loading
    prev_forward = Qwen4ExpSparseMoeBlock.forward
    mode = int(os.getenv("FC_MOE_MODE", "1"))
    max_t = int(os.getenv("FC_MOE_LIMIT", "10"))
    counter = [0, 0]
    routing = os.getenv("FC_ROUTE", "overlap")
    assert routing in ("torch", "overlap", "fused", "serial")

    def process(self, layer):
        if tuple(layer.w13_weight.shape) == (256, 1024, 2048) and tuple(layer.w2_weight.shape) == (
            256,
            2048,
            512,
        ):
            if not hasattr(layer, "fc_bank"):
                # Round the large prefill bank to the same W4 values used for decode.
                layer.fc_bank = Bank(
                    layer.w13_weight.data,
                    layer.w2_weight.data,
                    update=os.getenv("FC_W4_PREFILL", "1") == "1",
                )
                counter[0] += 1
                if counter[0] in [1, 40, 41]:
                    print(
                        "FC: packed routed experts",
                        counter[0],
                        "memory",
                        torch.cuda.memory_allocated() / 1e9,
                    )
        return prev_process(self, layer)

    def forward(self, hidden_states, already_sequence_parallel=False):
        if not self.defer_shared_add or not 0 < hidden_states.shape[0] <= max_t:
            return prev_forward(self, hidden_states, already_sequence_parallel)
        from vllm.models.qwen4_exp.nvidia.model import GatedSharedMoEOutput

        bank = self.experts.routed_experts.fc_bank
        x = hidden_states.contiguous()
        if routing == "torch":
            logits, _ = self.gate(x)
            v, ids = logits.float().topk(8, dim=1)
            routed = bank.run(x, ids.int(), v.softmax(1), mode)
            shared, shared_gate = self._ungated_shared_expert(x)
            return GatedSharedMoEOutput(routed, shared, shared_gate)
        mlp = self.shared_expert
        if not hasattr(bank, "gate"):
            # Pack once during the eager profile, before capturing CUDA graphs.
            bank.gate = torch.cat((self.gate.weight, mlp.expert_gate.weight)).bfloat16().contiguous()
            if routing == "fused":
                for i, w in enumerate((mlp.gate_up_proj.weight, mlp.down_proj.weight), 1):
                    q, s = pack(w.unsqueeze(0), update=True)
                    for name, extra in [("w" + str(i), q), ("s" + str(i), s)]:
                        setattr(bank, name, torch.cat((getattr(bank, name), extra)))
                bank.r = 9
        if routing == "fused":
            ids, p, _, _ = route(x, bank.gate, 9)
            return bank.run(x, ids, p, mode)
        stream = self._shared_stream if routing == "overlap" else None

        def shared_forward(x):
            u, _ = mlp.gate_up_proj(x)
            return mlp.down_proj(mlp.act_fn(u))[0]

        if stream is not None:
            main = current_stream()
            begin, end = self._shared_events
            begin.record(main)
            with torch.cuda.stream(stream):
                begin.wait(stream)
                shared = shared_forward(x)
                end.record(stream)
        else:
            shared = shared_forward(x)
        ids, p, shared_gate, _ = route(x, bank.gate)
        routed = bank.run(x, ids, p, mode)
        if stream is not None:
            end.wait(main)
        if counter[1] == 0:
            print("FC: using SM90 W4A8, tokens", x.shape[0], routing, stream is not None)
            counter[1] += 1
        return GatedSharedMoEOutput(routed, shared, shared_gate)

    UnquantizedFusedMoEMethod.process_weights_after_loading = process
    Qwen4ExpSparseMoeBlock.forward = forward


def install_skinny():
    """Pack the large recurrent and full-attention projections. Keep BF16 prefill."""
    import torch
    from collections import Counter
    from skinny import Weights
    from vllm.models.qwen4_exp.nvidia.low_latency_gemm import _Qwen4ExpLowLatencyApply

    prev = _Qwen4ExpLowLatencyApply.apply
    counts = Counter()
    selected = {(12288, 2048): 1, (9856, 2048): 1, (2048, 4096): 2}
    if os.getenv("FC_SHARED_S8") == "1":
        selected[(1024, 2048)] = 2

    def apply(self, layer, x, bias=None):
        shape = tuple(layer.weight.shape)
        if shape in selected and bias is None and x.ndim == 2 and 1 <= x.shape[0] <= 8:
            if not hasattr(layer, "fc_s8"):
                if torch.cuda.is_current_stream_capturing():
                    raise RuntimeError(f"missing eager S8 warm-up for {shape}")
                layer.fc_s8 = Weights(layer.weight)
                counts[shape] += 1
                if counts[shape] in (1, 10, 30, 40, 41):
                    print("FC: skinny", shape, counts[shape], getattr(layer, "prefix", None))
            return layer.fc_s8.run(x.contiguous(), selected[shape])
        return prev(self, layer, x, bias)

    _Qwen4ExpLowLatencyApply.apply = apply


def install_vocab():
    """Keep common English/code, CJK and specials in the *draft* only."""
    import torch
    from vllm.models.qwen4_exp.nvidia.mtp import Qwen4ExpMTP, quantized_lm_head_rows, greedy_argmax

    ranges = [tuple(map(int, part.split(":"))) for part in os.environ["FC_DRAFT_ROWS"].split(",")]
    old_get = Qwen4ExpMTP.get_top_tokens

    def make(self, lm_head, quantization):
        total = lm_head.weight.shape[0]
        device = lm_head.weight.device
        prev = 0
        for lo, hi in ranges:
            if not prev <= lo < hi <= total - 384:
                raise ValueError(ranges)
            prev = hi
        self.fc_rows = torch.cat(
            [
                torch.arange(lo, hi, device=device, dtype=torch.long)
                for lo, hi in ranges + [(total - 384, total)]
            ]
        )
        assert self.fc_rows.numel() % 128 == 0
        self.draft_vocab = self.fc_rows.numel() - 384
        if os.getenv("FC_PREDICT"):
            from predict import Predict

            self.fc_nr = int(os.environ["FC_PREDICT"])
            self.fc_predict = Predict(lm_head.weight, self.fc_rows)
            print("FC: W4 draft predictor", self.fc_nr, flush=True)
        else:
            self.draft_head = quantized_lm_head_rows(lm_head, quantization, self.fc_rows)
        print("FC: MTP draft rows", ranges, "plus 384 special IDs")

    def top(self, hidden_states):
        if not hasattr(self, "fc_rows"):
            return old_get(self, hidden_states)
        if hasattr(self, "fc_predict"):
            if hidden_states.shape == (1, 2048):
                return self.fc_predict.run(hidden_states.contiguous(), self.fc_nr)
            return old_get(self, hidden_states)
        head = self.draft_head
        ids = greedy_argmax(head.quant_method.apply(head, hidden_states))
        return self.fc_rows.index_select(0, ids.view(-1)).view_as(ids).to(ids.dtype)

    Qwen4ExpMTP.set_draft_vocabulary = make
    Qwen4ExpMTP.get_top_tokens = top


def install_hc():
    from vllm.models.qwen4_exp.nvidia.hyperconnection import GatedResidual
    from vllm.models.qwen4_exp.nvidia.ops.hc import hc_combine_norm, _split_block_output
    from hc import hyper

    orig = GatedResidual.combine_and_mix
    mode = int(os.environ["FC_HC"])
    assert 0 <= mode <= 3
    active = set()

    def combine_and_mix(self, hidden_states, prev_block_output, prev_injection):
        if not self.use_combine or not 1 <= hidden_states.shape[0] <= 5:
            return orig(self, hidden_states, prev_block_output, prev_injection)
        x = hidden_states
        norm = self.hc_norm.weight
        eps = self.config.rms_norm_eps
        down = self.input_mix_weight_down_block_inject.weight
        up = self.input_mix_weight_up.weight
        if x.shape[0] not in active:
            active.add(x.shape[0])
            print("FC: cooperative hyperconnection", mode, x.shape, norm.shape, down.shape, up.shape)
        if mode < 2:
            z, shared, gate, _ = _split_block_output(prev_block_output)
            return hyper(x, z, prev_injection, shared, gate, norm, down, up, mode, eps)
        res, xn = hc_combine_norm(x, prev_block_output, prev_injection, norm, eps, self.hc_count)
        return hyper(res, None, None, None, None, norm, down, up, mode, eps, xn)

    GatedResidual.combine_and_mix = combine_and_mix
