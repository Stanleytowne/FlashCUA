"""Install SM120-only, single-request decode kernels for the pinned vLLM build."""

import os


def install_experts():
    import torch
    from vllm.model_executor.layers.quantization.modelopt import ModelOptNvFp4FusedMoE
    from vllm.models.qwen4_exp.nvidia.model import (
        Qwen4ExpSparseMoeBlock,
        GatedSharedMoEOutput,
    )
    from vllm.utils.torch_utils import current_stream
    from experts import Bank
    from router import route

    load = ModelOptNvFp4FusedMoE.process_weights_after_loading
    stock = Qwen4ExpSparseMoeBlock.forward
    mode = int(os.getenv("FC_NV_MODE", "0"))
    tile = int(os.getenv("FC_FUSED_ROUTE", "-1"))
    shared_mode = int(os.getenv("FC_BF_SHARED", "0"))
    if shared_mode:
        from shared_mlp import Shared, SharedW8

        assert shared_mode in (1, 2, 3, 4)
    n = [0]
    seen = set()
    limit = int(os.getenv("FC_NV_LIMIT", "8"))
    assert 0 < limit <= 8

    draft_modes = [
        k
        for k in ("FC_DRAFT_W4", "FC_DRAFT_W8", "FC_DRAFT_NVFP4")
        if os.getenv(k) == "1"
    ]
    if len(draft_modes) > 1:
        raise ValueError(f"Choose one MTP projection mode, got {draft_modes}")
    if draft_modes:
        from vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method import (
            UnquantizedFusedMoEMethod,
        )

        draft_flag = draft_modes[0]
        if draft_flag == "FC_DRAFT_NVFP4":
            scheme = "NVFP4"
        elif draft_flag == "FC_DRAFT_W8":
            from draft8 import DraftBank

            scheme = "W8A8"
        else:
            from moe import Bank as DraftBank

            scheme = "W4A8"

        orig = UnquantizedFusedMoEMethod.process_weights_after_loading

        def prepare_draft(self, layer):
            if (
                layer.w13_weight.shape == (256, 1024, 2048)
                and layer.w2_weight.shape == (256, 2048, 512)
                and not hasattr(layer, "pro_draft")
                and not hasattr(layer, "pro_bank")
            ):
                if not str(layer.layer_name).startswith("mtp."):
                    raise ValueError(
                        f"Unexpected unquantized expert bank {layer.layer_name}"
                    )
                if draft_flag == "FC_DRAFT_NVFP4":
                    layer.pro_bank = Bank.from_bf16(
                        layer.w13_weight.data, layer.w2_weight.data
                    )
                else:
                    layer.pro_draft = DraftBank(
                        layer.w13_weight.data, layer.w2_weight.data
                    )
                print("SM120: MTP", scheme, "proposal experts", layer.layer_name)
            return orig(self, layer)

        UnquantizedFusedMoEMethod.process_weights_after_loading = prepare_draft

    def process(self, layer):
        if layer.w13_weight.shape == (256, 1024, 1024) and not hasattr(
            layer, "pro_bank"
        ):
            if self.per_token_activation or self.use_a16:
                raise ValueError("Expected the original NVFP4 activation scheme")
            layer.pro_bank = Bank.from_layer(layer)
            n[0] += 1
            if n[0] in (1, 20, 40):
                print(
                    "SM120: packed NVFP4 experts",
                    n[0],
                    round(torch.cuda.memory_allocated() / 1e9, 2),
                    "GB",
                )
        return load(self, layer)

    def forward(self, hidden_states, already_sequence_parallel=False):
        if not self.defer_shared_add or not 1 <= hidden_states.shape[0] <= limit:
            return stock(self, hidden_states, already_sequence_parallel)
        block = self.experts.routed_experts
        draft = getattr(block, "pro_draft", None)
        bank = getattr(block, "pro_bank", draft)
        if bank is None:
            return stock(self, hidden_states, already_sequence_parallel)
        mlp = self.shared_expert
        x = hidden_states.contiguous()
        if not hasattr(bank, "gate"):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("missing eager routing warmup")
            bank.gate = (
                torch.cat((self.gate.weight, mlp.expert_gate.weight))
                .bfloat16()
                .contiguous()
            )

        if shared_mode and not hasattr(bank, "pro_shared"):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("missing eager shared expert warmup")
            if (
                mlp.gate_up_proj.bias is not None
                or mlp.down_proj.bias is not None
                or type(mlp.act_fn).__name__ != "SiluAndMul"
            ):
                raise ValueError(f"unsupported shared expert {type(mlp.act_fn)}")
            shared_cls = SharedW8 if shared_mode in (3, 4) else Shared
            bank.pro_shared = shared_cls(
                mlp.gate_up_proj.weight.data, mlp.down_proj.weight.data
            )

        def shared_expert():
            if shared_mode:
                return bank.pro_shared.run(x)
            a, _ = mlp.gate_up_proj(x)
            return mlp.down_proj(mlp.act_fn(a))[0]

        stream = self._shared_stream if shared_mode not in (2, 4) else None
        if stream is not None:
            main = current_stream()
            begin, end = self._shared_events
            begin.record(main)
            with torch.cuda.stream(stream):
                begin.wait(stream)
                shared = shared_expert()
                end.record(stream)
        else:
            shared = shared_expert()
        if tile >= 0 and draft is None:
            routed, gate = bank.with_router(x, mode, tile)
        else:
            ids, pr, gate, _ = route(x, bank.gate)
            routed = (
                bank.run(x, ids, pr)
                if draft is not None
                else bank.invoke(x, ids, pr, mode)
            )
        if stream is not None:
            end.wait(main)
        if x.shape[0] not in seen:
            seen.add(x.shape[0])
            print(
                "SM120: native MMA + shared expert",
                x.shape[0],
                mode,
                stream is not None,
                "W8 shared" if shared_mode in (3, 4) else "BF16 shared",
                shared_mode,
            )
        return GatedSharedMoEOutput(routed, shared, gate)

    ModelOptNvFp4FusedMoE.process_weights_after_loading = process
    Qwen4ExpSparseMoeBlock.forward = forward


def install_cluster():
    """Use eight-CTA clusters for the 8192 to 256+4 projection."""
    import torch
    from vllm.models.qwen4_exp.nvidia.hyperconnection import GatedResidual
    from vllm.models.qwen4_exp.nvidia.ops.hc import (
        grouped_gemma_rmsnorm,
        hc_combine_norm,
    )

    mix8 = os.getenv("FC_MIX8")
    compressed = mix8 in ("1", "2", "3")
    grouped = mix8 in ("2", "3")
    bf16 = mix8 == "3"
    fuse_norm = compressed and os.getenv("FC_MIX8_FUSE") == "1"
    patch_final = compressed and os.getenv("FC_MIX8_FINAL", "1") == "1"
    if compressed:
        from fastmix import MixedCluster as Cluster
    else:
        from hc import Cluster

    orig = GatedResidual.combine_and_mix
    orig_mix = GatedResidual.mix
    mode = int(os.environ["FC_CLUSTER"])
    assert 0 <= mode <= 23
    seen = set()

    def _get_cluster(self):
        if not hasattr(self, "pro_cluster"):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("missing eager HC warmup")
            down = (
                self.input_mix_weight_down_block_inject.weight
                if self.use_combine
                else self.input_mix_weight_down.weight
            )
            self.pro_cluster = Cluster(
                down,
                self.input_mix_weight_up.weight,
                **({"grouped": grouped, "bf16": bf16} if compressed else {}),
            )
        return self.pro_cluster

    def combine_and_mix(self, hidden_states, prev_block_output, prev_injection):
        t = hidden_states.shape[0]
        if (not self.use_combine and not patch_final) or not 1 <= t <= 8:
            return orig(self, hidden_states, prev_block_output, prev_injection)
        cluster = _get_cluster(self)
        if fuse_norm:
            res, mixed, inject = cluster.combine_and_run(
                hidden_states,
                prev_block_output,
                prev_injection,
                self.hc_norm.weight,
                self.config.rms_norm_eps,
                mode,
            )
        else:
            res, xn = hc_combine_norm(
                hidden_states,
                prev_block_output,
                prev_injection,
                self.hc_norm.weight,
                self.config.rms_norm_eps,
                self.hc_count,
            )
            mixed, inject, _ = cluster.run(xn, mode)
        if (t, self.use_combine) not in seen:
            seen.add((t, self.use_combine))
            label = (
                "W8-BF16"
                if bf16
                else ("W8+BF16" if grouped else ("W8" if compressed else "BF16"))
            )
            if fuse_norm:
                label += "+fusedNorm"
            if not self.use_combine:
                label += "+final"
            print("SM120: cluster", label, t, mode)
        return res, mixed, (inject if self.use_combine else None)

    def mix(self, hidden_states):
        t = hidden_states.shape[0]
        if not patch_final or not 1 <= t <= 8:
            return orig_mix(self, hidden_states)
        cluster = _get_cluster(self)
        xn = grouped_gemma_rmsnorm(
            hidden_states,
            self.hc_norm.weight,
            self.config.rms_norm_eps,
            self.hc_count,
        )
        mixed, inject, _ = cluster.run(xn, mode)
        return hidden_states, mixed, (inject if self.use_combine else None)

    GatedResidual.combine_and_mix = combine_and_mix
    GatedResidual.mix = mix


def select_prefill(backend):
    """Select a W4A4 path without forcing it on the BF16 MTP experts."""
    import copy
    from vllm.model_executor.layers.quantization import modelopt

    original = modelopt.select_nvfp4_moe_backend

    def select(config, *args, **kwargs):
        cfg = copy.copy(config)
        cfg.moe_backend = backend
        return original(cfg, *args, **kwargs)

    modelopt.select_nvfp4_moe_backend = select


def single_slot_gemm_plans():
    """Avoid compiling every batch size in the multi-user tuning table."""
    from vllm.models.qwen4_exp.nvidia import low_latency_gemm as gemm

    k = int(os.environ.get("FC_MTP", "5"))
    keep = {1, k, k + 1, k + 2}
    table = gemm.QWEN4_EXP_GEMM_PLANS_BY_CAPABILITY
    plans = table[(12, 0)]
    # Leave each module registered even when its plan is empty. In particular,
    # the optional projection override requires the quant_method wrapper. The
    # standard low-latency op falls back to F.linear for unplanned row counts.
    replaced = set()
    if os.getenv("FC_MINIMAL_WARM") == "1":
        if os.getenv("FC_LINEAR") in ("w4", "w6", "w8"):
            replaced.update(((12288, 2048), (9856, 2048), (2048, 4096)))
        if os.getenv("FC_HEAD") in ("s4r", "s8r", "fp4r") and os.getenv("FC_PROPOSAL"):
            replaced.add((248320, 2048))
    pruned = {
        shape: {
            m: cfg
            for m, cfg in plan.items()
            if m in keep and (m > 8 or shape not in replaced)
        }
        for shape, plan in plans.items()
    }
    table[(12, 0)] = pruned
    print("SM120: compile single-slot linear plans for", sorted(keep))
    if replaced:
        print("SM120: skipped dedicated linear shapes", sorted(replaced))


def enable_dflash2():
    """Extend the pinned Qwen4 model's supported proposers for our HC tap port."""
    from pathlib import Path
    from vllm.model_executor.models.config import Qwen4ExpForConditionalGenerationConfig

    cls = Qwen4ExpForConditionalGenerationConfig
    original = cls.verify_and_update_config

    def check(cfg):
        try:
            return original(cfg)
        except NotImplementedError as exc:
            if str(exc) != (
                "Qwen4Exp speculative decoding supports only its native MTP "
                "checkpoint and linear n-gram proposers"
            ):
                raise
            spec = cfg.speculative_config
            if (
                spec.method != "dflash"
                or spec.num_speculative_tokens != 7
                or os.getenv("FC_MEASURE") != "1"
                or spec.draft_sample_method != "probabilistic"
                or spec.rejection_sample_method not in ("standard", "block")
                or cfg.parallel_config.world_size != 1
                or cfg.model_config.hf_text_config.hidden_size != 2048
                or Path(spec.draft_model_config.model)
                != Path(os.environ["FC_HOME"]) / "dflash2"
            ):
                raise
            print("SM120: Qwen4 with DFlash2 and five HC taps")

    cls.verify_and_update_config = staticmethod(check)


def tune_attention():
    """Local launch geometry only. Leave the selected KV indices unchanged."""
    from vllm.models.qwen4_exp.nvidia.ops import qsa

    original = qsa._select_sm120_config
    mode = int(os.environ["FC_QSA"])
    if mode not in (1, 2):
        raise ValueError(mode)

    def select(base_programs, use_prefill_config, is_fp8):
        if not is_fp8 and not use_prefill_config and 8 <= base_programs <= 16:
            return 64, 64, 2
        if use_prefill_config and not is_fp8 and base_programs >= 1536:
            if mode == 1:
                # Keep the stock number of tokens per tile and both splits.
                return 64, 2, 8
            return 32, (2 if base_programs < 2600 else 1), 4
        return original(base_programs, use_prefill_config, is_fp8)

    qsa._select_sm120_config = select
    print("SM120: tuned QSA launch plan", mode)


def install():
    if os.getenv("FC_WARP") == "1" or os.getenv("FC_WARP_DECODE") == "1":
        from paged import install as install_attention

        install_attention()
    if os.getenv("FC_QSA_INDEXER") == "1":
        from qsa_decode import install as install_qsa_indexer

        install_qsa_indexer()
    if os.getenv("FC_QSA"):
        tune_attention()
    if os.getenv("FC_GDN_CUDA") == "1":
        from gdn_decode import install as install_gdn_decode

        install_gdn_decode()
    if os.getenv("FC_BULK") == "1":
        import bulk_load

        bulk_load.install()
    if os.getenv("FC_CONTEXT") == "1":
        from ple_context import install as install_context

        install_context()
    if os.getenv("FC_VERIFY_STATS") == "1":
        import calibration

        calibration.install()
    if os.getenv("FC_DFLASH") == "1":
        enable_dflash2()
    if os.getenv("FC_NARROW_WARM") == "1":
        single_slot_gemm_plans()
    if os.getenv("FC_PREFILL", "auto") != "auto":
        select_prefill(os.environ["FC_PREFILL"])
    if os.getenv("FC_NV", "1") == "1":
        install_experts()
    if "FC_CLUSTER" in os.environ:
        install_cluster()
    if os.getenv("FC_LINEAR") == "s8":
        from patches import install_skinny

        print("SM120: experimental INT8 attention projections on decode")
        install_skinny()
    if os.getenv("FC_LINEAR") in ("w4", "w6", "w8"):
        from compact import install as compact_linear

        compact_linear(int(os.environ["FC_LINEAR"][1]))
    elif os.getenv("FC_MTP_FC"):
        from compact import install_mtp_fc

        install_mtp_fc()
    if os.getenv("FC_PROMPT_LINEAR"):
        from dense import install as prompt_gemm

        prompt_gemm()
    if os.getenv("FC_HEAD") in {"s8r", "s4r", "fp4r"}:
        from head import install_head

        install_head()
    if "FC_PROPOSAL" in os.environ and os.getenv("FC_DFLASH") != "1":
        from proposal import install_proposal

        install_proposal()
    if os.getenv("FC_FAST_VERIFY") == "1":
        import fast_verify

        fast_verify.install()
