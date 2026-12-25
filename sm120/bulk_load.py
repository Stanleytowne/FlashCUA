"""Batch the original checkpoint's CPU to GPU copies before vLLM packs NVFP4.

Only a complete, ordinary, single-rank routed bank may use this path. Three
layers span shard boundaries in the original checkpoint, so the generic loader
remains necessary. No disk cache, checkpoint rewrite or numerical conversion.
"""

import os
import re
import torch


_layout = {
    "weight": (torch.uint8, (512, 1024), (2048, 256)),
    "weight_scale": (torch.float8_e4m3fn, (512, 128), (2048, 32)),
    "weight_scale_2": (torch.float32, (), ()),
    "input_scale": (torch.float32, (), ()),
}
_sides = ("gate_proj", "up_proj", "down_proj")
_expected = {
    f"{i}.{side}.{key}" for i in range(256) for side in _sides for key in _layout
}


def prepare(layer, rows):
    if len(rows) != len(_expected):
        return None
    m = re.fullmatch(r"((?:experts\.)?)\d+\.\w+\.\w+", rows[0][0])
    if not m:
        return None
    prefix = m.group(1)
    weights = {k.removeprefix(prefix): w for k, w in rows if k.startswith(prefix)}
    if weights.keys() != _expected:
        return None
    copies = {}
    for key, (dtype, dims13, dims2) in _layout.items():
        for fused, dims, sides in (
            (True, dims13, _sides[:2]),
            (False, dims2, _sides[2:]),
        ):
            name = ("w13_" if fused else "w2_") + key
            target = getattr(layer, name, None)
            shape = (
                (256, len(sides) * dims[0], dims[1])
                if dims
                else ((256, 2) if fused else (256,))
            )
            if (
                target is None
                or target.dtype != dtype
                or not target.is_cuda
                or not target.is_contiguous()
                or target.shape != shape
            ):
                return None
            chunks = [
                weights[f"{i}.{side}.{key}"] for i in range(256) for side in sides
            ]
            if any(
                x.dtype != dtype
                or x.shape != dims
                or not x.is_cpu
                or not x.is_contiguous()
                for x in chunks
            ):
                return None
            copies[name] = (target.data, chunks)
    return copies


def copy(copies):
    for dst, parts in copies.values():
        # Stack bytes to preserve the bit patterns even for signed-zero FP4
        # values and tensors with data types lacking CPU arithmetic support.
        byte_views = [part.view(-1).view(torch.uint8) for part in parts]
        buf = torch.empty(
            (len(parts), byte_views[0].numel()), dtype=torch.uint8, pin_memory=True
        )
        torch.stack(byte_views, out=buf)
        dst.view(torch.uint8).copy_(
            buf.view_as(dst.view(torch.uint8)), non_blocking=True
        )


def install():
    from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts

    old = RoutedExperts.load_weights
    check = int(os.environ.get("FC_LOAD_CHECK", 0))
    if check and os.getenv("FC_MEASURE") != "1":
        raise ValueError("Loading diagnostics require measurement mode")
    if os.getenv("FC_DIRECT_LOAD") == "1":
        return install_direct(RoutedExperts, old, check)
    count = [0]
    seen = set()

    def load(self, weights):
        if (
            self.w13_weight.shape != (256, 1024, 1024)
            or self.w2_weight.shape != (256, 2048, 256)
            or self.moe_config.num_experts != 256
            or self.moe_config.num_logical_experts != 256
            or self.shared_expert_online_loader is not None
        ):
            yield from old(self, weights)
            return
        rows = list(weights)
        ops = prepare(self, rows)
        if ops is None:
            if len(rows) not in seen:
                print(
                    "SM120: keep regular expert loader",
                    len(rows),
                    rows[0][0] if rows else "",
                )
                seen.add(len(rows))
            yield from old(self, rows)
            return
        copy(ops)
        count[0] += 1
        if count[0] in (1, 20, 37):
            print("SM120: bulk NVFP4 bank", count[0])
        if count[0] <= check:
            # Save byte-for-byte copies, then overwrite with stock vLLM.
            got = {k: v[0].view(torch.uint8).clone() for k, v in ops.items()}
            names = set(old(self, rows))
            assert names == set(ops), (names, set(ops))
            for key, (w, _) in ops.items():
                assert torch.equal(got[key], w.view(torch.uint8)), (
                    self.layer_name,
                    key,
                )
            if count[0] in (1, check):
                print("SM120: byte-identical expert banks", count[0])
        yield from ops

    RoutedExperts.load_weights = load


def install_direct(routed, regular, check):
    """Route complete TP=1 banks directly, including the three split shards.

    Keep safetensors as the only tensor reader. Handle only the exact 40
    routed modules. Send non-expert names through the unmodified vLLM loader.
    """
    from vllm.models.qwen4_exp.nvidia.model import (
        Qwen4ExpForConditionalGeneration as Model,
    )
    from vllm.models.qwen4_exp.nvidia.mtp import Qwen4ExpMTP, _remap_mtp_weight_name

    normal = Model.load_weights
    pattern = re.compile(r"model\.language_model\.layers\.(\d+)\.mlp\.experts\.(.+)")

    def draft_unused(name):
        mapped = _remap_mtp_weight_name(name)
        return mapped is None or mapped.startswith(("lm_head.", "model.embed_tokens."))

    def load(model, weights):
        by_id = {id(m): name for name, m in model.named_modules()}
        experts = {}
        for i, block in enumerate(model.language_model.model.layers):
            bank = block.mlp.experts.routed_experts
            if (
                not isinstance(bank, routed)
                or bank.moe_config.num_experts != 256
                or bank.moe_config.num_logical_experts != 256
                or bank.shared_expert_online_loader is not None
                or id(bank) not in by_id
            ):
                return normal(model, weights)
            experts[i] = bank
        if len(experts) != 40:
            return normal(model, weights)
        loaded = set()
        done = set()
        pending = {}

        def consume(layer, rows):
            bank = experts[layer]
            path = by_id[id(bank)]
            ops = prepare(bank, rows)
            if ops is None or layer in done:
                raise ValueError(f"Unexpected SM120 expert group {path}")
            copy(ops)
            if len(done) < check:
                got = {k: v[0].view(torch.uint8).clone() for k, v in ops.items()}
                names = set(regular(bank, rows))
                if names != set(ops):
                    raise ValueError((path, names, set(ops)))
                for k, (t, _) in ops.items():
                    if not torch.equal(got[k], t.view(torch.uint8)):
                        raise ValueError(f"Bulk copy mismatch {path}.{k}")
            done.add(layer)
            loaded.update(f"{path}.{name}" for name in ops)

        def standard_weights():
            for name, weight in weights:
                match = pattern.fullmatch(name)
                if match is None:
                    yield name, weight
                    continue
                layer = int(match[1])
                rows = pending.setdefault(layer, [])
                rows.append((match[2], weight))
                if len(rows) == len(_expected):
                    consume(layer, pending.pop(layer))

        other = normal(model, standard_weights())
        if pending or done != set(experts) or loaded.intersection(other):
            raise ValueError("Incomplete or duplicate NVFP4 checkpoint")
        print(
            "SM120: loaded complete expert banks",
            len(done),
            "verified",
            min(len(done), check),
            flush=True,
        )
        return loaded.union(other)

    if not hasattr(Qwen4ExpMTP, "is_unused_checkpoint_weight"):
        Qwen4ExpMTP.is_unused_checkpoint_weight = staticmethod(draft_unused)
    Model.load_weights = load
