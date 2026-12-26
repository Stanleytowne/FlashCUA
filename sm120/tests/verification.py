"""Offline-only launch experiment for the pinned TP=1 probabilistic verifier.

Do not edit the installed framework. vLLM keeps the two Triton launch sizes
as local constants. Only specialize them after checking the exact LOAD_CONST
and STORE_FAST pairs, and leave its Triton kernels and sampling math intact.
"""

import dis
import os
from types import FunctionType


def sized(fn, vocab, resample):
    if vocab not in (512, 1024, 2048, 4096, 8192) or resample not in (
        256,
        512,
        1024,
        2048,
    ):
        raise ValueError("unsupported verification tile")
    table = {8192: ("VOCAB_BLOCK_SIZE", vocab), 1024: ("RESAMPLE_BLOCK_SIZE", resample)}
    seq = list(dis.get_instructions(fn))
    values = list(fn.__code__.co_consts)
    for old, (name, value) in table.items():
        pairs = [
            (op, nxt)
            for op, nxt in zip(seq, seq[1:])
            if op.opname == "LOAD_CONST" and op.argval == old
        ]
        if (
            len(pairs) != 1
            or pairs[0][1].opname != "STORE_FAST"
            or pairs[0][1].argval != name
        ):
            raise ValueError("unexpected rejection_sample in this vLLM build")
        values[pairs[0][0].arg] = value
    code = fn.__code__.replace(co_consts=tuple(values))
    result = FunctionType(
        code, fn.__globals__, fn.__name__, fn.__defaults__, fn.__closure__
    )
    result.__kwdefaults__ = fn.__kwdefaults__
    return result


def install():
    from vllm.v1.worker.gpu.spec_decode import rejection_sampler

    vocab = int(os.environ["FC_VERIFY_TILE"])
    resample = int(os.getenv("FC_RESAMPLE_TILE", "1024"))
    rejection_sampler.rejection_sample = sized(
        rejection_sampler.rejection_sample, vocab, resample
    )
    print("SM120: GPU verification tiles", vocab, resample)
