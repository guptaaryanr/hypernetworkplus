"""Reversible branch-output scaling. No learned parameters and no mutation in-place."""
from contextlib import contextmanager
import torch


def layer_regions(n):
    if n < 3: raise ValueError("Need at least three layers")
    return {name: list(range(i*n//3, (i+1)*n//3)) for i, name in enumerate(("early", "middle", "late"))}


@contextmanager
def scale_branch(solver, region, target, gain, audit=False):
    if target not in ("attention", "mlp"): raise ValueError(target)
    if not 0.75 <= gain <= 1.25: raise ValueError("Gain outside initial bank bounds")
    stats = {"calls": 0, "max_branch_change": 0.0}
    handles = []
    def hook(module, args, output):
        stats["calls"] += 1
        x = output[0] if isinstance(output, tuple) else output
        if not torch.is_tensor(x): raise TypeError("Unexpected branch return type")
        y = x if gain == 1.0 else x * gain
        if audit:
            if not torch.isfinite(x).all() or not torch.isfinite(y).all():
                raise RuntimeError("Nonfinite branch activation")
            stats["max_branch_change"] = max(stats["max_branch_change"], float((y.float()-x.float()).abs().max()))
        return (y, *output[1:]) if isinstance(output, tuple) else y
    try:
        for i in layer_regions(len(solver.layers))[region]:
            layer = solver.layers[i]
            module = layer.self_attn if target == "attention" else layer.mlp
            handles.append(module.register_forward_hook(hook))
        yield stats
    finally:
        for handle in handles: handle.remove()
