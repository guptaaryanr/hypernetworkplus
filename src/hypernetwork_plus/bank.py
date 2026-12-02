"""Frozen Gate 1 parameter-free intervention bank; no model import on CPU tooling."""
from contextlib import contextmanager

REGIONS = ("early", "middle", "late")
TARGETS = ("attention", "mlp")
GAINS = (0.75, 0.90, 1.10, 1.25)


def intervention_bank():
    return [{"id": "null", "region": None, "target": None, "gain": 1.0}] + [
        {"id": f"{r}_{t}_{g:.2f}", "region": r, "target": t, "gain": g}
        for r in REGIONS for t in TARGETS for g in GAINS
    ]


@contextmanager
def apply_intervention(solver, intervention, audit=False):
    if intervention["id"] == "null":
        yield {"calls": 0, "max_branch_change": 0.0, "calls_by_layer": {}}
        return
    from .interventions import scale_branch
    layers = layer_map(len(solver.layers))[intervention["region"]]
    counts = {str(i): 0 for i in layers}
    handles = []
    def observer(index):
        def count(module, args, output):
            counts[str(index)] += 1
            # None preserves the already-scaled output.
        return count
    with scale_branch(solver, intervention["region"], intervention["target"],
                      intervention["gain"], audit=audit) as stats:
        stats["calls_by_layer"] = counts
        try:
            for i in layers:
                layer = solver.layers[i]
                module = layer.self_attn if intervention["target"] == "attention" else layer.mlp
                handles.append(module.register_forward_hook(observer(i)))
            yield stats
        finally:
            for handle in handles:
                handle.remove()


def valid_hook_counts(stats, layers):
    counts = stats["calls_by_layer"]
    if not layers:
        return stats["calls"] == 0 and not counts
    return (set(counts) == {str(i) for i in layers}
            and all(v > 0 for v in counts.values())
            and len(set(counts.values())) == 1
            and sum(counts.values()) == stats["calls"])


def layer_map(n):
    if n < 3:
        raise ValueError("At least three layers required")
    return {r: list(range(i*n//3, (i+1)*n//3)) for i, r in enumerate(REGIONS)}
