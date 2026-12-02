"""Bank B: reversible, bounded FP32 low-rank branches on frozen BF16 linear layers."""
from contextlib import contextmanager
import math
import torch
from torch import nn
from torch.nn import functional as F

TARGETS = ("q_proj", "v_proj", "down_proj")
RANKS = (4, 24, 8, 48)
RELATIVE_CAP = 0.05

class LowRankLinear(nn.Module):
    def __init__(self, base, rank, seed):
        super().__init__()
        if not isinstance(base, nn.Linear) or not 0 < rank <= min(base.in_features, base.out_features):
            raise ValueError("Unsupported projection or rank")
        if any(p.requires_grad for p in base.parameters()):
            raise ValueError("Base must be frozen")
        self.base = base
        self.rank = rank
        self.alpha = rank  # alpha/r = 1, common across ranks
        generator = torch.Generator(device="cpu").manual_seed(seed)
        a = torch.empty(rank, base.in_features, dtype=torch.float32)
        a.uniform_(-1/math.sqrt(base.in_features), 1/math.sqrt(base.in_features), generator=generator)
        self.A = nn.Parameter(a.to(base.weight.device))
        self.B = nn.Parameter(torch.zeros(base.out_features, rank, dtype=torch.float32, device=base.weight.device))
        # One weight-sized temporary at a time; never construct a dense delta.
        with torch.no_grad():
            self.base_norm = float(torch.linalg.vector_norm(base.weight.detach(), dtype=torch.float32))
        if not math.isfinite(self.base_norm) or self.base_norm <= 0:
            raise ValueError("Invalid base norm")
        self.enabled = True

    def forward(self, x):
        y = self.base(x)
        if not self.enabled:
            return y
        delta = F.linear(F.linear(x.float(), self.A), self.B)
        return y + delta.to(y.dtype)

    @torch.no_grad()
    def relative_norm(self):
        # ||BA||_F^2 = tr((AA^T)(B^TB)).  FP64 Gram for stable audit.
        a, b = self.A.double(), self.B.double()
        g = a @ a.T
        h = b.T @ b
        squared = float((g*h).sum())
        if not math.isfinite(squared) or squared < -1e-10:
            raise RuntimeError("Invalid update norm")
        return math.sqrt(max(0., squared))/self.base_norm

    @torch.no_grad()
    def project(self, cap=RELATIVE_CAP):
        ratio = self.relative_norm()
        if ratio > cap:
            # Scale B only, no mutation of pretrained weights.
            self.B.mul_(cap/ratio * (1-1e-6))
        return ratio, self.relative_norm()


def targets(layers):
    out = []
    for i, layer in enumerate(layers):
        for parent, name in ((layer.self_attn,"q_proj"),(layer.self_attn,"v_proj"),(layer.mlp,"down_proj")):
            base = getattr(parent, name)
            if not isinstance(base, nn.Linear):
                raise TypeError(f"Layer {i} {name} is not an unwrapped Linear")
            out.append((f"layers.{i}.{name}",parent,name,base))
    return out


@contextmanager
def attach(layers, rank, seed):
    """Restore module objects even after an exception; no merged weights."""
    original = targets(layers)
    adapters = {}
    try:
        for j,(key,parent,name,base) in enumerate(original):
            wrapper = LowRankLinear(base,rank,seed+j)
            setattr(parent,name,wrapper)
            adapters[key] = wrapper
        yield adapters
    finally:
        for key,parent,name,base in reversed(original):
            setattr(parent,name,base)


def trainables(adapters):
    return [p for a in adapters.values() for p in (a.A,a.B)]


def param_count(adapters):
    return sum(p.numel() for p in trainables(adapters))


def project_all(adapters):
    pairs = [a.project() for a in adapters.values()]
    return {"max_pre_projection":max(p[0] for p in pairs),"max_relative_norm":max(p[1] for p in pairs),
            "clipped_modules":sum(p[0]>RELATIVE_CAP for p in pairs)}
