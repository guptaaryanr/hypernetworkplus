"""Technical checks only: no scores or intervention ranking."""

import argparse
import hashlib
import json
from pathlib import Path
from .solver import Solver, add_model_args
import torch
from .interventions import layer_regions, scale_branch
from .problems import read_jsonl, render


def state_digest(model):
    """Hash every tensor in state_dict without holding a second model in memory."""
    h = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        h.update(f"{name}:{tuple(tensor.shape)}:{tensor.dtype}\n".encode())
        flat = tensor.detach().reshape(-1)
        # Limit temporary CPU transfers to ~8 MB for common floating types.
        for start in range(0, flat.numel(), 2**21):
            piece = (
                flat[start : start + 2**21].contiguous().cpu().view(torch.uint8).numpy()
            )
            h.update(memoryview(piece))
    return h.hexdigest()


def exact_tokens(a, b):
    return a["token_ids"] == b["token_ids"]


def main():
    ap = argparse.ArgumentParser()
    add_model_args(ap)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tokens", type=int, choices=[64, 128, 256], default=128)
    ap.add_argument(
        "--style", choices=["equations", "words", "guided"], default="equations"
    )
    ap.add_argument("--response", choices=["work", "direct", "compact"], default="work")
    a = ap.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    ds = read_jsonl(a.data)
    # Pick first problem of each family, deterministically, without using its answer.
    examples = {}
    for problem in ds:
        examples.setdefault(problem["family"], problem)
    if len(examples) != 6:
        raise ValueError("Expected six development families")
    s = Solver(a.model, a.device, a.dtype, a.threads)
    before = state_digest(s.model)
    records = []
    baselines = []
    for i, (region, layers) in enumerate(layer_regions(len(s.layers)).items()):
        for j, target in enumerate(("attention", "mlp")):
            p = examples[sorted(examples)[2 * i + j]]
            prompt = render(p, a.style, a.response)
            baseline_logit = s.logits(prompt)
            baseline = s.generate(prompt, a.tokens)
            repeat = s.generate(prompt, a.tokens)
            with scale_branch(s, region, target, 1.0, audit=True) as identity_stats:
                identity_logit = s.logits(prompt)
                identity = s.generate(prompt, a.tokens)
            with scale_branch(s, region, target, 1.25, audit=True) as changed_stats:
                changed_logit = s.logits(prompt)
                # Exercise actual autoregressive execution with a fresh cache.
                s.generate(prompt, a.tokens)
            restored_logit = s.logits(prompt)
            restored = s.generate(prompt, a.tokens)
            checks = {
                "baseline_logits_finite": bool(torch.isfinite(baseline_logit).all()),
                "repeat_tokens_exact": exact_tokens(baseline, repeat),
                "identity_logits_exact": bool(
                    torch.equal(baseline_logit, identity_logit)
                ),
                "identity_tokens_exact": exact_tokens(baseline, identity),
                "identity_hook_exercised": identity_stats["calls"] > 0,
                "identity_branch_unchanged": identity_stats["max_branch_change"] == 0.0,
                "nonnull_hook_exercised": changed_stats["calls"] > 0,
                "nonnull_branch_changed": changed_stats["max_branch_change"] > 0.0,
                "nonnull_logits_finite": bool(torch.isfinite(changed_logit).all()),
                "nonnull_logits_changed": not bool(
                    torch.equal(baseline_logit, changed_logit)
                ),
                "restored_logits_exact": bool(
                    torch.equal(baseline_logit, restored_logit)
                ),
                "restored_tokens_exact": exact_tokens(baseline, restored),
            }
            record = {
                "region": region,
                "target": target,
                "layers": layers,
                "id": p["id"],
                "checks": checks,
                "pass": all(checks.values()),
                "identity_hook_stats": identity_stats,
                "nonnull_hook_stats": changed_stats,
                "max_logit_change": float((changed_logit - baseline_logit).abs().max()),
            }
            records.append(record)
            baselines.append(
                {
                    "id": p["id"],
                    "token_ids": baseline["token_ids"],
                    "logits_sha256": hashlib.sha256(
                        baseline_logit.numpy().tobytes()
                    ).hexdigest(),
                }
            )
            print(
                region, target, "PASS" if record["pass"] else "FAIL", checks, flush=True
            )
    after = state_digest(s.model)
    report = {
        "model": s.metadata(),
        "settings": {"tokens": a.tokens, "style": a.style, "response": a.response},
        "dataset_sha256": hashlib.sha256(a.data.read_bytes()).hexdigest(),
        "weight_and_persistent_buffer_digest_before": before,
        "weight_and_persistent_buffer_digest_after": after,
        "state_unchanged": before == after,
        "checks": records,
        "baseline_fingerprints": baselines,
        "pass": before == after and all(r["pass"] for r in records),
    }
    with a.out.open("x") as f:
        json.dump(report, f, indent=2)
    print(f"Overall: {'PASS' if report['pass'] else 'FAIL'}; report: {a.out}")
    if not report["pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
