"""Exercise every gain on calibration prompts without scoring interventions."""
import argparse
import json
from pathlib import Path
import statistics
import time
from .bank import intervention_bank, apply_intervention, layer_map, valid_hook_counts
from .gate1_protocol import (TOKENS, STYLE, RESPONSE, CALIBRATION_SHA, PRIMARY, PRIMARY_STATE_SHA,
                             protocol, sha_file, git_head, assert_committed)
from .gate1_store import hash_object
from .problems import read_jsonl, render


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data/calibration/check_n6_compact.jsonl"))
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    if sha_file(args.data) != CALIBRATION_SHA:
        raise RuntimeError("Preflight must use the frozen calibration data, not discovery")
    assert_committed()
    from .solver import Solver
    from .integrity import state_digest
    from .interventions import scale_branch
    import torch
    s = Solver(PRIMARY["alias"], PRIMARY["device"], PRIMARY["dtype"], PRIMARY["threads"])
    cfg = protocol(s)
    examples = {}
    for p in read_jsonl(args.data):
        examples.setdefault(p["family"], p)
    if len(examples) != 6:
        raise ValueError("Expected six calibration families")
    before = state_digest(s.model)
    if before != PRIMARY_STATE_SHA:
        raise RuntimeError("State differs from Gate 0 SmolLM2 integrity report")
    s.generate("Return only the integer 1.", TOKENS)
    cases = []
    timings = []
    for i, (region, layers) in enumerate(layer_map(len(s.layers)).items()):
        for j, target in enumerate(("attention", "mlp")):
            p = examples[sorted(examples)[2*i+j]]
            prompt = render(p, STYLE, RESPONSE)
            baseline_logits = s.logits(prompt)
            baseline = s.generate(prompt, TOKENS)
            t0 = time.perf_counter()
            repeat = s.generate(prompt, TOKENS)
            null_seconds = time.perf_counter()-t0
            timings.append({"intervention_id": "null", "seconds": null_seconds, "tokens": repeat["generated_tokens"]})
            with scale_branch(s, region, target, 1.0, audit=True) as ident:
                identity_logits = s.logits(prompt)
                identity = s.generate(prompt, TOKENS)
            t0 = time.perf_counter()
            with scale_branch(s, region, target, 1.0, audit=False):
                identity_timed = s.generate(prompt, TOKENS)
            identity_seconds = time.perf_counter()-t0
            common = {
                "baseline_finite": bool(torch.isfinite(baseline_logits).all()),
                "repeat_exact": baseline["token_ids"] == repeat["token_ids"],
                "identity_exact": bool(torch.equal(baseline_logits, identity_logits)) and baseline["token_ids"] == identity["token_ids"] == identity_timed["token_ids"],
                "identity_hook_exercised": ident["calls"] > 0 and ident["calls"] % len(layers) == 0,
                "identity_branch_unchanged": ident["max_branch_change"] == 0,
            }
            for a in intervention_bank()[1:]:
                if a["region"] != region or a["target"] != target:
                    continue
                with apply_intervention(s, a, audit=True) as audited:
                    changed = s.logits(prompt)
                    result = s.generate(prompt, TOKENS)
                t0 = time.perf_counter()
                with apply_intervention(s, a, audit=False) as actual:
                    timed = s.generate(prompt, TOKENS)
                elapsed = time.perf_counter()-t0
                timings.append({"intervention_id": a["id"], "seconds": elapsed, "tokens": timed["generated_tokens"]})
                restored_logits = s.logits(prompt)
                restored = s.generate(prompt, TOKENS)
                checks = {**common,
                    "audited_branch_changed": valid_hook_counts(audited, layers) and audited["max_branch_change"] > 0,
                    "actual_hooks_called": valid_hook_counts(actual, layers),
                    "changed_logits_finite": bool(torch.isfinite(changed).all()),
                    "changed_logits_different": not bool(torch.equal(changed, baseline_logits)),
                    "audit_does_not_change_tokens": result["token_ids"] == timed["token_ids"],
                    "restored_logits_exact": bool(torch.equal(restored_logits, baseline_logits)),
                    "restored_tokens_exact": restored["token_ids"] == baseline["token_ids"],
                }
                cases.append({"intervention": a, "layers": layers, "problem_id": p["id"],
                              "checks": checks, "pass": all(checks.values()),
                              "actual_hook_calls": actual["calls"], "audited_hook_calls": audited["calls"],
                              "actual_calls_by_layer": actual["calls_by_layer"],
                              "audited_calls_by_layer": audited["calls_by_layer"],
                              "max_branch_change": audited["max_branch_change"],
                              "null_seconds": null_seconds, "identity_seconds": identity_seconds,
                              "intervened_seconds": elapsed, "null_tokens": repeat["generated_tokens"],
                              "intervened_tokens": timed["generated_tokens"]})
                print(a["id"], "PASS" if all(checks.values()) else "FAIL", flush=True)
    after = state_digest(s.model)
    # Equal weights across all 25 actions, not all 30 measured episodes.
    mean_by_action = {a["id"]: statistics.mean(x["seconds"] for x in timings if x["intervention_id"] == a["id"]) for a in intervention_bank()}
    projected = 4800 * statistics.mean(mean_by_action.values()) / 3600
    report = {"protocol": cfg, "protocol_sha256": hash_object(cfg), "git_revision": git_head(),
              "data_sha256": sha_file(args.data), "state_before": before, "state_after": after,
              "state_unchanged": before == after, "checks": cases,
              "audit_disabled_timings": timings, "estimated_discovery_hours": projected,
              "projection_below_budget": projected <= cfg["active_budget_hours"],
              "pass": before == after and len(cases) == 24 and all(c["pass"] for c in cases)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as f:
        json.dump(report, f, indent=2)
    print(f"Technical preflight: {'PASS' if report['pass'] else 'FAIL'}; projected discovery: {projected:.2f} h")
    if not report["pass"]:
        raise SystemExit(1)

if __name__ == "__main__":
    main()
