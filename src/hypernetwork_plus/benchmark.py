"""Baseline calibration and resource profiling. No interventions used here."""

import argparse
import hashlib
import json
import statistics
import subprocess
import time
from pathlib import Path
from collections import Counter
from .problems import read_jsonl, render
from .scoring import parse
from .solver import Solver, add_model_args


def git_revision():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def summarize(rows):
    def mean(key):
        return sum(r[key] for r in rows) / len(rows)

    times = sorted(r["seconds"] for r in rows)
    med = statistics.median(times)
    # Nearest-rank empirical p95.
    import math

    p95 = times[math.ceil(0.95 * len(times)) - 1]
    return {
        "n": len(rows),
        "accuracy": mean("correct"),
        "valid_rate": mean("valid"),
        "observed_majority_rate": max(Counter(r["answer"] for r in rows).values())
        / len(rows),
        "answer_counts": dict(Counter(r["answer"] for r in rows)),
        "predicted_counts": dict(Counter(str(r["prediction"]) for r in rows)),
        "token_cap_rate": mean("hit_token_cap"),
        "mean_input_tokens": mean("prompt_tokens"),
        "mean_generated_tokens": mean("generated_tokens"),
        "mean_seconds": mean("seconds"),
        "median_seconds": med,
        "p95_seconds": p95,
        "generated_tokens_per_second": sum(r["generated_tokens"] for r in rows)
        / sum(times),
        "estimated_discovery_hours_batch1": 4800 * mean("seconds") / 3600,
        "peak_process_rss_mib": max(r["process_peak_rss_mib"] for r in rows),
        "peak_cuda_allocated_mib": max(
            (r.get("cuda_peak_allocated_mib", 0) for r in rows), default=0
        ),
        "peak_cuda_reserved_mib": max(
            (r.get("cuda_peak_reserved_mib", 0) for r in rows), default=0
        ),
    }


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
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    if a.limit is not None and a.limit < 1:
        ap.error("limit must be positive")
    problems = read_jsonl(a.data)
    if a.limit is not None:
        problems = problems[: a.limit]
    if not problems:
        raise ValueError("No problems")
    a.out.mkdir(parents=True, exist_ok=False)
    model = Solver(a.model, a.device, a.dtype, a.threads)
    meta = {
        **model.metadata(),
        "dataset": str(a.data),
        "dataset_sha256": hashlib.sha256(a.data.read_bytes()).hexdigest(),
        "n_requested": len(problems),
        "tokens": a.tokens,
        "style": a.style,
        "response": a.response,
        "git_revision": git_revision(),
        "decode": "greedy",
        "arithmetic": ("integer" if problems[0]["modulus"] is None else "modular"),
        "prompt_version": (
            "g0-4"
            if a.response == "compact"
            else (
                "g0-3"
                if problems[0]["modulus"] is None
                else ("g0-2" if a.style == "guided" else "g0-1")
            )
        ),
        "intervention": "null",
    }
    # One warm-up is excluded from the results and reported separately.
    warm = model.generate("Return only the integer 1.", a.tokens)
    meta["warmup_seconds"] = warm["seconds"]
    (a.out / "run.json").write_text(json.dumps(meta, indent=2))
    rows = []
    start = time.perf_counter()
    with (a.out / "rows.jsonl").open("x") as f:
        for i, x in enumerate(problems, 1):
            prompt = render(x, a.style, a.response)
            y = model.generate(prompt, a.tokens)
            pred, reason = parse(y["text"], x["modulus"])
            row = {
                "id": x["id"],
                "family": x["family"],
                "template_id": x["template_id"],
                "modulus": x["modulus"],
                "node_count": x["node_count"],
                "answer": x["answer"],
                "prompt": prompt,
                "prediction": pred,
                "parse_status": reason,
                "valid": pred is not None,
                "correct": pred == x["answer"],
                **y,
            }
            rows.append(row)
            f.write(json.dumps(row) + "\n")
            f.flush()
            if i % 12 == 0 or i == len(problems):
                print(
                    f"{i}/{len(problems)} acc={sum(r['correct'] for r in rows)/i:.3f} elapsed={time.perf_counter()-start:.1f}s",
                    flush=True,
                )
    summary = {
        "overall": summarize(rows),
        "by_family": {
            family: summarize([r for r in rows if r["family"] == family])
            for family in sorted({r["family"] for r in rows})
        },
        "wall_seconds_excluding_load_and_warmup": time.perf_counter() - start,
    }
    (a.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary["overall"], indent=2))


if __name__ == "__main__":
    main()
