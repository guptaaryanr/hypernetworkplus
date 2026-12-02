"""Collect completed benchmark summaries for review; never picks a model automatically."""
import csv
import json
from pathlib import Path
root = Path("results/gate0")
fields = ["run", "alias", "dtype", "device", "n", "dataset", "tokens", "style", "response", "accuracy", "valid_rate", "observed_majority_rate", "families_in_25_75", "family_accuracy", "token_cap_rate", "mean_seconds", "median_seconds", "p95_seconds", "mean_generated_tokens", "estimated_discovery_hours_batch1", "peak_process_rss_mib", "peak_cuda_allocated_mib", "peak_cuda_reserved_mib"]
rows = []
for p in sorted(root.glob("*/summary.json")):
    meta = json.loads((p.parent/"run.json").read_text())
    result = json.loads(p.read_text())
    overall = result["overall"]
    fam = result["by_family"]
    if overall["n"] != meta["n_requested"]: raise RuntimeError(f"Incomplete run {p.parent}")
    row = {**meta, **overall, "run": p.parent.name,
           "families_in_25_75": sum(.25 <= v["accuracy"] <= .75 for v in fam.values()),
           "family_accuracy": "; ".join(f"{k}:{v['accuracy']:.3f} (majority {v['observed_majority_rate']:.3f})" for k,v in fam.items())}
    rows.append(row)
with (root/"calibration_summary.csv").open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
    w.writeheader(); w.writerows(rows)
for r in rows:
    print(f"{r['run']:<33} n={r['n']:>3} acc={r['accuracy']:.3f} valid={r['valid_rate']:.3f} median={r['median_seconds']:.2f}s G1 pilot~{r['estimated_discovery_hours_batch1']:.2f}h")
print(f"Wrote {root/'calibration_summary.csv'}")
