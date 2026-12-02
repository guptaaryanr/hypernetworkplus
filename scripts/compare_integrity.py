"""Check repeatability across two separate model processes."""
import json
import sys
from pathlib import Path
if len(sys.argv) != 3:
    raise SystemExit("Usage: python scripts/compare_integrity.py FIRST.json SECOND.json")
a, b = (json.loads(Path(p).read_text()) for p in sys.argv[1:])
keys = ("repo", "revision", "torch", "transformers", "device", "device_name", "dtype", "threads", "attention", "chat_template_sha256")
checks = {"both_pass": a["pass"] and b["pass"],
          "same_execution_protocol": all(a["model"][k] == b["model"][k] for k in keys) and a["settings"] == b["settings"],
          "same_dataset": a["dataset_sha256"] == b["dataset_sha256"],
          "same_state": a["weight_and_persistent_buffer_digest_before"] == b["weight_and_persistent_buffer_digest_before"],
          "same_baselines": a["baseline_fingerprints"] == b["baseline_fingerprints"]}
print(json.dumps(checks, indent=2))
if not all(checks.values()): raise SystemExit(1)
