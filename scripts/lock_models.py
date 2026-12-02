"""Resolve official Hugging Face repository names to immutable commits. No weights downloaded."""
import json
from pathlib import Path
from huggingface_hub import HfApi

cfg = Path("configs/backbones.json")
out = Path("configs/backbones.lock.json")
if out.exists():
    raise SystemExit(f"{out} already exists; preserve it instead of overwriting it.")
api = HfApi()
result = {}
for alias, repo in json.loads(cfg.read_text()).items():
    info = api.model_info(repo)
    if not info.sha: raise RuntimeError(f"No immutable revision for {repo}")
    result[alias] = {"repo": repo, "revision": info.sha}
    print(alias, repo, info.sha)
with out.open("x") as f: json.dump(result, f, indent=2)
