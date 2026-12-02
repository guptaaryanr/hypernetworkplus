"""Shared locked protocol for Gate 1 primary backbone."""
import hashlib
import json
from pathlib import Path
import subprocess
from .bank import intervention_bank, layer_map
from .gate1_store import hash_object

PRIMARY = {"alias": "smol17", "repo": "HuggingFaceTB/SmolLM2-1.7B-Instruct",
           "revision": "31b70e2e869a7173562077fd711b654946d38674", "layers": 24,
           "device": "cuda", "dtype": "bfloat16", "threads": 4,
           "torch": "2.8.0+cu128", "transformers": "4.57.6", "python": "3.12.3",
           "batch_size": 1, "attention": "eager", "deterministic_algorithms": True}
TOKENS = 128
STYLE = "equations"
RESPONSE = "compact"
ORDER_SEED = 81001
HOURS = 12.0
PRIMARY_STATE_SHA = "2b7751c9a66a076eb438daf22b4ef82b2320e7d2e6cec493d0fabeb3aa9ddac4"
CALIBRATION_SHA = "e5eecb5613b076f3f80ae1a20d1bda196a1819efc1584b2e138ae191b3d52070"


def sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git_head():
    return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()


def code_hashes():
    # Relevant code and weight revision, not output files or documentation.
    names = ["solver.py", "interventions.py", "problems.py", "scoring.py", "integrity.py",
             "bank.py", "diagnostics.py", "gate1_data.py", "gate1_store.py", "gate1_protocol.py",
             "gate1_preflight.py", "gate1.py", "gate1_analysis.py"]
    files = [Path("src/hypernetwork_plus") / n for n in names] + [Path("configs/backbones.lock.json"), Path("pyproject.toml")]
    return {str(p): sha_file(p) for p in files}


def stable_model(model):
    m = {k:v for k,v in model.metadata().items() if k != "load_seconds_including_possible_download"}
    for k,v in PRIMARY.items():
        if m.get(k) != v:
            raise RuntimeError(f"Frozen primary protocol mismatch: {k}={m.get(k)!r}, expected {v!r}")
    if "RTX 4070 Laptop GPU" not in m["device_name"]:
        raise RuntimeError("Unexpected hardware; explicitly amend protocol first")
    return m


def protocol(model):
    return {"model": stable_model(model), "tokens": TOKENS, "style": STYLE, "response": RESPONSE,
            "decode": "greedy", "prompt_version": "g0-4", "bank": intervention_bank(),
            "layer_map": layer_map(len(model.layers)), "code_hashes": code_hashes(),
            "order_seed": ORDER_SEED, "active_budget_hours": HOURS}


def assert_committed():
    # Require the experiment-critical source files to be committed and unchanged.
    paths = list(code_hashes())
    for path in paths:
        subprocess.check_call(["git", "ls-files", "--error-unmatch", path], stdout=subprocess.DEVNULL)
    result = subprocess.run(["git", "diff", "HEAD", "--quiet", "--", *paths])
    if result.returncode:
        raise RuntimeError("Commit experimental source/config changes before running")
