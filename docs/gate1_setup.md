# Gate 0G hardening and Gate 1 discovery setup

Use the existing Zohrawar WSL environment and the existing locked models. No reinstall, download of additional backbones or rerun of Gate 0 is required. This additive package is authored against the existing repository interfaces; the researcher must run its tests and preflight. No neural results or generated discovery datasets are supplied.

## 1. CPU-only validation

From the repository root with `.venv` activated:

```bash
python -m unittest discover -s tests -v
python -m pip check
```

Existing tests and new CPU tests cover reference evaluation, parser invariance, trace ambiguity, canonicalisation, duplicate exclusion, no metadata leakage, counterbalanced schedule, checkpoint/resume and rejection of incomplete/duplicated matrices, synthetic opportunity decomposition and real CPU attention/MLP hook behaviour including exception cleanup. If a test fails, stop and retain its traceback.

## 2. Preserve the protocol

```bash
git status --short
git add src/hypernetwork_plus/bank.py src/hypernetwork_plus/diagnostics.py \
    src/hypernetwork_plus/gate1*.py tests/test_gate1_preparation.py \
    docs/gate1_setup.md docs/gate1_protocol.md docs/methodological_amendments.md \
    docs/research_sources README.md
git commit -m "Harden experimental instrumentation before Gate 1"
```

The runner/preflight require experiment-critical code to be committed and unmodified. Preserve existing tags and result files.

## 3. Reanalyse calibration (CPU only)

```bash
mkdir -p results/gate0/hardening
python -m hypernetwork_plus.gate1_baseline_audit \
    --data data/calibration/check_n6_compact.jsonl \
    --run results/gate0/smol17_n6_compact_check128 \
    --out results/gate0/hardening/smol17_diagnostics.json
python -m hypernetwork_plus.gate1_baseline_audit \
    --data data/calibration/check_n4_integer.jsonl \
    --run results/gate0/qwen15_n4_integer_check128 \
    --out results/gate0/hardening/qwen15_diagnostics.json
python -m hypernetwork_plus.gate1_data audit \
    --data data/calibration/check_n6_compact.jsonl \
    --exclude data/calibration/screen_n6_integer.jsonl data/calibration/check_n6_integer.jsonl \
    --out results/gate0/hardening/smol17_dataset_audit.json
```

All historical strict scores must remain identical. The new diagnostic metrics are separate. Old calibration collisions, if found, are reported, not silently removed.

## 4. Generate and audit discovery (CPU only)

```bash
mkdir -p data/gate1
python -m hypernetwork_plus.gate1_data prepare \
    --stage discovery --seed 310001 --nodes 6 --literal-bound 13 --per-family 32 \
    --exclude data/calibration/*.jsonl \
    --out data/gate1/discovery.jsonl
```

The output includes `discovery.audit.json`, with feature summaries, answer frequencies, canonical overlap counts and file hashes. Expect 192 problems; zero ID, graph-key and expression-key collisions; template overlap is permitted in the primary instance-level split. Inspect feature distributions and support without changing the dataset based on model intervention outcomes. Do not generate validation or confirmation yet.

## 5. GPU technical preflight (no effectiveness scores)

```bash
python -m hypernetwork_plus.gate1_preflight \
    --out results/gate0/hardening/smol17_preflight.json
```

All 24 non-null configurations exercised; baseline identity and exact restoration, state hashes, per-layer counts, finite audited activations and logits, audit-disabled reproducibility and measured timings. If any check fails or projected cost exceeds 12 hours, stop and send the report. Do not launch discovery until the review has accepted both the data audit and preflight. This is the final pre-Gate-1 checkpoint.

```bash
git add data/gate1/discovery.jsonl data/gate1/discovery.audit.json results/gate0/hardening/
git commit -m "Record Gate 0G data audit and all-gain technical preflight"
git push
```

## 6. Later: discovery runner, only after explicit review

```bash
python -m hypernetwork_plus.gate1 \
    --data data/gate1/discovery.jsonl \
    --preflight results/gate0/hardening/smol17_preflight.json \
    --out results/gate1/smol17_discovery
```

For a deliberately interrupted/resumed run, use `--max-new-calls 25` on the initial command to commit the first 25 cells and stop; add `--resume` on the identical subsequent command, omitting `--max-new-calls`. Do not analyse interim results. The resumed runner verifies dataset, source, bank, model, preflight and schedule hashes; never edit the ledger or mix experiments. A new output directory is required for a different experiment. Checkpointed cells already committed are never rerun. Unexpected hardware failure or interruption can lose an in-flight cell, which is recomputed on resume. The `runner.lock` prevents concurrent execution; do not copy the SQLite ledger while a writer is active. A quarantined run must not be resumed. A setup failure before ledger creation can leave an empty run directory; diagnose it and use a new directory instead of forcing a resume. A partial run due to budget exhaustion is not a full response matrix.

After a complete run, inspect `complete.json`, `rows.jsonl`, `correctness_matrix.csv` (U), `response_matrix.csv` (R), `run.json` and `ledger.sqlite3`. Then:

```bash
python -m hypernetwork_plus.gate1_analysis \
    --data data/gate1/discovery.jsonl --run results/gate1/smol17_discovery \
    --out results/gate1/smol17_discovery_analysis.json
```

The analysis reports hindsight opportunities, candidate static/family policies, diagnostic metrics and difficulty strata; it is discovery only. Do not treat it as a confirmatory H1 pass. Validation/confirmation need separate locked execution configurations and inference analysis, as recorded in the protocol.
