# Reproducibility and evidence scope

## What this release supports

The published matrices contain the same binary correctness and baseline-subtracted response cells as the archived experiments. The four primary datasets and completion records are included unchanged. The public verification script checks the inventory, SHA-256 checksums, the retained matrix hashes in original completion records, response subtraction, problem IDs/families, the known null/static/family/oracle counts and the totals of 648 distinct IDs and 15,240 cells. It does not execute a language model.

```bash
# At the repository root, on a clean checkout of v1.0.0
python3 scripts/verify_public_release.py
```

For the original NumPy-only retrospective analysis:

```bash
python3 -m venv ~/hypernetworkplus-audit-env
source ~/hypernetworkplus-audit-env/bin/activate
python -m pip install numpy
python scripts/gate1_consolidated_audit.py --selftest
OPENBLAS_NUM_THREADS=1 python scripts/gate1_consolidated_audit.py \
  --out results/gate1r/consolidated_audit_v1/reproduction_check.json
```

The existing script refuses to overwrite the report and constrains the output directory. Compare the reproduced `descriptive` dictionaries, geometry summaries, policy counts, and stability estimates to `results/gate1r/consolidated_audit_v1/report.json`. Exact integer counts should agree. Allow modest floating-point differences in spectral estimates/regression and inspect any policy-selection differences; record NumPy/BLAS versions rather than forcing agreement. Keep any reproduced output outside the release after checking it. The original report is exploratory and is not a preregistered new test.

The public snapshot preserves historical executable code and model locks. The original model execution environment was Python 3.12.3, PyTorch 2.8.0+cu128, Transformers 4.57.6, BF16 eager attention with deterministic greedy generation, batch one, on an RTX 4070 Laptop GPU (8 GB VRAM) under WSL2. See [sanitised historical dependency record](environment_record.txt) and the model revisions in `configs/`. The original instrumentation's package metadata is retained; the research release tag is not a claim that the original package became a production v1.0.0 library. To explore the historical implementation, create an isolated environment, install the appropriate PyTorch build and the package in editable mode, and consult the protocols. Do not write over archived outputs. Any GPU run is a new reproduction attempt, not a continuation of the closed campaign.

## What cannot be independently reproduced from this subset

- The raw-output parser/scorer replay, because raw model-generated rows and token streams are omitted.
- Exact adapter evaluation from stored checkpoints, because the nine adapter tensors are omitted. The training configuration, supervised data, training reports and numerical development matrix remain.
- Prompt observation feature replay and exact collection provenance verification, because the raw observation JSONL and ledgers are omitted. The reported analysis, collection completion records and original code remain.
- Resumption of historical SQLite-ledger jobs. Run locks and ledgers are omitted; a new run requires a fresh output directory.
- Original research conversations and private strategy assessment. The public report preserves their scientific formulation, mathematics and resulting decisions, not the complete conversations.

The public structural-refinement JSON is a documented derivative: one absolute script path in its `source_sha256` map is replaced by `scripts/gate1_structure_refinement.py`. The script digest and all scientific results are unchanged. The manifest records the original file digest and the new public file digest. Historical references to the original JSON digest therefore intentionally differ from the public derivative.

All remaining historical completion records and source hashes are evidence of what was archived at the time. They may refer to withheld bytes, the earlier README, private commit IDs or local environment paths. Do not rewrite original checksums to make all historical hash assertions appear locally satisfiable. `manifest.json` records the actual public inventory separately, and `SHA256SUMS` verifies that inventory. The original experimental tags are not public Git refs.

The original archive was not released in its entirety. Independent CPU analysis on released numerical evidence is distinct from a complete end-to-end reproduction. Neither the reports nor this guide claims a new successful GPU rerun, a confirmatory hypothesis pass, or universal scientific-domain applicability.
