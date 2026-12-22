# Hypernetwork+

**Computational organisation in frozen neural networks**  
Completed independent feasibility investigation · November–December 2026 · Aryan Gupta

[![Research release](https://img.shields.io/badge/research-v1.0.0-informational)](https://github.com/guptaaryanr/hypernetworkplus/releases/tag/v1.0.0)
[![Software license](https://img.shields.io/badge/software-Apache%202.0-blue)](LICENSE)

Hypernetwork+ asks whether a small organiser can learn to reconfigure a frozen neural solver in a problem-dependent manner. The intended application was resource-efficient scientific and engineering reasoning. This repository documents the completed, bounded feasibility campaign: reversible internal interventions, controlled comparisons, the response structure they revealed, and the limits of predicting intervention effectiveness.

**The proposed full organiser was not implemented.** Reliable dynamic superiority over strong static alternatives was not established, and scientific-domain calibration did not justify a physics intervention campaign. Architectural development was closed on 2 December 2026. This is a research record, not a released trained architecture or peer-reviewed publication.

## Read the research

- [Scientific closure report (PDF)](docs/closure/scientific_closure_report.pdf) — original hypotheses and mathematical framework, methods, findings, limitations and closure decision.
- [Executive summary (PDF)](docs/closure/executive_summary.pdf) — two-page overview.
- [Reproducibility guide](docs/release/REPRODUCIBILITY.md) — CPU audit, evidence boundaries and historical procedures.
- [Public-release manifest](docs/release/manifest.json) — source archive provenance, exact retained files, revisions and omissions.

## Findings

The four completed paired response matrices comprise **648 distinct problem IDs and 15,240 fixed intervention evaluations**. Additional calibration, training, sparse policy evaluations and prompt-observability passes are not included in that count.

| Campaign | Problems × actions | Unmodified | Best fixed* | Instance oracle* |
|---|---:|---:|---:|---:|
| A discovery | 192 × 25 | 55.73% | 64.06% | 89.06% |
| A validation | 192 × 25 | 46.88% | 56.25% | 81.77% |
| B development (including A static) | 192 × 11 | 47.92% | 72.40% | 91.15% |
| C discovery | 72 × 49 | 68.06% | 76.39% | 93.06% |

\* Retrospective quantities, not deployable policy estimates. Different intervention banks, backbones and protocols; do not pool these accuracies. B's instance oracle includes the historical Bank A static comparator; the original narrower B-only oracle was 88.02%.

- A fixed middle-region MLP gain of 0.75 improved strict arithmetic accuracy by **8.33, 9.38 and 11.98 percentage points** on three separate datasets.
- Bank A's double-centred action-correlation structures agreed across discovery and validation (Pearson **r = 0.773**). Family-level residual agreement was much weaker (0.272). This is descriptive evidence within the tested setting, not a universal geometry or a proof of mechanistic modules.
- Bank B's pooled rank-24 adapter reached 72.40% versus 25.52% for matched family specialists. This comparison is specific to the tested training design.
- Bank C's richer finite intervention bank and the final prompt-observability investigation missed their advancement criteria. The original confirmatory threshold was not relaxed. None of H1–H6 was established as a confirmatory pass.

The [consolidated response-geometry audit](docs/gate1_consolidated_audit.md) and [machine-readable report](results/gate1r/consolidated_audit_v1/report.json) distinguish counterfactual opportunity, conditional predictability and realised selection. Ordinary answer diversity, calibration limitations, limited statistical power and strong static comparators remain important alternative explanations and limitations.

## Experimental programme

| Stage | Evidence |
|---|---|
| Gate 0: frozen backbone calibration and integrity | [Decision](docs/gate0_decision.md) |
| Bank A: single-region parameter-free gains | [Protocol](docs/gate1_protocol.md) · [Validation](results/gate1/smol17_validation_analysis.json) · [Structural refinement](docs/gate1_structural_refinement.md) |
| Bank B: low-rank adaptations and specialist routing | [Protocol](docs/gate1_bank_b_protocol.md) · [Training](docs/gate1_bank_b_training.md) · [Development analysis](results/gate1/bank_b/development_analysis.json) |
| Gate 1R: scientific calibration and parser/EOS repair | [Initial protocol](docs/gate1r_calibration_protocol.md) · [Repair](docs/gate1r_calibration_repair_v2.md) · [Comparison](results/gate1r/calibration_repair_v2/comparison_run1.json) |
| Bank C: coordinated multi-region branch gains | [Protocol](docs/gate1r_bankc_protocol.md) · [Discovery analysis](results/gate1r/bankc_v1/discovery/megascience15/n6/run1/analysis.json) |
| Consolidation and observability | [Audit](docs/gate1_consolidated_audit.md) · [Observability protocol](docs/gate1_observability_protocol.md) · [Final analysis](results/gate1r/observability_v1/analysis.json) |

## Repository layout

```text
configs/       Frozen model revisions and evaluation settings
data/          Procedural problems, reference solutions and manifests
docs/          Historical protocols and public closure reports
docs/release/  Public evidence manifest and reproduction guide
results/       Released numerical matrices, diagnostics and reported analyses
scripts/       Historical analysis tools and public verification utility
src/           Research implementation
tests/         Historical CPU-side and instrumentation tests
```

Historical documents and research code are retained for provenance. Some commands refer to the old branch, the original private history or withheld artifacts; the public reproduction guide supersedes those execution instructions for this release. The public research release version (`v1.0.0`) is separate from the original Python instrumentation package version (`0.0.1`).

## Reproduce the matrix-level audit

From a fresh checkout:

```bash
python3 scripts/verify_public_release.py
python3 -m venv ~/hypernetworkplus-audit-env
source ~/hypernetworkplus-audit-env/bin/activate
python -m pip install numpy
python scripts/gate1_consolidated_audit.py --selftest
OPENBLAS_NUM_THREADS=1 python scripts/gate1_consolidated_audit.py \
  --out results/gate1r/consolidated_audit_v1/reproduction_check.json
```

The first check is standard-library only. The audit reads the released matrices, reference datasets and completion metadata; no foundation-model downloads or GPU required. The output path must be fresh. Move the reproduced output out of the checkout after comparison, and do not overwrite the archived report. See the [reproducibility guide](docs/release/REPRODUCIBILITY.md) for scope and numerical tolerances.

## Evidence boundary and provenance

This is a curated subset exported from the completed private archive. The original A/B campaign was frozen at `d728a83ca0bcc0f95837c5e2e8bc0f3894b64100`; the experimental closure was frozen at `19418e3f1e116d3a2c5a6f6dab4d933ded739621`. Those are historical identifiers, **not commits in this public repository**. The actual source archive commit and released file hashes appear in the [manifest](docs/release/manifest.json). The original history and original report editions remain preserved privately.

The release intentionally omits raw model-generated rows, prompt-observation records, binary ledgers, adapter weights, research conversation exports and the internal publication assessment. Some historical hash records and scripts consequently refer to unavailable artifacts. Their retained bytes are not rewritten to simulate complete reproduction. Published numerical data permit independent matrix-level analysis, not independent re-scoring of raw generations, retraining from the exact saved adapters or reproduction of hidden-state feature collection from the omitted records. No model weights are bundled.

## Citation and licensing

Use [CITATION.cff](CITATION.cff) and cite the public version or exact public commit. The original software is licensed under [Apache 2.0](LICENSE); original reports, procedural datasets and authored numerical compilations are offered under [CC BY 4.0, within the stated scope](DATA_AND_REPORT_LICENSE.md). See [NOTICE](NOTICE) for pinned upstream models, attribution and licensing boundaries. Third-party content and rights are not relicensed by this release.

No DOI, peer-reviewed publication, new benchmark pass or universal scientific-domain claim is asserted.
