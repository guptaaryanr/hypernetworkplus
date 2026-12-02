# Gate 1 consolidated response-geometry audit (2 December 2026)

Status: retrospective exploratory analysis only. No new inference, training, test-set access beyond previously consumed datasets, or alteration of Gate 1/1R criteria. Historical Bank A/B and Gate 1R-C campaigns remain frozen. The assistant ran the reference calculations on the committed matrices via the GitHub connector using JavaScript. The accompanying independent Python/NumPy reproduction was CPU smoke-tested but has not been executed on the actual repository datasets in the assistant's container. It uses exact SVD rather than approximate power iteration, so spectral estimates can differ slightly. Preserve local results rather than forcing agreement.

## Corpus

Four disjoint problem-ID sets: A discovery (192 x 25), A validation (192 x 25), B development (192 x 11, including the parameter-free static A comparator), C discovery (72 x 49). Total 648 problems, 15,240 fixed correctness cells. Recomputed response matrices agree with baseline subtraction and ordered problem IDs. No additional ridge evaluations are counted in these matrices. The local script additionally checks completion metadata hashes. Each matrix is analysed separately; the models, scoring and generation protocols differ. No universal semantic-independence claim is made.

## Reference results

| Campaign | Null correct | Best fixed | Family hindsight | Instance oracle | Initially incorrect rescued by at least one action | Initially correct harmed by at least one action |
|---|---:|---:|---:|---:|---:|---:|
| A discovery | 107 | 123 | 132 | 171 | 64 | 102 |
| A validation | 90 | 108 | 117 | 157 | 67 | 84 |
| B development | 92 | 139 | 140 | 175 | 83 | 90 |
| C discovery | 49 | 55 | 61 | 67 | 18 | 44 |

B's 140/192 family oracle includes the historical Bank A static action. The earlier B-only family oracle is 139/192, tied with the best B static action. All oracles use hindsight.

## Geometry

Double-centre binary correctness (equivalent to double-centring baseline-subtracted response). Estimate top singular-mode energy fractions. Use 99 fixed-margin randomised matrices, produced by random two-row trades preserving all row/column totals, after 30N attempted trades, with 5N trades between draws. RNG is fixed xorshift32. These are descriptive simulations, not an independently registered significance test; chain mixing and exchangeability are not established. Row/column centring removes additive effects, not all nonlinear difficulty confounds. Fractions across different bank sizes are not directly comparable.

| Campaign | Top 3 observed | Top 3 null 95th percentile | Row effect fraction of total variance | Column effect fraction |
|---|---:|---:|---:|---:|
| A discovery | 34.84% | 24.20% | 51.88% | 4.37% |
| A validation | 37.80% | 25.29% | 56.73% | 3.60% |
| B development | 57.82% | 48.45% | 23.59% | 23.54% |
| C discovery | 25.75% | 23.97% | 59.60% | 1.93% |

A discovery/validation Pearson correlation of off-diagonal double-centred action correlations: 0.773; of marginal action accuracies: 0.965; of family-by-action residual means: 0.272. Across A discovery/validation and C on common Bank A actions, the off-diagonal correlations of correlation matrices are 0.259/0.319 respectively. These are descriptive, dependent entries, not independent samples. Backbone, prompt, scoring and problem-distribution differences confound cross-campaign comparisons.

## Predictability from input alone

Fit a multi-output ridge to row-centred correctness, with training-only standardisation, unpenalised intercept, L2 regularisation 0.25 times training sample size. No grid search. Four feature sets: family indicators; graph syntax and position/depth features; syntax plus literal-only features; syntax/literals plus privileged reference-solution numerical burden. Last model is a diagnostic oracle control, not an inference method. Group by canonical template for five folds (three for C), balanced approximately by family. Folds and feature map specified in code. Compare to training-selected static within the same folds. Accuracy counts are per problem, not per action.

| Campaign | Static | Family | Syntax | Syntax + literals | Privileged difficulty |
|---|---:|---:|---:|---:|---:|
| A discovery | 123 | 117 | 120 | 113 | 113 |
| A validation | 108 | 103 | 109 | 101 | 101 |
| B development | 139 | 133 | 131 | 132 | 132 |
| C discovery | 50 | 49 | 55 | 49 | 47 |

All input feature models have negative relative-preference out-of-sample R2 versus training mean action preference across the four individual crossfits. C syntax-only equals the full-data best static (55/72), not a demonstration of improvement over that action; the crossfit static loses due to selection instability. A discovery-to-validation replay (train solely on discovery): static 108, family 108, syntax 117, syntax+literal 115, privileged 114 /192. The validation set was already inspected in prior work, so this is not a new prospective test. Syntax-only negative preference R2 despite favourable selection accuracy. Novel-template subset 185: static 103, syntax 112.

## Response-conditioned prediction (oracle anchor probe)

For each of eight deterministic random half-bank partitions, use the known binary correctness of anchor actions to predict relative utilities on the other actions. Train ridge on other instances, grouped by canonical templates, or train on A discovery and evaluate A validation. Compare full anchor vector to scalar anchor success fraction and training-only best fixed action in the target bank. Same ridge regularisation. Each partition is a repeated measurement of the same cases; do not treat repetitions as independent. Test-time anchors include reference-based correctness unavailable in ordinary open-loop inference. These are diagnostic results and do not establish a practical controller. No claim of an advantage over best-of-N with verification or full-bank static.

| Campaign | Target-bank static | Anchor success fraction | Full anchor vector | Relative-preference R2, full vs scalar |
|---|---:|---:|---:|---:|
| A discovery CV | 60.22% | 66.08% | 70.44% | +6.68% |
| A validation CV | 50.52% | 59.11% | 60.55% | +6.78% |
| B development CV | 67.71% | 67.71% | 70.51% | +9.31% |
| C discovery CV | 70.14% | 71.18% | 69.97% | -12.25% |
| A discovery -> A validation | 53.65% | 59.96% | 61.78% | +7.92% |

The strongest new result is reproducibility of relative response structure within Bank A, not reliable input-conditioned policy utility. Prior Bank A frozen ridge was also evaluated on Bank B development: 121/192 versus 115/192 for the original static A (+3.125 pp, 95% descriptive interval -2.604 to +9.375 pp), but 139/192 for pooled_total_matched (ridge -9.375 pp, interval -18.229 to -0.521 pp). The earlier A validation comparison was +5.729 pp, with negative discovery CV. These are preserved candidates, not grounds to declare H1 passed.

## Decision

Close the present bounded feasibility campaign. Do not launch Bank D or full Hypernetwork+ training. Evidence of response covariance and oracle opportunity is not evidence of a reliably learnable, practically useful prompt-conditioned intervention policy. It is reasonable to retain the response-geometry finding as a narrower research direction or to design a genuinely new study on whether cheap, answer-independent observations of a model's execution predict intervention utility, with matched-cost static/retry/verifier baselines and fresh test data. Such a study is not authorised or validated by this retrospective audit. Stronger scientific backbones remain a separate option, not a reason to discard the stopping rule.

## Reproduce locally

From the gate1r worktree root (existing Python environment, NumPy installed):

```bash
python scripts/gate1_consolidated_audit.py --selftest
OPENBLAS_NUM_THREADS=1 python scripts/gate1_consolidated_audit.py
```

This writes exclusively to a new `results/gate1r/consolidated_audit_v1/report.json`, with source file hashes. It reads only the four explicitly enumerated datasets and matrices and their completion metadata. No existing file is modified. The script refuses to overwrite output. Commit the script, this document and the report after checking results. Five small CPU smoke checks passed in the assistant's container (centring, margin preservation, constant-target regression, template group separation, and tie ordering). Full repository execution remains to be verified locally.
