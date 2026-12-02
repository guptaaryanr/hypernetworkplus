# Gate 1F.2 — bounded offline structural refinement

Status: exploratory development analysis, not a confirmatory H1 test. The previous validation set had already been inspected. No new neural inference, new backbone training, or intervention-bank changes were performed in this analysis.

## Source records and evaluation boundary

- Discovery: `data/gate1/discovery.jsonl`, `results/gate1/smol17_discovery/correctness_matrix.csv`; 192 problems, 25 interventions, 4,800 binary outcomes. Dataset SHA-256 `35b531763ad88d5aa6835fe47576b44c31d8ccc1bd82c3a8667703b722bf9896`; matrix SHA-256 as recorded by completion metadata `f348d3fcf3d009d8a763f40e2ec7b103748682b6317a6ed842de11835475f93a`.
- Validation: `data/gate1/validation.jsonl`, `results/gate1/smol17_validation/correctness_matrix.csv`; 192 problems, 25 interventions, 4,800 binary outcomes. Dataset SHA-256 `47411e46e3f75b76526b17c0131a11a199cc084dd0e872752daddebe9d59a992`; matrix SHA-256 `69d676b2dfac393e0dfb6e0efb1f011f18c6b11179a4e8d53a5ab6ffcd9f1edd`.
- The two matrices were loaded from the committed repository and checked for matching ordered problem IDs, family labels, binary cells and bank order; there were no shared IDs, canonical graph keys or canonical expression keys across the combined set. Prior raw-result audits support use of these matrices. Local reproduction additionally checks recorded file hashes and response matrices.
- Strict exact answer correctness remains the primary utility. No result in this report establishes H1. The 256-token sensitivity report remains a separate auxiliary analysis.

## Fixed representation and exploratory screening rule

Five equally weighted, L2-normalised count-map blocks, using only graph structure:

1. Graph topology, operation regime, family, degree and depth histograms.
2. Ordered operations, position-specific operation and reference/literal masks, adjacent operator pairs.
3. Operation-conditioned dependency depths, distance to output, fanout and arity.
4. Dependency edge operator pairs, operand roles for subtraction, positional gaps, edge indices and joins.
5. Ordered input-to-output operator path signatures, with operand role for subtraction.

Literal magnitudes, reference answers, solution traces and reference-derived numerical difficulty are excluded. Problem IDs serve only as deterministic tie breakers; canonical template keys serve only to construct folds and audit overlap. The representation retains rendered topological assignment order, so it is not fully invariant to valid node reorderings. Its kernel is the mean of the five block-wise cosine similarities. This is one deliberately bounded feature map, not a search over graph embeddings.

Five folds are built within discovery by canonical template group, balanced approximately by family using seed 83101. Sizes: 42, 42, 36, 36, 36; 189 distinct canonical templates. For each fold, fit using the other folds only, including the static/family/regime comparator selection. No validation outcomes are used for fitting or hyperparameter selection. The hyperparameter grid is fixed at k = 16, 8, 4 for retrieval and lambda = 10, 1, 0.1 for kernel ridge. In a score tie, prefer stronger regularisation; action ties use canonical bank order. Out-of-fold scores used for selecting hyperparameters are development scores, not fully nested estimates of the chosen hyperparameter's generalisation.

Continuation screen used in this audit: both discovery cross-validation and exploratory validation must show at least +3 percentage points over their respective static comparator. This conservative screening decision was chosen for the bounded refinement; it is not the formal confirmatory H1 test, and should not be represented as an externally registered protocol or as a rejection proof. The two directions of evidence are reported even when they conflict.

## A. Response association

Use one deterministic representative per canonical template per split. Within each computational family, double-centre correctness (subtract row and action means, add grand mean) to isolate relative action preference from instance-wide success and family/action effects. This is equivalent to double-centring the null-subtracted response matrix. Compare pairwise graph similarity with mean dot product of these centred action vectors. Demean pair statistics within each family and pool. Permute whole response-vector labels within family, not pairs independently (999 permutations, seeds 83104 and 83105 respectively). One-sided descriptive permutation tail; exchangeability is an assumption, not proof of mechanism. The two analyses are exploratory and unadjusted.

| Split | Representatives | Within-family pairs | Pearson r | Permutation p |
|---|---:|---:|---:|---:|
| Discovery | 189 | 2883 | 0.04681456 | 0.003 |
| Validation | 190 | 2914 | 0.02091197 | 0.127 |

The weak positive association is not replicated convincingly.

## B. Within-family nearest-neighbour retrieval

Use the k most structurally similar training instances from the same family. Estimate action utility with an eight-observation global-prior pseudo-count. Choose the highest estimated utility. Tie break by canonical action order. Random-neighbour control uses the same family restriction, k, prior and selection rule, but random rather than nearest neighbours (200 draws, seed 83103).

Discovery cross-validation: k=16: 114/192; k=8: 115/192; k=4: 123/192. Selected k=4. Fold-fitted static: 123/192. Validation retrieval: 103/192 versus locked static 108/192 (13 wins, 18 losses, -2.604 pp; descriptive stratified bootstrap 95% interval -8.333 to +3.125 pp). Random control mean 103.33/192, empirical approximately central 95% range 95–111 successes. Retrieval does not beat random neighbourhoods or static here.

## C. Regularised structural prediction

Kernel ridge with a centred training kernel and unpenalised mean action utility, predicting all 25 binary utilities. No new neural weights. The final model is fitted on all 192 discovery examples, not validation.

Discovery cross-validation: lambda=10: 116/192; lambda=1: 118/192; lambda=0.1: 113/192. Selected lambda=1. Discovery CV difference from fold-fitted static: -5/192 (-2.604 pp; 17 wins, 22 losses). Validation: 119/192 (61.979%) versus static 108/192 (56.250%), +11/192 (+5.729 pp; 21 wins, 10 losses). Descriptive paired stratified bootstrap 95% interval +0.521 to +11.458 pp (10,000 draws, seed 91001). On 185 validation instances whose canonical template is absent from discovery, 114 versus 103 correct (+5.946 pp). This is a restricted subset of the same validation data, not a new replication.

| Validation family | Ridge | Static | Difference |
|---|---:|---:|---:|
| Aggregation/additive | 18/32 | 21/32 | -9.375 pp |
| Aggregation/conditional | 24/32 | 22/32 | +6.250 pp |
| Chain/conditional | 18/32 | 14/32 | +12.500 pp |
| Chain/multiplicative | 19/32 | 15/32 | +12.500 pp |
| Shared/additive | 24/32 | 21/32 | +9.375 pp |
| Shared/multiplicative | 16/32 | 15/32 | +3.125 pp |

Both selectors fail the conservative dual-screen rule. The ridge result is worth preserving, but its validation benefit conflicts with discovery cross-validation and its uncertainty interval does not establish a gain exceeding 3 pp. Validation was already used to motivate the feature exploration.

## Decision and carry-forward

Do not launch another large Bank A sweep or modify this structural predictor to chase a favourable outcome. Preserve the discovery-only lambda=1 ridge as a frozen exploratory candidate, eligible for a future bounded paired test on genuinely fresh data (potentially alongside Bank B evaluation), without further tuning on the current datasets. Such a test is a new prospective experiment, not a retrospectively successful screen. If it is later justified, compare null, fixed static and frozen ridge on identical unseen problems at the locked 128-token protocol. Full-bank independent confirmation, 3 pp lower-bound criterion against every static action, semantic/template controls and matched generation-budget sensitivity for that particular policy remain necessary for the original H1 claim. No Gate 2 yet.

Proceed to designing the preplanned bounded Bank B fallback (pooled and family-specific low-rank interventions, candidate ranks 4 and 8, fair active and stored/trainable parameter comparisons). Learned low-rank updates can introduce computational knowledge; they cannot support the same parameter-free mechanistic interpretation as Bank A. The actual training/evaluation protocol, budget and data isolation must be frozen before training. This document does not authorise neural training or new GPU calls.

## Local reproducibility

The reference numbers were independently calculated from the committed matrices by the assistant using a CPU-only JavaScript analysis. The accompanying Python/NumPy reproduction implements the same design; its three synthetic tests were executed successfully in the assistant's environment, but it has not been executed against the repository data there. Floating-point ordering and linear algebra implementation may cause minor tie-related discrepancies; preserve and review actual local outputs rather than overriding them to match the reference report. No existing repository files are replaced by this package.

```bash
python -m unittest discover -s tests -p 'test_gate1_structure_refinement.py' -v
OPENBLAS_NUM_THREADS=1 python scripts/gate1_structure_refinement.py --out results/gate1/smol17_structural_refinement.json
```

Review the generated report; do not overwrite prior results. Commit the new script, test, this document and the generated report separately.
