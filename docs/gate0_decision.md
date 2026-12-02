# Hypernetwork+ | Gate 0 Decision Record

**Date:** 26 November 2026  
**Decision:** PASS  
**Next stage:** Gate 1 — Intervention feasibility

## Primary backbone

- Model: HuggingFaceTB/SmolLM2-1.7B-Instruct
- Revision: `31b70e2e869a7173562077fd711b654946d38674`
- Architecture: Llama, 24 layers
- Parameters: 1,711,376,384
- Benchmark: Six-node integer computational graphs
- Literal range: 0–12
- Prompt style: Equations
- Response format: Compact, g0-4
- Maximum generated tokens: 128

## Secondary backbone

- Model: Qwen/Qwen2.5-1.5B-Instruct
- Revision: `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`
- Architecture: Qwen2, 28 layers
- Parameters: 1,543,714,304
- Benchmark: Four-node integer computational graphs
- Literal range: 0–12
- Prompt style: Equations
- Response format: Work, g0-3
- Maximum generated tokens: 128

## Execution environment

- Hardware: Zohrawar, NVIDIA RTX 4070 Laptop GPU, 8 GB VRAM
- Operating system: Ubuntu 24.04.5 LTS, WSL2
- Python: 3.12.3
- PyTorch: 2.8.0+cu128
- Transformers: 4.57.6
- Precision: BF16
- Attention implementation: Eager
- Decoding: Deterministic greedy
- Batch size: 1
- CPU threads: 4
- Quantisation: None

## Calibration results

| Metric | SmolLM2 | Qwen |
|---|---:|---:|
| Evaluation instances | 192 | 192 |
| Accuracy | 52.60% | 32.81% |
| Valid-answer rate | 98.44% | 100% |
| Token-cap rate | 2.08% | 0% |
| Families within target accuracy regime | 6/6 | 4/6 |
| Global answer prior | 2.08% | 3.13% |
| Family answer prior | 0.52% | 1.04% |
| Mean inference time | 3.768 s | 4.128 s |
| Median inference time | 3.794 s | 3.800 s |
| P95 inference time | 5.784 s | 7.719 s |
| Peak reserved VRAM | 3,436 MiB | 3,006 MiB |
| Estimated Gate 1 discovery time | 5.02 h | 5.50 h |

Calibration datasets:
- `data/calibration/check_n6_compact.jsonl`
- `data/calibration/check_n4_integer.jsonl`

SmolLM2 calibration SHA-256:
`e5eecb5613b076f3f80ae1a20d1bda196a1819efc1584b2e138ae191b3d52070`

Qwen calibration SHA-256:
`e18dde356d472d57167c51fc72b04fac7240290946b4dcdbdb62dd321eae8050`

## Intervention integrity

Both backbones passed all six region-target integrity configurations across two independent model processes.

Identity equivalence, finite activations, non-null logit changes, exact baseline restoration, persistent model-state integrity and cross-process reproducibility were confirmed.

| Region | SmolLM2 layers | Qwen layers |
|---|---|---|
| Early | 0–7 | 0–8 |
| Middle | 8–15 | 9–17 |
| Late | 16–23 | 18–27 |

Supporting reports:
- `results/gate0/smol17_integrity_A.json`
- `results/gate0/smol17_integrity_B.json`
- `results/gate0/qwen15_integrity_A.json`
- `results/gate0/qwen15_integrity_B.json`

## Methodological amendments

- Ordinary integer arithmetic replaces modular arithmetic in the primary benchmark to reduce instruction-following confounds.
- SmolLM2 uses six-node problems and compact working.
- Qwen retains four-node problems and the original working format.
- Backbone selection is based on baseline competence, resource feasibility and technical integrity, not intervention effectiveness.
- All previous calibration results are retained.

## Outstanding limitations

- Full semantic equivalence and template-level exclusion remain unimplemented.
- Different backbone calibration protocols preclude attributing cross-backbone performance differences solely to architecture.
- Intermediate response formatting is not consistently followed.
- Intervention-induced changes in formatting, generation length and truncation must be monitored.
- Resource estimates exclude measured intervention-specific overhead.
- Integrity tests establish reversibility under the tested configurations, not beneficial computational reorganisation.

## Gate 1 authorisation

Proceed with SmolLM2 as the primary backbone and a fixed bank of 25 parameter-free interventions, including the null intervention.

Initial discovery budget: 12 local execution hours.

The minimum meaningful structural advantage remains three absolute percentage points over the best static intervention.

No claim concerning H1–H6 has yet been empirically established.