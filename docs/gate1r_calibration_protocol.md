# Gate 1R.1–2: baseline calibration protocol (v0.1)

Status: proposed calibration-only instrument. This is not a Gate 1R effectiveness protocol or an H1 test. Historical results remain anchored at `gate1-ab-frozen` (d728a83ca0bcc0f95837c5e2e8bc0f3894b64100). No historical source file or lock is overwritten.

## Fixed initial screen

Four frozen models: original revision-pinned SmolLM2-1.7B-Instruct and Qwen2.5-1.5B-Instruct; separately revision-pinned Qwen2.5-1.5B-MegaScience and Qwen2.5-Math-1.5B-Instruct. No quantisation, remote model code, tools, sampling, training or interventions. BF16, eager attention, greedy generation, batch one, four CPU threads, 256 generated tokens. Native chat templates; record their hashes. This is a common new protocol, not a reproduction of the old 128-token compact-work protocol.

- 48 fresh six-node integer graphs (8 per existing development family, seed 410001); exact historical instance ID exclusions recorded. No compositional holdout generation. No claim of template or semantic independence.
- 64 physics/engineering instances (8 per electrical/thermal × equilibrium/transient × 1/2-node stratum, seed 410002). Randomise shared row order once using seed 410003. These are development fixtures only.
- Equilibrium problems are nodal current/heat balances with positive conductances and a fixed boundary at every node. Transients ask for two simultaneous forward-Euler steps with positive capacities and stable steps. Exact rational references are separately checked with equilibrium residuals or an affine matrix power. Governing laws are provided; this screens applied calculation, not recall of physics laws. Electrical and thermal analogues share equations, so they do not constitute independent evidence for different computational structures.
- All models see the same rendered user prompts. Strict final-line integer parsing for arithmetic; strict numeric decimal/fraction parsing for physics with absolute tolerance 0.0005 in the specified units. Invalid output counts as incorrect. Record raw text, token IDs, strict validity, token cap, timing and memory. No alternative parser selection after looking at outcomes.
- Each model runs in a separate process. Technical smoke uses two predefined cases (part of the calibration set), not new scientific evidence. Complete run exports are required before comparison. This small calibration runner is not resumable; preserve incomplete attempts and use a new named attempt. Never overwrite an attempt.

## Advancement rule

Screen baseline competence only: favour a scientific candidate with meaningful non-saturated performance on multiple scientific strata (target roughly 25–75% aggregate, inspect easy and hard strata separately), high format validity (target at least 90%), and a feasible unquantised inference budget. Screen all four candidates before selecting one. Eight samples per stratum are coarse; use a fresh larger calibration set for final backbone/difficulty selection. If output-cap/format failures dominate, conduct a common, separately recorded calibration revision (e.g., 512-token budget) before any intervention effectiveness experiment. Do not alter the historical protocol or interpret calibration as confirmatory evidence.

The matched Qwen general/science comparison isolates architecture and nominal size, not all post-training differences. Comparing model-specific chat templates introduces another difference. Preserve all outcomes, even failures. No H1 threshold changes. The final Gate 1R effectiveness protocol, budgets, intervention bank, power analysis, semantic/template exclusions and frozen confirmation design remain to be established before interventions are scored.

Model references:
- https://huggingface.co/MegaScience/Qwen2.5-1.5B-MegaScience
- https://arxiv.org/abs/2507.16812
- https://huggingface.co/Qwen/Qwen2.5-Math-1.5B-Instruct
