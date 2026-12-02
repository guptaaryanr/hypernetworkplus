# Gate 1R: bounded diagnostic recalibration (v2)

## Findings motivating amendment

The first common 256-token screen gave zero strict scientific accuracy on all four models; three models had no valid scientific outputs. SmolLM2 had 14/64 valid scientific outputs and none correct. The specialist models frequently emit boxed numeric answers instead of the specified FINAL line. In MegaScience run1 metadata, EOS is only 151643; multiple recorded arithmetic outputs contain token 151645 before the 256-token cap, followed by another turn or repetitive text. Some outputs also contain genuine physics errors: treating a fixed boundary as the internal node, inventing additional nodes, or using the wrong balance equation. These are distinct issues. Preserve every original v1 result and its source hash; do not retrospectively replace scores.

## Diagnostic design

Fixed outcome-independent hash selection of two cases from each of 14 v1 families, seed namespace 410004: 12 arithmetic, 16 science. These are previously exposed calibration cases only, not fresh evidence. Each of four unchanged frozen model revisions executes 72 cells, paired by instance. Correct Qwen end-of-turn stopping by checking tokenizer special token `<|im_end|>` is ID 151645 and adding it to configured EOS if absent. Retain original and effective EOS metadata. Greedy, BF16, eager, batch one, no interventions or tools. Three conditions:

- original256: original prompts, repaired EOS, 256 tokens. Compare with v1 on the same cases; parser and EOS effects can be distinguished descriptively via strict and new scores, but there is no new independent evidence.
- original1024: same prompts and EOS, 1024 tokens. Measures additional generation budget under the new protocol.
- equations1024: physics only; same numerical payload and final-answer instruction, explicit flow equations and simultaneous updates supplied, 1024 tokens. This deliberately removes the need to formulate balances from prose. It is a representation-plus-scaffolding change, not a pure scientific domain effect.

Common answer extraction is terminal explicit numeric FINAL/FINAL ANSWER, a unique terminal numeric LaTeX box (including exact rational fractions), or a response consisting solely of a number. Reject ambiguous/conflicting answers, units, unsupported symbolic expressions, guesses from intermediate working. Use exact integer equality or unchanged absolute tolerance 0.0005 for science. Record strict v1-format accuracy separately. No reference-dependent parsing. Log cap hits, raw tokens/text, latency, memory, model locks, dataset/source fingerprints, and unique named attempts. Calibration subsets are not used to decide H1.

## Bounded decision

This is a single diagnostic repair. Before any intervention effectiveness experiment, select a viable protocol using baseline competence alone and generate a larger independent calibration set with new seeds and disjoint IDs. Target approximately 25–75% science accuracy, >=90% validity, low cap rate, and feasible throughput across multiple strata. If only explicit equations work, narrow the environment claim to computation given governing equations; it does not test physical model formulation. If only very long generation works, assess affordability before advancing. If no candidate has useful non-saturated performance, stop this local scientific benchmark investigation and reassess rather than iteratively tune against these 28 cases. No change to H1 thresholds, no interventions, no holdout access. Do not confuse this diagnostic with independent validation.

The nested package does not change any top-level Gate 1R Python source fingerprint used by v1. The historical model lock remains unchanged. The runner uses exclusive output paths; interrupted runs must be retained and repeated with a fresh attempt name (no resume). A smoke attempt is not a calibration result. This stage must run on the gate1r worktree.
