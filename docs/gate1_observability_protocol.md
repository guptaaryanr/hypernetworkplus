# Hypernetwork+ | O0/O1/O2: bounded computational-observability diagnostic

**Status (2 December 2026):** Gate 1/1R feasibility campaign closed; H1 not passed. A final limited extension of the empirical response-geometry investigation, not a claim of a novel steering architecture. No Bank D, new solver training, new task families, or confirmation set generation. All existing artefacts remain frozen. The cost and selection rules below are new prospective rules for this *retrospective* diagnostic, not a preregistered hypothesis test on unseen data.

## O0: closest prior art and scope

Targeted searches of recent public research on early prediction of steering efficacy, adaptive intervention location, latent susceptibility, and reasoning control identified substantial overlap:

- Fan et al., **When is Your LLM Steerable?**, June 2026, https://arxiv.org/abs/2606.11599 (full HTML https://arxiv.org/html/2606.11599v1). ASTEER supplies 1.4M labelled steered generations; SteerBoost compares early steered/unsteered activations on the same token sequence and predicts intervention outcome, including on held-out concepts. Its search uses the predictor to select strength. Very close to our earlier proposed micro-probe approach; broad novelty is not supportable.
- Zhang et al., **SPARK: Susceptibility-Guided Profiling and Steering of Latent Reasoning States in Large Language Models**, July 2026, https://arxiv.org/abs/2607.10296 (https://arxiv.org/html/2607.10296v1). Forward-only profiling of reasoning states using length-controlled susceptibility and cross-layer coordination, and selective steering. Particularly relevant to the prompt-length confound and computational reasoning domain.
- Nelwan and Wicaksono, **Deployable Per-Instance Multi-Layer Activation Steering for Large Language Models**, August 2026, https://arxiv.org/abs/2608.08829. Gold-aware oracle, prompt-only ranking of layers and a short-pass adaptive gate for multilayer semantic steering.
- Nguyen and Le, **ATLAS: Verifier-Guided Adaptive Latent Activation Steering for Efficient LLM Reasoning**, first January 2026, revised June, https://arxiv.org/abs/2601.03093. Latent verifier and dynamic steering choices for reasoning and code.
- Billa, **Predicting Where Steering Vectors Succeed**, April 2026, https://arxiv.org/abs/2604.15557. Linear accessibility profile based on internal representations as a predictor of layer/concept steering effectiveness.
- Gadgil et al., **Where to Steer**, April 2026, https://arxiv.org/abs/2604.03867. Input-conditioned layer selection for alignment.
- Kortukov et al., **Predicting Future Behaviors in Reasoning Models Enables Better Steering**, June 2026, https://arxiv.org/abs/2606.11172. Future-behaviour probes guide candidate-sentence selection rather than relying on detection alone.
- Sun et al., **LLM Reasoning as Trajectories**, April 2026, https://arxiv.org/abs/2604.05655. Step-specific activation geometry, correctness prediction and trajectory-based steering.

This is a targeted overlap screen, not a systematic review or an exhaustive novelty determination. Related methods are not directly reproduced in this package. Do not claim novelty for hidden-state probing, short intervention probes, state-dependent control, or prediction of steering success. The narrower empirical question is whether *relative final exact-computation correctness across a finite bank of parameter-free branch gains* is predictable from prompt-only perturbation responses, conditional on input/embedding, confidence, contextual state and overall sensitivity. This is motivated by the existing paired response matrices and may support a useful negative or positive empirical study; it is not by itself a strong standalone architecture claim.

## O1/O2: exact historical replay, no new decoding

Use ONLY the two previously consumed Bank A SmolLM2 datasets (192 discovery + 192 validation), original model `31b70e2e869a7173562077fd711b654946d38674`, original complete correctness matrices, original `g0-4` compact integer-equation prompts, BF16, eager, batch one, four threads, greedy historical 128-token target generation. We do not re-generate these outcomes. Record hashes for both datasets, matrices, raw response files, prior audit, prior structural refinement, original model/configuration and execution source. Check archived prompts against reconstructed prompts and exact persistent state digest `2b7751c9a66a076eb438daf22b4ef82b2320e7d2e6cec493d0fabeb3aa9ddac4`. Match archived software and hardware metadata exactly, excluding model loading time. If environment differs, stop and review, not silently relax. No access to sealed compositions or confirmation problems. No new answers supplied to the observer.

Per problem, a single unmodified full-prompt no-cache forward followed by six forwards with one of the already defined Bank A `1.10` actions (all early/middle/late × attention/MLP). All passes use identical token sequences. Use the original branch hooks, validate actual targeted layer counts (one per layer, no generation), record time and memory. 384 × 7 = 2,688 primary forward calls; additional two-case smoke and session integrity comparisons are technical overhead, not additional science data. No generated prefix in this experiment. Record first-token agreement with archived greedy null generations only as a compatibility check, not as an input to the predictor. Require 100% for the two-case smoke and >=99% for full collection. Cache/no-cache numerical differences are possible; if compatibility fails, preserve results and stop for technical review. A matching first token does not prove full trajectory reproducibility. Check exact unmodified logits against legacy `Solver.logits` on the first sample, exact restoration per session, and unchanged full state. Technical smoke does not score policy utility.

Feature extraction is a pure function of prompt text and frozen model. No answer, correctness flags, solution traces, generated tokens, IDs or reference-derived difficulty used in observation or predictor features (IDs only identify rows, folds and fixed shuffle control). Prompt input baseline uses the earlier audit's input features with reference fields stripped; includes the generator's structural family, syntax, literal features. Thus it is a deliberately strong input/structural-label baseline, not a claim that labels are always available outside this benchmark.

### Fixed features and controls

1. **Prompt:** syntax/literals + uncontextualised embedding summaries (last position and mean over prompt tokens, hidden state 0).
2. **Confidence:** prompt block + log prompt length, entropy, top probability, top-two logit gap, top-5/top-20 mass, logit standard deviation.
3. **Hidden:** confidence + mean and final-token contextual vectors from hidden-state indices 8,16,24 (last is final normalised Llama stream). Each vector is encoded as log(1+RMS) and 16 deterministic signed random projections of RMS-normalised vector; seed 620001, same projection at each location. No data-driven feature search or PCA on test data.
4. **Magnitude:** hidden + aggregate sensitivity over the six probe actions: per-metric mean, mean absolute value and standard deviation. Each probe metric vector: relative L2 difference and cosine distance for each of six contextual summaries; relative L2 of centred final logits, Jensen-Shannon divergence, entropy/top-probability/top-two-gap differences, top-token change. These controls account for generic sensitivity and some uncertainty/length effects, not every possible confound.
5. **Fingerprint:** magnitude + ordered per-action deviations from the mean probe metric vector. This asks whether *which* probe causes a response adds information beyond pooled response magnitude. Six probes × 18 metrics.
6. **Shuffled fingerprint:** same representation/dimensionality but deterministic independent per-instance permutation of probe positions (seed from problem ID hash, not an input feature). Preserves aggregate statistics while disrupting action identity across problems.

All dimensions fixed before new observations. These summaries are deliberately low-dimensional and can miss relevant signals. An unsuccessful screen cannot disprove observability in general.

### Collection integrity and cost

Only write `results/gate1r/observability_v1/`. Commit source and protocol before collecting. Reuse transactional SQLite `Ledger`, one complete seven-pass observation per committed cell. Exclusive process lock, named smoke and collection directories, immutable config, exact resume, no overwrites. Stop between cases at two recorded active hours for full collection; 7,000 MiB peak reserved GPU limit. Startup, crash tails, last case and export overhead can exceed recorded budget; monitor actual wall time separately. Incomplete results may be resumed only inside this budget, never used to analyse a favourable subset. No score reporting during collection. Report measured wall times for baseline extraction and full observation; these are overhead estimates, not actual end-to-end performance advantages.

## O3/O4: exploratory prediction and decision

Use historical exact binary utilities U(i,a), row-centred to isolate relative action preference. Fit multi-output ridge with unpenalised action means. Training-only standardisation per feature, divide each block by sqrt(block dimension), fixed dual ridge penalty 0.02*N_train. No hyperparameter search or additional fits chosen after inspecting performance. Action ties by original order. Score the held-out selected action against the exact archived binary outcome. Compare to training-selected strongest static action over all 25 actions, null, nested cheaper observation/control predictors, and preserved older structural ridge (118/192 discovery CV, 119/192 historical validation; its original CV folds differ, so descriptive conservative benchmark only). Report all predictors, paired static wins/losses, relative-preference R2 versus the training mean action preference, squared error, action choices. The script uses the five template-grouped folds from the consolidated audit for discovery CV and trains on all discovery for a replay on historical validation. The historical validation results were already inspected; *neither* evaluation is fresh confirmation. Also report the subset of validation with novel canonical templates, and repeat with the six exact probe actions removed from the target action set (19 available actions) to distinguish prediction of unprobed outcomes. Restricted-bank analysis is auxiliary and cannot substitute for the full bank's gate. No pooling across backbones or protocols.

**Resource decision:** For hidden, magnitude, or fingerprint to advance, both discovery CV and historical validation replay must exceed the strongest applicable control (static, null, prior structural ridge and all simpler predictor configurations; also shuffled fingerprint for the full fingerprint) by at least 3 absolute pp. Each must have positive relative-preference R2 against static mean predictions and lower squared preference error than every applicable learned feature control. Choose cheapest passing candidate in that order. A passing aggregate magnitude model is not evidence of action-specific fingerprint information. A passing screen warrants a separately frozen fresh prospective test, not H1 or a new architecture claim. If none passes, stop; do not extend feature maps, try many hyperparameters or add banks to rescue the result. A generated-prefix study would require a new scientific justification given SteerBoost's prior art. No new full generations or fresh outcome evaluation are authorised by this package.

If a candidate warrants fresh testing, freeze its features, trained weights, policy, full-generation protocol, static and input-only comparators and compute-matched alternatives (including retry/verification where applicable). Test new instances before making any inference efficiency or organisational-control claim. Keep H1's prior >3 pp lower confidence bound against every static bank member unchanged. LoRA's prior advantage remains a relevant engineering comparator, distinct from the same-action-space scientific test.

## Local execution

From `gate1r` root with existing virtual environment:

```bash
python -m unittest discover -s tests -p 'test_gate1_observability.py' -v
git add scripts/gate1_observability.py docs/gate1_observability_protocol.md tests/test_gate1_observability.py
git commit -m "Freeze bounded prompt-only computational observability diagnostic"
python scripts/gate1_observability.py collect --smoke
python scripts/gate1_observability.py collect
# only if interrupted and within budget:
# python scripts/gate1_observability.py collect --resume
OPENBLAS_NUM_THREADS=1 python scripts/gate1_observability.py analyze
git add results/gate1r/observability_v1
git commit -m "Record bounded computational observability diagnostic"
git push
```

Eight new CPU-side tests passed in the assistant environment, including leakage-resistant feature construction, exact projection/contrast behavior, training-only scaling, synthetic selector success/failure and hook metadata validation. The actual GPU extraction and full local repository suite have not been executed by the assistant. No remote modification. The original solver, dataset and source hashes were checked against their archived repository records for compatibility in design; the local runner verifies actual bytes. In case of a smoke/setup error, preserve output and diagnose, do not change the bank or score partial outputs.
