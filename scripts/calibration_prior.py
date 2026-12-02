import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from hypernetwork_plus.problems import read_jsonl


def mode(values):
    counts = Counter(values)

    # Deterministic tie-breaking.
    return min(
        counts,
        key=lambda v: (-counts[v], v)
    )


if len(sys.argv) != 3:
    raise SystemExit(
        "Usage: python scripts/calibration_prior.py "
        "DEVELOPMENT.jsonl EVALUATION.jsonl"
    )

development = read_jsonl(sys.argv[1])
evaluation = read_jsonl(sys.argv[2])

assert not (
    {x["id"] for x in development}
    & {x["id"] for x in evaluation}
), "Dataset overlap detected"

groups = defaultdict(list)

for x in development:
    groups[x["family"]].append(x["answer"])

global_prior = mode(
    [x["answer"] for x in development]
)

family_priors = {
    family: mode(answers)
    for family, answers in groups.items()
}

global_accuracy = sum(
    x["answer"] == global_prior
    for x in evaluation
) / len(evaluation)

family_accuracy = sum(
    x["answer"] == family_priors[x["family"]]
    for x in evaluation
) / len(evaluation)

report = {
    "development_n": len(development),
    "evaluation_n": len(evaluation),
    "global_prior": global_prior,
    "family_priors": family_priors,
    "global_prior_accuracy": global_accuracy,
    "family_prior_accuracy": family_accuracy,
}

print(json.dumps(report, indent=2))