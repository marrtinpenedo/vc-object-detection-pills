"""The EXP-009 selection rule, shared by archival replay and new cohorts."""
from statistics import mean

from scripts.exp009_followup.recipes import CONFIRMATION_SEEDS

SENSITIVITY = "map_without_ibuphil_600_mg"
SEEDS = (2026, *CONFIRMATION_SEEDS)


def deltas(rows, variant, control, metric):
    return [rows[variant, seed][metric] - rows[control, seed][metric] for seed in SEEDS]


def adoption(rows, variant, control):
    official = deltas(rows, variant, control, "map")
    sensitivity = deltas(rows, variant, control, SENSITIVITY)
    return mean(official) >= .01 and mean(sensitivity) >= 0 and sum(d > 0 for d in official) >= 2


def choose(rows):
    """Apply the prespecified paired rule and rank eligible recipes by mean mAP."""
    matched = {"B": "A", "C": "A", "D": "B", "E": "C", "F": "D"}
    eligible = ["A"]
    for arm, control in matched.items():
        if adoption(rows, arm, control) and adoption(rows, arm, "A"):
            eligible.append(arm)
    winner = max(eligible, key=lambda arm: (mean(rows[arm, s]["map"] for s in SEEDS),
                                            mean(rows[arm, s][SENSITIVITY] for s in SEEDS), -ord(arm)))
    middle = sorted(SEEDS, key=lambda s: (rows[winner, s]["map"], rows[winner, s][SENSITIVITY], s))[1]
    return winner, middle, eligible


def score_winners(values, labels, cascade):
    """Use the declared validation scores for both detectors."""
    arm, seed, eligible = choose({key: values[label] for key, label in labels.items()})
    ranked = sorted(zip(SEEDS, cascade, strict=True), key=lambda pair: (
        values[pair[1]]["map"], values[pair[1]][SENSITIVITY], pair[0]))
    return {"yolo": labels[arm, seed], "cascade": ranked[1][1]}, eligible
