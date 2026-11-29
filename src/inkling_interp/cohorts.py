from __future__ import annotations

from collections import Counter, defaultdict


def classify(scores, config):
    a, b, c = (scores[str(t)] for t in (1, 2, 3))
    annotations = []
    if not a["correct"] and a["top_probability"] >= config["confident_probability"]:
        annotations.append("Confident-Wrong@1")
    if a["entropy"] >= config["uncertain_entropy"]:
        annotations.append("Uncertain@1")
    # These annotations may overlap; confidence and entropy are different quantities.
    if (
        not a["correct"]
        and c["correct"]
        and a["margin"] <= config["wrong_margin"]
        and c["margin"] >= config["correct_margin"]
    ):
        return "Loop-Required", ["Flip@2" if b["correct"] else "Flip@3"] + annotations
    if all(s["correct"] for s in (a, b, c)) and a["margin"] >= config["easy_margin"]:
        return "Loop-Invariant", annotations
    if a["correct"] and not c["correct"]:
        return "Loop-Degraded", annotations
    if not any(s["correct"] for s in (a, b, c)):
        return "Always-Fail", annotations
    return "Unassigned", annotations


def build_cohorts(rows, config):
    buckets = defaultdict(list)
    for row in sorted(rows, key=lambda r: r["id"]):
        if row.get("status") != "ok":
            continue
        cohort, annotations = classify(row["scores"], config)
        row = dict(row, cohort=cohort, annotations=annotations)
        buckets[cohort].append(row)
    # Round-robin task families prevents a large family exhausting the target budget.
    by_family = defaultdict(list)
    for row in buckets["Loop-Required"]:
        by_family[row["example"]["family"]].append(row)
    required = []
    while len(required) < config["cohort_limit"] and any(by_family.values()):
        for family in sorted(by_family):
            if by_family[family] and len(required) < config["cohort_limit"]:
                required.append(by_family[family].pop(0))
    selected = list(required)
    match_report = []
    for control in ("Loop-Invariant", "Always-Fail"):
        available = {r["id"]: r for r in buckets[control]}
        for target in required:
            candidates = [
                r
                for r in available.values()
                if r["example"]["family"] == target["example"]["family"]
                and r["example"].get("metadata", {}).get("answer_format")
                == target["example"].get("metadata", {}).get("answer_format")
                and abs(r["prompt_tokens"] - target["prompt_tokens"]) <= config["length_tolerance"]
            ]
            if candidates:
                match = min(
                    candidates,
                    key=lambda r: (abs(r["prompt_tokens"] - target["prompt_tokens"]), r["id"]),
                )
                selected.append(dict(match, matched_to=target["id"]))
                del available[match["id"]]
            else:
                match_report.append({"target": target["id"], "missing_control": control})
    selected += buckets["Loop-Degraded"][: config["cohort_limit"]]
    return selected, {
        "available": dict(Counter({k: len(v) for k, v in buckets.items()})),
        "selected": dict(Counter(r["cohort"] for r in selected)),
        "unmatched": match_report,
    }
