from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from .io import read_jsonl, write_json


def bootstrap(values, rng, repetitions=2000):
    values = np.asarray(values, dtype=float)
    if not len(values):
        return {"n": 0, "estimate": None, "ci95": None}
    samples = rng.choice(values, size=(repetitions, len(values)), replace=True).mean(1)
    return {
        "n": len(values),
        "estimate": float(values.mean()),
        "ci95": np.quantile(samples, [0.025, 0.975]).tolist(),
    }


def _csv(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def _records(root, stage):
    path = Path(root) / stage / "merged.jsonl"
    return [r for r in read_jsonl(path) if r["status"] == "ok"] if path.exists() else []


def gate_difference_in_differences(rows, seed=42):
    """Matched prompt-pair (Pass3-Pass2) contrasts, never layer-as-sample tests.

    There are no Pass-1 gates. This estimates differential Pass2->3 gate change;
    causal claims require the separate randomized/deterministic interventions.
    """
    values, controls = {}, defaultdict(list)
    for row in rows:
        by_pass = defaultdict(list)
        for gate in row["gates"]:
            by_pass[gate["pass"]].append(gate["forget_l2"])
        if 2 in by_pass and 3 in by_pass:
            values[row["id"]] = float(np.mean(by_pass[3]) - np.mean(by_pass[2]))
        if row.get("matched_to"):
            controls[row["cohort"]].append(row)
    rng, output = np.random.default_rng(seed), {}
    target_rows = {r["id"]: r for r in rows if r["cohort"] == "Loop-Required"}
    for cohort, matches in sorted(controls.items()):
        for annotation in ("all", "Confident-Wrong@1", "Uncertain@1", "Flip@2", "Flip@3"):
            diffs = []
            for row in matches:
                target = row["matched_to"]
                if target not in values or row["id"] not in values or target not in target_rows:
                    continue
                if annotation != "all" and annotation not in target_rows[target].get(
                    "annotations", []
                ):
                    continue
                diffs.append(values[target] - values[row["id"]])
            output[f"{cohort}/{annotation}"] = bootstrap(diffs, rng)
    return output


def analyze(root, output, seed=42):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    report = {
        "seed": seed,
        "bootstrap_unit": "prompt or matched prompt pair",
        "notes": [
            "Confidence/entropy annotations can overlap.",
            "Gate DiD is observational Pass3-Pass2, not causal proof.",
            "Cohorts were selected for T1/T3 behavior; use independent task pools for population claims.",
        ],
    }
    coda = _records(root, "coda")
    trajectory, grouped = [], defaultdict(list)
    for row in coda:
        for readout in row["readouts"]:
            item = dict(
                id=row["id"],
                family=row["example"]["family"],
                cohort=row["cohort"],
                visit=readout["visit"],
                probability=readout["target_probability"],
                entropy=readout["entropy"],
                margin=readout["margin"],
            )
            for name, tracked in readout.get("tracked", {}).items():
                item[f"{name}_probability"] = tracked["probability"]
                item[f"{name}_rank"] = tracked["rank"]
            trajectory.append(item)
            grouped[(item["cohort"], item["visit"])].append(item)
    _csv(output / "coda_trajectories.csv", trajectory)
    features = []
    for row in coda:
        native = row["native"]
        first = native["1"]
        passes = sorted(native, key=int)
        margins = [native[p]["margin"] for p in passes]
        bridge = first.get("tracked", {}).get("bridge", {})
        features.append(
            dict(
                id=row["id"],
                family=row["example"]["family"],
                cohort=row["cohort"],
                answer_format=row["example"].get("metadata", {}).get("answer_format", "external"),
                target_rank_pass1=first["target_rank"],
                target_top5_pass1=first["target_rank"] <= 5,
                top_probability_pass1=first["top_probability"],
                entropy_pass1=first["entropy"],
                monotonic_native_margin=all(
                    a <= b for a, b in zip(margins, margins[1:], strict=False)
                ),
                bridge_rank_pass1=bridge.get("rank"),
                bridge_probability_pass1=bridge.get("probability"),
            )
        )
    _csv(output / "hypothesis_features.csv", features)
    if trajectory:
        fig, axes = plt.subplots(1, 3, figsize=(14, 4))
        for cohort in sorted({key[0] for key in grouped}):
            visits = sorted(v for c, v in grouped if c == cohort)
            for ax, metric in zip(axes, ("probability", "entropy", "margin"), strict=True):
                ax.plot(
                    visits,
                    [np.mean([r[metric] for r in grouped[(cohort, v)]]) for v in visits],
                    marker="o",
                    label=cohort,
                )
                ax.set(xlabel="Zero-based visit", ylabel=metric)
        axes[0].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(output / "coda_trajectories.png", dpi=180)
        plt.close(fig)
        families = sorted({r["family"] for r in trajectory})
        fig, axes = plt.subplots(len(families), 1, figsize=(9, 3.3 * len(families)), squeeze=False)
        for ax, family in zip(axes[:, 0], families, strict=True):
            family_rows = [
                r for r in trajectory if r["family"] == family and r["cohort"] == "Loop-Required"
            ]
            visits = sorted({r["visit"] for r in family_rows})
            for metric, label in (
                ("probability", "Target"),
                ("draft_probability", "Pass-1 draft"),
                ("bridge_probability", "Bridge first token"),
            ):
                points = [
                    (visit, [r[metric] for r in family_rows if r["visit"] == visit and metric in r])
                    for visit in visits
                ]
                points = [(visit, np.mean(values)) for visit, values in points if values]
                if points:
                    ax.plot([p[0] for p in points], [p[1] for p in points], marker="o", label=label)
            ax.set(title=family, xlabel="Zero-based visit", ylabel="Mean probability")
            if ax.lines:
                ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(output / "draft_bridge_by_family.png", dpi=180)
        plt.close(fig)
    gates = _records(root, "gates")
    gate_table, heat = [], defaultdict(list)
    for row in gates:
        for gate in row["gates"]:
            item = {k: v for k, v in gate.items() if k != "shares"}
            item.update(
                id=row["id"],
                cohort=row["cohort"],
                family=row["example"]["family"],
                **{f"share_{k}": v for k, v in gate["shares"].items()},
            )
            gate_table.append(item)
            heat[(row["cohort"], gate["layer"], gate["pass"])].append(gate["forget_l2"])
    _csv(output / "gate_dynamics.csv", gate_table)
    _csv(
        output / "message_routing.csv",
        [dict(id=r["id"], cohort=r["cohort"], **g) for r in gates for g in r["routing"]],
    )
    if gates and heat:
        report["gate_difference_in_differences"] = gate_difference_in_differences(gates, seed)
        cohorts = sorted({k[0] for k in heat})
        fig, axes = plt.subplots(1, len(cohorts), figsize=(4 * len(cohorts), 4), squeeze=False)
        for ax, cohort in zip(axes[0], cohorts, strict=True):
            layers, passes = sorted({k[1] for k in heat}), sorted({k[2] for k in heat})
            matrix = [[np.mean(heat[(cohort, layer, p)]) for layer in layers] for p in passes]
            im = ax.imshow(matrix, aspect="auto")
            ax.set(
                title=cohort,
                xlabel="Core layer",
                ylabel="Pass",
                xticks=range(len(layers)),
                xticklabels=layers,
                yticks=range(len(passes)),
                yticklabels=passes,
            )
            fig.colorbar(im, ax=ax, label="Mean forget-gate L2")
        fig.tight_layout()
        fig.savefig(output / "forget_gate_heatmap.png", dpi=180)
        plt.close(fig)
    causal, effects = [], defaultdict(list)
    for row in _records(root, "interventions"):
        base = row["baseline"]
        for effect in row["interventions"]:
            item = dict(
                id=row["id"],
                cohort=row["cohort"],
                family=row["example"]["family"],
                intervention=effect["name"],
                delta_accuracy=int(effect["correct"]) - int(base["correct"]),
                delta_probability=effect["delta_probability"],
                delta_margin=effect["delta_margin"],
            )
            causal.append(item)
            for group in ["all"] + row.get("annotations", []):
                effects[(row["cohort"], group, effect["name"])].append(item)
    _csv(output / "causal_effects.csv", causal)
    report["interventions"] = {
        "/".join(key): {
            metric: bootstrap([x[metric] for x in values], rng)
            for metric in ("delta_accuracy", "delta_probability", "delta_margin")
        }
        for key, values in sorted(effects.items())
    }
    by_family = defaultdict(list)
    for item in causal:
        by_family[(item["family"], item["cohort"], item["intervention"])].append(item)
    report["interventions_by_family"] = {
        "/".join(key): {
            metric: bootstrap([x[metric] for x in values], rng)
            for metric in ("delta_accuracy", "delta_probability", "delta_margin")
        }
        for key, values in sorted(by_family.items())
    }
    if causal:
        names = sorted({r["intervention"] for r in causal})
        means = [
            np.mean([r["delta_accuracy"] for r in causal if r["intervention"] == name])
            for name in names
        ]
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.barh(names, means)
        ax.axvline(0, color="black", linewidth=0.7)
        ax.set(xlabel="Paired accuracy change (all selected cohorts)")
        fig.tight_layout()
        fig.savefig(output / "intervention_effects.png", dpi=180)
        plt.close(fig)
    patch_rows = []
    for row in _records(root, "patches"):
        for patch in row["patches"]:
            patch_rows.append(
                dict(
                    id=row["id"],
                    family=row["example"]["family"],
                    cohort=row["cohort"],
                    name=patch["name"],
                    correct=patch["correct"],
                    probability=patch["target_probability"],
                    donor_probability=patch.get("tracked", {})
                    .get("donor_answer", {})
                    .get("probability"),
                    pair_status=row["pair_status"],
                )
            )
    _csv(output / "message_patches.csv", patch_rows)
    report["records"] = {
        stage: len(_records(root, stage)) for stage in ("coda", "gates", "interventions", "patches")
    }
    write_json(output / "statistics.json", report)
    return report


def precision_parity(bf16_path, reference_path):
    bf16, reference = (
        {r["id"]: r for r in read_jsonl(path) if r.get("status", "ok") == "ok"}
        for path in (bf16_path, reference_path)
    )
    if not reference or not set(reference) <= set(bf16):
        raise ValueError("Reference must contain a nonempty subset of BF16 IDs")
    output = {"n": len(reference), "passes": {}, "flip_disagreements": []}
    for t in ("1", "2", "3"):
        pairs = [(bf16[i]["scores"][t], reference[i]["scores"][t]) for i in reference]
        if any(a["target_id"] != b["target_id"] for a, b in pairs):
            raise ValueError(
                "Tokenizer/answer token IDs differ; precision parity is not comparable"
            )
        output["passes"][t] = {
            "accuracy_bf16": float(np.mean([a["correct"] for a, b in pairs])),
            "accuracy_native": float(np.mean([b["correct"] for a, b in pairs])),
            "prediction_disagreements": sum(a["prediction"] != b["prediction"] for a, b in pairs),
            "mean_abs_probability_difference": float(
                np.mean([abs(a["target_probability"] - b["target_probability"]) for a, b in pairs])
            ),
        }
    for id_ in sorted(reference):

        def flip(row):
            return not row["scores"]["1"]["correct"] and row["scores"]["3"]["correct"]

        if flip(bf16[id_]) != flip(reference[id_]):
            output["flip_disagreements"].append(id_)
    return output
