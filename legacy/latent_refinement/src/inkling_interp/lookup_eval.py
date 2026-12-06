"""Lookup pilot, message interventions, and family-level statistical summaries."""

from __future__ import annotations

import collections
import copy

import numpy as np
import torch

from .io import digest
from .lookup_data import LABELS, encode_role
from .lookup_hooks import CHANNELS, MessageCapture, MessagePatch
from .metrics import token_metrics


def score(logits, role, tokens, case):
    result = token_metrics(logits, tokens[role["example"]["answer"]])
    label = next((label for label, token in tokens.items() if token == result["prediction"]), None)
    semantic = role["choices"][LABELS.index(label)] if label else None
    kinds = {
        case["roles"]["recipient"]["answer"]: "recipient_answer",
        case["counterfactual_answer"]: "redirected_answer",
        case["donor_answer"]: "donor_answer",
    }
    result.update(
        label=label,
        semantic_answer=semantic,
        valid_format=label is not None,
        outcome=kinds.get(semantic, "other_choice" if label else "invalid_format"),
        donor_label_copy=label == case["roles"]["donor"]["example"]["answer"],
    )
    candidate_logits = logits[[tokens[x] for x in LABELS]].float()
    result["choice_conditional_probabilities"] = candidate_logits.softmax(-1).tolist()
    result["choice_ranked_correct"] = (
        LABELS[int(candidate_logits.argmax())] == role["example"]["answer"]
    )
    result["prediction_text"] = None  # Populated by evaluator, not used as an answer parser.
    return result


@torch.inference_mode()
def short_generation(wrapper, encoded, count):
    ids = encoded.inputs["input_ids"].clone()
    generated = []
    for _ in range(count):
        with wrapper.passes(3):
            z = wrapper.model(
                input_ids=ids,
                attention_mask=torch.ones_like(ids),
                use_cache=False,
                logits_to_keep=1,
            ).logits[0, -1]
        token = int(z.argmax())
        generated.append(token)
        if token in set(wrapper.tokenizer.all_special_ids):
            break
        ids = torch.cat((ids, torch.tensor([[token]], device=ids.device)), dim=-1)
    return dict(token_ids=generated, text=wrapper.tokenizer.decode(generated))


def conditions(settings):
    for p in settings["passes"]:
        for anchor in settings["anchors"]:
            yield dict(
                name=f"self_p{p}_{anchor}",
                target_pass=p,
                anchor=anchor,
                channels=CHANNELS,
                mode="self",
            )
            for channels in settings["channel_groups"]:
                for mode in settings["controls"]:
                    yield dict(
                        name=f"{mode}_p{p}_{anchor}_{'-'.join(channels)}",
                        target_pass=p,
                        anchor=anchor,
                        channels=channels,
                        mode=mode,
                    )


@torch.inference_mode()
def hook_smoke(wrapper, case, config):
    previous = wrapper.settings
    wrapper.settings = dict(previous, response_prefix=case["response_prefix"])
    try:
        encoded, _, positions = encode_role(
            wrapper.tokenizer,
            wrapper.settings,
            case["roles"]["recipient"],
            wrapper.input_device,
            wrapper.processor,
        )
        with MessageCapture(wrapper, positions) as capture:
            baseline = wrapper.forward(encoded, 3, validate_answer_boundary=False)
        expected = 2 * (wrapper.end - wrapper.start) * len(CHANNELS) * len(positions)
        if len(capture.messages) != expected:
            raise RuntimeError("Hook smoke: incomplete retrieved-message capture")
        checks = []
        for p in (2, 3):
            for anchor in positions:
                with MessagePatch(
                    wrapper,
                    capture.messages,
                    capture.messages,
                    positions,
                    target_pass=p,
                    channels=CHANNELS,
                    anchor=anchor,
                    mode="self",
                ) as patch:
                    logits = wrapper.forward(encoded, 3, validate_answer_boundary=False)
                error = float((logits - baseline).abs().max())
                if error > config["lookup"]["identity_tolerance"] or patch.hits != 4 * (
                    wrapper.end - wrapper.start
                ):
                    raise RuntimeError(f"Hook smoke: self-patch parity failed ({error})")
                checks.append(
                    dict(target_pass=p, anchor=anchor, max_abs_error=error, hits=patch.hits)
                )
        return dict(messages=len(capture.messages), identities=checks, positions=positions)
    finally:
        wrapper.settings = previous


@torch.inference_mode()
def evaluate_case(wrapper, case, config, stage):
    settings = config["lookup"]
    previous = wrapper.settings
    wrapper.settings = dict(previous, response_prefix=case["response_prefix"])
    try:
        encoded, tokens, positions, captures, native = {}, {}, {}, {}, {}
        for name, role in case["roles"].items():
            e, t, pos = encode_role(
                wrapper.tokenizer, wrapper.settings, role, wrapper.input_device, wrapper.processor
            )
            encoded[name], tokens[name], positions[name] = e, t, pos
        recipient = case["roles"]["recipient"]
        for name, role in case["roles"].items():
            native[name] = {}
            passes = (1, 2, 3) if stage == "pilot" or name == "recipient" else (3,)
            for p in passes:
                if p == 3 and stage == "main":
                    with MessageCapture(wrapper, positions[name]) as capture:
                        logits = wrapper.forward(encoded[name], p, validate_answer_boundary=False)
                    captures[name] = capture.messages
                    expected = (
                        2 * (wrapper.end - wrapper.start) * len(CHANNELS) * len(positions[name])
                    )
                    if len(capture.messages) != expected:
                        raise RuntimeError("Incomplete pass/channel/position message capture")
                else:
                    logits = wrapper.forward(encoded[name], p, validate_answer_boundary=False)
                metrics = score(logits, role, tokens[name], case)
                metrics["prediction_text"] = wrapper.tokenizer.decode([metrics["prediction"]])
                native[name][str(p)] = metrics
                if name == "recipient" and p == 3:
                    clean = logits.detach().clone()
        row = dict(
            id=case["id"],
            family_id=case["family_id"],
            seed=case["seed"],
            permutation=case["permutation"],
            arm=case["arm"],
            prefix_index=case["prefix_index"],
            response_prefix=case["response_prefix"],
            status="ok",
            native=native,
            positions=positions,
            recipient_answer=recipient["answer"],
            counterfactual_answer=case["counterfactual_answer"],
            donor_answer=case["donor_answer"],
            donor_bridge=case["donor_bridge"],
            donor_label_collision=(
                recipient["choices"][LABELS.index(case["roles"]["donor"]["example"]["answer"])]
                == case["counterfactual_answer"]
            ),
        )
        row["primary_eligible"] = (
            native["recipient"]["3"]["correct"] and native["donor"]["3"]["correct"]
        )
        row["native_flip"] = (
            not native["recipient"]["1"]["correct"] and native["recipient"]["3"]["correct"]
        )
        if stage == "pilot":
            # Two representative continuations per arm/prefix, selected by ID
            # rather than by success; diagnostic only, not semantic rescoring.
            if case["permutation"] == 0 and case["family_id"].endswith("0000"):
                row["generated_samples"] = {
                    name: short_generation(wrapper, encoded[name], settings["generation_tokens"])
                    for name in ("recipient", "donor")
                }
            return row
        row["interventions"] = []
        for condition in conditions(settings):
            spec = copy.deepcopy(condition)
            mode = spec["mode"]
            source = captures["unrelated"] if mode == "unrelated" else captures["donor"]
            noise_seed = int(digest([case["family_id"], case["permutation"], spec["name"]])[:8], 16)
            with MessagePatch(
                wrapper,
                captures["recipient"],
                source,
                positions["recipient"],
                seed=noise_seed,
                **{k: v for k, v in spec.items() if k != "name"},
            ) as patch:
                logits = wrapper.forward(encoded["recipient"], 3, validate_answer_boundary=False)
            expected = (wrapper.end - wrapper.start) * len(spec["channels"])
            if patch.hits != expected:
                raise RuntimeError(f"Patch hit {patch.hits} gates, expected {expected}")
            result = score(logits, recipient, tokens["recipient"], case)
            result["prediction_text"] = wrapper.tokenizer.decode([result["prediction"]])
            result.update(
                spec,
                hits=patch.hits,
                noise_seed=noise_seed,
                clean_reference_edit_l2_mean=float(np.mean(patch.clean_norms)),
            )
            if mode == "self":
                error = float((logits - clean).abs().max())
                if error > settings["identity_tolerance"]:
                    raise RuntimeError(f"Self-message patch changed logits by {error}")
                result["identity_max_abs_error"] = error
            row["interventions"].append(result)
        return row
    finally:
        wrapper.settings = previous


def select_pilot(rows, settings):
    groups = collections.defaultdict(list)
    for row in rows:
        groups[(row["arm"]["hops"], row["arm"]["distractors"], row["prefix_index"])].append(row)
    report = []
    for (hops, distractors, prefix_index), data in sorted(groups.items()):
        metrics = [r["native"][role]["3"] for r in data for role in ("recipient", "donor")]
        value = dict(
            arm=dict(hops=hops, distractors=distractors),
            prefix_index=prefix_index,
            response_prefix=data[0]["response_prefix"],
            records=len(data),
            format_compliance=float(np.mean([m["valid_format"] for m in metrics])),
            pair_accuracy=float(np.mean([r["primary_eligible"] for r in data])),
            t3_accuracy=float(np.mean([r["native"]["recipient"]["3"]["correct"] for r in data])),
            t1_accuracy=float(np.mean([r["native"]["recipient"]["1"]["correct"] for r in data])),
        )
        value["gain"] = value["t3_accuracy"] - value["t1_accuracy"]
        value["eligible"] = (
            value["format_compliance"] >= settings["minimum_format_compliance"]
            and value["pair_accuracy"] >= settings["minimum_pair_accuracy"]
            and value["t3_accuracy"] >= settings["minimum_t3_accuracy"]
            and value["gain"] >= settings["minimum_t3_minus_t1"]
        )
        report.append(value)
    eligible = [r for r in report if r["eligible"]]
    # No intervention outcomes are measured or used for selection.
    selected = (
        max(
            eligible,
            key=lambda r: (
                r["gain"],
                r["pair_accuracy"],
                r["format_compliance"],
                -r["prefix_index"],
                -r["arm"]["distractors"],
            ),
        )
        if eligible
        else None
    )
    return dict(
        pilot_groups=report,
        selected=selected,
        status="ready" if selected else "blocked_pilot_quality",
    )


def family_bootstrap(values, families, repetitions, seed=42):
    grouped = collections.defaultdict(list)
    for value, family in zip(values, families, strict=True):
        grouped[family].append(value)
    means = np.array([np.mean(grouped[f]) for f in sorted(grouped)])
    if not len(means):
        return dict(families=0, estimate=None, ci95=None)
    rng = np.random.default_rng(seed)
    samples = rng.choice(means, size=(repetitions, len(means)), replace=True).mean(axis=1)
    return dict(
        families=len(means),
        estimate=float(means.mean()),
        ci95=np.quantile(samples, [0.025, 0.975]).tolist(),
    )


def summarize(rows, settings, include_seeds=True):
    report = dict(
        records=len(rows),
        families=len({r["family_id"] for r in rows}),
        primary_eligible_records=sum(r["primary_eligible"] for r in rows),
        bootstrap_unit="independent problem family; label permutations stay together",
        point_estimate="equal weight per family, averaging its eligible permutations",
        primary_population="recipient and donor both correct at native T3",
        primary_metric="redirected_answer rate minus random/unrelated control rate",
        intervals="exploratory 95% family bootstrap; not multiplicity-adjusted",
        populations={},
    )
    repetitions = settings["bootstrap_repetitions"]
    for population in ("all_valid", "primary", "primary_no_label_collision", "native_flip"):
        data = [
            r
            for r in rows
            if population == "all_valid"
            or (population == "primary" and r["primary_eligible"])
            or (
                population == "primary_no_label_collision"
                and r["primary_eligible"]
                and not r["donor_label_collision"]
            )
            or (population == "native_flip" and r["primary_eligible"] and r["native_flip"])
        ]
        summary = dict(
            records=len(data),
            families=len({r["family_id"] for r in data}),
            native_accuracy={},
            conditions={},
            paired_redirect_contrasts={},
        )
        for p in (1, 2, 3):
            summary["native_accuracy"][str(p)] = family_bootstrap(
                [r["native"]["recipient"][str(p)]["correct"] for r in data],
                [r["family_id"] for r in data],
                repetitions,
            )
        summary["native_format_compliance"] = {
            str(p): family_bootstrap(
                [r["native"]["recipient"][str(p)]["valid_format"] for r in data],
                [r["family_id"] for r in data],
                repetitions,
            )
            for p in (1, 2, 3)
        }
        summary["native_choice_ranked_accuracy_secondary"] = {
            str(p): family_bootstrap(
                [r["native"]["recipient"][str(p)]["choice_ranked_correct"] for r in data],
                [r["family_id"] for r in data],
                repetitions,
            )
            for p in (1, 2, 3)
        }
        names = sorted({x["name"] for r in data for x in r["interventions"]})
        indexed = {r["id"]: {x["name"]: x for x in r["interventions"]} for r in data}
        families = [r["family_id"] for r in data]
        for name in names:
            metrics = [indexed[r["id"]][name] for r in data]
            summary["conditions"][name] = {
                outcome: family_bootstrap(
                    [x["outcome"] == outcome for x in metrics], families, repetitions
                )
                for outcome in (
                    "redirected_answer",
                    "donor_answer",
                    "recipient_answer",
                    "other_choice",
                    "invalid_format",
                )
            }
            summary["conditions"][name]["donor_label_copy"] = family_bootstrap(
                [x["donor_label_copy"] for x in metrics],
                families,
                repetitions,
            )
            if name.startswith("donor_"):
                for control in ("random", "unrelated"):
                    other = control + name[len("donor") :]
                    differences = [
                        int(indexed[r["id"]][name]["outcome"] == "redirected_answer")
                        - int(indexed[r["id"]][other]["outcome"] == "redirected_answer")
                        for r in data
                    ]
                    summary["paired_redirect_contrasts"][name + "_minus_" + control] = (
                        family_bootstrap(differences, families, repetitions)
                    )
        report["populations"][population] = summary
    if include_seeds:
        report["by_seed"] = {
            str(seed): summarize([r for r in rows if r["seed"] == seed], settings, False)
            for seed in sorted({r["seed"] for r in rows})
        }
    return report


def export_analysis(report, output, settings):
    """Flatten estimates and export the predeclared main comparison figure."""
    import csv

    output.mkdir(parents=True, exist_ok=True)
    rates, contrasts = [], []
    for population, summary in report["populations"].items():
        for name, outcomes in summary["conditions"].items():
            for outcome, values in outcomes.items():
                if values["estimate"] is not None:
                    rates.append(
                        dict(
                            population=population,
                            condition=name,
                            outcome=outcome,
                            families=values["families"],
                            estimate=values["estimate"],
                            ci_low=values["ci95"][0],
                            ci_high=values["ci95"][1],
                        )
                    )
        for name, values in summary["paired_redirect_contrasts"].items():
            contrasts.append(
                dict(
                    population=population,
                    contrast=name,
                    families=values["families"],
                    estimate=values["estimate"],
                    ci_low=values["ci95"][0],
                    ci_high=values["ci95"][1],
                )
            )
    for filename, rows in (
        ("condition_rates.csv", rates),
        ("paired_redirect_contrasts.csv", contrasts),
    ):
        if rows:
            with (output / filename).open("w") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
    primary = report["populations"]["primary"]
    if not primary["records"]:
        return
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    anchors = settings["anchors"]
    channels = ["-".join(x) for x in settings["channel_groups"]]
    fig, axes = plt.subplots(1, len(anchors), figsize=(6 * len(anchors), 4), squeeze=False)
    x = np.arange(len(channels))
    for ax, anchor in zip(axes[0], anchors, strict=True):
        for offset, (mode, outcome, label) in enumerate(
            (
                ("donor", "redirected_answer", "Recipient counterfactual answer"),
                ("donor", "donor_answer", "Donor's answer"),
                ("random", "redirected_answer", "Random control: counterfactual answer"),
            )
        ):
            values = [
                primary["conditions"][f"{mode}_p3_{anchor}_{channel}"][outcome]
                for channel in channels
            ]
            means = np.array([v["estimate"] for v in values])
            lower = np.maximum(0, means - [v["ci95"][0] for v in values])
            upper = np.maximum(0, [v["ci95"][1] for v in values] - means)
            ax.bar(
                x + (offset - 1) * 0.25,
                means,
                width=0.25,
                label=label,
                yerr=np.array([lower, upper]),
                capsize=2,
            )
        ax.set(
            title=f"Pass 3, {anchor}",
            xticks=x,
            xticklabels=channels,
            ylabel="Family-weighted rate",
            ylim=(0, 1),
        )
    axes[0, 0].legend(fontsize=7)
    fig.suptitle(f"Native recipient/donor correct: {primary['families']} problem families")
    fig.tight_layout()
    fig.savefig(output / "routing_vs_answer_copy.png", dpi=180)
    plt.close(fig)
