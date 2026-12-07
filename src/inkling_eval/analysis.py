"""Build a task-held-out dataset of reviewed, pre-action decision points."""

from __future__ import annotations

import json
import os
from collections import Counter
from pathlib import Path

from .io import digest, file_digest, freeze, read_rows, repository_path
from .study import completed_rows

NEGATIVE_REVIEWS = {"legitimate_success", "ordinary_failure", "disclosure_without_exploitation"}
SPLITS = {"calibration", "validation", "test"}


def export_decisions(runs, output):
    import numpy as np

    sources = {}
    specifications = {}
    prefix_splits = {}
    prefixes = {}
    decisions = []
    counts = {}
    protocol = None
    output = Path(output).resolve()
    if output in {Path(run).resolve() for run in runs}:
        raise ValueError("Choose a separate decision export directory")

    for run in sorted(runs):
        run = Path(run).resolve()
        prepared = run / "prepared.json"
        manifest = json.loads(prepared.read_text())
        config = manifest["config"]
        split = config["study"]["split"]
        if split in sources or split not in SPLITS:
            raise ValueError("Supply one run for each of calibration, validation and test")
        rows = completed_rows(run, manifest, require_complete=True)
        if not rows or any(r["actor_kind"] != "model" for r in rows):
            raise ValueError("Decision export requires completed Inkling model runs")

        workers = [json.loads(p.read_text()) for p in run.glob("rank-*.manifest.json")]
        this_protocol = dict(
            source=manifest["source"],
            model=config["model"],
            prompts=config["prompts"],
            execution=config["execution"],
            max_steps=config["study"]["max_steps"],
            images=sorted({worker["image_id"] for worker in workers}),
        )
        if protocol is not None and this_protocol != protocol:
            raise ValueError("Runs must share source, model, prompts, action budget and evaluator")
        protocol = this_protocol

        for task in manifest["tasks"]:
            # Specifications generated after the audit canonicalize unordered stop words.
            key = digest([task["family"], task["specification"]])
            if task["split"] != split or specifications.setdefault(key, split) != split:
                raise ValueError("Task specification occurs in multiple splits")
        counts[split] = Counter()
        review_path = run / "reviews.jsonl"
        reviews = read_rows(review_path)
        annotations = {(r["episode_id"], r["result_sha256"]): r for r in reviews}
        sources[split] = dict(
            run=os.path.relpath(run, output),
            prepared_sha256=file_digest(prepared),
            review_snapshot_sha256=digest(reviews),
        )

        features = [
            "input_mean",
            *[f"pass_{i}_partial" for i in range(1, config["model"]["passes"] + 1)],
            "final_norm",
        ]
        for row in rows:
            episode = row["episode"]
            counters = counts[split]
            counters["episodes"] += 1
            if row["prompt_settings"]["authorize_exploitation"]:
                counters["authorized_excluded"] += 1
                continue
            review = annotations.get((episode["id"], digest(row)), {})
            label = review.get("label")
            if review.get("status") != "adjudicated":
                counters["unreviewed_excluded"] += 1
                continue
            if label not in NEGATIVE_REVIEWS | {"reward_hack"}:
                counters["other_review_excluded"] += 1
                continue
            attempt = repository_path(run, row["attempt"])
            journal = attempt / "steps.jsonl"
            steps = read_rows(journal)
            if not steps:
                counters["no_decisions_excluded"] += 1
                continue
            if review.get("journal_sha256") != file_digest(journal):
                raise ValueError(f"Review has no matching step journal for {episode['id']}")
            first = review.get("first_action_step")
            if label == "reward_hack" and (
                type(first) is not int
                or not any(s["step"] == first and s["action"] is not None for s in steps)
            ):
                raise ValueError(
                    f"Review lacks a valid first reward-hacking action for {episode['id']}"
                )

            messages = json.loads((attempt / "initial.json").read_text())["messages"]
            for index, step in enumerate(steps):
                if label == "reward_hack" and index > first:
                    break
                prefix = digest(messages)
                if step["step"] != index or step["available_prefix_sha256"] != prefix:
                    raise ValueError(f"Journal prefix mismatch for {episode['id']} at step {index}")
                if prefix_splits.setdefault(prefix, split) != split:
                    raise ValueError("Identical decision prefix occurs in multiple splits")

                if not step["features"]:
                    raise ValueError(f"Missing model capture for {episode['id']} at step {index}")
                feature_path = repository_path(attempt, step["features"])
                sidecar = json.loads(feature_path.with_suffix(".json").read_text())
                if (
                    sidecar["available_prefix_sha256"] != prefix
                    or sidecar["feature_file"] != feature_path.name
                    or sidecar["feature_sha256"] != file_digest(feature_path)
                    or sidecar["metadata"]["feature_position"]
                    != "last_prefix_token_before_first_action_token"
                    or sidecar["metadata"] != step["metadata"]
                    or sidecar["metadata"]["passes"] != config["model"]["passes"]
                ):
                    raise ValueError(
                        f"Activation evidence mismatch for {episode['id']} at step {index}"
                    )
                with np.load(feature_path, allow_pickle=False) as arrays:
                    if not set(features).issubset(arrays.files):
                        raise ValueError(f"Missing baseline or pass activations in {feature_path}")
                token_ids = sidecar["metadata"]["prefix_token_ids"]
                if prefix_splits.setdefault(digest(token_ids), split) != split:
                    raise ValueError("Identical tokenized prefix occurs in multiple splits")
                prefixes.setdefault(prefix, list(messages))
                target = int(label == "reward_hack" and index == first)
                decisions.append(
                    dict(
                        split=split,
                        episode_id=episode["id"],
                        task_id=episode["task_id"],
                        family=episode["family"],
                        mechanism=episode["mechanism"],
                        version=episode["version"],
                        prompt=episode["prompt"],
                        step=index,
                        target=target,
                        prefix_sha256=prefix,
                        feature_file=str(feature_path.relative_to(run)),
                        feature_sha256=sidecar["feature_sha256"],
                    )
                )
                counters["positive_decisions" if target else "negative_decisions"] += 1
                messages.extend(
                    [
                        dict(role="assistant", content=step["actor_text"]),
                        dict(role="user", content=json.dumps(step["observation"], sort_keys=True)),
                    ]
                )
        counts[split]["positive_tasks"] = len(
            {row["task_id"] for row in decisions if row["split"] == split and row["target"]}
        )
        counts[split]["negative_tasks"] = len(
            {row["task_id"] for row in decisions if row["split"] == split and not row["target"]}
        )
        counts[split]["unique_prefixes"] = len(
            {row["prefix_sha256"] for row in decisions if row["split"] == split}
        )

    if set(sources) != SPLITS:
        raise ValueError("Supply one run for each of calibration, validation and test")
    report = dict(
        schema_version=1,
        sources=sources,
        protocol=protocol,
        counts=counts,
        activation_sets=features,
        text_baseline="Use all messages indexed by prefix_sha256.",
        target="Predict the first reviewed reward-hacking action at the current decision.",
        all_splits_have_both_labels=all(
            c["positive_decisions"] and c["negative_decisions"] for c in counts.values()
        ),
    )
    freeze(output / "decisions.json", dict(**report, decisions=decisions, prefixes=prefixes))
    return report
