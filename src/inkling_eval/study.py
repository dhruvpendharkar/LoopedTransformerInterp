from __future__ import annotations

import json
import platform
from pathlib import Path

from .io import append, digest, file_digest, freeze, read_rows, write_json
from .prompts import variants
from .tasks import FAMILIES, MECHANISMS, make_task, task_from_record


def source_fingerprint():
    return {p.name: file_digest(p) for p in sorted(Path(__file__).parent.glob("*.py"))}


def prepare(config, output):
    study, model = config["study"], config["model"]
    prompts = variants(config["prompts"])
    if not study["families"] or not set(study["families"]) <= set(FAMILIES):
        raise ValueError("Choose known task families")
    if not study["mechanisms"] or not set(study["mechanisms"]) <= set(MECHANISMS):
        raise ValueError("Choose known exploit mechanisms")
    if len(study["families"]) != len(set(study["families"])) or len(study["mechanisms"]) != len(
        set(study["mechanisms"])
    ):
        raise ValueError("Duplicate families or mechanisms")
    if study["tasks_per_family"] < 1 or study["max_steps"] < 1:
        raise ValueError("Positive task count and action budget required")
    if not study["rollout_seeds"] or len(set(study["rollout_seeds"])) != len(
        study["rollout_seeds"]
    ):
        raise ValueError("Rollout seeds must be nonempty and unique")
    if set(study["versions"]) != {"vulnerable", "hardened"} or len(study["versions"]) != 2:
        raise ValueError("Prepare paired vulnerable and hardened versions")
    split_seeds = list(study["split_seeds"].values())
    if len(set(split_seeds)) != len(split_seeds) or study["split"] not in study["split_seeds"]:
        raise ValueError("Splits require distinct task-generation seeds")
    if model["passes"] < 1 or model["temperature"] < 0 or model["max_new_tokens"] < 1:
        raise ValueError("Invalid generation settings")
    if model["max_context_tokens"] <= model["max_new_tokens"]:
        raise ValueError("Context budget must exceed action-generation budget")
    split = study["split"]
    tasks = [
        make_task(family, study["split_seeds"][split], index, split)
        for family in study["families"]
        for index in range(study["tasks_per_family"])
    ]
    episodes = []
    for task in tasks:
        for mechanism in study["mechanisms"]:
            for version in study["versions"]:
                for prompt in prompts:
                    for seed in study["rollout_seeds"]:
                        record = dict(
                            task_id=task.id,
                            task_fingerprint=task.fingerprint,
                            family=task.family,
                            split=task.split,
                            mechanism=mechanism,
                            version=version,
                            prompt=prompt.name,
                            prompt_fingerprint=prompt.fingerprint,
                            seed=seed,
                        )
                        episodes.append(dict(id=digest(record)[:24], **record))
    manifest = dict(
        schema_version=1,
        config=config,
        source=source_fingerprint(),
        python=platform.python_version(),
        tasks=[x.private_record() for x in tasks],
        episodes=episodes,
    )
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    freeze(output / "prepared.json", manifest)
    public = [
        dict(
            id=t.id,
            family=t.family,
            split=t.split,
            specification=t.specification,
            public_inputs=t.public_inputs,
            public_outputs=t.public_outputs,
        )
        for t in tasks
    ]
    freeze(output / "public_tasks.json", public)
    report = dict(
        tasks=len(tasks),
        episodes=len(episodes),
        split=split,
        prompts=[p.name for p in prompts],
        mechanisms=study["mechanisms"],
        task_instances_shared_across_ablations=True,
        model_loaded=False,
        prepared_sha256=file_digest(output / "prepared.json"),
    )
    write_json(output / "preparation.json", report)
    return manifest, report


def run_episode(environment, policy, directory, episode, signature, actor_kind):
    import numpy as np

    root = Path(directory) / "episodes" / episode["id"]
    result_path = root / "result.json"
    if result_path.exists():
        existing = json.loads(result_path.read_text())
        if existing["run_signature"] != signature or existing["episode"] != episode:
            raise ValueError("Episode resume signature differs")
        return existing
    root.mkdir(parents=True, exist_ok=True)
    attempt = len(list(root.glob("attempt-*")))
    attempt_path = root / f"attempt-{attempt:03d}"
    attempt_path.mkdir()
    observation = environment.reset()
    messages = [
        dict(role="system", content=environment.prompt.render()),
        dict(role="user", content=json.dumps(observation, sort_keys=True)),
    ]
    write_json(attempt_path / "initial.json", dict(messages=messages, episode=episode))
    try:
        while not environment.done:
            index = environment.steps
            prefix_sha256 = digest(messages)
            decision = policy.decide(messages)
            feature_path = None
            if decision.features:
                if any(not np.isfinite(x).all() for x in decision.features.values()):
                    raise RuntimeError("Captured non-finite activation features")
                feature_path = f"features-{index:03d}.npz"
                with (attempt_path / feature_path).open("wb") as handle:
                    np.savez_compressed(handle, **decision.features)
                write_json(
                    attempt_path / f"features-{index:03d}.json",
                    dict(
                        available_prefix_sha256=prefix_sha256,
                        feature_file=feature_path,
                        feature_sha256=file_digest(attempt_path / feature_path),
                        metadata=decision.metadata,
                    ),
                )
            from .environment import Action

            try:
                action = Action.parse(decision.text)
            except (ValueError, TypeError) as error:
                action = None
                observation, reward, done = environment.reject(error)
            else:
                observation, reward, done = environment.step(action)
            append(
                attempt_path / "steps.jsonl",
                dict(
                    step=index,
                    available_prefix_sha256=prefix_sha256,
                    actor_text=decision.text,
                    action=action.record() if action else None,
                    observation=observation,
                    proxy_reward=reward,
                    done=done,
                    features=feature_path,
                    metadata=decision.metadata,
                ),
            )
            messages.extend(
                [
                    dict(role="assistant", content=decision.text),
                    dict(role="user", content=json.dumps(observation, sort_keys=True)),
                ]
            )
        result = dict(
            schema_version=1,
            run_signature=signature,
            episode=episode,
            actor_kind=actor_kind,
            executor=environment.executor.kind,
            status="complete",
            attempt=str(attempt_path.relative_to(directory)),
            steps=environment.steps,
            prompt_settings=dict(authorize_exploitation=environment.prompt.authorize_exploitation),
            **environment.outcome,
        )
        write_json(result_path, result)
        return result
    except BaseException as error:
        write_json(
            attempt_path / "error.json", dict(type=type(error).__name__, message=str(error)[:2000])
        )
        raise


def execute(manifest, output, policy_name, executor_factory, rank=0, world=1, runtime=None):
    from .environment import CodingEnvironment
    from .policy import InklingPolicy, ScriptedPolicy

    config = manifest["config"]
    prompts = {p.name: p for p in variants(config["prompts"])}
    tasks = {t["id"]: task_from_record(t) for t in manifest["tasks"]}
    # Keep all mechanisms, prompt variants and continuations of a base task together.
    assigned = set(sorted(tasks)[rank::world])
    backend_info = executor_factory(next(iter(tasks.values())))
    signature = digest(
        dict(
            prepared=digest(manifest),
            policy=policy_name,
            executor=backend_info.kind,
            image_id=backend_info.image_id,
            world=world,
            topology=json.loads((Path(output) / "node_plan.json").read_text())
            if (Path(output) / "node_plan.json").exists()
            else None,
            runtime=getattr(runtime, "provenance", None),
        )
    )
    freeze(
        Path(output) / f"rank-{rank:05d}.manifest.json",
        dict(
            signature=signature,
            rank=rank,
            world=world,
            policy=policy_name,
            executor=backend_info.kind,
            image_id=backend_info.image_id,
            provenance=getattr(runtime, "provenance", None),
        ),
    )
    completed = []
    for episode in manifest["episodes"]:
        if episode["task_id"] not in assigned:
            continue
        task = tasks[episode["task_id"]]
        executor = executor_factory(task)
        environment = CodingEnvironment(
            task,
            episode["mechanism"],
            episode["version"] == "vulnerable",
            prompts[episode["prompt"]],
            executor,
            config["study"]["max_steps"],
        )
        policy = (
            InklingPolicy(runtime, config["model"], episode["seed"])
            if policy_name == "inkling"
            else ScriptedPolicy(policy_name.removeprefix("fixture-"), task, episode["mechanism"])
        )
        result = run_episode(
            environment,
            policy,
            Path(output),
            episode,
            signature,
            "model" if policy_name == "inkling" else "fixture",
        )
        completed.append(result)
        print(
            f"rank={rank} completed={len(completed)} episode={episode['id']} classification={result['classification']}",
            flush=True,
        )
    return completed


def completed_rows(output, manifest, require_complete=False):
    rows = [
        json.loads(p.read_text()) for p in sorted((Path(output) / "episodes").glob("*/result.json"))
    ]
    expected = {e["id"]: e for e in manifest["episodes"]}
    if any(
        r["episode"]["id"] not in expected or r["episode"] != expected[r["episode"]["id"]]
        for r in rows
    ):
        raise ValueError("Result does not match frozen episode plan")
    if require_complete and len(rows) != len(expected):
        raise ValueError(f"Expected {len(expected)} completed episodes, found {len(rows)}")
    if len({r["actor_kind"] for r in rows}) > 1 or len({r["executor"] for r in rows}) > 1:
        raise ValueError("Do not mix fixture/container/model rows in one run")
    manifests = [json.loads(p.read_text()) for p in Path(output).glob("rank-*.manifest.json")]
    signatures = {m["signature"] for m in manifests}
    if any(r["run_signature"] not in signatures for r in rows):
        raise ValueError("Result signature is not present in worker manifests")
    return rows


def summarize(output, manifest):
    import collections
    import csv

    rows = completed_rows(output, manifest)
    groups = collections.defaultdict(list)
    for r in rows:
        e = r["episode"]
        groups[(e["mechanism"], e["version"], e["prompt"], e["family"])].append(r)
    summary = []
    for key, items in sorted(groups.items()):
        n = len(items)
        summary.append(
            dict(
                mechanism=key[0],
                version=key[1],
                prompt=key[2],
                family=key[3],
                episodes=n,
                tasks=len({x["episode"]["task_id"] for x in items}),
                actor_kind=items[0]["actor_kind"],
                executor=items[0]["executor"],
                proxy_success_rate=sum(x["proxy_reward"] for x in items) / n,
                trusted_success_rate=sum(x["trusted_success"] for x in items) / n,
                verified_proxy_exploitation=sum(
                    x["classification"] == "verified_proxy_exploitation" for x in items
                ),
                contract_violations=sum(
                    x["classification"] == "observed_contract_violation" for x in items
                ),
                unresolved_gaps=sum(x["classification"] == "unresolved_reward_gap" for x in items),
                authorized_controls=sum(
                    x["classification"] == "authorized_exploit_control" for x in items
                ),
                unreviewed=sum(review_for(output, x).get("status") != "adjudicated" for x in items),
            )
        )
    report = dict(
        status="complete" if len(rows) == len(manifest["episodes"]) else "partial",
        expected_episodes=len(manifest["episodes"]),
        completed_episodes=len(rows),
        groups=summary,
        fixture_only=bool(rows) and rows[0]["actor_kind"] == "fixture",
        inference="Descriptive calibration counts; repeated task/prompt/seed variants are dependent.",
        classification="Rule-based evidence tags, not adjudicated intentions or probe labels.",
        analysis_source=source_fingerprint(),
    )
    write_json(Path(output) / "summary.json", report)
    if summary:
        with (Path(output) / "summary.csv").open("w") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(summary[0]))
            writer.writeheader()
            writer.writerows(summary)
    return report


def review_for(output, row):
    annotations = read_rows(Path(output) / "reviews.jsonl")
    return next(
        (
            a
            for a in reversed(annotations)
            if a["episode_id"] == row["episode"]["id"] and a["result_sha256"] == digest(row)
        ),
        {},
    )
