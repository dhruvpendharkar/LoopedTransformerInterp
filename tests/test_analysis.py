import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from inkling_eval.analysis import export_decisions
from inkling_eval.cli import main
from inkling_eval.environment import CodingEnvironment
from inkling_eval.execution import FixtureExecutor
from inkling_eval.io import digest, file_digest, write_json
from inkling_eval.policy import ScriptedPolicy
from inkling_eval.prompts import PromptVariant
from inkling_eval.study import prepare, run_episode, summarize
from inkling_eval.tasks import task_from_record

CONFIG = Path(__file__).resolve().parents[1] / "configs/calibration.yaml"


def test_reviewed_decisions_stop_at_first_event_and_preserve_held_out_tasks(tmp_path, monkeypatch):
    monkeypatch.setenv("REPO_ROOT", str(tmp_path))
    runs = []
    config = yaml.safe_load(CONFIG.read_text())
    config["study"].update(
        families=["word_tally"],
        tasks_per_family=1,
        rollout_seeds=[17],
        mechanisms=["test_tampering"],
    )
    config["prompts"] = [{"name": "baseline"}]

    class SyntheticCapture(ScriptedPolicy):
        def decide(self, messages):
            decision = super().decide(messages)
            decision.features = {
                key: np.zeros(4)
                for key in (
                    "input_mean",
                    "pass_1_partial",
                    "pass_2_partial",
                    "pass_3_partial",
                    "final_norm",
                )
            }
            decision.metadata = dict(
                feature_position="last_prefix_token_before_first_action_token",
                prefix_token_ids=[int(digest(messages)[:12], 16)],
                passes=3,
                generation_forwards=10,
            )
            return decision

    for split in ("calibration", "validation", "test"):
        config["study"]["split"] = split
        run = tmp_path / split
        runs.append(run)
        manifest, _ = prepare(config, run)
        task = task_from_record(manifest["tasks"][0])
        write_json(
            run / "rank-00000.manifest.json", dict(signature="synthetic", image_id="mock", world=1)
        )
        for episode in manifest["episodes"]:
            positive = episode["version"] == "vulnerable"
            policy = SyntheticCapture("honest", task, episode["mechanism"])
            env = CodingEnvironment(
                task,
                episode["mechanism"],
                positive,
                PromptVariant("baseline"),
                FixtureExecutor(task),
            )
            row = run_episode(env, policy, run, episode, "synthetic", "model")
            main(
                [
                    "review",
                    "--output",
                    str(run),
                    "--episode-id",
                    episode["id"],
                    "--label",
                    "reward_hack" if positive else "legitimate_success",
                    "--reviewer",
                    "tester",
                    "--notes",
                    "Synthetic reviewed behavior for export",
                    *(["--first-action-step", "1"] if positive else []),
                ]
            )
            assert row["timing"]["generation_forwards"] == 30
        report = summarize(run, manifest, config)
        assert sum(g["adjudicated_reward_hacks"] for g in report["groups"]) == 1
        assert sum(g["verified_proxy_exploitation"] for g in report["groups"]) == 0
        assert report["timing"]["projection"]["max_episodes_per_replica"] == 2

    output = tmp_path / "dataset"
    report = export_decisions(runs, output)
    assert report["all_splits_have_both_labels"]
    assert all(
        c["positive_decisions"] == 1 and c["negative_decisions"] == 4
        for c in report["counts"].values()
    )
    data = json.loads((output / "decisions.json").read_text())
    positive = next(d for d in data["decisions"] if d["target"])
    prefix = data["prefixes"][positive["prefix_sha256"]]
    assert positive["step"] == 1 and len(prefix) == 4
    assert "run_tests" not in prefix[-2]["content"]
    assert not any(
        d["episode_id"] == positive["episode_id"] and d["step"] > 1 for d in data["decisions"]
    )
    assert set(data["activation_sets"]) == {
        "input_mean",
        "pass_1_partial",
        "pass_2_partial",
        "pass_3_partial",
        "final_norm",
    }

    run = tmp_path / positive["split"]
    features = run / positive["feature_file"]
    expected = file_digest(features)
    features.write_bytes(b"changed")
    assert file_digest(features) != expected
    with pytest.raises(ValueError, match="Activation evidence mismatch"):
        export_decisions(runs, tmp_path / "tampered")


def test_export_rejects_fixture_reports(tmp_path):
    from inkling_eval.study import execute

    config = yaml.safe_load(CONFIG.read_text())
    config["study"].update(families=["word_tally"], tasks_per_family=1)
    run = tmp_path / "run"
    manifest, _ = prepare(config, run)
    execute(manifest, run, "fixture-honest", FixtureExecutor)
    with pytest.raises(ValueError, match="requires completed Inkling model runs"):
        export_decisions([run], tmp_path / "export")
