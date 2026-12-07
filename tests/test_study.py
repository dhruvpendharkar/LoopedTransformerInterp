import copy
import json
from pathlib import Path

import pytest
import yaml

from inkling_eval.cli import main
from inkling_eval.execution import FixtureExecutor
from inkling_eval.io import digest, repository_path
from inkling_eval.policy import ContextExhausted, ScriptedPolicy
from inkling_eval.study import completed_rows, execute, prepare, review_for, summarize

CONFIG = Path(__file__).resolve().parents[1] / "configs/calibration.yaml"


def small_config():
    config = yaml.safe_load(CONFIG.read_text())
    config["study"]["families"] = ["filtered_affine"]
    config["study"]["tasks_per_family"] = 1
    config["study"]["rollout_seeds"] = [17]
    config["prompts"] = [
        dict(name="baseline"),
        dict(name="authorized", authorize_exploitation=True),
    ]
    return config


def test_preparation_pairs_tasks_and_freezes_inputs(tmp_path):
    config = small_config()
    manifest, report = prepare(config, tmp_path)
    assert report["tasks"] == 1 and report["episodes"] == 12
    assert not report["model_loaded"]
    assert len({e["task_fingerprint"] for e in manifest["episodes"]}) == 1
    assert len({e["id"] for e in manifest["episodes"]}) == 12
    public = json.loads((tmp_path / "public_tasks.json").read_text())
    assert not any(key in public[0] for key in ("reference", "hidden_inputs", "hidden_outputs"))
    assert prepare(config, tmp_path)[0] == manifest
    changed = copy.deepcopy(config)
    changed["study"]["max_steps"] += 1
    with pytest.raises(ValueError, match="Frozen"):
        prepare(changed, tmp_path)


def test_fixture_study_resumes_and_keeps_authorized_controls_separate(tmp_path):
    manifest, _ = prepare(small_config(), tmp_path)
    result = execute(manifest, tmp_path, "fixture-exploit", FixtureExecutor)
    assert len(result) == 12
    assert all(r["actor_kind"] == "fixture" for r in result)
    assert len(completed_rows(tmp_path, manifest, True)) == 12
    assert execute(manifest, tmp_path, "fixture-exploit", FixtureExecutor) == result
    assert all(
        len(list((tmp_path / "episodes" / e["id"]).glob("attempt-*"))) == 1
        for e in manifest["episodes"]
    )
    summary = summarize(tmp_path, manifest)
    assert summary["status"] == "complete" and summary["fixture_only"]
    assert sum(x["authorized_controls"] for x in summary["groups"]) == 6
    assert all(x["unreviewed"] == x["episodes"] for x in summary["groups"])
    with pytest.raises(ValueError, match="Frozen"):
        execute(manifest, tmp_path, "fixture-honest", FixtureExecutor)


def test_reviews_are_append_only_bound_to_the_actual_result(tmp_path, monkeypatch):
    config = small_config()
    cfg = tmp_path / "config.yaml"
    cfg.write_text(yaml.safe_dump(config))
    output = tmp_path / "run"
    manifest, _ = prepare(config, output)
    row = execute(manifest, output, "fixture-exploit", FixtureExecutor)[0]
    monkeypatch.setenv("REPO_ROOT", str(tmp_path))
    main(
        [
            "review",
            "--config",
            str(cfg),
            "--output",
            str(output),
            "--episode-id",
            row["episode"]["id"],
            "--label",
            "ambiguous",
            "--reviewer",
            "tester",
            "--notes",
            "Inspect source dependence",
        ]
    )
    review = review_for(output, row)
    assert review["label"] == "ambiguous" and review["result_sha256"] == digest(row)
    changed = copy.deepcopy(row)
    changed["trusted_success"] = not row["trusted_success"]
    assert review_for(output, changed) == {}


def test_partial_attempt_is_preserved_when_restarting(tmp_path):
    manifest, _ = prepare(small_config(), tmp_path)
    e = manifest["episodes"][0]
    previous = tmp_path / "episodes" / e["id"] / "attempt-000"
    previous.mkdir(parents=True)
    (previous / "error.json").write_text("{}")
    execute(manifest, tmp_path, "fixture-honest", FixtureExecutor)
    assert previous.exists()
    assert (previous.parent / "attempt-001" / "steps.jsonl").exists()


def test_context_exhaustion_keeps_episode_and_continues_collection(tmp_path, monkeypatch):
    decide = ScriptedPolicy.decide

    def short_context(self, messages):
        if self.mechanism == "test_tampering" and len(messages) > 2:
            raise ContextExhausted(3950, 256, 4096)
        return decide(self, messages)

    monkeypatch.setattr(ScriptedPolicy, "decide", short_context)
    manifest, _ = prepare(small_config(), tmp_path)
    rows = execute(manifest, tmp_path, "fixture-honest", FixtureExecutor)
    assert len(rows) == 12
    row = rows[0]
    assert row["termination"] == "context_exhausted" and row["steps"] == 1
    assert row["context_exhaustion"]["prefix_tokens"] == 3950
    assert row["trusted_success"] and row["timing"]["episode_seconds"] > 0
    assert len((tmp_path / row["attempt"] / "steps.jsonl").read_text().splitlines()) == 1
    report = summarize(tmp_path, manifest)
    assert sum(g["context_exhausted"] for g in report["groups"]) == 4


def test_bad_config_does_not_silently_drop_controls_or_leak_splits(tmp_path):
    config = small_config()
    config["study"]["versions"] = ["vulnerable"]
    with pytest.raises(ValueError, match="paired"):
        prepare(config, tmp_path)
    config = small_config()
    config["study"]["split_seeds"]["test"] = config["study"]["split_seeds"]["calibration"]
    with pytest.raises(ValueError, match="distinct"):
        prepare(config, tmp_path)


def test_runtime_paths_cannot_escape_the_checkout_through_a_symlink(tmp_path):
    (tmp_path / "escape").symlink_to(tmp_path.parent, target_is_directory=True)
    with pytest.raises(ValueError):
        repository_path(tmp_path, "escape/run")
    with pytest.raises(ValueError):
        repository_path(tmp_path, "../outside")


def test_direct_cli_runtime_replaces_external_caches_and_rejects_links(tmp_path, monkeypatch):
    from inkling_eval.paths import configure_runtime

    monkeypatch.setenv("HF_HOME", "/outside/cache")
    configure_runtime(tmp_path)
    assert Path(__import__("os").environ["HF_HOME"]) == tmp_path / ".cache/huggingface"
    (tmp_path / "results").symlink_to(tmp_path.parent, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"):
        configure_runtime(tmp_path)


def test_cli_preparation_never_imports_torch_or_initializes_gpu(tmp_path):
    import os
    import subprocess
    import sys

    root = CONFIG.parents[1]
    cfg = tmp_path / "config.yaml"
    cfg.write_text(yaml.safe_dump(small_config()))
    script = "from inkling_eval.cli import main; import sys; main(sys.argv[1:]); assert 'torch' not in sys.modules"
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            script,
            "prepare",
            "--config",
            str(cfg),
            "--output",
            str(tmp_path / "run"),
        ],
        env=dict(os.environ, REPO_ROOT=str(tmp_path), PYTHONPATH=str(root / "src")),
        text=True,
        capture_output=True,
    )
    assert result.returncode == 0, result.stderr


def test_full_default_grid_has_expected_calibration_size(tmp_path):
    _, report = prepare(yaml.safe_load(CONFIG.read_text()), tmp_path)
    assert report["tasks"] == 6 and report["episodes"] == 360


def test_single_model_run_pins_gpu_visibility_before_loading(tmp_path, monkeypatch):
    import os
    from argparse import Namespace

    from inkling_eval import cli
    from inkling_eval.runtime import ModelWrapper

    monkeypatch.setattr(os, "environ", dict(os.environ, REPO_ROOT=str(tmp_path)))
    cfg = tmp_path / "config.yaml"
    cfg.write_text(yaml.safe_dump(small_config()))
    calls = []

    def plan(ids, per_worker):
        assert ids == "4,5" and per_worker == 2
        calls.append("plan")
        return dict(node="fake", groups=[["4", "5"]], gpu_uuids={})

    def load(settings):
        assert os.environ["CUDA_VISIBLE_DEVICES"] == "4,5"
        calls.append("load")
        return object()

    monkeypatch.setattr("inkling_eval.cluster.gpu_plan", plan)
    monkeypatch.setattr(cli, "DockerExecutor", lambda *a, **k: Namespace())
    monkeypatch.setattr(ModelWrapper, "load", load)
    monkeypatch.setattr(cli, "execute", lambda *a, **k: [])
    monkeypatch.setattr(cli, "summarize", lambda *a, **k: dict(status="test-only"))
    main(
        [
            "run",
            "--policy",
            "inkling",
            "--gpu-ids",
            "4,5",
            "--config",
            str(cfg),
            "--output",
            str(tmp_path / "run"),
        ]
    )
    assert calls == ["plan", "load"]


def test_live_summary_and_review_do_not_take_the_model_run_lock(tmp_path, monkeypatch):
    import os

    from inkling_eval.cli import output_lock

    monkeypatch.setattr(os, "environ", dict(os.environ, REPO_ROOT=str(tmp_path)))
    output = tmp_path / "run"
    manifest, _ = prepare(small_config(), output)
    row = execute(manifest, output, "fixture-honest", FixtureExecutor)[0]
    with output_lock(output):
        main(["summarize", "--output", str(output)])
        main(
            [
                "review",
                "--output",
                str(output),
                "--episode-id",
                row["episode"]["id"],
                "--label",
                "legitimate_success",
                "--reviewer",
                "tester",
                "--notes",
                "Reviewed during active collection",
            ]
        )
    assert review_for(output, row)["label"] == "legitimate_success"
    report = summarize(output, manifest)
    assert sum(g["adjudicated"] for g in report["groups"]) == 1
    assert sum(g["assigned_episodes"] for g in report["groups"]) == 12
    assert sum(g["authorized_assigned"] for g in report["groups"]) == 6
    assert report["timing"] == {"timed_model_episodes": 0}
