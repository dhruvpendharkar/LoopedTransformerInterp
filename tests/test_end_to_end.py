import argparse
from copy import deepcopy
from pathlib import Path

import pytest
import torch
import yaml

from inkling_interp.analysis import analyze
from inkling_interp.cli import main
from inkling_interp.datasets import Example
from inkling_interp.io import read_jsonl, write_jsonl
from inkling_interp.runner import execute


@pytest.mark.parametrize("cuda_available", [False, True])
def test_all_stages_journals_calibration_analysis_and_resume(
    tmp_path, monkeypatch, wrapper, encoded, cuda_available
):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda_available)
    monkeypatch.setattr(torch.cuda, "manual_seed_all", lambda seed: None)

    def unused_device(*args, **kwargs):
        raise AssertionError("CPU-model runs must not profile unused CUDA devices")

    monkeypatch.setattr(torch.cuda, "max_memory_allocated", unused_device)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", unused_device)
    config = yaml.safe_load(Path("configs/eval_tasks.yaml").read_text())
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config))
    examples = [
        Example("target", "arithmetic", "compute first", "A", pair_id="control"),
        Example("control", "arithmetic", "compute second", "B", pair_id="target"),
    ]
    candidates = tmp_path / "candidates.jsonl"
    write_jsonl(candidates, (e.to_dict() for e in examples))
    cohorts = tmp_path / "cohorts.jsonl"
    write_jsonl(
        cohorts,
        [
            dict(
                id=e.id,
                example=e.to_dict(),
                cohort=c,
                annotations=["Confident-Wrong@1"],
                matched_to="target" if c == "Loop-Invariant" else None,
            )
            for e, c in zip(examples, ("Loop-Required", "Loop-Invariant"), strict=True)
        ],
    )
    wrapper.provenance = dict(model=config["model"]["id"], resolved_revision="tiny-test")
    monkeypatch.setattr("inkling_interp.runner.ModelWrapper.load", lambda _: wrapper)

    def encode(example):
        out = deepcopy(encoded)
        if example.id == "control":
            out.inputs["input_ids"][0, 2] = 8
            out.target = 9
        return out

    monkeypatch.setattr(wrapper, "encode", encode)
    results = tmp_path / "results"
    for stage in ("screen", "smoke", "coda", "gates", "means", "interventions", "patches"):
        inputs = candidates if stage in {"screen", "smoke"} else cohorts
        args = argparse.Namespace(
            rank=0,
            world_size=1,
            model_id=None,
            passes=None,
            input=str(inputs),
            output=str(results),
            stage=stage,
            resume=False,
            means=None,
            pairs=str(candidates) if stage == "patches" else None,
        )
        if stage == "interventions":
            args.means = str(results / "means/control_means.pt")
        execute(args, deepcopy(config))
        main(
            [
                "finalize",
                stage,
                "--input",
                str(inputs),
                "--output",
                str(results),
                "--config",
                str(config_path),
            ]
        )
        shard = results / stage / "rank-00000.jsonl"
        original = shard.read_bytes()
        args.resume = True
        execute(args, deepcopy(config))
        assert shard.read_bytes() == original
    means = torch.load(results / "means/control_means.pt", weights_only=True)
    assert means["count"] == 1 and means["control_ids"] == ["control"]
    interventions = list(read_jsonl(results / "interventions/merged.jsonl"))
    assert all(any(i["name"] == "mean_message" for i in r["interventions"]) for r in interventions)
    patches = list(read_jsonl(results / "patches/merged.jsonl"))
    assert all(r["pair_status"] == "ok" for r in patches)
    report = analyze(results, tmp_path / "analysis")
    assert report["records"]["coda"] == 2
    assert (tmp_path / "analysis/coda_trajectories.png").is_file()
    assert (tmp_path / "analysis/causal_effects.csv").is_file()
