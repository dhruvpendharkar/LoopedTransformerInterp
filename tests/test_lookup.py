"""Lookup ground truth, actual Inkling message hooks, pilot gates and statistics."""

import collections
import copy
import json
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from inkling_interp.datasets import Example
from inkling_interp.lookup_cli import assigned_rows, frozen_jsonl, gpu_layout, make_plan, prepare
from inkling_interp.lookup_data import LABELS, encode_role, follow, generate, validate_case
from inkling_interp.lookup_eval import (
    conditions,
    evaluate_case,
    export_analysis,
    family_bootstrap,
    hook_smoke,
    select_pilot,
    summarize,
)
from inkling_interp.lookup_hooks import CHANNELS, MessageCapture, MessagePatch
from inkling_interp.model_wrapper import encode_prompt


@pytest.fixture
def study():
    return yaml.safe_load(Path("configs/lookup_routing.yaml").read_text())


def test_generator_crosses_answers_balances_labels_and_separates_seeds(study):
    rows = generate(study, pilot=True)
    assert len(rows) == 256 and len({r["family_id"] for r in rows}) == 32
    assert rows == generate(study, pilot=True)
    families = collections.defaultdict(list)
    for row in rows:
        validate_case(row)
        families[(row["family_id"], row["prefix_index"])].append(row)
        r, d = row["roles"]["recipient"], row["roles"]["donor"]
        assert r["choices"] != [] and set(r["choices"]) == set(d["choices"])
        assert (
            follow(r["rules"], row["donor_bridge"], row["arm"]["hops"] - 1)
            == row["counterfactual_answer"]
        )
        assert sum(r["rules"][key] != d["rules"][key] for key in r["rules"]) == 2
        assert len({r["answer"], row["counterfactual_answer"], row["donor_answer"]}) == 3
    for family in families.values():
        for role in ("recipient", "donor", "unrelated"):
            assert sorted(r["roles"][role]["example"]["answer"] for r in family) == list(LABELS)
    selection = dict(arm=study["lookup"]["arms"][0], prefix_index=0, response_prefix="Answer:")
    main = generate(study, pilot=False, selection=selection)
    assert len(main) == 800 and len({r["family_id"] for r in main}) == 200
    assert {r["seed"] for r in main}.isdisjoint({r["seed"] for r in rows})


def test_all_healthy_gpus_used_including_odd_seventh_gpu():
    devices = [
        dict(id=str(i), uuid=f"GPU-{i}", name="A6000", total_mib=49140, used_mib=48, utilization=0)
        for i in range(7)
    ]
    plan = make_plan(current=devices)
    assert plan["groups"] == [["0", "1"], ["2", "3"], ["4", "5", "6"]]
    devices[6]["used_mib"] = 20000
    assert make_plan(current=devices)["groups"] == [["0", "1"], ["2", "3"], ["4", "5"]]
    with pytest.raises(RuntimeError, match="busy"):
        make_plan("4,5,6", current=devices)
    devices[0]["has_compute_process"] = True
    with pytest.raises(RuntimeError, match="busy"):
        make_plan("0,1", current=devices)
    with pytest.raises(ValueError):
        gpu_layout(["0"])
    with pytest.raises(ValueError):
        gpu_layout(["0", "0"])


def test_family_shards_keep_prefixes_and_permutations_together(study):
    rows = generate(study, pilot=True)
    shards = [assigned_rows(rows, rank, 3) for rank in range(3)]
    assert sum(map(len, shards)) == len(rows)
    families = [{r["family_id"] for r in shard} for shard in shards]
    assert all(not families[i] & families[j] for i in range(3) for j in range(i))


def test_cpu_encoding_checks_all_choices_and_named_subject(study):
    from test_encoding import CharacterTokenizer, Template

    class Offsets(CharacterTokenizer):
        def __call__(self, text, **kwargs):
            if kwargs.get("return_offsets_mapping"):
                return {"offset_mapping": [(i, i + 1) for i in range(len(text))]}
            return super().__call__(text, **kwargs)

    case = generate(study, pilot=True)[0]
    settings = dict(study["model"], answer_prefix="", response_prefix="Answer:")
    tokenizer = Offsets()
    role = case["roles"]["recipient"]
    e, labels, positions = encode_role(tokenizer, settings, role, processor=Template())
    assert e.rendered.endswith("<|message_model|><|content_text|>Answer:")
    assert labels == {x: ord(x) for x in LABELS}
    assert chr(int(e.inputs["input_ids"][0, positions["query_subject"]])) == role["subject"]
    assert positions["final"] == e.prompt_tokens - 1
    other = encode_prompt(tokenizer, settings, Example(**role["example"]), processor=Template())
    assert other.rendered == e.rendered


def test_preparation_freezes_data_and_configuration(study, tmp_path):
    data, output = tmp_path / "data", tmp_path / "output"
    prepare(study, data, output, validate_tokenizer=False)
    before = (data / "pilot.jsonl").read_bytes()
    prepare(study, data, output, validate_tokenizer=False)
    assert (data / "pilot.jsonl").read_bytes() == before
    changed = copy.deepcopy(study)
    changed["lookup"]["pilot_families_per_arm"] += 1
    with pytest.raises(ValueError, match="Frozen"):
        prepare(changed, data, output, validate_tokenizer=False)
    with pytest.raises(ValueError, match="Frozen data"):
        frozen_jsonl(data / "pilot.jsonl", [])


def test_message_capture_and_self_transplant_real_model(wrapper, encoded):
    positions = dict(query_subject=2, final=4)
    with MessageCapture(wrapper, positions) as capture:
        clean = wrapper.forward(encoded, 3)
    assert len(capture.messages) == 2 * 12 * 4 * 2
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
                edited = wrapper.forward(encoded, 3)
            assert patch.hits == 48
            torch.testing.assert_close(edited, clean, atol=1e-4, rtol=0)
    assert all(
        not gate._forward_pre_hooks
        for layer in wrapper.llm.layers
        for name in CHANNELS
        if (gate := getattr(layer, f"{name}_message_gate", None)) is not None
    )


def test_message_random_control_matches_clean_reference_edit_norm(wrapper, encoded):
    positions = dict(query_subject=2, final=4)
    with MessageCapture(wrapper, positions) as recipient:
        wrapper.forward(encoded, 3)
    donor = {k: v + 0.3 for k, v in recipient.messages.items()}
    random = MessagePatch(
        wrapper,
        recipient.messages,
        donor,
        positions,
        target_pass=3,
        channels=("q",),
        anchor="query_subject",
        mode="random",
        seed=42,
    )
    exact = MessagePatch(
        wrapper,
        recipient.messages,
        donor,
        positions,
        target_pass=3,
        channels=("q",),
        anchor="query_subject",
        mode="donor",
    )
    np.testing.assert_allclose(random.clean_norms, exact.clean_norms, atol=1e-6)
    assert not torch.equal(random.replacements[(6, "q")], exact.replacements[(6, "q")])
    with random:
        wrapper.forward(encoded, 3)
    assert random.hits == 12


def _pilot_row(index, t1_correct, correct=True, valid=True):
    metrics = dict(correct=correct, valid_format=valid)
    return dict(
        id=str(index),
        family_id=str(index),
        arm=dict(hops=2, distractors=4),
        prefix_index=0,
        response_prefix="Answer:",
        primary_eligible=correct,
        native={
            "recipient": {"1": dict(metrics, correct=t1_correct), "3": metrics},
            "donor": {"3": metrics},
        },
    )


def test_pilot_blocks_poor_arms_and_never_selects_on_intervention_outcomes(study):
    settings = study["lookup"]
    rows = [_pilot_row(i, i < 2) for i in range(8)]
    report = select_pilot(rows, settings)
    assert report["selected"]["gain"] == 0.75
    for row in rows:
        row["interventions"] = [dict(outcome="bad")]
    assert select_pilot(rows, settings) == report
    assert (
        select_pilot([_pilot_row(i, False, valid=False) for i in range(8)], settings)["selected"]
        is None
    )
    assert select_pilot([_pilot_row(i, True) for i in range(8)], settings)["selected"] is None


def test_family_bootstrap_does_not_count_permutations_as_independent():
    result = family_bootstrap([1, 1, 1, 1, 0], ["a", "a", "a", "a", "b"], 2000)
    assert result["estimate"] == 0.5 and result["families"] == 2
    assert family_bootstrap([], [], 10)["estimate"] is None


def test_analysis_reports_semantics_label_copy_and_independent_seeds(study, tmp_path):
    study["lookup"]["bootstrap_repetitions"] = 10
    rows = []
    for i in range(4):
        row = dict(
            id=str(i),
            family_id=f"family-{i // 2}",
            seed=i // 2,
            permutation=i % 2,
            primary_eligible=True,
            native_flip=True,
            donor_label_collision=False,
            native={
                "recipient": {
                    str(p): dict(correct=p == 3, valid_format=True, choice_ranked_correct=p == 3)
                    for p in (1, 2, 3)
                }
            },
            interventions=[],
        )
        for spec in conditions(study["lookup"]):
            row["interventions"].append(
                dict(
                    spec,
                    donor_label_copy=False,
                    outcome="redirected_answer" if spec["mode"] == "donor" else "recipient_answer",
                )
            )
        rows.append(row)
    report = summarize(rows, study["lookup"])
    primary = report["populations"]["primary"]
    assert report["families"] == 2 and set(report["by_seed"]) == {"0", "1"}
    assert primary["paired_redirect_contrasts"]["donor_p3_final_q_minus_random"]["estimate"] == 1
    assert primary["conditions"]["donor_p3_final_q"]["donor_label_copy"]["estimate"] == 0
    export_analysis(report, tmp_path, study["lookup"])
    assert (tmp_path / "routing_vs_answer_copy.png").stat().st_size > 1000
    assert (tmp_path / "condition_rates.csv").exists()
    assert (tmp_path / "paired_redirect_contrasts.csv").exists()


def test_case_end_to_end_with_real_tiny_inkling(wrapper, encoded, study, monkeypatch):
    study["lookup"]["channel_groups"] = [["q"], ["v"]]
    study["lookup"]["bootstrap_repetitions"] = 10
    case = generate(study, pilot=True)[0]

    def small_encode(tokenizer, settings, role, device, processor):
        e = copy.deepcopy(encoded)
        if role["example"]["id"].endswith(".donor"):
            e.inputs["input_ids"][0, 1] = 10
        elif role["example"]["id"].endswith(".unrelated"):
            e.inputs["input_ids"][0, 1] = 11
        e.target = dict(zip(LABELS, (6, 7, 8, 9), strict=True))[role["example"]["answer"]]
        return e, dict(zip(LABELS, (6, 7, 8, 9), strict=True)), dict(query_subject=2, final=4)

    monkeypatch.setattr("inkling_interp.lookup_eval.encode_role", small_encode)
    smoke = hook_smoke(wrapper, case, study)
    assert smoke["messages"] == 192
    assert all(x["max_abs_error"] == 0 for x in smoke["identities"])
    result = evaluate_case(wrapper, case, study, "main")
    assert len(result["interventions"]) == len(list(conditions(study["lookup"]))) == 28
    assert all(x["hits"] > 0 for x in result["interventions"])
    assert all(
        x["identity_max_abs_error"] == 0 for x in result["interventions"] if x["mode"] == "self"
    )
    assert any(
        x["clean_reference_edit_l2_mean"] > 0
        for x in result["interventions"]
        if x["mode"] == "donor"
    )
    baseline = result["native"]["recipient"]["3"]["target_probability"]
    assert any(
        abs(x["target_probability"] - baseline) > 1e-10
        for x in result["interventions"]
        if x["mode"] == "donor"
    )
    analysis = summarize([result], study["lookup"])
    assert analysis["records"] == 1 and analysis["families"] == 1
    assert analysis["populations"]["all_valid"]["conditions"]
    json.dumps(result, allow_nan=False)


def test_pipeline_does_not_start_main_when_pilot_fails(study, monkeypatch, tmp_path):
    from inkling_interp.lookup_cli import pipeline

    output, data = tmp_path / "results", tmp_path / "data"
    output.mkdir()
    (output / "node_plan.json").write_text(json.dumps(dict(groups=[["0", "1"]])))
    calls = []
    monkeypatch.setattr("inkling_interp.lookup_cli.prepare", lambda *a, **kw: None)

    def pilot_only(*args):
        calls.append(args[2])
        return [_pilot_row(i, True, valid=False) for i in range(8)]

    monkeypatch.setattr("inkling_interp.lookup_cli.launch_stage", pilot_only)
    args = Namespace(output=output, data=data, gpu_ids="auto", cpu_threads=8, config=Path("unused"))
    with pytest.raises(RuntimeError, match="No pilot arm"):
        pipeline(args, study)
    assert calls == ["pilot"]
    assert not (data / "main.jsonl").exists()
    assert (
        json.loads((output / "pipeline_status.json").read_text())["status"]
        == "blocked_pilot_quality"
    )


def test_pipeline_freezes_selected_main_data_and_completes(study, monkeypatch, tmp_path):
    from inkling_interp.lookup_cli import pipeline

    output, data = tmp_path / "results", tmp_path / "data"
    output.mkdir()
    data.mkdir()
    (output / "node_plan.json").write_text(json.dumps(dict(groups=[["0", "1"]])))
    calls, audited = [], []
    monkeypatch.setattr("inkling_interp.lookup_cli.prepare", lambda *a, **kw: None)
    monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", lambda *a, **kw: object())
    monkeypatch.setattr("inkling_interp.lookup_cli.encode_role", lambda *a, **kw: audited.append(1))
    monkeypatch.setattr(
        "inkling_interp.lookup_eval.summarize", lambda rows, settings: dict(records=len(rows))
    )
    monkeypatch.setattr("inkling_interp.lookup_eval.export_analysis", lambda *args: None)

    def stages(args, config, stage, path, plan):
        calls.append(stage)
        if stage == "pilot":
            return [_pilot_row(i, i < 2) for i in range(8)]
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        return [
            dict(
                r,
                primary_eligible=True,
                native_flip=False,
                donor_label_collision=False,
                interventions=[],
            )
            for r in rows
        ]

    monkeypatch.setattr("inkling_interp.lookup_cli.launch_stage", stages)
    args = Namespace(output=output, data=data, gpu_ids="auto", cpu_threads=8, config=Path("unused"))
    pipeline(args, study)
    assert calls == ["pilot", "main"]
    assert len(audited) == 800 * 3
    assert len((data / "main.jsonl").read_text().splitlines()) == 800
    assert json.loads((output / "pipeline_status.json").read_text()) == dict(
        status="complete", records=800
    )


def test_launcher_exposes_unequal_groups_without_overlap(study, monkeypatch, tmp_path):
    from inkling_interp.lookup_cli import launch_stage

    captured = []

    class Finished:
        returncode = 0
        pid = 123

        def __init__(self, command, env, **kwargs):
            captured.append((command, env))

        def poll(self):
            return 0

        def wait(self, timeout=None):
            return 0

    path = tmp_path / "input.jsonl"
    path.write_text("")
    monkeypatch.setattr("inkling_interp.lookup_cli.check_plan", lambda plan: None)
    monkeypatch.setattr("inkling_interp.lookup_cli.subprocess.Popen", Finished)
    monkeypatch.setattr("inkling_interp.lookup_cli.merge_shards", lambda *args: [])
    args = Namespace(
        output=tmp_path / "output",
        data=tmp_path / "data",
        config=Path("configs/lookup_routing.yaml"),
    )
    plan = dict(groups=[["0", "1"], ["2", "3"], ["4", "5", "6"]], cpu_threads=8)
    launch_stage(args, study, "pilot", path, plan)
    assert [env["CUDA_VISIBLE_DEVICES"] for _, env in captured] == ["0,1", "2,3", "4,5,6"]
    assert all(env["OMP_NUM_THREADS"] == "8" for _, env in captured)


def test_worker_resume_skips_model_load_and_rejects_changed_config(study, monkeypatch, tmp_path):
    from inkling_interp.io import write_json, write_jsonl
    from inkling_interp.lookup_cli import worker

    output = tmp_path / "output"
    write_json(output / "node_plan.json", dict(groups=[["0", "1"]]))
    path = tmp_path / "pilot.jsonl"
    case = generate(study, pilot=True)[0]
    write_jsonl(path, [case])
    calls = []
    fake = type("Fake", (), {"provenance": {"requested_revision": study["model"]["revision"]}})()

    def load(settings):
        calls.append(1)
        return fake

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    monkeypatch.setattr("inkling_interp.model_wrapper.ModelWrapper.load", load)
    monkeypatch.setattr("inkling_interp.lookup_eval.hook_smoke", lambda *args: dict(passed=True))
    monkeypatch.setattr(
        "inkling_interp.lookup_eval.evaluate_case",
        lambda wrapper, row, config, stage: dict(row, status="ok", primary_eligible=True),
    )
    args = Namespace(output=output, input=path, rank=0, stage="pilot")
    worker(args, study)
    before = (output / "pilot/rank-00000.jsonl").read_bytes()
    worker(args, study)
    assert len(calls) == 1
    assert (output / "pilot/rank-00000.jsonl").read_bytes() == before
    changed = copy.deepcopy(study)
    changed["seed"] += 1
    with pytest.raises(ValueError, match="Resume configuration"):
        worker(args, changed)
