import pytest

from inkling_interp.analysis import gate_difference_in_differences
from inkling_interp.cluster import gpu_groups
from inkling_interp.cohorts import build_cohorts, classify
from inkling_interp.datasets import adapt_record, generate_synthetic, load_examples
from inkling_interp.io import Journal, merge_shards, write_jsonl

SCREEN = dict(
    wrong_margin=-0.5,
    correct_margin=0.5,
    easy_margin=1.0,
    confident_probability=0.5,
    uncertain_entropy=3.0,
    cohort_limit=10,
    length_tolerance=10,
)


def score(correct, margin=1.1):
    return dict(correct=correct, margin=margin, top_probability=0.8, entropy=1.0)


def row(id_, family, corrects, length=100):
    return dict(
        id=id_,
        status="ok",
        example=dict(family=family),
        prompt_tokens=length,
        scores={str(i + 1): score(c, 1.1 if c else -1.1) for i, c in enumerate(corrects)},
    )


def test_synthetic_reproducibility_and_pair_ground_truth(tmp_path):
    rows = generate_synthetic(400, 42)
    assert [r.to_dict() for r in rows] == [r.to_dict() for r in generate_synthetic(400, 42)]
    assert len({r.id for r in rows}) == 400
    lookup = {r.id: r for r in rows}
    for item in rows:
        assert item.answer in "ABCD"
        if item.pair_id:
            assert lookup[item.pair_id].pair_id == item.id
            assert lookup[item.pair_id].answer != item.answer
            assert lookup[item.pair_id].bridge == item.bridge
    file = tmp_path / "examples.jsonl"
    write_jsonl(file, (r.to_dict() for r in rows))
    assert len(load_examples(file)) == 400


@pytest.mark.parametrize(
    "corrects,expected",
    [
        ([False, True, True], "Loop-Required"),
        ([False, False, True], "Loop-Required"),
        ([True, True, True], "Loop-Invariant"),
        ([True, False, False], "Loop-Degraded"),
        ([False, False, False], "Always-Fail"),
    ],
)
def test_cohort_labels(corrects, expected):
    r = row("x", "math", corrects)
    cohort, annotations = classify(r["scores"], SCREEN)
    assert cohort == expected
    if expected == "Loop-Required":
        assert ("Flip@2" if corrects[1] else "Flip@3") in annotations


def test_matching_no_reuse_and_margin_exclusion():
    rows = [
        row("target1", "math", [False, False, True]),
        row("target2", "math", [False, True, True]),
        row("easy", "math", [True, True, True], 105),
        row("wrong_domain", "bfs", [True, True, True]),
        row("long", "math", [True, True, True], 500),
        row("hard", "math", [False, False, False]),
    ]
    selected, report = build_cohorts(rows, SCREEN)
    assert len({r["id"] for r in selected}) == len(selected)
    assert {r["id"] for r in selected} == {"target1", "target2", "easy", "hard"}
    assert len(report["unmatched"]) == 2
    noisy = row("noisy", "math", [False, False, True])
    noisy["scores"]["1"]["margin"] = -0.1
    assert classify(noisy["scores"], SCREEN)[0] == "Unassigned"


def test_gpu_groups_and_sharding():
    assert gpu_groups("GPU-a,GPU-b,GPU-c,GPU-d", 2) == [["GPU-a", "GPU-b"], ["GPU-c", "GPU-d"]]
    for count in (0, 3):
        with pytest.raises(ValueError):
            gpu_groups("0,1,2,3", count)
    with pytest.raises(ValueError):
        gpu_groups("0,0", 1)
    shards = [list(range(103))[rank::8] for rank in range(8)]
    assert sorted(x for shard in shards for x in shard) == list(range(103))


def test_journal_resume_crash_repair_and_strict_merge(tmp_path):
    a = Journal(tmp_path, "screen", 0, 2, "sig")
    a.append({"id": "a"})
    a.close()
    with (tmp_path / "screen/rank-00000.jsonl").open("ab") as h:
        h.write(b'{"id":')
    a = Journal(tmp_path, "screen", 0, 2, "sig", resume=True)
    assert a.done == {"a"}
    a.close()
    with pytest.raises(ValueError):
        Journal(tmp_path, "screen", 0, 2, "different", resume=True)
    with pytest.raises(ValueError, match="Missing worker"):
        merge_shards(tmp_path, "screen", ["a", "b"])
    b = Journal(tmp_path, "screen", 1, 2, "sig")
    b.append({"id": "b"})
    b.close()
    assert len(merge_shards(tmp_path, "screen", ["a", "b"])) == 2
    with pytest.raises(ValueError, match="Incomplete"):
        merge_shards(tmp_path, "screen", ["a", "b", "c"])


def test_prompt_level_did_avoids_layer_pseudoreplication():
    def gates(a, b):
        return [{"pass": p, "forget_l2": v} for p, v in ((2, a), (3, b)) for _ in range(48)]

    rows = [
        dict(
            id="target",
            cohort="Loop-Required",
            annotations=["Confident-Wrong@1"],
            gates=gates(1, 4),
        ),
        dict(id="easy", cohort="Loop-Invariant", matched_to="target", gates=gates(1, 2)),
    ]
    result = gate_difference_in_differences(rows)
    assert result["Loop-Invariant/all"]["n"] == 1
    assert result["Loop-Invariant/all"]["estimate"] == 2


def test_benchmark_adapters():
    gpqa = {
        "Question": "Q?",
        "Correct Answer": "yes",
        **{f"Incorrect Answer {i}": f"no{i}" for i in (1, 2, 3)},
    }
    converted = adapt_record(gpqa, "gpqa", 0)
    assert converted.metadata["options"][ord(converted.answer) - 65] == "yes"
    assert adapt_record({"input": "Q", "target": "(B)"}, "bbh", 0).answer == "B"
    assert adapt_record({"category": "history"}, "mmlu_pro", 0) is None


def test_launcher_sets_gpu_visibility_and_global_ranks(monkeypatch, tmp_path):
    import argparse

    from inkling_interp.cluster import launch

    captured = []

    class Finished:
        returncode = 0

        def __init__(self, command, env):
            captured.append((command, env))

        def poll(self):
            return 0

        def wait(self, timeout=None):
            return 0

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-a,GPU-b,GPU-c,GPU-d")
    monkeypatch.setattr("inkling_interp.cluster.subprocess.Popen", Finished)
    args = argparse.Namespace(
        gpus_per_worker=2,
        nodes=3,
        node_rank=1,
        cpu_threads=4,
        stage="screen",
        config="config.yaml",
        input="input.jsonl",
        output=str(tmp_path),
        means=None,
        pairs=None,
        model_id=None,
        passes=None,
        resume=False,
    )
    launch(args)
    assert [env["CUDA_VISIBLE_DEVICES"] for _, env in captured] == ["GPU-a,GPU-b", "GPU-c,GPU-d"]
    assert [cmd[cmd.index("--rank") + 1] for cmd, _ in captured] == ["2", "3"]
    assert all(cmd[cmd.index("--world-size") + 1] == "6" for cmd, _ in captured)
    assert all(env["OMP_NUM_THREADS"] == "4" for _, env in captured)


def test_precision_parity_reports_flip_membership(tmp_path):
    from inkling_interp.analysis import precision_parity

    def record(corrects):
        return {
            "id": "one",
            "scores": {
                str(t): dict(
                    target_id=1,
                    prediction=1 if c else 2,
                    correct=c,
                    target_probability=0.8 if c else 0.2,
                )
                for t, c in enumerate(corrects, 1)
            },
        }

    bf16, reference = tmp_path / "bf16.jsonl", tmp_path / "native.jsonl"
    write_jsonl(bf16, [record([False, False, True])])
    write_jsonl(reference, [record([True, True, True])])
    result = precision_parity(bf16, reference)
    assert result["flip_disagreements"] == ["one"]
    assert result["passes"]["1"]["prediction_disagreements"] == 1
