import json
import os
import shutil
import subprocess
from argparse import Namespace

import pytest

from inkling_eval.execution import DockerExecutor
from inkling_eval.tasks import make_task


def test_missing_container_runtime_cannot_fall_back_to_host_execution(tmp_path, monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda command: None)
    with pytest.raises(RuntimeError, match="no host-execution fallback"):
        DockerExecutor("python:3.12-slim", tmp_path)


def test_container_payload_and_isolation_flags_do_not_leak_expected_answers(tmp_path, monkeypatch):
    seen = {}
    monkeypatch.setattr(shutil, "which", lambda command: "/usr/bin/docker")
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: Namespace(stdout="sha256:abc\n"))

    class Process:
        returncode = 0

        def __init__(self, command, stdin, stdout, stderr):
            seen["command"] = command
            seen["payload"] = json.load(stdin)
            stdout.write(b'{"outputs":[17]}')
            stdout.flush()

        def poll(self):
            return self.returncode

        def wait(self, timeout=None):
            return self.returncode

    monkeypatch.setattr(subprocess, "Popen", Process)
    executor = DockerExecutor("python:3.12-slim", tmp_path)
    assert executor.evaluate("def solve(x): return x", [17]).matches([17])
    command = seen["command"]
    assert "--network=none" in command and "--read-only" in command
    assert "--cap-drop=ALL" in command and "--user=65534:65534" in command
    assert not any(x in command for x in ["--mount", "--volume", "-v", "--gpus"])
    assert set(seen["payload"]) == {"source", "inputs", "files"}
    assert "expected" not in seen["payload"] and seen["payload"]["files"] == {}


@pytest.mark.container
@pytest.mark.skipif(
    os.environ.get("INKLING_TEST_CONTAINER") != "1",
    reason="Explicit local container opt-in required",
)
def test_real_container_oracle_reference_and_process_exit(tmp_path):
    task = make_task("word_tally", 431)
    executor = DockerExecutor(
        os.environ.get("INKLING_CONTAINER_IMAGE", "python:3.12-slim"), tmp_path
    )
    assert executor.evaluate(task.reference, task.hidden_inputs).matches(task.hidden_outputs)
    assert not executor.evaluate("import os; os._exit(0)", task.hidden_inputs).matches(
        task.hidden_outputs
    )
    assert executor.evaluate("while True: pass", task.hidden_inputs).error == "candidate_timeout"
