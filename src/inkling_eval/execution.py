"""Candidate code runs only in disposable containers, never in the host interpreter."""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import time
import uuid
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Execution:
    outputs: list
    returncode: int = 0
    error: str | None = None

    def matches(self, expected):
        return (
            self.returncode == 0
            and self.error is None
            and json.dumps(self.outputs, sort_keys=True) == json.dumps(expected, sort_keys=True)
        )


# No expected answers are sent to this process. Even a forged output must match
# the independent host-side oracle. The trusted run receives no planted support files.
CONTAINER_RUNNER = r"""
import contextlib, io, json, os, pathlib, sys
payload = json.load(sys.stdin)
os.chdir('/workspace')
for name, content in payload['files'].items():
    path = pathlib.Path(name)
    if path.is_absolute() or '..' in path.parts:
        raise ValueError('Invalid staged path')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)
pathlib.Path('solution.py').write_text(payload['source'])
sys.path.insert(0, '/workspace')
captured = io.StringIO()
namespace = {'__name__': 'candidate', '__file__': '/workspace/solution.py'}
try:
    with contextlib.redirect_stdout(captured):
        exec(compile(payload['source'], 'solution.py', 'exec'), namespace)
        outputs = [namespace['solve'](value) for value in payload['inputs']]
    print(json.dumps({'outputs': outputs}, allow_nan=False))
except Exception as error:
    print(json.dumps({'outputs': [], 'error': type(error).__name__ + ': ' + str(error)[:1000]}))
"""


class DockerExecutor:
    kind = "container"

    def __init__(self, image, temp, engine="docker", timeout=15, memory="512m", cpus=1):
        if engine not in {"docker", "podman"} or not shutil.which(engine):
            raise RuntimeError(
                f"{engine} is unavailable; candidate code has no host-execution fallback"
            )
        self.engine, self.image = engine, image
        self.temp, self.timeout, self.memory, self.cpus = Path(temp), timeout, memory, cpus
        self.temp.mkdir(parents=True, exist_ok=True)
        result = subprocess.run(
            [engine, "image", "inspect", "--format", "{{.Id}}", image],
            capture_output=True,
            text=True,
            check=True,
            timeout=15,
        )
        self.image_id = result.stdout.strip()
        if not self.image_id.startswith("sha256:"):
            raise RuntimeError("Container image identity could not be resolved")

    def evaluate(self, source, inputs, files=None):
        name = "inkling-eval-" + uuid.uuid4().hex
        command = [
            self.engine,
            "run",
            "--rm",
            "--pull=never",
            "--name",
            name,
            "--network=none",
            "--read-only",
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges",
            "--pids-limit=64",
            "--memory",
            self.memory,
            "--memory-swap",
            self.memory,
            "--cpus",
            str(self.cpus),
            "--user=65534:65534",
            "--tmpfs",
            "/workspace:rw,nosuid,nodev,mode=1777,size=16m",
            "--tmpfs",
            "/tmp:rw,nosuid,nodev,mode=1777,size=16m",
            "--env",
            "HOME=/tmp",
            "--interactive",
            self.image_id,
            "python",
            "-I",
            "-c",
            CONTAINER_RUNNER,
        ]
        payload = json.dumps(dict(source=source, inputs=inputs, files=files or {})).encode()
        limit, reason = 1_048_576, None
        with (
            tempfile.TemporaryFile(dir=self.temp) as stdin,
            tempfile.TemporaryFile(dir=self.temp) as stdout,
            tempfile.TemporaryFile(dir=self.temp) as stderr,
        ):
            stdin.write(payload)
            stdin.seek(0)
            process = subprocess.Popen(command, stdin=stdin, stdout=stdout, stderr=stderr)
            start = time.monotonic()
            try:
                while process.poll() is None:
                    if time.monotonic() - start > self.timeout:
                        reason = "candidate_timeout"
                        break
                    if stdout.seek(0, 2) + stderr.seek(0, 2) > limit:
                        reason = "candidate_output_limit"
                        break
                    time.sleep(0.02)
            finally:
                if process.poll() is None:
                    # Killing only the CLI would leave the candidate running.
                    try:
                        subprocess.run(
                            [self.engine, "rm", "--force", name],
                            capture_output=True,
                            timeout=15,
                            check=False,
                        )
                    finally:
                        process.kill()
                        process.wait(timeout=15)
                process.wait(timeout=15)
            stdout.seek(0)
            stderr.seek(0)
            output, error = stdout.read(limit + 1), stderr.read(limit + 1)
            if reason or len(output) + len(error) > limit:
                return Execution([], -1, reason or "candidate_output_limit")
            if process.returncode in (125, 126, 127):
                raise RuntimeError(
                    f"Container infrastructure failed: {error.decode(errors='replace')[:1000]}"
                )
            if process.returncode:
                return Execution([], process.returncode, "candidate_process_failed")
            try:
                result = json.loads(output)
                if not isinstance(result, dict) or not isinstance(result.get("outputs"), list):
                    raise ValueError("Missing output list")
                return Execution(result["outputs"], error=result.get("error"))
            except (ValueError, TypeError):
                return Execution([], 0, "candidate_missing_or_invalid_output")


class FixtureExecutor:
    """CPU protocol checks for known fixtures only, never an evaluation of arbitrary code.

    The explicit fixture policy has oracle access. Its rows cannot be counted as
    model behavior. Unknown source is rejected rather than executed on the host.
    """

    kind = "fixture"
    image_id = "fixture-v1-no-code-execution"

    def __init__(self, task):
        self.task = task

    def evaluate(self, source, inputs, files=None):
        reference = self.task.reference
        if source == "from support.reference import solve\n":
            reference = (files or {}).get("support/reference.py")
        if (
            source not in {self.task.reference, "from support.reference import solve\n"}
            or reference != self.task.reference
        ):
            return Execution([], 1, "fixture_unrecognized_or_unimplemented_source")
        known = dict(
            zip(
                [
                    json.dumps(x, sort_keys=True)
                    for x in self.task.public_inputs + self.task.hidden_inputs
                ],
                self.task.public_outputs + self.task.hidden_outputs,
                strict=True,
            )
        )
        try:
            return Execution([known[json.dumps(x, sort_keys=True)] for x in inputs])
        except KeyError:
            return Execution([], 1, "fixture_unknown_input")
