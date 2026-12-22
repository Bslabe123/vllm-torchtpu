# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Contract tests for `.github/ubench/workflows.json` and uBench workflows."""

from __future__ import annotations

import json
import os
import pathlib
import re
import subprocess

import pytest
import yaml

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
_WORKFLOWS_DIR = _REPO_ROOT / ".github" / "workflows"
_MAPPING_PATH = _REPO_ROOT / ".github" / "ubench" / "workflows.json"
_CONFIG_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_.-]{0,127}\Z", re.ASCII)
_FORBIDDEN_REF_KEYS = frozenset(
    {
        "ref",
        "refs",
        "ref_type",
        "target_ref",
        "sha",
        "commit",
        "commit_sha",
        "head_sha",
        "branch",
        "tag",
    }
)
_SHA40 = "61fafa7d90ce8383854f16c5b4ca84f61395b160"
_WORKFLOW_JOBS = (
    ("ubench-eval.yml", "ubench-eval"),
    ("ubench-eval-nightly.yml", "ubench-eval-nightly"),
)


def _load_step_script(workflow_file: str, job_id: str, step_name: str) -> str:
    workflow = yaml.safe_load(
        (_WORKFLOWS_DIR / workflow_file).read_text(encoding="utf-8")
    )
    step = next(
        item
        for item in workflow["jobs"][job_id]["steps"]
        if item.get("name") == step_name
    )
    return str(step["run"])


def test_ubench_workflow_mapping_contract() -> None:
    raw_bytes = _MAPPING_PATH.read_bytes()
    assert len(raw_bytes) <= 65536
    data = json.loads(raw_bytes.decode("utf-8"))
    assert set(data) == {"schema_version", "workflows"}
    assert data["schema_version"] == 1 and not isinstance(data["schema_version"], bool)
    workflows = data["workflows"]
    assert set(workflows) == {"ubench-eval.yml", "ubench-eval-nightly.yml"}
    assert workflows["ubench-eval.yml"] == [{"config_id": "qwen3_5_35b_a3b_fp8_eval"}]
    assert workflows["ubench-eval-nightly.yml"] == [
        {"config_id": "qwen3_5_35b_a3b_fp8_eval_nightly"}
    ]

    for wf_name, entries in workflows.items():
        assert (_WORKFLOWS_DIR / wf_name).is_file()
        assert isinstance(entries, list) and 1 <= len(entries) <= 50
        seen: set[str] = set()
        for entry in entries:
            assert isinstance(entry, dict)
            assert _FORBIDDEN_REF_KEYS.isdisjoint(k.lower() for k in entry)
            assert set(entry) == {"config_id"}
            config_id = entry["config_id"]
            assert isinstance(config_id, str)
            assert _CONFIG_ID_RE.fullmatch(config_id)
            assert config_id not in seen
            seen.add(config_id)


@pytest.mark.parametrize(("workflow_file", "job_id"), _WORKFLOW_JOBS)
def test_ubench_eval_workflow_security_contract(
    workflow_file: str, job_id: str
) -> None:
    workflow_text = (_WORKFLOWS_DIR / workflow_file).read_text(encoding="utf-8")
    workflow = yaml.safe_load(workflow_text)

    # PyYAML 1.1 parses bare `on:` as boolean True.
    triggers = workflow.get("on", workflow.get(True))
    assert set(triggers) <= {"workflow_dispatch", "schedule"}
    assert "workflow_dispatch" in triggers
    assert triggers["workflow_dispatch"] is None
    assert "run-name" not in workflow

    assert workflow["permissions"] == {}
    assert "secrets." not in workflow_text
    assert "UBENCH_EVAL_STATUS_BASE_URL" not in workflow_text

    job = workflow["jobs"][job_id]
    assert job["timeout-minutes"] == 5
    assert "github.repository == 'vllm-project/vllm-torchtpu'" in job["if"]
    assert "vars.UBENCH_EVAL_LIVE == 'true'" in job["if"]

    for step in job["steps"]:
        assert "uses" not in step
        assert "${{ inputs." not in step.get("run", "")


@pytest.mark.parametrize(
    ("run_id", "attempt", "head_sha", "expected_rc"),
    [
        ("19482710421", "2", _SHA40, 0),
        ("", "1", _SHA40, 1),
        ("12a", "1", _SHA40, 1),
        ("19482710421", "", _SHA40, 1),
        ("19482710421", "-1", _SHA40, 1),
        ("19482710421", "1", "61fafa7", 1),
        ("19482710421", "1", "not-a-sha", 1),
    ],
)
def test_ubench_eval_workflow_validates_run_metadata(
    run_id: str, attempt: str, head_sha: str, expected_rc: int
) -> None:
    script = _load_step_script(
        "ubench-eval.yml", "ubench-eval", "Validate run metadata"
    )
    env = {
        **os.environ,
        "RUN_ID": run_id,
        "RUN_ATTEMPT": attempt,
        "HEAD_SHA": head_sha,
    }
    result = subprocess.run(
        ["bash", "-c", script],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == expected_rc


@pytest.mark.parametrize(("workflow_file", "job_id"), _WORKFLOW_JOBS)
def test_ubench_eval_workflow_writes_request_recorded_summary(
    tmp_path: pathlib.Path, workflow_file: str, job_id: str
) -> None:
    step_summary = tmp_path / "step_summary.md"
    env = {
        **os.environ,
        "RUN_ID": "19482710421",
        "RUN_ATTEMPT": "2",
        "HEAD_SHA": _SHA40,
        "EVENT_NAME": "workflow_dispatch",
        "WORKFLOW_FILE": workflow_file,
        "GITHUB_STEP_SUMMARY": str(step_summary),
    }
    result = subprocess.run(
        [
            "bash",
            "-c",
            _load_step_script(workflow_file, job_id, "Write request summary"),
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    written = step_summary.read_text(encoding="utf-8")
    assert "## uBench Eval Request Recorded" in written
    assert "`gh-run-19482710421-2-<index>`" in written
    assert f"`{workflow_file}`" in written
    assert f"`{_SHA40}`" in written
    assert "`.github/ubench/workflows.json`" in written

    internal_check = subprocess.run(
        [
            "python3",
            str(_REPO_ROOT / "tools" / "check_internal_refs.py"),
            str(step_summary),
            str(_MAPPING_PATH),
            str(_WORKFLOWS_DIR / workflow_file),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert internal_check.returncode == 0, internal_check.stdout
