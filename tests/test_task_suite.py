import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from karotte.create_env import create_env


@pytest.mark.parametrize(
    "variants",
    [
        ["one", "two"],
        ["user-id", "user_id", "user.id", "user_id_2"],
        ["user_id_2", "user.id", "user_id", "user-id"],
    ],
    ids=["distinct", "colliding", "colliding-reversed"],
)
def test_suite_discovers_every_distinct_task(tmp_path: Path, variants: list[str]):
    # Render the shipped template, then scaffold a suite with custom axes.
    # Skip dependency installation; these checks only need the test venv.
    env_dir = tmp_path / "my_env"
    with patch("karotte.create_env.run_uv"):
        create_env(env_dir, templates=["default"], no_lock=True)

    tasks_dir = env_dir / "src/environment/tasks"
    suite_dir = tasks_dir / "field_query"
    shutil.copytree(tasks_dir / "_template_suite", suite_dir)
    for file in suite_dir.rglob("*.py"):
        file.write_text(file.read_text().replace("_template_suite", "field_query"))

    configs = suite_dir / "task_configs"
    generator = configs / "create_task_configs.py"
    generator.write_text(
        generator.read_text()
        .replace('SUITE_ID = "template-suite"', 'SUITE_ID = "field-query"')
        .replace('["one", "two"]', repr(variants))
    )
    calibration = configs / "create_calibration_configs.py"
    calibration.write_text(
        calibration.read_text().replace(
            "max_score=1.0",
            "max_score=float(list(loop_over_tasks()).index(variant) + 1)",
        )
    )

    env = os.environ | {
        "PYTHONPATH": str(env_dir / "src"),
        "LITELLM_LOCAL_MODEL_COST_MAP": "True",
    }

    def run(*args: str) -> str:
        return subprocess.run(
            [sys.executable, *args],
            cwd=env_dir,
            env=env,
            capture_output=True,
            text=True,
            check=True,
        ).stdout

    # The underlying command used by 'just gen-configs'.
    run("-m", "environment.suite", "field_query")

    ids = [f"field-query-{variant}" for variant in variants]
    for name in ("task_configs.json", "calibration_configs.json"):
        rows = json.loads((configs / name).read_text())
        assert [row["task_id"] for row in rows] == ids

    # Discover in a fresh process, just as a real 'karotte tasks list' does.
    listed = json.loads(
        run("-c", "from karotte.cli import entry; entry()", "tasks", "list", "--json")
    )
    assert [task["id"] for task in listed] == sorted(["example-task", *ids])

    selected = json.loads(
        run(
            "-c",
            """
import json
import sys
from karotte.load_tasks import load_task
from karotte import EvaluationRunConfig

tasks = [
    load_task(EvaluationRunConfig(run_id="", task_id=task_id, model="", model_api_key=""))
    for task_id in json.loads(sys.argv[1])
]
print(json.dumps([
    [task.id, task.task_config.variant, task.task_calibration.task_id,
     task.task_calibration.max_score, type(task).__name__]
    for task in tasks
]))
""",
            json.dumps(ids),
        )
    )
    names = [row[-1] for row in selected]
    assert len(set(names)) == len(ids)
    assert [row[:-1] for row in selected] == [
        [task_id, variant, task_id, index + 1]
        for index, (task_id, variant) in enumerate(zip(ids, variants, strict=True))
    ]
    # A naturally suffixed name must not be consumed by a colliding task.
    for task_id, name in zip(ids, names, strict=True):
        if task_id.endswith(("one", "two", "user_id_2")):
            assert name == f"Task_{task_id.replace('-', '_')}"
