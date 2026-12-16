import json

import pytest

from karotte.cli.tasks import list_tasks
from karotte.hardware import HardwareLimits
from tests.conftest import register_hardware_plugins


def test_list_tasks_human_readable_output(capsys: pytest.CaptureFixture[str]):
    list_tasks(json_output=False)

    stdout, _ = capsys.readouterr()
    assert "Available tasks:" in stdout
    assert "  - " in stdout


def test_list_tasks_json_output(capsys: pytest.CaptureFixture[str]):
    list_tasks(json_output=True)

    stdout, _ = capsys.readouterr()
    tasks = json.loads(stdout)

    assert isinstance(tasks, list)
    assert len(tasks) > 0

    task = tasks[0]
    assert "id" in task
    assert "tools" in task
    assert isinstance(task["id"], str)
    assert isinstance(task["tools"], list)


def test_list_tasks_nodes_default_to_one(capsys: pytest.CaptureFixture[str]):
    list_tasks(json_output=True)

    tasks = json.loads(capsys.readouterr().out)
    assert {task["nodes"] for task in tasks} == {1}


def test_list_tasks_nodes_come_from_the_hardware_plugin(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    register_hardware_plugins(
        monkeypatch,
        default={"a": "cpu"},
        limits={"a": lambda _hw: HardwareLimits(nodes=3)},  # pyright: ignore[reportUnknownLambdaType]
    )

    list_tasks(json_output=True)

    tasks = json.loads(capsys.readouterr().out)
    assert {task["nodes"] for task in tasks} == {3}
