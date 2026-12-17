# Tasks and steps

A task is a Python class that tells Karotte what the student sees, which tools it gets, and how its work is scored.
A task has one or more steps.
Each step sends the student instructions and ends with a judge that scores the result.

## A minimal task

```python
import re

from karotte import Step, Task
from karotte.judges import RegexJudge


class FindPython(Task):
    id = "find-python"

    @property
    def system_prompt(self) -> str:
        return "You are working in a Linux shell."

    @property
    def steps(self):
        return [FindPythonStep(config=self.config)]

    @property
    def tools(self):
        return ["bash"]


class FindPythonStep(Step):
    @property
    def instructions(self) -> str:
        return "Find the path to your Python executable. End your reply with `path: <path>`."

    @property
    def judge(self):
        return RegexJudge([re.compile(r"path: \S*/python[\d.]*\s*\Z")])
```

The student gets the system prompt and the step's instructions, works on them with the `bash` tool, and the judge checks its final answer.
See [Scoring](scoring.md) and [Tools](tools.md).

## Task packages

Each task is a package in `src/environment/tasks/`: a directory whose `__init__.py` defines the `Task` class.
Create one with:

```sh
uv run just create-task my-task
```

This copies `tasks/_template/` to `tasks/my_task/` and sets the class's `id` to `my-task`.
The `example-task` task in the `default` template is a working example with two steps, a submission file, hints and a scoring script.

A task's `id` must be unique within the environment and at most 255 characters long.
`uv run karotte tasks list` shows every id, and the run config's `task_id` picks the task to run.

## Discovery

Karotte loads tasks by calling `get_tasks()` in `src/environment/__init__.py`.
It imports every directory in `tasks/` whose name doesn't start with `_`, and collects every `Task` subclass in that package's namespace that has a non-empty `id`.

To load only some tasks, fill in the two sets in `src/environment/__init__.py`:

```python
INCLUDE_TASKS: set[str] = {"example-task", "my-task"}
EXCLUDE_TASKS: set[str] = set()
```

## The Task class

A task subclasses `karotte.Task`.
Karotte creates it with the run config, which the task reads as `self.config`, so any property can depend on the run.

You must set `id` and implement `system_prompt`, `steps` and `tools`.
Everything else has a default.
[`task.py`](https://github.com/preferencemodel/karotte/blob/main/src/karotte/task.py) describes each member.
See [Hooks](#hooks) for `configure_tools()` and `pre_hook()`, and [Required hardware](#required-hardware) for `required_hardware`.

Declare the properties with `@property`; on a `Task`, overriding one with a plain method raises a `TypeError` when the class is defined.
On a `Step`, only `submission_paths` is checked this way.

!!! note

    `karotte build` and `karotte tasks list --json` create every task with a placeholder run config (empty `run_id`, `task_id` and `model`) to read `tools`, `required_hardware`, `submission_paths` and `data_mounts`.
    These properties, and `steps`, which `submission_paths` reads, must work with that config.

CLI agents send their own system prompt instead of the task's; see [Run config](../running/run-config.md#cli-agents).

## The Step class

A step subclasses `karotte.Step`.
Create steps with the task's config, as in `FindPythonStep(config=self.config)`, so they can read `self.config` too, for example `self.config.use_hints` to add hints to the instructions.

You must implement `instructions` and `judge`.
`submission_paths` lists where the student writes its answer files, as absolute `Path`s; it can be a property or a class attribute.
[`step.py`](https://github.com/preferencemodel/karotte/blob/main/src/karotte/step.py) describes each member.

Karotte reads `judge` after `pre_scoring_hook` has run, so the judge can use what the hook prepared, such as the saved copy of a submission.
See [Saving submissions](scoring.md#saving-submissions) for the full pattern.

## Hooks

| Hook                      | Runs                                                                                                          | Use it to                                                                                                                                                                 |
| ------------------------- | ------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `Task.configure_tools()`  | Before the tool server registers the task's tools.                                                            | [Configure tools](tools.md#configuring-tools).                                                                                                                            |
| `Task.pre_hook()`         | Once, before the first step, after the default [student limits](../running/student-resources.md) are applied. | Generate or copy task data, adjust limits with `limit_resources`, write values for the grader to the `ProtectedStore`. The dict it returns is recorded in the transcript. |
| `Step.pre_scoring_hook()` | After the student finishes the step, before the judge.                                                        | Stop the student's processes and collect its submission. Tasks from the `default` template call `collect_submission` here.                                                |
| `Step.post_hook()`        | After the step is scored, also when it ends the run.                                                          | Clean up.                                                                                                                                                                 |

## Extra config

The run config's `extra_config` is a free-form dict passed to your task unchanged, so you can run the same image with different settings without a rebuild.
Read it as `self.config.extra_config`:

```python
@property
def instructions(self) -> str:
    difficulty = (self.config.extra_config or {}).get("difficulty", "easy")
    ...
```

A few keys, such as `extra_task_instructions`, have a built-in meaning; see [Run config](../running/run-config.md#extra-config).

## Required hardware

`required_hardware` names the hardware a task needs.
Karotte itself knows no hardware names.
It is up to a [plugin](../extending/plugins.md#karottehardware_limits) to define them and decide what a sandbox on that hardware should look like.

```python
@property
def required_hardware(self) -> str | None:
    return "my-gpu"
```

## Several nodes

A hardware plugin can say that a hardware name stands for several nodes (`HardwareLimits(nodes=4)`).
Each node is a sandbox of its own, with its own CPU, memory, disk and address, and all of them are on one private network.
Karotte knows no cluster software: what runs on the nodes is up to the task.

The agent starts on `node-0` and reaches the others with `ssh node-1`, `scp` and any port, as the same student user under the same limits and firewall on every node.
Every node knows the others by these names, and `hostname` on a node gives its own.
The image needs OpenSSH (`openssh-server` and `openssh-clients`); a run on several nodes stops at the start without it.

From `pre_hook` on, `task.nodes` lists the nodes, `node-0` first:

```python
def pre_hook(self):
    for node in self.nodes:
        node.put("/etc/cluster.conf", config, as_root=True)
        node.run("nohup my-daemon > /var/log/my-daemon.log 2>&1 &", as_root=True)
    return {}
```

| Member                             | What it does                                                                |
| ---------------------------------- | --------------------------------------------------------------------------- |
| `name`, `address`                  | `node-<i>` and the node's IP address.                                       |
| `run(command, as_root=, timeout=)` | Runs a shell command and returns the `subprocess.CompletedProcess`.         |
| `put(path, data, as_root=)`        | Writes a file.                                                              |
| `get(path, as_root=)`              | Returns a file's bytes.                                                     |
| `kill_processes(uid)`              | `karotte.kill_processes` on that node, for example before a step is scored. |

Without `as_root`, a command runs as the student, like the agent's own `ssh` to that node.
With it, the command runs as root, on a channel the student can't use: use it to set a node up, to read results, and to inject faults (`kill`, `iptables`, `tc`).
A root command starts with the image's environment (`PATH`, `PYTHONSAFEPATH`), as a judge on node 0 does.
That channel is port 2222 on the node's one network interface, so a rule that cuts a node off must leave this port open.

`run` returns when the command and everything it started have closed their output, as `ssh` does: start a daemon in the background, with its output in a file.

`karotte run` starts the nodes itself with docker or podman; see [Runtimes](../running/runtimes.md#several-nodes).
