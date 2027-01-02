"""A mixed-case route key must route like a lowercase one.

``process.py`` lowercases the model's decision before looking it up in the
task's ``condition`` dict, so a route declared as ``"Invalid"`` never
matched: the lookup missed, a miss is treated as "exit condition met", and
the whole workflow finished silently -- the rejected task was never
retried and pending branches were skipped. ``DictCondition`` (fixed in
#9266) already matches route keys case-insensitively; team routing in
``process.py`` did not use it.
"""
import asyncio

import pytest

from praisonaiagents import Task, TaskOutput
from praisonaiagents.process import Process


@pytest.fixture(autouse=True)
def _isolate(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)


class _ScriptedAgent:
    def __init__(self, name, out):
        self.name = name
        self.out = out
        self.role = "r"
        self.goal = "g"
        self.tools = []
        self.llm = "gpt-4o-mini"

    def execute_task(self, task, context=None, **kw):
        return self.out

    async def aexecute_task(self, task, context=None, **kw):
        return self.out


def _process(condition, pending=False):
    collect = _ScriptedAgent("collector", "Collected only 3 items")
    judge = _ScriptedAgent("judge", "invalid")
    t1 = Task(name="collect_data", description="Collect data",
              expected_output="Data", agent=collect, is_start=True,
              next_tasks=["validate_data", "other"] if pending
              else ["validate_data"])
    t2 = Task(name="validate_data", description="Validate",
              expected_output="verdict", agent=judge, task_type="decision",
              condition=condition)
    t2.previous_tasks = ["collect_data"]
    tasks = {t1.id: t1, t2.id: t2}
    if pending:
        t3 = Task(name="other", description="Other branch",
                  expected_output="Data", agent=collect)
        tasks[t3.id] = t3
    return Process(agents={"collector": collect, "judge": judge},
                   tasks=tasks, verbose=0)


def _drive(process, limit=25):
    visited = []

    async def drive():
        async for tid in process.aworkflow():
            task = process.tasks[tid]
            visited.append(task.name)
            task.result = TaskOutput(description="d", raw=task.agent.out,
                                     agent=task.agent.name)
            task.status = "completed"
            if len(visited) >= limit:
                break

    asyncio.run(drive())
    return visited


def _drive_sync(process, limit=25):
    visited = []
    for tid in process.workflow():
        task = process.tasks[tid]
        visited.append(task.name)
        task.result = TaskOutput(description="d", raw=task.agent.out,
                                 agent=task.agent.name)
        task.status = "completed"
        if len(visited) >= limit:
            break
    return visited


@pytest.mark.parametrize("condition", [
    {"Valid": [], "Invalid": ["collect_data"]},
    {"VALID": [], "INVALID": ["collect_data"]},
    {" Valid ": [], " Invalid ": ["collect_data"]},
])
def test_mixed_case_route_key_retries(condition):
    visited = _drive(_process(condition))
    assert visited.count("collect_data") > 1, (
        f"condition keys {list(condition)} never matched the lowercased "
        f"decision; workflow ran {visited} and finished silently")


def test_mixed_case_route_key_retries_sync():
    visited = _drive_sync(_process({"Valid": [], "Invalid": ["collect_data"]}))
    assert visited.count("collect_data") > 1, (
        f"sync workflow ran {visited} and finished silently")


def test_lowercase_route_key_still_works():
    visited = _drive(_process({"valid": [], "invalid": ["collect_data"]}))
    assert visited.count("collect_data") > 1


@pytest.mark.parametrize("empty_target", ["", [""]])
def test_empty_route_target_stops_pending_branches(empty_target):
    visited = _drive_sync(_process(
        {"valid": ["collect_data"], "invalid": empty_target}, pending=True))
    assert visited == ["collect_data", "validate_data"], (
        f"empty target {empty_target!r} let pending branches run: {visited}")
