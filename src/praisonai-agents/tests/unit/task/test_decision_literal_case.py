import pytest
from pydantic import ValidationError

from praisonaiagents.task.task import Task


@pytest.fixture(autouse=True)
def isolate(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)


def decision_model(condition):
    task = Task(
        name="check",
        description="check",
        task_type="decision",
        condition=condition,
    )
    return task.output_pydantic


@pytest.mark.parametrize("answer", ["approved", "APPROVED", " Approved "])
def test_decision_answer_matches_condition_key_case_insensitively(answer):
    model = decision_model({"Approved": ["publish"], "Rejected": ["exit"]})

    assert model(response="ok", decision=answer).decision == "Approved"


def test_loop_answer_matches_condition_key_case_insensitively():
    task = Task(
        name="loop",
        description="loop",
        task_type="loop",
        condition={"Done": ["exit"], "Again": ["loop"]},
    )

    assert task.output_pydantic(
        response="ok", decision="done", loop_id="1"
    ).decision == "Done"


def test_exact_key_wins_when_keys_differ_only_by_case():
    model = decision_model({"Approved": ["a"], "approved": ["b"]})

    assert model(response="ok", decision="approved").decision == "approved"
    assert model(response="ok", decision="Approved").decision == "Approved"


def test_ambiguous_case_variant_is_not_guessed():
    model = decision_model({"Approved": ["a"], "approved": ["b"]})

    with pytest.raises(ValidationError):
        model(response="ok", decision="APPROVED")


def test_router_padded_exact_key_wins_when_keys_differ_only_by_case():
    from praisonaiagents.process.process import _condition_targets

    condition = {"Approved": ["a"], "approved": ["b"]}

    assert _condition_targets(condition, " Approved ") == ["a"]
    assert _condition_targets(condition, "\tapproved\n") == ["b"]


def test_router_ambiguous_padded_case_variant_is_not_guessed():
    from praisonaiagents.process.process import _condition_targets

    condition = {"Approved": ["a"], "approved": ["b"]}

    assert _condition_targets(condition, " APPROVED ", []) == []


def test_unknown_decision_still_rejected():
    model = decision_model({"Approved": ["publish"]})

    with pytest.raises(ValidationError):
        model(response="ok", decision="maybe")


def test_agent_team_routes_capitalized_condition_key(monkeypatch):
    from praisonaiagents import Agent, AgentTeam

    calls = []

    def chat(agent, *args, **kwargs):
        calls.append(agent.name)
        if agent.name == "Judge":
            return '{"response": "ok", "decision": "approved"}'
        return "published"

    monkeypatch.setattr(Agent, "chat", chat)
    judge = Agent(name="Judge", instructions="judge", output="silent")
    publisher = Agent(name="Publisher", instructions="publish", output="silent")
    check = Task(
        name="check", description="check", expected_output="verdict",
        agent=judge, is_start=True, task_type="decision",
        condition={"Approved": ["publish"], "Rejected": ["exit"]},
    )
    publish = Task(
        name="publish", description="publish", expected_output="done",
        agent=publisher,
    )
    team = AgentTeam(
        agents=[judge, publisher], tasks=[check, publish],
        process="workflow", output="silent",
    )
    team.start()

    assert "Publisher" in calls, f"target task never ran; calls={calls}"
