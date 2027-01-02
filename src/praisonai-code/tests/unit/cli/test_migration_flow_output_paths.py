"""Where ``praisonai migrate`` with AI saves the converted files."""

import io

import pytest

from praisonai_code.cli.features.migration_flow import MigrationFlow


class _Agent:
    def __init__(self, reply):
        self.reply = reply

    def start(self, prompt):
        return self.reply(prompt)


def _stub_agents(monkeypatch, convert):
    judge = _Agent(lambda prompt: '{"overall_score": 9, "passed": true}')
    agents = (_Agent(lambda prompt: ""), _Agent(convert), judge, _Agent(lambda prompt: ""))
    monkeypatch.setattr(MigrationFlow, "_create_agents", lambda self: agents)


def _reply(*names):
    return "".join(f"# FILE: {name}\nconverted = 1\n" for name in names)


@pytest.fixture
def project(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "agent.py").write_text("original = 1\n")
    return source


def _run(monkeypatch, source, output, *names):
    _stub_agents(monkeypatch, lambda prompt: _reply(*names))
    return MigrationFlow(str(source), output_path=str(output), dry_run=False).run()


def test_names_inside_the_output_folder_are_saved(monkeypatch, project, tmp_path):
    output = tmp_path / "out"
    names = ("agent.py", "pkg/tools.py", "./main.py", "pkg/../setup.py", str(output / "full.py"))

    result = _run(monkeypatch, project, output, *names)

    assert result.success and result.files_converted == 5 and not result.errors
    saved = sorted(p.relative_to(output).as_posix() for p in output.rglob("*.py"))
    assert saved == ["agent.py", "full.py", "main.py", "pkg/tools.py", "setup.py"]


@pytest.mark.parametrize("name", ["../other.py", "pkg/../../other.py", "{tmp}/other.py", "linked/other.py"])
def test_only_names_inside_the_output_folder_are_written(monkeypatch, project, tmp_path, name):
    output = tmp_path / "out"
    elsewhere = tmp_path / "elsewhere"
    output.mkdir()
    elsewhere.mkdir()
    if name.startswith("linked/"):
        try:
            (output / "linked").symlink_to(elsewhere, target_is_directory=True)
        except OSError:
            pytest.skip("no symlinks here")
    name = name.format(tmp=tmp_path)

    result = _run(monkeypatch, project, output, name, "agent.py")

    assert not (tmp_path / "other.py").exists()
    assert not (elsewhere / "other.py").exists()
    assert (output / "agent.py").read_text() == "converted = 1"
    assert not result.success
    assert (result.files_converted, result.files_failed) == (1, 1)
    assert result.errors == [f"Not saved, not inside {output}: {name!r}"]


def test_a_single_source_file_is_given_by_name(monkeypatch, project, tmp_path):
    source = project / "agent.py"
    output = tmp_path / "out"

    def convert(prompt):
        return _reply(prompt.split("# File: ")[1].splitlines()[0])

    _stub_agents(monkeypatch, convert)
    result = MigrationFlow(str(source), output_path=str(output), dry_run=False).run()

    assert result.success and list(result.converted_files) == ["agent.py"]
    assert (output / "agent.py").read_text() == "converted = 1"
    assert source.read_text() == "original = 1\n"


def test_the_command_shows_the_name_that_was_not_saved(monkeypatch, project, tmp_path):
    from rich.console import Console

    from praisonai_code.cli.features.migrate import _handle_ai_migration

    _stub_agents(monkeypatch, lambda prompt: _reply("../[/old].py"))
    console = Console(file=io.StringIO(), width=500)

    code = _handle_ai_migration(console, str(project), str(tmp_path / "out"), False, 1, "gpt-6-luna")

    assert code == 1
    assert "'../[/old].py'" in console.file.getvalue()
