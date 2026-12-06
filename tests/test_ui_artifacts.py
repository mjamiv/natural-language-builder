"""Security tests for UI artifact downloads."""

from ui import run_manager


def test_artifact_path_selects_existing_top_level_file(tmp_path, monkeypatch):
    report = tmp_path / "report.md"
    report.write_text("ok")
    monkeypatch.setattr(run_manager, "_get_run", lambda _run_id: {"output_dir": str(tmp_path)})

    assert run_manager.get_artifact_path("run-1", "report.md") == report.resolve()


def test_artifact_path_rejects_traversal_and_nested_paths(tmp_path, monkeypatch):
    (tmp_path / "report.md").write_text("ok")
    monkeypatch.setattr(run_manager, "_get_run", lambda _run_id: {"output_dir": str(tmp_path)})

    assert run_manager.get_artifact_path("run-1", "../report.md") is None
    assert run_manager.get_artifact_path("run-1", "nested/report.md") is None
    assert run_manager.get_artifact_path("run-1", "") is None
