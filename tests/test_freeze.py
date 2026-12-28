import pytest

from options_lab import freeze


def make_repo(root):
    for name, text in {
        "options_lab/a.py": "x = 1\n",
        "options_lab/rules.sql": "SELECT 1;\n",
        "cpp/qe.cpp": "int main() {}\n",
        "cpp/CMakeLists.txt": "project(qe)\n",
        "docs/plans/HEDGING-PROTOCOL.md": "# Hedging\n",
        "docs/plans/RISK-PROTOCOL.md": "# Risk\n",
        "docs/plans/PLAN.md": "# Plan\n",
        "uv.lock": "lock\n",
    }.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")


def test_no_manifest_keeps_the_test_period_closed(tmp_path):
    make_repo(tmp_path)
    with pytest.raises(freeze.NotFrozen, match="no manifest"):
        freeze.check(tmp_path)


def test_freeze_lists_code_and_protocols_only(tmp_path):
    make_repo(tmp_path)
    manifest = freeze.write(tmp_path)
    assert sorted(manifest["files"]) == [
        "cpp/CMakeLists.txt",
        "cpp/qe.cpp",
        "docs/plans/HEDGING-PROTOCOL.md",
        "docs/plans/RISK-PROTOCOL.md",
        "options_lab/a.py",
        "options_lab/rules.sql",
    ]
    assert list(manifest["recorded"]) == ["uv.lock"]
    assert freeze.check(tmp_path) == manifest


def test_any_edit_closes_the_test_period_but_line_endings_do_not(tmp_path):
    make_repo(tmp_path)
    freeze.write(tmp_path)
    module = tmp_path / "options_lab/a.py"
    module.write_bytes(b"x = 1\r\n")
    freeze.check(tmp_path)  # a Windows checkout of the same text
    (tmp_path / "options_lab/new.py").write_text("y = 2\n", encoding="utf-8")
    (tmp_path / "docs/plans/PLAN.md").write_text("# Plan, updated\n", encoding="utf-8")
    freeze.check(tmp_path)  # new modules and the plan are not frozen
    module.write_text("x = 2\n", encoding="utf-8")
    with pytest.raises(freeze.NotFrozen, match="options_lab/a.py"):
        freeze.check(tmp_path)
    module.unlink()
    with pytest.raises(freeze.NotFrozen, match="options_lab/a.py"):
        freeze.check(tmp_path)
