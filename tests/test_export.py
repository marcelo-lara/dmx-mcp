"""Copying positions into another project's pois.json."""

import json
import subprocess

import pytest

from dmx_mcp import export


def poi(i, pan, **extra):
    return {"id": i, "name": i.title(), "location": {"x": 0, "y": 0, "z": 0},
            "fixtures": {"h": {"pan": pan, "tilt": 5} | extra}}


@pytest.fixture
def dest(tmp_path, monkeypatch):
    rig = tmp_path / "rigs" / "r"
    rig.mkdir(parents=True)
    (rig / "pois.json").write_text(json.dumps([poi("same", 1), poi("moved", 2), poi("new", 3)]))
    monkeypatch.setattr(export, "RIGS", tmp_path / "rigs")
    repo = tmp_path / "show"
    repo.mkdir()
    path = repo / "pois.json"
    mark = {"checked": {"result": "hits"}}
    path.write_text(json.dumps([poi("same", 1, **mark), poi("moved", 9, **mark), poi("theirs", 4)]))
    for cmd in (["init", "-q"], ["add", "."],
                ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "x"]):
        subprocess.run(["git", *cmd], cwd=repo, check=True)
    return path


def test_dry_run_writes_nothing(dest, capsys):
    before = dest.read_text()
    export.main([str(dest), "--rig", "r"])
    out = capsys.readouterr().out
    assert "moved: h pan 9 tilt 5 -> pan 2 tilt 5" in out and "new: new target" in out
    assert "same" not in out and dest.read_text() == before


def test_write_merges_into_the_same_file(dest):
    inode = dest.stat().st_ino
    export.main([str(dest), "--rig", "r", "--write"])
    data = {t["id"]: t["fixtures"]["h"] for t in json.loads(dest.read_text())}
    assert list(data) == ["same", "moved", "theirs", "new"]
    assert "checked" in data["same"] and data["moved"] == {"pan": 2, "tilt": 5}
    assert dest.stat().st_ino == inode


def test_uncommitted_changes_are_refused(dest, capsys):
    dest.write_text(dest.read_text() + "\n")
    before = dest.read_text()
    with pytest.raises(SystemExit):
        export.main([str(dest), "--rig", "r", "--write"])
    assert "uncommitted" in capsys.readouterr().err and dest.read_text() == before
