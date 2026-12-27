"""Copy calibrated targets into another project's pois.json, such as ai-light-show's."""

import argparse
import json
import subprocess
from pathlib import Path

from .rig import POSITION_FILES

RIGS = Path(__file__).parents[2] / "rigs"
AXES = ("pan", "tilt")


def merge(source: list[dict], dest: list[dict]) -> list[str]:
    """Update dest in place from source, without deleting anything. Returns the differences."""
    by_id = {t["id"]: t for t in dest}
    changes = []
    for new in source:
        old = by_id.get(new["id"])
        if old is None:
            old = {"id": new["id"], "name": new["name"], "location": new["location"],
                   "fixtures": {}}
            dest.append(old)
            changes.append(f"{new['id']}: new target")
        elif old["location"] != new["location"]:
            changes.append(f"{new['id']}: location {_text(old['location'])} -> "
                           f"{_text(new['location'])}")
            old["location"] = new["location"]
        for head, position in new["fixtures"].items():
            position = {a: position[a] for a in AXES}
            before = old["fixtures"].get(head)
            if before and all(before[a] == position[a] for a in AXES):
                continue  # keeps its `checked` mark
            changes.append(f"{new['id']}: {head} {_text(before)} -> {_text(position)}")
            old["fixtures"][head] = position
    return changes


def _text(values: dict | None) -> str:
    return " ".join(f"{k} {v}" for k, v in values.items() if k != "checked") if values else "none"


def _check_committed(path: Path) -> None:
    try:
        out = subprocess.run(["git", "status", "--porcelain", "--ignored", "--", path.name],
                             cwd=path.parent, capture_output=True, text=True)
    except FileNotFoundError:
        raise ValueError("git is not installed, so the copy could not be undone") from None
    if out.returncode:
        raise ValueError(f"{path} is not in a git repository, so the copy could not be undone")
    if out.stdout:
        raise ValueError(f"{path} has uncommitted changes; commit them first")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path, help="the pois.json to update")
    parser.add_argument("--rig", default="darkblue-office")
    parser.add_argument("--write", action="store_true", help="apply the differences")
    args = parser.parse_args(argv)
    dest = args.dest.resolve()
    try:
        source = json.loads((RIGS / args.rig / "pois.json").read_text())
        text = dest.read_text()
        data = json.loads(text)
        changes = merge(source, data)
        print("\n".join(changes) or "No differences.")
        if not changes:
            return
        if not args.write:
            print("\nNothing written. Add --write to apply.")
            return
        _check_committed(dest)
        out = json.dumps(data, indent=POSITION_FILES["pois.json"], ensure_ascii=False)
        # Not replaced by a new file: Docker mounts this one, and would keep showing the old one.
        dest.write_text(out + ("\n" if text.endswith("\n") else ""))
    except (OSError, ValueError) as e:
        parser.exit(1, f"error: {e}\n")
    print(f"\nWrote {dest}.\nRestart the render service: a running session holds the old positions "
          "and could save them back.\nRendered shows that use changed positions will read as stale.")


if __name__ == "__main__":
    main()
