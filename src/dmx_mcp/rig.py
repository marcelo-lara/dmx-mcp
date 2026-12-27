"""Load rig files and save calibrated positions."""

import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

POSITION_MAX = 65535
POSITION_FILES = {"pois.json": 2, "ref_coordinates.json": 4}  # file -> indent


@dataclass(frozen=True)
class Head:
    id: str
    start_address: int
    model: dict
    mount: dict

    def channel(self, name: str) -> int:
        """Absolute DMX address (1-512) of a named channel."""
        return self.start_address + self.model["channels"][name] - 1


class Rig:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.room = self._load("room.json")
        self.camera = self._load("camera.json")
        self.markers = self._load("markers.json")
        models = {m["id"]: m for m in self._load("fixtures.json")}
        patch = self._load("dmx_patch.json")
        self._check_patch(patch, models)
        self.heads = {
            f["id"]: Head(f["id"], f["start_address"], models[f["fixture_model"]], f["mount"])
            for f in patch
            if models[f["fixture_model"]]["type"] == "moving_head"
        }
        # Corners have a different id in each file, so both ids are valid targets.
        self.targets = {
            t["id"]: t for name in reversed(POSITION_FILES) for t in self._load(name)
        }
        self.views: dict[str, list[str]] = self.camera.get("views", {})
        for targets in self.views.values():
            self.check_targets(targets)

    def _load(self, name: str):
        return json.loads((self.path / name).read_text())

    @staticmethod
    def _check_patch(patch: list, models: dict) -> None:
        used: dict[int, str] = {}
        for f in patch:
            for ch in models[f["fixture_model"]]["channels"].values():
                addr = f["start_address"] + ch - 1
                if not 1 <= addr <= 512:
                    raise ValueError(f"{f['id']}: DMX address {addr} is out of range")
                if addr in used:
                    raise ValueError(f"{f['id']} and {used[addr]} share DMX address {addr}")
                used[addr] = f["id"]

    def to_metres(self, x: float, y: float, z: float) -> tuple[float, float, float]:
        r = self.room
        return x * r["width_m"], y * r["depth_m"], z * r["height_m"]

    def save_position(self, head_id: str, target_id: str, pan: int, tilt: int) -> dict:
        """Save pan/tilt for a target, in every file that lists the same location."""
        if head_id not in self.heads:
            raise KeyError(f"unknown head: {head_id}")
        if target_id not in self.targets:
            raise KeyError(f"unknown target: {target_id}")
        for v in (pan, tilt):
            if type(v) is not int or not 0 <= v <= POSITION_MAX:
                raise ValueError(f"position must be an integer from 0 to {POSITION_MAX}: {v!r}")
        location = self.targets[target_id]["location"]
        old = self.targets[target_id]["fixtures"].get(head_id)
        new = {"pan": pan, "tilt": tilt}
        for name, indent in POSITION_FILES.items():
            path = self.path / name
            data = json.loads(path.read_text())
            matches = [t for t in data if t["location"] == location]
            for t in matches:
                t["fixtures"][head_id] = dict(new)
            if matches:
                _write_atomic(path, json.dumps(data, indent=indent, ensure_ascii=False))
                for t in matches:
                    self.targets[t["id"]] = t
        return {"old": old, "new": new}

    def check_targets(self, targets: list[str]) -> None:
        if unknown := [t for t in targets if t not in self.targets]:
            raise ValueError(f"unknown targets: {', '.join(unknown)}")

    def view_of(self, target_id: str) -> str | None:
        return next((v for v, targets in self.views.items() if target_id in targets), None)

    def save_view(self, name: str, targets: list[str] | None = None) -> list[str]:
        """List a view in camera.json with the targets it shows, and return them.

        A target belongs to one view, so it leaves any other. None keeps the current list.
        """
        path = self.path / "camera.json"
        data = json.loads(path.read_text())
        views = data.setdefault("views", {})
        targets = list(dict.fromkeys(views.get(name, []) if targets is None else targets))
        self.check_targets(targets)
        for other in views:
            views[other] = [t for t in views[other] if t not in targets]
        views[name] = targets
        _write_atomic(path, json.dumps(data, indent=2, ensure_ascii=False))
        self.views = views
        return targets

    def save_targets(self, head_id: str, targets: dict[str, dict]) -> dict:
        """Save several positions in pois.json at once, creating targets that don't exist.

        targets: {id: {"pan", "tilt", "location"}}. An existing target keeps its other
        heads, but its location is updated.
        """
        if head_id not in self.heads:
            raise KeyError(f"unknown head: {head_id}")
        path = self.path / "pois.json"
        data = json.loads(path.read_text())
        by_id = {t["id"]: t for t in data}
        result = {}
        for i, new in targets.items():
            if i in self.targets and i not in by_id:
                raise ValueError(f"{i} is a room reference point, not a table target")
            position = {"pan": new["pan"], "tilt": new["tilt"]}
            for v in position.values():
                if type(v) is not int or not 0 <= v <= POSITION_MAX:
                    raise ValueError(f"{i}: position must be from 0 to {POSITION_MAX}: {v!r}")
            if i not in by_id:
                by_id[i] = {"id": i, "name": i.replace("_", " ").title(),
                            "location": {}, "fixtures": {}}
                data.append(by_id[i])
            result[i] = {"old": by_id[i]["fixtures"].get(head_id), "new": position}
            by_id[i]["location"] = new["location"]
            by_id[i]["fixtures"][head_id] = position
        _write_atomic(path, json.dumps(data, indent=POSITION_FILES["pois.json"],
                                       ensure_ascii=False))
        for i in targets:
            self.targets[i] = by_id[i]
        return result


def _write_atomic(path: Path, text: str) -> None:
    if path.read_text().endswith("\n"):
        text += "\n"
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(fd, "w") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.chmod(tmp, path.stat().st_mode & 0o777)
        os.replace(tmp, path)
    except BaseException:
        os.unlink(tmp)
        raise
