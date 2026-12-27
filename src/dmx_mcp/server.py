"""MCP server: tools, resources and prompts for calibrating moving heads."""

import functools
import json
import logging
import os
import signal
import subprocess
import threading
from contextlib import asynccontextmanager
from pathlib import Path

import cv2
from mcp.server.mcpserver import Image, MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp_types import ToolAnnotations

from .artnet import ArtNetSender
from .config import ArtNetConfig, OnvifConfig, load_rtsp_url
from .ptz import PtzCamera
from .rig import Rig
from .session import Session

RIGS = Path(__file__).parents[2] / "rigs"
PREVIEW_WIDTH = 1344

INSTRUCTIONS = """\
Calibrates the pan/tilt of real moving heads, live, in a room where people may be present.
Loop: start_session, set_beam, move_to_target, then measure_beam or capture_frame, nudge, repeat.
Before turning a beam on, ask the user whether people are clear of the beam's path.
Call save_position only after the user has said that this exact position is right.
Images take a few seconds: the tools wait until the camera shows the current light.
The effect of a nudge on the image differs per head and target: make a small one and measure.
Directions follow the room: back = stage/piano (y 0), front = whiteboard (y 1), left = desks (x 0),
right = sofa/door (x 1). Name new targets like table_front_left.
look_at turns the camera to a saved view: before measuring a target, look at the view that shows it.
Pixel positions from before a camera move no longer apply.
Call stop_session when done."""

_session: Session | None = None
_session_lock = threading.Lock()


def _stop() -> None:
    global _session
    current, _session = _session, None
    if current:
        current.stop()


@asynccontextmanager
async def _lifespan(_server):
    try:
        yield
    finally:
        _stop()


mcp = MCPServer("dmx", instructions=INSTRUCTIONS, lifespan=_lifespan)


def _tool(read_only: bool = False, destructive: bool = False):
    """Register a tool whose expected errors are shown to the client."""
    def register(fn):
        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            try:
                return fn(*args, **kwargs)
            except (ValueError, KeyError, RuntimeError, OSError) as e:
                raise ToolError(str(e)) from e
        mcp.tool(annotations=ToolAnnotations(
            read_only_hint=read_only, destructive_hint=destructive))(wrapper)
        return fn
    return register


def _current() -> Session:
    if _session is None:
        raise RuntimeError("no session; call start_session first")
    return _session


def _rig_path(name: str) -> Path:
    names = sorted(p.name for p in RIGS.iterdir() if p.is_dir())
    if name not in names:
        raise ValueError(f"unknown rig {name!r}; rigs: {', '.join(names)}")
    return RIGS / name


def _answers_ping(host: str) -> bool | None:
    try:
        return subprocess.run(["ping", "-c1", "-W1", host], stdin=subprocess.DEVNULL,
                              capture_output=True, timeout=5).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return None


def _jpeg(image, width: int | None = None) -> Image:
    if width and image.shape[1] > width:
        image = cv2.resize(image, (width, round(image.shape[0] * width / image.shape[1])),
                           interpolation=cv2.INTER_AREA)
    return Image(data=cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes(),
                 format="jpeg")


@_tool()
def start_session(rig: str) -> dict:
    """Start sending to the lights. All beams are off, but every head MOVES to mid-range.

    Show software must be stopped first. Returns the heads and the available targets,
    and the camera views with the targets that each one shows.
    """
    global _session
    with _session_lock:
        if _session:
            raise RuntimeError("a session is already running; call stop_session first")
        config = ArtNetConfig.load()
        loaded = Rig(_rig_path(rig))
        reachable = _answers_ping(config.host)
        onvif = OnvifConfig.load()
        _session = current = Session(
            loaded, ArtNetSender(config.host, config.port, config.universe),
            ptz=PtzCamera(onvif) if onvif else None, rtsp_url=load_rtsp_url())
    state = current.start()
    result = {"node": config.host, "node_answers_ping": reachable, **state,
              "targets": list(loaded.targets), "views": loaded.views}
    if not reachable:
        result["warning"] = ("The Art-Net node does not answer ping. DMX gives no feedback, so "
                             "check that the lights really respond.")
    return result


@_tool()
def stop_session() -> str:
    """Turn every beam off and stop sending. The heads stay where they are.

    If the camera was turned, it goes back to the `table` view.
    """
    _current()
    _stop()
    return "All beams off, sending stopped."


@_tool(read_only=True)
def get_state() -> dict:
    """Active head, beam, and pan/tilt of every head. These are sent values, not feedback."""
    return _current().state()


@_tool()
def set_beam(head: str, on: bool, dim_percent: float = 30,
             color: str | None = None, gobo: str | None = None) -> dict:
    """Turn a head's beam on or off. Turning one on turns the others off.

    color and gobo are labels such as "Red" or "Gobo 1"; the default is open white.
    """
    return _current().set_beam(head, on, dim_percent, color, gobo)


@_tool()
def move_to_target(head: str, target_id: str) -> dict:
    """Move a head to the saved position of a target. The beam is off on the way."""
    return _current().move_to_target(head, target_id)


@_tool()
def aim_at(head: str, x: float, y: float, z: float) -> dict:
    """Move a head to an ESTIMATED position for room coordinates from 0 to 1.

    x: left to right, y: back wall (stage) to front, z: floor to ceiling.
    Typically off by several degrees, and by far more near the ceiling.
    """
    return _current().aim_at(head, x, y, z)


@_tool()
def set_position(head: str, pan: int, tilt: int) -> dict:
    """Move a head to absolute 16-bit pan/tilt values (0-65535). The beam is off on the way."""
    return _current().move(head, pan, tilt)


@_tool()
def nudge(head: str, pan_deg: float = 0, tilt_deg: float = 0) -> dict:
    """Move a head relative to where it is, at most 10 degrees per axis. The beam stays on."""
    return _current().nudge(head, pan_deg, tilt_deg)


@mcp.tool(annotations=ToolAnnotations(read_only_hint=True), structured_output=False)
def capture_frame(crop: list[int] | None = None) -> list:
    """Return a camera image that shows the current light. Takes a few seconds.

    crop is [x, y, width, height] in full-resolution pixels, for more detail.
    """
    try:
        image = _current().capture()
        height, width = image.shape[:2]
        if crop is None:
            return [f"Full frame, {width}x{height}, shown at {PREVIEW_WIDTH} px wide: multiply "
                    f"pixel positions by {width / PREVIEW_WIDTH:g} for full resolution.",
                    _jpeg(image, PREVIEW_WIDTH)]
        if len(crop) != 4:
            raise ValueError("crop must be [x, y, width, height]")
        x, y, w, h = crop
        if not (0 <= x < width and 0 <= y < height and w > 0 and h > 0):
            raise ValueError(f"crop is outside the {width}x{height} frame")
        part = image[y:y + h, x:x + w]
        return [f"Crop at x={x}, y={y}, {part.shape[1]}x{part.shape[0]}.", _jpeg(part)]
    except (ValueError, RuntimeError) as e:
        raise ToolError(str(e)) from e


def _view(move) -> list:
    try:
        result, image = move()
        return [json.dumps(result), _jpeg(image, PREVIEW_WIDTH)]
    except (ValueError, RuntimeError) as e:
        raise ToolError(str(e)) from e


@mcp.tool(structured_output=False)
def look_at(view: str) -> list:
    """Turn the camera to a saved view, such as `table`. Takes about 10 seconds.

    view can also be a target id, such as `table_center`: the camera turns to the view that shows it.

    Returns the image and the full-resolution pixel of each marker in it. The camera returns to
    within about 10 pixels, not exactly, so use only pixel positions found after the move.
    """
    return _view(lambda: _current().look_at(view))


@mcp.tool(structured_output=False)
def nudge_camera(direction: str, seconds: float = 0.3) -> list:
    """Turn the camera a little, to set up a new view. Returns the new image.

    direction is left, right, up or down, as seen in the image. seconds is from 0.1 to 1; half a
    second sideways moves the image by roughly 330 of its 2688 pixels.
    """
    return _view(lambda: _current().nudge_camera(direction, seconds))


@_tool(destructive=True)
def save_view(name: str, targets: list[str] | None = None, overwrite: bool = False) -> dict:
    """Store where the camera points now as a named view, in the camera itself (8 at most).

    targets are the ids of the targets that this view shows, saved in camera.json. A target belongs
    to one view, so it leaves any other. Without targets, an existing view keeps its list.
    Use overwrite only after the user has agreed to replace that view.
    """
    return _current().save_view(name, overwrite, targets)


@mcp.tool(structured_output=False)
def measure_beam(head: str) -> list:
    """Find the lit head's spot by blinking the beam. Takes about 10 seconds.

    Returns its full-resolution pixel and, on the table, its position in cm: x from
    marker 1 (back right) to the front, y from it to the left. The image shows the spot found,
    circled: check it, because moving people or reflections can be mistaken for the beam.
    """
    try:
        result, image = _current().measure_beam(head)
        if not result["found"]:
            return [json.dumps(result), _jpeg(image, PREVIEW_WIDTH)]
        x, y, w, h = result["box"]
        cv2.circle(image, tuple(result["pixel"]), max(w, h) // 2 + 15, (0, 255, 0), 3)
        pad = 200
        return [json.dumps(result),
                _jpeg(image[max(0, y - pad):y + h + pad, max(0, x - pad):x + w + pad],
                      PREVIEW_WIDTH)]
    except (ValueError, RuntimeError) as e:
        raise ToolError(str(e)) from e


@_tool()
def calibrate_table(head: str, dim_percent: float | None = None) -> dict:
    """Learn to aim a head anywhere on the tabletop. Takes about 2 minutes; saves nothing.

    Turns on the beam, moves it to 8 to 16 places on the table, measures each with the camera and
    turns it off. Returns the aiming error at two check points, the measured beam size, and proposed pan/tilt values for
    the table corners. All four table markers must be visible. Ask whether people are clear first.
    """
    return _current().calibrate_table(head, dim_percent)


@_tool()
def aim_at_table(head: str, x_cm: float, y_cm: float) -> dict:
    """Move a head to a point on the table. Needs calibrate_table first.

    x_cm runs from marker 1 (back right) to the front, y_cm from it to the left.
    """
    return _current().aim_at_table(head, x_cm, y_cm)


@_tool(destructive=True)
def save_table_targets(head: str, points: dict[str, list[float]] | None = None) -> dict:
    """Create or overwrite table targets in pois.json for one head. Needs calibrate_table first.

    points maps target ids to [x_cm, y_cm]; the default is the four corner markers. Only call this
    after the user has seen the calibration error and agreed.
    """
    return _current().save_table_targets(head, points)


@_tool()
def calibrate_board(head: str, dim_percent: float | None = None) -> dict:
    """Learn to aim a head at nine points of the whiteboard. Takes 1 to 3 minutes; saves nothing.

    The targets board_{top,mid,bottom}_{left,center,right} are the corners, edge midpoints and
    centre of the white surface. Turns the camera to the `board` view, lights the head, measures
    and corrects its spot on each target (error_cm) and turns it off. Keep the default dim_percent:
    a brighter narrow beam overexposes the board. Ask whether people are clear first.
    """
    return _current().calibrate_board(head, dim_percent)


@_tool(destructive=True)
def save_board_targets(head: str, targets: list[str] | None = None) -> dict:
    """Create or overwrite board targets in pois.json for one head. Needs calibrate_board first.

    The default is every target that was measured. Only call this after the user has seen the
    errors and agreed.
    """
    return _current().save_board_targets(head, targets)


@_tool(destructive=True)
def save_position(head: str, target_id: str) -> dict:
    """Overwrite a target's saved position with the head's current pan/tilt.

    Only call this after the user has confirmed that the beam is on target.
    """
    return _current().save(head, target_id)


@mcp.resource("rig://{rig}/fixtures", mime_type="application/json")
def fixtures(rig: str) -> str:
    """Fixture models: channels, ranges, colors and gobos."""
    return (_rig_path(rig) / "fixtures.json").read_text()


@mcp.resource("rig://{rig}/patch", mime_type="application/json")
def patch(rig: str) -> str:
    """Installed fixtures: DMX addresses and mounting positions."""
    return (_rig_path(rig) / "dmx_patch.json").read_text()


@mcp.resource("rig://{rig}/targets", mime_type="application/json")
def targets(rig: str) -> str:
    """All targets, with the saved pan/tilt per head."""
    return json.dumps(list(Rig(_rig_path(rig)).targets.values()), indent=1)


@mcp.resource("rig://{rig}/floorplan", mime_type="image/png")
def floorplan(rig: str) -> bytes:
    """Floor plan. Its DMX addresses are outdated: use the patch instead."""
    return (_rig_path(rig) / "assets" / "floorplan.png").read_bytes()


STEPS = """\
1. Call move_to_target, then set_beam for {head}. Before the first beam, ask me whether \
everyone is clear.
2. Find the spot with measure_beam, or judge it with capture_frame.
3. Correct with nudge and measure again, until the centre of the spot is on the target. Start \
with a small nudge on each axis to learn how the spot moves.
4. Show me the image and the old and new pan/tilt, and ask me to confirm.
5. Call save_position only after I say yes."""


@mcp.prompt()
def calibrate_target(head: str, target_id: str) -> str:
    """Calibrate one head on one target."""
    return f"Calibrate {head} on target {target_id}.\n\n" + STEPS.format(head=head)


@mcp.prompt()
def calibrate_head(head: str) -> str:
    """Calibrate one head on every target."""
    return (f"Calibrate {head} on every target, one at a time. Skip `inblue`, which is excluded "
            "by house rules, unless I ask for it. The `ref_*` targets are the same points as the "
            "floor and ceiling corners, so do each corner once. For each target:\n\n"
            + STEPS.format(head=head))


def _on_signal(*_) -> None:
    # A separate thread: the interrupted code may hold a lock that stopping needs.
    def quit_dark():
        _stop()
        os._exit(0)
    threading.Thread(target=quit_dark).start()


def main() -> None:
    logging.basicConfig(level=logging.INFO)  # stderr: stdout carries the protocol
    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)
    try:
        mcp.run()
    finally:
        _stop()


if __name__ == "__main__":
    main()
