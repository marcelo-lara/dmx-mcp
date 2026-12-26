# dmx-mcp

DMX/ArtNet MCP Controller

An MCP server for calibrating the pan/tilt positions of moving heads in real time. An MCP client such as Claude moves one head, checks the beam through a camera, corrects it, and saves the position once you approve.

It does not run shows: there are no cues, effects or playback.

**Status:** the core modules work and are tested. The MCP server itself (`server.py`: tools, resources, prompts) and camera capture are not implemented yet.

Setup: copy `.env.example` to `.env`, set your Art-Net node, then run `uv run pytest`.

The calibration loop:

1. Light one head and send it to a target's saved position.
2. Capture a camera frame and compare the beam with the target.
3. Nudge pan/tilt and capture again, until the beam is on target.
4. You confirm, and the new position is saved.

## Rigs and Fixtures

Each rig is a folder in `rigs/`. The first one is `rigs/darkblue-office/`.

| File | Contents |
|---|---|
| `room.json` | Room size in metres |
| `fixtures.json` | Fixture models: channels, ranges, color and gobo values |
| `dmx_patch.json` | Installed fixtures: model, DMX start address, mounting position |
| `pois.json` | Targets (points of interest), with saved pan/tilt per head |
| `ref_coordinates.json` | The 8 room corners, with saved pan/tilt per head |
| `camera.json` | Camera stream: `rtsp_url` |
| `markers.json` | ArUco markers: table size and marker centres |
| `assets/` | Floor plan, gobo images and printable markers |

The Art-Net node is set in `.env`, which is not committed:

| Variable | Meaning |
|---|---|
| `ARTNET_HOST` | Node IP address (required) |
| `ARTNET_PORT` | UDP port, 6454 by default |
| `ARTNET_UNIVERSE` | Universe, 0 by default |

Real environment variables take priority over `.env`.

The 8 corners also appear in `pois.json` under other ids (`ref_0_0_0` is `floor_back_left`). Saving a corner updates both files.

### Moving heads

| Head | Start address | Beam angle | Beam on |
|---|---|---|---|
| `head_prism_l` | 14 | 1.72° | `dim` above 0 |
| `head_prism_r` | 26 | 1.72° | `dim` above 0 |
| `head_el150` | 1 | 13° | `shutter` 255 and `dim` above 0 |

### Coordinates

Target locations are normalized from 0 to 1. Multiply by the room size (5 × 5 × 3 m) to get metres.

- `x`: left to right, seen from the audience
- `y`: back wall (stage) to front
- `z`: floor to ceiling

Head positions come from `mount.position_m` in `dmx_patch.json`, already in metres. The heads' normalized `location` values disagree with it and are not used.

### Pan and tilt

Each axis is a 16-bit value from 0 to 65535, sent as two channels (`msb`, `lsb`).

| Axis | Range | One step | One degree |
|---|---|---|---|
| Pan | 540° | 0.008° | about 121 steps |
| Tilt | 180° | 0.003° | about 364 steps |

## MCP Server

Python, managed with `uv`, using the official MCP Python SDK over stdio.

| Module | Job |
|---|---|
| `config.py` | Read the Art-Net settings from `.env` |
| `rig.py` | Load and validate rig files; write positions atomically |
| `artnet.py` | Hold the 512-channel buffer and send it continuously over UDP from a background task |
| `geometry.py` | Convert degrees to 16-bit values; estimate pan/tilt from room coordinates |
| `vision.py` | Find ArUco markers; convert image pixels to tabletop centimetres |
| `server.py` | Define the MCP tools, resources and prompts |

Safety rules:

- **Only sender:** stop any show software first. The server assumes nothing else is sending to the node.
- **Explicit start:** nothing is sent until `start_session`.
- **Heads move at start:** DMX cannot report where a head is, so `start_session` sends every head, dark, to a known position (pan and tilt at 32768).
- **Blackout on exit:** `stop_session` and normal shutdown turn all beams off and leave the heads where they are. After a crash, the node may hold the last frame.
- **Idle timeout:** the beam turns off after 5 minutes without a tool call.
- **One head at a time:** lighting a head turns the others off. The pars stay off.
- **Reserved channels:** channels named `r_*` (including reset and auto programs) always stay at 0. No tool can change them.
- **Limits:** pan and tilt are clamped to 0–65535, and the result says when that happened.

### Tools

| Tool | Arguments | Effect |
|---|---|---|
| `start_session` | `rig` | Load the rig and start sending, with all beams off |
| `stop_session` | – | Blackout and stop sending |
| `get_state` | – | Return the active head, its pan/tilt (raw and degrees), beam state, and whether the position is unsaved |
| `set_beam` | `head`, `on`, `dim?`, `color?`, `gobo?` | Turn a head's beam on or off; defaults to open white, no gobo |
| `move_to_target` | `head`, `target_id` | Move to the saved position |
| `aim_at` | `head`, `x`, `y`, `z` | Move to a position estimated from normalized room coordinates |
| `set_position` | `head`, `pan`, `tilt` | Move to absolute 16-bit values |
| `nudge` | `head`, `pan_deg?`, `tilt_deg?` | Move relative to the current position, at most 10° per axis |
| `capture_frame` | `crop?` | Wait for the head to settle and return a camera image |
| `save_position` | `head`, `target_id` | Save the current pan/tilt; return the old and new values |

Every move returns the new position and the expected travel time, based on `travel_time_ms` in `fixtures.json`.

`aim_at` gives only a starting point. Against the saved positions, the estimate is typically off by 7–9° in pan and 4–5° in tilt, and by much more for ceiling targets.

`save_position` is the only tool that writes files, and your MCP client's permission prompt is the confirmation step. **Do not auto-allow it.** Commit `rigs/` before calibrating, so that you can get the old positions back.

### Resources

| URI | Contents |
|---|---|
| `rig://{rig}/fixtures` | Fixture models |
| `rig://{rig}/patch` | Installed fixtures and addresses |
| `rig://{rig}/targets` | All targets, with saved positions |
| `rig://{rig}/floorplan` | Floor plan image |

### Prompts

| Prompt | Arguments | Purpose |
|---|---|---|
| `calibrate_target` | `head`, `target_id` | Run the calibration loop for one target |
| `calibrate_head` | `head` | Go through every target for one head |

`calibrate_head` skips `inblue`, which the floor plan marks as excluded by house rules, unless you ask for it.

## Camera

capture a frame by
`ffmpeg -rtsp_transport tcp -i "rtsp://homeassistant.local:8554/camera.office_cam" -frames:v 1 -update 1 -y ./office_cam.png`

The stream is 2688×1664 HEVC at 20 fps. `capture_frame` runs ffmpeg itself and shrinks the image, unless `crop` asks for one region at full detail.

### ArUco markers

Print `rigs/darkblue-office/assets/aruco_markers.pdf` at 100% on matte paper and keep the white borders. The markers use the `DICT_4X4_50` dictionary.

| ID | Size | Place |
|---|---|---|
| 0 | 6 cm | Table, piano end, sofa side |
| 1 | 6 cm | Table, piano end, desk side |
| 2 | 6 cm | Table, whiteboard end, sofa side |
| 3 | 6 cm | Table, whiteboard end, desk side |
| 10, 11, 12 | 10 cm | Sofa left, centre, right (not placed yet) |

With the four table markers visible, a beam spot's pixel position converts to centimetres on the tabletop (95 × 45 cm). Marker centres are estimated from the table size, to about 1 cm. If the table or a marker moves, capture a new frame first.

## Open points

- Table targets: `table_left` and `table_right` are 1.35 m apart in `pois.json`, but the table is 0.95 m long. Their `location` values need correcting.
- DMX addresses: the floor plan image disagrees with `dmx_patch.json` (`head_prism_l` is 42 in one and 14 in the other). This design uses `dmx_patch.json`; check it on the hardware first.
- Camera delay: `capture_frame` must also wait for the stream to catch up with the head.
- Speed channel: is 0 the fastest movement on both head models?
- Tilt limit: 10 saved positions have tilt exactly 0, so those targets may be out of the head's reach.
