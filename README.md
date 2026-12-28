# dmx-mcp

DMX/ArtNet MCP Controller

An MCP server for calibrating the pan/tilt positions of moving heads in real time. An MCP client such as Claude moves one head, checks the beam through a camera, corrects it, and saves the position once you approve.

It does not run shows: there are no cues, effects or playback.

**Status:** working on the real rig. All three heads are calibrated on the table, with 0–0.2 cm error at the check points for the prism heads and up to 2.1 cm for the wide `head_el150`.

Setup (needs `uv` and `ffmpeg`):

1. Copy `.env.example` to `.env` and set your Art-Net node.
2. Run the tests with `uv run pytest`.
3. Open this folder in Claude Code and approve the `dmx` server from `.mcp.json`. For another client, run `uv run dmx-mcp` from this folder (stdio).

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
| `camera.json` | `delay_s`, how far the image may lag, and `views`: each camera view with the targets it shows |
| `markers.json` | ArUco markers: table size and marker centres; whiteboard, sofa and piano size |
| `assets/` | Floor plan, gobo images and printable markers |

The Art-Net node, the camera stream and the camera login are set in `.env`, which is not committed:

| Variable | Meaning |
|---|---|
| `ARTNET_HOST` | Node IP address (required) |
| `ARTNET_PORT` | UDP port, 6454 by default |
| `ARTNET_UNIVERSE` | Universe, 0 by default |
| `RTSP_URL` | Camera stream, needed for every image |
| `ONVIF_HOST` | Camera IP address, to turn the camera (optional) |
| `ONVIF_USER`, `ONVIF_PASSWORD` | Camera login |

Real environment variables take priority over `.env`.

The 8 corners also appear in `pois.json` under other ids (`ref_0_0_0` is `floor_back_left`). Saving a corner updates both files.

### Moving heads

| Head | Start address | Beam angle | Beam on |
|---|---|---|---|
| `head_prism_l` | 14 | 2.6° | `dim` above 0 |
| `head_prism_r` | 26 | 2.6° | `dim` above 0 |
| `head_el150` | 1 | 11.5° | `shutter` 255 and `dim` above 0 |

### Coordinates

Target locations are normalized from 0 to 1. Multiply by the room size (4.03 × 3.95 × 3.4 m) to get metres.

- `x`: left to right, seen from the audience
- `y`: back wall (stage) to front
- `z`: floor to ceiling

### Naming

Directions in target names and descriptions always follow the room, never the viewer or the object:

| Word | Side of the room | Coordinate |
|---|---|---|
| back | stage, piano | `y` = 0 |
| front | whiteboard | `y` = 1 |
| left | desks | `x` = 0 |
| right | sofa, door | `x` = 1 |

Name new targets `<object>_{back,front}_{left,right}`, for example `table_front_left`. Back or front comes first, then left or right. Some older targets don't follow this rule: `table_*`, `sofa_*` and `wall_art_*` with a single `left` or `right` run from back to front.

`piano`, `table`, `sofa` and `wall_art` each have nine boundary targets, 3 to 5 cm inside the edge so that a beam there is visible:

- `piano_*`, `table_*`, `sofa_*`: `{back,mid,front}_{left,center,right}`. On the sofa, `right` is the top of the backrest, `left` the room side, `back` and `front` the armrests; `sofa_mid_left` and `sofa_mid_center` are on the seat.
- `wall_art_*`: `{top,mid,bottom}_{left,center,right}`, where `left` is the back end and `right` the front end. The points are on the first, third and fifth panel, because the panels are staggered.

Their locations were measured with the camera on 2026-12-27 (about 10 cm error). All three heads are calibrated on them. `head_prism_r` hangs almost above the wall art, at its tilt limit (0): its light is a long streak down the wall, and it ends just below `wall_art_top_left`, `wall_art_mid_left` and `wall_art_top_center`. Calibrate again after moving the piano, table or sofa.

The three objects on the table each have three targets on a vertical line, `table_{clock,card,tree}_{base,mid,top}`: the hourglass (back), the card in the glass dome (middle) and the marble tree (front). `mid` is halfway up. Measure them again if an object moves.

`sofa_u1` (back seat) and `sofa_u2` (front seat) are people, not furniture: each is the chest of an average adult sitting there, about 81 cm above the floor. Aim at the chest, never the eyes. Their `location` is an estimate, and they have no saved pan/tilt until a head is calibrated on them.

### Head positions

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
| `config.py` | Read the Art-Net and camera settings from `.env` |
| `rig.py` | Load and validate rig files; write positions atomically |
| `artnet.py` | Hold the 512-channel buffer and send it continuously over UDP from a background task |
| `geometry.py` | Convert degrees to 16-bit values; estimate pan/tilt from room coordinates |
| `board.py` | Find the whiteboard and learn to aim at nine points on it |
| `vision.py` | Find ArUco markers; convert image pixels to tabletop centimetres |
| `camera.py` | Grab a frame with ffmpeg |
| `ptz.py` | Turn the camera over ONVIF; keep it in day mode |
| `table.py` | Learn a head's aim on the tabletop from measured spots |
| `session.py` | Track the lit head and positions; apply the safety rules |
| `server.py` | Define the MCP tools, resources and prompts |

Safety rules:

- **Only sender:** stop any show software first. The server assumes nothing else is sending to the node.
- **Explicit start:** nothing is sent until `start_session`.
- **Heads move at start:** DMX cannot report where a head is, so `start_session` sends every head, dark, to a known position (pan and tilt at 32768).
- **Blackout on exit:** `stop_session` and normal shutdown turn all beams off and leave the heads where they are. This includes the client quitting. After a crash, the node may hold the last frame.
- **Idle timeout:** the beam turns off after 5 minutes without a tool call.
- **Dark moves:** the beam is off while a head travels to a new position. Only `nudge` keeps it on.
- **One head at a time:** lighting a head turns the others off. The pars stay off.
- **Reserved channels:** channels named `r_*` (including reset and auto programs) always stay at 0. No tool can change them.
- **Limits:** pan and tilt are clamped to 0–65535, and the result says when that happened.

### Tools

| Tool | Arguments | Effect |
|---|---|---|
| `start_session` | `rig` | Load the rig and start sending, with all beams off |
| `stop_session` | – | Blackout and stop sending |
| `get_state` | – | Return the active head, its pan/tilt (raw and degrees), beam state, and whether the position is unsaved |
| `set_beam` | `head`, `on`, `dim_percent?`, `color?`, `gobo?` | Turn a head's beam on or off; defaults to 30%, open white, no gobo |
| `move_to_target` | `head`, `target_id` | Move to the saved position |
| `aim_at` | `head`, `x`, `y`, `z` | Move to a position estimated from normalized room coordinates |
| `set_position` | `head`, `pan`, `tilt` | Move to absolute 16-bit values |
| `nudge` | `head`, `pan_deg?`, `tilt_deg?` | Move relative to the current position, at most 10° per axis |
| `capture_frame` | `crop?` | Return a camera image that shows the current light (a few seconds) |
| `measure_beam` | `head` | Blink the beam to find its spot; return its pixel and, on the table, its position in cm (about 10 s) |
| `calibrate_table` | `head`, `dim_percent?` | Measure 8 to 16 spots on the table, learn to aim anywhere on it, and measure the beam size (about 2 minutes); saves nothing |
| `aim_at_table` | `head`, `x_cm`, `y_cm` | Move to a point on the table; needs `calibrate_table` first |
| `save_table_targets` | `head`, `points?` | Create or update table targets in `pois.json`; defaults to the four corner markers |
| `calibrate_board` | `head`, `dim_percent?` | Learn to aim at the whiteboard's corners, edge midpoints and centre, `board_{top,mid,bottom}_{left,center,right}`; saves nothing |
| `save_board_targets` | `head`, `targets?` | Create or update the measured board targets in `pois.json` |
| `look_at` | `view` | Turn the camera to a saved view, or to the view that shows a target id; return the image and the markers in it (about 10 s) |
| `nudge_camera` | `direction`, `seconds?` | Turn the camera a little (`left`, `right`, `up`, `down` as seen in the image) |
| `save_view` | `name`, `targets?`, `overwrite?` | Store the current view as a preset in the camera, and the targets it shows in `camera.json` |
| `save_position` | `head`, `target_id` | Save the current pan/tilt; return the old and new values |

Every move waits for the head to arrive, based on `travel_time_ms` in `fixtures.json`, then returns the new position. Positions are the values sent: DMX gives no feedback.

`aim_at` gives only a starting point. Against the saved positions, the estimate is typically off by 7–11° in pan and 4–5° in tilt, and by much more for ceiling targets.

`save_view` changes the camera's presets and `camera.json`. `save_position`, `save_table_targets` and `save_board_targets` write saved positions. Nothing else writes files, and your MCP client's permission prompt is the confirmation step. **Do not auto-allow them.** Commit `rigs/` before calibrating, so that you can get the old positions back.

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

## Copying positions to ai-light-show

Calibrate here, then copy `pois.json` to the show software:

```sh
uv run dmx-export-pois ../ai-light-show/rigs/darkblue-office/pois.json          # show the differences
uv run dmx-export-pois ../ai-light-show/rigs/darkblue-office/pois.json --write  # apply them
```

It adds and updates targets but never deletes any. A `checked` mark is dropped if that head's position changed. `--write` needs a destination without uncommitted changes, so that git can undo it. Positions changed in the show software are overwritten, so read the differences first.

Stop the render service before `--write` and start it again after: a running session holds the old positions and could save them back. Rendered shows that use changed positions will read as stale.

## Camera

capture a frame by
`ffmpeg -rtsp_transport tcp -i "$RTSP_URL" -frames:v 1 -update 1 -y ./office_cam.png`

The stream is 2688×1664 HEVC at 20 fps. `capture_frame` runs ffmpeg itself and shrinks the image, unless `crop` asks for one region at full detail.

After any change to the light, the capture tools wait `delay_s` (2 s) before taking a frame, so they never show the previous beam position. The camera's own clock is a few seconds slow, so don't use its timestamp to judge the delay.

### Turning the camera

A view is a preset stored in the camera, which holds up to 8. `table` is the home view: if a session turned the camera, stopping it brings the camera back there. To add a view, turn the camera with `nudge_camera`, then call `save_view` with the targets it shows. Turn off auto-tracking and any automation that moves the camera first.

Only the camera knows where a view points: it can't report its position. `camera.json` holds the view names, which must match the presets, and the targets each view shows. With 8 presets at most, make one view per area (`table`, `piano`, `sofa`), not per target.

What we measured on the office camera (`IPC-K2E-5H2W`):

- **Positions don't work:** it refuses exact positions and always reports 0.8 / 0.8, so the server uses only timed moves and presets.
- **Presets are not exact:** the picture comes back 3–9 px off, about 0.5–1.5 cm on the table. Always find the markers again after a move.
- **Day mode is reversed:** `IrCutFilter` `OFF` gives a color picture and `ON` gives night mode. Sessions lock it to `OFF`, so a dark room can't switch the picture, and restore the old setting at the end. After a crash, set it back to automatic in the camera's app.
- **No exposure control or optical zoom** was found over ONVIF.

The lights work without camera control. `get_state` shows whether it is ready.

### ArUco markers

Print `rigs/darkblue-office/assets/aruco_markers.pdf` at 100% on matte paper and keep the white borders. The markers use the `DICT_4X4_50` dictionary.

| ID | Size | Place | Target |
|---|---|---|---|
| 1 | 6 cm | Table, back right | `table_back_right` |
| 0 | 6 cm | Table, back left | `table_back_left` |
| 3 | 6 cm | Table, front right | `table_front_right` |
| 2 | 6 cm | Table, front left | `table_front_left` |
| 4 | 6 cm | Table, front, on the centre line | `table_front` |
| 5 | 6 cm | Table, centre | `table_center` |
| – | small white dot | Table, back, on the centre line | `table_back` |
| 10, 11, 12 | 10 cm | Sofa left, centre, right (not placed yet) | – |

Without its white border, a marker has no outline on the black table. The server then matches its white cells instead, inside `search_px` in `markers.json`, which only fits the `table` view. This can miss a marker in some frames, so printing with the border is better.

`marks_cm` in `markers.json` holds the measured positions of the marks on the centre line. `calibrate_table` keeps its measuring spots away from them, but does not save them by default: pass them to `save_table_targets` as `points`.

The printed labels use older wording: piano end is back, board end is front, desk side is left, sofa side is right.

`calibrate_table` finds a narrow beam by its bright centre, at 2% brightness because the table is shiny. It then solves where the head really is from those spots. The `head_el150` spot is wider than the table, so it is found by fitting its visible edge instead, which also gives the head's real position and beam angle.

With the four table markers visible, a beam spot's pixel position converts to centimetres on the tabletop (95 × 45 cm). Marker centres are estimated from the table size, to about 1 cm. If the table or a marker moves, capture a new frame first.

## Open points

- Table targets: `table_left` and `table_right` are 1.35 m apart in `pois.json`, but the table is 0.95 m long. Their `location` values need correcting.
- DMX addresses: `head_prism_l` is confirmed at 14, as in `dmx_patch.json`; the floor plan image (42) is outdated. The other two heads also respond at their patch addresses.
- Table height: 0.51 m is not confirmed. In the camera, the marker spacing suggests 0.40–0.43 m and the table legs about 0.6 m. Measure it with a tape. It does not affect the saved pan/tilt.
- Room size: 4.03 × 3.95 × 3.4 m, measured on 2026-12-27 from a tape on the floor, the sofa size and the camera (about 5 cm error in width, 10 cm in depth and height). `y` = 0 is the upper back wall, where the heads were taped from: the foot of that wall is about 21 cm further back, so subtract 0.21 m from distances taped on the floor. The two prism heads come out 2.86 m apart, close to the 2.8 m from table calibration.
- Target locations: apart from `piano_*`, `sofa_u1`, `sofa_u2`, the boundary targets and the table marks, the normalized locations in `pois.json` were set for a 5 × 5 × 3 m room and are only rough. This affects `aim_at`, not the saved pan/tilt.
- Speed channel: is 0 the fastest movement on both head models?
- Tilt limit: 10 saved positions have tilt exactly 0, so those targets may be out of the head's reach.
