"""Runs the real server over stdio, sending Art-Net to a local listener."""

import asyncio
import json
import os
import signal
import socket
import sys

import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

HEAD, DIM = "head_prism_l", 18 + 19 - 1  # offset of the dimmer in a packet


@pytest.fixture
def rx():
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.bind(("127.0.0.1", 0))
        yield sock


def params(rx):
    env = os.environ | {"ARTNET_HOST": "127.0.0.1", "ARTNET_PORT": str(rx.getsockname()[1]),
                        "ARTNET_UNIVERSE": "0",
                        "ONVIF_HOST": "", "RTSP_URL": ""}  # never touch the real camera
    return StdioServerParameters(command=sys.executable, args=["-m", "dmx_mcp.server"], env=env)


def packets(rx):
    rx.settimeout(0.3)
    out = []
    while True:
        try:
            out.append(rx.recv(1024))
        except TimeoutError:
            return out


def test_over_stdio(rx):
    async def run():
        async with stdio_client(params(rx)) as (r, w), ClientSession(r, w) as c:
            await c.initialize()
            names = {t.name for t in (await c.list_tools()).tools}
            assert names == {"start_session", "stop_session", "get_state", "set_beam",
                             "move_to_target", "aim_at", "set_position", "nudge",
                             "capture_frame", "measure_beam", "save_position",
                             "calibrate_table", "aim_at_table", "save_table_targets",
                             "look_at", "nudge_camera", "save_view", "calibrate_board",
                         "save_board_targets"}
            assert len((await c.list_prompts()).prompts) == 2
            text = (await c.read_resource("rig://darkblue-office/targets")).contents[0].text
            assert any(t["id"] == "mic" for t in json.loads(text))
            early = await c.call_tool("get_state", {})
            assert early.is_error and "start_session" in early.content[0].text
            bad = await c.call_tool("start_session", {"rig": "../x"})
            assert bad.is_error and "unknown rig" in bad.content[0].text
            assert packets(rx) == []  # nothing is sent before a session
            assert not (await c.call_tool("start_session", {"rig": "darkblue-office"})).is_error
            assert not (await c.call_tool("set_beam", {"head": HEAD, "on": True})).is_error
            await asyncio.sleep(0.2)
    asyncio.run(run())  # leaving closes stdin, like a client that quits
    sent = packets(rx)
    assert any(p[DIM] for p in sent) and sent[-1][DIM] == 0


def test_sigterm_turns_beam_off(rx, tmp_path):
    async def run():
        p = params(rx)
        pid = tmp_path / "pid"
        p.args = ["-c", f"import os;open({str(pid)!r},'w').write(str(os.getpid()));"
                        "from dmx_mcp.server import main;main()"]
        async with stdio_client(p) as (r, w), ClientSession(r, w) as c:
            await c.initialize()
            await c.call_tool("start_session", {"rig": "darkblue-office"})
            await c.call_tool("set_beam", {"head": HEAD, "on": True})
            await asyncio.sleep(0.2)
            os.kill(int(pid.read_text()), signal.SIGTERM)
            await asyncio.sleep(0.7)
            sent = packets(rx)
            assert any(q[DIM] for q in sent) and sent[-1][DIM] == 0
    asyncio.run(run())
