"""Grab single frames from the rig's RTSP camera."""

import subprocess

import cv2
import numpy as np


def capture(rtsp_url: str, timeout: float = 30) -> np.ndarray:
    """Return one frame (BGR). Only keyframes are decoded, so it is never a broken one.

    The frame can be several seconds old: see delay_s in camera.json.
    """
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-rtsp_transport", "tcp", "-skip_frame", "nokey",
           "-i", rtsp_url, "-frames:v", "1", "-f", "image2pipe", "-c:v", "bmp", "-"]
    try:
        # stdin must not be inherited: it carries the MCP protocol.
        out = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        raise RuntimeError(f"camera gave no frame within {timeout:.0f} s") from None
    except FileNotFoundError:
        raise RuntimeError("ffmpeg is not installed") from None
    image = cv2.imdecode(np.frombuffer(out.stdout, np.uint8), cv2.IMREAD_COLOR) if out.stdout else None
    if image is None:
        raise RuntimeError(f"camera capture failed: {out.stderr.decode(errors='replace')[-300:]}")
    return image
