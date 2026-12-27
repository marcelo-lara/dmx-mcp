"""Art-Net and camera settings from the environment or a .env file."""

import os
from dataclasses import dataclass, field

from dotenv import find_dotenv, load_dotenv


@dataclass(frozen=True)
class ArtNetConfig:
    host: str
    port: int
    universe: int

    @classmethod
    def load(cls, env_file: str | None = None) -> "ArtNetConfig":
        """Real environment variables win over the .env file."""
        load_dotenv(env_file or find_dotenv())
        host = os.environ.get("ARTNET_HOST")
        if not host:
            raise ValueError("ARTNET_HOST is not set; copy .env.example to .env")
        return cls(host, int(os.environ.get("ARTNET_PORT", 6454)),
                   int(os.environ.get("ARTNET_UNIVERSE", 0)))


@dataclass(frozen=True)
class OnvifConfig:
    host: str
    user: str
    password: str = field(repr=False)

    @classmethod
    def load(cls, env_file: str | None = None) -> "OnvifConfig | None":
        """None if ONVIF_HOST is not set: turning the camera is optional."""
        load_dotenv(env_file or find_dotenv())
        host = os.environ.get("ONVIF_HOST")
        return cls(host, os.environ.get("ONVIF_USER", ""),
                   os.environ.get("ONVIF_PASSWORD", "")) if host else None


def load_rtsp_url(env_file: str | None = None) -> str | None:
    """The camera stream, or None if RTSP_URL is not set: the lights work without it."""
    load_dotenv(env_file or find_dotenv())
    return os.environ.get("RTSP_URL") or None
