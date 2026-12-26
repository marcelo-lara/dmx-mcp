"""Art-Net settings from the environment or a .env file."""

import os
from dataclasses import dataclass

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
