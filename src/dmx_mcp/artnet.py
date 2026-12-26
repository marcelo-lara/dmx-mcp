"""Continuous Art-Net DMX output."""

import logging
import socket
import struct
import threading

log = logging.getLogger(__name__)


def artdmx_packet(universe: int, sequence: int, data: bytes) -> bytes:
    if not 0 <= universe <= 0x7FFF:
        raise ValueError(f"universe out of range: {universe}")
    return (b"Art-Net\0" + struct.pack("<H", 0x5000) + struct.pack(">H", 14)
            + bytes([sequence, 0, universe & 0xFF, universe >> 8])
            + struct.pack(">H", len(data)) + data)


class ArtNetSender:
    """Sends a 512-channel buffer at a fixed rate from a background thread."""

    def __init__(self, host: str, port: int = 6454, universe: int = 0, fps: float = 30):
        self.address, self.universe, self.interval = (host, port), universe, 1 / fps
        self._data = bytearray(512)
        self._sequence = 0
        self.error: str | None = None  # last send failure, if it still fails
        self._lock = threading.Lock()
        self._closed = False  # after stop(), the final values must not change
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def update(self, channels: dict[int, int]) -> None:
        """Set channels (addresses 1-512). All of them go out in the same frame."""
        for addr, value in channels.items():
            if not 1 <= addr <= 512 or not 0 <= value <= 255:
                raise ValueError(f"invalid DMX value: channel {addr} = {value}")
        with self._lock:
            if self._closed:
                return
            for addr, value in channels.items():
                self._data[addr - 1] = value

    def start(self) -> None:
        if self.running:
            return
        self._closed = False
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="artnet", daemon=True)
        self._thread.start()

    def stop(self, final: dict[int, int] | None = None) -> None:
        """Apply final values, repeat them a few times (UDP may drop some), then stop."""
        if final:
            self.update(final)
        with self._lock:
            self._closed = True
        if self._thread:
            self._stop.set()
            self._thread.join()
            self._thread = None

    def _run(self) -> None:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            while not self._stop.is_set():
                self._send(sock)
                self._stop.wait(self.interval)
            pause = threading.Event()
            for _ in range(5):
                self._send(sock)
                pause.wait(self.interval)

    def _send(self, sock: socket.socket) -> None:
        self._sequence = self._sequence % 255 + 1  # 0 would disable ordering
        with self._lock:
            data = bytes(self._data)
        try:
            sock.sendto(artdmx_packet(self.universe, self._sequence, data), self.address)
            self.error = None
        except OSError as e:  # e.g. network down: keep trying
            if self.error is None:
                log.warning("Art-Net send failed: %s", e)
            self.error = str(e)
