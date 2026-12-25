"""Bounded pacing for the server's response direction on the private SSH stream."""

import time
from desktop_link import Channel, PULSE

# Per-connection network comparison modes. Units are microseconds for both
# intervals and milliseconds for the short window following a server write.
PERIODS = {
    **{x: (x, 0, 0) for x in (100, 125, 200, 250, 500, 750, 1000, 1500, 2000)},
    3004: (1000, 125, 4),
    3008: (1000, 125, 8),
    3016: (1000, 125, 16),
    4008: (4000, 125, 8),
    4016: (4000, 125, 16),
    5008: (0, 125, 8),
    5016: (0, 125, 16),
    6004: (1000, 75, 4),
    6008: (1000, 75, 8),
    6016: (1000, 75, 16),
    7008: (500, 75, 8),
}
# Measured on the Mac Wi-Fi path. Stay at 1 ms outside the 8 ms
# post-write window. The base class disables pulses on an idle link.
DEFAULT = 6008


class ProChannel(Channel):
    """Never parse, batch or repeat a Live action. Pulses are transport-only."""

    def __init__(self, incoming, outgoing, path):
        super().__init__(incoming, outgoing, path)
        self.configure(*PERIODS[DEFAULT])

    def configure(self, normal_us, fast_us, window_ms):
        self.normal = normal_us / 1e6 or None
        self.fast = fast_us / 1e6
        self.duration = window_ms / 1000
        self.fast_until = self.pulse_at = 0.0

    def pulse_interval(self):
        if self.duration and time.monotonic() < self.fast_until:
            return self.fast
        return self.normal

    def drop(self, notify=False):
        self.fast_until = 0.0
        self.active_until = 0.0
        super().drop(notify)

    def wait(self, extra=()):
        current = self.client
        ready = super().wait(extra)
        # Downstream writes start the short window. A close or session swap
        # must not activate it. The parent's activity deadline still applies.
        if (
            self.duration
            and current is not None
            and current in ready
            and self.client is current
        ):
            now = time.monotonic()
            self.fast_until = now + self.duration
            self.pulse_at = min(self.pulse_at, now + self.fast)
        return ready

    def dispatch(self, kind, data):
        if kind == PULSE and len(data) == 5 and data[:4] == b"pace":
            if data[4] not in (0, 1, 2, 4, 8, 16):
                raise ValueError("unsupported interval")
            self.configure(data[4] * 1000, 0, 0)
            return
        if kind == PULSE and len(data) == 6 and data[:4] == b"usec":
            mode = int.from_bytes(data[4:], "big")
            if mode not in PERIODS:
                raise ValueError("unsupported pulse time")
            self.configure(*PERIODS[mode])
            return
        super().dispatch(kind, data)
