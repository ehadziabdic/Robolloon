"""Serial gimbal for the physical stage.

This is the host-side adapter. The same GimbalController, tracker and safety
gate used in CoppeliaSim drive this device unchanged. The Arduino firmware
only needs to understand the line protocol in ``serial_protocol``: move to
yaw/pitch, set laser and buzzer pins, reply to heartbeat and state requests,
and turn the laser off by itself if no valid line arrives within the watchdog
window.

No port is opened at import time. Pass ``port=None`` and the device stays in
dry-run mode, which is useful for checking commands before hardware exists.
"""

from __future__ import annotations

import time

import numpy as np

from robolloon import serial_protocol


class SerialGimbal:
    def __init__(self, port: str | None = None, cfg=None, baud: int = serial_protocol.BAUD,
                 yaw_zero_deg: float = 0.0, pitch_zero_deg: float = 0.0,
                 yaw_invert: bool = False, pitch_invert: bool = False):
        self.port_name = port
        self.baud = int(baud)
        self.yaw_zero = float(yaw_zero_deg)
        self.pitch_zero = float(pitch_zero_deg)
        self.yaw_invert = bool(yaw_invert)
        self.pitch_invert = bool(pitch_invert)
        self._serial = None
        if port:
            import serial  # pyserial, optional until hardware exists

            self._serial = serial.Serial(port, self.baud, timeout=0.05)
        self.q = np.zeros(2, dtype=float)
        self.laser_on = False
        self.buzzer_on = False
        self.led_on = False
        self.switch = True
        self.last_reply = time.monotonic()
        self.watchdog_timeout = float(cfg.safety.watchdog_ms) / 1000.0 if cfg is not None else 0.5

    def _write(self, text: str) -> None:
        if self._serial is None:
            return
        self._serial.write(text.encode("ascii"))

    def _poll(self) -> None:
        if self._serial is None:
            return
        try:
            line = self._serial.readline().decode("ascii", errors="ignore")
        except Exception:
            return
        if not line:
            return
        msg = serial_protocol.parse_line(line)
        if msg["kind"] == "heartbeat_reply":
            self.last_reply = time.monotonic()
        elif msg["kind"] == "state":
            self.q = np.array([
                np.deg2rad(msg["yaw"] * (-1 if self.yaw_invert else 1) + self.yaw_zero),
                np.deg2rad(msg["pitch"] * (-1 if self.pitch_invert else 1) + self.pitch_zero),
            ], dtype=float)
            self.last_reply = time.monotonic()

    def command(self, yaw: float, pitch: float) -> None:
        self._poll()
        yaw_deg = float(np.rad2deg(yaw)) * (-1 if self.yaw_invert else 1) - self.yaw_zero
        pitch_deg = float(np.rad2deg(pitch)) * (-1 if self.pitch_invert else 1) - self.pitch_zero
        self.q = np.array([float(yaw), float(pitch)], dtype=float)
        self._write(serial_protocol.format_angle(yaw_deg, pitch_deg))

    def state(self) -> tuple[float, float]:
        return float(self.q[0]), float(self.q[1])

    def set_laser(self, on: bool) -> None:
        self.laser_on = bool(on)
        self._write(serial_protocol.format_switch("L", bool(on)))

    def set_alerts(self, locked: bool, armed: bool) -> None:
        self.led_on = bool(locked)
        self.buzzer_on = bool(armed)
        self._write(serial_protocol.format_switch("B", bool(armed)))
        self._write(serial_protocol.format_heartbeat())

    def link_alive(self) -> bool:
        if self._serial is None:
            return True
        self._poll()
        return (time.monotonic() - self.last_reply) <= self.watchdog_timeout

    def switch_on(self) -> bool:
        return bool(self.switch)

    def step(self, dt: float) -> None:
        self._poll()

    def close(self) -> None:
        try:
            self.set_laser(False)
        finally:
            if self._serial is not None:
                self._serial.close()
                self._serial = None
