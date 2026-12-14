"""Tiny line protocol for the future Arduino stage.

The host runs vision, tracking and the safety gate. The board only moves
servos and drives laser, LED and buzzer pins. Nothing here opens a port: these
functions only format and parse text lines, so the contract can be tested
before any board exists.

Wire format, one command per line, terminated by a newline:

- ``A<yaw>,<pitch>`` aim, degrees, for example ``A12.500,-3.000``
- ``L0`` / ``L1`` laser off / on request
- ``B0`` / ``B1`` buzzer off / on
- ``?`` heartbeat request; reply is ``!``
- ``S`` state request; reply is ``S<yaw>,<pitch>,<laser>``
"""

from __future__ import annotations

HEARTBEAT_REQUEST = "?"
HEARTBEAT_REPLY = "!"
BAUD = 115200


def format_angle(yaw_deg: float, pitch_deg: float) -> str:
    return f"A{float(yaw_deg):.3f},{float(pitch_deg):.3f}\n"


def format_switch(kind: str, on: bool) -> str:
    if kind not in ("L", "B"):
        raise ValueError("switch kind must be L or B")
    return f"{kind}{1 if on else 0}\n"


def format_heartbeat() -> str:
    return f"{HEARTBEAT_REQUEST}\n"


def parse_line(line: str) -> dict:
    text = str(line).strip()
    if not text:
        return {"kind": "invalid", "reason": "empty"}
    if text == HEARTBEAT_REQUEST:
        return {"kind": "heartbeat_request"}
    if text == HEARTBEAT_REPLY:
        return {"kind": "heartbeat_reply"}
    if text in ("L0", "L1", "B0", "B1"):
        return {"kind": "switch", "channel": text[0], "on": text[1] == "1"}
    if text == "S":
        return {"kind": "state_request"}
    if text.startswith("A"):
        parts = text[1:].split(",")
        if len(parts) != 2:
            return {"kind": "invalid", "reason": "angle needs yaw,pitch"}
        try:
            return {"kind": "angle", "yaw": float(parts[0]), "pitch": float(parts[1])}
        except ValueError:
            return {"kind": "invalid", "reason": "angle is not numeric"}
    if text.startswith("S") and len(text) > 1:
        parts = text[1:].split(",")
        if len(parts) == 3:
            try:
                return {
                    "kind": "state",
                    "yaw": float(parts[0]),
                    "pitch": float(parts[1]),
                    "laser": parts[2] == "1",
                }
            except ValueError:
                return {"kind": "invalid", "reason": "state is not numeric"}
        return {"kind": "invalid", "reason": "state needs yaw,pitch,laser"}
    if text.startswith("E"):
        return {"kind": "error", "code": text[1:]}
    if text == "R":
        return {"kind": "reset"}
    return {"kind": "invalid", "reason": "unknown line"}


class HeartbeatMonitor:
    """Host-side liveness. Only a fresh ``!`` reply counts, never a replayed state."""

    def __init__(self, timeout_ms: float = 500.0):
        self.timeout = float(timeout_ms) / 1000.0
        self.last_reply = None

    def note_reply(self, now: float) -> None:
        self.last_reply = float(now)

    def alive(self, now: float) -> bool:
        return self.last_reply is not None and (float(now) - self.last_reply) <= self.timeout
