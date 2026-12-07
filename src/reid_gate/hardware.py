"""Host side of the Arduino serial protocol."""

from reid_gate.rules import Actuators


def read_distance(port) -> float | None:
    """Read a complete DIST line. A missing reading from the sensor is nan."""
    raw = port.readline(48)
    if not raw:
        return None
    if not raw.endswith(b"\n") or not raw.startswith(b"DIST,"):
        return float("nan")
    try:
        return float(raw[5:])
    except ValueError:
        return float("nan")


def send_actuators(port, state: Actuators) -> None:
    message = f"SET,{int(state.green_led)},{int(state.red_led)},{int(state.buzzer)}\n"
    if port.write(message.encode("ascii")) != len(message):
        raise OSError("Arduino command was only partially sent")
