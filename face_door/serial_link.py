"""Uno distance and indicator protocol."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Reading:
    distance: float | None
    packet: str | None = None


UNO_VIDS = {0x2341, 0x2A03, 0x1A86, 0x10C4, 0x0403}
UNO_HINTS = ("arduino", "ch340", "cp210", "usb serial", "usb-serial", "ftdi")


def find_uno_port(ports=None):
    if ports is None:
        from serial.tools.list_ports import comports

        ports = list(comports())
    if not ports:
        raise ValueError("No serial COM ports found. Plug in the Arduino Uno and try again.")
    matches = [
        p for p in ports
        if getattr(p, "vid", None) in UNO_VIDS
        or any(hint in f"{getattr(p, 'description', '')} {getattr(p, 'manufacturer', '')}".lower()
               for hint in UNO_HINTS)
    ]
    if len(matches) == 1:
        return matches[0].device
    if not matches and len(ports) == 1:
        return ports[0].device
    available = ", ".join(f"{p.device} ({getattr(p, 'description', 'unknown')})" for p in (matches or ports))
    raise ValueError(f"Could not uniquely identify Arduino COM port. Specify --com-port explicitly. Found: {available}")


def open_uno(port, baudrate, **options):
    from serial import Serial

    stream = Serial(baudrate=baudrate, **options)
    # Opening the port with DTR asserted can reset the Uno.
    stream.dtr = False
    stream.rts = False
    stream.port = port
    stream.open()
    return stream


class Board:
    def __init__(self, port, connect=open_uno):
        self.connect, self.port = connect, port
        self.stream = None
        self.retry = self.last_rx = 0
        self.buffer = b""
        self.error = "Waiting for Arduino"

    def _disconnect(self, now, error):
        self.close()
        self.error = str(error)
        self.buffer = b""
        self.retry = now + 1
        return Reading(None)

    def poll(self, now):
        try:
            if not self.stream and now >= self.retry:
                self.stream = self.connect(self.port, 115200, timeout=0, write_timeout=0.2)
                self.last_rx = now
            if not self.stream:
                return None
            parts = (self.buffer + self.stream.read(min(4096, max(1, self.stream.in_waiting)))).split(b"\n")
            self.buffer = parts.pop()
            if len(self.buffer) > 32:
                self.buffer = b""
            latest = None
            for line in parts:
                if not line.startswith(b"D ") or len(line) > 24:
                    continue
                try:
                    value = float(line[2:])
                except ValueError:
                    value = 0
                latest = Reading(value if 2 <= value <= 400 else None,
                                 line.rstrip(b"\r").decode("ascii", errors="replace"))
            if latest is not None:
                self.last_rx = now
                self.error = None
                return latest
            if now - self.last_rx >= 2.5:
                return self._disconnect(now, "Arduino stopped reporting distance")
            return None
        except OSError as exc:
            return self._disconnect(now, exc)

    def send(self, now, output, beep):
        if not self.stream or self.error:
            return
        first, second, led = output
        lines = [line.replace("|", " ").encode("ascii", "replace").decode()[:16]
                 for line in (first, second)]
        command = f"S|{lines[0]}|{lines[1]}|{led}|{beep}\n".encode()
        try:
            if self.stream.write(command) != len(command):
                raise OSError("Incomplete Arduino command")
        except OSError as exc:
            self._disconnect(now, exc)

    def close(self):
        stream, self.stream = self.stream, None
        if stream:
            try:
                stream.close()
            except OSError:
                pass
